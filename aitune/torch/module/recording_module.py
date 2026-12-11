# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inplace wrap modules."""

import itertools
import logging
from collections import OrderedDict
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any

import torch

from aitune.exceptions import AITuneUserInputError
from aitune.torch.config import AITuneConfig
from aitune.torch.config import config as global_config
from aitune.torch.dynamic_shapes import BatchDim, DynamicDim, DynamicShapes, ShapeDefinition
from aitune.torch.module.forward_effects_spec import ForwardEffectsCapture, ForwardEffectsSpec
from aitune.torch.module.forward_signature import ForwardInputPath, ForwardSignature
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import Locator
from aitune.torch.module.onnx_module import OnnxModule
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.module.sample_store import SampleStore

INPUT_METADATA_PREFIX = "input"
OUTPUT_METADATA_PREFIX = "output"

logger = logging.getLogger(__name__)


class RecordingModule:
    """Module that records samples for tuning."""

    def __init__(
        self,
        module: torch.nn.Module,
        name: str,
        config: AITuneConfig | None = None,
        dynamic_shapes: DynamicShapes | None = None,
        *,
        cache_dir_resolver: Callable[[], Path],
    ) -> None:
        """Initialize BaseModule.

        Args:
            module: module to be tuned.
            name: name of the module.
            config: Configuration for the module, if not provided, global config is used.
            dynamic_shapes: Explicit input shape definitions.
            cache_dir_resolver: Callable that resolves the cache directory for this module.
        """
        super().__init__()
        if not isinstance(module, torch.nn.Module):
            raise AITuneUserInputError("Only torch modules are supported.")

        self._module = module
        self._name = name
        self._config = config if config is not None else global_config
        self._forward_call = module.__call__
        self._forward_signature = ForwardSignature.from_callable(module.forward)
        self._dynamic_shapes = dynamic_shapes or {}
        self._cache_dir_resolver = cache_dir_resolver

        self._samples: dict[SampleMetadata, SampleStore] = {}
        self._graph_specs: OrderedDict[SampleMetadata, GraphSpec] = OrderedDict()
        self._graphs_counter = itertools.count()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Record a sample and run the module.

        Before calling forward, we need to make input sample metadata and a copy of args and kwargs, since the
        forward call may have side effects on the inputs (like KV cache in LLM models).

        For a new graph, capture its forward effects specification around this same call. Live inputs preserve
        identity and version information; the sample copy supplies original tensor values when version
        counters are unavailable. Later calls update shape observations without recapturing the specification.
        """
        logger.debug("Calling recording %s module.", self._name)
        forward_inputs = self._forward_signature.normalize(args, kwargs)
        inputs_metadata = SampleMetadata.from_inputs(
            forward_inputs.arguments,
            strict=self._config.strict_mode,
        )
        dynamic_shapes = {}
        if self._dynamic_shapes:
            dynamic_shapes = self._resolve_and_validate_dynamic_shapes(inputs_metadata)
        # Binding is for metadata only: decorators may reject positional replay of valid keyword calls.
        sample_args, sample_kwargs = self._copy_inputs(args, kwargs)
        graph_spec = self._graph_specs.get(inputs_metadata)
        # One specification is captured per input graph. Subsequent samples extend shape
        # observations without checking or replacing its mutation and alias rules.
        # Calls grouped into the same graph must therefore share those rules.
        if graph_spec is None:
            snapshot_inputs = self._forward_signature.normalize(sample_args, sample_kwargs)
            effects_capture = ForwardEffectsCapture.before_call(
                forward_inputs.arguments,
                snapshot_inputs.arguments,
            )
        outputs = self._forward_call(*args, **kwargs)
        outputs_metadata = SampleMetadata.from_outputs(outputs, strict=self._config.strict_mode)
        post_inputs_metadata = SampleMetadata.from_inputs(
            forward_inputs.arguments,
            strict=self._config.strict_mode,
        )
        if graph_spec is None:
            self._create_graph(
                inputs_metadata,
                outputs_metadata,
                # The same graph_spec is None condition above initializes effects_capture; graph_spec is unchanged.
                effects_capture.after_call(forward_inputs.arguments, outputs, outputs_metadata),  # pyrefly: ignore[unbound-name]
                dynamic_shapes,
                post_inputs_metadata,
            )
        else:
            # Matching graphs can have different minimum and maximum observed shapes.
            graph_spec.update_shapes_seen(inputs_metadata, outputs_metadata, post_inputs_metadata)

        # Graph metadata is updated for every sample; only persisted input payloads are capped.
        samples = self._samples[inputs_metadata]
        if len(samples) < self._config.max_num_samples_stored:
            samples.append((sample_args, sample_kwargs))

        return outputs

    @property
    def device(self) -> torch.device:
        """Get the device of the module."""
        return next(self._module.parameters()).device

    @property
    def forward_signature(self) -> ForwardSignature:
        """Get the forward signature used to normalize inputs."""
        return self._forward_signature

    @property
    def is_ready_for_optimization(self) -> bool:
        """Check if the module is ready for tuning.

        All graphs would have proper amount of samples.
        """
        return all(len(samples) >= self._config.min_num_samples for samples in self._samples.values())

    @property
    def graph_specs(self) -> list[GraphSpec]:
        """Get the graph specs."""
        return list(self._graph_specs.values())

    def samples_for_graph_spec(self, graph_spec: GraphSpec) -> SampleStore:
        """Get the samples."""
        return self._samples[graph_spec.input_spec]

    def validate_dynamic_shape_paths_recorded(self) -> None:
        """Validate that every configured input path matched a tensor during recording."""
        matched_paths = {path for graph_spec in self._graph_specs.values() for path in graph_spec.dynamic_shapes}
        unmatched_paths = self._dynamic_shapes.keys() - matched_paths
        if unmatched_paths:
            raise AITuneUserInputError(
                f"Dynamic shape paths for module {self._name!r} did not match any recorded tensor inputs: "
                f"{sorted(unmatched_paths, key=repr)!r}."
            )

    def _create_graph(
        self,
        inputs_metadata: SampleMetadata,
        outputs_metadata: SampleMetadata,
        forward_effects_spec: ForwardEffectsSpec,
        dynamic_shapes: DynamicShapes,
        post_inputs_metadata: SampleMetadata,
    ) -> None:
        """Register a new graph with captured forward effects and its isolated sample store."""
        graph_name = f"{next(self._graphs_counter)}"
        if inputs_metadata.llm_phase:
            graph_name += f" (LLM phase {inputs_metadata.llm_phase})"
        graph_spec = GraphSpec(
            name=graph_name,
            input_spec=inputs_metadata,
            output_spec=outputs_metadata,
            forward_signature=self._forward_signature,
            dynamic_shapes=dynamic_shapes,
            post_input_spec=post_inputs_metadata,
            forward_effects_spec=forward_effects_spec,
        )
        self._graph_specs[inputs_metadata] = graph_spec
        if isinstance(self._module, OnnxModule):
            self._module.preserve_tensor_names(graph_spec)
        graph_cache_dir = self._cache_dir_resolver() / graph_name
        # Samples must remain isolated because tuning writes backend artifacts
        # alongside the samples directory in the graph cache directory.
        self._samples[inputs_metadata] = SampleStore.create(graph_cache_dir, "samples")

    def _resolve_and_validate_dynamic_shapes(self, inputs_metadata: SampleMetadata) -> DynamicShapes:
        """Resolve explicit and adapter-shared shapes, then validate them against this sample.

        Apply user definitions at recorded tensor paths. If one tensor has an explicit DynamicDim
        on an adapter-declared shared axis, apply it to other tensors in that group that lack a
        definition, keeping their other dimensions fixed at the sample sizes. Require definitions
        within a group to agree. Check ranks, fixed sizes, bounds, and sizes of equally named dimensions.

        Omit definitions for tensors marked infer_shape_only by their adapter. Other inputs without
        resolved definitions retain shape inference from recorded samples. The result belongs to this
        graph and can include definitions propagated from another tensor, not just user-specified paths.

        Args:
            inputs_metadata: Recorded tensor paths, sample shapes, and adapter rules for this call.

        Returns:
            Validated shape definitions keyed by forward input path, including propagated shared dimensions and
            excluding inputs that use inferred shapes.
        """
        resolved: DynamicShapes = {}
        dimension_sizes_by_name: dict[str, int] = {}
        shared_dimensions = self._resolve_shared_dimensions(inputs_metadata)
        for locator, tensor_spec in inputs_metadata.tensor_data:
            path = _get_forward_input_path(locator)
            shape_definition = self._get_shape_definition(
                locator, tensor_spec.min_shape, inputs_metadata, shared_dimensions
            )
            # Inputs without an explicit definition keep their inferred shapes.
            if shape_definition is None:
                continue

            recorded_shape = tensor_spec.min_shape
            # The shape definition rank must match the recorded tensor rank.
            if len(shape_definition) != len(recorded_shape):
                raise AITuneUserInputError(
                    f"Dynamic shape for module {self._name!r}, input {path!r} expects rank {len(shape_definition)}, "
                    f"got shape {recorded_shape!r}."
                )

            for axis, (dimension, recorded_size) in enumerate(zip(shape_definition, recorded_shape, strict=True)):
                # Integer dimensions are static and must match exactly.
                if isinstance(dimension, int):
                    if recorded_size != dimension:
                        raise AITuneUserInputError(
                            f"Dynamic shape for module {self._name!r}, input {path!r}, axis {axis} expects "
                            f"size {dimension}, got {recorded_size} from shape {recorded_shape!r}."
                        )
                    continue

                # Dynamic dimensions must contain the recorded size.
                if not dimension.min <= recorded_size <= dimension.max:
                    raise AITuneUserInputError(
                        f"Dynamic shape for module {self._name!r}, input {path!r}, axis {axis} expects "
                        f"{dimension.name!r} between {dimension.min} and {dimension.max}, got {recorded_size} "
                        f"from shape {recorded_shape!r}."
                    )

                # Track shared dimensions by name and require their sizes to match within this sample.
                if dimension.name not in dimension_sizes_by_name:
                    dimension_sizes_by_name[dimension.name] = recorded_size
                else:
                    expected_size = dimension_sizes_by_name[dimension.name]
                    if expected_size != recorded_size:
                        raise AITuneUserInputError(
                            f"Dynamic dimension {dimension.name!r} for module {self._name!r} must have the same size "
                            f"across inputs; input {path!r}, axis {axis} expected {expected_size}, got {recorded_size} "
                            f"from shape {recorded_shape!r}."
                        )

            resolved[path] = shape_definition

        return resolved

    def _get_shape_definition(
        self,
        locator: Locator,
        shape: list[int],
        metadata: SampleMetadata,
        shared_dimensions: dict[int, DynamicDim],
    ) -> ShapeDefinition | None:
        """Resolve one tensor's shape definition using the graph's recorded adapter rule.

        Keep the user definition unless the rule requests inferred shapes only. For a shared axis,
        inherit the group's explicit DynamicDim when this tensor has no definition; use sample sizes
        for the other axes. Reject an existing definition that disagrees with that shared dimension.
        Return None when no explicit or inherited definition applies.

        Args:
            locator: Absolute recorded input path for this tensor.
            shape: Tensor shape in the current sample.
            metadata: Input metadata containing this tensor's adapter rule.
            shared_dimensions: Explicit DynamicDim definitions indexed by the metadata's shared group identifiers.

        Returns:
            The user or inherited shape definition, or None when the tensor should use inferred shapes.
        """
        path = _get_forward_input_path(locator)
        definition = self._dynamic_shapes.get(path)
        entry = metadata.input_tensor_rules.get(locator)
        if entry is None:
            return definition
        rule, group = entry
        if rule.infer_shape_only:
            return None
        dimension = shared_dimensions.get(group)
        if rule.axis is None or dimension is None:
            return definition
        if definition is None:
            axis = rule.axis % len(shape)
            return (*shape[:axis], dimension, *shape[axis + 1 :])
        if len(definition) == len(shape) and definition[rule.axis] != dimension:
            raise AITuneUserInputError(
                f"Use the same DynamicDim for inputs in the shared dimension group: {path!r}, axis {rule.axis}."
            )
        return definition

    def _resolve_shared_dimensions(self, metadata: SampleMetadata) -> dict[int, DynamicDim]:
        """Collect explicit DynamicDim definitions for adapter-declared shared-axis groups.

        Inspect user definitions at the tensors' recorded paths. Skip absent definitions, fixed
        dimensions, and tensors marked infer_shape_only. Reject BatchDim on a declared non-batch
        axis or different DynamicDim definitions within one group. Group identifiers come from
        metadata and keep separate input objects independent.

        Args:
            metadata: Recorded input paths and adapter rules used to group shared non-batch axes.

        Returns:
            Explicit DynamicDim definitions keyed by shared group identifier. Groups without an explicit dynamic
            definition are omitted.
        """
        dimensions: dict[int, DynamicDim] = {}
        for locator, (rule, group) in metadata.input_tensor_rules.items():
            if rule.axis is None or rule.infer_shape_only:
                continue
            path = _get_forward_input_path(locator)
            definition = self._dynamic_shapes.get(path)
            if definition is None or not -len(definition) <= rule.axis < len(definition):
                continue
            dimension = definition[rule.axis]
            if isinstance(dimension, BatchDim):
                raise AITuneUserInputError(f"Shared non-batch axis {rule.axis} for {path!r} cannot be a BatchDim.")
            if not isinstance(dimension, DynamicDim):
                continue
            if dimensions.setdefault(group, dimension) != dimension:
                raise AITuneUserInputError(
                    f"Use the same DynamicDim for inputs in the shared dimension group: {path!r}, axis {rule.axis}."
                )
        return dimensions

    @staticmethod
    def _copy_inputs(args: tuple, kwargs: dict) -> tuple[tuple, dict]:
        """Create deep copies of args and kwargs.

        Args:
            args: Positional arguments tuple.
            kwargs: Keyword arguments dict.

        Returns:
            Tuple containing deep copies of args and kwargs.

        Raises:
            RuntimeError: If cannot copy model inputs with tip to fix it
        """
        try:
            return deepcopy(args), deepcopy(kwargs)
        except RuntimeError as e:
            # raise helpful error message
            raise RuntimeError(
                "Cannot copy model inputs. Model is not in no_grad mode. "
                "Tip: you can use \n---\nwith torch.no_grad():\n    model()\n---\ncontext manager to fix this."
            ) from e


def _get_forward_input_path(locator: Locator) -> ForwardInputPath:
    """Return the input path after rejecting an invalid integer root.

    Recorded forward inputs are keyed by parameter name, so a top-level integer path indicates
    incorrect internal metadata rather than a user shape definition.

    Args:
        locator: Recorded input locator whose root must identify a forward parameter.

    Returns:
        A parameter name or tuple of parameter name and nested accessors suitable for shape-definition lookup.
    """
    path = locator.path
    if isinstance(path, int):
        raise ValueError(f"Recorded input path {path!r} must begin with a forward parameter name.")
    return path
