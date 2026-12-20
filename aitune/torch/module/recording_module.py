# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inplace wrap modules."""

import itertools
import logging
import math
import random
from collections import OrderedDict
from collections.abc import Callable
from copy import deepcopy
from pathlib import Path
from typing import Any, Literal

import torch

from aitune.exceptions import AITuneUserInputError
from aitune.torch.config import AITuneConfig
from aitune.torch.config import config as global_config
from aitune.torch.dynamic_shapes import BatchDim, DynamicDim, DynamicShapes
from aitune.torch.module.forward_effects_spec import ForwardEffectsCapture, ForwardEffectsSpec
from aitune.torch.module.forward_signature import ForwardInputPath, ForwardSignature
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import Locator
from aitune.torch.module.onnx_module import OnnxModule
from aitune.torch.module.output_values import numeric_outputs
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.module.sample_store import Sample, SampleStore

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
        record_calibration_samples: bool = False,
    ) -> None:
        """Initialize BaseModule.

        Args:
            module: module to be tuned.
            name: name of the module.
            config: Configuration for the module, if not provided, global config is used.
            dynamic_shapes: Explicit input shape definitions.
            cache_dir_resolver: Callable that resolves the cache directory for this module.
            record_calibration_samples: Whether to record samples for backends that calibrate.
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
        self._record_calibration_samples = record_calibration_samples

        self._samples: dict[SampleMetadata, _GraphSamples] = {}
        self._calibration: dict[SampleMetadata, _CalibrationReservoir] = {}
        self._graph_specs: OrderedDict[SampleMetadata, GraphSpec] = OrderedDict()
        self._graphs_counter = itertools.count()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        """Record a sample and run the module.

        Before calling forward, we need to make input sample metadata and a copy of args and kwargs, since the
        forward call may have side effects on the inputs (like KV cache in LLM models).

        For a new graph, capture its forward effects specification around this same call. Live inputs preserve
        identity and version information; the sample copy supplies original tensor values when version
        counters are unavailable. Later calls validate recorded structural effects and update shape observations.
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
        # observations without replacing its mutation and alias rules.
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
            if graph_spec.forward_effects_spec.structure_effects:
                before = self._forward_signature.normalize(sample_args, sample_kwargs)
                graph_spec.forward_effects_spec.validate_structure_effects(before.arguments, forward_inputs.arguments)
            # Matching graphs can have different minimum and maximum observed shapes.
            graph_spec.update_shapes_seen(inputs_metadata, outputs_metadata, post_inputs_metadata)

        # Graph metadata is updated for every sample; only persisted input payloads are capped.
        sample = (sample_args, sample_kwargs)
        self._samples[inputs_metadata].offer(inputs_metadata, sample, outputs, self._config.max_num_samples_stored)
        reservoir = self._calibration.get(inputs_metadata)
        if reservoir is not None:
            reservoir.offer(sample)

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
    def graph_specs(self) -> list[GraphSpec]:
        """Get the graph specs."""
        return list(self._graph_specs.values())

    def samples_for_graph_spec(self, graph_spec: GraphSpec) -> SampleStore:
        """Persist the last moving boundary before AOT or JIT tuning reads the store."""
        return self._samples[graph_spec.input_spec].materialize(self._config.max_num_samples_stored)

    def validate_dynamic_shape_paths_recorded(self) -> None:
        """Check explicit shapes after all graphs have been recorded.

        An empty cache can expose a placeholder at the same path as an initialized
        tensor with a different rank. Only the initialized graph uses the definition.

        Raises:
            AITuneUserInputError: A configured path was missing or always marked infer_shape_only.
        """
        unresolved = set(self._dynamic_shapes)
        for graph in self._graph_specs.values():
            unresolved.difference_update(graph.dynamic_shapes)
        if not unresolved:
            return

        infer_only_paths = set()
        for metadata in self._graph_specs:
            for locator, _ in metadata.tensor_data:
                entry = metadata.input_tensor_rules.get(locator)
                if entry is not None and entry[0].infer_shape_only and locator.path in unresolved:
                    infer_only_paths.add(locator.path)

        errors = []
        if infer_only_paths:
            errors.append(
                f"Dynamic shape paths for module {self._name!r} were recorded only with infer_shape_only=True: "
                f"{sorted(infer_only_paths, key=repr)!r}. Record an initialized input without this flag "
                "or remove the explicit shape for these paths."
            )
        unmatched_paths = unresolved - infer_only_paths
        if unmatched_paths:
            errors.append(
                f"Dynamic shape paths for module {self._name!r} did not match any recorded tensor inputs: "
                f"{sorted(unmatched_paths, key=repr)!r}."
            )
        raise AITuneUserInputError(" ".join(errors))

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
        samples = SampleStore.create(graph_cache_dir, "samples")
        if self._record_calibration_samples:
            capacity = self._config.max_num_calibration_samples
            calibration_store = SampleStore.create(graph_cache_dir, "calibration_samples")
            samples.calibration = calibration_store
            self._calibration[inputs_metadata] = _CalibrationReservoir(calibration_store, capacity)
        self._samples[inputs_metadata] = _GraphSamples(samples, inputs_metadata)

    def _resolve_and_validate_dynamic_shapes(self, inputs_metadata: SampleMetadata) -> DynamicShapes:
        """Match explicit shape definitions to tensors in a recorded sample.

        Adapter groups may extend an explicit dimension to other recorded tensors in the group.
        Tensors without a resolved definition keep the shapes inferred from recorded samples.

        Args:
            inputs_metadata: Recorded inputs and adapter rules for this graph.

        Returns:
            Validated shape definitions keyed by their recorded input paths.

        Raises:
            AITuneUserInputError: A definition conflicts with the recorded shapes or shared dimensions.
        """
        resolved: DynamicShapes = {}
        dimension_sizes_by_name: dict[str, int] = {}
        shared_dimensions = self._resolve_shared_dimensions(inputs_metadata)
        for locator, tensor_spec in inputs_metadata.tensor_data:
            path = locator.path
            if isinstance(path, int):
                continue
            shape_definition = self._dynamic_shapes.get(path)
            entry = inputs_metadata.input_tensor_rules.get(locator)
            if entry is None and shape_definition is None:
                continue
            if entry is not None and entry[0].infer_shape_only:
                continue

            recorded_shape = tensor_spec.min_shape
            if shape_definition is not None:
                # The shape definition rank must match the recorded tensor rank.
                if len(shape_definition) != len(recorded_shape):
                    raise AITuneUserInputError(
                        f"Dynamic shape for module {self._name!r}, input {path!r} expects rank {len(shape_definition)}, "
                        f"got shape {recorded_shape!r}."
                    )
                resolved[path] = shape_definition

            # Validate an inherited axis without storing a full shape that freezes unrelated axes.
            dimensions = dict(enumerate(shape_definition or ()))
            if entry is not None:
                rule, group = entry
                shared = shared_dimensions.get(group)
                rank = len(recorded_shape)
                if shared is not None and rule.axis is not None and -rank <= rule.axis < rank:
                    axis = rule.axis % rank
                    if axis in dimensions and dimensions[axis] != shared:
                        raise AITuneUserInputError(
                            f"Use the same DynamicDim for inputs in the shared dimension group: {path!r}, axis {axis}."
                        )
                    dimensions[axis] = shared

            self._validate_recorded_shape(path, recorded_shape, dimensions, dimension_sizes_by_name)

        return resolved

    def _validate_recorded_shape(
        self,
        path: ForwardInputPath,
        recorded_shape: list[int],
        dimensions: dict[int, int | DynamicDim],
        dimension_sizes_by_name: dict[str, int],
    ) -> None:
        """Check declared and inherited dimensions against the same sample.

        Args:
            path: Input tensor path.
            recorded_shape: Observed tensor dimensions for this call.
            dimensions: Constraints keyed by axis. Unlisted axes remain inferred.
            dimension_sizes_by_name: First size observed for each dimension name in this call.

        Raises:
            AITuneUserInputError: An axis violates its bounds or disagrees with a shared size.
        """
        for axis, dimension in dimensions.items():
            recorded_size = recorded_shape[axis]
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
            expected_size = dimension_sizes_by_name.setdefault(dimension.name, recorded_size)
            if expected_size != recorded_size:
                raise AITuneUserInputError(
                    f"Dynamic dimension {dimension.name!r} for module {self._name!r} must have the same size "
                    f"across inputs; input {path!r}, axis {axis} expected {expected_size}, got {recorded_size} "
                    f"from shape {recorded_shape!r}."
                )

    def _resolve_shared_dimensions(self, metadata: SampleMetadata) -> dict[int, DynamicDim]:
        """Collect explicit non-batch dimensions for adapter groups.

        Args:
            metadata: Recorded inputs and adapter rules.

        Returns:
            The explicit dimension for each adapter group that has one.

        Raises:
            AITuneUserInputError: A group specifies a batch dimension or conflicting dimensions.
        """
        dimensions: dict[int, DynamicDim] = {}
        for locator, (rule, group) in metadata.input_tensor_rules.items():
            if rule.axis is None or rule.infer_shape_only:
                continue
            path = locator.path
            if isinstance(path, int):
                continue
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


class _GraphSamples:
    """Keep one moving boundary in memory per graph until tuning needs the samples."""

    def __init__(self, store: SampleStore, bounds: SampleMetadata) -> None:
        self._store = store
        # The graph updates these bounds in place before offering each call.
        self._bounds = bounds
        # Track at most two endpoints by file index, even under an explicit limit.
        # The pending entry reserves its index until the next sample store read.
        self._shapes: dict[int, dict[Locator, tuple[int, ...]]] = {}
        self._pending: tuple[int, Sample] | None = None
        self._maximum_finiteness: dict[str, torch.Tensor | bool] = {}

    def offer(self, inputs: SampleMetadata, sample: Sample, outputs: Any, limit: int | float | Literal["auto"]) -> None:
        """Store whole calls at observed boundaries or in recording order for explicit limits.

        Args:
            inputs: Input sizes captured before forward could mutate the arguments.
            sample: Independent copy of the arguments for replay.
            outputs: Original eager result, before the caller can reuse its storage.
            limit: Current setting so callers can open additional slots during recording.
        """
        if limit == "auto":
            self._compact()
        else:
            self._flush()
            self._maximum_finiteness.clear()
            if len(self._store) >= limit:
                return
            self._store.append(sample)

        shapes = self._minimum_shapes(inputs)
        index = self._boundary_index(shapes)
        if index is None:
            return

        if limit != "auto":
            self._shapes.pop(index, None)
            index = len(self._store) - 1
        elif not self._shapes:
            self._store.append(sample)
        else:
            # Growing histories replace the pending copy without disk I/O. If the
            # other endpoint moves, persist the one we still need before switching.
            if self._pending is not None and self._pending[0] != index:
                self._flush()
            self._pending = (index, sample)
            if index == 1:
                self._record_maximum_finiteness(shapes, outputs)
        self._shapes[index] = shapes

    def materialize(self, limit: int | float | Literal["auto"]) -> SampleStore:
        """Return a complete disk-backed store and release the pending input copy.

        Args:
            limit: Current policy, which may have changed since the last call.

        Returns:
            The graph's regular samples with their separate calibration store.
        """
        if limit == "auto":
            self._compact()
        self._flush()
        self._store.nonfinite_eager_outputs.clear()
        # Automatic retention has at most two slots. The first is always strict,
        # even when the sequence shrinks and the first call is the maximum.
        if self._maximum_finiteness:
            # A recording may stay attached to the tuned module. Release device
            # scalars now and keep the result available for repeated store reads.
            paths = frozenset(path for path, finite in self._maximum_finiteness.items() if not finite)
            self._maximum_finiteness = dict.fromkeys(paths, False)
            if paths and limit == "auto" and self._shapes.get(1) == self._maximum_shapes():
                self._store.nonfinite_eager_outputs[1] = paths
        return self._store

    def _record_maximum_finiteness(self, shapes: dict[Locator, tuple[int, ...]], outputs: Any) -> None:
        """Capture eager finiteness without retaining outputs or rerunning a stochastic module.

        Args:
            shapes: Shapes replacing the second automatic sample.
            outputs: Eager outputs from that call.
        """
        self._maximum_finiteness.clear()
        if shapes != self._maximum_shapes():
            return
        # Keep scalar reductions on device until tuning reads the final boundary.
        for path, value in numeric_outputs(outputs):
            if isinstance(value, torch.Tensor):
                if value.is_floating_point() or value.is_complex():
                    self._maximum_finiteness[path] = torch.isfinite(value).all()
            elif not math.isfinite(value):
                self._maximum_finiteness[path] = False

    def _compact(self) -> None:
        """Drop extra explicit samples when switching to automatic retention."""
        if len(self._store) > len(self._shapes):
            self._store.retain(set(self._shapes))
            self._shapes = {new: self._shapes[old] for new, old in enumerate(sorted(self._shapes))}

    def _flush(self) -> None:
        """Persist the pending snapshot once, including when recording resumes after a read."""
        if self._pending is None:
            return
        index, sample = self._pending
        if index == len(self._store):
            self._store.append(sample)
        else:
            self._store.replace(index, sample)
        self._pending = None

    def _boundary_index(self, shapes: dict[Locator, tuple[int, ...]]) -> int | None:
        """Select a free slot or the endpoint displaced by this call.

        Args:
            shapes: Tensor sizes before the call.

        Returns:
            The slot to update, or None for a duplicate or interior call.
        """
        if shapes in self._shapes.values():
            return None
        minimum = self._minimum_shapes(self._bounds)
        maximum = self._maximum_shapes()
        if shapes != minimum and shapes != maximum:
            # Different axes can reach their extrema in different calls.
            return None

        if len(self._shapes) < 2:
            return len(self._shapes)

        first, second = sorted(self._shapes)
        return first if self._shapes[second] in (minimum, maximum) else second

    def _maximum_shapes(self) -> dict[Locator, tuple[int, ...]]:
        """Return the largest observed size on each input axis."""
        return {locator: tuple(spec.max_shape) for locator, spec in self._bounds.tensor_data}

    @staticmethod
    def _minimum_shapes(inputs: SampleMetadata) -> dict[Locator, tuple[int, ...]]:
        # A fresh call's minimum is its actual size. The graph updates these lists
        # in place, so copy sizes by locator independently of keyword or mapping order.
        return {locator: tuple(spec.min_shape) for locator, spec in inputs.tensor_data}


class _CalibrationReservoir:
    """Keep a uniform random sample of a graph's calls with a fixed seed (reservoir sampling)."""

    def __init__(self, store: SampleStore, capacity: int | float) -> None:
        self._store = store
        self._capacity = capacity
        self._calls_seen = 0
        self._random = random.Random(0)

    def offer(self, sample: Sample) -> None:
        """Record ``sample`` with the probability that keeps every call equally likely."""
        if self._calls_seen < self._capacity:
            self._store.append(sample)
        else:
            index = self._random.randrange(self._calls_seen + 1)
            if index < self._capacity:
                self._store.replace(index, sample)
        self._calls_seen += 1
