# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contains GraphSpec which represents a graph specification."""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Literal, cast

import torch

from aitune.exceptions import AITuneUserInputError
from aitune.torch.dynamic_shapes import DynamicDim, DynamicShapes, ShapeDefinition
from aitune.torch.module.forward_effects_spec import ForwardEffectsSpec, InputMutation, TensorMutationPolicy
from aitune.torch.module.forward_signature import ForwardInputPath, ForwardSignature
from aitune.torch.module.locator import Locator, ObjectType
from aitune.torch.module.output_reconstruction import OutputReconstruction
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.module.tensor_spec import TensorSpec
from aitune.torch.utils.tensor import format_tensor_name


@dataclass
class GraphSpec:
    """GraphSpec used to describe a computational graph.

    Each torch module has its own specification of input and output variables. The input specification i.e. args and kwargs
    of the torch modules `forward` function is represented by SampleMetadata. Those inputs can change computational
    graph. AITune treats each unique input specification as a separate graph which is tuned separately. This object
    represents such a computational graph with a name and input_spec information.

    Input/output metadata describes tensor paths and shapes. The forward effects specification adds observable
    Python behavior: input changes and outputs that reuse input objects. Export and inference share
    the user tensor output order, followed by extra tensors needed only to restore changed inputs.

    Attributes:
        name (str) - symbolic name of the graph
        input_spec (SampleMetadata) - spec which describes the graph input before execution
        output_spec (SampleMetadata) - spec which describes the graph output
        forward_signature (ForwardSignature) - signature of the module's forward method
        dynamic_shapes (DynamicShapes) - explicit input shape definitions
        post_input_spec (SampleMetadata) - spec which describes the graph input after execution
        forward_effects_spec (ForwardEffectsSpec) - output structure and input mutations captured during recording
    """

    name: str
    input_spec: SampleMetadata
    output_spec: SampleMetadata
    forward_signature: ForwardSignature
    forward_effects_spec: ForwardEffectsSpec
    dynamic_shapes: DynamicShapes = field(default_factory=dict)
    post_input_spec: SampleMetadata | None = None

    @cached_property
    def export_input_names(self) -> Mapping[Locator, str]:
        """Return unique Torch export names in the recorded input order."""
        return _binding_names((locator for locator, _ in self.input_spec.tensor_data), "input")

    @cached_property
    def state_output_names(self) -> Mapping[Locator, str]:
        """Name the extra outputs that restore mutations to distinct input paths."""
        return _binding_names((mutation.locator for mutation in self.extra_tensor_mutations()), "state")

    def tensor_name(self, locator: Locator, spec: TensorSpec, kind: Literal["input", "output"]) -> str:
        """Use an existing ONNX model's original names or the names generated for Torch export."""
        if spec.name is not None:
            return spec.name
        if kind == "input":
            return self.export_input_names[locator]
        return format_tensor_name(locator.path, kind)

    def update_shapes_seen(
        self,
        inputs_metadata: SampleMetadata,
        outputs_metadata: SampleMetadata,
        post_inputs_metadata: SampleMetadata | None = None,
    ):
        """Update metadata observed before, during, and after another call."""
        self.input_spec.update_shapes_seen(inputs_metadata)
        if post_inputs_metadata is not None:
            if self.post_input_spec is None:
                self.post_input_spec = post_inputs_metadata
            else:
                self.post_input_spec.update_shapes_seen(post_inputs_metadata)
        self.output_spec.update_shapes_seen(outputs_metadata)

    def extra_tensor_mutations(self) -> tuple[InputMutation, ...]:
        """Return changed input tensors appended to the graph outputs."""
        return self.forward_effects_spec.extra_tensor_mutations(len(self.output_spec.tensor_data))

    def output_names(self) -> tuple[str, ...]:
        """Return names for user outputs followed by internal state outputs."""
        user_names = tuple(format_tensor_name(locator.path, "output") for locator, _ in self.output_spec.tensor_data)
        return user_names + tuple(self.state_output_names.values())

    def prepare_inputs(self, arguments: dict[str, Any]) -> tuple[torch.Tensor, ...]:
        """Prepare flat tensor inputs for the compiled boundary.

        Flatten normalized arguments in the recorded tensor order, then apply input layout rules,
        such as making selected tensors contiguous. When any path requires a contiguous
        copy, reuse it for every reference to that tensor so writes remain visible through
        aliases, including paths without a layout rule.

        Args:
            arguments: Normalized forward arguments.

        Returns:
            Tensors in the order expected by the compiled backend.
        """
        return self._apply_input_layout(self.input_spec.flatten_tensors(arguments))

    def restore_outputs(
        self,
        flat_outputs: Any,
        arguments: dict[str, Any],
        tensor_mutation_policies: Mapping[int, TensorMutationPolicy] | None = None,
    ) -> Any:
        """Delegate input mutation restoration and output reconstruction to the forward effects specification.

        The specification applies recorded input changes first, then rebuilds the user output so returned
        aliases refer to the updated caller-owned objects.

        flat_outputs must follow output_names(), including internal state results. arguments contains
        the current call's normalized live inputs, not the recorded sample. Optional mutation policies
        select copy-back or buffer replacement; see ForwardEffectsSpec.restore_outputs for ownership rules.
        """
        return self.forward_effects_spec.restore_outputs(
            flat_outputs,
            arguments,
            self.output_spec,
            tensor_mutation_policies,
            output_reconstruction=self._output_reconstruction,
        )

    def make_batch(self, args: tuple, kwargs: dict[str, Any], batch_size: int) -> tuple[tuple, dict[str, Any]]:
        """Return a call resized to the specified batch size while preserving its argument layout."""
        call_layout = self.forward_signature.capture_call_layout(args, kwargs)
        forward_inputs = self.forward_signature.normalize(args, kwargs)
        forward_inputs.arguments = self.input_spec.make_batch(forward_inputs.arguments, batch_size)
        return call_layout.restore(forward_inputs.arguments)

    def update_max_batch_size(self, max_batch_size: int) -> None:
        """Extend input and output batch bounds to include the discovered batch size.

        Bounds use established batch-axis multipliers. Other
        dimensions and previously observed bounds are preserved.
        """
        self.input_spec.update_max_batch_size(max_batch_size)
        self.output_spec.update_max_batch_size(max_batch_size)

    def get_shape_definition(self, locator: Locator) -> ShapeDefinition | None:
        """Return the explicit shape definition for an input tensor, if configured."""
        return self.dynamic_shapes.get(cast(ForwardInputPath, locator.path))

    def get_shared_input_dimension(self, locator: Locator) -> tuple[int, DynamicDim] | None:
        """Resolve an adapter's explicit override for one non-batch axis.

        Keep the override separate from a complete ShapeDefinition so unrelated axes retain
        their recorded bounds instead of becoming static on the first observation.
        Set explicit definitions before the first lookup. To change them afterwards,
        create a new graph with ``dataclasses.replace(graph, dynamic_shapes=...)``.

        Args:
            locator: Tensor input whose adapter group may have an explicit dimension.

        Returns:
            The normalized axis and shared dimension, or None without an override.
        """
        if not self.dynamic_shapes:
            return None
        return self._shared_input_dimensions.get(locator)

    def get_effective_input_shapes(
        self, locator: Locator, tensor_spec: TensorSpec
    ) -> tuple[list[int], list[int], list[int]]:
        """Return the minimum, optimal, and maximum shapes to use for compilation.

        An explicit user definition takes precedence. Otherwise, use the recorded TensorSpec bounds with its maximum
        shape as the optimal shape.
        """
        definition = self.get_shape_definition(locator)
        if definition is None:
            minimum, optimum, maximum = tensor_spec.min_shape[:], tensor_spec.max_shape[:], tensor_spec.max_shape[:]
            shared = self.get_shared_input_dimension(locator)
            if shared is not None:
                axis, dimension = shared
                minimum[axis] = dimension.min
                optimum[axis] = dimension.max if dimension.opt is None else dimension.opt
                maximum[axis] = dimension.max
            return minimum, optimum, maximum

        min_shape: list[int] = []
        opt_shape: list[int] = []
        max_shape: list[int] = []
        for dimension in definition:
            if isinstance(dimension, int):
                # Static dimension
                min_shape.append(dimension)
                opt_shape.append(dimension)
                max_shape.append(dimension)
            else:
                min_shape.append(dimension.min)
                opt_shape.append(dimension.max if dimension.opt is None else dimension.opt)
                max_shape.append(dimension.max)
        return min_shape, opt_shape, max_shape

    def batch_size_range(self) -> tuple[int, int] | None:
        """Return the logical batch range accepted by all detected input batch axes.

        Explicit physical shapes override recorded bounds. Divide each axis by its recorded multiplier,
        rounding minimums up and maximums down, then intersect the ranges. Return None without detected
        batch axes and reject incompatible ranges before profiling or exporting an invalid example.
        """
        ranges = []
        for locator, tensor_spec in self.input_spec.tensor_data:
            min_shape, _, max_shape = self.get_effective_input_shapes(locator, tensor_spec)
            for axis, multiplier in tensor_spec.get_batch_axis_multipliers().items():
                # A non-divisible physical minimum must round up so make_batch cannot undershoot it.
                ranges.append((math.ceil(min_shape[axis] / multiplier), max_shape[axis] // multiplier))
        if not ranges:
            return None
        minimum = max(lower for lower, _ in ranges)
        maximum = min(upper for _, upper in ranges)
        if minimum > maximum:
            raise AITuneUserInputError(
                f"Graph {self.name!r} inputs have no shared logical batch range: "
                f"minimum {minimum} exceeds maximum {maximum}. "
                "Check the explicit input shapes and recorded batch-axis multipliers."
            )
        return minimum, maximum

    def get_effective_output_shapes(self, tensor_spec: TensorSpec) -> tuple[list[int], list[int]]:
        """Return output bounds using the effective logical input batch range.

        Explicit input definitions take precedence over recorded input bounds.
        Known output batch axes follow the range shared by all batched inputs;
        other dimensions retain their observed bounds. Recorded metadata is unchanged.
        """
        min_shape, max_shape = tensor_spec.min_shape[:], tensor_spec.max_shape[:]
        batch_range = self.batch_size_range()
        if batch_range is not None:
            min_batch, max_batch = batch_range
            for axis, multiplier in tensor_spec.get_batch_axis_multipliers().items():
                min_shape[axis] = min_batch * multiplier
                max_shape[axis] = max_batch * multiplier
        return min_shape, max_shape

    def to_dict(self) -> dict[str, Any]:
        """Convert the graph specification to a serializable dictionary."""
        return {
            "type": self.__class__.__name__,
            "name": self.name,
            "input_spec": self.input_spec,
            "output_spec": self.output_spec,
            "forward_signature": self.forward_signature.to_dict(),
            "dynamic_shapes": self.dynamic_shapes,
            "post_input_spec": self.post_input_spec,
            "forward_effects_spec": self.forward_effects_spec,
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "GraphSpec":
        """Create GraphSpec from dictionary."""
        if data.get("type") != GraphSpec.__name__:
            raise ValueError(f"Invalid dictionary format for {GraphSpec.__name__}")
        return GraphSpec(
            name=data["name"],
            input_spec=data["input_spec"],
            output_spec=data["output_spec"],
            forward_signature=ForwardSignature.from_dict(data["forward_signature"]),
            forward_effects_spec=data["forward_effects_spec"],
            dynamic_shapes=data["dynamic_shapes"],
            post_input_spec=data.get("post_input_spec"),
        )

    def __str__(self) -> str:
        """Return string representation of GraphSpec."""
        return f"Name={self.name}\nInput_spec:\n{self.input_spec.describe()}Output_spec:\n{self.output_spec.describe()}"

    def __repr__(self) -> str:
        """Return representation of GraphSpec."""
        return self.__str__()

    @cached_property
    def _contiguous_input_indices(self) -> tuple[int, ...]:
        """Resolve layout rules once in the graph's fixed tensor order.

        Returns:
            Flat input indices requiring contiguous storage. Tensor identities and strides
            can change on each call, so only the indices belong to the graph.
        """
        rules = self.input_spec.input_tensor_rules
        return tuple(
            index
            for index, (locator, _) in enumerate(self.input_spec.tensor_data)
            if locator in rules and rules[locator][0].contiguous
        )

    def _apply_input_layout(self, flat: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Apply layout rules without allocating an alias map for ordinary decode calls.

        Args:
            flat: Live tensors in recorded input order.

        Returns:
            The original tuple when no copy is needed, otherwise the prepared inputs.
        """
        for index in self._contiguous_input_indices:
            if not flat[index].is_contiguous():
                return self._convert_strided_inputs(flat)
        return flat

    def _convert_strided_inputs(self, flat: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        """Convert each distinct tensor at most once.

        Args:
            flat: Live inputs with at least one required layout conversion.

        Returns:
            Prepared inputs with all references to the same tensor kept together.
        """
        indices = self._contiguous_input_indices
        # Check the whole call because an unmarked argument may alias a marked cache tensor.
        # Distinct tensors can use contiguous() directly, which returns existing contiguous inputs.
        identities = tuple(map(id, flat))
        if len(set(identities)) == len(flat):
            prepared = list(flat)
            for index in indices:
                prepared[index] = flat[index].contiguous()
            return tuple(prepared)

        converted: dict[int, torch.Tensor] = {}
        for index in indices:
            tensor = flat[index]
            identity = identities[index]
            if identity not in converted and not tensor.is_contiguous():
                converted[identity] = tensor.contiguous()
        return tuple(converted.get(identity, tensor) for identity, tensor in zip(identities, flat, strict=True))

    @cached_property
    def _shared_input_dimensions(self) -> dict[Locator, tuple[int, DynamicDim]]:
        """Index shared axes once for the graph's fixed adapter rules, ranks and explicit shapes.

        A group can declare its dimension on a later input. Collect declarations before
        assigning them to members. Observed bounds can still change during recording.

        Returns:
            Normalized axes and explicit dimensions for the participating tensor paths.
        """
        rules = self.input_spec.input_tensor_rules
        dimensions: dict[int, DynamicDim] = {}
        for locator, (rule, group) in rules.items():
            if group in dimensions or rule.infer_shape_only or rule.axis is None:
                continue
            definition = self.get_shape_definition(locator)
            if definition is None or not -len(definition) <= rule.axis < len(definition):
                continue
            dimension = definition[rule.axis]
            if isinstance(dimension, DynamicDim):
                dimensions[group] = dimension

        if not dimensions:
            return {}

        shared = {}
        for locator, spec in self.input_spec.tensor_data:
            entry = rules.get(locator)
            if entry is None:
                continue
            rule, group = entry
            rank = len(spec.shape)
            if rule.infer_shape_only or rule.axis is None or not -rank <= rule.axis < rank:
                continue
            if group in dimensions:
                shared[locator] = (rule.axis % rank, dimensions[group])
        return shared

    @cached_property
    def _output_reconstruction(self) -> OutputReconstruction | None:
        """Prepare once for this graph's fixed template; rebuild lazily after checkpoint loading.

        Aliased outputs need current caller-owned objects, so they retain locator reconstruction.
        The recipe stores neither the source template nor tensor results from previous calls.
        """
        if self.forward_effects_spec.output_input_aliases:
            return None
        return OutputReconstruction.prepare(self.output_spec, self.forward_effects_spec.output_template)


def _binding_names(locators: Iterable[Locator], kind: Literal["input", "state"]) -> dict[Locator, str]:
    """Keep distinct access paths addressable when they produce the same backend name.

    Traversal visits mapping entries before attributes, so payload["bias"] keeps its original
    name and payload.bias gets a suffix. Reserve all original names first so a suffix cannot
    take the name of another entry such as payload["bias_attr"].

    Args:
        locators: Input or mutation paths in recorded order.
        kind: Backend binding prefix.

    Returns:
        Unique names keyed by the full access path, including the access type at each step.
    """
    names = {locator: format_tensor_name(locator.path, kind) for locator in locators}
    reserved = set(names.values())
    used: set[str] = set()
    for locator, name in names.items():
        if name in used:
            is_attribute = any(access == ObjectType.USER_TYPE for _, access in locator.path_iter())
            base = f"{name}_attr" if is_attribute else name
            name = base
            index = 2
            while name in reserved:
                name = f"{base}_{index}"
                index += 1
            names[locator] = name
            reserved.add(name)
        used.add(name)
    return names
