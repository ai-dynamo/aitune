# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contains GraphSpec which represents a graph specification."""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Literal, cast

from aitune.torch.dynamic_shapes import BatchDim, DynamicShapes, ShapeDefinition
from aitune.torch.module.forward_effects_spec import ForwardEffectsSpec, InputMutation, TensorMutationPolicy
from aitune.torch.module.forward_signature import ForwardInputPath, ForwardSignature
from aitune.torch.module.locator import Locator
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
        observed_output_shapes: Maps input shape tuples in recorded tensor order to output shapes by locator.
            A value of None means the same input shapes produced different output shapes.
    """

    name: str
    input_spec: SampleMetadata
    output_spec: SampleMetadata
    forward_signature: ForwardSignature
    forward_effects_spec: ForwardEffectsSpec
    dynamic_shapes: DynamicShapes = field(default_factory=dict)
    post_input_spec: SampleMetadata | None = None
    observed_output_shapes: dict[tuple[tuple[int, ...], ...], dict[Locator, tuple[int, ...]] | None] = field(
        default_factory=dict, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        """Preserve the input and output shapes from the first forward call.

        Recording creates the graph spec from that call. Later forward calls use
        update_shapes_seen() to merge new observations into the shape bounds.
        """
        if not self.observed_output_shapes:
            self._record_output_shapes(self.input_spec, self.output_spec)

    @staticmethod
    def tensor_name(locator: Locator, spec: TensorSpec, kind: Literal["input", "output"]) -> str:
        """Use original graph tensor names when available, otherwise derive them from Python paths."""
        return spec.name if spec.name is not None else format_tensor_name(locator.path, kind)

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
        self._record_output_shapes(inputs_metadata, outputs_metadata)

    def get_recorded_output_shapes(
        self, args: tuple, kwargs: dict[str, Any]
    ) -> Mapping[Locator, tuple[int, ...]] | None:
        """Return exact output shapes for a recorded input shape with an unambiguous result."""
        if not self.observed_output_shapes:
            return None
        arguments = self.forward_signature.normalize(args, kwargs).arguments
        input_shapes = tuple(tuple(tensor.shape) for tensor in self.input_spec.flatten_tensors(arguments))
        return self.observed_output_shapes.get(input_shapes)

    def extra_tensor_mutations(self) -> tuple[InputMutation, ...]:
        """Return changed input tensors appended to the graph outputs."""
        return self.forward_effects_spec.extra_tensor_mutations(len(self.output_spec.tensor_data))

    def output_names(self) -> tuple[str, ...]:
        """Return names for user outputs followed by internal state outputs."""
        user_names = tuple(format_tensor_name(locator.path, "output") for locator, _ in self.output_spec.tensor_data)
        state_names = tuple(
            format_tensor_name(mutation.locator.path, "state") for mutation in self.extra_tensor_mutations()
        )
        return user_names + state_names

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

    def get_effective_input_shapes(
        self, locator: Locator, tensor_spec: TensorSpec
    ) -> tuple[list[int], list[int], list[int]]:
        """Return the minimum, optimal, and maximum shapes to use for compilation.

        An explicit user definition takes precedence. Otherwise, use the recorded TensorSpec bounds with its maximum
        shape as the optimal shape.
        """
        definition = self.get_shape_definition(locator)
        if definition is None:
            return tensor_spec.min_shape[:], tensor_spec.max_shape[:], tensor_spec.max_shape[:]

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

    def get_effective_output_shapes(self, tensor_spec: TensorSpec) -> tuple[list[int], list[int]]:
        """Return output bounds using the effective logical input batch range.

        Explicit input definitions take precedence over recorded input bounds.
        Known output batch axes follow the range shared by all batched inputs;
        other dimensions retain their observed bounds. Recorded metadata is unchanged.
        """
        min_shape, max_shape = tensor_spec.min_shape[:], tensor_spec.max_shape[:]
        ranges = tuple(self._iter_batch_size_ranges(normalized=True))
        if ranges:
            min_batch = max(minimum for minimum, _ in ranges)
            max_batch = min(maximum for _, maximum in ranges)
            if min_batch > max_batch:
                raise ValueError(f"Graph {self.name!r} inputs have no shared logical batch range")
            for axis, multiplier in tensor_spec.get_batch_axis_multipliers().items():
                min_shape[axis] = min_batch * multiplier
                max_shape[axis] = max_batch * multiplier
        return min_shape, max_shape

    def _iter_batch_size_ranges(self, normalized: bool = False) -> Iterator[tuple[int, int]]:
        """Yield batch ranges from explicit definitions or inferred metadata."""
        for locator, tensor_spec in self.input_spec.tensor_data:
            definition = self.get_shape_definition(locator)
            if definition is not None:
                for dimension in definition:
                    if isinstance(dimension, BatchDim):
                        yield dimension.min, dimension.max
                continue

            for axis, multiplier in tensor_spec.get_batch_axis_multipliers().items():
                multiplier = multiplier if normalized else 1
                yield tensor_spec.min_shape[axis] // multiplier, tensor_spec.max_shape[axis] // multiplier

    def get_max_batch_size(self, normalized: bool = False) -> int:
        """Get max batch size from input spec.

        Args:
            normalized: Flag to normalize the batch size against the global batch size.
        """
        return max((max_size for _, max_size in self._iter_batch_size_ranges(normalized)), default=1)

    def get_min_batch_size(self) -> int | None:
        """Get min batch size from input spec."""
        return min((min_size for min_size, _ in self._iter_batch_size_ranges()), default=None)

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
            "observed_output_shapes": self.observed_output_shapes,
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
            observed_output_shapes=data.get("observed_output_shapes", {}),
        )

    def __str__(self) -> str:
        """Return string representation of GraphSpec."""
        return f"Name={self.name}\nInput_spec:\n{self.input_spec.describe()}Output_spec:\n{self.output_spec.describe()}"

    def __repr__(self) -> str:
        """Return representation of GraphSpec."""
        return self.__str__()

    def _record_output_shapes(self, inputs: SampleMetadata, outputs: SampleMetadata) -> None:
        """Keep concrete shape pairs separately from the per-axis bounds used for compilation."""
        if any(spec.shape != spec.min_shape or spec.shape != spec.max_shape for spec in inputs.tensor_specs):
            return
        if any(spec.shape != spec.min_shape or spec.shape != spec.max_shape for spec in outputs.tensor_specs):
            return
        inputs_by_path = dict(inputs.tensor_data)
        key = tuple(tuple(inputs_by_path[locator].min_shape) for locator, _ in self.input_spec.tensor_data)
        output_shapes = {locator: tuple(spec.min_shape) for locator, spec in outputs.tensor_data}
        if self.observed_output_shapes.setdefault(key, output_shapes) != output_shapes:
            self.observed_output_shapes[key] = None

    @cached_property
    def _output_reconstruction(self) -> OutputReconstruction | None:
        """Prepare once for this graph's fixed template; rebuild lazily after checkpoint loading.

        Aliased outputs need current caller-owned objects, so they retain locator reconstruction.
        The recipe stores neither the source template nor tensor results from previous calls.
        """
        if self.forward_effects_spec.output_input_aliases:
            return None
        return OutputReconstruction.prepare(self.output_spec, self.forward_effects_spec.output_template)
