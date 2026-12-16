# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for adapting structured module calls to flat tensors."""

import copy
import functools
from abc import ABC, abstractmethod
from dataclasses import dataclass

import pytest
import torch

from aitune.exceptions import AITuneUserInputError
from aitune.torch.libs.exporting import TensorExportAdapter
from aitune.torch.module.forward_effects_spec import ForwardEffectsSpec, InputMutation, InputMutationKind
from aitune.torch.module.locator import Locator
from aitune.torch.utils.tensor import format_tensor_name
from tests.utilities.helpers import make_graph_spec


def require_kwargs(forward):
    @functools.wraps(forward)
    def wrapper(self, *args, **kwargs):
        if args:
            raise TypeError("arguments must remain keyword arguments")
        return forward(self, **kwargs)

    return wrapper


class NestedModule(torch.nn.Module):
    def forward(self, x, state):
        return {"sum": x + state["bias"], "nested": (x * 2,)}


class KeywordModule(torch.nn.Module):
    @require_kwargs
    def forward(self, x):
        return x + 1


class IncrementState(torch.nn.Module):
    def forward(self, x, state):
        state[0] += 1
        return x * state[0]


@dataclass
class ExportState:
    """Tensor bias and mutable counters used in input reconstruction."""

    bias: torch.Tensor
    counts: list[int]


class AbstractExportState(ABC):
    """Base class for structured test inputs with abstract state."""

    @abstractmethod
    def __init__(self, bias: torch.Tensor, counts: list[int]):
        """Keep the state shared by implementations of this input type.

        Args:
            bias: Tensor used as the projected input bias.
            counts: Mutable list of call counters.
        """


class DictionaryExportState(AbstractExportState):
    """Dictionary-backed state for export reconstruction tests."""

    def __init__(self, bias: torch.Tensor, counts: list[int]):
        """Initialize the dictionary-backed export state.

        Args:
            bias: Tensor used as the projected input bias.
            counts: Mutable list of call counters.
        """
        super().__init__(bias, counts)
        self.bias = bias
        self.counts = counts


class StructuredStateModule(torch.nn.Module):
    """Read and mutate the recorded structured input."""

    def forward(self, x, state):
        """Run the toy model with the recorded input structure.

        Args:
            x: Input tensor for the recorded call.
            state: Caller-owned state updated in place.

        Returns:
            Model output for the current inputs.
        """
        state.counts[0] += 1
        return x + state.bias * state.counts[0]


class OpaqueTensorState:
    """Test input whose tensor is hidden from recording."""

    def __init__(self):
        """Store a tensor in an object omitted from traversal."""
        self.bias = torch.ones(2)
        self.counts = [0]


def make_adapter(module, sample):
    call_sample = copy.deepcopy(sample)
    with torch.no_grad():
        output = module(*call_sample[0], **call_sample[1])
    graph_spec = make_graph_spec(module.forward, sample, output, strict=True)
    return TensorExportAdapter(module, sample, graph_spec), graph_spec


@pytest.fixture
def registered_dictionary_export_state():
    """Register the structured test input for the duration of a test.

    Yields:
        Control while the input type is registered.
    """
    Locator.register_user_type(DictionaryExportState)
    try:
        yield
    finally:
        Locator.unregister_user_type(DictionaryExportState)


def test_adapter_exports_nested_inputs_and_outputs_as_flat_tensors():
    module = NestedModule()
    x = torch.ones(2)
    bias = torch.full((2,), 3.0)
    sample = ((x, {"bias": bias, "label": "constant"}), {})
    adapter, graph_spec = make_adapter(module, sample)
    arguments = graph_spec.forward_signature.normalize(*sample).arguments

    flat_inputs = graph_spec.input_spec.flatten_tensors(arguments)
    exported = torch.export.export(adapter, flat_inputs, strict=True)
    flat_outputs = exported.module()(*flat_inputs)

    torch.testing.assert_close(flat_outputs, (x + bias, x * 2))


def test_adapter_preserves_keyword_call_layout_for_wrapped_modules():
    module = KeywordModule()
    x = torch.ones(2)
    adapter, _ = make_adapter(module, ((), {"x": x}))

    torch.testing.assert_close(adapter(x), (x + 1,))


def test_adapter_isolates_mutable_non_tensor_inputs_between_calls():
    module = IncrementState()
    x = torch.ones(2)
    adapter, _ = make_adapter(module, ((x, [0]), {}))

    first = adapter(x)
    second = adapter(x)

    torch.testing.assert_close(first[0], x)
    torch.testing.assert_close(second[0], x)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("state_type", [ExportState, DictionaryExportState], ids=["dataclass", "abc-dictionary"])
def test_adapter_exports_structured_inputs_without_copying_tensor_storage(
    strict, state_type, registered_dictionary_export_state
):
    """Export structured inputs without copying tensor storage.

    Args:
        strict: Whether to include non-tensor values in graph matching.
        state_type: Concrete state class used for this export case.
        registered_dictionary_export_state: Fixture that registers the dictionary-backed state type.
    """
    module = StructuredStateModule()
    x = torch.ones(2)
    state = state_type(torch.full((2,), 3.0), [0])
    adapter, _ = make_adapter(module, ((x, state), {}))

    exported = torch.export.export(adapter, (x, state.bias), strict=strict).module()
    replacement_x = torch.full((2,), 2.0)
    replacement_bias = torch.full((2,), 5.0)

    for _ in range(2):
        torch.testing.assert_close(adapter(replacement_x, replacement_bias), (replacement_x + replacement_bias,))
        torch.testing.assert_close(exported(replacement_x, replacement_bias), (replacement_x + replacement_bias,))
    assert state.counts == [0]
    torch.testing.assert_close(state.bias, torch.full((2,), 3.0))


def test_adapter_rejects_input_objects_with_inherited_slot_state():
    """Reject unsupported inputs with inherited slot state."""

    class SlottedState:
        __slots__ = ("scale", "__dict__")

        def __init__(self):
            """Store recorded state in an inherited slot."""
            self.scale = 2.0

    class DerivedState(SlottedState):
        __slots__ = ()

    class ReadState(torch.nn.Module):
        def forward(self, x, state):
            """Run the toy model with the recorded input structure.

            Args:
                x: Input tensor for the recorded call.
                state: Caller-owned state updated in place.

            Returns:
                Model output for the current inputs.
            """
            return x * state.scale

    # Checking only the concrete class would miss the inherited scale slot and
    # reconstruct an object without the state its forward method needs.
    with pytest.raises(AITuneUserInputError, match=r"Cannot reconstruct export input.*DerivedState"):
        make_adapter(ReadState(), ((torch.ones(2), DerivedState()), {}))


def test_adapter_rejects_unrecorded_tensors_in_opaque_input_objects():
    # This type is not registered with Locator, so its tensor is absent from the
    # flat input contract. Treating it as a constant would freeze sample state.
    """Reject tensors hidden from input recording."""
    state = OpaqueTensorState()

    with pytest.raises(AITuneUserInputError, match=r"\('state', 'bias'\).*absent from the graph input specification"):
        make_adapter(StructuredStateModule(), ((torch.ones(2), state), {}))


def test_adapter_preserves_shared_mutable_state_without_sharing_it_between_calls():
    """Keep aliases within each call and isolate state between calls."""

    @dataclass
    class SharedState:
        counts: list[int]
        alias: list[int]

    class UseSharedState(torch.nn.Module):
        def forward(self, x, state):
            """Run the toy model with the recorded input structure.

            Args:
                x: Input tensor for the recorded call.
                state: Caller-owned state updated in place.

            Returns:
                Model output for the current inputs.
            """
            state.counts[0] += 1
            return x * state.alias[0]

    counts = [0]
    state = SharedState(counts, counts)
    x = torch.ones(2)
    adapter, _ = make_adapter(UseSharedState(), ((x, state), {}))

    torch.testing.assert_close(adapter(x), (x,))
    torch.testing.assert_close(adapter(x), (x,))
    assert counts == [0]


def test_adapter_appends_mutated_tensor_state_to_graph_outputs():
    class UpdateState(torch.nn.Module):
        def forward(self, x, state):
            state[0].add_(x)
            return x * 2

    module = UpdateState()
    x = torch.ones(2)
    state = torch.zeros(2)
    sample = ((x, [state]), {})
    adapter, graph_spec = make_adapter(module, sample)
    state_locator = graph_spec.input_spec.tensor_data[1][0]
    graph_spec.forward_effects_spec = ForwardEffectsSpec(
        output_template=None,
        input_mutations=(InputMutation(state_locator, InputMutationKind.COPY_TENSOR, output_index=1),),
    )
    adapter = TensorExportAdapter(module, sample, graph_spec)

    flat_outputs = adapter(x, state)
    runtime_state = torch.zeros(2)
    arguments = graph_spec.forward_signature.normalize((x, [runtime_state]), {}).arguments
    result = graph_spec.restore_outputs(flat_outputs, arguments)

    torch.testing.assert_close(result, x * 2)
    assert arguments["state"][0] is runtime_state
    torch.testing.assert_close(runtime_state, x)
    assert graph_spec.output_names() == (
        format_tensor_name((), "output"),
        format_tensor_name(("state", 0), "state"),
    )


def test_adapter_restores_dataclass_inherited_slot_values():
    """Keep inherited non-field slots when rebuilding a dataclass input."""

    class SlottedState:
        __slots__ = ("scale",)

    @dataclass
    class State(SlottedState):
        bias: torch.Tensor

        def __post_init__(self):
            """Initialize state stored outside the dataclass fields."""
            self.scale = 2

    class ReadState(torch.nn.Module):
        def forward(self, x, state):
            """Read both dataclass fields and inherited slots.

            Args:
                x: Input tensor.
                state: Structured input containing bias and scale.

            Returns:
                The scaled input plus the current bias.
            """
            return x * state.scale + state.bias

    x = torch.ones(2)
    adapter, _ = make_adapter(ReadState(), ((x, State(torch.zeros(2))), {}))
    replacement = torch.full((2,), 5.0)
    torch.testing.assert_close(adapter(x, replacement), (x * 2 + replacement,))
