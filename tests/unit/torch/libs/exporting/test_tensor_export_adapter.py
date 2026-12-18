# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for adapting structured module calls to flat tensors."""

import copy
import functools
from abc import ABC, abstractmethod
from collections import OrderedDict, UserDict, namedtuple
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from aitune.exceptions import AITuneUserInputError
from aitune.torch.libs.exporting import TensorExportAdapter
from aitune.torch.module.forward_effects_spec import ForwardEffectsSpec, InputMutation, InputMutationKind
from aitune.torch.module.locator import Locator
from aitune.torch.utils.tensor import format_tensor_name
from tests.utilities.helpers import make_graph_spec, make_recorded_graph_spec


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


@dataclass
class PayloadState:
    """Input wrapper for a nested payload."""

    payload: object


class UserDictSubclass(UserDict):
    """User-defined subclass of UserDict."""

    scale: int


class ListSubclass(list):
    """User-defined subclass of list."""

    scale: int


class DictSubclass(dict):
    """User-defined subclass of dict."""

    scale: int


class MappingStateModule(torch.nn.Module):
    """Read a tensor from a nested mapping."""

    def forward(self, x, state):
        """Run the toy model with the recorded input structure.

        Args:
            x: Input tensor for the recorded call.
            state: Caller-owned state updated in place.

        Returns:
            Model output for the current inputs.
        """
        return x + state.payload["bias"]


class AbstractExportState(ABC):
    """Base class for structured test inputs with abstract state."""

    @abstractmethod
    def __init__(self, bias: torch.Tensor, counts: list[int]):
        """Keep the state shared by implementations of this input type.

        Args:
            bias: Tensor used as the projected input bias.
            counts: Mutable list of call counters.
        """
        self.bias = bias
        self.counts = counts


class DictionaryExportState(AbstractExportState):
    """Dictionary-backed state for export reconstruction tests."""

    def __init__(self, bias: torch.Tensor, counts: list[int]):
        """Initialize the dictionary-backed export state.

        Args:
            bias: Tensor used as the projected input bias.
            counts: Mutable list of call counters.
        """
        super().__init__(bias, counts)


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


def test_adapter_reconstructs_ordered_mapping_nested_in_dataclass():
    """Rebuild an ordered mapping inside a dataclass."""
    x = torch.ones(2)
    state = PayloadState(OrderedDict(bias=torch.full((2,), 3.0)))
    adapter, _ = make_adapter(MappingStateModule(), ((x, state), {}))
    replacement_bias = torch.full((2,), 5.0)

    torch.testing.assert_close(adapter(x, replacement_bias), (x + replacement_bias,))


def test_adapter_preserves_slots_inherited_by_dataclass():
    """Preserve slots inherited by a dataclass input."""

    class SlottedState:
        __slots__ = ("scale",)

    @dataclass
    class State(SlottedState):
        bias: torch.Tensor

        def __post_init__(self):
            """Initialize tensor state stored by the base class."""
            self.scale = 2

    class ReadState(torch.nn.Module):
        def forward(self, x, state):
            """Run the toy model with the recorded input structure.

            Args:
                x: Input tensor for the recorded call.
                state: Caller-owned state updated in place.

            Returns:
                Model output for the current inputs.
            """
            return x * state.scale + state.bias

    x = torch.ones(2)
    adapter, _ = make_adapter(ReadState(), ((x, State(torch.zeros(2))), {}))
    replacement_bias = torch.full((2,), 5.0)

    torch.testing.assert_close(adapter(x, replacement_bias), (x * 2 + replacement_bias,))


class StatelessScale(float):
    """A scale with no storage for instance attributes."""

    __slots__ = ()


@pytest.mark.parametrize("scale", [np.float64(2.5), StatelessScale(2.5)], ids=["numpy", "empty-slots"])
def test_adapter_preserves_stateless_scalar_subclasses(scale):
    """Keep the recorded scalar type and value when rebuilding a dataclass.

    Args:
        scale: Scalar stored in the recorded state.
    """

    class ScaleInput(torch.nn.Module):
        """Read a scalar from the reconstructed state."""

        def forward(self, x, state):
            """Apply the recorded scale to the current tensor.

            Args:
                x: Current input tensor.
                state: Dataclass containing the scale.

            Returns:
                Scaled input tensor.
            """
            assert type(state.payload) is type(scale)
            return x * float(state.payload)

    adapter, _ = make_adapter(ScaleInput(), ((torch.ones(2), PayloadState(scale)), {}))
    current = torch.tensor([2.0, 4.0])
    torch.testing.assert_close(adapter(current), (current * 2.5,))


@pytest.mark.parametrize("use_slots", [False, True], ids=["instance-dict", "inherited-slot"])
def test_adapter_rejects_scalar_subclass_with_mutable_attributes_during_preparation(use_slots):
    """Reject a scalar subclass with mutable instance state.

    Args:
        use_slots: Store the mutable history in an inherited slot or the instance dictionary.
    """

    class Count(int):
        history: list[int]

    class SlottedCount(float):
        __slots__ = ("history",)
        history: list[int]

    class InheritedCount(SlottedCount):
        __slots__ = ()

    class ReadHistory(torch.nn.Module):
        def forward(self, x, state):
            """Run the toy model with the recorded input structure.

            Args:
                x: Input tensor for the recorded call.
                state: Caller-owned state updated in place.

            Returns:
                Model output for the current inputs.
            """
            state.payload.history.append(1)
            return x * len(state.payload.history)

    count = InheritedCount(2) if use_slots else Count(2)
    count.history = []
    x = torch.ones(2)
    with pytest.raises(AITuneUserInputError, match=r"Cannot reconstruct export input.*Count"):
        make_adapter(ReadHistory(), ((x, PayloadState(count)), {}))
    assert count.history == []


def parse_decimal(value):
    # A Python function exercises a different allocation path from the supported int class.
    """Parse a decimal value through a standalone callable.

    Args:
        value: String containing decimal digits.

    Returns:
        The supplied value converted to an integer.
    """
    return int(value)


@pytest.mark.parametrize("callback", [parse_decimal, functools.partial(int, base=10)], ids=["function", "partial"])
def test_adapter_rejects_unsupported_callable_allocation_during_preparation(callback):
    """Reject a callable that cannot be rebuilt before tracing.

    Args:
        callback: Callable stored in the recorded input.
    """

    class ReadCallback(torch.nn.Module):
        def forward(self, x, state):
            """Apply the callable stored on the input state.

            Args:
                x: Input tensor for the recorded call.
                state: Caller-owned state updated in place.

            Returns:
                Model output for the current inputs.
            """
            return x * state.payload("2")

    with pytest.raises(AITuneUserInputError, match=r"Cannot reconstruct export input"):
        make_adapter(ReadCallback(), ((torch.ones(2), PayloadState(callback)), {}))


def test_adapter_replaces_tensor_through_public_alias_of_private_container():
    """Replace a tensor through an alias to a private container."""

    class State:
        def __init__(self, bias):
            """Store the caller-provided bias tensor.

            Args:
                bias: Tensor used as the projected input bias.
            """
            self._cache = [bias]
            self.cache = self._cache

    class ReadCache(torch.nn.Module):
        def forward(self, x, state):
            """Read the tensor exposed through the cache alias.

            Args:
                x: Input tensor for the recorded call.
                state: Caller-owned state updated in place.

            Returns:
                Model output for the current inputs.
            """
            if state._cache is not state.cache:
                raise RuntimeError("Cache aliases must refer to the same list")
            return x + state.cache[0]

    Locator.register_user_type(State)
    try:
        x = torch.ones(2)
        adapter, _ = make_adapter(ReadCache(), ((x, State(torch.zeros(2))), {}))
        replacement_bias = torch.full((2,), 5.0)

        torch.testing.assert_close(adapter(x, replacement_bias), (x + replacement_bias,))
    finally:
        Locator.unregister_user_type(State)


def test_adapter_preserves_additional_attributes_on_namedtuple_subclass():
    """Restore extra attributes on a named tuple subclass."""

    class Payload(namedtuple("Payload", "bias")):  # noqa: SLOT002 - Extra attributes require an instance dictionary.
        scale: int

    class ReadPayload(torch.nn.Module):
        def forward(self, x, state):
            """Run the toy model with the recorded input structure.

            Args:
                x: Input tensor for the recorded call.
                state: Caller-owned state updated in place.

            Returns:
                Model output for the current inputs.
            """
            return x * state.payload.scale + state.payload.bias

    payload = Payload(torch.zeros(2))
    payload.scale = 2
    x = torch.ones(2)
    adapter, _ = make_adapter(ReadPayload(), ((x, PayloadState(payload)), {}))
    replacement_bias = torch.full((2,), 5.0)

    torch.testing.assert_close(adapter(x, replacement_bias), (x * 2 + replacement_bias,))


def test_adapter_replaces_tensor_in_user_dict_nested_in_dataclass():
    """Replace a tensor in a UserDict nested in a dataclass."""
    x = torch.ones(2)
    state = PayloadState(UserDict(bias=torch.zeros(2)))
    adapter, _ = make_adapter(MappingStateModule(), ((x, state), {}))
    replacement_bias = torch.full((2,), 5.0)

    torch.testing.assert_close(adapter(x, replacement_bias), (x + replacement_bias,))


@pytest.mark.parametrize("container_type", [dict, OrderedDict, list, UserDict])
def test_restore_applies_custom_assignment_once(container_type):
    """Replay the stored tensor and constant without applying the setter again.

    Args:
        container_type: Base container whose assignment the application customizes.
    """

    class DoubleOnWrite(container_type):
        """Double each assigned value before storing it."""

        def __setitem__(self, key, value):
            """Double a tensor or scalar before storing it.

            Args:
                key: Storage index or mapping key.
                value: Value assigned by the caller.
            """
            super().__setitem__(key, value * 2)

    class UpdateState(torch.nn.Module):
        """Update caller state without returning its stored tensor."""

        def forward(self, x, state):
            """Write a feature and its scale.

            Args:
                x: Feature supplied by the caller.
                state: Mutable container with custom assignment.

            Returns:
                An independent output tensor.
            """
            state[0] = x
            state[1] = 3
            return x + 1

    entries = [0, 0] if container_type is list else {}
    model = UpdateState()
    sample = ((torch.ones(2), DoubleOnWrite(entries)), {})
    graph = make_recorded_graph_spec(model, sample)
    adapter = TensorExportAdapter(model, sample, graph)
    x = torch.full((2,), 5.0)
    actual, expected = DoubleOnWrite(entries), DoubleOnWrite(entries)
    result = graph.restore_outputs(adapter(x), {"x": x, "state": actual})
    torch.testing.assert_close(result, model(x, expected))
    torch.testing.assert_close(actual[0], expected[0])
    assert actual[1] == expected[1] == 6
    if isinstance(actual, OrderedDict):
        assert tuple(actual) == (0, 1)


@pytest.mark.parametrize("container_type", [dict, list, UserDict])
@pytest.mark.parametrize("slots", [False, True], ids=["instance-dict", "slot"])
def test_adapter_rejects_transformed_container_attributes(container_type, slots):
    """Reject attribute reads that would transform a flat input a second time.

    Args:
        container_type: Container with a public tensor attribute.
        slots: Store the attribute in a slot instead of the instance dictionary.
    """

    class ScaledAttribute(container_type):
        """Expose twice the stored bias through attribute access."""

        if slots:
            __slots__ = ("bias",)

        def __getattribute__(self, name):
            """Read the requested attribute.

            Args:
                name: Attribute to read.

            Returns:
                Twice the stored bias or the original value for other attributes.
            """
            value = super().__getattribute__(name)
            return value * 2 if name == "bias" else value

    class ReadBias(torch.nn.Module):
        """Read a tensor attribute from a container."""

        def forward(self, state):
            """Read the logical bias.

            Args:
                state: Container holding the bias tensor.

            Returns:
                Bias after the container applies its transformation.
            """
            return state.bias

    state = ScaledAttribute()
    state.bias = torch.ones(2)
    model = ReadBias()
    sample = ((state,), {})
    graph = make_graph_spec(model.forward, sample, model(state))
    with pytest.raises(AITuneUserInputError, match=r"ScaledAttribute.*state\.bias"):
        TensorExportAdapter(model, sample, graph)


def test_adapter_rejects_transformed_mapping_reads():
    """Reject a mapping whose read would apply the same transformation twice."""

    class ScaledDict(dict):
        """Store half of each tensor and restore its logical value on read."""

        def __getitem__(self, key):
            """Return the logical value of a stored tensor."""
            return super().__getitem__(key) * 2

        def __setitem__(self, key, value):
            """Store the inverse of the read transformation."""
            super().__setitem__(key, value / 2)

    payload = ScaledDict()
    payload["bias"] = torch.full((2,), 2.0)
    state = PayloadState(payload)
    x = torch.zeros(2)
    model = MappingStateModule()
    sample = ((x, state), {})
    graph = make_graph_spec(model.forward, sample, model(x, state))

    with pytest.raises(AITuneUserInputError, match=r'ScaledDict.*state\.payload\["bias"\].*__getitem__'):
        TensorExportAdapter(model, sample, graph)


def test_adapter_rejects_transformed_list_reads():
    """Reject a list that returns a different tensor with the same values."""

    class CopyOnRead(list):
        """Isolate reads from the stored tensor."""

        def __getitem__(self, index):
            """Copy the selected tensor."""
            return super().__getitem__(index).clone()

    model = IncrementState()
    sample = ((torch.ones(2), CopyOnRead([torch.zeros(2)])), {})
    graph = make_graph_spec(model.forward, sample)
    with pytest.raises(AITuneUserInputError, match=r"CopyOnRead.*state\[0\].*__getitem__"):
        TensorExportAdapter(model, sample, graph)


def test_adapter_preserves_pass_through_mapping_reads():
    """Allow custom accessors that return the stored tensor unchanged."""

    class PassThroughDict(dict):
        """Expose the underlying dictionary entries directly."""

        def __getitem__(self, key):
            """Return the stored object."""
            return super().__getitem__(key)

    x = torch.ones(2)
    state = PayloadState(PassThroughDict(bias=torch.zeros(2)))
    adapter, _ = make_adapter(MappingStateModule(), ((x, state), {}))
    replacement = torch.full((2,), 3.0)
    torch.testing.assert_close(adapter(x, replacement), (x + replacement,))


@pytest.mark.parametrize("payload_type", [list, dict, UserDict, ListSubclass, DictSubclass])
def test_adapter_exports_builtin_containers_and_subclasses(payload_type):
    """Export built-in containers and preserve their subclass identity.

    Args:
        payload_type: Container type used for the recorded input.
    """

    class ReadPayload(torch.nn.Module):
        def forward(self, state):
            """Run the toy model with the recorded input structure.

            Args:
                state: Caller-owned state updated in place.

            Returns:
                Model output for the current inputs.
            """
            assert type(state.payload) is payload_type
            return state.payload[0] * getattr(state.payload, "scale", 1)

    original = torch.ones(2)
    entries = [original] if issubclass(payload_type, list) else {0: original}
    payload = payload_type(entries)
    scale = 1
    if isinstance(payload, (ListSubclass, DictSubclass)):
        scale = payload.scale = 2
    adapter, _ = make_adapter(ReadPayload(), ((PayloadState(payload),), {}))

    exported = torch.export.export(adapter, (original,), strict=False).module()
    replacement = torch.full((2,), 3.0)
    torch.testing.assert_close(exported(replacement), (replacement * scale,))


@pytest.mark.parametrize("strict", [False, True])
def test_adapter_exports_nested_mapping_entries_in_user_dict_subclass(strict):
    """Export tensors stored in nested entries of a UserDict subclass.

    Args:
        strict: Whether to include non-tensor values in graph matching.
    """

    class ReadNestedBias(torch.nn.Module):
        def forward(self, x, state):
            """Run the toy model with the recorded input structure.

            Args:
                x: Input tensor for the recorded call.
                state: Caller-owned state updated in place.

            Returns:
                Model output for the current inputs.
            """
            return x + state.payload["nested"]["bias"] * state.payload.scale

    payload = UserDictSubclass({"nested": {"bias": torch.zeros(2)}})
    payload.scale = 2
    x = torch.ones(2)
    adapter, _ = make_adapter(ReadNestedBias(), ((x, PayloadState(payload)), {}))
    replacement_bias = torch.full((2,), 5.0)

    torch.testing.assert_close(adapter(x, replacement_bias), (x + replacement_bias * 2,))
    exported = torch.export.export(adapter, (x, replacement_bias), strict=strict).module()
    torch.testing.assert_close(exported(x, replacement_bias), (x + replacement_bias * 2,))
    assert payload.scale == 2
    torch.testing.assert_close(payload["nested"]["bias"], torch.zeros(2))


def test_adapter_replaces_recorded_class_level_tensor_attribute():
    """Replace a recorded tensor stored on the class."""

    class State:
        bias = torch.zeros(2)

        def __init__(self):
            """Store the caller-provided bias tensor."""
            self.counts = [0]

    Locator.register_user_type(State)
    try:
        x = torch.ones(2)
        adapter, _ = make_adapter(StructuredStateModule(), ((x, State()), {}))
        replacement_bias = torch.full((2,), 5.0)

        torch.testing.assert_close(adapter(x, replacement_bias), (x + replacement_bias,))
        torch.testing.assert_close(State.bias, torch.zeros(2))
    finally:
        Locator.unregister_user_type(State)


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("payload_type", [UserDict, UserDictSubclass], ids=["user-dict", "subclass"])
def test_adapter_distinguishes_user_dict_tensor_key_from_scalar_attribute(strict, payload_type):
    """Keep a tensor entry separate from an attribute with the same name.

    Args:
        strict: Whether to include non-tensor values in graph matching.
        payload_type: Container type used for the recorded input.
    """

    class ReadBias(torch.nn.Module):
        def forward(self, x, state):
            """Run the toy model with the recorded input structure.

            Args:
                x: Input tensor for the recorded call.
                state: Caller-owned state updated in place.

            Returns:
                Model output for the current inputs.
            """
            return x + state.payload["bias"] * state.payload.bias

    payload = payload_type(bias=torch.zeros(2))
    vars(payload)["bias"] = 2
    x = torch.ones(2)
    adapter, _ = make_adapter(ReadBias(), ((x, PayloadState(payload)), {}))
    replacement_bias = torch.full((2,), 5.0)

    torch.testing.assert_close(adapter(x, replacement_bias), (x + replacement_bias * 2,))
    exported = torch.export.export(adapter, (x, replacement_bias), strict=strict).module()
    torch.testing.assert_close(exported(x, replacement_bias), (x + replacement_bias * 2,))
    assert vars(payload)["bias"] == 2


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("payload_type", [UserDict, UserDictSubclass], ids=["user-dict", "subclass"])
def test_adapter_preserves_alias_to_user_dict_backing_dictionary(strict, payload_type):
    """Preserve identity of an alias to the UserDict backing dictionary.

    Args:
        strict: Whether to include non-tensor values in graph matching.
        payload_type: Container type used for the recorded input.
    """

    class UpdateBias(torch.nn.Module):
        def forward(self, x, state):
            """Replace the mapping tensor and read it through its alias.

            Args:
                x: Input tensor for the recorded call.
                state: Caller-owned state updated in place.

            Returns:
                Model output for the current inputs.
            """
            state.payload["bias"] = state.payload["bias"] + x
            return state.payload.alias["bias"]

    payload = payload_type(bias=torch.zeros(2))
    vars(payload)["alias"] = payload.data
    x = torch.ones(2)
    adapter, _ = make_adapter(UpdateBias(), ((x, PayloadState(payload)), {}))
    replacement_bias = torch.full((2,), 5.0)

    for _ in range(2):
        torch.testing.assert_close(adapter(x, replacement_bias), (replacement_bias + x,))
    exported = torch.export.export(adapter, (x, replacement_bias), strict=strict).module()
    for _ in range(2):
        torch.testing.assert_close(exported(x, replacement_bias), (replacement_bias + x,))
    assert vars(payload)["alias"] is payload.data
    torch.testing.assert_close(payload["bias"], torch.zeros(2))
