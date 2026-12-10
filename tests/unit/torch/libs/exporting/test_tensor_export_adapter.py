# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for adapting structured module calls to flat tensors."""

import copy
import functools
from abc import ABC, abstractmethod
from collections import OrderedDict, UserDict, namedtuple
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
    bias: torch.Tensor
    counts: list[int]


@dataclass
class PayloadState:
    payload: object


class UserDictSubclass(UserDict):
    scale: int


class ListSubclass(list):
    scale: int


class DictSubclass(dict):
    scale: int


class MappingStateModule(torch.nn.Module):
    def forward(self, x, state):
        return x + state.payload["bias"]


class AbstractExportState(ABC):
    @abstractmethod
    def __init__(self, bias: torch.Tensor, counts: list[int]):
        pass


class DictionaryExportState(AbstractExportState):
    def __init__(self, bias: torch.Tensor, counts: list[int]):
        self.bias = bias
        self.counts = counts


class StructuredStateModule(torch.nn.Module):
    def forward(self, x, state):
        state.counts[0] += 1
        return x + state.bias * state.counts[0]


class OpaqueTensorState:
    def __init__(self):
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
    class SlottedState:
        __slots__ = ("scale", "__dict__")

        def __init__(self):
            self.scale = 2.0

    class DerivedState(SlottedState):
        __slots__ = ()

    class ReadState(torch.nn.Module):
        def forward(self, x, state):
            return x * state.scale

    # Checking only the concrete class would miss the inherited scale slot and
    # reconstruct an object without the state its forward method needs.
    with pytest.raises(AITuneUserInputError, match=r"Cannot reconstruct export input.*DerivedState"):
        make_adapter(ReadState(), ((torch.ones(2), DerivedState()), {}))


def test_adapter_rejects_unrecorded_tensors_in_opaque_input_objects():
    # This type is not registered with Locator, so its tensor is absent from the
    # flat input contract. Treating it as a constant would freeze sample state.
    state = OpaqueTensorState()

    with pytest.raises(AITuneUserInputError, match=r"\('state', 'bias'\).*absent from the graph input specification"):
        make_adapter(StructuredStateModule(), ((torch.ones(2), state), {}))


def test_adapter_preserves_shared_mutable_state_without_sharing_it_between_calls():
    @dataclass
    class SharedState:
        counts: list[int]
        alias: list[int]

    class UseSharedState(torch.nn.Module):
        def forward(self, x, state):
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
    x = torch.ones(2)
    state = PayloadState(OrderedDict(bias=torch.full((2,), 3.0)))
    adapter, _ = make_adapter(MappingStateModule(), ((x, state), {}))
    replacement_bias = torch.full((2,), 5.0)

    torch.testing.assert_close(adapter(x, replacement_bias), (x + replacement_bias,))


def test_adapter_preserves_slots_inherited_by_dataclass():
    class SlottedState:
        __slots__ = ("scale",)

    @dataclass
    class State(SlottedState):
        bias: torch.Tensor

        def __post_init__(self):
            self.scale = 2

    class ReadState(torch.nn.Module):
        def forward(self, x, state):
            return x * state.scale + state.bias

    x = torch.ones(2)
    adapter, _ = make_adapter(ReadState(), ((x, State(torch.zeros(2))), {}))
    replacement_bias = torch.full((2,), 5.0)

    torch.testing.assert_close(adapter(x, replacement_bias), (x * 2 + replacement_bias,))


def test_adapter_rejects_scalar_subclass_with_mutable_attributes_during_preparation():
    class Count(int):
        history: list[int]

    class ReadHistory(torch.nn.Module):
        def forward(self, x, state):
            state.payload.history.append(1)
            return x * len(state.payload.history)

    count = Count(2)
    count.history = []
    x = torch.ones(2)
    with pytest.raises(AITuneUserInputError, match=r"Cannot reconstruct export input.*Count"):
        make_adapter(ReadHistory(), ((x, PayloadState(count)), {}))
    assert count.history == []


def parse_decimal(value):
    # A Python function exercises a different allocation path from the supported int class.
    return int(value)


@pytest.mark.parametrize("callback", [parse_decimal, functools.partial(int, base=10)], ids=["function", "partial"])
def test_adapter_rejects_unsupported_callable_allocation_during_preparation(callback):
    class ReadCallback(torch.nn.Module):
        def forward(self, x, state):
            return x * state.payload("2")

    with pytest.raises(AITuneUserInputError, match=r"Cannot reconstruct export input"):
        make_adapter(ReadCallback(), ((torch.ones(2), PayloadState(callback)), {}))


def test_adapter_replaces_tensor_through_public_alias_of_private_container():
    class State:
        def __init__(self, bias):
            self._cache = [bias]
            self.cache = self._cache

    class ReadCache(torch.nn.Module):
        def forward(self, x, state):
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
    class Payload(namedtuple("Payload", "bias")):  # noqa: SLOT002 - Extra attributes require an instance dictionary.
        scale: int

    class ReadPayload(torch.nn.Module):
        def forward(self, x, state):
            return x * state.payload.scale + state.payload.bias

    payload = Payload(torch.zeros(2))
    payload.scale = 2
    x = torch.ones(2)
    adapter, _ = make_adapter(ReadPayload(), ((x, PayloadState(payload)), {}))
    replacement_bias = torch.full((2,), 5.0)

    torch.testing.assert_close(adapter(x, replacement_bias), (x * 2 + replacement_bias,))


def test_adapter_replaces_tensor_in_user_dict_nested_in_dataclass():
    x = torch.ones(2)
    state = PayloadState(UserDict(bias=torch.zeros(2)))
    adapter, _ = make_adapter(MappingStateModule(), ((x, state), {}))
    replacement_bias = torch.full((2,), 5.0)

    torch.testing.assert_close(adapter(x, replacement_bias), (x + replacement_bias,))


@pytest.mark.parametrize("payload_type", [list, dict, UserDict, ListSubclass, DictSubclass])
def test_adapter_exports_builtin_containers_and_subclasses(payload_type):
    class ReadPayload(torch.nn.Module):
        def forward(self, state):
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
    class ReadNestedBias(torch.nn.Module):
        def forward(self, x, state):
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
    class State:
        bias = torch.zeros(2)

        def __init__(self):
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
    class ReadBias(torch.nn.Module):
        def forward(self, x, state):
            return x + state.payload["bias"] * state.payload.bias

    payload = payload_type(bias=torch.zeros(2))
    payload.bias = 2
    x = torch.ones(2)
    adapter, _ = make_adapter(ReadBias(), ((x, PayloadState(payload)), {}))
    replacement_bias = torch.full((2,), 5.0)

    torch.testing.assert_close(adapter(x, replacement_bias), (x + replacement_bias * 2,))
    exported = torch.export.export(adapter, (x, replacement_bias), strict=strict).module()
    torch.testing.assert_close(exported(x, replacement_bias), (x + replacement_bias * 2,))
    assert payload.bias == 2


@pytest.mark.parametrize("strict", [False, True])
@pytest.mark.parametrize("payload_type", [UserDict, UserDictSubclass], ids=["user-dict", "subclass"])
def test_adapter_preserves_alias_to_user_dict_backing_dictionary(strict, payload_type):
    class UpdateBias(torch.nn.Module):
        def forward(self, x, state):
            state.payload["bias"] = state.payload["bias"] + x
            return state.payload.alias["bias"]

    payload = payload_type(bias=torch.zeros(2))
    payload.alias = payload.data
    x = torch.ones(2)
    adapter, _ = make_adapter(UpdateBias(), ((x, PayloadState(payload)), {}))
    replacement_bias = torch.full((2,), 5.0)

    for _ in range(2):
        torch.testing.assert_close(adapter(x, replacement_bias), (replacement_bias + x,))
    exported = torch.export.export(adapter, (x, replacement_bias), strict=strict).module()
    for _ in range(2):
        torch.testing.assert_close(exported(x, replacement_bias), (replacement_bias + x,))
    assert payload.alias is payload.data
    torch.testing.assert_close(payload["bias"], torch.zeros(2))
