# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that an application-defined input can grow across exported calls."""

import pickle
from collections import OrderedDict
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import onnx
import pytest
import torch
from torch import nn

from aitune.exceptions import AITuneUserInputError
from aitune.torch.dynamic_shapes import BatchDim, DynamicDim, DynamicShapes
from aitune.torch.libs.exporting import ONNXExporter, TorchExporter, prepare_tensor_export
from aitune.torch.libs.exporting.dynamic_shapes import build_dynamic_shapes
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import InputAdapter, Locator, ObjectType, StructureData, TensorInputRule
from aitune.torch.module.recording_module import RecordingModule
from aitune.torch.module.sample_metadata import GraphKey, SampleMetadata
from tests.utilities.helpers import make_graph_spec, update_input_spec


class FeatureHistory:
    """Keep the per-stream tensors between forward calls."""

    def __init__(self) -> None:
        """Start without any streams."""
        self.streams: list[torch.Tensor] = []


class AccumulateFeatures(nn.Module):
    """Initialize or extend two feature streams on each call."""

    def forward(self, chunk: torch.Tensor, history: FeatureHistory) -> tuple[torch.Tensor, FeatureHistory]:
        """Append features to the history and return their sum.

        Args:
            chunk: The features to append.
            history: Mutable input holding the streams.

        Returns:
            The sum of both streams and the original history object.
        """
        if not history.streams:
            history.streams.extend([chunk + 1, chunk * 2])
        else:
            history.streams[0] = torch.cat((history.streams[0], chunk + 1), dim=1)
            history.streams[1] = torch.cat((history.streams[1], chunk * 2), dim=1)
        return history.streams[0] + history.streams[1], history


def _describe(port: Locator, history: FeatureHistory) -> tuple[int, tuple[TensorInputRule, ...]]:
    """Tie the sequence axes of the two streams.

    Args:
        port: Absolute path to the history input.
        history: History whose streams are being recorded.

    Returns:
        The number of streams and a rule for each recorded stream.
    """
    rules = tuple(
        TensorInputRule(
            Locator((*port.path_iter(), ("streams", ObjectType.USER_TYPE), (index, ObjectType.SEQUENCE))),
            axis=1,
        )
        for index in range(len(history.streams))
    )
    return len(history.streams), rules


def _effect(history: FeatureHistory, before: StructureData) -> int | None:
    """Record how many streams forward created.

    Args:
        history: The history after forward.
        before: The number of streams before forward.

    Returns:
        The number of new paths, or None if the structure stayed the same.
    """
    assert isinstance(before, int)
    return len(history.streams) - before or None


def _replay(history: FeatureHistory, count: StructureData) -> None:
    """Reserve stream slots for the compiled tensor updates.

    Args:
        history: History to update in place.
        count: The number of new stream paths to create.
    """
    assert isinstance(count, int)
    history.streams.extend(torch.empty(0) for _ in range(count))


@pytest.fixture
def feature_history_adapter():
    """Register the history adapter for the duration of a test.

    Yields:
        Control while the adapter is registered.
    """
    Locator.register_user_type(
        FeatureHistory,
        only_tensors=True,
        input_adapter=InputAdapter(
            "example.feature-history.v1",
            describe=_describe,
            snapshot=lambda history: len(history.streams),
            effect=_effect,
            replay=_replay,
        ),
    )
    try:
        yield
    finally:
        Locator.unregister_user_type(FeatureHistory)


def test_tensor_values_dispatch_matches_recording_with_nested_inputs():
    """Combine a custom tensor shortcut with ordinary traversal and strict arguments."""
    history = FeatureHistory()
    history.streams = [torch.ones(1, 2, 4), torch.ones(1, 2, 4)]
    adapter = InputAdapter("example.feature-history.v1", _describe, tensor_values=lambda item: tuple(item.streams))
    Locator.register_user_type(FeatureHistory, only_tensors=True, input_adapter=adapter)
    try:
        inputs = {"payload": {"history": history, "token": torch.ones(1)}, "mode": "decode"}
        recorded = SampleMetadata.from_inputs(inputs, strict=True)
        assert GraphKey.from_inputs(inputs, strict=True) == recorded.graph_key
        history.streams[1] = torch.ones(1, 2, 4, 1)
        assert GraphKey.from_inputs(inputs, strict=True) != recorded.graph_key
    finally:
        Locator.unregister_user_type(FeatureHistory)


@pytest.mark.usefixtures("feature_history_adapter")
def test_nested_adapter_keeps_mapping_order_aliases_and_axis_rules():
    """Collect both sibling paths to a nested adapter and skip an ancestor cycle."""
    history = FeatureHistory()
    history.streams = [torch.ones(2, 2, 4)]
    inputs: OrderedDict[str, object] = OrderedDict(left=history, right=history)
    inputs["owner"] = inputs
    metadata = SampleMetadata.from_inputs(inputs, strict=True, batch_size=2)
    assert [locator.path for locator, *_ in metadata.input_structures] == ["left", "right"]
    assert [locator.path for locator, _ in metadata.tensor_data] == [
        ("left", "streams", 0),
        ("right", "streams", 0),
    ]
    history.streams = [torch.ones(3, 3, 4)]
    metadata.update_shapes_seen(SampleMetadata.from_inputs(inputs, strict=True, batch_size=3))
    for _, spec in metadata.tensor_data:
        assert spec.shape == ["batch0", "dim1", 4]
    ((root, mapping),) = metadata.ordered_mappings
    assert root.depth == 0
    assert mapping.keys == ("left", "right", "owner")
    assert metadata.container_types == {(root, OrderedDict)}


@pytest.mark.usefixtures("feature_history_adapter")
def test_export_replays_structure_and_shares_non_batch_axes(tmp_path: Path) -> None:
    """Verify exported calls grow a restored history and share the sequence dimension.

    Args:
        tmp_path: Temporary directory for recorded samples.
    """
    model = AccumulateFeatures()
    recorder = RecordingModule(model, "feature-history", cache_dir_resolver=lambda: tmp_path)
    first = torch.ones(2, 2, 3, 4)
    following = torch.full((2, 1, 3, 4), 2.0)
    history = FeatureHistory()
    recorder(first, history)
    recorder(following, history)
    recorder(following, history)
    prefill, decode = recorder.graph_specs

    restored_inputs = SampleMetadata.from_dict(decode.input_spec.to_dict())
    assert restored_inputs == decode.input_spec
    assert restored_inputs.input_tensor_rules == decode.input_spec.input_tensor_rules

    shapes = build_dynamic_shapes(decode)
    assert shapes is not None
    _, left, right = shapes["flat_inputs"]
    assert left[1] is right[1]
    assert (left[1].min, left[1].max) == (2, 3)

    history = FeatureHistory()
    for graph, chunk, calls in ((prefill, first, 1), (decode, following, 2)):
        sample = ((chunk, history), {})
        exported = TorchExporter().export(model, sample, graph).exported_program.module()
        restored = GraphSpec.from_dict(pickle.loads(pickle.dumps(graph.to_dict())))
        arguments = {"chunk": chunk, "history": history}
        for _ in range(calls):
            result, returned = restored.restore_outputs(exported(*restored.prepare_inputs(arguments)), arguments)
            assert returned is history
            torch.testing.assert_close(result, history.streams[0] + history.streams[1])
    expected = torch.cat((first, following, following), dim=1)
    torch.testing.assert_close(history.streams[0], expected + 1)
    torch.testing.assert_close(history.streams[1], 2 * expected)


@pytest.mark.usefixtures("feature_history_adapter")
def test_adapter_metadata_ignores_mapping_insertion_order():
    """Select one graph for equivalent adapter entries in different dictionary orders."""
    first, second = FeatureHistory(), FeatureHistory()
    left = SampleMetadata.from_inputs({"states": {"a": first, "b": second}})
    right = SampleMetadata.from_inputs({"states": {"b": second, "a": first}})
    assert left == right
    assert hash(left) == hash(right)
    assert len({left, right}) == 1


@pytest.mark.usefixtures("feature_history_adapter")
@pytest.mark.parametrize("axis", [None, 1], ids=["clear-axis", "different-group-scope"])
def test_nested_adapters_cannot_override_a_stream_rule(axis: int | None):
    """Reject a nested rule that would replace the history's shared sequence axis.

    Args:
        axis: The nested adapter omits the axis or assigns it to its own local group.
    """

    class Streams(list):
        """Expose a separate adapter on the history's stream list."""

    def describe(port: Locator, streams: Streams):
        first = Locator((*port.path_iter(), (0, ObjectType.SEQUENCE)))
        return len(streams), (TensorInputRule(first, axis=axis),)

    history = FeatureHistory()
    history.streams = Streams([torch.ones(2, 2, 4), torch.zeros(2, 2, 4)])
    Locator.register_user_type(Streams, input_adapter=InputAdapter("example.streams.v1", describe=describe))
    try:
        with pytest.raises(AITuneUserInputError, match=r"history\.streams\[0\]"):
            SampleMetadata.from_inputs({"history": history}, batch_size=2)
    finally:
        Locator.unregister_user_type(Streams)


@pytest.mark.usefixtures("feature_history_adapter")
def test_aliased_histories_keep_separate_rule_groups_after_reload():
    """Allow separate paths to the same tensors and preserve each path's shared axis."""
    history = FeatureHistory()
    history.streams = [torch.ones(2, 2, 4), torch.zeros(2, 2, 4)]
    inputs = {"left": history, "right": history}
    metadata = SampleMetadata.from_inputs(inputs, batch_size=2)
    history.streams = [torch.ones(3, 3, 4), torch.zeros(3, 3, 4)]
    metadata.update_shapes_seen(SampleMetadata.from_inputs(inputs, batch_size=3))

    restored = SampleMetadata.from_dict(metadata.to_dict())
    assert all(spec.shape == ["batch0", "dim1", 4] for spec in restored.tensor_specs)
    groups = [restored.input_tensor_rules[path][1] for path, _ in restored.tensor_data]
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    assert groups[0] != groups[2]


class LazyHistory:
    """Expose the initial None as a leaf during recording."""

    def __init__(self):
        """Start with an uninitialized stream and a temporary tensor."""
        self.streams = None
        self.pending = torch.ones(2)
        self.ready = False


def test_lazy_stream_replay_keeps_current_tensor_through_aliases(tmp_path: Path):
    """Keep the live tensor when a recorded leaf becomes a list under two input paths.

    Args:
        tmp_path: Directory for recorded samples.
    """

    class InitializeStream(nn.Module):
        """Create a stream and clear the temporary tensor."""

        def forward(self, chunk, histories):
            """Initialize the shared history through its first alias.

            Args:
                chunk: Features for the new stream.
                histories: Two references to the same history.

            Returns:
                The tensor installed in the new stream.
            """
            history = histories[0]
            history.streams = [chunk + 1]
            history.pending = None
            history.ready = True
            return history.streams[0]

    adapter = InputAdapter(
        "example.lazy-history.v1",
        describe=lambda path, history: (history.streams is not None, ()),
        snapshot=lambda history: history.streams is None,
        effect=lambda history, empty: True if empty and history.streams is not None else None,
        replay=lambda history, effect: setattr(history, "streams", [None]),
    )
    Locator.register_user_type(
        LazyHistory, only_tensors=True, mutation_fields=("streams", "ready"), input_adapter=adapter
    )
    try:
        recorder = RecordingModule(InitializeStream(), "lazy-history", cache_dir_resolver=lambda: tmp_path)
        recorded = LazyHistory()
        recorder(torch.ones(2), [recorded, recorded])
        (graph,) = recorder.graph_specs

        current = LazyHistory()
        chunk = torch.full((2,), 10.0)
        live_tensor = chunk + 1
        result = graph.restore_outputs((live_tensor,), {"chunk": chunk, "histories": [current, current]})
        assert current.streams is not None
        assert current.streams[0] is result is live_tensor
        assert current.pending is None
        assert current.ready is True
    finally:
        Locator.unregister_user_type(LazyHistory)


@pytest.mark.usefixtures("feature_history_adapter")
def test_structure_replay_uses_surviving_input_alias(tmp_path: Path):
    """Create new paths through a surviving alias when forward removes the last alias.

    Args:
        tmp_path: Directory for recorded samples.
    """

    class InitializeSurvivingAlias(nn.Module):
        """Remove one alias and initialize the same object through another path."""

        def forward(self, chunk, states):
            """Initialize the surviving history.

            Args:
                chunk: Tensor to save in the history.
                states: Two aliases to one caller-owned history.

            Returns:
                The new tensor stored through the surviving alias.
            """
            states["b"] = None
            states["a"].streams.append(chunk + 1)
            return states["a"].streams[0]

    recorder = RecordingModule(InitializeSurvivingAlias(), "aliased-history", cache_dir_resolver=lambda: tmp_path)
    chunk = torch.ones(2)
    recorded = FeatureHistory()
    recorder(chunk, {"a": recorded, "b": recorded})
    (graph,) = recorder.graph_specs
    history = FeatureHistory()
    states = {"a": history, "b": history}
    result = graph.restore_outputs((chunk + 1,), {"chunk": chunk, "states": states})
    assert states["a"] is history
    assert states["b"] is None
    assert len(history.streams) == 1
    assert history.streams[0] is result
    torch.testing.assert_close(result, chunk + 1)


@pytest.mark.usefixtures("feature_history_adapter")
@pytest.mark.parametrize("configured_stream", [0, 1], ids=["explicit-first", "inherited-first"])
def test_recording_rejects_unequal_shared_stream_lengths(tmp_path: Path, configured_stream: int):
    """Reject unequal in-range lengths before forward changes either stream.

    Args:
        tmp_path: Directory for recorded samples.
        configured_stream: Stream declaring the shared dimension.
    """
    length = DynamicDim("history_length", min=2, max=8)
    recorder = RecordingModule(
        AccumulateFeatures(),
        "shared-history",
        dynamic_shapes={("history", "streams", configured_stream): (2, length, 3, 4)},
        cache_dir_resolver=lambda: tmp_path,
    )
    history = FeatureHistory()
    history.streams = [torch.ones(2, 2, 3, 4), torch.ones(2, 3, 3, 4)]

    with pytest.raises(AITuneUserInputError, match="history_length.*must have the same size"):
        recorder(torch.ones(2, 1, 3, 4), history)
    assert [stream.shape[1] for stream in history.streams] == [2, 3]


@pytest.mark.usefixtures("feature_history_adapter")
def test_bounded_export_keeps_user_axis_independent_of_shared_history(tmp_path: Path):
    """Keep the chunk length independent when its name matches a generated history dimension.

    Args:
        tmp_path: Directory for recorded samples.
    """
    model = AccumulateFeatures()
    length = DynamicDim("aitune_shared_axis_0", min=2, max=6)
    recorder = RecordingModule(
        model, "history", dynamic_shapes={"chunk": (2, length, 4)}, cache_dir_resolver=lambda: tmp_path
    )
    for size in (4, 5):
        history = FeatureHistory()
        history.streams = [torch.ones(2, size, 4), torch.zeros(2, size, 4)]
        recorder(torch.ones(2, 2, 4), history)

    (graph,) = recorder.graph_specs
    sample = recorder.samples_for_graph_spec(graph)[0]
    result = TorchExporter(use_dynamic=False).export(model, sample, graph)
    assert result.dynamic_shapes is not None
    chunk, left, right = result.dynamic_shapes["flat_inputs"]
    assert chunk[1].__name__ == length.name
    assert left[1] is right[1]
    assert left[1].__name__ != length.name

    # Exercise an unseen chunk length with a different, valid history length.
    tokens = torch.ones(2, 3, 4)
    history = FeatureHistory()
    history.streams = [torch.ones(2, 5, 4), torch.zeros(2, 5, 4)]
    expected, _ = model(tokens, deepcopy(history))
    arguments = {"chunk": tokens, "history": history}
    outputs = result.exported_program.module()(*graph.prepare_inputs(arguments))
    actual, _ = graph.restore_outputs(outputs, arguments)
    torch.testing.assert_close(actual, expected)


@pytest.mark.usefixtures("feature_history_adapter")
@pytest.mark.parametrize("use_dynamic", [True, False], ids=["dynamic-hints", "bounded"])
def test_shared_axes_reserve_names_declared_on_later_inputs(use_dynamic: bool):
    """Keep independent histories separate when a later input reserves both generated names.

    Args:
        use_dynamic: Export inferred axes with dynamic hints or recorded bounds.
    """
    left, right = FeatureHistory(), FeatureHistory()
    left.streams = [torch.ones(2, 3, 4)]
    right.streams = [torch.ones(2, 3, 4)]
    graph = make_graph_spec(lambda left, right, x: None, ((left, right, torch.ones(2, 3, 4)), {}))
    left.streams = [torch.ones(2, 5, 4)]
    right.streams = [torch.ones(2, 5, 4)]
    update_input_spec(graph, ((left, right, torch.ones(2, 5, 4)), {}))
    batch = BatchDim("aitune_shared_axis_0", min=1, max=4)
    length = DynamicDim("aitune_shared_axis_1", min=2, max=6)
    width = DynamicDim("aitune_shared_axis_0_1", min=3, max=8)
    graph.dynamic_shapes = {"x": (batch, length, width)}

    shapes = build_dynamic_shapes(graph, use_dynamic=use_dynamic)
    assert shapes is not None
    first, second, explicit = shapes["flat_inputs"]
    assert explicit[0].__name__ == batch.name
    assert first[1].__name__ != second[1].__name__
    assert {first[1].__name__, second[1].__name__}.isdisjoint({batch.name, length.name, width.name})


@pytest.mark.usefixtures("feature_history_adapter")
def test_shared_dimensions_stay_scoped_to_each_history_after_reload():
    """Resolve declarations on different streams without mixing adapter-local groups."""
    left, right = FeatureHistory(), FeatureHistory()
    left.streams = [torch.ones(2, 3, 4), torch.zeros(2, 3, 4)]
    right.streams = [torch.ones(2, 5, 4), torch.zeros(2, 5, 4)]
    graph = make_graph_spec(lambda left, right: None, ((left, right), {}))
    short = DynamicDim("short", min=1, max=6)
    long = DynamicDim("long", min=4, max=12)
    graph.dynamic_shapes = {
        ("left", "streams", 1): (2, short, 4),
        ("right", "streams", 0): (2, long, 4),
    }

    left_first, _, _, right_last = graph.input_spec.tensor_data
    assert graph.get_shared_input_dimension(left_first[0]) == (1, short)
    assert graph.get_shared_input_dimension(right_last[0]) == (1, long)
    restored = GraphSpec.from_dict(pickle.loads(pickle.dumps(graph.to_dict())))
    left_first, _, _, right_last = restored.input_spec.tensor_data
    assert restored.get_effective_input_shapes(*right_last) == ([2, 4, 4], [2, 12, 4], [2, 12, 4])
    assert restored.get_effective_input_shapes(*left_first) == ([2, 1, 4], [2, 6, 4], [2, 6, 4])


@pytest.mark.usefixtures("feature_history_adapter")
def test_shared_dimension_keeps_unconfigured_axes_inferred(tmp_path: Path):
    """Propagate only the configured axis while retaining later batch observations.

    Args:
        tmp_path: Directory for recorded samples.
    """
    sequence = DynamicDim("history_length", min=2, max=8)
    batch = BatchDim("batch", min=1, max=4)
    recorder = RecordingModule(
        AccumulateFeatures(),
        "shared-history",
        dynamic_shapes={("history", "streams", 0): (batch, sequence, 3, 4)},
        cache_dir_resolver=lambda: tmp_path,
    )
    for batch_size, length in ((2, 2), (3, 3)):
        history = FeatureHistory()
        history.streams = [torch.ones(batch_size, length, 3, 4), torch.ones(batch_size, length, 3, 4)]
        recorder(torch.ones(batch_size, 1, 3, 4), history)
        # Query between observations so a cached override cannot freeze the inferred batch bounds.
        (graph,) = recorder.graph_specs
        right = graph.input_spec.tensor_data[-1]
        assert graph.get_effective_input_shapes(*right)[2] == [batch_size, 8, 3, 4]
    (graph,) = recorder.graph_specs
    left, right = graph.input_spec.tensor_data[1:]
    assert graph.get_effective_input_shapes(*left) == ([1, 2, 3, 4], [4, 8, 3, 4], [4, 8, 3, 4])
    assert graph.get_effective_input_shapes(*right) == ([2, 2, 3, 4], [3, 8, 3, 4], [3, 8, 3, 4])
    shapes = build_dynamic_shapes(graph)
    assert shapes is not None
    assert shapes["flat_inputs"][1][1] is shapes["flat_inputs"][2][1]


@pytest.mark.parametrize("include_missing", [False, True], ids=["infer-only", "also-missing"])
def test_explicit_shape_requires_an_initialized_stream(tmp_path: Path, include_missing: bool):
    """Distinguish empty streams from missing paths until a populated stream is recorded.

    Args:
        tmp_path: Directory for recorded samples.
        include_missing: Also configure a path that never appears in the input.
    """

    def describe(port: Locator, history: FeatureHistory):
        count, rules = _describe(port, history)
        if history.streams[0].numel() == 0:
            rules = tuple(replace(rule, infer_shape_only=True) for rule in rules)
        return count, rules

    path = ("history", "streams", 0)
    definition = (2, DynamicDim("length", min=1, max=6), 3, 4)
    shapes: DynamicShapes = {path: definition}
    if include_missing:
        shapes[("history", "streams", 2)] = definition
    recorder = RecordingModule(
        AccumulateFeatures(), "lazy-history", dynamic_shapes=shapes, cache_dir_resolver=lambda: tmp_path
    )
    adapter = InputAdapter("example.lazy-streams.v1", describe=describe)
    Locator.register_user_type(FeatureHistory, only_tensors=True, input_adapter=adapter)
    try:
        history = FeatureHistory()
        history.streams = [torch.empty(0), torch.empty(0)]
        chunk = torch.ones(2, 1, 3, 4)
        recorder(chunk, history)
        with pytest.raises(AITuneUserInputError, match="infer_shape_only") as error:
            recorder.validate_dynamic_shape_paths_recorded()
        assert repr(path) in str(error.value)
        assert ("did not match any recorded tensor" in str(error.value)) == include_missing

        recorder(chunk, history)
        empty, initialized = recorder.graph_specs
        assert empty.dynamic_shapes == {}
        assert initialized.dynamic_shapes == {path: definition}
        if include_missing:
            with pytest.raises(AITuneUserInputError, match="did not match any recorded tensor") as error:
                recorder.validate_dynamic_shape_paths_recorded()
            assert repr(("history", "streams", 2)) in str(error.value)
            assert repr(path) not in str(error.value)
        else:
            recorder.validate_dynamic_shape_paths_recorded()
    finally:
        Locator.unregister_user_type(FeatureHistory)


@pytest.mark.parametrize("use_dynamic", [True, False], ids=["dynamic-hints", "bounded"])
def test_export_keeps_infer_only_stream_independent(tmp_path: Path, use_dynamic: bool) -> None:
    """Keep an infer-only stream independent even when its rule specifies the same axis and group.

    Args:
        tmp_path: Directory for recorded samples.
        use_dynamic: Export inferred axes with dynamic hints or recorded bounds.
    """

    class JoinStreams(nn.Module):
        """Concatenate streams whose lengths can differ."""

        def forward(self, history: FeatureHistory) -> torch.Tensor:
            """Join streams along the sequence axis.

            Args:
                history: Streams to concatenate.

            Returns:
                Features from both streams in order.
            """
            return torch.cat(history.streams, dim=1)

    def describe(port: Locator, history: FeatureHistory) -> tuple[int, tuple[TensorInputRule, ...]]:
        count, (first, second) = _describe(port, history)
        return count, (first, replace(second, infer_shape_only=True))

    adapter = InputAdapter("example.independent-streams.v1", describe=describe)
    Locator.register_user_type(FeatureHistory, only_tensors=True, input_adapter=adapter)
    try:
        recorder = RecordingModule(JoinStreams(), "independent-streams", cache_dir_resolver=lambda: tmp_path)
        for length in (2, 3):
            history = FeatureHistory()
            history.streams = [torch.ones(2, length, 4), torch.ones(2, length + 2, 4)]
            recorder(history)
        (graph,) = recorder.graph_specs
        shapes = build_dynamic_shapes(graph, use_dynamic=use_dynamic)
    finally:
        Locator.unregister_user_type(FeatureHistory)

    assert shapes is not None
    left, right = shapes["flat_inputs"]
    assert (left[1].min, left[1].max) == (2, 3)
    assert right[1] is not left[1]
    if use_dynamic:
        assert right[1] is torch.export.Dim.DYNAMIC
    else:
        assert (right[1].min, right[1].max) == (4, 5)


@pytest.mark.parametrize("alias_chunk", [False, True], ids=["separate-chunk", "aliased-chunk"])
def test_contiguous_conversion_preserves_tensor_aliases(alias_chunk: bool) -> None:
    """Keep writes visible through every reference to the same converted tensor.

    Args:
        alias_chunk: Whether the unmarked chunk also references the shared stream tensor.
    """

    def describe(port: Locator, history: FeatureHistory) -> tuple[int, tuple[TensorInputRule, ...]]:
        count, rules = _describe(port, history)
        return count, tuple(replace(rule, contiguous=True) for rule in rules)

    adapter = InputAdapter("example.contiguous-streams.v1", describe=describe)
    Locator.register_user_type(FeatureHistory, only_tensors=True, input_adapter=adapter)
    try:
        model = AccumulateFeatures()
        shared = torch.zeros(2, 4, 3).transpose(1, 2)
        chunk = shared if alias_chunk else shared.clone()
        history = FeatureHistory()
        history.streams = [shared, shared]
        sample = ((chunk, history), {})
        graph = make_graph_spec(model.forward, sample)
        exported = prepare_tensor_export(model, sample, graph)
        arguments = {"chunk": chunk, "history": history}
        prepared_chunk, left, right = graph.prepare_inputs(arguments)

        assert exported.flat_inputs[1] is exported.flat_inputs[2]
        assert left.is_contiguous()
        assert left is right
        if alias_chunk:
            assert prepared_chunk is left
        else:
            assert prepared_chunk is chunk
        left.add_(1)
        torch.testing.assert_close(right, torch.ones_like(shared))
        _, next_left, next_right = graph.prepare_inputs(arguments)
        assert next_left is next_right
        torch.testing.assert_close(next_left, torch.zeros_like(shared))

        # Layout rules survive reload. Which inputs alias depends on the current call.
        restored = GraphSpec.from_dict(graph.to_dict())
        separate = shared.clone()
        history.streams = [separate, shared.contiguous()]
        new_chunk, new_left, new_right = restored.prepare_inputs({"chunk": separate, "history": history})
        assert new_chunk is new_left
        assert new_left.is_contiguous()
        assert new_right is history.streams[1]
        assert new_right is not new_left
    finally:
        Locator.unregister_user_type(FeatureHistory)


@pytest.mark.usefixtures("feature_history_adapter")
def test_export_sample_expands_both_shared_streams(tmp_path: Path):
    """Keep both streams the same length when only one declares the shared dimension.

    Args:
        tmp_path: Directory for recorded samples.
    """
    model = AccumulateFeatures()
    length = DynamicDim("history_length", min=1, max=6)
    recorder = RecordingModule(
        model,
        "singleton-history",
        dynamic_shapes={("history", "streams", 0): (2, length, 3, 4)},
        cache_dir_resolver=lambda: tmp_path,
    )
    chunk = torch.ones(2, 1, 3, 4)
    history = FeatureHistory()
    history.streams = [torch.ones_like(chunk), torch.zeros_like(chunk)]
    # Forward grows the history. Keep the original one-step sample for export.
    recorder(chunk, deepcopy(history))
    (graph,) = recorder.graph_specs

    prepared = prepare_tensor_export(model, ((chunk, history), {}), graph)
    prepared_chunk, left, right = prepared.flat_inputs
    assert left.shape == right.shape == (2, 2, 3, 4)
    assert prepared_chunk.shape == (2, 1, 3, 4)
    assert all(stream.shape == (2, 1, 3, 4) for stream in history.streams)


@pytest.mark.usefixtures("feature_history_adapter")
@pytest.mark.parametrize(
    ("vary_batch", "length_name", "batch_name"),
    [
        pytest.param(False, "history_length", "batch", id="single-sample"),
        pytest.param(True, "history_length", "batch", id="varying-batch"),
        # Reserve both the inferred batch name for stream 1 and its first suffix.
        pytest.param(True, "input_history_streams_1_dim_0", "input_history_streams_1_dim_0_2", id="name-collision"),
    ],
)
def test_legacy_onnx_export_preserves_shared_stream_length(
    tmp_path: Path, vary_batch: bool, length_name: str, batch_name: str
):
    """Keep the inherited length symbolic and preserve any inferred batch axis.

    Args:
        tmp_path: Directory for recorded samples and the exported ONNX model.
        vary_batch: Record a second batch size to exercise independently inferred axes.
        length_name: Configured sequence dimension shared by both streams.
        batch_name: Configured batch dimension on the first stream.
    """
    model = AccumulateFeatures()
    length = DynamicDim(length_name, min=1, max=6)
    batch = BatchDim(batch_name, min=1, max=4)
    recorder = RecordingModule(
        model,
        "legacy-history",
        dynamic_shapes={("history", "streams", 0): (batch, length, 3, 4)},
        cache_dir_resolver=lambda: tmp_path,
    )

    def sample(batch_size: int) -> tuple[torch.Tensor, FeatureHistory]:
        history = FeatureHistory()
        history.streams = [torch.ones(batch_size, 2, 3, 4), torch.zeros(batch_size, 2, 3, 4)]
        return torch.ones(batch_size, 1, 3, 4), history

    # Both streams have the same fixed observation. Only the first declares a dynamic length.
    recorder(*sample(2))
    if vary_batch:
        recorder(*sample(3))
    (graph,) = recorder.graph_specs
    exporter = ONNXExporter(tmp_path / "history.onnx", use_dynamo=False)
    exported = onnx.load(exporter.export(model, (sample(2), {}), graph))

    _, left, right = exported.graph.input
    left_dims = left.type.tensor_type.shape.dim
    right_dims = right.type.tensor_type.shape.dim
    assert left_dims[0].dim_param == batch.name
    assert left_dims[1].dim_param == right_dims[1].dim_param == length.name
    if vary_batch:
        assert right_dims[0].dim_param
        assert right_dims[0].dim_param not in {length.name, batch.name}
