# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that an application-defined input can grow across exported calls."""

import pickle
from pathlib import Path

import pytest
import torch
from torch import nn

from aitune.torch.libs.exporting import TorchExporter
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import InputAdapter, Locator, ObjectType, StructureData, TensorInputRule
from aitune.torch.module.recording_module import RecordingModule
from aitune.torch.module.sample_metadata import SampleMetadata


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


@pytest.mark.usefixtures("feature_history_adapter")
def test_export_replays_new_paths_after_graph_round_trip(tmp_path: Path) -> None:
    """Verify that exported inference creates missing paths on the caller's input.

    Args:
        tmp_path: Temporary directory for recorded samples.
    """
    model = AccumulateFeatures()
    recorder = RecordingModule(model, "feature-history", cache_dir_resolver=lambda: tmp_path)
    chunk = torch.ones(2, 2, 3, 4)
    recorder(chunk, FeatureHistory())
    (graph,) = recorder.graph_specs

    history = FeatureHistory()
    sample = ((chunk, history), {})
    exported = TorchExporter().export(model, sample, graph).exported_program.module()
    restored = GraphSpec.from_dict(pickle.loads(pickle.dumps(graph.to_dict())))
    arguments = {"chunk": chunk, "history": history}
    flat_inputs = restored.input_spec.flatten_tensors(arguments)
    result, returned = restored.restore_outputs(exported(*flat_inputs), arguments)

    assert returned is history
    left, right = history.streams
    torch.testing.assert_close(left, chunk + 1)
    torch.testing.assert_close(right, chunk * 2)
    torch.testing.assert_close(result, left + right)


@pytest.mark.usefixtures("feature_history_adapter")
def test_adapter_metadata_ignores_mapping_insertion_order():
    """Select one graph for equivalent adapter entries in different dictionary orders."""
    first, second = FeatureHistory(), FeatureHistory()
    left = SampleMetadata.from_inputs({"states": {"a": first, "b": second}})
    right = SampleMetadata.from_inputs({"states": {"b": second, "a": first}})
    assert left == right
    assert hash(left) == hash(right)
    assert len({left, right}) == 1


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
