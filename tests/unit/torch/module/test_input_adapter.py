# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that an application-defined input can grow across exported calls."""

import pickle

import pytest
import torch
from torch import nn

from aitune.exceptions import AITuneUserInputError
from aitune.torch.libs.exporting import TorchExporter
from aitune.torch.libs.exporting.dynamic_shapes import build_dynamic_shapes
from aitune.torch.module.forward_effects_spec import ForwardEffectsSpec
from aitune.torch.module.locator import InputAdapter, Locator, ObjectType, TensorInputRule
from aitune.torch.module.recording_module import RecordingModule
from aitune.torch.module.sample_metadata import SampleMetadata


class FeatureHistory:
    def __init__(self):
        """Initialize an empty application-owned feature history.

        Args:
            None.

        Returns:
            None.
        """
        self.streams = []


class AccumulateFeatures(nn.Module):
    def forward(self, chunk, history):
        """Accumulate two feature streams and return their sum with the caller's history.

        Args:
            chunk: New features to append along the sequence axis.
            history: Caller-owned history whose two streams receive the computed features.

        Returns:
            The sum of both accumulated streams and the original history object.
        """
        if not history.streams:
            history.streams.extend([chunk + 1, chunk * 2])
        else:
            history.streams[0] = torch.cat((history.streams[0], chunk + 1), dim=1)
            history.streams[1] = torch.cat((history.streams[1], chunk * 2), dim=1)
        return history.streams[0] + history.streams[1], history


@pytest.fixture
def feature_history_adapter():
    """Register traversal and structural replay for the test history.

    Args:
        None.

    Yields:
        None, while FeatureHistory is registered; unregister the type after the test.
    """
    Locator.register_user_type(
        FeatureHistory,
        only_tensors=True,
        input_adapter=InputAdapter(
            "example.feature-history.v1",
            describe=_describe,
            snapshot=_snapshot,
            effect=_effect,
            replay=_replay,
        ),
    )
    try:
        yield
    finally:
        Locator.unregister_user_type(FeatureHistory)


@pytest.mark.usefixtures("feature_history_adapter")
def test_export_replays_structure_and_shares_non_batch_axes(tmp_path):
    """Check shared dimensions and structural replay through exported calls and graph serialization.

    Args:
        tmp_path: Temporary directory used for recorded samples and graph artifacts.

    Returns:
        None.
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

    shapes = build_dynamic_shapes(decode)
    assert shapes is not None
    _, left, right = shapes["flat_inputs"]
    assert left[1] is right[1]
    assert (left[1].min, left[1].max) == (2, 3)

    history = FeatureHistory()
    for graph, chunk, calls in ((prefill, first, 1), (decode, following, 2)):
        sample = ((chunk, history), {})
        exported = TorchExporter().export(model, sample, graph).exported_program.module()
        restored = pickle.loads(pickle.dumps(graph))
        arguments = {"chunk": chunk, "history": history}
        for _ in range(calls):
            result, returned = restored.restore_outputs(exported(*restored.prepare_inputs(arguments)), arguments)
            assert returned is history
            torch.testing.assert_close(result, history.streams[0] + history.streams[1])
    expected = torch.cat((first, following, following), dim=1)
    torch.testing.assert_close(history.streams[0], expected + 1)
    torch.testing.assert_close(history.streams[1], 2 * expected)


@pytest.mark.parametrize(
    ("has_snapshot", "has_effect", "has_replay"),
    [
        (True, False, False),
        (False, True, False),
        (False, False, True),
        (True, True, False),
        (True, False, True),
        (False, True, True),
    ],
)
def test_input_adapter_rejects_incomplete_effect_callbacks(has_snapshot, has_effect, has_replay):
    """Check that incomplete callback sets produce an actionable input error.

    Args:
        has_snapshot: Whether to supply a structural snapshot callback.
        has_effect: Whether to supply a structural effect callback.
        has_replay: Whether to supply a structural replay callback.

    Returns:
        None.
    """
    with pytest.raises(AITuneUserInputError, match="Supply all three callbacks or omit all three"):
        InputAdapter(
            "example.feature-history.v1",
            describe=_describe,
            snapshot=_snapshot if has_snapshot else None,
            effect=_effect if has_effect else None,
            replay=_replay if has_replay else None,
        )


def test_structure_restoration_requires_registered_adapter():
    """Check that structural restoration reports missing adapter registration.

    Args:
        None.

    Returns:
        None.
    """
    locator = Locator((("history", ObjectType.DICT),))
    effects = ForwardEffectsSpec(
        output_template=None,
        structure_effects=((locator, "example.feature-history.v1", 2),),
    )
    with pytest.raises(AITuneUserInputError, match="Register an input adapter named 'example.feature-history.v1'"):
        effects.restore_outputs((), {"history": FeatureHistory()}, SampleMetadata.from_outputs(None))


def _describe(port, history):
    """Describe the history structure and equal-length tensor axes.

    Args:
        port: Absolute locator of the adapted history in the forward inputs.
        history: Live history whose stream count and tensor paths are described.

    Returns:
        The stream count as the graph structure key and rules sharing axis 1 across those streams.
    """
    rules = tuple(
        TensorInputRule(
            Locator((*port.path_iter(), ("streams", ObjectType.USER_TYPE), (index, ObjectType.SEQUENCE))),
            axis=1,
        )
        for index in range(len(history.streams))
    )
    return len(history.streams), rules


def _snapshot(history):
    """Capture the history's stream count before forward.

    Args:
        history: Live history before forward updates its stream list.

    Returns:
        The number of streams before the call.
    """
    return len(history.streams)


def _effect(history, before):
    """Describe new stream entries created by forward.

    Args:
        history: Live history after forward has run.
        before: Stream count captured before the call.

    Returns:
        The increase in stream count, or None when no entries were added.
    """
    assert isinstance(before, int)
    return len(history.streams) - before or None


def _replay(history, count):
    """Create stream placeholders for the recorded tensor updates.

    Args:
        history: Caller-owned history to extend before tensor restoration.
        count: Number of new stream entries recorded for this graph.

    Returns:
        None.
    """
    assert isinstance(count, int)
    history.streams.extend([None] * count)
