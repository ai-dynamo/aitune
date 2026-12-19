# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit test for recording module."""

from unittest.mock import Mock

import pytest
import torch

from aitune.exceptions import AITuneUserInputError
from aitune.torch.config import AITuneConfig
from aitune.torch.dynamic_shapes import BatchDim, DynamicDim, DynamicShapes
from aitune.torch.module.forward_effects_spec import InputMutationKind
from aitune.torch.module.recording_module import RecordingModule
from aitune.torch.module.sample_store import SampleStore
from tests.toy_models.torch_models import ToyTorchModel


def recording_module(strict_mode, tmp_path):
    config = AITuneConfig()
    config.max_num_samples_stored = 10
    config.strict_mode = strict_mode

    module = Mock(spec=torch.nn.Module)
    module.__call__ = lambda *args, **kwargs: args[0]
    return RecordingModule(module, "test-module", config, cache_dir_resolver=lambda: tmp_path)


@pytest.mark.parametrize("strict_mode", [True, False])
def test_recording_module_same_rank_tensors(strict_mode, tmp_path):
    rec_module = recording_module(strict_mode=strict_mode, tmp_path=tmp_path)
    rec_module(torch.tensor(2))
    effects_spec = rec_module.graph_specs[0].forward_effects_spec
    rec_module(torch.tensor(2))

    assert len(rec_module.graph_specs) == 1
    assert rec_module.graph_specs[0].forward_effects_spec is effects_spec


def test_recording_module_same_other_data(tmp_path):
    rec_module = recording_module(strict_mode=True, tmp_path=tmp_path)
    rec_module(1)
    rec_module(1)

    assert len(rec_module.graph_specs) == 1


@pytest.mark.parametrize("strict_mode", [True, False])
def test_recording_module_call_different_rank_tensors(strict_mode, tmp_path):
    rec_module = recording_module(strict_mode=strict_mode, tmp_path=tmp_path)
    rec_module(torch.tensor(2))
    rec_module(torch.tensor([1, 1]))

    assert len(rec_module.graph_specs) == 2


def test_recording_module_same_rank_tensors_different_other_data(tmp_path):
    rec_module = recording_module(strict_mode=True, tmp_path=tmp_path)
    rec_module(torch.tensor(2), "abc")
    rec_module(torch.tensor(2), "xyz")

    assert len(rec_module.graph_specs) == 2


class ScaledList(list):
    """Keep the scale used by forward in a slot without an instance dictionary."""

    __slots__ = ("scale",)
    scale: int


@pytest.mark.parametrize("strict_mode, expected_graphs", [(True, 2), (False, 1)])
def test_recording_matches_public_container_slots(tmp_path, strict_mode, expected_graphs):
    """Use a slotted scalar to select graphs only in strict mode.

    Args:
        tmp_path: Directory for recorded samples.
        strict_mode: Whether scalar inputs participate in graph matching.
        expected_graphs: Number of graphs for two distinct scales.
    """

    class ApplyScale(torch.nn.Module):
        """Scale the tensor using the container's public slot."""

        def forward(self, state: ScaledList) -> torch.Tensor:
            """Multiply the first tensor by the current scale.

            Args:
                state: Tensor list with a scalar multiplier.

            Returns:
                The scaled tensor.
            """
            return state[0] * state.scale

    config = AITuneConfig()
    config.strict_mode = strict_mode
    recorder = RecordingModule(ApplyScale(), "scaled-list", config, cache_dir_resolver=lambda: tmp_path)
    for scale in (2, 3, 2):
        state = ScaledList([torch.ones(2)])
        state.scale = scale
        recorder(state)

    assert len(recorder.graph_specs) == expected_graphs


def test_recording_module_call_multiple_graphs(tmp_path):
    rec_module = recording_module(strict_mode=False, tmp_path=tmp_path)
    rec_module(torch.tensor(42))  # first graph - dtype int
    rec_module(torch.randn(2))  # second graph - dtype fp32
    rec_module(torch.randn(3))  # second graph batch dimension
    rec_module(torch.randn(1, 1), torch.randn(2, 1))  # third graph
    rec_module(torch.randn(1, 3), torch.randn(2, 3))  # third graph batched dimensions

    assert len(rec_module.graph_specs) == 3
    assert [len(rec_module.samples_for_graph_spec(graph)) for graph in rec_module.graph_specs] == [1, 2, 2]
    assert rec_module.graph_specs[0].input_spec.tensor_specs[0].shape == []
    assert rec_module.graph_specs[1].input_spec.tensor_specs[0].shape == ["dim0"]
    assert rec_module.graph_specs[2].input_spec.tensor_specs[0].shape == [1, "dim1"]
    assert rec_module.graph_specs[2].input_spec.tensor_specs[0].min_shape == [1, 1]
    assert rec_module.graph_specs[2].input_spec.tensor_specs[0].max_shape == [1, 3]
    assert rec_module.graph_specs[2].input_spec.tensor_specs[1].min_shape == [2, 1]
    assert rec_module.graph_specs[2].input_spec.tensor_specs[1].max_shape == [2, 3]


def test_samples_for_graph(tmp_path):
    rec_module = recording_module(strict_mode=True, tmp_path=tmp_path)
    rec_module(1, torch.tensor(1))  # first graph
    rec_module(1, torch.tensor(1), a=5)  # second graph
    rec_module(2, torch.tensor(1))  # third graph
    rec_module(2, torch.tensor(1))  # third graph

    for graph_spec, num_expected_samples in zip(rec_module.graph_specs, [1, 1, 2], strict=False):
        samples = rec_module.samples_for_graph_spec(graph_spec)
        assert isinstance(samples, SampleStore)
        assert len(samples) == num_expected_samples

    samples = rec_module.samples_for_graph_spec(rec_module.graph_specs[1])
    args, kwargs = samples[0]  # take the only sample
    assert args == (1, torch.tensor(1))
    assert kwargs == {"a": 5}


def test_samples_are_isolated_from_graph_cache_artifacts(tmp_path):
    cache_dir = tmp_path / "module"
    graph_cache_dir = cache_dir / "0"
    graph_cache_dir.mkdir(parents=True)
    backend_artifact = graph_cache_dir / "build.log"
    backend_artifact.write_text("existing backend artifact")
    recording = RecordingModule(torch.nn.Identity(), "identity", cache_dir_resolver=lambda: cache_dir)

    recording(torch.tensor([1.0]))

    graph_spec = recording.graph_specs[0]
    store = recording.samples_for_graph_spec(graph_spec)
    assert store.to_dict()["artifact"].path == graph_cache_dir / "samples"
    assert backend_artifact.read_text() == "existing backend artifact"


def test_cache_dir_resolver_is_called_when_graph_is_recorded(tmp_path):
    cache_dir_resolver = Mock(return_value=tmp_path)
    recording = RecordingModule(torch.nn.Identity(), "identity", cache_dir_resolver=cache_dir_resolver)

    cache_dir_resolver.assert_not_called()
    recording(torch.tensor([1.0]))

    cache_dir_resolver.assert_called_once_with()


def test_device(tmp_path):
    model = ToyTorchModel()
    recording = RecordingModule(model, "test-module", cache_dir_resolver=lambda: tmp_path)
    assert recording.device == torch.device("cpu")


def test_recording_stores_original_args_and_kwargs(tmp_path):
    """Test that recording stores original args and kwargs before calling the model to avoid side effects."""

    class Model(torch.nn.Module):
        def forward(self, *args, **kwargs):
            args[0].append("not important, should be discarded")
            kwargs["cache"] = "not important, should be discarded"
            return args, kwargs

    model = Model()
    recording = RecordingModule(model, "test-module", cache_dir_resolver=lambda: tmp_path)
    recording([], cache=[])

    assert len(recording.graph_specs) == 1
    samples = recording.samples_for_graph_spec(recording.graph_specs[0])
    assert len(samples) == 1
    args, kwargs = samples[0]
    assert args[0] == []
    assert kwargs["cache"] == []


def test_recording_tracks_input_metadata_before_and_after_call(tmp_path):
    class Model(torch.nn.Module):
        def forward(self, x, cache, feat_idx):
            cache[0] = torch.ones(2, 3)
            feat_idx[0] += 1
            return x

    config = AITuneConfig()
    config.strict_mode = True
    recording = RecordingModule(Model(), "test-module", config, cache_dir_resolver=lambda: tmp_path)

    recording(torch.ones(1), [None], [0])

    graph_spec = recording.graph_specs[0]
    pre_other = {locator.path: value for locator, value in graph_spec.input_spec.other_data}
    assert graph_spec.post_input_spec is not None
    post_other = {locator.path: value for locator, value in graph_spec.post_input_spec.other_data}
    post_tensors = {locator.path: spec for locator, spec in graph_spec.post_input_spec.tensor_data}
    assert graph_spec.forward_effects_spec is not None
    mutations = {mutation.locator.path: mutation.kind for mutation in graph_spec.forward_effects_spec.input_mutations}

    assert pre_other[("cache", 0)] is None
    assert pre_other[("feat_idx", 0)] == 0
    assert post_other[("feat_idx", 0)] == 1
    assert post_tensors[("cache", 0)].shape == [2, 3]
    assert mutations == {
        ("cache", 0): InputMutationKind.REPLACE_TENSOR,
        ("feat_idx", 0): InputMutationKind.REPLACE_CONSTANT,
    }

    stored_args, _ = recording.samples_for_graph_spec(graph_spec)[0]
    assert stored_args[1] == [None]
    assert stored_args[2] == [0]


def test_recording_normalizes_equivalent_call_layouts(tmp_path):
    class Model(torch.nn.Module):
        def forward(self, x, y):
            return x + y

    config = AITuneConfig()
    config.max_num_samples_stored = 4
    recording = RecordingModule(Model(), "test-module", config, cache_dir_resolver=lambda: tmp_path)
    x = torch.randn(2, 3)
    y = torch.randn(2, 3)

    recording(x, y)
    recording(x, y=y)
    recording(x=x, y=y)
    recording(y=y, x=x)

    assert len(recording.graph_specs) == 1
    samples = recording.samples_for_graph_spec(recording.graph_specs[0])
    assert len(samples) == 4
    assert [(len(args), tuple(kwargs)) for args, kwargs in samples] == [
        (2, ()),
        (1, ("y",)),
        (0, ("x", "y")),
        (0, ("y", "x")),
    ]
    for args, kwargs in samples:
        torch.testing.assert_close(recording._module(*args, **kwargs), x + y)


@pytest.mark.parametrize(
    ("sizes", "expected"),
    [
        ((3, 3, 3), {3: 0}),
        ((2, 3, 4), {2: 0, 4: 2}),
        ((5, 4, 3), {3: 2, 5: 0}),
        ((4, 6, 2, 5, 7, 3, 2), {2: 2, 7: 4}),
    ],
)
def test_default_recording_keeps_complete_boundary_calls(tmp_path, sizes, expected):
    """Keep the original values paired with each observed endpoint, even after a later interior call."""
    recording = RecordingModule(torch.nn.Identity(), "identity", cache_dir_resolver=lambda: tmp_path)
    for step, size in enumerate(sizes):
        recording(torch.full((1, size), step))

    (graph,) = recording.graph_specs
    store = recording.samples_for_graph_spec(graph)
    restored = SampleStore.from_dict(store.to_dict())
    assert len(restored) == len(expected)
    assert {args[0].shape[1]: args[0][0, 0].item() for args, _ in restored} == expected


def test_auto_retention_writes_only_final_decode_boundaries(tmp_path, mocker):
    """Count all serialized inputs, including overwritten files, during one growing decode.

    Args:
        tmp_path: Isolated sample directory.
        mocker: Observe writes while preserving real serialization and replay.
    """
    recording = RecordingModule(torch.nn.Identity(), "decode", cache_dir_resolver=lambda: tmp_path)
    writes = mocker.spy(torch, "save")
    for length in range(1, 9):
        history = torch.full((1, 2, length, 4), length)
        recording(history)
        history.zero_()

    assert writes.call_count == 1
    (graph,) = recording.graph_specs
    store = recording.samples_for_graph_spec(graph)
    restored = SampleStore.from_dict(store.to_dict())
    assert {args[0].shape[2]: args[0][0, 0, 0, 0].item() for args, _ in restored} == {1: 1, 8: 8}
    assert len(recording.samples_for_graph_spec(graph)) == 2
    assert writes.call_count == 2


@pytest.mark.parametrize(("lengths", "expected"), [((3, 3, 3, 3), {3: 0}), ((4, 2, 6, 3), {2: 1, 6: 2})])
def test_switch_to_auto_compacts_existing_samples(calibration_recording, lengths, expected):
    """Keep the original endpoints on disk even when the next call is a duplicate.

    Args:
        calibration_recording: Recorder with a separate calibration store.
        lengths: Input lengths recorded under an explicit limit.
        expected: Retained lengths and their original call indices.
    """
    config, recording = calibration_recording
    config.max_num_samples_stored = len(lengths)
    for step, length in enumerate(lengths):
        recording(torch.full((1, length), step))
    config.max_num_samples_stored = "auto"
    recording(torch.full((1, lengths[0]), len(lengths)))

    (graph,) = recording.graph_specs
    store = recording.samples_for_graph_spec(graph)
    restored = SampleStore.from_dict(store.to_dict())
    assert len(restored) == len(expected)
    assert {args[0].shape[1]: args[0][0, 0].item() for args, _ in restored} == expected
    assert store.calibration is not None
    assert len(store.calibration) == len(lengths) + 1


def test_recording_matches_all_inputs_by_path_when_boundaries_arrive_late(tmp_path):
    """A minimum or maximum observed on one input alone does not establish a whole-call boundary."""

    class Pair(torch.nn.Module):
        def forward(self, left, right):
            return left, right

    recording = RecordingModule(Pair(), "pair", cache_dir_resolver=lambda: tmp_path)
    recording(left=torch.ones(2), right=torch.ones(7))
    recording(right=torch.ones(5), left=torch.ones(4))
    recording(right=torch.ones(5), left=torch.ones(2))
    recording(left=torch.ones(4), right=torch.ones(7))
    recording(left=torch.ones(3), right=torch.ones(6))

    (graph,) = recording.graph_specs
    samples = recording.samples_for_graph_spec(graph)
    assert len(samples) == 2
    assert {(len(kw["left"]), len(kw["right"])) for _, kw in samples} == {(2, 5), (4, 7)}


def test_explicit_one_keeps_first_call_and_calibration_stays_independent(calibration_recording):
    config, recording = calibration_recording
    config.max_num_samples_stored = 1
    for size in (3, 2, 5):
        recording(torch.ones(size))

    (graph,) = recording.graph_specs
    samples = recording.samples_for_graph_spec(graph)
    assert [len(args[0]) for args, _ in samples] == [3]
    assert samples.calibration is not None
    assert [len(args[0]) for args, _ in samples.calibration] == [3, 2, 5]
    assert graph.input_spec.tensor_specs[0].max_shape == [5]


def test_raising_explicit_limit_during_recording_accepts_next_call(tmp_path):
    """A caller that knows the last step can open a slot for it during recording."""
    config = AITuneConfig()
    config.max_num_samples_stored = 1
    recording = RecordingModule(torch.nn.Identity(), "identity", config, cache_dir_resolver=lambda: tmp_path)
    recording(torch.ones(2))
    recording(torch.ones(3))
    config.max_num_samples_stored = 2
    recording(torch.ones(4))
    recording(torch.ones(5))

    (graph,) = recording.graph_specs
    assert [len(args[0]) for args, _ in recording.samples_for_graph_spec(graph)] == [2, 4]


def test_recording_limits_stored_samples_without_limiting_metadata(tmp_path):
    config = AITuneConfig()
    config.max_num_samples_stored = 2
    config.strict_mode = False
    recording = RecordingModule(torch.nn.Identity(), "identity", config, cache_dir_resolver=lambda: tmp_path)
    copy_inputs = Mock(wraps=recording._copy_inputs)
    recording._copy_inputs = copy_inputs

    for size in range(1, 5):
        recording(torch.arange(size))

    graph_spec = recording.graph_specs[0]
    samples = recording.samples_for_graph_spec(graph_spec)
    sample_dir = samples.to_dict()["artifact"].path
    assert len(samples) == 2
    assert {path.name for path in sample_dir.iterdir()} == {"sample-00000.pt", "sample-00001.pt"}
    assert [sample[0][0].shape for sample in samples] == [torch.Size([1]), torch.Size([2])]
    assert copy_inputs.call_count == 4
    assert graph_spec.input_spec.tensor_specs[0].max_shape == [4]


@pytest.mark.parametrize("name", ["max_num_samples_stored", "max_num_calibration_samples"])
@pytest.mark.parametrize("value", [0, -1, 0.0, 1.0, 1.5, float("nan"), float("-inf"), True, False, "4", None])
def test_invalid_sample_limit_preserves_previous_value(name, value):
    config = AITuneConfig()
    previous = getattr(config, name)
    with pytest.raises(AITuneUserInputError, match=name):
        setattr(config, name, value)
    assert getattr(config, name) == previous


@pytest.fixture
def calibration_recording(tmp_path):
    config = AITuneConfig()
    recording = RecordingModule(
        torch.nn.Identity(),
        "identity",
        config,
        cache_dir_resolver=lambda: tmp_path,
        record_calibration_samples=True,
    )
    return config, recording


@pytest.mark.parametrize(
    ("stored", "calibration", "expected_stored", "expected_calibration"),
    [(1, 100, 1, 3), (4, 2, 3, 2), (float("inf"), float("inf"), 3, 3)],
)
def test_sample_limits_are_independent_upper_bounds(
    calibration_recording, stored, calibration, expected_stored, expected_calibration
):
    config, recording = calibration_recording
    config.max_num_samples_stored = stored
    config.max_num_calibration_samples = calibration
    for index in range(3):
        recording(torch.full((1, 8), float(index)))

    samples = recording.samples_for_graph_spec(recording.graph_specs[0])
    assert len(samples) == expected_stored
    assert samples.calibration is not None
    assert len(samples.calibration) == expected_calibration


def test_recording_reservoir_samples_for_calibration(calibration_recording):
    config, recording = calibration_recording
    config.max_num_calibration_samples = 4

    for index in range(20):
        recording(torch.full((1, 8), float(index)))

    samples = recording.samples_for_graph_spec(recording.graph_specs[0])
    assert len(samples) == 1
    assert samples[0][0][0][0, 0].item() == 0
    assert samples.calibration is not None
    calibration_values = {int(args[0][0, 0].item()) for args, _ in samples.calibration}
    assert len(calibration_values) == 4
    assert calibration_values != {0, 1, 2, 3}
    assert SampleStore.from_dict(samples.to_dict()).calibration is None


def test_recording_calibration_capacity_is_fixed_when_graph_is_created(calibration_recording):
    config, recording = calibration_recording
    config.max_num_calibration_samples = 1

    for index in range(2):
        recording(torch.full((1, 8), float(index)))

    config.max_num_calibration_samples = 4
    for index in range(2, 12):
        recording(torch.full((1, 8), float(index)))

    samples = recording.samples_for_graph_spec(recording.graph_specs[0])
    assert samples.calibration is not None
    assert len(samples.calibration) == 1


def test_recording_raises_error_if_model_is_not_in_no_grad_mode(tmp_path):
    """Test that recording raises an error if the model is not in no_grad mode."""
    rec_module = recording_module(strict_mode=True, tmp_path=tmp_path)

    normal_input = torch.tensor(1.0)
    rec_module(normal_input)  # no exception

    requires_grad_input = torch.tensor(1.0, requires_grad=True) + 1  # +1 fills grad buffer
    with pytest.raises(RuntimeError, match=r"Cannot copy model inputs\. Model is not in no_grad mode\."):
        rec_module(requires_grad_input)


def test_recording_resolves_nested_shapes_and_shared_dimensions(tmp_path):
    class Model(torch.nn.Module):
        def forward(self, input_ids, options, extra):
            return input_ids + options["mask"] + extra[:, : input_ids.shape[1]]

    dynamic_shapes: DynamicShapes = {
        "input_ids": (BatchDim("batch", min=1, opt=2, max=4), DynamicDim("sequence", min=2, opt=4, max=8)),
        ("options", "mask"): (
            BatchDim("batch", min=1, opt=2, max=4),
            DynamicDim("sequence", min=2, opt=4, max=8),
        ),
    }
    recording = RecordingModule(
        Model(),
        "encoder",
        dynamic_shapes=dynamic_shapes,
        cache_dir_resolver=lambda: tmp_path,
    )

    recording(torch.ones(2, 4), {"mask": torch.ones(2, 4)}, torch.ones(2, 5))
    recording(torch.ones(2, 4), {"mask": torch.ones(2, 4)}, torch.ones(2, 7))

    graph_spec = recording.graph_specs[0]
    assert graph_spec.dynamic_shapes == dynamic_shapes
    tensor_specs = {locator.path: spec for locator, spec in graph_spec.input_spec.tensor_data}
    assert tensor_specs["extra"].max_shape == [2, 7]

    with pytest.raises(AITuneUserInputError, match="must have the same size"):
        recording(torch.ones(2, 4), {"mask": torch.ones(2, 5)}, torch.ones(2, 5))


@pytest.mark.parametrize(
    ("definition", "shape", "message"),
    [
        ((DynamicDim("size", min=1, max=4),), (2, 3), "expects rank 1"),
        ((2, 3), (2, 4), "expects size 3"),
        ((DynamicDim("size", min=2, max=4),), (1,), "between 2 and 4"),
    ],
)
def test_recording_rejects_shapes_outside_the_definition(definition, shape, message, tmp_path):
    recording = RecordingModule(
        torch.nn.Identity(),
        "identity",
        dynamic_shapes={"input": definition},
        cache_dir_resolver=lambda: tmp_path,
    )

    with pytest.raises(AITuneUserInputError, match=message):
        recording(torch.ones(shape))


def test_recording_rejects_configured_paths_that_were_never_observed(tmp_path):
    recording = RecordingModule(
        torch.nn.Identity(),
        "identity",
        dynamic_shapes={"missing": (DynamicDim("size", min=1, max=4),)},
        cache_dir_resolver=lambda: tmp_path,
    )
    recording(torch.ones(2))

    with pytest.raises(AITuneUserInputError, match="did not match any recorded tensor"):
        recording.validate_dynamic_shape_paths_recorded()
