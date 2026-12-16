# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for correctness checking functionality."""

from copy import deepcopy
from dataclasses import dataclass, field

import numpy as np
import pytest
import torch

from aitune.torch.distributed import DistributedOutcome
from aitune.torch.module.forward_effects_spec import ForwardEffectsCapture, ForwardEffectsSpec
from aitune.torch.module.forward_signature import ForwardSignature
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import Locator
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.task.correctness import (
    CorrectnessDynamicShapeError,
    CorrectnessInputMutationError,
    CorrectnessTensorShapeError,
    _check_output_correctness,
    _check_output_tensor_shapes,
    _check_post_input_metadata,
    _dynamic_shape_boundary_samples,
    check_dynamic_shape_boundary_inference,
    check_inference_output_correctness,
)
from tests.utilities.helpers import make_input_metadata


def _forward(x, *, mask=None):
    return x, mask


FORWARD_SIGNATURE = ForwardSignature.from_callable(_forward)


def _input_metadata(sample, batch_size: int) -> SampleMetadata:
    return make_input_metadata(FORWARD_SIGNATURE, sample, batch_size=batch_size)


def make_graph_spec(input_spec: SampleMetadata, output_spec: SampleMetadata | None = None) -> GraphSpec:
    """Create a graph specification for the generic test forward call."""
    return GraphSpec(
        name="test_model",
        input_spec=input_spec,
        output_spec=output_spec or SampleMetadata.from_outputs(torch.zeros(2, 8), batch_size=2),
        forward_signature=FORWARD_SIGNATURE,
        forward_effects_spec=ForwardEffectsSpec(None),
    )


def test_private_check_output_correctness_valid():
    """Test _check_output_correctness with valid outputs."""
    outputs = {"output1": torch.tensor([1.0, 2.0, 3.0]), "output2": np.array([4.0, 5.0, 6.0])}
    _check_output_correctness(outputs)


def test_private_check_output_correctness_nan():
    """Test _check_output_correctness with NaN values."""
    outputs = {"output1": torch.tensor([1.0, float("nan"), 3.0]), "output2": np.array([4.0, 5.0, 6.0])}
    with pytest.raises(ValueError, match="contains NaN values"):
        _check_output_correctness(outputs)


def test_private_check_output_correctness_inf():
    """Test _check_output_correctness with infinity values."""
    outputs = {"output1": torch.tensor([1.0, 2.0, 3.0]), "output2": np.array([4.0, float("inf"), 6.0])}
    with pytest.raises(ValueError, match="contains infinity values"):
        _check_output_correctness(outputs)


def test_private_check_output_correctness_just_a_string():
    """Test _check_output_correctness with just a string."""
    outputs = {
        "output1": "not a tensor",
    }
    _check_output_correctness(outputs)


def test_private_check_output_correctness_list():
    """Test _check_output_correctness with a list of tensors and numpy arrays."""
    outputs = [torch.tensor([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])]
    _check_output_correctness(outputs)


def test_private_check_output_correctness_sample():
    """Test _check_output_correctness with a sample output."""
    outputs = (
        (torch.tensor([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])),
        {"output1": torch.tensor([1.0, 2.0, 3.0]), "output2": np.array([4.0, 5.0, 6.0])},
    )
    _check_output_correctness(outputs)


def test_private_check_output_correctness_sample_scalar_nan():
    """Test _check_output_correctness with a scalar NaN sample output."""
    outputs = (
        (float("nan"), torch.tensor([1.0, 2.0, 3.0]), np.array([4.0, 5.0, 6.0])),
        {"output1": torch.tensor([1.0, 2.0, 3.0]), "output2": np.array([4.0, 5.0, 6.0])},
    )
    with pytest.raises(ValueError, match="is not finite"):
        _check_output_correctness(outputs)


def test_check_inference_output_correctness_deepcopies_inputs():
    """Recorded-sample correctness should not mutate stored samples."""
    cache = []
    data = [((cache,), {"mask": cache})]
    output_spec = SampleMetadata.from_outputs(torch.zeros(2, 4), batch_size=2)

    def infer(*args, **kwargs):
        args[0].append("not important, should be discarded")
        kwargs["mask"].append("not important, should be discarded")
        return torch.zeros(2, 4)

    graph_spec = make_graph_spec(_input_metadata(data[0], batch_size=1), output_spec)
    check_inference_output_correctness(data, graph_spec, infer=infer, name="test_model.mock_backend")

    assert cache == []


def test_check_inference_correctness_accepts_matching_input_mutations():
    def forward(x, cache, feat_idx):
        return x

    forward_signature = ForwardSignature.from_callable(forward)
    sample = ((torch.zeros(2, 4), [None], [0]), {})
    pre_call = make_input_metadata(forward_signature, sample, strict=True, batch_size=2)
    post_sample = ((torch.zeros(2, 4), [torch.zeros(2, 3)], [1]), {})
    post_call = make_input_metadata(forward_signature, post_sample, strict=True, batch_size=2)
    graph_spec = GraphSpec(
        name="test_model",
        input_spec=pre_call,
        output_spec=SampleMetadata.from_outputs(torch.zeros(2, 4), batch_size=2),
        forward_signature=forward_signature,
        forward_effects_spec=ForwardEffectsSpec(None),
        post_input_spec=post_call,
    )

    def infer(x, cache, feat_idx):
        cache[0] = torch.ones(2, 3)
        feat_idx[0] += 1
        return x

    check_inference_output_correctness([sample], graph_spec, infer=infer, name="test_model.matching_backend")


def test_check_inference_correctness_rejects_missing_input_mutations():
    def forward(x, cache, feat_idx):
        return x

    forward_signature = ForwardSignature.from_callable(forward)
    sample = ((torch.zeros(2, 4), [None], [0]), {})
    pre_call = make_input_metadata(forward_signature, sample, strict=True, batch_size=2)
    post_sample = ((torch.zeros(2, 4), [torch.zeros(2, 3)], [1]), {})
    post_call = make_input_metadata(forward_signature, post_sample, strict=True, batch_size=2)
    graph_spec = GraphSpec(
        name="test_model",
        input_spec=pre_call,
        output_spec=SampleMetadata.from_outputs(torch.zeros(2, 4), batch_size=2),
        forward_signature=forward_signature,
        forward_effects_spec=ForwardEffectsSpec(None),
        post_input_spec=post_call,
    )

    with pytest.raises(CorrectnessInputMutationError) as exc_info:
        check_inference_output_correctness([sample], graph_spec, infer=forward, name="test_model.non_mutating_backend")

    assert "Input mutations after executing test_model.non_mutating_backend do not match eager execution" in str(
        exc_info.value
    )


class SplitInfo:
    """Opaque metadata without value equality."""


@pytest.mark.parametrize(
    ("actual", "expect_hint"),
    [
        ({"ctx": [SplitInfo()], "mode": 1}, True),
        ({"ctx": [object()], "mode": 1}, False),
        ({"mode": 1}, False),
        ({"ctx": [SplitInfo()], "mode": 2}, False),
    ],
    ids=["identity", "different-type", "missing", "mixed"],
)
def test_post_input_identity_hint(actual, expect_hint):
    """Suggest Locator only when object identity explains the entire mismatch.

    Args:
        actual: Inputs after backend execution.
        expect_hint: Whether the error should explain identity comparison.
    """
    expected = SampleMetadata.from_inputs({"ctx": [SplitInfo()], "mode": 1}, strict=True)
    with pytest.raises(CorrectnessInputMutationError) as error:
        _check_post_input_metadata(expected, SampleMetadata.from_inputs(actual, strict=True), "backend")

    message = str(error.value)
    assert ("ctx[0] compares by identity" in message) == expect_hint
    assert ("Locator.register_user_type(SplitInfo)" in message) == expect_hint
    assert ("Locator.ignore_type(SplitInfo)" in message) == expect_hint


def test_post_input_metadata_does_not_suggest_ignoring_callbacks():
    """Different functions can change the computation despite comparing by identity."""
    expected = SampleMetadata.from_inputs({"fn": lambda x: x + 1}, strict=True)
    actual = SampleMetadata.from_inputs({"fn": lambda x: x * 3}, strict=True)

    with pytest.raises(CorrectnessInputMutationError) as error:
        _check_post_input_metadata(expected, actual, "backend")
    assert "Locator." not in str(error.value)


def test_post_input_metadata_comparison_ignores_leaf_order():
    expected = SampleMetadata.from_inputs({"first": 1, "second": 2}, strict=True)
    actual = SampleMetadata.from_inputs({"second": 2, "first": 1}, strict=True)

    _check_post_input_metadata(expected, actual, "test_model.mock_backend")


@pytest.mark.parametrize(
    "initial_slot",
    ["pending", {"child": "before"}, {"child": {"value": "before"}}, torch.zeros(2, 4)],
    ids=["leaf", "parent", "ancestor", "tensor"],
)
@pytest.mark.parametrize("mismatch", [None, "constant", "tensor", "extra_path"])
def test_check_input_mutations_excludes_only_recorded_ignored_paths(initial_slot, mismatch):
    class Opaque(dict):
        def __deepcopy__(self, memo):
            raise AssertionError("Ignored replacement must not be copied")

    def forward(x, state):
        state["slot"] = Opaque(child={"value": "after"})
        state["visible"] = 1
        state["cache"] = torch.ones(2, 3)
        return x

    signature = ForwardSignature.from_callable(forward)
    sample = ((torch.zeros(2, 4), {"slot": initial_slot, "visible": 0, "cache": torch.zeros(2, 4)}), {})
    eager_args, eager_kwargs = deepcopy(sample)
    arguments = signature.normalize(eager_args, eager_kwargs).arguments
    try:
        Locator.ignore_type(Opaque)
        input_spec = SampleMetadata.from_inputs(arguments, strict=True)
        capture = ForwardEffectsCapture.before_call(arguments)
        output = forward(*eager_args, **eager_kwargs)
        output_spec = SampleMetadata.from_outputs(output)
        contract = capture.after_call(arguments, output, output_spec)
        graph_spec = GraphSpec(
            name="test_model",
            input_spec=input_spec,
            output_spec=output_spec,
            forward_signature=signature,
            forward_effects_spec=contract,
            post_input_spec=SampleMetadata.from_inputs(arguments, strict=True),
        )

        def infer(x, state):
            # Compiled execution restores supported changes, leaving the ignored payload untouched.
            state["visible"] = 2 if mismatch == "constant" else 1
            state["cache"] = torch.ones(2, 5 if mismatch == "tensor" else 3)
            if mismatch == "extra_path":
                state["unexpected"] = True
            return x

        if mismatch is None:
            check_inference_output_correctness([sample], graph_spec, infer, "test_model.backend")
        else:
            with pytest.raises(CorrectnessInputMutationError):
                check_inference_output_correctness([sample], graph_spec, infer, "test_model.backend")
    finally:
        Locator.unignore_type(Opaque)


def test_check_inference_output_correctness_stops_after_remote_failure(mocker):
    infer = mocker.Mock(return_value=torch.zeros(2, 4))
    mocker.patch(
        "aitune.torch.task.correctness.coordinator.outcome",
        return_value=DistributedOutcome((None, "RuntimeError('remote failure')")),
    )
    data = [((torch.zeros(2, 4),), {}), ((torch.zeros(2, 4),), {})]
    input_spec = _input_metadata(data[0], batch_size=2)
    output_spec = SampleMetadata.from_outputs(torch.zeros(2, 4), batch_size=2)
    graph_spec = make_graph_spec(input_spec, output_spec)

    with pytest.raises(RuntimeError, match=r"sample 0.*ranks \[1\]"):
        check_inference_output_correctness(data, graph_spec, infer=infer, name="test_model.mock_backend")

    infer.assert_called_once()


def test_private_dynamic_shape_boundary_samples_resize_args_and_kwargs():
    """Boundary samples should cover configured min/max input shapes from one stored sample."""
    args = (torch.arange(16, dtype=torch.float32).reshape(2, 8),)
    kwargs = {"mask": torch.arange(16, dtype=torch.float32).reshape(2, 8)}
    input_spec = _input_metadata((args, kwargs), batch_size=2)

    min_args = (torch.randn(2, 4),)
    min_kwargs = {"mask": torch.randn(2, 4)}
    max_args = (torch.randn(2, 12),)
    max_kwargs = {"mask": torch.randn(2, 12)}
    input_spec.update_shapes_seen(_input_metadata((min_args, min_kwargs), batch_size=2))
    input_spec.update_shapes_seen(_input_metadata((max_args, max_kwargs), batch_size=2))

    min_sample, max_sample = _dynamic_shape_boundary_samples((args, kwargs), make_graph_spec(input_spec))

    assert min_sample[0][0].shape == torch.Size([2, 4])
    assert min_sample[1]["mask"].shape == torch.Size([2, 4])
    assert max_sample[0][0].shape == torch.Size([2, 12])
    assert max_sample[1]["mask"].shape == torch.Size([2, 12])


def test_dynamic_shape_boundary_samples_rebuild_frozen_dataclass_fields_together():
    @dataclass(frozen=True)
    class Modality:
        latent: torch.Tensor
        timesteps: torch.Tensor
        token_count: int = field(init=False)

        def __post_init__(self):
            assert self.latent.shape[:2] == self.timesteps.shape
            object.__setattr__(self, "token_count", self.timesteps.shape[1])

    def make_modality(token_count):
        return Modality(
            latent=torch.arange(4 * token_count).reshape(2, token_count, 2),
            timesteps=torch.arange(2 * token_count).reshape(2, token_count),
        )

    stored = make_modality(8)
    latent, timesteps = stored.latent, stored.timesteps
    sample = ((stored,), {})
    input_spec = _input_metadata(sample, batch_size=2)
    input_spec.update_shapes_seen(_input_metadata(((make_modality(4),), {}), batch_size=2))
    input_spec.update_shapes_seen(_input_metadata(((make_modality(12),), {}), batch_size=2))

    min_sample, max_sample = _dynamic_shape_boundary_samples(sample, make_graph_spec(input_spec))

    (small,), min_kwargs = min_sample
    (large,), max_kwargs = max_sample
    assert min_kwargs == max_kwargs == {}
    assert isinstance(small, Modality) and small is not stored
    assert isinstance(large, Modality) and large is not stored
    assert small.token_count == 4
    assert large.token_count == 12
    torch.testing.assert_close(small.latent, latent[:, :4])
    torch.testing.assert_close(small.timesteps, timesteps[:, :4])
    torch.testing.assert_close(large.latent, latent[:, :1].repeat(1, 12, 1))
    torch.testing.assert_close(large.timesteps, timesteps[:, :1].repeat(1, 12))
    assert stored.token_count == 8
    assert stored.latent is latent
    assert stored.timesteps is timesteps


def test_private_dynamic_shape_boundary_samples_returns_empty_for_static_shapes():
    """Static input specs should not add boundary correctness samples."""
    args = (torch.randn(2, 6),)
    input_spec = _input_metadata((args, {}), batch_size=2)

    assert _dynamic_shape_boundary_samples((args, {}), make_graph_spec(input_spec)) == []


def test_check_dynamic_shape_boundary_inference_reports_backend_failure():
    """Dynamic boundary inference failures should be raised as correctness errors."""
    args = (torch.randn(2, 8),)
    input_spec = _input_metadata((args, {}), batch_size=2)
    input_spec.update_shapes_seen(_input_metadata(((torch.randn(2, 4),), {}), batch_size=2))
    input_spec.update_shapes_seen(_input_metadata(((torch.randn(2, 12),), {}), batch_size=2))
    output_spec = SampleMetadata.from_outputs(torch.zeros(2, 8), batch_size=2)

    def infer(tensor):
        if tuple(tensor.shape) != (2, 8):
            raise RuntimeError("backend shape failure")
        return tensor

    with pytest.raises(
        CorrectnessDynamicShapeError,
        match="Dynamic shape correctness check failed.*min.*test_model.mock_backend",
    ) as exc_info:
        check_dynamic_shape_boundary_inference(
            (args, {}), make_graph_spec(input_spec, output_spec), infer=infer, name="test_model.mock_backend"
        )

    assert isinstance(exc_info.value.__cause__, RuntimeError)


def test_check_dynamic_shape_boundary_inference_validates_output_shapes_without_value_check():
    """Dynamic boundary outputs should be shape-checked without finite-value checks."""
    args = (torch.randn(2, 8),)
    input_spec = _input_metadata((args, {}), batch_size=2)
    input_spec.update_shapes_seen(_input_metadata(((torch.randn(2, 4),), {}), batch_size=2))
    input_spec.update_shapes_seen(_input_metadata(((torch.randn(2, 12),), {}), batch_size=2))
    output_spec = SampleMetadata.from_outputs(torch.zeros(2, 8), batch_size=2)
    output_spec.update_shapes_seen(SampleMetadata.from_outputs(torch.zeros(2, 4), batch_size=2))
    output_spec.update_shapes_seen(SampleMetadata.from_outputs(torch.zeros(2, 12), batch_size=2))

    def infer(tensor):
        return torch.full(tuple(tensor.shape), float("nan"))

    check_dynamic_shape_boundary_inference(
        (args, {}), make_graph_spec(input_spec, output_spec), infer=infer, name="test_model.mock_backend"
    )


def test_check_dynamic_shape_boundary_inference_reports_output_shape_failure():
    """Dynamic boundary inference should fail when outputs do not match the graph output spec."""
    args = (torch.randn(2, 8),)
    input_spec = _input_metadata((args, {}), batch_size=2)
    input_spec.update_shapes_seen(_input_metadata(((torch.randn(2, 4),), {}), batch_size=2))
    input_spec.update_shapes_seen(_input_metadata(((torch.randn(2, 12),), {}), batch_size=2))
    output_spec = SampleMetadata.from_outputs(torch.zeros(2, 8), batch_size=2)

    def infer(tensor):
        return torch.zeros(tensor.shape[0], tensor.shape[1], 1)

    with pytest.raises(CorrectnessTensorShapeError, match="output tensor shapes"):
        check_dynamic_shape_boundary_inference(
            (args, {}), make_graph_spec(input_spec, output_spec), infer=infer, name="test_model.mock_backend"
        )


def test_check_dynamic_shape_boundary_inference_reports_missing_output_data():
    """Dynamic boundary inference should fail when the backend returns no output tensors."""
    args = (torch.randn(2, 8),)
    input_spec = _input_metadata((args, {}), batch_size=2)
    input_spec.update_shapes_seen(_input_metadata(((torch.randn(2, 4),), {}), batch_size=2))
    input_spec.update_shapes_seen(_input_metadata(((torch.randn(2, 12),), {}), batch_size=2))
    output_spec = SampleMetadata.from_outputs(torch.zeros(2, 8), batch_size=2)

    def infer(tensor):
        del tensor
        return None

    with pytest.raises(CorrectnessTensorShapeError, match="Expected 1 output tensor"):
        check_dynamic_shape_boundary_inference(
            (args, {}), make_graph_spec(input_spec, output_spec), infer=infer, name="test_model.mock_backend"
        )


def test_private_check_output_tensor_shapes_matching_shapes():
    """Test _check_output_tensor_shapes with matching tensor shapes."""
    expected = SampleMetadata.from_outputs((torch.randn(2, 5), torch.randn(2, 10)), batch_size=2)
    actual = SampleMetadata.from_outputs((torch.randn(2, 5), torch.randn(2, 10)), batch_size=2)

    # Should not raise any exception
    _check_output_tensor_shapes(expected, actual)


def test_private_check_output_tensor_shapes_matching_with_symbolic_dimensions():
    """Test _check_output_tensor_shapes with symbolic dimensions that should match."""
    expected = SampleMetadata.from_outputs((torch.randn(2, 5), torch.randn(2, 10)), batch_size=2)
    expected.tensor_specs[0].shape = [2, "dim1"]
    expected.tensor_specs[0].max_shape = [2, 10]
    expected.tensor_specs[1].shape = [2, "batch1"]
    actual = SampleMetadata.from_outputs((torch.randn(2, 7), torch.randn(2, 10)), batch_size=2)

    # Should not raise any exception
    _check_output_tensor_shapes(expected, actual)


def test_private_check_output_tensor_shapes_mismatched_shapes():
    """Test _check_output_tensor_shapes with mismatched tensor shapes."""
    expected = SampleMetadata.from_outputs(
        (torch.randn(2, 5), torch.randn(2, 10), torch.randn(2, 10, 20)), batch_size=2
    )
    actual = SampleMetadata.from_outputs((torch.randn(1, 5), torch.randn(2, 8), torch.randn(2, 10)), batch_size=2)

    with pytest.raises(CorrectnessTensorShapeError) as exc_info:
        _check_output_tensor_shapes(expected, actual)

    error_message = str(exc_info.value)
    assert "Expected tensor output[0] to have shape [2, 5] but got [1, 5]" in error_message
    assert "Expected tensor output[1] to have shape [2, 10] but got [2, 8]" in error_message
    assert "Expected tensor output[2] to have shape [2, 10, 20] but got [2, 10]" in error_message
    assert "3 error(s) related to output tensor shapes" in error_message


def test_boundary_checks_preserve_aliases_between_args_and_kwargs(mocker):
    cache = []
    sample = ((cache,), {"mask": cache})
    output_spec = SampleMetadata.from_outputs(torch.zeros(2, 4), batch_size=2)
    graph_spec = make_graph_spec(_input_metadata(sample, batch_size=1), output_spec)
    mocker.patch(
        "aitune.torch.task.correctness._dynamic_shape_boundary_samples",
        return_value=[sample, sample],
    )
    calls = []

    def infer(state, *, mask):
        assert state is mask
        state.append("temporary")
        calls.append(len(mask))
        return torch.zeros(2, 4)

    check_dynamic_shape_boundary_inference(sample, graph_spec, infer, name="shared-state")

    assert calls == [1, 1]
    assert cache == []
