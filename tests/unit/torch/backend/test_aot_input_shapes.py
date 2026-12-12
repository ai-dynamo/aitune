# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export-derived static shape checks, without native compilation or a GPU."""

from collections import OrderedDict
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from aitune.exceptions import AITuneUserInputError
from aitune.torch.backend.torch_inductor_aot_backend import TorchInductorAotBackend
from aitune.torch.checkpoint.storage_tasks import torch_load_with_custom_types
from aitune.torch.libs.exporting.torch_exporter import TorchExporter
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.utils.aot_input_shapes import capture_static_input_shapes, check_static_input_shapes
from tests.toy_models.export_models import CodesModel
from tests.utilities.helpers import make_recorded_graph_spec, make_sample_store


def _graph_spec(model, sample):
    return make_recorded_graph_spec(model, sample, name="codes", batch_size=1)


def _capture(model, sample, **export_kwargs):
    graph_spec = _graph_spec(model, sample)
    with patch(
        "aitune.torch.libs.exporting.torch_exporter.build_dynamic_shapes",
        return_value=export_kwargs.get("dynamic_shapes"),
    ):
        result = TorchExporter().export(model, sample, graph_spec)
    return result.static_input_shapes, graph_spec


def _check_call(shapes, graph_spec, args, kwargs):
    arguments = graph_spec.forward_signature.normalize(args, kwargs).arguments
    flat_inputs = graph_spec.input_spec.flatten_tensors(arguments)
    check_static_input_shapes(shapes, graph_spec, flat_inputs)


@pytest.mark.parametrize("shape", [(1, 16, 49), (1, 16, 151), (1, 15, 55), (16, 55), (1, 16, 55, 1)])
def test_rejects_static_shape_or_rank_changes(shape):
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    shapes, graph_spec = _capture(CodesModel(), sample)

    assert shapes == ((1, 16, 55),)
    with pytest.raises(AITuneUserInputError, match="incompatible compiled runner was not called"):
        _check_call(shapes, graph_spec, (torch.ones(shape, dtype=torch.int64),), {})


def test_accepts_same_shape_and_normalizes_keyword_call():
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    shapes, graph_spec = _capture(CodesModel(), sample)

    _check_call(shapes, graph_spec, (), {"codes": sample[0][0]})


def test_preserves_symbolic_axes_and_checks_other_axes():
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    shapes, graph_spec = _capture(
        CodesModel(), sample, dynamic_shapes={"flat_inputs": ({2: torch.export.Dim("frames", min=2, max=325)},)}
    )

    assert shapes == ((1, 16, None),)
    for frames in (2, 49, 151, 325):
        _check_call(shapes, graph_spec, (torch.ones(1, 16, frames, dtype=torch.int64),), {})
    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        _check_call(shapes, graph_spec, (torch.ones(1, 15, 49, dtype=torch.int64),), {})


def test_uses_exported_specialization_not_requested_dynamic_axis():
    class SpecializedModel(nn.Module):
        def forward(self, codes):
            if codes.shape[-1] == 55:
                return codes + 1
            return codes - 1

    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    shapes, graph_spec = _capture(
        SpecializedModel(), sample, dynamic_shapes={"flat_inputs": ({2: torch.export.Dim.AUTO},)}
    )

    assert shapes == ((1, 16, 55),)
    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        _check_call(shapes, graph_spec, (torch.ones(1, 16, 49, dtype=torch.int64),), {})


def test_maps_nested_inputs_in_export_keyword_order():
    class NestedModel(nn.Module):
        def forward(self, left, *, right, scale=2):
            return left["codes"] * scale, right[0] + 1

    left = {"codes": torch.ones(1, 16, 55, dtype=torch.int64)}
    right = [torch.ones(1, 7)]
    sample = ((), {"right": right, "scale": 2, "left": left})
    shapes, graph_spec = _capture(NestedModel(), sample)

    _check_call(shapes, graph_spec, (left,), {"scale": 2, "right": right})
    with pytest.raises(AITuneUserInputError, match="right"):
        _check_call(shapes, graph_spec, (left,), {"right": [torch.ones(1, 8)]})


def test_maps_repeated_tensor_objects_to_both_input_paths():
    class AliasedModel(nn.Module):
        def forward(self, left, right):
            return left + right

    shared = torch.ones(1, 16, 55, dtype=torch.int64)
    shapes, graph_spec = _capture(AliasedModel(), ((shared, shared), {}))

    assert shapes == ((1, 16, 55), (1, 16, 55))
    with pytest.raises(AITuneUserInputError, match="right"):
        _check_call(shapes, graph_spec, (shared, torch.ones(1, 16, 49, dtype=torch.int64)), {})


def test_rejects_exported_input_count_mismatch():
    model = CodesModel()
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    graph_spec = _graph_spec(model, sample)

    class TwoInputs(nn.Module):
        def forward(self, left, right):
            return left + right

    exported = torch.export.export(TwoInputs(), (sample[0][0], sample[0][0]))
    with pytest.raises(RuntimeError, match="flat tensor input count"):
        capture_static_input_shapes(exported, graph_spec)


def test_rejects_non_tensor_exported_user_input():
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    graph_spec = _graph_spec(CodesModel(), sample)

    class ScalarInput(nn.Module):
        def forward(self, scale):
            return torch.ones(2) * scale

    exported = torch.export.export(ScalarInput(), (2,))
    with pytest.raises(RuntimeError, match="is not a tensor"):
        capture_static_input_shapes(exported, graph_spec)


def test_guard_preserves_flat_runner_and_mutable_input_restoration(mocker, tmp_path):
    class StatefulDecoder(nn.Module):
        def forward(self, codes, *, state):
            state["cache"] = codes + state["bias"]
            return {"audio": codes * 2}

    model = StatefulDecoder()
    codes = torch.ones(1, 16, 55, dtype=torch.int64)
    bias = torch.ones(1, 16, 55, dtype=torch.int64)
    sample = ((), {"state": {"cache": None, "bias": bias}, "codes": codes})
    graph_spec = _graph_spec(model, sample)

    def compile_package(*args, **kwargs):
        Path(kwargs["package_path"]).write_bytes(b"mock compiled package")

    mocker.patch.object(torch._inductor, "aoti_compile_and_package", side_effect=compile_package)
    runner = Mock(return_value=(codes * 2, codes + bias))
    mocker.patch.object(torch._inductor, "aoti_load_package", return_value=runner)
    backend = TorchInductorAotBackend().build(
        model, graph_spec, make_sample_store([sample], tmp_path), device=torch.device("cpu"), cache_dir=tmp_path
    )
    state = {"bias": bias, "cache": None}

    output = backend.infer(codes, state=state)

    runner.assert_called_once_with(codes, bias)
    torch.testing.assert_close(output, {"audio": codes * 2})
    torch.testing.assert_close(state["cache"], codes + bias)
    runner.reset_mock()
    state["cache"] = None
    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        backend.infer(torch.ones(1, 16, 49, dtype=torch.int64), state=state)
    runner.assert_not_called()
    assert state["cache"] is None
    for bad_state in ({"cache": None}, {"bias": None, "cache": None}):
        with pytest.raises(AITuneUserInputError, match="Cannot read the compiled AOT tensor inputs"):
            backend.infer(codes, state=bad_state)
        runner.assert_not_called()


@pytest.fixture
def compiled_backend(mocker, tmp_path):
    model = CodesModel()
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    graph_spec = _graph_spec(model, sample)

    def compile_package(*args, **kwargs):
        Path(kwargs["package_path"]).write_bytes(b"mock compiled package")

    mocker.patch.object(torch._inductor, "aoti_compile_and_package", side_effect=compile_package)
    runner = mocker.patch.object(
        torch._inductor, "aoti_load_package", return_value=Mock(return_value=(model(*sample[0]),))
    ).return_value
    backend = TorchInductorAotBackend().build(
        model, graph_spec, make_sample_store([sample], tmp_path), device=torch.device("cpu"), cache_dir=tmp_path
    )
    return backend, runner, sample


@pytest.mark.parametrize("check_graph", [True, False])
def test_guard_precedes_runner_through_tuned_module(compiled_backend, check_graph):
    backend, runner, sample = compiled_backend
    graph_spec = backend._graph_spec
    metadata = SampleMetadata.from_inputs(graph_spec.forward_signature.normalize(*sample).arguments)
    tuned = TunedModule(OrderedDict([(metadata, backend)]), "decoder", graph_spec.forward_signature, check_graph)

    output = tuned(sample[0][0])
    torch.testing.assert_close(output, sample[0][0] + 1)
    runner.assert_called_once_with(sample[0][0])
    runner.reset_mock()
    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        tuned(torch.ones(1, 16, 49, dtype=torch.int64))
    runner.assert_not_called()


def test_checkpoint_round_trip_preserves_guard(compiled_backend, tmp_path):
    backend, runner, sample = compiled_backend
    path = tmp_path / "backend.pth"
    torch.save(backend.to_dict(), path)
    restored = TorchInductorAotBackend.from_dict(None, torch_load_with_custom_types(path))
    restored.activate()

    assert restored._static_input_shapes == ((1, 16, 55),)
    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        restored.infer(torch.ones(1, 16, 49, dtype=torch.int64))
    runner.assert_not_called()
    codes = sample[0][0]
    torch.testing.assert_close(restored.infer(codes=codes), codes + 1)
    runner.assert_called_once_with(codes)


def test_legacy_checkpoint_cannot_bypass_guard(compiled_backend):
    backend, runner, sample = compiled_backend
    state = backend.to_dict()
    del state[TorchInductorAotBackend.STATE_STATIC_INPUT_SHAPES]
    restored = TorchInductorAotBackend.from_dict(None, state)
    restored.activate()

    with pytest.raises(RuntimeError, match="Rebuild or re-tune"):
        restored.infer(*sample[0], **sample[1])
    runner.assert_not_called()


def test_optional_deployment_metadata_cannot_disable_guard(compiled_backend):
    backend, runner, _ = compiled_backend
    backend._pt2_call_contract = None
    backend._pt2_call_contract_error = "optional deployment metadata unavailable"

    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        backend.infer(torch.ones(1, 16, 49, dtype=torch.int64))
    runner.assert_not_called()
