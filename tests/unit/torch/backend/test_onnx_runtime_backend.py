# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ONNXRuntimeBackend."""

from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from aitune.records import BoundedTensorSpec, DeploymentArtifact, DType
from aitune.torch.backend import ArtifactPath
from aitune.torch.backend.backend import BackendState
from aitune.torch.backend.onnx_runtime_backend import (
    ONNXExecutionProvider,
    ONNXRuntimeBackend,
    ONNXRuntimeBackendConfig,
)
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_store import SampleStore
from aitune.torch.utils.tensor import format_tensor_name
from tests.toy_models import ToyTorchModel
from tests.utilities.helpers import make_recorded_graph_spec, requires_cuda

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _ts(name: str, min_shape: tuple, max_shape: tuple):
    """Create a minimal mock TensorSpec."""
    ts = Mock()
    ts.name = name
    ts.min_shape = min_shape
    ts.max_shape = max_shape
    return ts


def _gs(input_specs=(), output_specs=()):
    """Create a mock GraphSpec with the given tensor specs."""
    gs = Mock()
    gs.input_spec.tensor_specs = list(input_specs)
    gs.output_spec.tensor_specs = list(output_specs)
    return gs


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def model(torch_device) -> nn.Module:
    return ToyTorchModel().to(torch_device).eval()


@pytest.fixture
def sample_data(torch_device, tmp_path) -> SampleStore:
    return ToyTorchModel().sample_store(tmp_path, batch_sizes=[1], device=torch_device)


@pytest.fixture
def graph_spec(torch_device) -> GraphSpec:
    return ToyTorchModel().to(torch_device).graph_spec(batch_sizes=[1, 2], device=torch_device)


@pytest.fixture
def backend() -> ONNXRuntimeBackend:
    return ONNXRuntimeBackend()


@pytest.fixture
def mock_onnx(mocker, graph_spec):
    """Mock torch.onnx.export, onnx.checker.check_model, and onnxruntime.InferenceSession.

    memcpy_to_torch is patched to return a fixed tensor so shared output collection works
    in CPU-only test environments without a real CUDA device or libcudart.
    """

    program = Mock()
    program.model.graphs.return_value = ()
    program.save.side_effect = lambda path, **_: Path(path).write_bytes(b"onnx-model")

    def _export(*args, **kwargs):
        if kwargs["dynamo"]:
            return program
        Path(kwargs["f"]).write_bytes(b"onnx-model")
        return None

    export = mocker.patch("torch.onnx.export", side_effect=_export, return_value=program)
    mocker.patch("aitune.torch.libs.exporting.onnx_exporter.TopologicalSortPass")
    mocker.patch("onnx.checker.check_model")
    mocker.patch(
        "aitune.torch.libs.onnx.runtime.memcpy_to_torch",
        return_value=torch.zeros(1, 5),
    )
    input_name = format_tensor_name(graph_spec.input_spec.tensor_data[0][0].path, "input")
    output_name = format_tensor_name(graph_spec.output_spec.tensor_data[0][0].path, "output")

    def _make_session(path, providers=None):
        mock_sess = Mock()
        mock_inp = Mock()
        mock_inp.name = input_name
        mock_inp.type = "tensor(float)"
        mock_inp.shape = ["batch", 32]
        mock_sess.get_inputs.return_value = [mock_inp]
        mock_out = Mock()
        mock_out.name = output_name
        mock_out.type = "tensor(float)"
        mock_out.shape = ["batch", 5]
        mock_sess.get_outputs.return_value = [mock_out]
        mock_ort_val = Mock()
        mock_ort_val.data_ptr.return_value = 0
        mock_ort_val.shape.return_value = [1, 5]
        mock_ort_val.data_type.return_value = "tensor(float)"
        mock_io = Mock()
        mock_io.get_outputs.return_value = [mock_ort_val]
        mock_sess.io_binding.return_value = mock_io
        return mock_sess

    mocker.patch("onnxruntime.InferenceSession", side_effect=_make_session)
    return export


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


@requires_cuda
def test_config_key_is_stable():
    config = ONNXRuntimeBackendConfig()
    assert config.key() == config.key()


@requires_cuda
def test_config_key_differs_for_use_dynamo():
    assert ONNXRuntimeBackendConfig(use_dynamo=False).key() != ONNXRuntimeBackendConfig(use_dynamo=True).key()


@requires_cuda
def test_config_describe_default():
    assert ONNXRuntimeBackendConfig().describe() == ""


@requires_cuda
def test_config_roundtrip():
    config = ONNXRuntimeBackendConfig(use_dynamo=True)
    restored = ONNXRuntimeBackendConfig.from_dict(config.to_dict())
    assert restored.use_dynamo == config.use_dynamo


# ---------------------------------------------------------------------------
# _get_execution_providers tests
# ---------------------------------------------------------------------------


@requires_cuda
def test_get_execution_providers_cuda(backend):
    backend._device = torch.device("cuda", 0)
    assert backend._get_execution_providers() == [("CUDAExecutionProvider", {"device_id": 0})]


@requires_cuda
def test_get_execution_providers_cuda_device_index_propagated():
    """CUDA device index is forwarded to the CUDAExecutionProvider options."""
    b = ONNXRuntimeBackend()
    b._device = torch.device("cuda", 2)
    providers = b._get_execution_providers()
    assert providers == [("CUDAExecutionProvider", {"device_id": 2})]


@requires_cuda
def test_get_execution_providers_tensorrt_returns_trt_and_cuda():
    """TENSORRT provider returns TensorrtExecutionProvider + CUDAExecutionProvider fallback."""
    config = ONNXRuntimeBackendConfig(execution_provider=ONNXExecutionProvider.TENSORRT)
    b = ONNXRuntimeBackend(config=config)
    b._device = torch.device("cuda", 0)
    providers = b._get_execution_providers()
    assert providers[0] == "TensorrtExecutionProvider"
    assert providers[1] == ("CUDAExecutionProvider", {"device_id": 0})


# ---------------------------------------------------------------------------
# TensorRT Execution Provider tests
# ---------------------------------------------------------------------------


@requires_cuda
def test_get_execution_providers_tensorrt_ep():
    """TENSORRT provider returns TensorrtExecutionProvider + CUDA fallback."""
    b = ONNXRuntimeBackend(ONNXRuntimeBackendConfig(execution_provider=ONNXExecutionProvider.TENSORRT))
    b._device = torch.device("cuda", 0)
    providers = b._get_execution_providers()
    assert providers[0] == "TensorrtExecutionProvider"
    assert providers[1] == ("CUDAExecutionProvider", {"device_id": 0})


@requires_cuda
def test_config_key_differs_for_tensorrt_ep():
    """TRT EP config produces a different key than the default CUDA EP config."""
    default = ONNXRuntimeBackendConfig()
    trt_ep = ONNXRuntimeBackendConfig(execution_provider=ONNXExecutionProvider.TENSORRT)
    assert default.key() != trt_ep.key()


@requires_cuda
def test_config_describe_includes_execution_provider():
    """TRT EP shows up in the config description."""
    config = ONNXRuntimeBackendConfig(execution_provider=ONNXExecutionProvider.TENSORRT)
    assert "execution_provider" in config.describe()


@requires_cuda
def test_build_with_tensorrt_ep_creates_session_with_correct_providers(
    mock_onnx, mocker, model, graph_spec, sample_data, torch_device, tmp_path
):
    """InferenceSession must be created with TensorrtExecutionProvider as first provider."""
    import onnxruntime

    session_constructor = onnxruntime.InferenceSession  # already patched by mock_onnx
    ONNXRuntimeBackend(ONNXRuntimeBackendConfig(execution_provider=ONNXExecutionProvider.TENSORRT)).build(
        model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path
    )
    _, call_kwargs = session_constructor.call_args
    providers = call_kwargs.get("providers")
    assert providers[0] == "TensorrtExecutionProvider"


@requires_cuda
def test_build_with_tensorrt_ep_returns_active_backend(
    mock_onnx, model, graph_spec, sample_data, torch_device, tmp_path
):
    """Backend built with TRT EP config is active and ready for inference."""
    backend = ONNXRuntimeBackend(ONNXRuntimeBackendConfig(execution_provider=ONNXExecutionProvider.TENSORRT))
    backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)
    assert backend.is_active


# ---------------------------------------------------------------------------
# Build / infer / state tests
# ---------------------------------------------------------------------------


@requires_cuda
def test_build_returns_active_backend(mock_onnx, backend, model, graph_spec, sample_data, torch_device, tmp_path):
    built = backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)
    assert built is backend
    assert backend.is_active
    assert backend._onnx_model_artifact == ArtifactPath(tmp_path, Path("model_raw.onnx"))


@requires_cuda
@pytest.mark.parametrize("execution_provider", [None, ONNXExecutionProvider.CUDA, ONNXExecutionProvider.TENSORRT])
def test_artifact_after_deactivation_exposes_the_final_onnx_interface(
    mock_onnx, model, graph_spec, sample_data, torch_device, tmp_path, execution_provider
):
    backend = ONNXRuntimeBackend(ONNXRuntimeBackendConfig(execution_provider=execution_provider))
    backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)
    backend.deactivate()

    artifact = backend.artifact()

    assert isinstance(artifact, DeploymentArtifact)
    assert artifact.inputs == (
        BoundedTensorSpec(
            name="input_x",
            dtype=DType.FLOAT32,
            min_shape=(1, 32),
            max_shape=(2, 32),
            batch_axis=0,
        ),
    )
    assert artifact.outputs == (
        BoundedTensorSpec(
            name="output",
            dtype=DType.FLOAT32,
            min_shape=(1, 5),
            max_shape=(2, 5),
            batch_axis=0,
        ),
    )
    assert artifact.model.path == tmp_path / "model_raw.onnx"
    assert artifact.model.format == "onnx"
    assert artifact.runtime.name == "onnxruntime"
    expected_provider = (execution_provider or ONNXExecutionProvider.CUDA).value
    assert artifact.runtime.options == {"execution_provider": expected_provider}
    assert type(artifact.runtime.options["execution_provider"]) is str
    assert tuple(sample.name for sample in artifact.sample_inputs) == ("input_x",)
    assert artifact.sample_inputs[0].shape == (1, 32)
    assert artifact.model.additional_files == ()
    assert artifact.model.files == (artifact.model.path,)


def export_with_external_data(*args, **kwargs):
    def save(path, *, external_data=False):
        path = Path(path)
        path.write_bytes(b"onnx-model")
        if external_data:
            Path(f"{path}.data").write_bytes(b"external-data")

    if kwargs["dynamo"]:
        program = Mock()
        program.model.graphs.return_value = ()
        program.save.side_effect = save
        return program
    save(kwargs["f"], external_data=True)
    return None


@requires_cuda
def test_build_includes_onnx_external_data_in_the_artifact(
    mock_onnx, backend, model, graph_spec, sample_data, torch_device, tmp_path
):
    mock_onnx.side_effect = export_with_external_data
    backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)

    artifact = backend.artifact()

    assert artifact.model.additional_files == (Path("model_raw.onnx.data"),)
    assert artifact.model.files == (artifact.model.path, tmp_path / "model_raw.onnx.data")
    destination = tmp_path / "export" / "model.onnx"
    assert artifact.model.export_files(destination) == destination
    assert destination.read_bytes() == b"onnx-model"
    assert (destination.parent / "model_raw.onnx.data").read_bytes() == b"external-data"


def test_artifact_additional_files_include_discovered_and_exported_data_without_duplicates(tmp_path):
    backend = ONNXRuntimeBackend()
    model_path = tmp_path / "model.onnx"
    backend._external_data_artifacts = [
        ArtifactPath(tmp_path, "weights/first.data"),
        ArtifactPath(tmp_path, "model.onnx.data"),
        ArtifactPath(tmp_path, "weights/second.data"),
    ]
    backend._onnx_data_artifact = ArtifactPath(tmp_path, "model.onnx.data")

    assert backend._artifact_additional_files(model_path) == (
        Path("weights/first.data"),
        Path("model.onnx.data"),
        Path("weights/second.data"),
    )


def test_artifact_samples_follow_finalized_onnx_input_order(mocker, backend):
    sample = Mock()
    second = Mock()
    second.name = "second"
    first = Mock()
    first.name = "first"
    backend._samples = (sample,)
    backend._graph_spec = Mock(spec=GraphSpec)
    backend._input_nodes = [second, first]
    artifact_input_sample = mocker.patch(
        "aitune.torch.backend.onnx_runtime_backend.artifact_input_sample", return_value=()
    )

    assert backend._artifact_sample_inputs() == ()
    artifact_input_sample.assert_called_once_with(
        backend._graph_spec,
        sample,
        recorded_names=("second", "first"),
    )


@requires_cuda
def test_artifact_metadata_failure_does_not_fail_backend_build(
    mock_onnx, backend, model, graph_spec, sample_data, torch_device, tmp_path
):
    backend._create_artifact = Mock(side_effect=ValueError("unsupported interface"))

    backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)

    assert backend.is_active
    backend._create_artifact.assert_not_called()
    backend.deactivate()
    backend.activate()
    backend._create_artifact.assert_not_called()
    with pytest.raises(RuntimeError, match="unsupported interface"):
        backend.artifact()
    backend._create_artifact.assert_called_once()


@pytest.mark.parametrize("kind", ["input", "output"])
@pytest.mark.parametrize(
    ("element_type", "shape", "message"),
    [
        ("tensor(string)", ["batch", 32], "unsupported element type"),
        ("tensor(double)", ["batch", 32], "dtype does not match"),
        ("tensor(float)", None, "rank does not match"),
        ("tensor(float)", ["batch"], "rank does not match"),
        ("tensor(float)", [1, 32], "axis 0 is fixed at 1"),
        ("tensor(float)", ["batch", 64], "axis 1 is fixed at 64"),
    ],
)
def test_artifact_reports_actual_interface_mismatches(tmp_path, kind, element_type, shape, message):
    backend = ONNXRuntimeBackend()
    backend._onnx_model_artifact = ArtifactPath(tmp_path, "model.onnx")
    backend._graph_spec = ToyTorchModel().graph_spec(batch_sizes=[1, 2], device=torch.device("cpu"))
    nodes = {}
    for tensor_kind, width in (("input", 32), ("output", 5)):
        metadata = getattr(backend._graph_spec, f"{tensor_kind}_spec")
        node = Mock()
        node.name = format_tensor_name(metadata.tensor_data[0][0].path, tensor_kind)
        node.type = "tensor(float)"
        node.shape = ["batch", width]
        nodes[tensor_kind] = node
    nodes[kind].type = element_type
    nodes[kind].shape = shape
    backend._input_nodes = [nodes["input"]]
    backend._output_nodes = [nodes["output"]]

    with pytest.raises(RuntimeError, match=message):
        backend.artifact()


@requires_cuda
def test_build_warms_up_execution_provider_with_recorded_samples(mock_onnx, backend, model, torch_device, tmp_path):
    samples = model.sample_store(tmp_path, batch_sizes=[1, 2, 3], device=torch_device)
    graph_spec = model.graph_spec(batch_sizes=[1, 2, 3], device=torch_device)

    backend.build(model, graph_spec, samples, device=torch_device, cache_dir=tmp_path)

    assert backend._session.run_with_iobinding.call_count == len(samples)


@requires_cuda
def test_build_fails_when_execution_provider_warmup_fails(
    mock_onnx, backend, model, graph_spec, sample_data, torch_device, tmp_path
):
    backend._warmup = Mock(side_effect=RuntimeError("provider failed"))

    with pytest.raises(RuntimeError, match="provider failed"):
        backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)


@requires_cuda
def test_build_default_calls_onnx_export_with_dynamo_true(
    mock_onnx, backend, model, graph_spec, sample_data, torch_device, tmp_path
):
    """Default config uses dynamo=True export."""
    backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)
    mock_onnx.assert_called_once()
    _, call_kwargs = mock_onnx.call_args
    assert call_kwargs.get("dynamo") is True
    assert "f" not in call_kwargs
    mock_onnx.return_value.save.assert_called_once_with(tmp_path / "model_raw.onnx", external_data=True)
    assert (tmp_path / "model_raw.onnx").read_bytes() == b"onnx-model"


@requires_cuda
def test_build_trace_calls_onnx_export_with_dynamo_false(
    mock_onnx, model, graph_spec, sample_data, torch_device, tmp_path
):
    """Explicit use_dynamo=False uses the trace-based exporter."""
    ONNXRuntimeBackend(ONNXRuntimeBackendConfig(use_dynamo=False)).build(
        model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path
    )
    mock_onnx.assert_called_once()
    _, call_kwargs = mock_onnx.call_args
    assert call_kwargs.get("dynamo") is False
    assert call_kwargs["f"] == (tmp_path / "model_raw.onnx").as_posix()
    mock_onnx.return_value.save.assert_not_called()
    assert (tmp_path / "model_raw.onnx").read_bytes() == b"onnx-model"


@requires_cuda
def test_build_dynamo_passes_dynamic_shapes_for_batch_graph(
    mock_onnx, mocker, model, graph_spec, sample_data, torch_device, tmp_path
):
    """Default config with a dynamic batch graph_spec → dynamic_shapes forwarded to torch.onnx.export."""
    export_mock = mocker.patch("torch.onnx.export")
    ONNXRuntimeBackend().build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)
    _, call_kwargs = export_mock.call_args
    assert call_kwargs.get("dynamic_shapes") is not None


@requires_cuda
def test_build_dynamo_static_graph_no_dynamic_shapes(mock_onnx, mocker, torch_device, tmp_path):
    """Single batch size (static graph) → dynamic_shapes=None in export call."""
    export_mock = mocker.patch("torch.onnx.export")

    toy = ToyTorchModel().to(torch_device)
    gs = toy.graph_spec(batch_sizes=[2], device=torch_device)
    samples = toy.sample_store(tmp_path, batch_sizes=[2], device=torch_device)

    ONNXRuntimeBackend().build(toy, gs, samples, device=torch_device, cache_dir=tmp_path)
    _, call_kwargs = export_mock.call_args
    assert call_kwargs.get("dynamic_shapes") is None


@requires_cuda
def test_infer_calls_session_and_returns_tensor(
    mock_onnx, backend, model, graph_spec, sample_data, torch_device, tmp_path
):
    backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)
    args, kwargs = sample_data[0]
    output = backend.infer(*args, **kwargs)
    assert backend._session.run_with_iobinding.call_count == 2
    assert isinstance(output, torch.Tensor)


def test_infer_restores_mutable_state_with_ort_owned_tensor(mocker):
    class StatefulDecoder(nn.Module):
        def forward(self, x, cache):
            cache[0].add_(x)
            return x * 2

    model = StatefulDecoder()
    x = torch.ones(2)
    graph_spec = make_recorded_graph_spec(model, ((x, [torch.zeros(2)]), {}), strict=True)
    backend = ONNXRuntimeBackend()
    backend._graph_spec = graph_spec
    backend._device = torch.device("cpu")
    backend._session = mocker.Mock()
    input_names = [format_tensor_name(locator.path, "input") for locator, _ in graph_spec.input_spec.tensor_data]
    session_inputs = [mocker.Mock() for _ in input_names]
    for session_input, name in zip(session_inputs, input_names, strict=True):
        session_input.name = name
    backend._session.get_inputs.return_value = session_inputs
    returned_state = torch.full((2,), 3.0)
    run_onnx = mocker.patch(
        "aitune.torch.backend.onnx_runtime_backend.run_onnx",
        return_value=dict(zip(graph_spec.output_names(), (x * 2, returned_state), strict=True)),
    )
    original_state = torch.zeros(2)
    cache = [original_state]

    result = backend._infer(x, cache)

    run_onnx.assert_called_once_with(
        backend._session,
        dict(zip(input_names, (x, original_state), strict=True)),
        backend._device,
    )
    torch.testing.assert_close(result, x * 2)
    assert cache[0] is returned_state
    torch.testing.assert_close(original_state, torch.zeros(2))


@requires_cuda
def test_infer_binds_cuda_inputs_via_pointer(
    mock_onnx, backend, model, graph_spec, sample_data, torch_device, tmp_path
):
    """CUDA tensors must go through the zero-copy memory-pointer path, never bind_cpu_input."""
    backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)
    args, kwargs = sample_data[0]
    backend.infer(*args, **kwargs)

    io_binding = backend._session.io_binding.return_value
    io_binding.bind_input.assert_called()
    assert io_binding.bind_input.call_args_list[0].kwargs["device_type"] == "cuda"
    io_binding.bind_cpu_input.assert_not_called()


@requires_cuda
def test_infer_returns_outputs_on_cuda(mock_onnx, backend, model, graph_spec, sample_data, torch_device, tmp_path):
    backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)
    args, kwargs = sample_data[0]
    backend.infer(*args, **kwargs)
    binding = backend._session.io_binding.return_value
    assert binding.bind_output.called
    assert all(call.args[1] == "cuda" for call in binding.bind_output.call_args_list)


@requires_cuda
def test_deactivate_clears_session(mock_onnx, backend, model, graph_spec, sample_data, torch_device, tmp_path):
    backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)
    backend.deactivate()
    assert backend._session is None
    assert backend.state == BackendState.INACTIVE


@requires_cuda
def test_activate_reloads_session(mock_onnx, backend, model, graph_spec, sample_data, torch_device, tmp_path):
    import onnxruntime

    session_constructor = onnxruntime.InferenceSession  # already patched by mock_onnx
    backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)
    backend.deactivate()

    initial_count = session_constructor.call_count
    backend.activate()

    assert backend._session is not None
    assert session_constructor.call_count == initial_count + 1
    assert backend._session.run_with_iobinding.call_count == len(sample_data)


# ---------------------------------------------------------------------------
# Serialization tests
# ---------------------------------------------------------------------------


@requires_cuda
def test_to_dict_before_build_raises():
    with pytest.raises(RuntimeError, match="build"):
        ONNXRuntimeBackend().to_dict()


@requires_cuda
def test_to_dict_contains_required_keys(mock_onnx, backend, model, graph_spec, sample_data, torch_device, tmp_path):
    backend.build(model, graph_spec, sample_data, device=torch_device, cache_dir=tmp_path)
    state = backend.to_dict()
    assert state[ONNXRuntimeBackend.STATE_TYPE] == "ONNXRuntimeBackend"
    assert state[ONNXRuntimeBackend.STATE_ONNX_MODEL_PATH] == ArtifactPath(tmp_path, Path("model_raw.onnx"))
    assert state[ONNXRuntimeBackend.STATE_DEVICE] == torch_device
    assert ONNXRuntimeBackend.STATE_GRAPH_SPEC in state
    assert state[ONNXRuntimeBackend.STATE_SAMPLES] == backend._samples.to_dict()
    assert "sample_inputs" not in state


@requires_cuda
def test_from_dict_restores_state(tmp_path, torch_device):
    toy = ToyTorchModel().to(torch_device)
    real_graph_spec = toy.graph_spec(batch_sizes=[1, 2], device=torch_device)
    config = ONNXRuntimeBackendConfig()
    onnx_artifact = ArtifactPath(tmp_path, "model_raw.onnx")
    external_data_artifacts = [
        ArtifactPath(tmp_path, "weights/first.data"),
        ArtifactPath(tmp_path, "weights/second.data"),
    ]
    state = {
        ONNXRuntimeBackend.STATE_TYPE: "ONNXRuntimeBackend",
        ONNXRuntimeBackend.STATE_ONNX_MODEL_PATH: onnx_artifact,
        ONNXRuntimeBackend.STATE_EXTERNAL_DATA_PATHS: external_data_artifacts,
        ONNXRuntimeBackend.STATE_DEVICE: torch_device,
        ONNXRuntimeBackend.STATE_CONFIG: config.to_dict(),
        ONNXRuntimeBackend.STATE_GRAPH_SPEC: real_graph_spec.to_dict(),
    }
    restored = ONNXRuntimeBackend.from_dict(None, state)
    assert restored._onnx_model_artifact == onnx_artifact
    assert restored._external_data_artifacts == external_data_artifacts
    assert restored._device == torch_device
    assert restored._graph_spec is not None
    assert restored.state == BackendState.CHECKPOINT_LOADED


@requires_cuda
@pytest.mark.parametrize("execution_provider", [ONNXExecutionProvider.CUDA, ONNXExecutionProvider.TENSORRT])
def test_checkpoint_loaded_backend_recreates_external_data_artifact(
    mock_onnx, model, graph_spec, sample_data, torch_device, tmp_path, execution_provider
):
    mock_onnx.side_effect = export_with_external_data
    backend = ONNXRuntimeBackend(ONNXRuntimeBackendConfig(execution_provider=execution_provider)).build(
        model,
        graph_spec,
        sample_data,
        device=torch_device,
        cache_dir=tmp_path,
    )
    restored = ONNXRuntimeBackend.from_dict(None, backend.to_dict())

    restored.deploy(torch_device)
    artifact = restored.artifact()

    assert artifact.model.path == tmp_path / "model_raw.onnx"
    assert artifact.model.additional_files == (Path("model_raw.onnx.data"),)
    assert artifact.model.files == (artifact.model.path, tmp_path / "model_raw.onnx.data")
    assert artifact.runtime == backend.artifact().runtime
    assert artifact.runtime.options == {"execution_provider": execution_provider.value}


@requires_cuda
def test_from_dict_wrong_type_raises():
    with pytest.raises(ValueError, match="Invalid state_dict type"):
        ONNXRuntimeBackend.from_dict(None, {ONNXRuntimeBackend.STATE_TYPE: "WrongBackend"})


# --- ONNXRuntimeBackendConfig.from_dict ---


def test_onnx_config_from_dict_defaults():
    config = ONNXRuntimeBackendConfig.from_dict({})
    assert config == ONNXRuntimeBackendConfig()


def test_onnx_config_from_dict_string_execution_provider_cuda():
    config = ONNXRuntimeBackendConfig.from_dict({"execution_provider": "cuda"})
    assert config.execution_provider == ONNXExecutionProvider.CUDA


def test_onnx_config_from_dict_string_execution_provider_tensorrt():
    config = ONNXRuntimeBackendConfig.from_dict({"execution_provider": "tensorrt"})
    assert config.execution_provider == ONNXExecutionProvider.TENSORRT


def test_onnx_config_from_dict_none_execution_provider():
    config = ONNXRuntimeBackendConfig.from_dict({"execution_provider": None})
    assert config.execution_provider is None


def test_onnx_config_rejects_invalid_execution_provider():
    with pytest.raises(ValueError, match="Invalid execution_provider"):
        ONNXRuntimeBackendConfig(execution_provider="invalid")


def test_onnx_config_from_dict_round_trip():
    original = ONNXRuntimeBackendConfig(execution_provider=ONNXExecutionProvider.CUDA, use_dynamo=False)
    restored = ONNXRuntimeBackendConfig.from_dict(original.to_dict())
    assert restored == original


def test_export_applies_configured_onnx_export_patches(mocker, tmp_path):
    exporter = mocker.patch("aitune.torch.backend.onnx_runtime_backend.ONNXExporter")
    backend = ONNXRuntimeBackend(ONNXRuntimeBackendConfig(use_dynamo=False, onnx_export_patches=["rms_norm"]))
    backend._set_device(torch.device("cpu"))

    backend._export_onnx(torch.nn.Identity(), mocker.MagicMock(), mocker.MagicMock(), tmp_path)

    assert exporter.call_args.kwargs["patches"] == ["rms_norm"]
