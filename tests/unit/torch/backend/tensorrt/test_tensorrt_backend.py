# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TensorRTBackend."""

from pathlib import Path

import pytest
import torch
from polygraphy.backend.trt import Profile

from aitune.exceptions import AITuneUserInputError
from aitune.records import (
    BoundedTensorSpec,
    DeploymentArtifact,
    DType,
)
from aitune.torch.backend import ArtifactPath
from aitune.torch.backend.tensorrt.cuda_graphs import CudaGraphProfile
from aitune.torch.backend.tensorrt.onnx_autocast import ONNXAutoCastConfig
from aitune.torch.backend.tensorrt.onnx_quantization import ONNXQuantizationConfig
from aitune.torch.backend.tensorrt.tensorrt_backend import TensorRTBackend, TensorRTBackendConfig, TensorRTProfileMode
from aitune.torch.backend.tensorrt.tensorrt_profile import TensorRTProfile
from aitune.torch.backend.tensorrt.torch_quantization import TorchQuantizationConfig
from aitune.torch.checkpoint.storage_tasks import torch_load_with_custom_types
from aitune.torch.config import DEFAULT_MAX_NUM_CALIBRATION_SAMPLES
from aitune.torch.config import config as global_config
from aitune.torch.dynamic_shapes import BatchDim
from aitune.torch.module.sample_store import SampleStore
from aitune.torch.utils.tensor import format_tensor_name
from tests.toy_models.torch_models import ToyTorchModel
from tests.utilities.helpers import (
    make_graph_spec,
    make_recorded_graph_spec,
    make_sample_store,
    requires_cuda,
    update_input_spec,
)

# Constants for testing
IN_FEATURES = 32
OUT_FEATURES = 5
BATCH_SIZE = 2


def _single_input(x):
    return x


def _single_input_with_options(x, **kwargs):
    return x, kwargs


def _two_inputs(arg, x):
    return arg, x


def _profile_inputs(x, input_tensor):
    return x, input_tensor


@pytest.fixture
def mock_tensorrt_components(mocker, tmp_path):
    """Fixture that mocks TensorRT components for testing without actual TensorRT."""
    # Setup mocks
    mock_exporter = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.ONNXExporter")
    mock_builder = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.TensorRTBuilder")
    mock_runtime = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.TensorRTRuntime")

    # Create dummy build artifacts so .stat().st_size works after mocked builds
    (tmp_path / "onnx").mkdir()
    (tmp_path / "onnx" / "model.onnx").write_bytes(b"fake")
    (tmp_path / "tensorrt").mkdir()
    (tmp_path / "tensorrt" / "model.plan").write_bytes(b"fake")

    mock_exporter_instance = mocker.MagicMock()
    mock_exporter_instance.export.return_value = tmp_path / "mock_model.onnx"
    mock_exporter.return_value = mock_exporter_instance

    mock_builder_instance = mocker.MagicMock()
    mock_builder_instance.build.return_value = tmp_path / "mock_model.onnx"

    mock_runtime_instance = mocker.MagicMock()
    mock_runtime_instance.load_engine.return_value = b"mock_engine_bytes"

    # Mock execution context and bindings
    mock_context = mocker.MagicMock()
    mock_bindings = {}
    mock_input_names = ["x"]
    mock_output_names = ["outputs_0"]

    # Mock engine info
    mock_engine_info = mocker.MagicMock()
    mock_engine_info.input_names = ["x"]
    mock_engine_info.output_names = ["outputs_0"]
    mock_engine_info.input_shapes = {"x": (BATCH_SIZE, IN_FEATURES)}
    mock_engine_info.output_shapes = {
        "outputs_0": (BATCH_SIZE, OUT_FEATURES),
    }
    mock_engine_info.input_dtypes = {"x": torch.float32}
    mock_engine_info.output_dtypes = {"outputs_0": torch.float32}

    mock_runtime_instance.create_execution_context.return_value = (
        mock_context,
        mock_bindings,
        mock_input_names,
        mock_output_names,
        mock_engine_info,
    )

    mock_runtime.return_value = mock_runtime_instance
    mock_builder.return_value = mock_builder_instance

    return mock_exporter, mock_builder, mock_runtime


def test_tensorrt_backend_config_key():
    """Test backend config with cache_dir."""
    config = TensorRTBackendConfig()
    key1 = config.key()
    key2 = config.key()

    assert key1 == key2


def test_tensorrt_backend_config_describe():
    """Test backend config describe."""
    config = TensorRTBackendConfig()
    describe = config.describe()

    assert describe == ""

    config = TensorRTBackendConfig(use_dynamo=False)
    describe = config.describe()

    assert describe == "use_dynamo=False"

    config = TensorRTBackendConfig(quantization_config=ONNXAutoCastConfig(precision="bf16"))
    describe = config.describe()

    assert describe == "quantization_config=ONNXAutoCastConfig(precision='bf16', keep_io_types=True)"


def test_build_places_shared_module_before_each_graph_export(mocker, tmp_path):
    model = torch.nn.Linear(3, 2).eval()
    sample = ((torch.ones(2, 3),), {})
    graph_spec = make_recorded_graph_spec(model, sample, batch_size=2)
    engine_path = tmp_path / "model.plan"
    engine_path.write_bytes(b"engine")
    profiles_path = tmp_path / "profiles.json"
    profiles_path.write_text("[]")
    events = []
    move = mocker.patch(
        "aitune.torch.backend.tensorrt.tensorrt_backend.move_module_to_device",
        side_effect=lambda module, device: events.append("place-module"),
    )
    mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.cuda_set_device")

    def export_graph(*args):
        events.append("export-graph")
        return engine_path

    mocker.patch.object(TensorRTBackend, "_build_standard", side_effect=export_graph)
    mocker.patch.object(TensorRTBackend, "_save_trt_optimization_profiles", return_value=profiles_path)
    mocker.patch.object(TensorRTBackend, "_activate")
    for _ in range(2):
        backend = TensorRTBackend()
        backend._device = torch.device("cpu")
        backend._build(model, graph_spec, make_sample_store([sample], tmp_path), tmp_path)

    assert events == ["place-module", "export-graph", "place-module", "export-graph"]
    assert move.call_args_list == [mocker.call(model, torch.device("cpu"))] * 2


def test_tensorrt_backend_init():
    """Test TensorRTBackend initialization."""
    # Test with default parameters
    backend = TensorRTBackend()

    assert backend._config is not None
    assert backend._context is None
    assert backend._io_tensors is None
    assert backend._output_names is None
    assert backend._input_names is None
    assert backend._engine_artifact is None
    assert backend._engine_info is None
    assert backend._cuda_stream is None
    assert backend._start_time is None
    assert backend._end_time is None
    assert backend._outputs is None


def test_tensorrt_backend_init_with_custom_parameters():
    """Test TensorRTBackend initialization with custom parameters."""
    config = TensorRTBackendConfig(
        use_dynamo=True,
        opset_version=16,
    )
    backend = TensorRTBackend(
        config=config,
    )

    assert backend._config is not None
    assert backend._context is None
    assert backend._io_tensors is None
    assert backend._output_names is None
    assert backend._input_names is None
    assert backend._engine_artifact is None
    assert backend._engine_info is None
    assert backend._cuda_stream is None
    assert backend._start_time is None
    assert backend._end_time is None
    assert backend._outputs is None


def test_tensorrt_timing_cache_path_is_rank_isolated(mocker, tmp_path):
    timing_cache = tmp_path / "timing.cache"
    isolated_cache = tmp_path / "timing.rank-2-of-4.cache"
    resolve = mocker.patch(
        "aitune.torch.backend.tensorrt.tensorrt_backend.distributed_output_path",
        return_value=isolated_cache,
    )
    backend = TensorRTBackend(TensorRTBackendConfig(timing_cache=timing_cache))

    assert backend._timing_cache_path() == isolated_cache
    resolve.assert_called_once_with(timing_cache)


def test_tensorrt_timing_cache_remains_disabled_by_default(mocker):
    resolve = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.distributed_output_path")

    assert TensorRTBackend()._timing_cache_path() is None
    resolve.assert_not_called()


@requires_cuda
def test_tensorrt_backend_build(mock_tensorrt_components, tmp_path):
    """Test the build method."""
    mock_exporter, mock_builder, mock_runtime = mock_tensorrt_components

    mock_exporter_instance = mock_exporter.return_value
    mock_builder_instance = mock_builder.return_value
    mock_runtime_instance = mock_runtime.return_value

    # Create backend
    backend = TensorRTBackend()

    # Create model and test data
    device = torch.device("cuda")
    model = ToyTorchModel().to(device).eval()
    samples = model.samples(device=device)
    graph_spec = model.graph_spec(device=device)

    # Build model
    backend = backend.build(model, graph_spec, make_sample_store(samples, tmp_path), device=device, cache_dir=tmp_path)

    # Verify interactions
    mock_exporter_instance.export.assert_called_once()
    mock_builder_instance.build.assert_called_once()
    mock_runtime_instance.load_engine.assert_called_once()

    assert backend._engine_artifact == ArtifactPath(tmp_path, Path("tensorrt/model.plan"))

    # Verify backend is properly initialized
    assert backend is not None


@requires_cuda
def test_tensorrt_artifact_after_deactivation_exposes_the_final_engine_interface(mock_tensorrt_components, tmp_path):
    _, _, mock_runtime = mock_tensorrt_components
    runtime = mock_runtime.return_value
    context, bindings, _, _, engine_info = runtime.create_execution_context.return_value
    engine_info.input_names = ["input_x"]
    engine_info.output_names = ["output"]
    runtime.create_execution_context.return_value = (
        context,
        bindings,
        ["input_x"],
        ["output"],
        engine_info,
    )
    model = ToyTorchModel().to("cuda").eval()
    graph_spec = model.graph_spec(batch_sizes=[1, 2, 4], device="cuda")
    first_profile = TensorRTProfile().add_input_shape("x", (1, IN_FEATURES), (2, IN_FEATURES), (2, IN_FEATURES))
    second_profile = TensorRTProfile().add_input_shape("x", (3, IN_FEATURES), (3, IN_FEATURES), (4, IN_FEATURES))

    backend = TensorRTBackend(
        TensorRTBackendConfig(
            use_cuda_graphs=True,
            max_cuda_graphs=3,
            cuda_graph_cache_policy="lru",
            profiles=[first_profile, second_profile],
        )
    ).build(
        model,
        graph_spec,
        model.sample_store(tmp_path, device="cuda"),
        device=torch.device("cuda"),
        cache_dir=tmp_path,
    )

    backend.deactivate()
    artifact = backend.artifact()

    assert isinstance(artifact, DeploymentArtifact)
    assert artifact.inputs == (
        BoundedTensorSpec(
            name="input_x",
            dtype=DType.FLOAT32,
            min_shape=(1, IN_FEATURES),
            max_shape=(4, IN_FEATURES),
            batch_axis=0,
        ),
    )
    assert artifact.outputs == (
        BoundedTensorSpec(
            name="output",
            dtype=DType.FLOAT32,
            min_shape=(1, OUT_FEATURES),
            max_shape=(4, OUT_FEATURES),
            batch_axis=0,
        ),
    )
    assert artifact.model.format == "tensorrt_plan"
    assert artifact.model.path == tmp_path / "tensorrt/model.plan"
    assert artifact.model.additional_files == ()
    assert artifact.model.metadata["optimization_profile_count"] == 2
    assert artifact.model.metadata["optimization_profiles"] == (
        {"input_x": {"min_shape": (1, IN_FEATURES), "opt_shape": (2, IN_FEATURES), "max_shape": (2, IN_FEATURES)}},
        {"input_x": {"min_shape": (3, IN_FEATURES), "opt_shape": (3, IN_FEATURES), "max_shape": (4, IN_FEATURES)}},
    )
    assert artifact.runtime.name == "tensorrt"
    assert artifact.runtime.options == {
        "use_cuda_graphs": True,
        "max_cuda_graphs": 3,
        "cuda_graph_cache_policy": "lru",
    }
    assert tuple(sample.name for sample in artifact.sample_inputs) == ("input_x",)
    destination = tmp_path / "export" / "model.plan"
    assert artifact.model.export_files(destination).read_bytes() == b"fake"


def test_artifact_profiles_preserve_shape_bounds_and_engine_input_order():
    backend = TensorRTBackend()
    backend._input_names = ["input_x", "input_mask"]
    backend._trt_optimization_profiles = [
        Profile().add("input_mask", (1, 8), (2, 8), (4, 8)).add("input_x", (1, 32), (2, 32), (4, 32)),
        Profile().add("input_mask", (5, 8), (6, 8), (8, 8)).add("input_x", (5, 32), (6, 32), (8, 32)),
    ]

    profiles = backend._artifact_profiles()

    assert profiles == (
        {
            "input_x": {"min_shape": (1, 32), "opt_shape": (2, 32), "max_shape": (4, 32)},
            "input_mask": {"min_shape": (1, 8), "opt_shape": (2, 8), "max_shape": (4, 8)},
        },
        {
            "input_x": {"min_shape": (5, 32), "opt_shape": (6, 32), "max_shape": (8, 32)},
            "input_mask": {"min_shape": (5, 8), "opt_shape": (6, 8), "max_shape": (8, 8)},
        },
    )
    assert all(tuple(profile) == ("input_x", "input_mask") for profile in profiles)


@pytest.mark.parametrize(
    ("minimum", "optimum", "maximum", "message"),
    [
        ((1, 32), (9, 32), (8, 32), "min <= opt <= max"),
        ((1, 32), (2,), (8, 32), "same rank"),
        ((0, 32), (2, 32), (8, 32), "positive integers"),
    ],
)
def test_artifact_profiles_reject_invalid_shape_bounds(minimum, optimum, maximum, message):
    backend = TensorRTBackend()
    backend._input_names = ["input_x"]
    backend._trt_optimization_profiles = [Profile().add("input_x", minimum, optimum, maximum)]

    with pytest.raises(ValueError, match=message):
        backend._artifact_profiles()


def test_artifact_profiles_require_engine_input_names():
    backend = TensorRTBackend()
    backend._input_names = ["input_x"]
    backend._trt_optimization_profiles = [Profile().add("input_tokens", (1, 32), (2, 32), (8, 32))]

    with pytest.raises(ValueError, match="profile inputs do not match the engine"):
        backend._artifact_profiles()


def test_artifact_samples_follow_tensorrt_engine_input_order(mocker):
    backend = TensorRTBackend()
    sample = mocker.Mock()
    backend._samples = (sample,)
    backend._graph_spec = mocker.Mock()
    backend._input_names = ["input_mask", "input_x"]
    artifact_input_sample = mocker.patch(
        "aitune.torch.backend.tensorrt.tensorrt_backend.artifact_input_sample", return_value=()
    )

    assert backend._artifact_sample_inputs() == ()
    artifact_input_sample.assert_called_once_with(
        backend._graph_spec,
        sample,
        recorded_names=["input_mask", "input_x"],
    )


def test_artifact_profile_input_bounds_reject_ranges_beyond_recorded_graph():
    inputs = (
        BoundedTensorSpec(
            name="input_x",
            dtype=DType.FLOAT32,
            min_shape=(1, IN_FEATURES),
            max_shape=(4, IN_FEATURES),
        ),
    )
    profiles = (
        {"input_x": {"min_shape": (1, IN_FEATURES), "opt_shape": (4, IN_FEATURES), "max_shape": (8, IN_FEATURES)}},
    )

    with pytest.raises(ValueError, match=r"profile 0 input 'input_x' axis 0.*output bounds cannot be established"):
        TensorRTBackend._validate_artifact_profile_input_bounds(inputs, profiles)


def test_artifact_profile_input_bounds_allow_ranges_within_recorded_graph():
    inputs = (
        BoundedTensorSpec(
            name="input_x",
            dtype=DType.FLOAT32,
            min_shape=(1, IN_FEATURES),
            max_shape=(8, IN_FEATURES),
        ),
    )
    profiles = (
        {"input_x": {"min_shape": (2, IN_FEATURES), "opt_shape": (4, IN_FEATURES), "max_shape": (6, IN_FEATURES)}},
    )

    TensorRTBackend._validate_artifact_profile_input_bounds(inputs, profiles)


@requires_cuda
def test_artifact_metadata_failure_does_not_fail_tensorrt_build(mock_tensorrt_components, mocker, tmp_path):
    model = ToyTorchModel().to("cuda").eval()
    backend = TensorRTBackend()
    create_artifact = mocker.patch.object(backend, "_create_artifact", side_effect=ValueError("unsupported interface"))

    backend.build(
        model,
        model.graph_spec(device="cuda"),
        model.sample_store(tmp_path, device="cuda"),
        device=torch.device("cuda"),
        cache_dir=tmp_path,
    )

    assert backend.is_active
    create_artifact.assert_not_called()
    backend.deactivate()
    backend.activate()
    create_artifact.assert_not_called()
    with pytest.raises(RuntimeError, match="unsupported interface"):
        backend.artifact()
    create_artifact.assert_called_once()


@requires_cuda
def test_checkpoint_loaded_backend_reconstructs_tensorrt_artifact(mock_tensorrt_components, tmp_path):
    _, _, mock_runtime = mock_tensorrt_components
    runtime = mock_runtime.return_value
    context, bindings, _, _, engine_info = runtime.create_execution_context.return_value
    engine_info.input_names = ["input_x"]
    engine_info.output_names = ["output"]
    runtime.create_execution_context.return_value = (
        context,
        bindings,
        ["input_x"],
        ["output"],
        engine_info,
    )
    model = ToyTorchModel().to("cuda").eval()
    samples = model.sample_store(tmp_path, batch_sizes=[BATCH_SIZE], device="cuda")
    backend = TensorRTBackend().build(
        model,
        model.graph_spec(device="cuda"),
        samples,
        device=torch.device("cuda"),
        cache_dir=tmp_path,
    )
    state = backend.to_dict()
    assert state[TensorRTBackend.STATE_SAMPLES] == samples.to_dict()
    assert "sample_inputs" not in state
    restored = TensorRTBackend.from_dict(model, state)

    restored.deploy(torch.device("cuda"))

    artifact = restored.artifact()
    assert tuple(sample.name for sample in artifact.sample_inputs) == ("input_x",)
    assert artifact.model.format == "tensorrt_plan"
    assert artifact.model.metadata["optimization_profiles"] == (
        {
            "input_x": {
                "min_shape": (BATCH_SIZE, IN_FEATURES),
                "opt_shape": (BATCH_SIZE, IN_FEATURES),
                "max_shape": (BATCH_SIZE, IN_FEATURES),
            },
        },
    )
    assert artifact.model.metadata == backend.artifact().model.metadata
    assert artifact.runtime == backend.artifact().runtime


def test_tensorrt_state_marks_runtime_artifacts_but_not_timing_cache(tmp_path):
    timing_cache = tmp_path / "timing.cache"
    backend = TensorRTBackend(TensorRTBackendConfig(timing_cache=timing_cache))
    backend._engine_artifact = ArtifactPath(tmp_path, Path("tensorrt/model.plan"))
    backend._trt_optimization_profiles_artifact = ArtifactPath(
        tmp_path,
        Path("tensorrt/model_optimization_profiles.json"),
    )
    sample = ((torch.randn(1, 4),), {})
    backend._graph_spec = make_graph_spec(_single_input, sample, sample[0][0])

    state_dict = backend.to_dict()

    assert isinstance(state_dict[TensorRTBackend.STATE_ENGINE_PATH], ArtifactPath)
    assert isinstance(state_dict[TensorRTBackend.STATE_TRT_OPTIMIZATION_PROFILES_PATH], ArtifactPath)
    assert state_dict[TensorRTBackend.STATE_CONFIG]["timing_cache"] == timing_cache


@requires_cuda
def test_tensorrt_backend_infer(tmp_path):
    """Test the inference functionality of TensorRTBackend with actual TensorRT.

    This test builds a model with TensorRT and performs actual inference
    to verify the correct functionality of the TensorRT backend.
    """
    # Create backend with default FP16 precision for faster build
    backend = TensorRTBackend()

    # Create model and test data
    device = torch.device("cuda")
    model = ToyTorchModel().to(device).eval()
    samples = model.samples(device=device)
    inputs = model.inputs(device=device)
    graph_spec = model.graph_spec(device=device)

    # Get reference output from the PyTorch model for comparison
    with torch.no_grad():
        reference_outputs = [model(tensor) for tensor in inputs]

    # Build model with TensorRT
    backend = backend.build(model, graph_spec, make_sample_store(samples, tmp_path), device=device, cache_dir=tmp_path)
    # Note: build() already calls activate() internally

    # Verify backend is properly initialized with actual TensorRT components
    assert backend is not None
    assert backend._context is not None
    assert backend._input_names is not None
    assert backend._output_names is not None

    # Perform inference with TensorRT
    output = backend.infer(inputs[0])

    # Verify output shape and values match the reference PyTorch output
    assert output.shape == (inputs[0].shape[0], OUT_FEATURES)
    # Use a relatively relaxed tolerance due to precision differences
    assert torch.allclose(output, reference_outputs[0], rtol=1e-2, atol=1e-2)


def test_tensorrt_backend_prepare_inputs(mocker):
    """Test the _prepare_inputs method using mocks instead of building an actual model."""
    from aitune.torch.backend.tensorrt.tensorrt_backend import TensorRTBackend

    backend = TensorRTBackend()
    backend._engine_info = mocker.MagicMock()
    backend._context = mocker.MagicMock()
    backend._context.get_tensor_shape.return_value = (1, IN_FEATURES)

    test_tensor = torch.randn(1, IN_FEATURES)

    # case 1: single arg only
    x_name = format_tensor_name("x", "input")
    args, kwargs = (test_tensor,), {}
    sample = (args, kwargs)
    backend._engine_info.input_names = [x_name]
    backend._graph_spec = make_graph_spec(_single_input, sample, sample)

    arguments = backend._graph_spec.forward_signature.normalize((test_tensor,), {}).arguments
    prepared_inputs = backend._prepare_inputs(arguments)
    assert torch.equal(prepared_inputs[x_name], test_tensor)

    # case 2: single kwarg only
    args, kwargs = (), {"x": test_tensor}
    sample = (args, kwargs)
    backend._engine_info.input_names = [x_name]
    backend._graph_spec = make_graph_spec(_single_input, sample, sample)

    arguments = backend._graph_spec.forward_signature.normalize((), {"x": test_tensor}).arguments
    prepared_inputs = backend._prepare_inputs(arguments)
    assert torch.equal(prepared_inputs[x_name], test_tensor)

    # case 3: single arg and single kwarg
    args, kwargs = (test_tensor,), {"x": test_tensor}
    sample = (args, kwargs)
    arg_name = format_tensor_name("arg", "input")
    backend._engine_info.input_names = [arg_name, x_name]
    backend._graph_spec = make_graph_spec(_two_inputs, sample, sample)

    arguments = backend._graph_spec.forward_signature.normalize((test_tensor,), {"x": test_tensor}).arguments
    prepared_inputs = backend._prepare_inputs(arguments)
    assert torch.equal(prepared_inputs[arg_name], test_tensor)
    assert torch.equal(prepared_inputs[x_name], test_tensor)


@pytest.mark.parametrize("use_graph", [False, True])
def test_prepare_outputs_applies_mutable_tensor_and_scalar_state(mocker, use_graph):
    class StatefulDecoder(torch.nn.Module):
        def forward(self, x, cache, index):
            cache[0] = x + 1
            index[0] += 1
            return x * 2

    model = StatefulDecoder().eval()
    x = torch.ones(2)
    graph_spec = make_recorded_graph_spec(model, ((x, [None], [0]), {}), strict=True)
    backend = TensorRTBackend()
    backend._graph_spec = graph_spec
    state_output = x + 1
    backend._output_allocator = mocker.Mock(
        outputs=dict(zip(graph_spec.output_names(), (x * 2, state_output), strict=True))
    )
    if use_graph:
        backend._cuda_graphs.active = CudaGraphProfile(mocker.Mock(), backend._output_allocator, graph=mocker.Mock())
    cache = [None]
    index = [0]
    arguments = graph_spec.forward_signature.normalize((x, cache, index), {}).arguments

    result = backend._prepare_outputs_for_return(arguments)

    torch.testing.assert_close(result, x * 2)
    torch.testing.assert_close(cache[0], x + 1)
    assert index == [1]
    if use_graph:
        state_output.fill_(99)
        torch.testing.assert_close(cache[0], x + 1)
    else:
        assert cache[0] is state_output


@pytest.mark.parametrize("reject_allocator", [False, True])
def test_create_output_allocator_uses_supplied_context(mocker, reject_allocator):
    backend = TensorRTBackend()
    backend._engine_info = mocker.Mock(output_input_aliases={"cache_output": "cache_input"})
    backend._output_names = ["value", "cache_output"]
    backend._context = mocker.Mock()
    backend._output_allocator = mocker.Mock()
    base_allocator = backend._output_allocator
    create_allocator = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.TorchOutputAllocator")
    context = mocker.Mock()
    context.set_output_allocator.return_value = not reject_allocator

    if reject_allocator:
        with pytest.raises(RuntimeError, match="Failed to set output allocator"):
            backend._create_output_allocator(context)
    else:
        assert backend._create_output_allocator(context) is create_allocator.return_value

    create_allocator.assert_called_once_with(engine_info=backend._engine_info)
    context.set_output_allocator.assert_called_once_with("value", create_allocator.return_value)
    backend._context.set_output_allocator.assert_not_called()
    assert backend._output_allocator is base_allocator


def test_alias_binding_uses_input_address_instead_of_output_allocator(mocker):
    backend = TensorRTBackend()
    backend._engine_info = mocker.Mock(output_input_aliases={"cache_output": "cache_input"})
    backend._output_names = ["value", "cache_output"]
    backend._context = mocker.MagicMock()
    backend._context.set_output_allocator.return_value = True
    backend._context.set_input_shape.return_value = True
    backend._context.set_tensor_address.return_value = True
    backend._output_allocator = mocker.Mock()
    backend._io_tensors = {"cache_input": {"shape": (2,)}}
    cache = mocker.MagicMock()
    cache.is_contiguous.return_value = True
    cache.is_cuda = True
    cache.shape = (2,)
    cache.dtype = torch.float32
    cache.data_ptr.return_value = 123

    backend._configure_output_bindings(backend._context, backend._output_allocator)
    backend._set_input_tensors({"cache_input": cache})

    backend._context.set_output_allocator.assert_called_once_with("value", backend._output_allocator)
    assert backend._context.set_tensor_address.call_args_list == [
        mocker.call("cache_input", 123),
        mocker.call("cache_output", 123),
    ]
    assert backend._aliased_outputs == {"cache_output": cache}


def test_prepare_outputs_restores_aliased_state_buffer(mocker):
    class StatefulDecoder(torch.nn.Module):
        def forward(self, x, cache):
            cache[0].add_(x)
            return x * 2

    model = StatefulDecoder().eval()
    x = torch.ones(2)
    graph_spec = make_recorded_graph_spec(model, ((x, [torch.zeros(2)]), {}), strict=True)
    output_name, state_name = graph_spec.output_names()
    runtime_output = torch.full((2,), 2.0)
    state = [torch.zeros(2)]
    state_input_name = format_tensor_name(graph_spec.input_spec.tensor_data[1][0].path, "input")
    backend = TensorRTBackend()
    backend._graph_spec = graph_spec
    backend._output_input_aliases = {state_name: state_input_name}
    backend._aliased_outputs = {state_name: state[0]}
    backend._output_allocator = mocker.Mock(outputs={output_name: runtime_output})
    arguments = graph_spec.forward_signature.normalize((x, state), {}).arguments

    result = backend._prepare_outputs_for_return(arguments)

    assert result is runtime_output
    assert state[0] is backend._aliased_outputs[state_name]


@requires_cuda
def test_backend_inference_returns_copy_of_tensors(tmp_path):
    """The test validates whether backend returns a copy of tensor and not the view of the allocated output.

    This is important if user invokes several infer functions and the latter don't overwrite the previous results.
    """

    class AddOneModule(torch.nn.Module):
        def forward(self, x):
            return x + 1

    model = AddOneModule()
    device = torch.device("cuda")
    model.to(device)
    model.eval()
    x = torch.tensor([[1, 1]], device=device)
    args, kwargs = (x,), {}
    graph_spec = make_recorded_graph_spec(model, (args, kwargs))

    backend = TensorRTBackend()
    backend = backend.build(
        model, graph_spec, make_sample_store([(args, kwargs)], tmp_path), device=device, cache_dir=tmp_path
    )

    output1 = backend.infer(x)
    output2 = backend.infer(x + 1)  # this call should not alter the previous result
    backend.deactivate()

    assert output1.equal(torch.tensor([[2, 2]], device=device))
    assert output2.equal(torch.tensor([[3, 3]], device=device))


@requires_cuda
@pytest.mark.parametrize("use_dynamo", [True, False], ids=["use_dynamo_true", "use_dynamo_false"])
def test_backend_handle_args_kwargs(tmp_path, use_dynamo):
    """The test validates backend against args and kwargs handling."""

    class TestModule(torch.nn.Module):
        def forward(self, x, y):
            return x + 1, y + 2

    model = TestModule()
    device = torch.device("cuda")
    model.to(device)
    model.eval()
    x = torch.tensor([[1, 1]], device=device)
    y = torch.tensor([[1, 1]], device=device)
    args, kwargs = (x,), {"y": y}
    graph_spec = make_recorded_graph_spec(model, (args, kwargs))

    config = TensorRTBackendConfig(use_dynamo=use_dynamo)
    backend = TensorRTBackend(config=config)
    backend = backend.build(
        model, graph_spec, make_sample_store([(args, kwargs)], tmp_path), device=device, cache_dir=tmp_path
    )

    res_x, res_y = backend.infer(x, y=y)
    backend.deactivate()

    assert res_x.equal(torch.tensor([[2, 2]], device=device))
    assert res_y.equal(torch.tensor([[3, 3]], device=device))


@requires_cuda
def test_tensorrt_backend_deactivate(tmp_path):
    """Test the deactivate method."""
    # Create backend
    backend = TensorRTBackend()

    # Create model and test data
    device = torch.device("cuda")
    model = ToyTorchModel().to(device).eval()
    samples = model.samples(device=device)
    graph_spec = model.graph_spec(device=device)

    # Build model
    backend = backend.build(model, graph_spec, make_sample_store(samples, tmp_path), device=device, cache_dir=tmp_path)
    # Note: build() already calls activate() internally

    # Verify components are set up
    assert backend._context is not None
    assert backend._io_tensors is not None
    assert backend._input_names is not None
    assert backend._output_names is not None
    assert backend._engine_info is not None

    # Test deactivation
    backend.deactivate()
    assert not hasattr(backend, "_context")
    assert not hasattr(backend, "_io_tensors")
    assert backend._input_names is not None
    assert backend._output_names is not None
    assert not hasattr(backend, "_engine_info")
    assert not hasattr(backend, "_cuda_stream")
    assert not hasattr(backend, "_start_time")
    assert not hasattr(backend, "_end_time")
    assert not hasattr(backend, "_outputs")


@requires_cuda
def test_tensorrt_backend_integration(tmp_path):
    """Integration test for TensorRTBackend with actual TensorRT.

    This test is skipped by default and should be run only in environments
    with TensorRT properly installed.
    """
    backend = TensorRTBackend()

    # Create model and test data
    device = torch.device("cuda")
    model = ToyTorchModel().to(device).eval()
    samples = model.samples([BATCH_SIZE], device=device)
    graph_spec = model.graph_spec(device=device)

    # Build model
    backend = backend.build(model, graph_spec, make_sample_store(samples, tmp_path), device=device, cache_dir=tmp_path)

    # Verify backend is properly initialized
    assert backend is not None
    # Note: build() already calls activate() internally

    # Test inference
    inputs = model.inputs(device=device)
    output = backend.infer(inputs[0])
    assert output.shape == (BATCH_SIZE, OUT_FEATURES)

    # Test deactivation
    backend.deactivate()


@requires_cuda
def test_build_with_dynamic_shapes(tmp_path, mocker):
    """Test building with dynamic shapes."""
    mock_builder_class = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.TensorRTBuilder")
    mock_builder = mocker.MagicMock()
    mock_runtime_class = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.TensorRTRuntime")
    mock_runtime = mock_runtime_class.return_value

    # Mock the create_execution_context method to return the expected 4 values
    mock_context = mocker.MagicMock()
    mock_bindings = {}
    mock_input_names = ["x"]
    mock_output_names = ["outputs_0"]

    # Mock engine info
    mock_engine_info = mocker.MagicMock()
    mock_engine_info.input_names = ["x"]
    mock_engine_info.output_names = [
        "outputs_0",
    ]
    mock_engine_info.input_shapes = {"x": (BATCH_SIZE, IN_FEATURES)}
    mock_engine_info.output_shapes = {
        "outputs_0": (BATCH_SIZE, OUT_FEATURES),
    }
    mock_engine_info.input_dtypes = {"x": torch.float32}
    mock_engine_info.output_dtypes = {"outputs_0": torch.float32}

    mock_runtime.create_execution_context.return_value = (
        mock_context,
        mock_bindings,
        mock_input_names,
        mock_output_names,
        mock_engine_info,
    )

    mock_builder_class.return_value = mock_builder
    mock_runtime_class.return_value = mock_runtime

    # Create dummy engine file so .stat().st_size works after mocked build
    (tmp_path / "tensorrt").mkdir()
    (tmp_path / "tensorrt" / "model.plan").write_bytes(b"fake")

    # Create backend with dynamic shapes
    backend = TensorRTBackend()

    # Create model and test data
    batch_sizes = [1, 2, 4]
    device = torch.device("cuda")

    model = ToyTorchModel().to(device).eval()
    samples = make_sample_store(model.samples(batch_sizes=batch_sizes, device=device), tmp_path, "samples")
    graph_spec = model.graph_spec(batch_sizes=batch_sizes, device=device)

    # Build the model
    _ = backend.build(model, graph_spec, samples, device=device, cache_dir=tmp_path)

    # Verify builder was initialized with profiles
    mock_builder_class.assert_called_once()
    call_kwargs = mock_builder_class.call_args.kwargs
    assert "profiles" in call_kwargs
    assert isinstance(call_kwargs["profiles"], list)
    assert len(call_kwargs["profiles"]) == 1  # Single profile with min/max range

    # Verify the TensorRTBuilder.build method was called
    mock_builder.build.assert_called_once()

    # Verify runtime was created
    mock_runtime_class.assert_called_once()

    # Verify runtime was initialized
    mock_runtime.load_engine.assert_called_once()
    mock_runtime.create_execution_context.assert_called_once()


@requires_cuda
def test_build_without_dynamic_shapes(tmp_path, mocker):
    """Test building without dynamic shapes (standard case)."""
    mock_builder_class = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.TensorRTBuilder")
    mock_builder = mock_builder_class.return_value

    mock_runtime_class = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.TensorRTRuntime")
    mock_runtime = mock_runtime_class.return_value

    # Mock the create_execution_context method to return the expected 4 values
    mock_context = mocker.MagicMock()
    mock_bindings = {}
    mock_input_names = ["x"]
    mock_output_names = ["outputs_0"]

    # Mock engine info
    mock_engine_info = mocker.MagicMock()
    mock_engine_info.input_names = ["x"]
    mock_engine_info.output_names = [
        "outputs_0",
    ]
    mock_engine_info.input_shapes = {"x": (BATCH_SIZE, IN_FEATURES)}
    mock_engine_info.output_shapes = {
        "outputs_0": (BATCH_SIZE, OUT_FEATURES),
    }
    mock_engine_info.input_dtypes = {"x": torch.float32}
    mock_engine_info.output_dtypes = {"outputs_0": torch.float32}

    mock_runtime.create_execution_context.return_value = (
        mock_context,
        mock_bindings,
        mock_input_names,
        mock_output_names,
        mock_engine_info,
    )

    mock_builder_class.return_value = mock_builder
    mock_runtime_class.return_value = mock_runtime

    # Create dummy engine file so .stat().st_size works after mocked build
    (tmp_path / "tensorrt").mkdir()
    (tmp_path / "tensorrt" / "model.plan").write_bytes(b"fake")

    # Create backend without setting any dynamic shapes
    backend = TensorRTBackend()

    # Create model and test data
    device = torch.device("cuda")
    model = ToyTorchModel().to(device).eval()
    batch_sizes = [BATCH_SIZE]
    samples = make_sample_store(model.samples(batch_sizes=batch_sizes, device=device), tmp_path, "samples")
    graph_spec = model.graph_spec(batch_sizes=batch_sizes, device=device)

    # Build the model
    _ = backend.build(model, graph_spec, samples, device=device, cache_dir=tmp_path)

    # Verify builder was initialized with profiles
    mock_builder_class.assert_called_once()
    call_kwargs = mock_builder_class.call_args.kwargs
    assert "profiles" in call_kwargs
    assert isinstance(call_kwargs["profiles"], list)
    assert len(call_kwargs["profiles"]) == 1  # Single profile for single batch size

    # Verify the TensorRTBuilder.build method was called
    mock_builder.build.assert_called_once()

    # Verify runtime was created
    mock_runtime_class.assert_called_once()

    # Verify runtime was initialized
    mock_runtime.load_engine.assert_called_once()
    mock_runtime.create_execution_context.assert_called_once()


@requires_cuda
def test_serialization(tmp_path):
    """Test serialization and deserialization of TensorRTBackend.

    This test verifies that a TensorRTBackend can be serialized to a dictionary
    and deserialized back while maintaining the same inference behavior.
    """
    # Create backend with FP16 precision for faster build
    backend = TensorRTBackend()

    # Create model and test data
    device = torch.device("cuda")
    model = ToyTorchModel().to(device).eval()
    samples = model.samples(device=device)
    inputs = model.inputs(device=device)
    graph_spec = model.graph_spec(device=device)

    # Build model
    backend = backend.build(model, graph_spec, make_sample_store(samples, tmp_path), device=device, cache_dir=tmp_path)

    # Get reference output
    reference_output = backend.infer(inputs[0])

    # Serialize to dictionary
    state_dict = backend.to_dict()  # type: ignore

    # Save and load state dict
    torch.save(state_dict, tmp_path / "state_dict.pth")

    # Create new backend from loaded state dict
    model = ToyTorchModel().to("cuda").eval()
    loaded_backend = TensorRTBackend.from_dict(model, torch_load_with_custom_types(tmp_path / "state_dict.pth"))
    loaded_backend.activate()

    # Verify inference results match
    loaded_output = loaded_backend.infer(inputs[0])
    torch.testing.assert_close(reference_output, loaded_output, rtol=1e-2, atol=1e-2)


def test_get_profiles_single_profile():
    """Test the _get_profiles_from_shapes method."""
    backend = TensorRTBackend()
    sample = ((torch.randn(1, IN_FEATURES),), {})
    backend._graph_spec = make_graph_spec(
        _single_input,
        sample,
        (torch.randn(1, OUT_FEATURES),),
    )
    update_input_spec(backend._graph_spec, ((torch.randn(2, IN_FEATURES),), {}))
    update_input_spec(backend._graph_spec, ((torch.randn(4, IN_FEATURES),), {}))

    profiles = backend.get_profiles(graph_spec=backend._graph_spec, samples=[])
    assert len(profiles) == 1

    pr = profiles[0]
    input_name = format_tensor_name("x", "input")
    assert pr[input_name].min == (1, IN_FEATURES)
    assert pr[input_name].opt == (4, IN_FEATURES)
    assert pr[input_name].max == (4, IN_FEATURES)


def test_get_profiles_uses_explicit_shape_range():
    backend = TensorRTBackend()
    sample = ((torch.randn(2, IN_FEATURES),), {})
    backend._graph_spec = make_graph_spec(_single_input, sample, (torch.randn(2, OUT_FEATURES),))
    backend._graph_spec.dynamic_shapes = {
        "x": (BatchDim("batch", min=1, opt=2, max=8), IN_FEATURES),
    }

    profile = backend.get_profiles(graph_spec=backend._graph_spec, samples=[])[0]

    input_name = format_tensor_name("x", "input")
    assert profile[input_name].min == (1, IN_FEATURES)
    assert profile[input_name].opt == (2, IN_FEATURES)
    assert profile[input_name].max == (8, IN_FEATURES)


def test_get_profiles_rejects_explicit_shapes_with_user_profiles():
    configured_profile = TensorRTProfile().add_input_shape(
        path="x", min_shape=(1, IN_FEATURES), opt_shape=(2, IN_FEATURES), max_shape=(8, IN_FEATURES)
    )
    backend = TensorRTBackend(TensorRTBackendConfig(profiles=[configured_profile]))
    graph_spec = make_graph_spec(_single_input, ((torch.randn(2, IN_FEATURES),), {}))
    graph_spec.dynamic_shapes = {
        "x": (BatchDim("batch", min=1, opt=2, max=8), IN_FEATURES),
    }

    with pytest.raises(AITuneUserInputError, match="cannot be provided together"):
        backend.get_profiles(graph_spec=graph_spec, samples=[])


def test_get_profiles_uses_backend_safe_compound_names():
    def nested_input(inner):
        return inner["a"]

    sample = ((), {"inner": {"a": torch.randn(1, IN_FEATURES)}})
    backend = TensorRTBackend()
    backend._graph_spec = make_graph_spec(nested_input, sample, nested_input(**sample[1]))

    profile = backend.get_profiles(graph_spec=backend._graph_spec, samples=[])[0]

    assert profile[format_tensor_name(("inner", "a"), "input")].min == (1, IN_FEATURES)


def test_profiles_eq():
    profile1 = TensorRTProfile().add_input_shape("x", (1, IN_FEATURES), (1, IN_FEATURES), (1, IN_FEATURES))
    profile2 = TensorRTProfile().add_input_shape("x", (1, IN_FEATURES), (1, IN_FEATURES), (1, IN_FEATURES))
    assert profile1 == profile2
    assert hash(profile1) == hash(profile2)

    profile1 = TensorRTProfile().add_input_shape("x", (1, IN_FEATURES), (1, IN_FEATURES), (1, IN_FEATURES))
    profile2 = TensorRTProfile().add_input_shape("y", (1, IN_FEATURES), (1, IN_FEATURES), (1, IN_FEATURES))
    assert profile1 != profile2

    profile1 = TensorRTProfile().add_input_shape("x", (2, IN_FEATURES), (2, IN_FEATURES), (2, IN_FEATURES))
    profile2 = TensorRTProfile().add_input_shape("x", (1, IN_FEATURES), (1, IN_FEATURES), (1, IN_FEATURES))
    assert profile1 != profile2


def test_exception_when_max_num_samples_stored_is_set_to_1():
    with pytest.raises(ValueError):
        TensorRTBackend(config=TensorRTBackendConfig(profiles=TensorRTProfileMode.SAMPLES_USED))


@pytest.fixture
def global_config_max_num_samples_all(mocker):
    mock_global_config = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.global_config")
    mock_global_config.max_num_samples_stored = float("inf")
    return mock_global_config


def test_get_profiles_multiple_profiles(global_config_max_num_samples_all):
    """Test the get_profiles method with multiple profiles."""

    backend = TensorRTBackend(config=TensorRTBackendConfig(profiles=TensorRTProfileMode.SAMPLES_USED))
    sample = ((torch.randn(1, IN_FEATURES),), {})
    backend._graph_spec = make_graph_spec(
        _single_input,
        sample,
        (torch.randn(1, OUT_FEATURES),),
        batch_size=1,
    )
    update_input_spec(backend._graph_spec, ((torch.randn(8, IN_FEATURES),), {}), batch_size=8)

    profiles = backend.get_profiles(
        graph_spec=backend._graph_spec,
        samples=[
            ((torch.randn(1, IN_FEATURES),), {}),
            ((torch.randn(8, IN_FEATURES),), {}),
        ],
    )
    assert len(profiles) == 3

    input_name = format_tensor_name("x", "input")
    pr = profiles[0]
    assert pr[input_name].min == (1, IN_FEATURES)
    assert pr[input_name].opt == (1, IN_FEATURES)
    assert pr[input_name].max == (1, IN_FEATURES)

    pr = profiles[1]
    assert pr[input_name].min == (8, IN_FEATURES)
    assert pr[input_name].opt == (8, IN_FEATURES)
    assert pr[input_name].max == (8, IN_FEATURES)

    fallback = profiles[2][input_name]
    assert fallback.min == (1, IN_FEATURES)
    assert fallback.max == (8, IN_FEATURES)


def test_samples_used_profiles_include_wide_fallback(global_config_max_num_samples_all):
    """Exact sample profiles also need a range for unrecorded shapes."""
    samples = [((torch.randn(batch, length),), {}) for batch, length in ((1, 64), (2, 128), (4, 256))]
    backend = TensorRTBackend(config=TensorRTBackendConfig(profiles=TensorRTProfileMode.SAMPLES_USED))
    graph_spec = make_graph_spec(_single_input, samples[0], (torch.randn(1, 64),), batch_size=1)
    for batch_size, sample in zip((2, 4), samples[1:], strict=True):
        update_input_spec(graph_spec, sample, batch_size=batch_size)
    # Show that sequence length varies independently of batch size; otherwise
    # the recorded shapes imply length = batch * 64.
    update_input_spec(graph_spec, ((torch.randn(2, 64),), {}), batch_size=2)
    graph_spec.update_max_batch_size(8)

    profiles = backend.get_profiles(graph_spec=graph_spec, samples=samples)

    input_name = format_tensor_name("x", "input")
    assert len(profiles) == 4
    assert [profile[input_name].opt for profile in profiles[:3]] == [(1, 64), (2, 128), (4, 256)]
    fallback = profiles[-1][input_name]
    assert fallback.min == (1, 64)
    assert fallback.max == (8, 256)
    assert all(
        minimum <= optimal <= maximum
        for minimum, optimal, maximum in zip(fallback.min, fallback.opt, fallback.max, strict=True)
    )
    backend._trt_optimization_profiles = profiles
    assert backend._find_optimization_profile({input_name: torch.randn(2, 128)}) == 1
    assert backend._find_optimization_profile({input_name: torch.randn(3, 128)}) == 3


def test_samples_used_static_shape_has_no_fallback(global_config_max_num_samples_all):
    """A fixed-shape sample needs no additional range profile."""
    sample = ((torch.randn(1, IN_FEATURES),), {})
    graph_spec = make_graph_spec(_single_input, sample, (torch.randn(1, IN_FEATURES),), batch_size=1)
    backend = TensorRTBackend(config=TensorRTBackendConfig(profiles=TensorRTProfileMode.SAMPLES_USED))

    profiles = backend.get_profiles(graph_spec=graph_spec, samples=[sample])

    assert len(profiles) == 1


def test_get_profiles_multiple_profiles_with_kwargs(global_config_max_num_samples_all):
    """Test the _get_profiles method with multiple profiles."""

    samples = [
        ((torch.randn(1, IN_FEATURES),), {"input_tensor": torch.randn(1, IN_FEATURES)}),
        ((torch.randn(8, IN_FEATURES),), {"input_tensor": torch.randn(8, IN_FEATURES)}),
    ]

    backend = TensorRTBackend(config=TensorRTBackendConfig(profiles=TensorRTProfileMode.SAMPLES_USED))
    backend._graph_spec = make_graph_spec(
        _profile_inputs,
        samples[0],
        (torch.randn(1, OUT_FEATURES),),
        batch_size=1,
    )
    update_input_spec(backend._graph_spec, samples[1], batch_size=8)

    profiles = backend.get_profiles(graph_spec=backend._graph_spec, samples=samples)
    assert len(profiles) == 3

    x_name = format_tensor_name("x", "input")
    input_tensor_name = format_tensor_name("input_tensor", "input")
    pr = profiles[0]
    assert pr[x_name].min == (1, IN_FEATURES)
    assert pr[x_name].opt == (1, IN_FEATURES)
    assert pr[x_name].max == (1, IN_FEATURES)

    assert pr[input_tensor_name].min == (1, IN_FEATURES)
    assert pr[input_tensor_name].opt == (1, IN_FEATURES)
    assert pr[input_tensor_name].max == (1, IN_FEATURES)

    pr = profiles[1]
    assert pr[x_name].min == (8, IN_FEATURES)
    assert pr[x_name].opt == (8, IN_FEATURES)
    assert pr[x_name].max == (8, IN_FEATURES)

    assert pr[input_tensor_name].min == (8, IN_FEATURES)
    assert pr[input_tensor_name].opt == (8, IN_FEATURES)
    assert pr[input_tensor_name].max == (8, IN_FEATURES)

    for name in (x_name, input_tensor_name):
        assert profiles[2][name].min == (1, IN_FEATURES)
        assert profiles[2][name].max == (8, IN_FEATURES)


def test_get_profiles_with_user_provided_profiles():
    """Test the _get_profiles method with user provided profiles."""

    config_profiles = [
        TensorRTProfile().add_input_shape(
            path="x", min_shape=(1, IN_FEATURES), opt_shape=(2, IN_FEATURES), max_shape=(4, IN_FEATURES)
        )
    ]
    backend = TensorRTBackend(TensorRTBackendConfig(profiles=config_profiles))
    backend._graph_spec = make_graph_spec(
        _single_input,
        ((torch.randn(1, IN_FEATURES),), {}),
        (torch.randn(1, OUT_FEATURES),),
    )
    profiles = backend.get_profiles(graph_spec=backend._graph_spec, samples=[])
    assert len(profiles) == 1
    input_name = format_tensor_name("x", "input")
    assert profiles[0][input_name].min == (1, IN_FEATURES)
    assert profiles[0][input_name].opt == (2, IN_FEATURES)
    assert profiles[0][input_name].max == (4, IN_FEATURES)


def test_get_profiles_rejects_unknown_user_profile_input():
    profile = TensorRTProfile().add_input_shape(
        path="unknown", min_shape=(1, IN_FEATURES), opt_shape=(2, IN_FEATURES), max_shape=(4, IN_FEATURES)
    )
    backend = TensorRTBackend(TensorRTBackendConfig(profiles=[profile]))
    graph_spec = make_graph_spec(
        _single_input,
        ((torch.randn(1, IN_FEATURES),), {}),
        (torch.randn(1, OUT_FEATURES),),
    )

    with pytest.raises(AITuneUserInputError, match="unknown"):
        backend.get_profiles(graph_spec=graph_spec, samples=[])


def test_get_profiles_rejects_missing_user_profile_input():
    profile = TensorRTProfile().add_input_shape(
        path="x", min_shape=(1, IN_FEATURES), opt_shape=(2, IN_FEATURES), max_shape=(4, IN_FEATURES)
    )
    backend = TensorRTBackend(TensorRTBackendConfig(profiles=[profile]))
    graph_spec = make_graph_spec(
        _two_inputs,
        ((torch.randn(1, IN_FEATURES), torch.randn(1, IN_FEATURES)), {}),
        (torch.randn(1, OUT_FEATURES),),
    )

    missing_name = format_tensor_name("arg", "input")
    with pytest.raises(AITuneUserInputError, match=missing_name):
        backend.get_profiles(graph_spec=graph_spec, samples=[])


def test_save_and_load_trt_optimization_profiles(tmp_path, global_config_max_num_samples_all):
    backend = TensorRTBackend(config=TensorRTBackendConfig(profiles=TensorRTProfileMode.SAMPLES_USED))
    backend._graph_spec = make_graph_spec(
        _single_input_with_options,
        ((torch.randn(1, IN_FEATURES),), {}),
        (torch.randn(1, OUT_FEATURES),),
        batch_size=1,
    )
    update_input_spec(backend._graph_spec, ((torch.randn(8, IN_FEATURES),), {}), batch_size=8)
    samples = [
        ((torch.randn(1, IN_FEATURES),), {"input_tensor": torch.randn(1, IN_FEATURES)}),
        ((torch.randn(8, IN_FEATURES),), {"input_tensor": torch.randn(8, IN_FEATURES)}),
    ]
    profiles = backend.get_profiles(graph_spec=backend._graph_spec, samples=samples)
    assert len(profiles) == 3

    trt_optimization_profiles_path = backend._save_trt_optimization_profiles(profiles, tmp_path)

    assert trt_optimization_profiles_path.exists()

    loaded_profiles = backend._load_trt_optimization_profiles(trt_optimization_profiles_path)

    assert len(loaded_profiles) == 3
    input_name = format_tensor_name("x", "input")
    assert loaded_profiles[0][input_name].min == (1, IN_FEATURES)
    assert loaded_profiles[0][input_name].opt == (1, IN_FEATURES)
    assert loaded_profiles[0][input_name].max == (1, IN_FEATURES)

    assert loaded_profiles[1][input_name].min == (8, IN_FEATURES)
    assert loaded_profiles[1][input_name].opt == (8, IN_FEATURES)
    assert loaded_profiles[1][input_name].max == (8, IN_FEATURES)

    assert loaded_profiles[2][input_name].min == (1, IN_FEATURES)
    assert loaded_profiles[2][input_name].max == (8, IN_FEATURES)


def test_set_optimization_profiles_01(mocker, global_config_max_num_samples_all):
    backend = TensorRTBackend(config=TensorRTBackendConfig(profiles=TensorRTProfileMode.SAMPLES_USED))
    backend._trt_optimization_profiles = [
        Profile().add("args_0", (1, IN_FEATURES), (1, IN_FEATURES), (1, IN_FEATURES)),
        Profile().add("args_0", (8, IN_FEATURES), (8, IN_FEATURES), (8, IN_FEATURES)),
    ]
    mock_context = mocker.MagicMock()
    backend._context = mock_context
    backend._cuda_stream = mocker.MagicMock()
    backend._cuda_stream.cuda_stream = "stream"

    backend._set_optimization_profiles({"args_0": torch.randn(1, IN_FEATURES)})
    mock_context.set_optimization_profile_async.assert_called_once_with(0, "stream")

    backend._set_optimization_profiles({"args_0": torch.randn(8, IN_FEATURES)})
    mock_context.set_optimization_profile_async.assert_called_with(1, "stream")


def test_set_optimization_profiles_rejects_failed_context_update(mocker, global_config_max_num_samples_all):
    backend = TensorRTBackend(config=TensorRTBackendConfig(profiles=TensorRTProfileMode.SAMPLES_USED))
    backend._trt_optimization_profiles = [
        Profile().add("args_0", (1, IN_FEATURES), (1, IN_FEATURES), (1, IN_FEATURES)),
        Profile().add("args_0", (8, IN_FEATURES), (8, IN_FEATURES), (8, IN_FEATURES)),
    ]
    backend._context = mocker.MagicMock()
    backend._context.set_optimization_profile_async.return_value = False
    backend._cuda_stream = mocker.MagicMock()
    backend._cuda_stream.cuda_stream = "stream"

    with pytest.raises(RuntimeError, match="TensorRT rejected optimization profile 1"):
        backend._set_optimization_profiles({"args_0": torch.randn(8, IN_FEATURES)})


def test_set_input_tensors_rejects_invalid_shape(mocker):
    backend = TensorRTBackend(TensorRTBackendConfig(use_cuda_graphs=False))
    backend._context = mocker.MagicMock()
    backend._context.set_input_shape.return_value = False
    backend._context.active_optimization_profile = 1
    backend._io_tensors = {"args_0": {"shape": (-1, IN_FEATURES)}}
    tensor = mocker.MagicMock()
    tensor.is_contiguous.return_value = True
    tensor.is_cuda = True
    tensor.shape = (BATCH_SIZE, IN_FEATURES)
    tensor.dtype = torch.float32

    with pytest.raises(RuntimeError, match="TensorRT rejected shape") as error:
        backend._set_input_tensors({"args_0": tensor})

    assert "optimization profile 1" in str(error.value)
    assert "engine shape is (-1, 32)" in str(error.value)


def test_set_input_tensors_rejects_invalid_address(mocker):
    backend = TensorRTBackend(TensorRTBackendConfig(use_cuda_graphs=False))
    backend._context = mocker.MagicMock()
    backend._context.set_input_shape.return_value = True
    backend._context.set_tensor_address.return_value = False
    backend._io_tensors = {"args_0": {"shape": (-1, IN_FEATURES)}}
    tensor = mocker.MagicMock()
    tensor.is_contiguous.return_value = True
    tensor.is_cuda = True
    tensor.shape = (BATCH_SIZE, IN_FEATURES)
    tensor.dtype = torch.float32
    tensor.data_ptr.return_value = 123

    with pytest.raises(RuntimeError, match="TensorRT rejected the address for input 'args_0'"):
        backend._set_input_tensors({"args_0": tensor})


def test_infer_selects_optimization_profile_before_setting_inputs(mocker):
    backend = TensorRTBackend(TensorRTBackendConfig(use_cuda_graphs=False))
    backend._graph_spec = mocker.MagicMock()
    backend._graph_spec.forward_signature.normalize.return_value.arguments = {}
    backend._context = mocker.MagicMock()
    backend._context.execute_async_v3.return_value = True
    backend._cuda_stream = mocker.MagicMock()
    backend._cuda_stream.cuda_stream = "stream"
    backend._start_time = mocker.MagicMock()
    backend._end_time = mocker.MagicMock()
    backend._prepare_inputs = mocker.MagicMock(return_value={"args_0": mocker.MagicMock()})
    backend._prepare_outputs_for_return = mocker.MagicMock(return_value="output")
    mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.torch.cuda.stream")
    current_stream = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.torch.cuda.current_stream")
    calls = []
    backend._set_optimization_profiles = mocker.MagicMock(side_effect=lambda inputs: calls.append("profile"))
    backend._set_input_tensors = mocker.MagicMock(side_effect=lambda inputs: calls.append("inputs"))

    assert backend._infer() == "output"
    backend._cuda_stream.wait_stream.assert_called_once_with(current_stream.return_value)
    assert calls == ["profile", "inputs"]


def test_set_optimization_profiles_additional_kwargs(mocker, global_config_max_num_samples_all):
    backend = TensorRTBackend(config=TensorRTBackendConfig(profiles=TensorRTProfileMode.SAMPLES_USED))
    backend._trt_optimization_profiles = [
        # first profile with args and kwargs
        Profile().add("args_0", (1, 32), (1, 32), (1, 32)).add("kwargs_input_tensor", (1, 64), (1, 64), (1, 64)),
        # second profile without kwargs_input_tensor
        Profile().add("args_0", (8, 128), (8, 128), (8, 128)),
        # third profile with additional args
        Profile().add("args_0", (8, 256), (8, 256), (8, 256)).add("args_1", (8, 256), (8, 256), (8, 256)),
    ]
    mock_context = mocker.MagicMock()
    backend._context = mock_context
    backend._cuda_stream = mocker.MagicMock()
    backend._cuda_stream.cuda_stream = "stream"

    backend._set_optimization_profiles({
        "args_0": torch.randn(1, 32),
        "kwargs_input_tensor": torch.randn(1, 64),
    })
    mock_context.set_optimization_profile_async.assert_called_once_with(0, "stream")

    backend._set_optimization_profiles({"args_0": torch.randn(8, 128)})
    mock_context.set_optimization_profile_async.assert_called_with(1, "stream")

    backend._set_optimization_profiles({"args_0": torch.randn(8, 256), "args_1": torch.randn(8, 256)})
    mock_context.set_optimization_profile_async.assert_called_with(2, "stream")

    with pytest.raises(RuntimeError):
        backend._set_optimization_profiles({"args_0": torch.randn(8, 128), "kwargs_input_tensor": torch.randn(8, 64)})

    with pytest.raises(RuntimeError):
        backend._set_optimization_profiles({"args_0": torch.randn(8, 256)})


def test_set_optimization_profiles_for_user_provided_profiles(mocker):
    backend = TensorRTBackend(
        config=TensorRTBackendConfig(
            profiles=[
                # we do not use build() in this test, so we provide profiles directly below
            ]
        )
    )
    backend._trt_optimization_profiles = [
        # first profile with args and kwargs
        Profile().add("args_0", (1, 32), (1, 32), (1, 64)).add("kwargs_input_tensor", (1, 32), (1, 64), (1, 64)),
        # second profile without kwargs_input_tensor
        Profile().add("args_0", (8, 128), (8, 128), (8, 256)),
        # third profile with additional args
        Profile().add("args_0", (8, 256), (8, 256), (8, 512)).add("args_1", (8, 256), (8, 256), (8, 512)),
    ]
    mock_context = mocker.MagicMock()
    backend._context = mock_context
    backend._cuda_stream = mocker.MagicMock()
    backend._cuda_stream.cuda_stream = "stream"

    backend._set_optimization_profiles({
        "args_0": torch.randn(1, 48),
        "kwargs_input_tensor": torch.randn(1, 48),
    })
    mock_context.set_optimization_profile_async.assert_called_once_with(0, "stream")

    backend._set_optimization_profiles({"args_0": torch.randn(8, 192)})
    mock_context.set_optimization_profile_async.assert_called_with(1, "stream")

    backend._set_optimization_profiles({"args_0": torch.randn(8, 384), "args_1": torch.randn(8, 384)})
    mock_context.set_optimization_profile_async.assert_called_with(2, "stream")

    with pytest.raises(RuntimeError):
        backend._set_optimization_profiles({"args_0": torch.randn(2, 48), "kwargs_input_tensor": torch.randn(2, 48)})

    with pytest.raises(RuntimeError):
        backend._set_optimization_profiles({"args_0": torch.randn(1, 48), "kwargs_input_tensor": torch.randn(1, 31)})

    with pytest.raises(RuntimeError):
        backend._set_optimization_profiles({"args_0": torch.randn(8, 257)})


def test_tensorrt_backend_config_to_dict_with_profiles():
    config = TensorRTBackendConfig(
        profiles=[
            TensorRTProfile()
            .add_input_shape("x", (1, 32), (1, 32), (1, 32))
            .add_input_shape("input_tensor", (1, 64), (1, 64), (1, 64)),
            TensorRTProfile().add_input_shape("x", (8, 128), (8, 128), (8, 128)),
        ]
    )
    new_config = TensorRTBackendConfig.from_dict(config.to_dict())

    assert len(new_config.profiles) == len(config.profiles)
    x_name = format_tensor_name("x", "input")
    input_tensor_name = format_tensor_name("input_tensor", "input")
    assert x_name in new_config.profiles[0].profile
    assert input_tensor_name in new_config.profiles[0].profile

    assert x_name in new_config.profiles[1].profile
    assert input_tensor_name not in new_config.profiles[1].profile


def test_tensorrt_backend_config_to_dict_with_profiles_mode():
    config = TensorRTBackendConfig(profiles=TensorRTProfileMode.SAMPLES_USED)
    config_dict = config.to_dict()
    new_config = TensorRTBackendConfig.from_dict(config_dict)

    assert config_dict["profiles"] == "samples_used"
    assert new_config.profiles == TensorRTProfileMode.SAMPLES_USED


# --- TensorRTBackendConfig.from_dict ---


def test_tensorrt_config_from_dict_defaults():
    config = TensorRTBackendConfig.from_dict({})
    assert config == TensorRTBackendConfig()


def test_tensorrt_config_from_dict_profile_mode_single_string():
    config = TensorRTBackendConfig.from_dict({"profiles": "single"})
    assert config.profiles == TensorRTProfileMode.SINGLE


def test_tensorrt_config_from_dict_profile_mode_samples_used_string():
    config = TensorRTBackendConfig.from_dict({"profiles": "samples_used"})
    assert config.profiles == TensorRTProfileMode.SAMPLES_USED


def test_tensorrt_config_from_dict_custom_fields():
    config = TensorRTBackendConfig.from_dict({"use_dynamo": False, "workspace_size": 1024, "enable_tf32": False})
    assert config.use_dynamo is False
    assert config.workspace_size == 1024
    assert config.enable_tf32 is False


def test_tensorrt_config_from_dict_round_trip():
    original = TensorRTBackendConfig(use_dynamo=False, workspace_size=512)
    restored = TensorRTBackendConfig.from_dict(original.to_dict())
    assert restored.use_dynamo == original.use_dynamo
    assert restored.workspace_size == original.workspace_size
    assert restored.profiles == original.profiles


def test_tensorrt_config_from_dict_with_onnx_autocast_config_instance():
    from aitune.torch.backend.tensorrt.onnx_autocast import ONNXAutoCastConfig

    quant_cfg = ONNXAutoCastConfig(precision="fp16")
    config = TensorRTBackendConfig.from_dict({"quantization_config": quant_cfg})
    assert isinstance(config.quantization_config, ONNXAutoCastConfig)
    assert config.quantization_config.precision == "fp16"


def test_tensorrt_config_from_dict_with_onnx_quantization_config_instance():
    from aitune.torch.backend.tensorrt.onnx_quantization import ONNXQuantizationConfig

    quant_cfg = ONNXQuantizationConfig(precision="int8", calibration_method="max")
    config = TensorRTBackendConfig.from_dict({"quantization_config": quant_cfg})
    assert isinstance(config.quantization_config, ONNXQuantizationConfig)
    assert config.quantization_config.precision == "int8"
    assert config.quantization_config.calibration_method == "max"


def test_tensorrt_config_from_dict_with_torch_quantization_config_instance():
    from aitune.torch.backend.tensorrt.torch_quantization import TorchQuantizationConfig

    quant_cfg = TorchQuantizationConfig(quantization_config="FP8_DEFAULT_CFG")
    config = TensorRTBackendConfig.from_dict({"quantization_config": quant_cfg})
    assert isinstance(config.quantization_config, TorchQuantizationConfig)
    assert config.quantization_config.quantization_config == "FP8_DEFAULT_CFG"


def test_onnx_autocast_config_rejects_invalid_precision():
    from aitune.torch.backend.tensorrt.onnx_autocast import ONNXAutoCastConfig

    with pytest.raises(ValueError, match="Unsupported autocast precision"):
        ONNXAutoCastConfig(precision="invalid")


def test_onnx_quantization_config_rejects_invalid_precision():
    from aitune.torch.backend.tensorrt.onnx_quantization import ONNXQuantizationConfig

    with pytest.raises(ValueError, match="Unsupported precision"):
        ONNXQuantizationConfig(precision="invalid")


def test_torch_quantization_config_rejects_invalid_config():
    from aitune.torch.backend.tensorrt.torch_quantization import TorchQuantizationConfig

    with pytest.raises(ValueError, match="Unsupported quantization_config"):
        TorchQuantizationConfig(quantization_config="invalid")


def test_tensorrt_config_onnx_autocast_round_trip():
    from aitune.torch.backend.tensorrt.onnx_autocast import ONNXAutoCastConfig

    original = TensorRTBackendConfig(quantization_config=ONNXAutoCastConfig(precision="bf16"))
    restored = TensorRTBackendConfig.from_dict(original.to_dict())
    assert isinstance(restored.quantization_config, ONNXAutoCastConfig)
    assert restored.quantization_config.precision == "bf16"


def test_tensorrt_config_onnx_quantization_round_trip():
    from aitune.torch.backend.tensorrt.onnx_quantization import ONNXQuantizationConfig

    original = TensorRTBackendConfig(quantization_config=ONNXQuantizationConfig(precision="fp8"))
    restored = TensorRTBackendConfig.from_dict(original.to_dict())
    assert isinstance(restored.quantization_config, ONNXQuantizationConfig)
    assert restored.quantization_config.precision == "fp8"


def test_tensorrt_config_torch_quantization_round_trip():
    from aitune.torch.backend.tensorrt.torch_quantization import TorchQuantizationConfig

    original = TensorRTBackendConfig(
        quantization_config=TorchQuantizationConfig(quantization_config="INT8_DEFAULT_CFG")
    )
    restored = TensorRTBackendConfig.from_dict(original.to_dict())
    assert isinstance(restored.quantization_config, TorchQuantizationConfig)
    assert restored.quantization_config.quantization_config == "INT8_DEFAULT_CFG"


@pytest.mark.parametrize(
    ("quantization_config", "expected"),
    [
        pytest.param(None, False, id="no-quantization"),
        pytest.param(TorchQuantizationConfig(), True, id="torch-quantization"),
        pytest.param(ONNXQuantizationConfig(precision="int8"), True, id="onnx-quantization"),
        pytest.param(ONNXQuantizationConfig(precision="int4", calibration_method="rtn_dq"), False, id="rtn-dq"),
        pytest.param(ONNXAutoCastConfig(), False, id="autocast"),
    ],
)
def test_tensorrt_calibrates(quantization_config, expected):
    backend = TensorRTBackend(config=TensorRTBackendConfig(quantization_config=quantization_config))

    assert backend.calibrates() is expected


def _stub_ptq_engine(tmp_path):
    engine_path = tmp_path / "tensorrt" / "model.plan"
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    engine_path.touch()
    onnx_path = tmp_path / "model_ptq.onnx"
    onnx_path.touch()
    return engine_path, onnx_path


def test_build_modelopt_torch_calibrates_on_calibration_samples(mock_tensorrt_components, mocker, tmp_path):
    """Calibration uses its separate sample set while profiles use warmup samples."""
    mock_quantizer = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.TorchQuantizer")
    _, onnx_path = _stub_ptq_engine(tmp_path)
    mocker.patch.object(TensorRTBackend, "_export_onnx", return_value=onnx_path)
    get_profiles = mocker.patch.object(TensorRTBackend, "get_profiles", return_value=[])

    backend = TensorRTBackend()
    model = ToyTorchModel()
    graph_spec = model.graph_spec(device="cpu")
    warmup_samples = model.samples(batch_sizes=[2], device="cpu")
    calibration_samples = model.samples(batch_sizes=[2, 4], device="cpu")

    backend._build_modelopt_torch(
        model,
        graph_spec,
        warmup_samples,
        tmp_path,
        TorchQuantizationConfig(quantization_config="INT8_DEFAULT_CFG"),
        calibration_samples=calibration_samples,
    )

    quantize_kwargs = mock_quantizer.return_value.quantize.call_args.kwargs
    assert list(quantize_kwargs["samples"]) == calibration_samples
    get_profiles.assert_called_once_with(graph_spec=graph_spec, samples=warmup_samples)


FALLBACK_MESSAGE = (
    "Calibrating on 1 stored sample because no calibration samples were recorded, so the static quantization scales "
    "may not fit other inputs. Pass the strategy to `ait.Module` or `ait.wrap` before recording, or raise "
    "`max_num_samples_stored`."
)
ONE_CALL_MESSAGE = (
    "Calibrating on 1 sample, so the static quantization scales may not fit other inputs. "
    "Set `max_num_calibration_samples` above 1 before recording and record more than one call, for example "
    "with `module.enable_recording(force=True)` and `ait.tune`."
)


@pytest.mark.parametrize(
    ("quantization_config", "uses_calibration"),
    [
        pytest.param(ONNXQuantizationConfig(precision="int8", calibration_method="max"), True, id="max"),
        pytest.param(ONNXQuantizationConfig(precision="int4", calibration_method="rtn_dq"), False, id="rtn_dq"),
    ],
)
def test_build_selects_samples_for_onnx_quantization_and_profiles(
    mock_tensorrt_components, mocker, tmp_path, caplog, quantization_config, uses_calibration
):
    """A mixed strategy can attach a calibration store even when this candidate uses only weights."""
    mock_quantizer = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.ONNXQuantizer")
    engine_path, onnx_path = _stub_ptq_engine(tmp_path)
    quantized_onnx_path = tmp_path / "quantized.onnx"
    quantized_onnx_path.touch()
    profiles_path = tmp_path / "profiles.json"
    profiles_path.touch()
    mock_quantizer.return_value.quantize.return_value = quantized_onnx_path
    mocker.patch.object(TensorRTBackend, "_export_onnx", return_value=onnx_path)
    mocker.patch.object(TensorRTBackend, "_prepare_onnx_model_path", return_value=quantized_onnx_path)
    mocker.patch.object(TensorRTBackend, "_prepare_trt_engine_path", return_value=engine_path)
    get_profiles = mocker.patch.object(TensorRTBackend, "get_profiles", return_value=[])
    mocker.patch.object(TensorRTBackend, "_save_trt_optimization_profiles", return_value=profiles_path)
    mocker.patch.object(TensorRTBackend, "_activate")
    mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.cuda_set_device")
    mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.move_module_to_device")
    mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.offload")

    model = ToyTorchModel()
    graph_spec = model.graph_spec(device="cpu")
    warmup_samples = SampleStore.from_samples(model.samples(batch_sizes=[2], device="cpu"), tmp_path, "samples")
    calibration_samples = SampleStore.from_samples(
        model.samples(batch_sizes=[2], device="cpu"), tmp_path, "calibration_samples"
    )
    warmup_samples.calibration = calibration_samples
    backend = TensorRTBackend(config=TensorRTBackendConfig(quantization_config=quantization_config))
    backend._device = torch.device("cuda")

    with caplog.at_level("WARNING", logger="aitune.torch.backend.tensorrt.tensorrt_backend"):
        backend._build(model, graph_spec, warmup_samples, tmp_path)

    expected_samples = calibration_samples if uses_calibration else warmup_samples
    assert mock_quantizer.return_value.quantize.call_args.kwargs["samples"] is expected_samples
    get_profiles.assert_called_once_with(graph_spec=graph_spec, samples=warmup_samples)
    assert caplog.messages.count(ONE_CALL_MESSAGE) == int(uses_calibration)


def test_build_autocast_uses_stored_samples_when_calibration_store_exists(mock_tensorrt_components, mocker, tmp_path):
    """Autocast passes ModelOpt one batch, so a calibration set of several calls must not reach it."""
    mock_autocast = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.ONNXAutoCast")
    engine_path, onnx_path = _stub_ptq_engine(tmp_path)
    autocast_onnx_path = tmp_path / "autocast.onnx"
    autocast_onnx_path.touch()
    profiles_path = tmp_path / "profiles.json"
    profiles_path.touch()
    mock_autocast.return_value.autocast.return_value = autocast_onnx_path
    mocker.patch.object(TensorRTBackend, "_export_onnx", return_value=onnx_path)
    mocker.patch.object(TensorRTBackend, "_prepare_onnx_model_path", return_value=autocast_onnx_path)
    mocker.patch.object(TensorRTBackend, "_prepare_trt_engine_path", return_value=engine_path)
    mocker.patch.object(TensorRTBackend, "get_profiles", return_value=[])
    mocker.patch.object(TensorRTBackend, "_save_trt_optimization_profiles", return_value=profiles_path)
    mocker.patch.object(TensorRTBackend, "_activate")
    mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.cuda_set_device")
    mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.move_module_to_device")
    mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.offload")

    model = ToyTorchModel()
    graph_spec = model.graph_spec(device="cpu")
    stored_samples = SampleStore.from_samples(model.samples(batch_sizes=[2], device="cpu"), tmp_path, "samples")
    stored_samples.calibration = SampleStore.from_samples(
        model.samples(batch_sizes=[2, 2], device="cpu"), tmp_path, "calibration_samples"
    )
    backend = TensorRTBackend(config=TensorRTBackendConfig(quantization_config=ONNXAutoCastConfig()))
    backend._device = torch.device("cuda")

    backend._build(model, graph_spec, stored_samples, tmp_path)

    assert mock_autocast.return_value.autocast.call_args.kwargs["samples"] is stored_samples


@pytest.mark.parametrize(
    (
        "quantization_config",
        "stored_batch_sizes",
        "calibration_batch_sizes",
        "max_num_calibration_samples",
        "expected_message",
    ),
    [
        pytest.param(
            TorchQuantizationConfig(),
            [2],
            None,
            DEFAULT_MAX_NUM_CALIBRATION_SAMPLES,
            FALLBACK_MESSAGE,
            id="fallback-one-stored-sample",
        ),
        pytest.param(
            TorchQuantizationConfig(),
            [2, 4],
            None,
            DEFAULT_MAX_NUM_CALIBRATION_SAMPLES,
            None,
            id="fallback-two-stored-samples",
        ),
        pytest.param(
            TorchQuantizationConfig(),
            [2],
            [2],
            DEFAULT_MAX_NUM_CALIBRATION_SAMPLES,
            ONE_CALL_MESSAGE,
            id="one-calibration-call",
        ),
        pytest.param(
            TorchQuantizationConfig(),
            [2],
            [2, 4],
            DEFAULT_MAX_NUM_CALIBRATION_SAMPLES,
            None,
            id="two-calibration-calls",
        ),
        pytest.param(
            TorchQuantizationConfig(),
            [2],
            [2],
            1,
            ONE_CALL_MESSAGE,
            id="one-global-calibration-sample",
        ),
        pytest.param(
            ONNXQuantizationConfig(precision="int4", calibration_method="rtn_dq"),
            [2],
            None,
            DEFAULT_MAX_NUM_CALIBRATION_SAMPLES,
            None,
            id="rtn-dq",
        ),
        pytest.param(None, [2], None, DEFAULT_MAX_NUM_CALIBRATION_SAMPLES, None, id="no-quantization"),
    ],
)
def test_warn_single_sample_calibration(
    quantization_config,
    stored_batch_sizes,
    calibration_batch_sizes,
    max_num_calibration_samples,
    expected_message,
    tmp_path,
    caplog,
    monkeypatch,
):
    monkeypatch.setattr(global_config, "max_num_calibration_samples", max_num_calibration_samples)

    model = ToyTorchModel()
    samples = SampleStore.from_samples(model.samples(batch_sizes=stored_batch_sizes, device="cpu"), tmp_path, "samples")
    if calibration_batch_sizes is not None:
        samples.calibration = SampleStore.from_samples(
            model.samples(batch_sizes=calibration_batch_sizes, device="cpu"), tmp_path, "calibration_samples"
        )
    backend = TensorRTBackend(config=TensorRTBackendConfig(quantization_config=quantization_config))

    with caplog.at_level("WARNING", logger="aitune.torch.backend.tensorrt.tensorrt_backend"):
        backend._warn_single_sample_calibration(samples)

    assert caplog.messages == ([expected_message] if expected_message is not None else [])
