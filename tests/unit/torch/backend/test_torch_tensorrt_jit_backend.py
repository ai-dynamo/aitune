# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from dataclasses import asdict, dataclass

import pytest
import torch

from aitune.exceptions import AITuneError
from aitune.torch import FirstWinsStrategy
from aitune.torch.backend import TorchTensorRTAotBackendConfig
from aitune.torch.backend.torch_tensorrt_jit_backend import (
    TorchTensorRTConfig,
    TorchTensorRTJitBackend,
    TorchTensorRTJitBackendConfig,
)
from aitune.torch.checkpoint.storage_tasks import torch_load_with_custom_types
from aitune.torch.module.sample_store import SampleStore
from aitune.torch.utils.cuda_utils import get_device as get_cuda_device
from tests.toy_models import ToyTorchModel
from tests.utilities.helpers import make_recorded_graph_spec, make_sample_store, requires_cuda


def _static_graph_spec():
    return ToyTorchModel().graph_spec(batch_sizes=[1])


@dataclass
class TorchTensorRTTestConfig:
    workspace_size: int = 0
    device: int = 0


@dataclass
class TorchTensorRTTimingCacheTestConfig:
    timing_cache_path: str
    device: int = 0


@pytest.fixture
def model(torch_device) -> ToyTorchModel:
    return ToyTorchModel().to(torch_device).eval()


@pytest.fixture(autouse=True)
def mock_torch_tensorrt_logging(mocker):
    mock_torch_tensorrt = mocker.Mock()
    mock_torch_tensorrt.logging.warnings.return_value = mocker.MagicMock()
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch_tensorrt", mock_torch_tensorrt)
    return mock_torch_tensorrt.logging.warnings


@pytest.fixture
def sample_data(model, torch_device, tmp_path) -> SampleStore:
    return model.sample_store(tmp_path, device=torch_device)


@pytest.fixture
def torch_tensorrt_jit_backend_config() -> TorchTensorRTJitBackendConfig:
    return TorchTensorRTJitBackendConfig(
        compile_config=TorchTensorRTTestConfig(workspace_size=1),
        dynamic=False,
    )


@pytest.fixture
def torch_tensorrt_jit_backend(torch_tensorrt_jit_backend_config, torch_device, mocker) -> TorchTensorRTJitBackend:
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_cuda_is_available")
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_torch_tensorrt")

    return TorchTensorRTJitBackend(torch_tensorrt_jit_backend_config)


@requires_cuda
def backend_build(
    torch_tensorrt_jit_backend: TorchTensorRTJitBackend, model, sample_data, torch_device, tmp_path, mocker
):
    torch_mod = mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch")
    torch_mod.compile = mocker.MagicMock(return_value=model)

    backend = torch_tensorrt_jit_backend.build(
        model,
        graph_spec=_static_graph_spec(),
        samples=sample_data,
        device=torch_device,
        cache_dir=tmp_path,
    )
    return torch_mod, backend


@pytest.mark.parametrize("autocast", [False, True])
@pytest.mark.parametrize("reload", [False, True], ids=["built", "checkpoint"])
def test_compile_preserves_native_mutable_inputs(mocker, tmp_path, autocast, reload):
    class StatefulModel(torch.nn.Module):
        def forward(self, x, state):
            state["cache"].add_(x)
            return {"value": x * 2}

    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_cuda_is_available")
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_torch_tensorrt")
    mocker.patch.object(TorchTensorRTJitBackend, "_devices", ["cpu"])

    model = StatefulModel()
    compiled = mocker.Mock(wraps=model)
    compile_mock = mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch.compile", return_value=compiled)
    x = torch.ones(2)
    sample = ((x, {"cache": torch.zeros(2)}), {})
    backend = TorchTensorRTJitBackend(TorchTensorRTJitBackendConfig(autocast_enabled=autocast))
    backend.build(
        model,
        graph_spec=make_recorded_graph_spec(model, sample),
        samples=make_sample_store([sample], tmp_path),
        device=torch.device("cpu"),
        cache_dir=tmp_path,
    )
    if reload:
        backend = TorchTensorRTJitBackend.from_dict(model, backend.to_dict())
        backend.activate()
    assert compile_mock.call_count == (2 if reload else 1)
    assert all(call.args[0] is model for call in compile_mock.call_args_list)
    compiled.reset_mock()
    cache_tensor = torch.full((2,), 3.0)
    state = {"cache": cache_tensor}

    for expected in (4.0, 5.0):
        result = backend.infer(x, state=state)

        assert compiled.call_args.args[0] is x
        assert compiled.call_args.kwargs["state"] is state
        torch.testing.assert_close(result["value"], x * 2)
        torch.testing.assert_close(state["cache"], torch.full((2,), expected))
        assert state["cache"] is cache_tensor


@requires_cuda
@pytest.mark.parametrize("compiler", ["native", "aitune"])
@pytest.mark.parametrize(
    "replace_cache",
    [
        pytest.param(
            False,
            id="inplace",
            marks=pytest.mark.xfail(
                reason="Torch-TensorRT JIT drops in-place input writes; related upstream fix: pytorch/TensorRT#4894",
                raises=AssertionError,
                strict=True,
            ),
        ),
        pytest.param(True, id="replacement"),
    ],
)
def test_native_compiler_mutable_state(torch_device, tmp_path, compiler, replace_cache):
    class StatefulModel(torch.nn.Module):
        def forward(self, x, state):
            if replace_cache:
                state["cache"] = state["cache"] + 1
            else:
                state["cache"].add_(1)
            return {"value": x + state["cache"]}

    model = StatefulModel().to(torch_device).eval()
    config = TorchTensorRTJitBackendConfig(
        compile_config=TorchTensorRTConfig(min_block_size=1, disable_tf32=True, require_full_compilation=True),
        dynamic=False,
    )
    x = torch.ones(2, 4, device=torch_device)
    sample = ((x, {"cache": torch.zeros_like(x)}), {})
    with torch.no_grad():
        if compiler == "native":
            # Use the same compiler settings as the AITune path, without its build or inference wrappers.
            options = asdict(config.compile_config)
            options["device"] = get_cuda_device(torch_device)
            infer = torch.compile(
                model, backend="torch_tensorrt", options=options, dynamic=config.dynamic, fullgraph=config.fullgraph
            )
            infer(*sample[0], **sample[1])
        else:
            backend = TorchTensorRTJitBackend(config)
            backend.build(
                model,
                graph_spec=make_recorded_graph_spec(model, sample),
                samples=make_sample_store([sample], tmp_path),
                device=torch_device,
                cache_dir=tmp_path,
            )
            infer = backend.infer

        # An unchanged cache exposes lost input writes independently of engine numerical accuracy.
        state = {"cache": torch.full_like(x, 0.25)}
        for step in (1, 2, 3):
            result = infer(x, state=state)
            expected_cache = torch.full_like(x, 0.25 + step)
            torch.testing.assert_close(state["cache"], expected_cache)
            torch.testing.assert_close(result["value"], x + expected_cache)


def test_torch_tensorrt_build_auto_dynamic_does_not_mutate_config(mocker, tmp_path):
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_cuda_is_available")
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_torch_tensorrt")
    mocker.patch.object(TorchTensorRTJitBackend, "_devices", ["cpu"])

    toy = ToyTorchModel().eval()
    graph_spec = toy.graph_spec(batch_sizes=[1, 2])
    sample_data = toy.sample_store(tmp_path, batch_sizes=[1])
    compile_mock = mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch.compile", return_value=toy)
    config = TorchTensorRTJitBackendConfig(
        compile_config=TorchTensorRTTestConfig(workspace_size=1),
        dynamic=None,
    )
    backend = TorchTensorRTJitBackend(config)
    original_key = backend.key()

    backend.build(
        toy,
        graph_spec=graph_spec,
        samples=sample_data,
        device=torch.device("cpu"),
        cache_dir=tmp_path,
    )

    assert backend._config.dynamic is None
    assert backend.key() == original_key
    assert compile_mock.call_args.kwargs["dynamic"] is True


def test_torch_tensorrt_timing_cache_path_is_rank_isolated(mocker, tmp_path):
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_cuda_is_available")
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_torch_tensorrt")
    timing_cache = tmp_path / "timing_cache.bin"
    isolated_cache = tmp_path / "timing_cache.rank-2-of-4.bin"
    resolve = mocker.patch(
        "aitune.torch.backend.torch_tensorrt_jit_backend.distributed_output_path",
        return_value=isolated_cache,
    )
    backend = TorchTensorRTJitBackend(
        TorchTensorRTJitBackendConfig(
            compile_config=TorchTensorRTTimingCacheTestConfig(timing_cache.as_posix()),
        )
    )

    settings = backend._compile_settings()

    assert settings["timing_cache_path"] == isolated_cache.as_posix()
    resolve.assert_called_once_with(timing_cache)
    assert backend._config.compile_config.timing_cache_path == timing_cache.as_posix()


def test_torch_tensorrt_warmup_uses_autocast_inference(mocker, tmp_path, mock_torch_tensorrt_logging):
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_cuda_is_available")
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_torch_tensorrt")
    mocker.patch.object(TorchTensorRTJitBackend, "_devices", ["cpu"])
    autocast = mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch.autocast")

    toy = ToyTorchModel().eval()
    graph_spec = toy.graph_spec(batch_sizes=[1])
    samples = toy.sample_store(tmp_path, batch_sizes=[1])
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch.compile", return_value=toy)
    config = TorchTensorRTJitBackendConfig(
        compile_config=TorchTensorRTTestConfig(workspace_size=1),
        autocast_enabled=True,
        autocast_dtype=torch.bfloat16,
    )

    TorchTensorRTJitBackend(config).build(
        toy,
        graph_spec=graph_spec,
        samples=samples,
        device=torch.device("cpu"),
        cache_dir=tmp_path,
    )

    autocast.assert_called_once_with(device_type="cpu", dtype=torch.bfloat16, enabled=True)
    mock_torch_tensorrt_logging.assert_called_once_with()
    warning_context = mock_torch_tensorrt_logging.return_value
    warning_context.__enter__.assert_called_once_with()
    warning_context.__exit__.assert_called_once()


def test_torch_tensorrt_build_uses_placement_preserving_module_move(mocker, tmp_path):
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_cuda_is_available")
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_torch_tensorrt")
    mocker.patch.object(TorchTensorRTJitBackend, "_devices", ["cpu"])
    toy = ToyTorchModel().eval()
    move_module = mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.move_module_to_device")
    graph_spec = toy.graph_spec(batch_sizes=[1])
    sample_data = toy.sample_store(tmp_path, batch_sizes=[1])
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch.compile", return_value=toy)
    backend = TorchTensorRTJitBackend(
        TorchTensorRTJitBackendConfig(compile_config=TorchTensorRTTestConfig(workspace_size=1))
    )

    backend.build(toy, graph_spec=graph_spec, samples=sample_data, device=torch.device("cpu"), cache_dir=tmp_path)

    move_module.assert_called_once_with(toy, torch.device("cpu"))


def test_torch_tensorrt_auto_dynamic_setting_is_restored_from_state_dict(mocker, tmp_path):
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_cuda_is_available")
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_torch_tensorrt")
    mocker.patch.object(TorchTensorRTJitBackend, "_devices", ["cpu"])

    toy = ToyTorchModel().eval()
    graph_spec = toy.graph_spec(batch_sizes=[1, 2])
    sample_data = toy.sample_store(tmp_path, batch_sizes=[1])
    compile_mock = mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch.compile", return_value=toy)
    config = TorchTensorRTJitBackendConfig(
        compile_config=TorchTensorRTTestConfig(workspace_size=1),
        dynamic=None,
    )
    backend = TorchTensorRTJitBackend(config)

    backend.build(
        toy,
        graph_spec=graph_spec,
        samples=sample_data,
        device=torch.device("cpu"),
        cache_dir=tmp_path,
    )
    state_dict = backend.to_dict()

    assert state_dict[TorchTensorRTJitBackend.STATE_CONFIG]["dynamic"] is None
    assert "device" not in state_dict[TorchTensorRTJitBackend.STATE_CONFIG]["compile_config"]
    assert state_dict[TorchTensorRTJitBackend.STATE_COMPILE_DYNAMIC] is True

    state_dict[TorchTensorRTJitBackend.STATE_CONFIG]["compile_config"]["device"] = 0
    loaded_backend = TorchTensorRTJitBackend.from_dict(toy, state_dict)

    compile_mock.reset_mock()
    loaded_backend.activate()

    assert compile_mock.call_args.kwargs["dynamic"] is True


def test_torch_tensorrt_build_preserves_explicit_dynamic_false(mocker, tmp_path):
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_cuda_is_available")
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_torch_tensorrt")
    mocker.patch.object(TorchTensorRTJitBackend, "_devices", ["cpu"])

    toy = ToyTorchModel().eval()
    graph_spec = toy.graph_spec(batch_sizes=[1, 2])
    sample_data = toy.sample_store(tmp_path, batch_sizes=[1])
    compile_mock = mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch.compile", return_value=toy)
    config = TorchTensorRTJitBackendConfig(
        compile_config=TorchTensorRTTestConfig(workspace_size=1),
        dynamic=False,
    )
    backend = TorchTensorRTJitBackend(config)

    backend.build(
        toy,
        graph_spec=graph_spec,
        samples=sample_data,
        device=torch.device("cpu"),
        cache_dir=tmp_path,
    )

    assert backend._config.dynamic is False
    assert compile_mock.call_args.kwargs["dynamic"] is False


@requires_cuda
def test_torch_tensorrt_jit_backend_config_key():
    """Test backend config with cache_dir."""
    config = TorchTensorRTJitBackendConfig()
    key1 = config.key()
    key2 = config.key()

    assert key1 == key2


@pytest.mark.parametrize("config_class", [TorchTensorRTAotBackendConfig, TorchTensorRTJitBackendConfig])
def test_torch_tensorrt_config_truncates_double_by_default(config_class):
    assert config_class().compile_config.truncate_double is True
    settings = TorchTensorRTConfig(workspace_size=1)
    assert config_class(compile_config=settings).compile_config is settings
    assert settings.truncate_double is False

    data = {"compile_config": {"workspace_size": 1}}
    assert config_class.from_dict(data).compile_config.truncate_double is True
    assert "truncate_double" not in data["compile_config"]

    config = config_class(compile_config=TorchTensorRTConfig(truncate_double=False))
    restored = config_class.from_dict(config.to_dict())
    assert restored.compile_config.truncate_double is False


@requires_cuda
def test_torch_tensorrt_jit_backend_config_describe():
    """Test backend config describe."""
    config = TorchTensorRTJitBackendConfig(compile_config=TorchTensorRTTestConfig())
    describe = config.describe()

    assert describe == "compile_config=TorchTensorRTConfig()"

    config = TorchTensorRTJitBackendConfig(compile_config=TorchTensorRTTestConfig(workspace_size=1))
    describe = config.describe()

    assert describe == "compile_config=TorchTensorRTConfig(workspace_size=1)"

    config = TorchTensorRTJitBackendConfig(compile_config=TorchTensorRTTestConfig(), fullgraph=True)
    describe = config.describe()

    assert describe == "compile_config=TorchTensorRTConfig(),fullgraph=True"


def test_torch_tensorrt_jit_description_omits_rank_local_device(mocker):
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_cuda_is_available")
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_torch_tensorrt")
    backend = TorchTensorRTJitBackend(
        TorchTensorRTJitBackendConfig(compile_config=TorchTensorRTTestConfig(workspace_size=1, device=3))
    )

    assert "device=" not in backend.describe()
    assert "workspace_size=1" in backend.describe()


def test_torch_tensorrt_rank_local_devices_produce_equal_strategy_config(mocker):
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_cuda_is_available")
    mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.assert_torch_tensorrt")
    strategies = [
        FirstWinsStrategy(
            backends=[
                TorchTensorRTJitBackend(
                    TorchTensorRTJitBackendConfig(
                        compile_config=TorchTensorRTTestConfig(workspace_size=1, device=device)
                    )
                )
            ]
        )
        for device in (0, 3)
    ]

    assert strategies[0].to_json_dict() == strategies[1].to_json_dict()


@requires_cuda
def test_mock_build(torch_tensorrt_jit_backend, model, sample_data, torch_device, tmp_path, mocker):
    torch_mod = mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch")
    torch_mod.compile = mocker.MagicMock(return_value=model)

    backend = torch_tensorrt_jit_backend.build(
        model,
        graph_spec=_static_graph_spec(),
        samples=sample_data,
        device=torch_device,
        cache_dir=tmp_path,
    )

    assert backend is torch_tensorrt_jit_backend
    assert backend._compiled_module is not None


@requires_cuda
def test_mock_infer(torch_tensorrt_jit_backend, model, sample_data, torch_device, tmp_path, mocker):
    torch_mod, backend = backend_build(torch_tensorrt_jit_backend, model, sample_data, torch_device, tmp_path, mocker)

    assert backend._compiled_module is not None

    # Get sample input
    args, kwargs = sample_data[0]

    # Test inference
    output = backend.infer(*args, **kwargs)
    assert output is not None

    # Verify the mock was called with the right arguments
    torch_mod.compile.assert_called_once()

    assert torch_mod.compile.call_args[1]["backend"] == "torch_tensorrt"
    assert torch_mod.compile.call_args.kwargs["options"]["device"] == f"cuda:{torch_device.index or 0}"
    assert torch_tensorrt_jit_backend._config.compile_config.device == 0

    #     mocker.ANY,
    #     backend=
    #     options=asdict(torch_tensorrt_jit_backend_config.compile_config),
    #     dynamic=torch_tensorrt_jit_backend_config.dynamic,
    # )

    # Reset for cleanup
    backend.deactivate()
    assert backend._compiled_module is None


@requires_cuda
def test_torch_compile_backend_infer_not_activated(
    torch_tensorrt_jit_backend: TorchTensorRTJitBackend, model, sample_data, torch_device, tmp_path, mocker
):
    torch_mod = mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch")
    torch_mod.compile = mocker.MagicMock(return_value=model)

    torch_mod_backend = mocker.patch("aitune.torch.backend.backend.torch")
    torch_mod_backend._dynamo.reset = mocker.MagicMock()
    torch_mod_backend.compiler.reset = mocker.MagicMock()
    torch_mod_backend.cuda.empty_cache = mocker.MagicMock()

    backend = torch_tensorrt_jit_backend.build(
        model,
        graph_spec=_static_graph_spec(),
        samples=sample_data,
        device=torch_device,
        cache_dir=tmp_path,
    )

    backend._compiled_module = None

    with pytest.raises(AITuneError):
        backend.infer(torch.randn(2, 256))


@requires_cuda
def test_torch_compile_backend_deactivate(
    torch_tensorrt_jit_backend: TorchTensorRTJitBackend, model, sample_data, torch_device, tmp_path, mocker
):
    torch_mod = mocker.patch("aitune.torch.backend.torch_tensorrt_jit_backend.torch")
    torch_mod.compile = mocker.MagicMock(return_value=model)

    torch_mod_backend = mocker.patch("aitune.torch.backend.backend.torch")
    torch_mod_backend._dynamo.reset = mocker.MagicMock()
    torch_mod_backend.compiler.reset = mocker.MagicMock()
    empty_cache = mocker.patch("aitune.torch.utils.memory.torch.cuda.empty_cache")

    mock_gc = mocker.patch("aitune.torch.utils.memory.gc_collect")

    # Build, activate, and deactivate
    backend = torch_tensorrt_jit_backend.build(
        model,
        graph_spec=_static_graph_spec(),
        samples=sample_data,
        device=torch_device,
        cache_dir=tmp_path,
    )
    backend.activate()
    backend.deactivate()

    # Verify cleanup was performed
    torch_mod_backend._dynamo.reset.assert_called()
    torch_mod_backend.compiler.reset.assert_called()
    empty_cache.assert_called()
    mock_gc.assert_called()


@requires_cuda
def test_torch_compile_backend_init(torch_tensorrt_jit_backend_config):
    backend = TorchTensorRTJitBackend(torch_tensorrt_jit_backend_config)
    assert backend._config == torch_tensorrt_jit_backend_config


@requires_cuda
def test_torch_compile_backend_build(torch_tensorrt_jit_backend, model, sample_data, torch_device, tmp_path):
    backend = torch_tensorrt_jit_backend.build(
        model,
        graph_spec=_static_graph_spec(),
        samples=sample_data,
        device=torch_device,
        cache_dir=tmp_path,
    )
    assert backend is torch_tensorrt_jit_backend
    assert backend._orig_module is model
    assert backend._compiled_module is not None


@requires_cuda
def test_torch_compile_backend_compile(torch_tensorrt_jit_backend, model, sample_data, torch_device, tmp_path):
    args, kwargs = sample_data[0]
    backend = torch_tensorrt_jit_backend.build(
        model,
        graph_spec=_static_graph_spec(),
        samples=sample_data,
        device=torch_device,
        cache_dir=tmp_path,
    )
    backend.infer(*args, **kwargs)


@requires_cuda
def test_serialization(torch_tensorrt_jit_backend, model, sample_data, torch_device, mocker, tmp_path):
    _, backend = backend_build(torch_tensorrt_jit_backend, model, sample_data, torch_device, tmp_path, mocker)
    state_dict = backend.to_dict()

    torch.save(state_dict, tmp_path / "state_dict.pth")
    loaded_backend = TorchTensorRTJitBackend.from_dict(model, torch_load_with_custom_types(tmp_path / "state_dict.pth"))

    loaded_backend.activate()
    args, kwargs = sample_data[0]
    torch.testing.assert_close(backend.infer(*args, **kwargs), loaded_backend.infer(*args, **kwargs))


# --- TorchTensorRTJitBackendConfig.from_dict ---


def test_tensorrt_jit_config_from_dict_defaults():
    config = TorchTensorRTJitBackendConfig.from_dict({})
    default = TorchTensorRTJitBackendConfig()
    assert config.fullgraph == default.fullgraph
    assert config.dynamic == default.dynamic
    assert config.autocast_enabled == default.autocast_enabled
    assert config.autocast_dtype == default.autocast_dtype


def test_tensorrt_jit_config_from_dict_compile_config_instance_passthrough():
    config_instance = TorchTensorRTJitBackendConfig().compile_config
    config = TorchTensorRTJitBackendConfig.from_dict({"compile_config": config_instance})
    assert config.compile_config is config_instance


def test_tensorrt_jit_config_from_dict_round_trip():
    original = TorchTensorRTJitBackendConfig(fullgraph=True)
    restored = TorchTensorRTJitBackendConfig.from_dict(original.to_dict())
    assert restored.fullgraph == original.fullgraph


@requires_cuda
def test_torch_tensorrt_rejects_legacy_inline_samples():
    state = {
        "type": "TorchTensorRTJitBackend",
        "config": TorchTensorRTJitBackendConfig().to_dict(),
        "data": [((torch.randn(2),), {})],
    }
    with pytest.raises(KeyError, match="samples"):
        TorchTensorRTJitBackend.from_dict(torch.nn.Linear(2, 2), state)


@requires_cuda
def test_torch_tensorrt_jit_preserves_warmup_samples_after_deployment(mocker, tmp_path):
    model = torch.nn.Linear(2, 2)
    backend = TorchTensorRTJitBackend()
    backend._orig_module = model
    backend._device = torch.device("cuda")
    backend._samples = SampleStore.from_samples([((torch.ones(1, 2),), {})], tmp_path, "warmup")
    loaded_backend = TorchTensorRTJitBackend.from_dict(model, backend.to_dict())
    # Exercise deployment and serialization without compiling a backend.
    mocker.patch.object(loaded_backend, "_activate")
    loaded_backend.deploy(torch.device("cuda"))

    state = loaded_backend.to_dict()
    assert state[TorchTensorRTJitBackend.STATE_SAMPLES] == backend.to_dict()[TorchTensorRTJitBackend.STATE_SAMPLES]

    restored_backend = TorchTensorRTJitBackend.from_dict(model, state)

    assert (
        restored_backend.to_dict()[TorchTensorRTJitBackend.STATE_SAMPLES]
        == state[TorchTensorRTJitBackend.STATE_SAMPLES]
    )
    assert restored_backend._samples is not None
    restored_samples = list(restored_backend._samples.iter_samples(torch.device("cpu")))
    assert len(restored_samples) == 1
    args, kwargs = restored_samples[0]
    assert len(args) == 1
    torch.testing.assert_close(args[0], torch.ones(1, 2))
    assert kwargs == {}
