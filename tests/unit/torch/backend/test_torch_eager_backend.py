# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TorchInductorJitBackend."""

from unittest.mock import Mock

import pytest
import torch
import torch.nn as nn

from aitune.torch.backend.torch_eager import TorchEagerBackend, TorchEagerBackendConfig
from aitune.torch.checkpoint.storage_tasks import TorchLoadTask, TorchSaveTask
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_store import Sample
from tests.toy_models import ToyTorchModel
from tests.utilities.helpers import requires_cuda

IN_FEATURES = 32
OUT_FEATURES = 5
BATCH_SIZE = 2


@pytest.fixture
def model(torch_device) -> nn.Module:
    return ToyTorchModel().to(torch_device).eval()


@pytest.fixture
def sample_data(model, torch_device) -> list[Sample]:
    sample = model.sample()
    args = (sample.to(torch_device).unsqueeze(0),)
    kwargs = {}
    return [(args, kwargs)]


def move_to_dtype(sample_data, dtype):
    args, kwargs = sample_data[0]
    args = (args[0].to(dtype),)
    return [(args, kwargs)]


def backend_build(backend, dtype, model, sample_data, tmp_path, device="cuda"):
    """Build the model with the backend."""
    device = torch.device(device)
    model = model.to(device, dtype=dtype)
    data = move_to_dtype(sample_data, dtype)
    mock_graph_spec = Mock(spec=GraphSpec)
    mock_graph_spec.name = "test"
    backend = backend.build(model, graph_spec=mock_graph_spec, samples=data, device=device, cache_dir=tmp_path)
    return backend


def do_test_backend(backend, dtype, model, sample_data, tmp_path):
    """Helper function to test backend with given dtype and device.

    Args:
        backend: The backend instance to test
        dtype: The dtype to use for the test
        device: The device to use for the test
    """
    backend = backend_build(backend, dtype, model, sample_data, tmp_path)

    sample_data = move_to_dtype(sample_data, dtype)
    args, kwargs = sample_data[0]

    # Verify the backend is properly initialized
    assert backend is not None

    # Test inference
    output = backend.infer(*args, **kwargs)
    assert output.shape[0] == 1
    assert output.dtype == dtype

    # Test deactivation
    backend.deactivate()

    # Test serialization and deployment
    state_dict = backend.to_dict()
    loaded_backend = TorchEagerBackend.from_dict(model, state_dict)
    loaded_backend.deploy(torch.device("cuda"))
    loaded_output = loaded_backend.infer(*args, **kwargs)
    assert output.dtype == loaded_output.dtype


@requires_cuda
@pytest.mark.parametrize(
    "dtype",
    [torch.float16, torch.bfloat16, torch.float32],
    ids=["float16", "bfloat16", "float32"],
)
def test_torch_eager_backend_build(dtype, model, sample_data, tmp_path):
    """Test backend build with different dtypes."""
    config = TorchEagerBackendConfig()
    backend = TorchEagerBackend(config=config)
    do_test_backend(backend, dtype, model, sample_data, tmp_path)


@requires_cuda
@pytest.mark.parametrize(
    "autocast_dtype",
    [torch.float16, torch.bfloat16],
    ids=["float16", "bfloat16"],
)
def test_torch_eager_backend_with_autocast(autocast_dtype, model, sample_data, tmp_path):
    """Test backend with autocast enabled."""
    config = TorchEagerBackendConfig(autocast_enabled=True, autocast_dtype=autocast_dtype)
    backend = TorchEagerBackend(config=config)
    do_test_backend(backend, torch.float32, model, sample_data, tmp_path)


@requires_cuda
def test_activate_restores_module_offloaded_by_another_backend(model, sample_data, tmp_path):
    backend = backend_build(TorchEagerBackend(), torch.float32, model, sample_data, tmp_path)
    backend.deactivate()
    model.to("cpu")  # deactivate() keeps the weights; this simulates offload() in another backend's _build()

    backend.activate()

    args, kwargs = sample_data[0]
    assert next(model.parameters()).device.type == "cuda"
    assert backend.infer(*args, **kwargs).device.type == "cuda"


@requires_cuda
def test_serialization(model, sample_data, tmp_path):
    backend = backend_build(TorchEagerBackend(), torch.float16, model, sample_data, tmp_path)
    state_dict = backend.to_dict()  # type: ignore

    TorchSaveTask().save(tmp_path, state_dict)
    state_dict = TorchLoadTask().load(tmp_path)
    loaded_backend = TorchEagerBackend.from_dict(model, state_dict)

    loaded_backend.activate()
    sample_data = move_to_dtype(sample_data, torch.float16)
    args, kwargs = sample_data[0]
    torch.testing.assert_close(backend.infer(*args, **kwargs), loaded_backend.infer(*args, **kwargs))


class StructuredOutputModel(nn.Module):
    """Return float and integer tensors inside a tuple and a nested dict."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(IN_FEATURES, OUT_FEATURES)

    def forward(self, x):
        logits = self.linear(x)
        return logits, {"pooled": logits.mean(-1), "labels": logits.argmax(-1)}


def test_autocast_restores_dtypes_of_structured_outputs(tmp_path):
    """Autocast outputs inside containers return to the eager dtype, as a single tensor output does."""
    model = StructuredOutputModel().eval()
    sample_data = [((torch.randn(BATCH_SIZE, IN_FEATURES),), {})]
    config = TorchEagerBackendConfig(autocast_enabled=True, autocast_dtype=torch.bfloat16)
    backend = backend_build(TorchEagerBackend(config), torch.float32, model, sample_data, tmp_path, device="cpu")
    args, kwargs = sample_data[0]

    logits, extras = backend.infer(*args, **kwargs)

    assert backend._required_casting_dtype == torch.float32
    assert logits.dtype == torch.float32
    assert extras["pooled"].dtype == torch.float32
    assert extras["labels"].dtype == torch.int64

    backend.deactivate()
    loaded_backend = TorchEagerBackend.from_dict(model, backend.to_dict())
    loaded_backend.deploy(torch.device("cpu"))
    loaded_logits, loaded_extras = loaded_backend.infer(*args, **kwargs)
    assert loaded_logits.dtype == torch.float32
    assert loaded_extras["pooled"].dtype == torch.float32
    assert loaded_extras["labels"].dtype == torch.int64


def test_autocast_keeps_structured_outputs_that_autocast_does_not_change(tmp_path):
    """Outputs whose dtype autocast leaves unchanged need no casting."""
    model = StructuredOutputModel().eval()
    sample_data = [((torch.randn(BATCH_SIZE, IN_FEATURES).to(torch.bfloat16),), {})]
    config = TorchEagerBackendConfig(autocast_enabled=True, autocast_dtype=torch.bfloat16)
    backend = backend_build(TorchEagerBackend(config), torch.bfloat16, model, sample_data, tmp_path, device="cpu")
    args, kwargs = sample_data[0]

    logits, extras = backend.infer(*args, **kwargs)

    assert backend._required_casting_dtype is None
    assert logits.dtype == torch.bfloat16
    assert extras["labels"].dtype == torch.int64


class MixedDtypeStructuredOutputModel(nn.Module):
    """Return a float32 linear output beside a tensor that is bfloat16 with or without autocast."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(IN_FEATURES, OUT_FEATURES)

    def forward(self, x):
        return self.linear(x), {"fixed": x.to(torch.bfloat16), "labels": x.argmax(-1)}


def test_autocast_keeps_outputs_already_in_the_autocast_dtype(tmp_path):
    """Only outputs autocast changes are cast back; a tensor that is bfloat16 in eager mode stays bfloat16."""
    model = MixedDtypeStructuredOutputModel().eval()
    sample_data = [((torch.randn(BATCH_SIZE, IN_FEATURES),), {})]
    config = TorchEagerBackendConfig(autocast_enabled=True, autocast_dtype=torch.bfloat16)
    backend = backend_build(TorchEagerBackend(config), torch.float32, model, sample_data, tmp_path, device="cpu")
    args, kwargs = sample_data[0]

    logits, extras = backend.infer(*args, **kwargs)

    assert backend._required_casting_dtype == torch.float32
    assert logits.dtype == torch.float32
    assert extras["fixed"].dtype == torch.bfloat16
    assert extras["labels"].dtype == torch.int64

    backend.deactivate()
    loaded_backend = TorchEagerBackend.from_dict(model, backend.to_dict())
    loaded_backend.deploy(torch.device("cpu"))
    loaded_logits, loaded_extras = loaded_backend.infer(*args, **kwargs)
    assert loaded_logits.dtype == torch.float32
    assert loaded_extras["fixed"].dtype == torch.bfloat16
    assert loaded_extras["labels"].dtype == torch.int64


def test_autocast_loads_checkpoints_without_cast_locations(tmp_path):
    """A checkpoint saved before cast locations were recorded still casts autocast tensors back."""
    model = StructuredOutputModel().eval()
    sample_data = [((torch.randn(BATCH_SIZE, IN_FEATURES),), {})]
    config = TorchEagerBackendConfig(autocast_enabled=True, autocast_dtype=torch.bfloat16)
    backend = backend_build(TorchEagerBackend(config), torch.float32, model, sample_data, tmp_path, device="cpu")
    args, kwargs = sample_data[0]

    backend.deactivate()
    state = backend.to_dict()
    del state[TorchEagerBackend.STATE_OUTPUT_CAST_DTYPES]
    loaded_backend = TorchEagerBackend.from_dict(model, state)
    loaded_backend.deploy(torch.device("cpu"))
    logits, extras = loaded_backend.infer(*args, **kwargs)

    assert logits.dtype == torch.float32
    assert extras["pooled"].dtype == torch.float32
    assert extras["labels"].dtype == torch.int64


class DifferentDtypeStructuredOutputModel(nn.Module):
    """Return two linear outputs whose eager dtypes differ: float32 and bfloat16."""

    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(IN_FEATURES, OUT_FEATURES)

    def forward(self, x):
        low = nn.functional.linear(x.to(torch.bfloat16), self.linear.weight.to(torch.bfloat16))
        return self.linear(x), {"low": low, "labels": x.argmax(-1)}


def test_autocast_restores_each_output_to_its_own_eager_dtype(tmp_path):
    """Outputs autocast changes from different eager dtypes are each cast back to their own dtype."""
    model = DifferentDtypeStructuredOutputModel().eval()
    sample_data = [((torch.randn(BATCH_SIZE, IN_FEATURES),), {})]
    config = TorchEagerBackendConfig(autocast_enabled=True, autocast_dtype=torch.float16)
    backend = backend_build(TorchEagerBackend(config), torch.float32, model, sample_data, tmp_path, device="cpu")
    args, kwargs = sample_data[0]

    with torch.autocast(device_type="cpu", dtype=torch.float16):
        autocast_logits, autocast_extras = model(*args, **kwargs)
    # Both linear outputs come back in float16 under autocast, so both need casting.
    assert autocast_logits.dtype == torch.float16
    assert autocast_extras["low"].dtype == torch.float16

    logits, extras = backend.infer(*args, **kwargs)
    assert backend._required_casting_dtype is None
    assert logits.dtype == torch.float32
    assert extras["low"].dtype == torch.bfloat16
    assert extras["labels"].dtype == torch.int64

    backend.deactivate()
    loaded_backend = TorchEagerBackend.from_dict(model, backend.to_dict())
    loaded_backend.deploy(torch.device("cpu"))
    loaded_logits, loaded_extras = loaded_backend.infer(*args, **kwargs)
    assert loaded_logits.dtype == torch.float32
    assert loaded_extras["low"].dtype == torch.bfloat16
    assert loaded_extras["labels"].dtype == torch.int64


# --- TorchEagerBackendConfig.from_dict ---


def test_eager_config_from_dict_defaults():
    config = TorchEagerBackendConfig.from_dict({})
    assert config == TorchEagerBackendConfig()


def test_eager_config_from_dict_custom_fields():
    config = TorchEagerBackendConfig.from_dict({"autocast_enabled": True, "autocast_dtype": torch.float16})
    assert config.autocast_enabled is True
    assert config.autocast_dtype == torch.float16


def test_eager_config_from_dict_round_trip():
    original = TorchEagerBackendConfig(autocast_enabled=True)
    restored = TorchEagerBackendConfig.from_dict(original.to_dict())
    assert restored == original
