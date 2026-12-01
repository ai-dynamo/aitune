# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test vLLM-Omni integrations."""

import importlib.util
import sys
import types
from dataclasses import dataclass
from pathlib import Path

import pytest
import torch

from aitune.torch import integrations
from aitune.torch.integrations import is_integration_distributed_module
from aitune.torch.utils.module import is_distributed_module

_VLLM_OMNI_INTEGRATION_PATH = Path(__file__).parents[4] / "aitune" / "torch" / "integrations" / "vllm_omni.py"


@dataclass
class DiffusionParallelConfig:
    tensor_parallel_size: int = 1
    sequence_parallel_size: int = 1


class ColumnParallelLinear(torch.nn.Linear):
    tp_size = 1


class RowParallelLinear(torch.nn.Linear):
    tp_size = 1


def _load_vllm_omni_integration(monkeypatch):
    monkeypatch.setattr(integrations, "_DISTRIBUTED_MODULE_DETECTORS", {})
    linear = types.ModuleType("vllm.model_executor.layers.linear")
    monkeypatch.setattr(linear, "ColumnParallelLinear", ColumnParallelLinear, raising=False)
    monkeypatch.setattr(linear, "RowParallelLinear", RowParallelLinear, raising=False)
    monkeypatch.setitem(sys.modules, linear.__name__, linear)
    vllm_omni = types.ModuleType("vllm_omni")
    diffusion = types.ModuleType("vllm_omni.diffusion")
    data = types.ModuleType("vllm_omni.diffusion.data")
    monkeypatch.setattr(data, "DiffusionParallelConfig", DiffusionParallelConfig, raising=False)
    monkeypatch.setitem(sys.modules, "vllm_omni", vllm_omni)
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion", diffusion)
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.data", data)

    spec = importlib.util.spec_from_file_location(
        "_aitune_torch_integrations_vllm_omni_test",
        _VLLM_OMNI_INTEGRATION_PATH,
    )
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_vllm_omni_tensor_parallel_detector_is_registered(monkeypatch):
    integration = _load_vllm_omni_integration(monkeypatch)
    module = torch.nn.Linear(2, 2)
    monkeypatch.setattr(module, "parallel_config", DiffusionParallelConfig(tensor_parallel_size=2), raising=False)

    assert integration._is_parallel_diffusion_module(module)
    assert is_integration_distributed_module(module)
    assert is_distributed_module(module)


def test_vllm_omni_sequence_parallel_detector_is_registered(monkeypatch):
    _load_vllm_omni_integration(monkeypatch)
    module = torch.nn.Sequential(torch.nn.Linear(2, 2))
    monkeypatch.setattr(module[0], "parallel_config", DiffusionParallelConfig(sequence_parallel_size=2), raising=False)

    assert is_distributed_module(module)


def test_vllm_omni_unparallelized_module_is_single_gpu(monkeypatch):
    _load_vllm_omni_integration(monkeypatch)
    module = torch.nn.Linear(2, 2)
    monkeypatch.setattr(module, "parallel_config", DiffusionParallelConfig(), raising=False)
    monkeypatch.setattr(module, "tp_size", 2, raising=False)

    assert not is_distributed_module(module)


@pytest.mark.parametrize("layer_type", [ColumnParallelLinear, RowParallelLinear])
@pytest.mark.parametrize("tp_size", [1, 2])
def test_vllm_omni_uses_layer_sharding_with_default_config(monkeypatch, layer_type, tp_size):
    _load_vllm_omni_integration(monkeypatch)
    layer = layer_type(2, 2)
    monkeypatch.setattr(layer, "tp_size", tp_size)
    transformer = torch.nn.Sequential(layer)
    monkeypatch.setattr(transformer, "parallel_config", DiffusionParallelConfig(), raising=False)

    assert is_distributed_module(transformer) == (tp_size > 1)
