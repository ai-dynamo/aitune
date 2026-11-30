# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""RMSNorm on queries and keys, which ONNX export translates to standard operators below opset 23."""

from collections.abc import Callable
from functools import partial

import pytest
import torch
from torch import nn

from aitune.torch.backend import Backend, ONNXExecutionProvider, ONNXRuntimeBackend, ONNXRuntimeBackendConfig
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState, PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module.tuned_module import TunedModule
from tests.functional_ci.backends import BackendCase, tensorrt_backend, with_backends
from tests.functional_ci.lifecycle import TENSORRT_FP32, assert_matches_eager, pinned_strategy, run_lifecycle
from tests.functional_ci.models import IN_FEATURES, OUT_FEATURES, make_input, seeded

HEADS = 4

LEGACY_ONNX_EXPORT_BACKENDS: dict[str, Callable[[], Backend]] = {
    "tensorrt": partial(tensorrt_backend, use_dynamo=False),
    "onnxruntime-cuda": lambda: ONNXRuntimeBackend(
        ONNXRuntimeBackendConfig(execution_provider=ONNXExecutionProvider.CUDA, use_dynamo=False)
    ),
}


class QueryKeyNorm(nn.Module):
    """Normalize per-head queries and keys with RMSNorm, as the FLUX and Wan attention blocks do."""

    def __init__(self):
        """Build the projections and the norms with weights other than one."""
        super().__init__()
        self.query = nn.Linear(IN_FEATURES, IN_FEATURES)
        self.key = nn.Linear(IN_FEATURES, IN_FEATURES)
        self.query_norm = nn.RMSNorm(IN_FEATURES // HEADS, eps=1e-6)
        self.key_norm = nn.RMSNorm(IN_FEATURES // HEADS, eps=1e-6)
        self.output = nn.Linear(IN_FEATURES, OUT_FEATURES)
        nn.init.uniform_(self.query_norm.weight, 0.5, 1.5)
        nn.init.uniform_(self.key_norm.weight, 0.5, 1.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Multiply the normalized queries and keys of each head and project the result."""
        query = self.query_norm(self.query(x).unflatten(-1, (HEADS, -1)))
        key = self.key_norm(self.key(x).unflatten(-1, (HEADS, -1)))
        return self.output((query * key).flatten(-2))


def make_query_key_norm(device: torch.device, seed: int = 0) -> nn.Module:
    """Return a seeded `QueryKeyNorm` in eval mode."""
    with seeded(device, seed):
        model = QueryKeyNorm()
    return model.to(device).eval()


@pytest.mark.matrix("aot_tuning.models.rms-norm")
@with_backends("base")
def test_rms_norm_aot_tuning(case: BackendCase, device: torch.device, tmp_path):
    """On CUDA, Dynamo ONNX export keeps `aten._fused_rms_norm`, which Torch cannot translate below opset 23."""
    model_factory = partial(make_query_key_norm, device)
    run_lifecycle(case.factory(), model_factory, make_input(device), tmp_path / "model.ait", case.tolerance)


@pytest.mark.matrix("jit_tuning.models.rms-norm")
@with_backends("base")
def test_rms_norm_jit_tuning(case: BackendCase, device: torch.device):
    """Record two batch sizes, tune, then serve an unseen in-range batch size."""
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 2
    jit_config.strategy = pinned_strategy(backend)
    with prepare_for_jit_tuning():
        model = make_query_key_norm(device)

    with torch.no_grad():
        model(make_input(device, batch_size=1))
        model(make_input(device, batch_size=4))

    (head,) = (head for head in PatchedModule.heads if head._name.split(" ")[0] == "QueryKeyNorm")
    assert head._state == ModuleState.TUNED
    assert isinstance(head._wrapper, TunedModule)
    assert all(type(selected) is type(backend) for selected in head._wrapper.backends.values())
    assert_matches_eager(model, make_query_key_norm(device), device, case.tolerance, batch_sizes=(3,), seeds=(7,))


@pytest.mark.matrix("aot_tuning.models.rms-norm-legacy-onnx-export/{onnx_backend}")
@pytest.mark.parametrize("onnx_backend", LEGACY_ONNX_EXPORT_BACKENDS)
def test_rms_norm_legacy_onnx_export(onnx_backend: str, device: torch.device, tmp_path):
    """The legacy ONNX tracer has no translation for `aten::rms_norm` at any opset that it supports."""
    backend = LEGACY_ONNX_EXPORT_BACKENDS[onnx_backend]()
    model_factory = partial(make_query_key_norm, device)
    run_lifecycle(backend, model_factory, make_input(device), tmp_path / "model.ait", TENSORRT_FP32)
