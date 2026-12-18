# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Complex rotary lookups through the two backends using AITune's ONNX exporter."""

from functools import partial

import pytest
import torch

import aitune.torch as ait
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState, PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module.tuned_module import TunedModule
from tests.functional_ci.backends import BackendCase, with_backends
from tests.functional_ci.lifecycle import pinned_strategy, selected_backend
from tests.toy_models.rotary import RotaryLookup


def _model(device: torch.device) -> RotaryLookup:
    """Build three small complex frequency tables on the execution device.

    Args:
        device: Device for frequency tables.

    Returns:
        An eager rotary lookup module.
    """
    angles = torch.arange(12, dtype=torch.float32, device=device).reshape(3, 4) / 4
    tables = list(torch.polar(torch.ones_like(angles), angles).split([1, 1, 2], dim=1))
    return RotaryLookup(tables).eval()


@torch.no_grad()
def _run(model: torch.nn.Module | ait.Module, positions: torch.Tensor) -> torch.Tensor:
    """Apply rotary lookup to features with a varying token count.

    Args:
        model: Eager or tuned lookup module.
        positions: Per-token position coordinates.

    Returns:
        Rotated features with two attention heads.
    """
    x = torch.linspace(-1, 1, 16, device=positions.device).reshape(1, 1, 2, 8)
    return model(positions, x.expand(1, positions.shape[0], 2, 8).contiguous())


@pytest.mark.matrix("aot_tuning.models.complex-index")
@with_backends("onnx_input")
def test_complex_index_aot(case: BackendCase, device: torch.device) -> None:
    """Require ONNX backend selection and agreement on previously unseen coordinates.

    Args:
        case: TensorRT or ONNX Runtime backend using the shared exporter.
        device: CUDA execution device.
    """
    backend = case.factory()
    reference = _model(device)
    tuned = ait.Module(_model(device), "rotary", strategy=pinned_strategy(backend))
    positions = torch.tensor([[0, 1, 2], [1, 0, 2], [2, 1, 0]], device=device)
    ait.tune(
        partial(_run, tuned),
        list(positions.unbind(0)),
        batch_sizes=[1, 3],
        device=device,
        ignore_failing_modules=False,
    )
    assert selected_backend(tuned, type(backend)).key() == backend.key()
    new_positions = torch.tensor([[2, 0, 1], [0, 1, 0]], device=device)
    case.tolerance.assert_close(_run(tuned, new_positions), _run(reference, new_positions))


@pytest.mark.matrix("jit_tuning.models.complex-index")
@with_backends("onnx_input")
def test_complex_index_jit(case: BackendCase, device: torch.device) -> None:
    """Require JIT tuning to select the requested ONNX backend and retain lookup semantics.

    Args:
        case: TensorRT or ONNX Runtime backend using the shared exporter.
        device: CUDA execution device.
    """
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 2
    jit_config.strategy = pinned_strategy(backend)
    reference = _model(device)
    with prepare_for_jit_tuning():
        model = _model(device)
    positions = torch.tensor([[0, 1, 2], [1, 0, 2], [2, 1, 0]], device=device)
    _run(model, positions[:1])
    _run(model, positions)

    (head,) = PatchedModule.heads
    assert head._state == ModuleState.TUNED
    assert isinstance(head._wrapper, TunedModule)
    (selected,) = head._wrapper.backends.values()
    assert type(selected) is type(backend)
    assert selected.key() == backend.key()
    new_positions = torch.tensor([[2, 0, 1], [0, 1, 0]], device=device)
    case.tolerance.assert_close(_run(model, new_positions), _run(reference, new_positions))
