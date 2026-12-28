# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check CUDA weight residency after tuning a seeded MLP."""

from collections.abc import Callable

import pytest
import torch

import aitune.torch as ait
from aitune.torch.backend import Backend, TorchAOBackend
from aitune.torch.backend.backend import BuildMode
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState, PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module import Module
from aitune.torch.module.tuned_module import TunedModule
from tests.functional_ci.backends import BackendCase, with_backends
from tests.functional_ci.lifecycle import assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import make_input, make_mlp
from tests.functional_ci.test_jit import JitMLP


class OriginalWeightsRetained(AssertionError):
    """The original CUDA parameter storage outlived AOT tuning."""


_RESIDENCY_MARKS = {
    "torch-tensorrt-aot": pytest.mark.xfail(
        strict=True,
        raises=OriginalWeightsRetained,
        reason="Torch-TensorRT AOT retains the original CUDA weight storage after the module moves to meta",
    ),
}


@pytest.mark.matrix("aot_tuning.models.weight-residency")
@with_backends("base", marks=_RESIDENCY_MARKS)
def test_aot_weight_residency(case: BackendCase, device: torch.device):
    """Check original weight placement after explicit tuning."""
    _assert_weight_residency(case, device, _tune_aot)


@pytest.mark.matrix("jit_tuning.models.weight-residency")
@with_backends("base", marks=_RESIDENCY_MARKS)
def test_jit_weight_residency(case: BackendCase, device: torch.device):
    """Check original weight placement after JIT eager tuning."""
    _assert_weight_residency(case, device, _tune_jit)


@torch.no_grad()
def _assert_weight_residency(
    case: BackendCase,
    device: torch.device,
    tune: Callable[[Backend, torch.nn.Module, torch.Tensor, torch.device], tuple[Module | torch.nn.Module, Backend]],
) -> None:
    backend = case.factory()
    value = make_input(device)
    reference = make_mlp(device)
    weights = torch.cuda.MemPool()
    with torch.cuda.device(device), torch.cuda.use_mem_pool(weights):
        original = make_mlp(device)
    original_bytes = _original_allocation(device, weights)
    assert original_bytes > 0

    tuned, winner = tune(backend, original, value, device)
    retained = 0
    if winner.build_mode == BuildMode.AHEAD_OF_TIME:
        assert all(parameter.device.type == "meta" for parameter in original.parameters())
        retained = _original_allocation(device, weights)
    else:
        # TorchAO keeps the original CPU copy for requantization.
        expected_device = torch.device("cpu") if isinstance(winner, TorchAOBackend) else device
        assert all(parameter.device == expected_device for parameter in original.parameters())

    assert_matches_eager(tuned, reference, device, case.tolerance)
    if retained != 0:
        raise OriginalWeightsRetained(f"Retained {retained} bytes; original weights used {original_bytes} bytes")


def _original_allocation(device: torch.device, weights: torch.cuda.MemPool) -> int:
    torch.cuda.synchronize(device)
    return sum(
        segment["allocated_size"]
        for segment in torch.cuda.memory_snapshot()
        if segment["device"] == device.index and segment["segment_pool_id"] == weights.id
    )


def _tune_aot(
    backend: Backend, original: torch.nn.Module, value: torch.Tensor, device: torch.device
) -> tuple[Module, Backend]:
    tuned = ait.Module(original, "offload-mlp", strategy=pinned_strategy(backend))
    ait.tune(tuned, list(value.unbind()), batch_sizes=[value.shape[0]], device=device)
    return tuned, selected_backend(tuned, type(backend))


def _tune_jit(
    backend: Backend, original: torch.nn.Module, value: torch.Tensor, device: torch.device
) -> tuple[torch.nn.Module, Backend]:
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 1
    jit_config.batch_axis_required = False
    jit_config.strategy = pinned_strategy(backend)
    with prepare_for_jit_tuning():
        model = JitMLP(original)
    model(value)
    (head,) = PatchedModule.heads
    assert head._state == ModuleState.TUNED
    assert isinstance(head._wrapper, TunedModule)
    (winner,) = head._wrapper.backends.values()
    assert type(winner) is type(backend)
    return model, winner
