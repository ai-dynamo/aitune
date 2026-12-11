# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unused tensor arguments through public tuning, inference, and checkpoint APIs."""

from functools import partial
from pathlib import Path

import pytest
import torch
from torch import nn

import aitune.torch as ait
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState, PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module.tuned_module import TunedModule
from tests.functional_ci.backends import BackendCase, with_backends
from tests.functional_ci.lifecycle import assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import make_input, make_mlp


class OptionalMaskModel(nn.Module):
    def __init__(self, device: torch.device, seed: int = 0):
        """Build a projection with an unused mask argument in its forward interface.

        Args:
            device: Device for the projection weights.
            seed: Seed for reproducible weights, changed during checkpoint reload.

        Returns:
            None.
        """
        super().__init__()
        self.projection = make_mlp(device, seed)

    def forward(self, value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Project values in a mode that does not use the supplied mask.

        Args:
            value: Input feature batch.
            mask: Unused tensor kept in the model's public call interface.

        Returns:
            Projected values, independent of the mask contents.
        """
        return self.projection(value)


@pytest.mark.matrix("aot_tuning.models.unused-inputs", "modes.aot-save-load")
@with_backends("base")
def test_unused_tensor_input_aot(case: BackendCase, device: torch.device, tmp_path: Path):
    """Check that export-pruned inputs do not prevent tuning, inference, or reload.

    Args:
        case: Backend factory and numerical tolerance, including the legacy TensorRT exporter.
        device: CUDA device for model weights and inputs.
        tmp_path: Directory for the saved checkpoint.

    Returns:
        None.
    """
    backend = case.factory()
    tuned = ait.Module(OptionalMaskModel(device).eval(), "unused-mask", strategy=pinned_strategy(backend))
    restored = None
    try:
        ait.tune(
            partial(_call_with_mask, tuned, 1.0),
            list(make_input(device, batch_size=4).unbind(0)),
            batch_sizes=[2, 4],
            device=device,
            ignore_failing_modules=False,
        )
        assert selected_backend(tuned, type(backend)).key() == backend.key()
        _check_outputs(tuned, case, device)

        checkpoint = tmp_path / "unused-mask.ait"
        ait.save(tuned, checkpoint)
        tuned.deactivate()
        restored = ait.load(OptionalMaskModel(device, seed=1).eval(), checkpoint)
        assert isinstance(restored, ait.Module)
        assert selected_backend(restored, type(backend)).key() == backend.key()
        _check_outputs(restored, case, device)
    finally:
        if isinstance(restored, ait.Module):
            restored.deactivate()
        tuned.deactivate()


@pytest.mark.matrix("jit_tuning.models.unused-inputs")
@with_backends("base")
def test_unused_tensor_input_jit(case: BackendCase, device: torch.device):
    """Check that JIT tuning and inference accept an input omitted by the compiled graph.

    Args:
        case: Backend factory and numerical tolerance.
        device: CUDA device for model weights and inputs.

    Returns:
        None.
    """
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 2
    jit_config.batch_axis_required = False
    jit_config.strategy = pinned_strategy(backend)
    with prepare_for_jit_tuning():
        model = OptionalMaskModel(device).eval()

    with torch.no_grad():
        for batch_size in (2, 4):
            _call_with_mask(model, 1.0, make_input(device, batch_size=batch_size))

    (head,) = PatchedModule.heads
    assert head._state == ModuleState.TUNED
    assert isinstance(head._wrapper, TunedModule)
    (selected,) = head._wrapper.backends.values()
    try:
        assert type(selected) is type(backend)
        assert selected.key() == backend.key()
        _check_outputs(model, case, device)
    finally:
        selected.deactivate()


def _call_with_mask(model, mask_value: float, value: torch.Tensor):
    """Run the model with a mask whose contents can change between calls.

    Args:
        model: Eager or tuned model accepting feature and mask tensors.
        mask_value: Value used to fill the mask.
        value: Input feature batch.

    Returns:
        The model output for the feature batch.
    """
    return model(value, torch.full_like(value, mask_value))


def _check_outputs(model, case: BackendCase, device: torch.device):
    """Compare different mask values and batch sizes against the original model.

    Args:
        model: Model whose compiled behavior is checked.
        case: Numerical tolerance for the selected backend.
        device: CUDA device for reference weights and test inputs.

    Returns:
        None.
    """
    reference = OptionalMaskModel(device).eval()
    for mask_value in (0.0, 100.0):
        assert_matches_eager(
            partial(_call_with_mask, model, mask_value),
            partial(_call_with_mask, reference, mask_value),
            device,
            case.tolerance,
            batch_sizes=(2, 4),
            seeds=(5, 7),
        )
