# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Caller-owned tensor state updates across inference calls and checkpoint reload."""

from collections.abc import Callable
from dataclasses import dataclass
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
from tests.functional_ci.lifecycle import Tolerance, assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import make_input, make_mlp


@dataclass
class ProjectionState:
    """Caller-owned residual and fixed options, without global PyTree registration."""

    residual: torch.Tensor
    options: dict[str, float]


class StatefulMLP(nn.Module):
    """Update a structured residual input and project it through a seeded MLP."""

    def __init__(self, device: torch.device, seed: int = 0):
        """Initialize the model and its seeded projection.

        Args:
            device: Device for model parameters and inputs.
            seed: Seed used to initialize the projection weights.
        """
        super().__init__()
        self.projection = make_mlp(device, seed)

    def forward(self, value: torch.Tensor, state: ProjectionState) -> torch.Tensor:
        # The updated tensor is deliberately absent from the returned outputs.
        # Export must expose it separately so backend inference can update the caller's state.
        """Update caller-owned residual state and project the input.

        Args:
            value: Input tensor supplied to the model.
            state: Caller-owned state updated in place.

        Returns:
            Model output for the current inputs.
        """
        state.residual = state.residual + value * state.options["scale"]
        return self.projection(value + state.residual)


@pytest.mark.matrix("aot_tuning.models.stateful-inputs")
@with_backends("base")
def test_stateful_inputs_aot(case: BackendCase, device: torch.device, tmp_path: Path):
    """Compile structured inputs and restore their mutations before and after checkpoint reload.

    Args:
        case: Backend factory and numerical tolerance for this test case.
        device: Device for model parameters and inputs.
        tmp_path: Temporary directory for checkpoint artifacts.
    """
    backend = case.factory()
    tuned = ait.Module(StatefulMLP(device).eval(), "stateful-mlp", strategy=pinned_strategy(backend))

    def pipeline(value: torch.Tensor) -> torch.Tensor:
        """Run the tuned model with fresh caller state.

        Args:
            value: Input tensor supplied to the model.

        Returns:
            Tuned output for the input with fresh state.
        """
        return tuned(value, _make_state(value))

    restored = None
    try:
        with torch.no_grad():
            ait.tune(
                pipeline,
                list(make_input(device).unbind(0)),
                batch_sizes=[2],
                device=device,
                ignore_failing_modules=False,
            )
        selected_backend(tuned, type(backend))
        _check_state_updates(tuned, device, case.tolerance)

        checkpoint = tmp_path / "stateful_inputs.ait"
        ait.save(tuned, checkpoint)
        tuned.deactivate()
        # A different seed makes checkpoint weight restoration observable as well.
        restored = ait.load(StatefulMLP(device, seed=1).eval(), checkpoint)
        assert isinstance(restored, ait.Module)
        selected_backend(restored, type(backend))
        _check_state_updates(restored, device, case.tolerance)
    finally:
        if isinstance(restored, ait.Module):
            restored.deactivate()
        tuned.deactivate()


@pytest.mark.matrix("jit_tuning.models.stateful-inputs")
@with_backends("base")
def test_stateful_inputs_jit(case: BackendCase, device: torch.device):
    """Tune from a structured call and keep subsequent caller-owned state updates correct.

    Args:
        case: Backend factory and numerical tolerance for this test case.
        device: Device for model parameters and inputs.
    """
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 1
    jit_config.batch_axis_required = False
    jit_config.strategy = pinned_strategy(backend)
    with prepare_for_jit_tuning():
        model = StatefulMLP(device).eval()

    value = make_input(device)
    with torch.no_grad():
        model(value, _make_state(value))

    (head,) = PatchedModule.heads
    assert head._state == ModuleState.TUNED
    tuned = head._wrapper
    assert isinstance(tuned, TunedModule)
    (selected,) = tuned.backends.values()
    assert type(selected) is type(backend)
    assert selected.key() == backend.key()
    try:
        _check_state_updates(model, device, case.tolerance)
    finally:
        selected.deactivate()


def _make_state(value: torch.Tensor, initial: float = 0.0) -> ProjectionState:
    """Build independent caller state for one inference sequence.

    Args:
        value: Input tensor supplied to the model.
        initial: Initial value in the state tensor.

    Returns:
        Fresh caller state initialized from the input shape.
    """
    return ProjectionState(torch.full_like(value, initial), {"scale": 0.125})


def _check_state_updates(model: Callable, device: torch.device, tolerance: Tolerance) -> None:
    """Compare output and state updates with eager inference.

    Args:
        model: Callable model used in this test.
        device: Device for model parameters and inputs.
        tolerance: Numerical tolerance for comparison with eager inference.
    """
    reference = StatefulMLP(device).eval()
    value = make_input(device)
    # Independent callers use new state tensors. Consecutive requests must read their
    # current values rather than reuse the sample tensors captured during compilation.
    for initial in (0.25, -0.5):
        state = _make_state(value, initial)
        reference_state = _make_state(value, initial)
        assert_matches_eager(
            partial(_infer_with_state, model, state),
            partial(_infer_with_state, reference, reference_state),
            device,
            tolerance,
            batch_sizes=(2,),
            seeds=(5, 7, 9),
        )
        assert state.options == {"scale": 0.125}


def _infer_with_state(model: Callable, state: ProjectionState, value: torch.Tensor):
    """Expose the updated state alongside the model output for comparison.

    Args:
        model: Callable model used in this test.
        state: Caller-owned state updated in place.
        value: Input tensor supplied to the model.

    Returns:
        Model output together with updated caller state.
    """
    output = model(value, state)
    return output, state.residual
