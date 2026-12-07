# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""UserDict input attributes and backing aliases across tuning and checkpoint reload."""

from collections import UserDict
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
class MappingState:
    payload: UserDict[str, torch.Tensor]


class MappingStateMLP(nn.Module):
    def __init__(self, device: torch.device, use_alias: bool, seed: int = 0):
        super().__init__()
        self.projection = make_mlp(device, seed)
        self.use_alias = use_alias

    def forward(self, value: torch.Tensor, state: MappingState) -> torch.Tensor:
        # The bias attribute is a scalar, separate from the tensor stored under the same mapping key.
        scale = 0.125 if self.use_alias else vars(state.payload)["bias"]
        state.payload["bias"] = state.payload["bias"] + value * scale
        # Reading through the alias makes an incorrectly duplicated backing dictionary observable in the output.
        bias = vars(state.payload)["alias"]["bias"] if self.use_alias else state.payload["bias"]
        return self.projection(value + bias)


@pytest.mark.matrix("aot_tuning.models.user-dict-{state_case}", "modes.aot-save-load")
@pytest.mark.parametrize("state_case", ["key-attribute", "backing-alias"])
@with_backends("base")
def test_user_dict_inputs_aot(case: BackendCase, state_case: str, device: torch.device, tmp_path: Path):
    backend = case.factory()
    use_alias = state_case == "backing-alias"
    tuned = ait.Module(
        MappingStateMLP(device, use_alias).eval(), "mapping-state-mlp", strategy=pinned_strategy(backend)
    )

    def pipeline(value: torch.Tensor) -> torch.Tensor:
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
        _check_state_updates(tuned, device, case.tolerance, use_alias)

        checkpoint = tmp_path / "user_dict_inputs.ait"
        ait.save(tuned, checkpoint)
        tuned.deactivate()
        restored = ait.load(MappingStateMLP(device, use_alias, seed=1).eval(), checkpoint)
        assert isinstance(restored, ait.Module)
        selected_backend(restored, type(backend))
        _check_state_updates(restored, device, case.tolerance, use_alias)
    finally:
        if isinstance(restored, ait.Module):
            restored.deactivate()
        tuned.deactivate()


@pytest.mark.matrix("jit_tuning.models.user-dict-{state_case}")
@pytest.mark.parametrize("state_case", ["key-attribute", "backing-alias"])
@with_backends("base")
def test_user_dict_inputs_jit(case: BackendCase, state_case: str, device: torch.device):
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 1
    jit_config.batch_axis_required = False
    jit_config.strategy = pinned_strategy(backend)
    use_alias = state_case == "backing-alias"
    with prepare_for_jit_tuning():
        model = MappingStateMLP(device, use_alias).eval()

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
        _check_state_updates(model, device, case.tolerance, use_alias)
    finally:
        selected.deactivate()


def _make_state(value: torch.Tensor, initial: float = 0.0) -> MappingState:
    payload = UserDict(bias=torch.full_like(value, initial))
    vars(payload).update(bias=0.125, alias=payload.data)
    return MappingState(payload)


def _check_state_updates(model: Callable, device: torch.device, tolerance: Tolerance, use_alias: bool) -> None:
    reference = MappingStateMLP(device, use_alias).eval()
    value = make_input(device)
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
        assert vars(state.payload)["alias"] is state.payload.data
        assert vars(state.payload)["bias"] == 0.125


def _infer_with_state(model: Callable, state: MappingState, value: torch.Tensor):
    output = model(value, state)
    return output, state.payload["bias"], vars(state.payload)["alias"]["bias"]
