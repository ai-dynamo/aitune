# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ordered outputs retain field order and named, attribute, and positional access."""

from collections import OrderedDict
from functools import partial
from pathlib import Path
from typing import Any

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
from tests.functional_ci.known_failures import (
    TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL,
    TORCH_TENSORRT_UNBOUNDED_RANGE_XFAIL,
)
from tests.functional_ci.lifecycle import assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import make_input, make_mlp


class OrderedOutput(OrderedDict[str, Any]):
    """Expose results by name, attribute, and position, omitting None mapping entries.

    Construction and deserialization rebuild attributes before replaying mapping entries. A nested
    tuple remains present when its tensor leaves become None, while bare None fields are omitted.
    That behavior can change positional access during copying unless AITune preserves the schema.
    """

    def __init__(
        self,
        hidden: torch.Tensor | None = None,
        pooled: torch.Tensor | None = None,
        states: tuple[torch.Tensor, ...] | None = None,
        pooled_first: bool = False,
    ):
        super().__init__()
        self.hidden = hidden
        self.pooled = pooled
        self.states = states
        self.optional = None
        self.pooled_first = pooled_first
        fields = (("pooled", pooled), ("hidden", hidden)) if pooled_first else (("hidden", hidden), ("pooled", pooled))
        for name, value in (*fields, ("states", states)):
            if value is not None:
                self[name] = value

    def __getitem__(self, key: str | int) -> Any:
        if isinstance(key, int):
            return tuple(self.values())[key]
        return super().__getitem__(key)

    def __setitem__(self, key: str, value: Any) -> None:
        super().__setitem__(key, value)
        setattr(self, key, value)

    def __reduce__(self):
        # Replay the current entries after construction, including explicit None placeholders.
        # This is a valid copy protocol whose constructor can change the initial insertion order.
        return type(self), (self.hidden, self.pooled, self.states, self.pooled_first), None, None, iter(self.items())


class OrderedOutputModel(nn.Module):
    def __init__(self, device: torch.device, pooled_first: bool, seed: int = 0):
        super().__init__()
        self.projection = make_mlp(device, seed)
        self.pooled_first = pooled_first

    def forward(self, value: torch.Tensor, include_states: bool = False) -> OrderedOutput:
        hidden = self.projection(value).unsqueeze(1)
        pooled = hidden.mean(dim=1)
        hidden_states = (hidden * 0.5, hidden) if include_states else None
        return OrderedOutput(hidden=hidden, pooled=pooled, states=hidden_states, pooled_first=self.pooled_first)


@pytest.mark.matrix("aot_tuning.models.ordered-outputs", "modes.aot-save-load")
@pytest.mark.parametrize("pooled_first", [False, True], ids=["hidden-first", "pooled-first"])
@with_backends("base", marks={"torch-tensorrt-jit": TORCH_TENSORRT_UNBOUNDED_RANGE_XFAIL})
def test_ordered_outputs_aot(case: BackendCase, pooled_first: bool, device: torch.device, tmp_path: Path):
    backend = case.factory()
    reference = OrderedOutputModel(device, pooled_first).eval()
    tuned = ait.Module(
        OrderedOutputModel(device, pooled_first).eval(), "ordered-output", strategy=pinned_strategy(backend)
    )
    ait.tune(
        partial(_run_with_ordered_output, tuned),
        list(make_input(device, batch_size=4).unbind(0)),
        batch_sizes=[1, 4],
        device=device,
        ignore_failing_modules=False,
    )
    assert selected_backend(tuned, type(backend)).key() == backend.key()
    assert_matches_eager(
        partial(_run_with_ordered_output, tuned),
        partial(_run_with_ordered_output, reference),
        device,
        case.tolerance,
        batch_sizes=(1, 3, 4),
        seeds=(5, 7),
    )

    checkpoint = tmp_path / "ordered-output.ait"
    ait.save(tuned, checkpoint)
    tuned.deactivate()
    restored = ait.load(OrderedOutputModel(device, pooled_first, seed=1).eval(), checkpoint)
    assert isinstance(restored, ait.Module)
    assert selected_backend(restored, type(backend)).key() == backend.key()
    assert_matches_eager(
        partial(_run_with_ordered_output, restored),
        partial(_run_with_ordered_output, reference),
        device,
        case.tolerance,
        batch_sizes=(1, 3, 4),
        seeds=(5, 7),
    )


@pytest.mark.matrix("jit_tuning.models.ordered-outputs")
@pytest.mark.parametrize("pooled_first", [False, True], ids=["hidden-first", "pooled-first"])
@with_backends("base", marks={"torch-tensorrt-jit": TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL})
def test_ordered_outputs_jit(case: BackendCase, pooled_first: bool, device: torch.device):
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 2
    jit_config.strategy = pinned_strategy(backend)
    reference = OrderedOutputModel(device, pooled_first).eval()
    with prepare_for_jit_tuning():
        model = OrderedOutputModel(device, pooled_first).eval()

    with torch.no_grad():
        _run_with_ordered_output(model, make_input(device, batch_size=1))
        _run_with_ordered_output(model, make_input(device, batch_size=4))

    (head,) = PatchedModule.heads
    assert head._state == ModuleState.TUNED
    assert isinstance(head._wrapper, TunedModule)
    (selected,) = head._wrapper.backends.values()
    assert type(selected) is type(backend)
    assert selected.key() == backend.key()
    assert_matches_eager(
        partial(_run_with_ordered_output, model),
        partial(_run_with_ordered_output, reference),
        device,
        case.tolerance,
        batch_sizes=(1, 3, 4),
        seeds=(5, 7),
    )


@torch.no_grad()
def _run_with_ordered_output(model, value: torch.Tensor) -> tuple:
    output = model(value, include_states=True)
    assert isinstance(output, OrderedOutput)
    # Pipelines consume pooled results by position and intermediate states by attribute.
    # A dict-only numerical comparison misses reordered keys and stale attribute values.
    first = output[0]
    if first.ndim == 2:
        pooled = first
    else:
        pooled = output.pooled
    assert isinstance(pooled, torch.Tensor)
    pooled = pooled.to(device=value.device, dtype=value.dtype)
    assert output.states is not None
    assert output.optional is None
    expected_keys = ("pooled", "hidden", "states") if output.pooled_first else ("hidden", "pooled", "states")
    assert tuple(output.keys()) == expected_keys
    for key in output:
        assert output[key] is getattr(output, key)
    return tuple(output.values()), pooled, output.states[-2]
