# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Application-defined input objects and caches across AOT, JIT, and checkpoint reload."""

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
from aitune.torch.module.locator import Locator
from aitune.torch.module.tuned_module import TunedModule
from tests.functional_ci.backends import BackendCase, with_backends
from tests.functional_ci.lifecycle import Tolerance, assert_matches_eager, pinned_strategy
from tests.functional_ci.models import make_input, make_mlp


@dataclass
class ChunkOptions:
    gain: float = 0.5


@dataclass
class DataclassCache:
    values: torch.Tensor | None = None
    initialized: bool = False


class CustomCache:
    def __init__(self):
        self.values: torch.Tensor | None = None
        self.initialized = False


class StreamingModel(nn.Module):
    def __init__(self, device: torch.device, seed: int = 0):
        super().__init__()
        self.projection = make_mlp(device, seed)

    def forward(self, value: torch.Tensor, options: ChunkOptions, cache: DataclassCache | CustomCache) -> torch.Tensor:
        projected = self.projection(value) * options.gain
        cache.values = projected if cache.values is None else cache.values + projected
        cache.initialized = True
        return projected + cache.values


@pytest.fixture(params=[DataclassCache, CustomCache], ids=["dataclass", "registered-class"])
def cache_type(request, monkeypatch):
    monkeypatch.setattr(ait.config, "strict_mode", True)
    # Include the readiness flag in graph matching as well as mutation capture.
    Locator.register_user_type(CustomCache, only_tensors=False)
    try:
        yield request.param
    finally:
        Locator.unregister_user_type(CustomCache)


@pytest.mark.matrix("aot_tuning.models.custom-cache", "modes.aot-save-load")
@with_backends("base")
def test_custom_cache_aot(case: BackendCase, device: torch.device, tmp_path: Path, cache_type):
    backend = case.factory()
    tuned = ait.Module(StreamingModel(device).eval(), "streaming-model", strategy=pinned_strategy(backend))
    restored = None
    try:
        with torch.no_grad():
            ait.tune(
                partial(_record_cache_calls, tuned, cache_type),
                list(make_input(device).unbind(0)),
                batch_sizes=[2],
                device=device,
                ignore_failing_modules=False,
            )
        assert isinstance(tuned.module, TunedModule)
        _check_backends(tuned.module, backend)
        _check_cache_calls(tuned, cache_type, device, case.tolerance)

        checkpoint = tmp_path / "custom-cache.ait"
        ait.save(tuned, checkpoint)
        tuned.deactivate()
        # A different seed makes restoration of model weights observable.
        restored = ait.load(StreamingModel(device, seed=1).eval(), checkpoint)
        assert isinstance(restored, ait.Module)
        assert isinstance(restored.module, TunedModule)
        _check_backends(restored.module, backend)
        _check_cache_calls(restored, cache_type, device, case.tolerance)
    finally:
        if isinstance(restored, ait.Module):
            restored.deactivate()
        tuned.deactivate()


@pytest.mark.matrix("jit_tuning.models.custom-cache")
@with_backends("base")
def test_custom_cache_jit(case: BackendCase, device: torch.device, cache_type):
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    # Record both initialization and reuse before tuning either graph.
    jit_config.min_samples = 2
    jit_config.batch_axis_required = False
    jit_config.strategy = pinned_strategy(backend)
    with prepare_for_jit_tuning():
        model = StreamingModel(device).eval()

    with torch.no_grad():
        _record_cache_calls(model, cache_type, make_input(device))

    (head,) = PatchedModule.heads
    assert head._state == ModuleState.TUNED
    assert isinstance(head._wrapper, TunedModule)
    try:
        _check_backends(head._wrapper, backend)
        _check_cache_calls(model, cache_type, device, case.tolerance)
    finally:
        for selected in head._wrapper.backends.values():
            selected.deactivate()


def _record_cache_calls(model, cache_type, value):
    cache = cache_type()
    options = ChunkOptions()
    model(value, options, cache)
    return model(value + 1, options, cache)


def _check_backends(tuned, backend):
    # Lazy initialization and later updates must both use the requested backend.
    assert len(tuned.backends) == 2
    for selected in tuned.backends.values():
        assert type(selected) is type(backend)
        assert selected.key() == backend.key()


def _check_cache_calls(model, cache_type, device: torch.device, tolerance: Tolerance):
    reference = StreamingModel(device).eval()
    caches = [cache_type(), cache_type()]
    reference_caches = [cache_type(), cache_type()]
    for index, seed in ((0, 5), (1, 7), (0, 9), (1, 11)):
        assert_matches_eager(
            partial(_call_with_cache, model, caches[index]),
            partial(_call_with_cache, reference, reference_caches[index]),
            device,
            tolerance,
            seeds=(seed,),
        )
        # A later call must not change another caller's accumulated state.
        for cache, expected in zip(caches, reference_caches, strict=True):
            assert cache.initialized == expected.initialized
            tolerance.assert_close(cache.values, expected.values)


def _call_with_cache(model, cache, value):
    result = model(value, ChunkOptions(), cache)
    assert cache.initialized is True
    # Return the updated cache as well, so the shared eager comparison checks unreturned state.
    return result, cache.values
