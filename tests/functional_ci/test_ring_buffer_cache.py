# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune streaming audio with fixed-size, caller-owned history."""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest
import torch
from torch import nn

import aitune.torch as ait
from aitune.torch.backend import Backend
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState, PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module.locator import Locator
from aitune.torch.module.tuned_module import TunedModule
from tests.functional_ci.backends import BackendCase, with_backends
from tests.functional_ci.lifecycle import Tolerance, assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import seeded

CAPACITY = 5
CHANNELS = 4
CHUNK_SIZE = 2
OFFSETS = (0, 2, 4, 1, 3, 0)


class RingBuffer:
    """Hold fixed-size audio history for one stream."""

    def __init__(self, device: torch.device):
        """Allocate zero-padded history on the caller device.

        Args:
            device: Device for the history tensors.
        """
        self.frames = torch.zeros(1, CHANNELS, CAPACITY, device=device)


class StreamingConv(nn.Module):
    """Convolve the incoming chunk with the most recent cached frames."""

    def __init__(self, device: torch.device, seed: int = 0):
        """Initialize the streaming projection.

        Args:
            device: Device for model parameters.
            seed: Seed used to initialize the weights.
        """
        super().__init__()
        with seeded(device, seed):
            self.conv = nn.Conv1d(CHANNELS, CHANNELS, CAPACITY - CHUNK_SIZE + 1, device=device)

    def forward(self, chunk: torch.Tensor, offset: torch.Tensor, cache: RingBuffer) -> tuple[torch.Tensor, RingBuffer]:
        """Update the ring buffer and return the streaming result.

        Args:
            chunk: Current chunk to process.
            offset: Slot to update in the ring buffer.
            cache: Caller-owned streaming history.

        Returns:
            The model output and the original cache object.
        """
        history_slots = (offset + torch.arange(CHUNK_SIZE, CAPACITY, device=chunk.device)) % CAPACITY
        history = cache.frames.index_select(2, history_slots)
        result = self.conv(torch.cat((history, chunk), dim=2))
        write_slots = (offset + torch.arange(CHUNK_SIZE, device=chunk.device)) % CAPACITY
        cache.frames.scatter_(2, write_slots.view(1, 1, -1).expand_as(chunk), chunk)
        return result, cache


@pytest.fixture(autouse=True)
def register_ring_buffer():
    """Register the caller-owned buffers for the test duration.

    Yields:
        Control while the cache type is registered.
    """
    Locator.register_user_type(RingBuffer, only_tensors=True)
    try:
        yield
    finally:
        Locator.unregister_user_type(RingBuffer)


RING_BUFFER_BACKEND_MARKS = {
    "torch-tensorrt-jit": pytest.mark.xfail(
        reason="Torch-TensorRT JIT drops in-place input writes; related upstream fix: pytorch/TensorRT#4894",
        raises=AssertionError,
        strict=True,
    ),
}


@pytest.mark.matrix("aot_tuning.models.ring-buffer-cache", "modes.aot-save-load")
@with_backends("base", marks=RING_BUFFER_BACKEND_MARKS)
def test_ring_buffer_aot(case: BackendCase, device: torch.device, tmp_path: Path) -> None:
    """Check streaming outputs and cache updates after AOT tuning and checkpoint reload.

    Args:
        case: Backend factory and numerical tolerance.
        device: Device for model parameters and inputs.
        tmp_path: Directory for checkpoint artifacts.
    """
    backend = case.factory()
    tuned = ait.Module(StreamingConv(device).eval(), "streaming-conv", strategy=pinned_strategy(backend))
    restored = None
    try:
        with torch.no_grad():
            ait.tune(
                partial(_record_stream, tuned),
                [_chunk(device, 0)[0]],
                batch_sizes=[1],
                device=device,
                ignore_failing_modules=False,
            )
        assert isinstance(tuned.module, TunedModule)
        assert selected_backend(tuned, type(backend)).key() == backend.key()
        _check_streams(tuned, device, case.tolerance)
        checkpoint = tmp_path / "ring-buffer.ait"
        ait.save(tuned, checkpoint)
        tuned.deactivate()
        restored = ait.load(StreamingConv(device, seed=1).eval(), checkpoint)
        assert isinstance(restored, ait.Module)
        assert isinstance(restored.module, TunedModule)
        assert selected_backend(restored, type(backend)).key() == backend.key()
        _check_streams(restored, device, case.tolerance)
    finally:
        if isinstance(restored, ait.Module):
            restored.deactivate()
        tuned.deactivate()


@pytest.mark.matrix("jit_tuning.models.ring-buffer-cache")
@with_backends("base", marks=RING_BUFFER_BACKEND_MARKS)
def test_ring_buffer_jit(case: BackendCase, device: torch.device) -> None:
    """Check streaming outputs and cache updates after JIT tuning.

    Args:
        case: Backend factory and numerical tolerance.
        device: Device for model parameters and inputs.
    """
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = len(OFFSETS)
    jit_config.batch_axis_required = False
    jit_config.strategy = pinned_strategy(backend)
    with prepare_for_jit_tuning():
        model = StreamingConv(device).eval()
    with torch.no_grad():
        _record_stream(model, _chunk(device, 0))
    (head,) = PatchedModule.heads
    assert head._state == ModuleState.TUNED
    tuned = head._wrapper
    try:
        _assert_backend(tuned, backend)
        _check_streams(model, device, case.tolerance)
    finally:
        if isinstance(tuned, TunedModule):
            tuned.deactivate()


def _chunk(device: torch.device, seed: int) -> torch.Tensor:
    """Create a deterministic streaming input.

    Args:
        device: Device for the input.
        seed: Seed used to generate the chunk.

    Returns:
        One chunk for the streaming model.
    """
    generator = torch.Generator(device=device).manual_seed(seed)
    return torch.randn(1, CHANNELS, CHUNK_SIZE, device=device, generator=generator)


def _record_stream(model: Callable, chunk: torch.Tensor) -> None:
    """Record consecutive calls through a fresh cache.

    Args:
        model: Model or wrapper to record.
        chunk: Representative input chunk.
    """
    cache = RingBuffer(chunk.device)
    for step, offset in enumerate(OFFSETS):
        model(chunk + step, torch.tensor([offset], device=chunk.device), cache)


def _assert_backend(tuned: object, backend: Backend) -> None:
    """Verify the stream selected the requested backend.

    Args:
        tuned: Wrapper containing the tuned graphs.
        backend: Backend pinned for this test.
    """
    assert isinstance(tuned, TunedModule)
    (selected,) = tuned.backends.values()
    assert type(selected) is type(backend)
    assert selected.key() == backend.key()


def _check_streams(model: Callable, device: torch.device, tolerance: Tolerance) -> None:
    """Compare independent ring-buffer streams with eager inference.

    Args:
        model: Tuned callable to compare.
        device: Device for model inputs and cache tensors.
        tolerance: Allowed numerical difference from eager.
    """
    reference = StreamingConv(device).eval()
    assert_matches_eager(
        partial(_run_streams, model),
        partial(_run_streams, reference),
        device,
        tolerance,
        batch_sizes=(2,),
    )


def _run_streams(model: Callable, value: torch.Tensor) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Interleave two callers across a full cycle of the ring buffer.

    Args:
        model: Tuned or eager streaming model.
        value: Seeded input with one row per stream.

    Returns:
        The output and both callers' buffer contents after each call.
    """
    caches = [RingBuffer(value.device), RingBuffer(value.device)]
    # Each row supplies a distinct chunk per offset. The model still receives one stream per call.
    samples = value[:, : len(OFFSETS) * CHANNELS * CHUNK_SIZE]
    chunks = samples.reshape(len(caches), len(OFFSETS), 1, CHANNELS, CHUNK_SIZE)
    snapshots = []
    for step, offset in enumerate(OFFSETS):
        position = torch.tensor([offset], device=value.device)
        for stream, cache in enumerate(caches):
            result, returned = model(chunks[stream, step].clone(), position, cache)
            assert returned is cache
            # Preserve each step before the next write, including the inactive stream's history.
            snapshots.append((result.clone(), caches[0].frames.clone(), caches[1].frames.clone()))
    return snapshots
