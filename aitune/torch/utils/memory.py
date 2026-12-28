# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch memory utilities for garbage collection and CUDA cache cleanup."""

import contextlib
import ctypes
import gc
import logging
import os
import traceback
from collections.abc import Callable, Generator

import torch

from aitune.utils.monitoring.setup_hardware_metrics import get_default_collector

logger = logging.getLogger(__name__)


def is_out_of_memory_error(error: BaseException) -> bool:
    """Detect allocation failures even when a compiler wraps the original exception.

    Args:
        error: Exception raised during capture.

    Returns:
        Whether the exception chain contains a PyTorch or host allocation failure.
    """
    return any(isinstance(cause, (torch.OutOfMemoryError, MemoryError)) for cause in _exception_chain(error))


def release_failed_tuning_memory(error: BaseException | None) -> None:
    """Recover memory before restoring the original module for eager inference.

    Args:
        error: Local tuning failure, or None if only another rank failed.
    """
    _release_memory(release_host=True, primary_error=error, recovering=True)


def gc_collect() -> None:
    """Collect cyclic garbage outside pytest."""
    if "PYTEST_CURRENT_TEST" not in os.environ:
        gc.collect()


@contextlib.contextmanager
def release_transient_memory(*, release_host: bool = False) -> Generator[None, None, None]:
    """Release unreachable objects and unused CUDA allocator blocks on exit.

    Args:
        release_host: Also reclaim pinned buffers and trim the CPU heap after export.
    """
    try:
        yield
    except BaseException as error:
        _release_memory(release_host=release_host, primary_error=error, recovering=True)
        raise
    else:
        _release_memory(release_host=release_host)


def sample_memory() -> None:
    """Keep optional hardware diagnostics from interrupting tuning or recovery."""
    try:
        get_default_collector().sample_now()
    except Exception:
        logger.warning("Could not sample memory after cleanup", exc_info=True)


def _release_memory(
    *, release_host: bool, primary_error: BaseException | None = None, recovering: bool = False
) -> None:
    """Run all cleanup steps, preserving the original failure during recovery."""
    steps: list[Callable[[], None]] = []
    if release_host and primary_error is not None:
        steps.append(lambda: _clear_traceback_frames(primary_error))
    steps.extend((cpu_cleanup if release_host else gc_collect, _empty_cuda_cache))
    first_error: Exception | None = None
    for cleanup in steps:
        try:
            cleanup()
        except Exception as error:
            if recovering:
                if primary_error is not None:
                    primary_error.add_note(f"Memory cleanup failed: {error}")
                logger.warning("Could not complete a memory cleanup step", exc_info=True)
            elif first_error is None:
                first_error = error
            else:
                first_error.add_note(f"Additional memory cleanup failure: {error}")
    sample_memory()
    if first_error is not None:
        raise first_error


def _empty_cuda_cache() -> None:
    """Release unused CUDA allocator blocks if CUDA is available."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def cleanup_memory() -> None:
    """Perform garbage collection and CUDA cache cleanup."""
    cpu_cleanup()
    gpu_cleanup()


def gpu_cleanup():
    """Perform CUDA cache cleanup."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def cpu_cleanup():
    """Reclaim unused host memory where the allocator supports it."""
    gc_collect()
    # Older PyTorch versions do not expose the pinned host allocator's cache.
    empty_host_cache = getattr(torch.accelerator, "empty_host_cache", None)
    if empty_host_cache is not None and torch.cuda.is_initialized():
        try:
            empty_host_cache()
        except RuntimeError:
            logger.warning("Could not release cached pinned host memory", exc_info=True)
    cpu_cleanup_low_level()


def cpu_cleanup_low_level():
    """Perform low-level CPU memory cleanup."""
    import platform

    try:
        if platform.system() == "Linux":
            # Resolve the process allocator directly. ctypes.util is a separate
            # module and may not have been imported by the application.
            ctypes.CDLL(None).malloc_trim(0)
        elif platform.system() == "Windows":
            ctypes.windll.msvcrt._malloc_trim(0)
    except (OSError, AttributeError):
        logger.debug("The process allocator does not support heap trimming", exc_info=True)


def _clear_traceback_frames(error: BaseException) -> None:
    """Release locals in completed frames while preserving the traceback for logging.

    Args:
        error: A failed export or tuning attempt. Chained exceptions can retain
            intermediate tensors even after the outer exception has been logged.
    """
    for current in _exception_chain(error):
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)


def _exception_chain(error: BaseException) -> Generator[BaseException, None, None]:
    """Walk both explicit and implicit exception chains.

    Args:
        error: Outermost exception.

    Yields:
        Each reachable exception once, even when the chain contains cycles.
    """
    seen = set()
    pending = [error]
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        if current.__cause__ is not None:
            pending.append(current.__cause__)
        if current.__context__ is not None:
            pending.append(current.__context__)
