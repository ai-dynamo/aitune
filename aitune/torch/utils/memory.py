# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch memory utilities for garbage collection and CUDA cache cleanup."""

import contextlib
import ctypes
import gc
import logging
import os
import traceback
from collections.abc import Generator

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
    with release_transient_memory(release_host=True):
        if error is not None:
            _clear_traceback_frames(error)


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
    except Exception as error:
        # Clear completed export frames before collection. For other operations
        # keep locals for debugging until tuning handles the failure.
        if release_host:
            _clear_traceback_frames(error)
        raise
    finally:
        if release_host:
            cpu_cleanup()
        else:
            gc_collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        get_default_collector().sample_now()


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
