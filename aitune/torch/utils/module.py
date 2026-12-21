# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch module utilities for parameter counting, device management, and memory offloading."""

import logging
import weakref
from collections.abc import Iterable
from itertools import chain
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor

from aitune.global_context import MODULE_CONTEXT_KEY, global_context
from aitune.torch.distributed import has_distributed_placement
from aitune.torch.module.locator import Locator
from aitune.torch.module.onnx_module import OnnxModule
from aitune.torch.utils.memory import cleanup_memory, cpu_cleanup
from aitune.utils.monitoring import annotate
from aitune.utils.monitoring.setup_hardware_metrics import get_default_collector

if TYPE_CHECKING:
    from aitune.torch.backend.backend import Backend

logger = logging.getLogger(__name__)


def format_num_parameters(num: int) -> str:
    """Formats a number into human-readable format with appropriate suffixes.

    Args:
        num: The number to format.

    Returns:
        A string representation of the number in human-readable format
        (e.g., "1.2B", "500M", "100K", "50").

    Examples:
        >>> format_num_parameters(1_200_000_000)
        '1.2B'
        >>> format_num_parameters(500_000)
        '500.0K'
        >>> format_num_parameters(50)
        '50'
    """
    if num >= 1_000_000_000:
        return f"{num / 1_000_000_000:.1f}B"
    if num >= 1_000_000:
        return f"{num / 1_000_000:.1f}M"
    if num >= 1_000:
        return f"{num / 1_000:.1f}K"
    return f"{num}"


def count_parameters(module: nn.Module) -> int:
    """Counts the total number of parameters and returns the count as an integer.

    Args:
        module: The PyTorch module to count parameters for.

    Returns:
       The total number of parameters as an integer (e.g., 1200000, 500000, 100).

    Examples:
        >>> import torch.nn as nn
        >>> module = nn.Linear(1000, 100)
        >>> count_parameters(module)
        100100
    """
    num_params = sum(p.numel() for p in module.parameters())
    return num_params


@torch.no_grad()
def local_parameter_bytes(module: nn.Module) -> int:
    """Count one copy of the parameters on this rank, including local shards and full replicas."""
    total = 0
    for parameter in module.parameters():
        local = parameter.to_local() if isinstance(parameter, DTensor) else parameter
        total += local.numel() * local.element_size()
    return total


def move_module_to_device(module: nn.Module, device: str | torch.device) -> None:
    """Move a module while preserving application-owned distributed placement."""
    if has_distributed_placement(module):
        return
    # Avoid collecting the entire Python heap for repeated moves to the same device.
    if torch.device(device).type != "cuda" or not any(
        tensor.device.type == "cpu" for tensor in chain(module.parameters(), module.buffers())
    ):
        module.to(device)
        return

    with annotate("Moving module from CPU to CUDA"):
        module.to(device)
    # Module.to uses blocking transfers by default. No device-wide barrier is needed.
    with annotate("Releasing CPU memory after transfer"):
        cpu_cleanup()
        get_default_collector().sample_now()


def move_tensors_to_device(value: Any, device: str | torch.device) -> Any:
    """Recursively move ordinary tensor leaves while preserving distributed tensors."""
    for locator, tensor in Locator.find_leaves(value, only_tensors=True):
        # Registered types can expose non-tensor metadata even when traversal requests tensors only.
        if not isinstance(tensor, torch.Tensor) or isinstance(tensor, DTensor):
            continue

        value = locator.set_value(value, tensor.to(device))
    return value


# Weights that offloading must leave where they are, because something outside the offloaded module still uses or
# moves them (``ait.wrap`` on modules from ``ait.inspect(..., call_tree=True)``). Weak, so the set does not keep
# models alive.
# Keyed by ``id``: a WeakSet would compare tensors with ``==``, which is element-wise.
# Each entry has owners (the ids of the wrapped modules that keep it, ``None`` for unowned): a tensor stays kept
# while any owner keeps it, so releasing one wrapped module does not drop what another still needs.
_KEPT_ON_DEVICE: dict[int, tuple["weakref.ref[torch.Tensor]", set[int | None]]] = {}


def _owner_key(owner: object | None) -> int | None:
    # An AITune wrapper proxy stands for the module it wraps.
    return None if owner is None else id(getattr(owner, "__wrapped__", owner))


def keep_on_device(tensors: Iterable[torch.Tensor], owner: object | None = None) -> None:
    """Exclude ``tensors`` from every later ``offload``; they stay the same objects on the same device.

    Args:
        tensors: The tensors to keep.
        owner: The wrapped module that keeps them, so ``release_kept_on_device(owner)`` can drop its share; None
            keeps them until ``clear_kept_on_device``.
    """
    for tensor in tensors:
        entry = _KEPT_ON_DEVICE.get(id(tensor))
        owners = entry[1] if entry is not None and entry[0]() is tensor else set()
        owners.add(_owner_key(owner))
        _KEPT_ON_DEVICE[id(tensor)] = (weakref.ref(tensor), owners)


def is_kept_on_device(tensor: torch.Tensor, owner: object | None = None) -> bool:
    """Whether ``tensor`` is kept and still alive; with ``owner``, whether that owner keeps it."""
    entry = _KEPT_ON_DEVICE.get(id(tensor))
    if entry is None or entry[0]() is not tensor:
        return False
    return owner is None or _owner_key(owner) in entry[1]


def release_kept_on_device(owner: object) -> None:
    """Drop ``owner``'s share of every kept tensor; a tensor no other owner keeps is no longer kept."""
    key = _owner_key(owner)
    for tensor_id in list(_KEPT_ON_DEVICE):
        owners = _KEPT_ON_DEVICE[tensor_id][1]
        owners.discard(key)
        if not owners:
            del _KEPT_ON_DEVICE[tensor_id]


def clear_kept_on_device() -> None:
    """Forget the tensors registered with ``keep_on_device``."""
    _KEPT_ON_DEVICE.clear()


def offload(model: nn.Module, device: str | torch.device = "meta") -> None:
    """Offload a module while preserving application-owned distributed placement.

    Integration-detected distributed modules with replicated weights, such as
    Diffusers context-parallel modules, are offloaded like ordinary modules.

    Parameters and buffers registered with ``keep_on_device`` are not moved, so modules that share them keep working.

    Args:
        model: Model to offload, including any nested ONNX Runtime sessions.
        device: Device to offload to. ONNX modules use CPU for meta.
    """
    name = global_context.get(MODULE_CONTEXT_KEY) or type(model).__name__
    if has_distributed_placement(model):
        logger.info("Skipping offload of %s to %s because the application manages distributed placement", name, device)
        return

    with annotate("Offloading module"):
        # Keep only device identifiers so diagnostics do not retain the original CUDA storage.
        sources: set[torch.device] = set()
        if logger.isEnabledFor(logging.WARNING):
            sources = {t.device for t in chain(model.parameters(), model.buffers()) if t.is_cuda}
        before = {source: _log_offload_memory("Before", model, name, source, device) for source in sources}

        kept = {id(t) for t in (*model.parameters(), *model.buffers()) if is_kept_on_device(t)}
        if kept:
            # Same conversion as ``model.to(device)``, which goes through ``_apply`` too, minus the kept tensors.
            model._apply(lambda t: t if id(t) in kept else t.to(device))
        else:
            model.to(device)

        if isinstance(model, OnnxModule):
            model.offload(device)
        else:
            # TODO(kn): go deeper?
            for module in model.modules():
                if isinstance(module, OnnxModule):
                    module.offload(device)
            cleanup_memory()

        for source, previous in before.items():
            current = _log_offload_memory("After", model, name, source, device)
            if previous is None or current is None:
                continue
            old_parameters, old_allocated = previous
            parameters, allocated = current
            if parameters < old_parameters and allocated >= old_allocated:
                logger.warning(
                    "Offloaded %.3f GiB of %s parameters from %s but PyTorch allocated memory did not decrease. "
                    "Check for tensors retaining the original storage or concurrent allocations.",
                    (old_parameters - parameters) / 2**30,
                    name,
                    source,
                )


def offload_before_activation(model: nn.Module, backend: "Backend") -> None:
    """Free CUDA memory before loading the selected AOT runner.

    A later JIT candidate may have moved the original weights back to CUDA.
    Keep them on CPU for fallback until all selected runners can load together.

    Args:
        model: Original module used to profile the candidates.
        backend: Backend selected for the current graph.
    """
    from aitune.torch.backend.backend import BuildMode

    if backend.build_mode != BuildMode.AHEAD_OF_TIME:
        return
    if not any(parameter.is_cuda for parameter in model.parameters()):
        name = global_context.get(MODULE_CONTEXT_KEY) or type(model).__name__
        logger.info("Skipping offload of %s before activation because it has no CUDA parameters", name)
        return
    offload(model, device="cpu")


def offload_after_tuning(
    model: nn.Module,
    backends: Iterable["Backend"],
    device: str | torch.device,
) -> None:
    """Offload a tuned ordinary module when no selected backend builds just in time."""
    from aitune.torch.backend.backend import BuildMode

    backends = tuple(backends)
    if not backends or any(backend.build_mode == BuildMode.JUST_IN_TIME for backend in backends):
        return

    offload(model, device=device)


def get_default_backend_for_module(module: nn.Module) -> "Backend":
    """Gets the default backend for a module."""
    from aitune.torch.backend import ONNXRuntimeBackend, TorchEagerBackend

    return ONNXRuntimeBackend() if isinstance(module, OnnxModule) else TorchEagerBackend()


def _log_offload_memory(
    phase: str, model: nn.Module, name: str, source: torch.device, target: str | torch.device
) -> tuple[int, int] | None:
    """Compare module parameters, PyTorch allocator usage and device-wide free memory.

    Args:
        phase: Whether this sample precedes or follows the transfer and cleanup.
        model: Module being offloaded.
        name: Module name in the tuning workflow.
        source: Original CUDA device, also sampled after the move.
        target: Requested offload destination.

    Returns:
        Parameter and PyTorch allocation sizes in bytes, or None if the query failed.
    """
    try:
        parameters = sum(p.numel() * p.element_size() for p in model.parameters() if p.device == source)
        allocated = torch.cuda.memory_allocated(source)
        reserved = torch.cuda.memory_reserved(source)
        free, _ = torch.cuda.mem_get_info(source)
    except RuntimeError as error:
        logger.warning("%s offloading %s to %s, could not read memory on %s (%s)", phase, name, target, source, error)
        return None

    gib = 1024**3
    logger.info(
        "%s offloading %s to %s (source %s), CUDA parameters %.3f GiB, PyTorch allocated %.3f GiB, "
        "PyTorch reserved %.3f GiB, GPU free %.3f GiB",
        phase,
        name,
        target,
        source,
        parameters / gib,
        allocated / gib,
        reserved / gib,
        free / gib,
    )
    return parameters, allocated
