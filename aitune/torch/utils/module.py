# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch module utilities for parameter counting, device management, and memory offloading."""

import weakref
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Optional
from weakref import WeakValueDictionary

import torch
import torch.nn as nn
from torch.distributed.tensor import DTensor
from torch.nn.parallel import DistributedDataParallel

from aitune.torch.integrations import is_integration_distributed_module
from aitune.torch.module.locator import Locator
from aitune.torch.module.onnx_module import OnnxModule
from aitune.torch.utils.memory import cleanup_memory
from aitune.utils.monitoring import annotate

if TYPE_CHECKING:
    from aitune.torch.backend import Backend


_EXTERNALLY_MANAGED_MODULES: WeakValueDictionary[int, nn.Module] = WeakValueDictionary()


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


def get_module_device(module: nn.Module) -> Optional["torch.device"]:
    """Get the device of the given module.

    Args:
        module: Module to get the device of.

    Returns:
        The device of module based on parameters. If not parameters, returns None.
    """
    try:
        return next(module.parameters()).device
    except StopIteration:
        return None


def has_distributed_placement(module: nn.Module) -> bool:
    """Return whether a module holds state whose placement the application owns.

    DistributedDataParallel wrappers, DTensor parameters or buffers, and modules
    implemented by ``torch.distributed`` must not be moved by AITune. Modules that
    are only recognized by an integration (for example Diffusers context
    parallelism) replicate ordinary tensors on every rank and can be moved between
    the rank device, host memory, and ``meta``.
    """
    if isinstance(module, DistributedDataParallel):
        return True

    tensors = (*module.parameters(recurse=True), *module.buffers(recurse=True))
    if any(
        isinstance(tensor, DTensor) or type(tensor).__module__.startswith("torch.distributed") for tensor in tensors
    ):
        return True

    return any(
        isinstance(child, DistributedDataParallel) or type(child).__module__.startswith("torch.distributed")
        for child in module.modules()
    )


def is_distributed_module(module: nn.Module) -> bool:
    """Return whether a module requires distributed backend execution.

    DTensor state, modules implemented by ``torch.distributed``, and structures
    recognized by enabled integrations are detected automatically.
    """
    return has_distributed_placement(module) or is_integration_distributed_module(module)


def register_externally_managed_module(module: nn.Module) -> None:
    """Preserve the fixed source tree's placement for each node's lifetime.

    Independent copies have new identities and remain movable. A surviving source child
    stays protected after its former root is collected. Cross-tree tensor/storage aliases
    and changing this ownership tree after registration are outside the caller contract.
    """
    for owned_module in module.modules():
        _EXTERNALLY_MANAGED_MODULES[id(owned_module)] = owned_module


def is_externally_managed_module(module: nn.Module) -> bool:
    """Return whether this exact source node has externally owned placement."""
    return _EXTERNALLY_MANAGED_MODULES.get(id(module)) is module


def validate_external_backend(backend: "Backend") -> None:
    """Require a qualified eager or Inductor JIT candidate for external source placement."""
    from aitune.torch.backend.torch_eager import TorchEagerBackend
    from aitune.torch.backend.torch_inductor_jit_backend import TorchInductorJitBackend

    if type(backend) is TorchEagerBackend:
        return
    if type(backend) is not TorchInductorJitBackend:
        raise ValueError("External device management supports only TorchEagerBackend and TorchInductorJitBackend")
    if backend._config.mode not in (None, "default", "max-autotune-no-cudagraphs") or backend._config.options not in (
        None,
        {},
    ):
        raise ValueError(
            "External Inductor JIT requires default or max-autotune-no-cudagraphs mode without custom options"
        )


def _can_move_module(module: nn.Module, *, operation: str) -> bool:
    """Preserve protected sources and reject their unmarked ancestors before mutation."""
    if is_externally_managed_module(module) or has_distributed_placement(module):
        return False
    if any(is_externally_managed_module(child) for child in module.modules()):
        raise RuntimeError(
            f"Cannot {operation} {module.__class__.__name__}: it contains an externally managed subtree. "
            "Move independent ordinary submodules individually or manage placement through the external runtime."
        )
    return True


def move_module_to_device(module: nn.Module, device: str | torch.device) -> None:
    """Move an ordinary module while preserving application-managed placement.

    Modules with distributed placement and externally managed modules retain their existing placement.

    Raises:
        RuntimeError: The ordinary module contains an externally managed subtree;
            no part of its tree is moved.
    """
    if _can_move_module(module, operation="move"):
        module.to(device)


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
    """Offload an ordinary module while preserving application-managed placement.

    Integration-detected distributed modules with replicated weights, such as
    Diffusers context-parallel modules, are offloaded like ordinary modules.

    Parameters and buffers registered with ``keep_on_device`` are not moved, so modules that share them keep working.

    Args:
        model: Model to offload, including any nested ONNX Runtime sessions.
        device: Device to offload to. ONNX modules use CPU for meta.

    Raises:
        RuntimeError: The ordinary module contains an externally managed subtree;
            no tensors or ONNX sessions are moved and memory cleanup is skipped.
    """
    if not _can_move_module(model, operation="offload"):
        return

    with annotate("Offloading module"):
        kept = {id(t) for t in (*model.parameters(), *model.buffers()) if is_kept_on_device(t)}
        if kept:
            # Same conversion as ``model.to(device)``, which goes through ``_apply`` too, minus the kept tensors.
            model._apply(lambda t: t if id(t) in kept else t.to(device))
        else:
            model.to(device)

        if isinstance(model, OnnxModule):
            model.offload(device)
            return

        # TODO(kn): go deeper?
        for module in model.modules():
            if isinstance(module, OnnxModule):
                module.offload(device)
        cleanup_memory()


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
