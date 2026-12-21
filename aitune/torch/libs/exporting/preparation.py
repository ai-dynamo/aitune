# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare flat tensor inputs shared by AITune exporters."""

import inspect
import logging
from dataclasses import dataclass
from functools import cache

import torch
import torch.nn as nn
from packaging.version import Version

from aitune.torch.distributed import is_distributed_module
from aitune.torch.libs.exporting.dynamic_shapes import prepare_export_sample
from aitune.torch.libs.exporting.tensor_export_adapter import TensorExportAdapter
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_store import Sample
from aitune.torch.utils.module import local_parameter_bytes, move_tensors_to_device

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TensorExportPreparation:
    """Tensor-only module adapter and example inputs prepared for export.

    The fields form a matched pair: ``adapter(*flat_inputs)`` reconstructs the prepared sample call
    and returns its recorded tensor outputs. Preparation may resize sample tensors to make dynamic
    axes visible, so the flat inputs need not have the original sample shapes.

    Attributes:
        adapter: Module that rebuilds the Python call using recorded tensor paths and non-tensor values.
        flat_inputs: Prepared example tensors in the adapter's recorded input order.
    """

    adapter: TensorExportAdapter
    flat_inputs: tuple[torch.Tensor, ...]


def prepare_tensor_export(
    module: nn.Module,
    sample: Sample,
    graph_spec: GraphSpec,
    *,
    device: torch.device | str | None = None,
    use_named_inputs: bool = False,
) -> TensorExportPreparation:
    """Prepare a structured module call for a tensor-only exporter.

    Uses recorded metadata without executing the module. Device placement applies
    only to sample tensors.

    For ``module(x, state={"bias": bias, "scale": 2})``, the pair contains an adapter that
    retains scale 2 and flat inputs ``(prepared_x, prepared_bias)``. The caller is responsible
    for placing the module on the appropriate device before export.

    Args:
        module: Module to prepare.
        sample: Representative positional and keyword inputs.
        graph_spec: Recorded input and output metadata.
        device: Optional destination for ordinary tensor leaves.
        use_named_inputs: Use named positional parameters instead of variadic inputs.

    Returns:
        The module adapter and its flat example inputs.
    """
    prepared_sample: Sample = prepare_export_sample(sample, graph_spec)
    if device is not None:
        prepared_sample = move_tensors_to_device(prepared_sample, device)

    forward_inputs = graph_spec.forward_signature.normalize(*prepared_sample)
    flat_inputs = graph_spec.input_spec.flatten_tensors(forward_inputs.arguments)
    adapter_type = _adapter_with_named_inputs(len(flat_inputs)) if use_named_inputs else TensorExportAdapter
    adapter = adapter_type(module, prepared_sample, graph_spec)
    return TensorExportPreparation(adapter=adapter, flat_inputs=flat_inputs)


def export_needs_named_inputs() -> bool:
    """Return whether Torch Export needs named parameters to retain input guards."""
    return Version(torch.__version__).release[:2] == (2, 9)


def has_room_for_weight_copy(module: nn.Module, device: torch.device | str | None) -> bool | None:
    """Estimate whether strict tracing can clone the module's parameters on CUDA.

    Args:
        module: Module already placed for export.
        device: Requested export device. If omitted, use the CUDA parameters' device.

    Returns:
        True for CPU or when a copy fits, False when it would exhaust the GPU,
        or None when a local reading cannot establish available memory.
    """
    if device is None:
        device = next((p.device for p in module.parameters() if p.is_cuda), None)
    if device is None or torch.device(device).type != "cuda":
        return True
    # A rank-local memory reading must not change tracing across a collective.
    if is_distributed_module(module):
        return None
    size = local_parameter_bytes(module)
    if not size:
        return True
    try:
        free, _ = torch.cuda.mem_get_info(device)
    except RuntimeError as error:
        logger.warning("Cannot estimate export memory on %s (%s)", device, error)
        return None
    if size < free:
        return True

    logger.info(
        "Strict Torch Export could exhaust %s for %s with %.2f GiB of parameters and %.2f GiB free",
        device,
        type(module).__name__,
        size / 2**30,
        free / 2**30,
    )
    return False


@cache
def _adapter_with_named_inputs(num_inputs: int) -> type[TensorExportAdapter]:
    # PyTorch 2.9 cannot resolve variadic input names in guards after decomposition (pytorch#162599).
    class NamedInputsTensorExportAdapter(TensorExportAdapter):
        def forward(self, *flat_inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return super().forward(*flat_inputs)

    names = ("self", *(f"flat_input_{index}" for index in range(num_inputs)))
    NamedInputsTensorExportAdapter.forward.__dict__["__signature__"] = inspect.Signature([
        inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in names
    ])
    return NamedInputsTensorExportAdapter
