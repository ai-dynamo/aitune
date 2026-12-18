# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export modules through the flat tensor boundary with Torch Export."""

import logging
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
from torch._dynamo.exc import UserError, UserErrorType
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.fx.experimental.symbolic_shapes import ConstraintViolationError
from torch.utils import _pytree
from torch.utils._pytree import tree_map

from aitune.torch.distributed import is_distributed_module
from aitune.torch.libs.exporting.dynamic_shapes import (
    TorchDynamicShapes,
    build_dynamic_shapes,
    log_dynamic_shapes,
)
from aitune.torch.libs.exporting.preparation import export_needs_named_inputs, prepare_tensor_export
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_store import Sample
from aitune.torch.utils.aot_input_shapes import StaticInputShapes, capture_static_input_shapes

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TorchExportResult:
    """Program and dynamic-shape rules produced by Torch Export.

    Attributes:
        exported_program: Program accepting flat tensors and returning user tensor results followed by
            any additional tensors required to restore input mutations.
        static_input_shapes: Final user tensor shapes in flat input order. None marks a symbolic axis.
        dynamic_shapes: Input constraints used for export, or None when all input dimensions are static.
    """

    exported_program: torch.export.ExportedProgram
    dynamic_shapes: TorchDynamicShapes | None
    static_input_shapes: StaticInputShapes


class TorchExporter:
    """Export a module through AITune's flat tensor interface.

    The returned program uses the adapter's tensor order, rather than the original Python call layout.
    For ``module(x, state={"bias": bias})`` returning ``{"result": x + bias}``, its module accepts
    ``(x, bias)`` and returns ``(result,)``. Backend integration must restore the Python output structure.
    Mutating modules can return additional state tensors described by the graph's forward effects specification;
    backends consume these internally to restore input changes before returning user outputs.

    Default tracing tries strict export, then non-strict export for modules that strict tracing cannot
    capture. Each attempt prepares fresh sample containers and an adapter; the original module is shared,
    so this does not roll back changes to module state. An explicit strict setting disables the retry.

    Args:
        use_dynamic: Use DYNAMIC hints to infer constraints while requiring varying axes to stay dynamic.
            If False, use named bounded dimensions; inferred dimensions with matching bounds share a dimension.
        strict: Select strict or non-strict export. ``None`` tries strict export first and then falls back.
        fallback_to_dynamic_hints: Retry rejected explicit constraints with bounded ``Dim.DYNAMIC`` hints.
    """

    def __init__(
        self,
        *,
        use_dynamic: bool = True,
        strict: bool | None = None,
        fallback_to_dynamic_hints: bool = False,
    ):
        """Initialize the dynamic-shape and tracing modes."""
        self.use_dynamic = use_dynamic
        self.strict = strict
        self.fallback_to_dynamic_hints = fallback_to_dynamic_hints

    def export(
        self,
        module: nn.Module,
        sample: Sample,
        graph_spec: GraphSpec,
        *,
        device: torch.device | str | None = None,
    ) -> TorchExportResult:
        """Prepare a tensor-only example call and export the module."""
        dynamic_shapes = build_dynamic_shapes(graph_spec, use_dynamic=self.use_dynamic)
        # A registered DTensorSpec keeps the traced shapes, so a dynamic-shape program would fail to run.
        if dynamic_shapes is None and is_distributed_module(module):
            _register_dtensor_spec_as_constant()

        use_named_inputs = dynamic_shapes is not None and export_needs_named_inputs()
        strict_modes = (True, False) if self.strict is None else (self.strict,)
        strict_error: Exception | None = None
        for strict in strict_modes:
            # Dynamo still uses the variadic bytecode names in strict-mode guards on PyTorch 2.9.
            export_options = (
                {"prefer_deferred_runtime_asserts_over_guards": True} if use_named_inputs and strict else {}
            )
            dynamic_hints = _as_dynamic_hints(dynamic_shapes)
            can_fallback_to_hints = self.fallback_to_dynamic_hints and dynamic_hints is not dynamic_shapes
            shape_attempts = (dynamic_shapes, dynamic_hints) if can_fallback_to_hints else (dynamic_shapes,)
            for attempt, attempt_shapes in enumerate(shape_attempts):
                # A failed trace may mutate temporary Python state, so each attempt gets a fresh adapter.
                preparation = prepare_tensor_export(
                    module, sample, graph_spec, device=device, use_named_inputs=use_named_inputs
                )
                log_dynamic_shapes(attempt_shapes)
                logger.info("Exporting model with torch.export.export (strict=%s).", strict)
                try:
                    with torch.no_grad():
                        exported_program = _export_program(
                            preparation.adapter,
                            preparation.flat_inputs,
                            kwargs=None,
                            dynamic_shapes=attempt_shapes["flat_inputs"]
                            if use_named_inputs and attempt_shapes
                            else attempt_shapes,
                            strict=strict,
                            **export_options,
                        )
                except Exception as error:
                    if attempt == 0 and can_fallback_to_hints and _is_constraint_violation(error):
                        logger.warning(
                            "Explicit dynamic-shape constraints were rejected; retrying export with bounded "
                            "dynamic hints."
                        )
                        continue
                    if strict_error is not None:
                        raise error from strict_error
                    if self.strict is not None:
                        raise
                    strict_error = error
                    logger.warning("Strict Torch Export failed; retrying with non-strict tracing: %s", error)
                    break
                else:
                    return TorchExportResult(
                        exported_program=exported_program,
                        dynamic_shapes=attempt_shapes,
                        static_input_shapes=capture_static_input_shapes(exported_program, graph_spec),
                    )

        raise AssertionError("Torch Export tracing modes must not be empty")


def _export_program(*args: Any, **kwargs: Any) -> torch.export.ExportedProgram:
    try:
        return torch.export.export(*args, **kwargs)
    except ValueError as error:
        if kwargs.get("prefer_deferred_runtime_asserts_over_guards") and str(error).startswith(
            "Found the following conflicts between user-specified ranges and inferred ranges"
        ):
            raise ConstraintViolationError(str(error)) from error
        raise


def _register_dtensor_spec_as_constant() -> None:
    """Let Torch Export trace ``DTensor.from_local`` calls made by tensor-parallel hooks.

    Export rejects the ``DTensorSpec`` these calls pass unless it is a pytree constant
    (https://github.com/pytorch/pytorch/issues/175467). The registration is process-wide and stays in place
    because the exported program needs it to run.
    """
    if DTensorSpec in _pytree.SUPPORTED_NODES:
        return
    _pytree.register_constant(DTensorSpec)
    logger.debug("Registered DTensorSpec as a pytree constant for distributed Torch Export.")


def _is_constraint_violation(error: Exception) -> bool:
    """Return whether Torch Export rejected the supplied shape constraints."""
    return isinstance(error, ConstraintViolationError) or (
        isinstance(error, UserError) and getattr(error, "error_type", None) == UserErrorType.CONSTRAINT_VIOLATION
    )


def _as_dynamic_hints(dynamic_shapes: TorchDynamicShapes | None) -> TorchDynamicShapes | None:
    """Replace explicit dimensions with bounded dynamic hints while preserving shared dimensions."""
    if dynamic_shapes is None:
        return None

    hints = {}

    def replace(value):
        if not isinstance(value, torch.export.dynamic_shapes._Dim):
            return value
        if value not in hints:
            hints[value] = torch.export.Dim.DYNAMIC(min=value.min, max=value.max)
        return hints[value]

    dynamic_hints = tree_map(replace, dynamic_shapes)
    return dynamic_hints if hints else dynamic_shapes
