# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export RMSNorm to ONNX as standard operators.

Torch has no ONNX translation for RMSNorm below opset 23. ``torch.onnx.export`` has two export paths, and this
module adds a translation for each. The built-in ``rms_norm`` ONNX export patch applies them:

- ``dynamo=False``: the legacy tracer rejects ``aten::rms_norm``. ``rms_norm_symbolic`` translates it.
- ``dynamo=True``: Dynamo export on CUDA keeps ``aten._fused_rms_norm``, which has no ONNX translation in
  Torch 2.14. ``get_rms_norm_translations()`` returns a translation for it to pass as ``custom_translation_table``.

Both translations normalize in float32, or in float64 for float64 inputs, and cast the result back to the
input type before they multiply by the weight, as ONNX ``RMSNormalization`` does. ONNX Runtime fuses this
operator pattern into one kernel. A weight of another type is multiplied in the computation type before the
cast, as Torch does, because casting it to the input type could overflow it.

Remove this patch when AITune exports at opset 23 or later and no longer supports the legacy tracer, which stops
at opset 20.
"""

from collections.abc import Callable, Sequence
from typing import Any

import onnx_ir as ir
import onnxscript
import torch
from torch.onnx import symbolic_helper

from aitune.torch.libs.exporting.patches.onnx.registry import ONNXExportPatch, register_onnx_export_patch

# CastLike exists from opset 15. The legacy exporter uses this function for opsets 15 to 20.
_RMS_NORM_SYMBOLIC_OPSET = 15

# onnxscript types its operators for script mode, but the Dynamo exporter traces them with ONNX IR values.
op: Any = onnxscript.opset18


@symbolic_helper.parse_args("v", "is", "v", "f")
def rms_norm_symbolic(
    g,
    # The argument names follow the aten::rms_norm schema.
    input: torch.Value,  # noqa: A002
    normalized_shape: list[int],
    weight: torch.Value,
    eps: float | None,
) -> torch.Value:
    """Build ``aten::rms_norm`` for the legacy ONNX tracer."""
    input_type = input.type().scalarType()
    is_double = input_type == "Double"
    computation_type = ir.DataType.DOUBLE if is_double else ir.DataType.FLOAT
    torch_computation_type = torch.float64 if is_double else torch.float32
    # The legacy tracer keeps casts to the same type, and they stop ONNX Runtime from fusing the pattern.
    needs_cast = input_type not in {"Float", "Double"}
    x = g.op("Cast", input, to_i=computation_type) if needs_cast else input
    exponent = g.op("Constant", value_t=torch.tensor(2.0, dtype=torch_computation_type))
    mean_square = _reduce_mean(g, g.op("Pow", x, exponent), list(range(-len(normalized_shape), 0)))
    epsilon = g.op("Constant", value_t=torch.tensor(_epsilon(eps, is_double), dtype=torch_computation_type))
    result = g.op("Div", x, g.op("Sqrt", g.op("Add", mean_square, epsilon)))
    has_weight = not weight.node().mustBeNone()
    if has_weight and weight.type().scalarType() != input_type:
        result = g.op("Mul", result, g.op("Cast", weight, to_i=computation_type))
        return g.op("CastLike", result, input) if needs_cast else result
    if needs_cast:
        result = g.op("CastLike", result, input)
    return g.op("Mul", result, weight) if has_weight else result


def get_rms_norm_translations() -> dict[Callable, Callable]:
    """Return Dynamo custom translations for the RMSNorm operators that this Torch version has."""
    if not has_fused_rms_norm():
        return {}
    return {torch.ops.aten._fused_rms_norm.default: _fused_rms_norm}


def has_fused_rms_norm() -> bool:
    """Return whether Torch has the ``aten._fused_rms_norm`` schema that the Dynamo translation handles."""
    # Torch 2.8 has an MPS-only _fused_rms_norm(input, int normalized_shape_ndim, weight, eps) -> Tensor.
    # From Torch 2.9, it takes the normalized shape and also returns the inverse RMS.
    if not hasattr(torch.ops.aten, "_fused_rms_norm"):
        return False
    return len(torch.ops.aten._fused_rms_norm.default._schema.returns) == 2


def _reduce_mean(g, x: torch.Value, axes: list[int]) -> torch.Value:
    """Average over the axes, which ReduceMean takes as an input from opset 18 and as an attribute before."""
    if g.opset < 18:
        return g.op("ReduceMean", x, axes_i=axes, keepdims_i=1)
    return g.op("ReduceMean", x, g.op("Constant", value_t=torch.tensor(axes)), keepdims_i=1)


def _epsilon(eps: float | None, is_double: bool) -> float:
    """Return Torch's default epsilon for the computation type if the call has none."""
    if eps is not None:
        return eps
    return torch.finfo(torch.float64 if is_double else torch.float32).eps


def _fused_rms_norm(
    # The argument names follow the aten._fused_rms_norm schema.
    input: ir.Value,  # noqa: A002
    normalized_shape: Sequence[int],
    weight: ir.Value | None = None,
    eps: float | None = None,
) -> tuple[ir.Value, ir.Value]:
    """Build ``aten._fused_rms_norm`` and its inverse RMS output for the Dynamo exporter."""
    is_double = input.dtype == ir.DataType.DOUBLE
    computation_type = ir.DataType.DOUBLE if is_double else ir.DataType.FLOAT
    x = op.Cast(input, to=computation_type)
    axes = op.Constant(value_ints=list(range(-len(normalized_shape), 0)))
    exponent = op.Constant(value=ir.tensor(2.0, dtype=computation_type))
    mean_square = op.ReduceMean(op.Pow(x, exponent), axes, keepdims=1)
    epsilon = op.Constant(value=ir.tensor(_epsilon(eps, is_double), dtype=computation_type))
    rms = op.Sqrt(op.Add(mean_square, epsilon))
    result = op.Div(x, rms)
    if weight is not None and weight.dtype != input.dtype:
        result = op.Mul(result, op.Cast(weight, to=computation_type))
        return op.CastLike(result, input), op.Reciprocal(rms)
    result = op.CastLike(result, input)
    if weight is not None:
        result = op.Mul(result, weight)
    return result, op.Reciprocal(rms)


register_onnx_export_patch(
    ONNXExportPatch(
        name="rms_norm",
        symbolics={"aten::rms_norm": (rms_norm_symbolic, _RMS_NORM_SYMBOLIC_OPSET)},
        translations=get_rms_norm_translations,
        skip_on_registration_error=True,
    )
)
