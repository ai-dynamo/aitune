# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export BF16 axis permutations that ONNX Einsum rejects below opset 28.

Remove this patch when AITune exports at opset 28 or later.
"""

import onnx_ir as ir

from aitune.torch.libs.exporting.patches.onnx.registry import ONNXExportPatch, register_onnx_export_patch


def lower_bf16_einsum_permutations(model: ir.Model) -> None:
    """Use a lossless Transpose for unary axis permutations unsupported by Einsum-12."""
    for graph in model.graphs():
        for node in graph:
            if node.domain or node.op_type != "Einsum" or len(node.inputs) != 1:
                continue
            operand = node.inputs[0]
            if operand is None or operand.dtype != ir.DataType.BFLOAT16:
                continue
            # Transpose admits BF16 from opset 13; Einsum itself admits it from 28.
            if not 13 <= model.opset_imports[""] < 28:
                continue
            equation = node.attributes["equation"].as_string().replace(" ", "")
            axes, arrow, output = equation.partition("->")
            if not arrow or not axes.isalpha() or len(set(axes)) != len(axes) or sorted(axes) != sorted(output):
                continue
            node.op_type = "Transpose"
            del node.attributes["equation"]
            node.attributes["perm"] = ir.AttrInt64s("perm", [axes.index(axis) for axis in output])


register_onnx_export_patch(
    ONNXExportPatch(name="bf16_einsum", onnx_rewrite=lower_bf16_einsum_permutations, skip_on_registration_error=True)
)
