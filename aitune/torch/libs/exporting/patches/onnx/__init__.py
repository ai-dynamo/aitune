# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Patch ONNX export for operators that Torch cannot export.

Importing this package registers the built-in patches.
"""

# The built-in patch modules register their patches when they are imported.
from aitune.torch.libs.exporting.patches.onnx import complex_index, einsum, rms_norm  # noqa: F401
from aitune.torch.libs.exporting.patches.onnx.registry import (
    ONNXExportPatch,
    ONNXTranslation,
    register_dynamo_translations,
    register_legacy_symbolics,
    register_onnx_export_patch,
    rewrite_onnx_model,
)

__all__ = [
    "ONNXExportPatch",
    "ONNXTranslation",
    "register_dynamo_translations",
    "register_legacy_symbolics",
    "register_onnx_export_patch",
    "rewrite_onnx_model",
]
