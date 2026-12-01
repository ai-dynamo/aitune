# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Patch ONNX export for operators that Torch cannot export.

Importing this package registers the built-in patches.
"""

# The built-in patch modules register their patches when they are imported.
from aitune.torch.libs.exporting.patches.onnx import einsum, rms_norm  # noqa: F401
from aitune.torch.libs.exporting.patches.onnx.registry import (
    ONNXExportPatch,
    apply_model_passes,
    dynamo_translations,
    legacy_symbolics,
    register_onnx_export_patch,
    resolve_onnx_export_patches,
)

__all__ = [
    "ONNXExportPatch",
    "apply_model_passes",
    "dynamo_translations",
    "legacy_symbolics",
    "register_onnx_export_patch",
    "resolve_onnx_export_patches",
]
