# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Translate complex indexing using ONNX Script's real-valued indexing functions.

ONNX Script represents a complex tensor as a real tensor with an extra final axis of size two.
ATen index arguments address only the original axes, so the existing translations preserve that
final axis without changes, including when advanced indices are broadcast or separated by None.

Torch does not register these translations for complex inputs. Remove this patch when all supported
Torch versions provide complex index translations (https://github.com/ai-dynamo/aitune/pull/395).
"""

from collections.abc import Callable

import torch

from aitune.torch.libs.exporting.patches.onnx.registry import (
    ONNXExportPatch,
    ONNXTranslation,
    register_onnx_export_patch,
)


def get_complex_index_translations() -> dict[Callable, ONNXTranslation]:
    """Return integer and boolean indexing overloads for complex inputs.

    Returns:
        Translations that retain the final real/imaginary axis during indexing.

    Raises:
        RuntimeError: ONNX Script has no real indexing overloads to reuse.
    """
    # Import the operators during setup so an unavailable translation affects only this patch.
    # ONNX Script 0.7.2 handles boolean indices in aten_index. Older releases register two overloads.
    from onnxscript.function_libs.torch_lib import ops, registration  # noqa: F401

    overloads = registration.default_registry["aten::index.Tensor"].overloads
    if not overloads:
        raise RuntimeError("ONNX Script has no real indexing translation for aten::index.Tensor.")
    translation = ONNXTranslation(tuple(overloads), is_complex=True)
    return {torch.ops.aten.index.Tensor: translation, torch.ops.aten._unsafe_index.Tensor: translation}


register_onnx_export_patch(
    ONNXExportPatch(
        name="complex_index",
        translations=get_complex_index_translations,
        skip_on_registration_error=True,
    )
)
