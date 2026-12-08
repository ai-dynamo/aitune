# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Patch ONNX export for operators that Torch cannot export.

A patch can translate operators for the legacy tracer, translate operators for the Dynamo exporter, and rewrite
the ONNX model that Dynamo exports. ``ONNXExporter`` applies every registered patch, in the order of registration.
"""

import contextlib
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

import onnx_ir as ir
import torch

from aitune.exceptions import AITuneUserInputError

# Each built-in patch registers itself in its own module, which the package imports before any other patch.
_BUILTIN_PATCHES = ("rms_norm", "bf16_einsum")

_patches: dict[str, "ONNXExportPatch"] = {}

_Operator = TypeVar("_Operator")
_Translation = TypeVar("_Translation")


@dataclass(frozen=True)
class ONNXExportPatch:
    """Fix the ONNX export of operators that Torch cannot export.

    Args:
        name: Unique name of the patch.
        symbolics: Legacy tracer translations by operator name, such as ``"aten::rms_norm"``, each with the
            lowest opset that it supports. The exporter registers them only while it exports.
        translations: Return Dynamo translations by Torch operator, such as
            ``torch.ops.aten._fused_rms_norm.default``. Return an empty dict if the installed Torch does not
            need them.
        onnx_rewrite: Rewrite the ONNX model that Dynamo exports, before the exporter saves it.

    Examples:
        >>> import aitune.torch as ait
        >>> def neg_symbolic(g, x):
        ...     return g.op("Neg", x)
        >>> patch = ait.ONNXExportPatch(name="my_op", symbolics={"mylib::my_op": (neg_symbolic, 18)})
        >>> patch.name
        'my_op'
    """

    name: str
    symbolics: Mapping[str, tuple[Callable, int]] = field(default_factory=dict)
    translations: Callable[[], dict[Callable, Callable]] | None = None
    onnx_rewrite: Callable[[ir.Model], None] | None = None


def register_onnx_export_patch(patch: ONNXExportPatch) -> None:
    """Register a patch, which every later ONNX export applies.

    Examples:
        >>> import aitune.torch as ait
        >>> def neg_symbolic(g, x):
        ...     return g.op("Neg", x)
        >>> ait.register_onnx_export_patch(
        ...     ait.ONNXExportPatch(name="neg_example", symbolics={"example::neg": (neg_symbolic, 18)})
        ... )
    """
    if patch.name in _patches:
        raise AITuneUserInputError(
            f"An ONNX export patch named {patch.name!r} is already registered. Register your patch under another name."
        )
    _patches[patch.name] = patch


@contextlib.contextmanager
def register_legacy_symbolics() -> Generator[None, None, None]:
    """Register the patches' legacy tracer translations for the duration of the block."""
    symbolics = _merge_by_operator([(patch.name, patch.symbolics) for patch in _patches.values()])
    with contextlib.ExitStack() as registrations:
        for operator, (symbolic, opset) in symbolics.items():
            torch.onnx.register_custom_op_symbolic(operator, symbolic, opset)
            registrations.callback(torch.onnx.unregister_custom_op_symbolic, operator, opset)
        yield


def merge_dynamo_translations() -> dict[Callable, Callable]:
    """Return the patches' Dynamo translations as one ``custom_translation_table``."""
    return _merge_by_operator([
        (patch.name, patch.translations()) for patch in _patches.values() if patch.translations is not None
    ])


def rewrite_onnx_model(model: ir.Model) -> None:
    """Rewrite the ONNX model that Dynamo exports with each patch's ``onnx_rewrite``, in order."""
    for patch in _patches.values():
        if patch.onnx_rewrite is not None:
            patch.onnx_rewrite(model)


def _merge_by_operator(
    entries: Sequence[tuple[str, Mapping[_Operator, _Translation]]],
) -> dict[_Operator, _Translation]:
    """Merge translations from each named patch, in order.

    A patch replaces a built-in patch's translation of the same operator, so users can replace a built-in fix.
    Two other patches must not translate the same operator.
    """
    merged: dict[_Operator, _Translation] = {}
    owners: dict[_Operator, str] = {}
    for name, translations in entries:
        for operator, translation in translations.items():
            owner = owners.get(operator)
            if owner is not None and owner not in _BUILTIN_PATCHES:
                raise AITuneUserInputError(
                    f"ONNX export patches {owner!r} and {name!r} both translate {operator}. Register only one of them."
                )
            owners[operator] = name
            merged[operator] = translation
    return merged
