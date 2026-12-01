# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Patch ONNX export for operators that Torch cannot export.

A patch has a name, which backend configurations use to add it. It can translate operators for the legacy
tracer, translate operators for the Dynamo exporter, and rewrite the ONNX model that Dynamo exports.
``ONNXExporter`` applies the built-in patches and the patches that the caller names.
"""

import contextlib
from collections.abc import Callable, Generator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TypeVar

import onnx_ir as ir
import torch

from aitune.exceptions import AITuneUserInputError
from aitune.torch.libs.exporting.patches.onnx.einsum import lower_bf16_einsum_permutations
from aitune.torch.libs.exporting.patches.onnx.rms_norm import (
    RMS_NORM_SYMBOLIC_OPSET,
    rms_norm_symbolic,
    rms_norm_translations,
)

_BUILTIN_PATCHES = ("rms_norm", "bf16_einsum")

_patches: dict[str, "ONNXExportPatch"] = {}

_Operator = TypeVar("_Operator")
_Translation = TypeVar("_Translation")


@dataclass(frozen=True)
class ONNXExportPatch:
    """Fix the ONNX export of operators that Torch cannot export.

    Args:
        name: Name that backend configurations use to add the patch.
        symbolics: Legacy tracer translations by operator name, such as ``"aten::rms_norm"``, each with the
            lowest opset that it supports. The exporter registers them only while it exports.
        translations: Return Dynamo translations by Torch operator, such as
            ``torch.ops.aten._fused_rms_norm.default``. Return an empty dict if the installed Torch does not
            need them.
        model_pass: Rewrite the ONNX model that Dynamo exports, before the exporter saves it.
    """

    name: str
    symbolics: Mapping[str, tuple[Callable, int]] = field(default_factory=dict)
    translations: Callable[[], dict[Callable, Callable]] | None = None
    model_pass: Callable[[ir.Model], None] | None = None


def register_onnx_export_patch(patch: ONNXExportPatch) -> None:
    """Register a patch so that backend configurations can add it by name."""
    if patch.name in _patches:
        raise AITuneUserInputError(f"An ONNX export patch named {patch.name!r} is already registered.")
    _patches[patch.name] = patch


def resolve_onnx_export_patches(names: Sequence[str]) -> list[ONNXExportPatch]:
    """Return the built-in patches, followed by the named patches."""
    unknown = [name for name in names if name not in _patches]
    if unknown:
        raise AITuneUserInputError(
            f"Unknown ONNX export patches: {unknown}. Register them with register_onnx_export_patch() first. "
            f"Registered patches: {sorted(_patches)}."
        )
    return [_patches[name] for name in dict.fromkeys([*_BUILTIN_PATCHES, *names])]


@contextlib.contextmanager
def legacy_symbolics(patches: Sequence[ONNXExportPatch]) -> Generator[None, None, None]:
    """Register the patches' legacy tracer translations for the duration of the block."""
    symbolics = _merge_by_operator([(patch.name, patch.symbolics) for patch in patches])
    with contextlib.ExitStack() as registrations:
        for operator, (symbolic, opset) in symbolics.items():
            torch.onnx.register_custom_op_symbolic(operator, symbolic, opset)
            registrations.callback(torch.onnx.unregister_custom_op_symbolic, operator, opset)
        yield


def dynamo_translations(patches: Sequence[ONNXExportPatch]) -> dict[Callable, Callable]:
    """Return the patches' Dynamo translations as one ``custom_translation_table``."""
    return _merge_by_operator([
        (patch.name, patch.translations()) for patch in patches if patch.translations is not None
    ])


def apply_model_passes(patches: Sequence[ONNXExportPatch], model: ir.Model) -> None:
    """Rewrite the model that Dynamo exports with each patch's model pass, in order."""
    for patch in patches:
        if patch.model_pass is not None:
            patch.model_pass(model)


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
                    f"ONNX export patches {owner!r} and {name!r} both translate {operator}. Add only one of them."
                )
            owners[operator] = name
            merged[operator] = translation
    return merged


register_onnx_export_patch(
    ONNXExportPatch(
        name="rms_norm",
        symbolics={"aten::rms_norm": (rms_norm_symbolic, RMS_NORM_SYMBOLIC_OPSET)},
        translations=rms_norm_translations,
    )
)
register_onnx_export_patch(ONNXExportPatch(name="bf16_einsum", model_pass=lower_bf16_einsum_permutations))
