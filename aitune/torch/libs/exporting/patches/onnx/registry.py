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
import onnxscript
import torch
from onnxscript.function_libs.torch_lib import registration as torchlib_registration

from aitune.exceptions import AITuneUserInputError

# Each built-in patch registers itself in its own module, which the package imports before any other patch.
_BUILTIN_PATCHES = ("rms_norm", "bf16_einsum", "complex_index")

_patches: dict[str, "ONNXExportPatch"] = {}

_Operator = TypeVar("_Operator")
_Translation = TypeVar("_Translation")


@dataclass(frozen=True)
class ONNXTranslation:
    """Describe a Dynamo translation that needs explicit dispatch metadata.

    Args:
        function: Translation function, or typed overloads tried in order.
        is_complex: Handle complex inputs represented as real tensors with a final component axis.
            Complex translations require a Torch operator overload as their mapping key.

    Examples:
        >>> import aitune.torch as ait
        >>> from onnxscript.function_libs.torch_lib.ops import core
        >>> translation = ait.ONNXTranslation(core.aten_index, is_complex=True)
        >>> translation.is_complex
        True
    """

    function: Callable | Sequence[Callable]
    is_complex: bool = False


@dataclass(frozen=True)
class ONNXExportPatch:
    """Fix the ONNX export of operators that Torch cannot export.

    Args:
        name: Unique name of the patch.
        symbolics: Legacy tracer translations by operator name, such as ``"aten::rms_norm"``, each with the
            lowest opset that it supports. The exporter registers them only while it exports.
        translations: Return Dynamo translations by Torch operator, such as
            ``torch.ops.aten._fused_rms_norm.default``. Values are real-input callables or
            ``ONNXTranslation`` records with explicit dispatch metadata. Return an empty mapping
            if the installed Torch does not need them.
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
    translations: Callable[[], Mapping[Callable, Callable | ONNXTranslation]] | None = None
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


@contextlib.contextmanager
def register_dynamo_translations() -> Generator[dict[Callable, Callable | Sequence[Callable]], None, None]:
    """Resolve registered patches and prepare the two Torch dispatch paths internally.

    A user patch replaces a built-in translation for the same operator and input kind. Real and complex
    translations coexist because Torch dispatches them separately. Conflicts between user patches fail
    before either registration path changes state.

    Yields:
        Real-input translations for Torch's custom translation table, while complex translations
        are registered in ONNX Script.
    """
    entries = []
    for patch in _patches.values():
        if patch.translations is None:
            continue
        normalized = {}
        for operator, translation in patch.translations().items():
            if not isinstance(translation, ONNXTranslation):
                translation = ONNXTranslation(translation)
            normalized[operator, translation.is_complex] = translation.function
        entries.append((patch.name, normalized))

    translations = _merge_by_operator(entries)
    real = {operator: function for (operator, is_complex), function in translations.items() if not is_complex}
    complex_inputs = {operator: function for (operator, is_complex), function in translations.items() if is_complex}
    with _register_complex_translations(complex_inputs):
        yield real


def rewrite_onnx_model(model: ir.Model) -> None:
    """Rewrite the ONNX model that Dynamo exports with each patch's ``onnx_rewrite``, in order."""
    for patch in _patches.values():
        if patch.onnx_rewrite is not None:
            patch.onnx_rewrite(model)


@contextlib.contextmanager
def _register_complex_translations(
    translations: Mapping[Callable, Callable | Sequence[Callable]],
) -> Generator[None, None, None]:
    """Register complex functions without modifying ONNX Script's original registry entries.

    Torch's custom translation table always sets ``is_complex=False``. ONNX Script's registry
    preserves the flag. Replace that registry only during export and restore it even on failure,
    so later exports outside AITune retain their original behavior.

    Args:
        translations: Functions or typed overloads by Torch operator overload.

    Yields:
        Control while the temporary complex translations are registered.

    Raises:
        AITuneUserInputError: A complex translation key is not a Torch operator overload.
    """
    if not translations:
        yield
        return

    original = torchlib_registration.default_registry
    scoped = _copy_torchlib_registry(original)

    for operator, functions in translations.items():
        if not isinstance(operator, torch._ops.OpOverload):
            raise AITuneUserInputError(
                f"Complex ONNX translation key {operator!r} is not a Torch operator overload. "
                "Use a key such as torch.ops.aten.index.Tensor."
            )
        name = operator.name()
        if name in scoped:
            scoped[name].complex = []
        functions = (functions,) if callable(functions) else functions
        for function in functions:
            if isinstance(function, (onnxscript.OnnxFunction, onnxscript.values.TracedOnnxFunction)):
                scoped.register(function, name, complex=True)
            else:
                torchlib_registration.torch_op(name, registry=scoped, trace_only=True, complex=True)(function)

    with contextlib.ExitStack() as registrations:
        registrations.callback(setattr, torchlib_registration, "default_registry", original)
        torchlib_registration.default_registry = scoped
        yield


def _copy_torchlib_registry(source: torchlib_registration.Registry) -> torchlib_registration.Registry:
    """Copy registration lists while sharing their unchanged ONNX Script functions.

    Args:
        source: Registry whose real, private, and complex functions must be preserved.

    Returns:
        Independent registry entries that can be changed without affecting the source.
    """
    result = torchlib_registration.Registry()
    for name, overloads in source.items():
        for function in overloads.overloads:
            result.register(function, name)
        for function in overloads.privates:
            result.register(function, name, private=True)
        for function in overloads.complex:
            result.register(function, name, complex=True)
    return result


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
