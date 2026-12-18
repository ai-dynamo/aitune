# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Patch ONNX export for operators that Torch cannot export.

A patch can translate operators for the legacy tracer, translate operators for the Dynamo exporter, and rewrite
the ONNX model that Dynamo exports. Each export prepares patches independently and runs successful patches'
model rewrites in registration order.
"""

import contextlib
import logging
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field

import onnx_ir as ir
import torch
from onnxscript import OnnxFunction
from onnxscript.function_libs.torch_lib import registration as torchlib_registration
from onnxscript.values import TracedOnnxFunction

from aitune.exceptions import AITuneUserInputError

logger = logging.getLogger(__name__)

# Each built-in patch registers itself in its own module, which the package imports before any other patch.
_BUILTIN_PATCHES = ("rms_norm", "bf16_einsum", "complex_index")

_patches: dict[str, "ONNXExportPatch"] = {}


@dataclass(frozen=True)
class ONNXTranslation:
    """Describe a Dynamo translation that needs explicit dispatch metadata.

    Args:
        function: Translation function. Complex translations may also supply the installed ONNX
            Script version's typed overloads.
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
        skip_on_registration_error: If True, log a warning and skip the patch for this export when
            preparing its translations or registering them fails. Duplicate registrations, errors
            during conversion and errors in model rewrites always propagate.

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
    skip_on_registration_error: bool = False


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
    """Register legacy symbolics, rolling back a failed patch before trying the next one.

    Yields:
        Control while the successful registrations are active.
    """
    owners: dict[object, str] = {}
    for patch in _patches.values():
        _check_conflicts(patch, patch.symbolics, owners)

    # Try overrides first so a failed optional override leaves the built-in operator available.
    registered: set[str] = set()
    with contextlib.ExitStack() as registrations:
        for patch in reversed(_patches.values()):
            if not patch.symbolics:
                continue
            try:
                registrations.enter_context(_register_legacy_patch(patch, registered))
            except Exception as error:
                if not patch.skip_on_registration_error:
                    raise
                _warn_skipped_patch(patch, error)
                continue
            registered.update(patch.symbolics)
        yield


@contextlib.contextmanager
def register_dynamo_translations() -> Generator[
    tuple[dict[Callable, Callable], list[Callable[[ir.Model], None]]], None, None
]:
    """Resolve registered patches and prepare the two Torch dispatch paths internally.

    A user patch replaces a built-in translation for the same operator and input kind. Real and complex
    translations coexist because Torch dispatches them separately. Only successful patches contribute
    translations and model rewrites.

    Yields:
        Torch's real-input translation table and the active rewrites in registration order.
    """
    owners: dict[object, str] = {}
    table: dict[Callable, Callable] = {}
    rewrites = []
    with contextlib.ExitStack() as registrations:
        for patch in _patches.values():
            try:
                real, complex_inputs = _prepare_translations(patch)
                if complex_inputs:
                    registrations.enter_context(_register_complex_translations(complex_inputs))
            except Exception as error:
                if not patch.skip_on_registration_error:
                    raise
                _warn_skipped_patch(patch, error)
                continue

            _check_conflicts(patch, ((operator, False) for operator in real), owners)
            _check_conflicts(patch, ((operator, True) for operator in complex_inputs), owners)
            table.update(real)
            if patch.onnx_rewrite is not None:
                rewrites.append(patch.onnx_rewrite)
        yield table, rewrites


def _check_conflicts(patch: ONNXExportPatch, operators: Iterable[object], owners: dict[object, str]) -> None:
    """Reject duplicate user translations even when a patch is optional.

    Args:
        patch: Patch supplying the translations.
        operators: Legacy names or Dynamo operators paired with their input kind.
        owners: User patch names by operator, updated for later conflict checks.

    Raises:
        AITuneUserInputError: Two user patches translate the same operator and input kind.
    """
    if patch.name in _BUILTIN_PATCHES:
        return
    for operator in operators:
        if operator in owners:
            raise AITuneUserInputError(
                f"ONNX export patches {owners[operator]!r} and {patch.name!r} both translate {operator}. "
                "Register only one of them."
            )
        owners[operator] = patch.name


@contextlib.contextmanager
def _register_legacy_patch(patch: ONNXExportPatch, registered: set[str]) -> Generator[None, None, None]:
    """Undo all symbolics from one patch if any of them fails to register.

    Args:
        patch: Patch supplying the legacy translations.
        registered: Operators already handled by an override.

    Yields:
        Control while this patch's symbolics are registered.
    """
    with contextlib.ExitStack() as pending:
        for operator, (symbolic, opset) in patch.symbolics.items():
            if operator in registered:
                continue
            torch.onnx.register_custom_op_symbolic(operator, symbolic, opset)
            pending.callback(torch.onnx.unregister_custom_op_symbolic, operator, opset)
        yield


def _warn_skipped_patch(patch: ONNXExportPatch, error: Exception) -> None:
    """Identify the optional patch and the cause of the registration failure.

    Args:
        patch: Patch skipped for this export.
        error: Exception raised during setup.
    """
    logger.warning("Skipping ONNX export patch %r because registration failed: %s", patch.name, error)


def _prepare_translations(
    patch: ONNXExportPatch,
) -> tuple[dict[Callable, Callable], dict[Callable, Callable | Sequence[Callable]]]:
    """Prepare both input kinds without publishing a partial translation table.

    Args:
        patch: Patch to resolve for this export.

    Returns:
        Real and complex translations keyed by Torch operator.

    Raises:
        AITuneUserInputError: A real translation is not a single callable.
    """
    real = {}
    complex_inputs = {}
    if patch.translations is None:
        return real, complex_inputs
    for operator, translation in patch.translations().items():
        if isinstance(translation, ONNXTranslation) and translation.is_complex:
            complex_inputs[operator] = translation.function
            continue
        function = translation.function if isinstance(translation, ONNXTranslation) else translation
        # Recent Torch versions reject sequences in the real-input custom translation table.
        if not callable(function):
            raise AITuneUserInputError(f"Provide a single callable for the real ONNX translation of {operator}.")
        real[operator] = function
    return real, complex_inputs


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
            if isinstance(function, (OnnxFunction, TracedOnnxFunction)):
                scoped.register(function, name, complex=True)
            else:
                torchlib_registration.torch_op(name, registry=scoped, trace_only=True, complex=True)(function)

    torchlib_registration.default_registry = scoped
    try:
        yield
    finally:
        torchlib_registration.default_registry = original


def _copy_torchlib_registry(source: torchlib_registration.Registry) -> torchlib_registration.Registry:
    """Copy the real and complex overloads that Torch reads during ONNX export.

    Args:
        source: Registry whose exported functions must be preserved.

    Returns:
        Independent registry entries that can be changed without affecting the source.
    """
    result = torchlib_registration.Registry()
    for name, overloads in source.items():
        for function in overloads.overloads:
            result.register(function, name)
        for function in overloads.complex:
            result.register(function, name, complex=True)
    return result
