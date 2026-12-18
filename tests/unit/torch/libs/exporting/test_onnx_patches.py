# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ONNX export patches."""

from collections.abc import Callable
from pathlib import Path

import onnx
import onnxruntime as ort
import pytest
import torch
from onnxscript import FLOAT, opset18

from aitune.exceptions import AITuneUserInputError
from aitune.torch.libs.exporting import ONNXExporter
from aitune.torch.libs.exporting.patches.onnx import (
    ONNXExportPatch,
    ONNXTranslation,
    register_dynamo_translations,
    register_legacy_symbolics,
    register_onnx_export_patch,
    registry,
)
from tests.utilities.helpers import make_graph_spec


class Negation(torch.nn.Module):
    """Use a real-input operator whose translation a user patch can replace."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Negate the input.

        Args:
            x: Values to negate.

        Returns:
            Negated input values.
        """
        return x.neg()


def _double(self: FLOAT) -> FLOAT:
    """Replace negation with doubling to make user translation precedence observable.

    Args:
        self: Input to the negation operator.

    Returns:
        Twice the input.
    """
    return opset18.Add(self, self)


@pytest.fixture(autouse=True)
def isolated_patches(monkeypatch):
    """Keep the patches that a test registers out of the other tests."""
    monkeypatch.setattr(registry, "_patches", dict(registry._patches))


def _neg_symbolic(g, x, normalized_shape, weight, eps):
    return g.op("Neg", x)


def _mark_model(model):
    model.doc_string = "patched"


def _export(tmp_path, model, use_dynamo):
    x = torch.randn(2, 16)
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))
    exporter = ONNXExporter(tmp_path / "model.onnx", use_dynamo=use_dynamo)
    return onnx.load(exporter.export(model, sample, graph_spec))


def test_registered_patch_replaces_the_built_in_translation_of_an_operator(tmp_path):
    register_onnx_export_patch(ONNXExportPatch("neg_rms_norm", symbolics={"aten::rms_norm": (_neg_symbolic, 15)}))

    model = _export(tmp_path, torch.nn.RMSNorm([16]).eval(), use_dynamo=False)

    assert [node.op_type for node in model.graph.node] == ["Neg"]


def test_dynamo_export_applies_a_registered_onnx_rewrite(tmp_path):
    register_onnx_export_patch(ONNXExportPatch("mark", onnx_rewrite=_mark_model))

    model = _export(tmp_path, torch.nn.Linear(16, 4).eval(), use_dynamo=True)

    assert model.doc_string == "patched"


@pytest.mark.parametrize("use_metadata", [False, True], ids=["callable", "metadata"])
def test_registered_dynamo_translation_changes_outputs(tmp_path: Path, use_metadata: bool) -> None:
    """Apply a user translation through the public patch API in either supported form.

    Args:
        tmp_path: Directory for the ONNX artifact.
        use_metadata: Wrap the callable in an explicit real-input translation record.
    """

    def translations() -> dict[Callable, Callable | ONNXTranslation]:
        """Return a replacement for negation.

        Returns:
            A translation whose output distinguishes it from Torch's built-in translation.
        """
        return {torch.ops.aten.neg.default: ONNXTranslation(_double) if use_metadata else _double}

    register_onnx_export_patch(ONNXExportPatch("double", translations=translations))
    model = Negation().eval()
    x = torch.linspace(-1, 1, 8)
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))
    exporter = ONNXExporter(tmp_path / "double.onnx", use_dynamo=True)
    session = ort.InferenceSession(str(exporter.export(model, sample, graph_spec)), providers=["CPUExecutionProvider"])
    (actual,) = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    torch.testing.assert_close(torch.from_numpy(actual), x * 2)


def test_export_removes_legacy_symbolics_afterwards(tmp_path):
    model = torch.nn.RMSNorm([16]).eval()
    x = torch.randn(2, 16)
    _export(tmp_path, model, use_dynamo=False)

    # Torch keeps an empty function group after unregistering, so the lookup can fail with ValueError.
    with pytest.raises((torch.onnx.errors.UnsupportedOperatorError, ValueError)):
        torch.onnx.export(model, (x,), (tmp_path / "unpatched.onnx").as_posix(), dynamo=False)


def test_registering_a_patch_name_twice_is_rejected():
    with pytest.raises(AITuneUserInputError, match="'rms_norm' is already registered"):
        register_onnx_export_patch(ONNXExportPatch("rms_norm"))


@pytest.mark.parametrize("is_complex", [False, True], ids=["real", "complex"])
def test_patches_that_translate_the_same_operator_are_rejected(is_complex: bool) -> None:
    """Reject conflicting user patches for either real or complex inputs.

    Args:
        is_complex: Input kind shared by both conflicting user patches.
    """

    def translations() -> dict[Callable, ONNXTranslation]:
        """Return conflicting translations for the same operator and input kind.

        Returns:
            A translation whose registration must conflict with the other user patch.
        """
        return {torch.ops.aten.neg.default: ONNXTranslation(_double, is_complex=is_complex)}

    for name in ("first", "second"):
        register_onnx_export_patch(
            ONNXExportPatch(name, symbolics={"aten::rms_norm": (_neg_symbolic, 18)}, translations=translations)
        )

    with pytest.raises(AITuneUserInputError, match="'first' and 'second' both"), register_legacy_symbolics():
        pass
    with pytest.raises(AITuneUserInputError, match="'first' and 'second' both"), register_dynamo_translations():
        pass
