# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ONNX export patches."""

from collections.abc import Callable

import onnx
import pytest
import torch

from aitune.exceptions import AITuneUserInputError
from aitune.torch.libs.exporting import ONNXExporter
from aitune.torch.libs.exporting.patches.onnx import (
    ONNXExportPatch,
    merge_dynamo_translations,
    register_legacy_symbolics,
    register_onnx_export_patch,
    registry,
)
from tests.utilities.helpers import make_graph_spec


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


def test_patches_that_translate_the_same_operator_are_rejected():
    def translations() -> dict[Callable, Callable]:
        return {torch.ops.aten.neg.default: _neg_symbolic}

    for name in ("first", "second"):
        register_onnx_export_patch(
            ONNXExportPatch(name, symbolics={"aten::rms_norm": (_neg_symbolic, 18)}, translations=translations)
        )

    with pytest.raises(AITuneUserInputError, match="'first' and 'second' both"), register_legacy_symbolics():
        pass
    with pytest.raises(AITuneUserInputError, match="'first' and 'second' both"):
        merge_dynamo_translations()
