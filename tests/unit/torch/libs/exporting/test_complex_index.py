# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Dynamo ONNX export of the multi-axis rotary lookup used by Z-Image."""

from collections.abc import Callable, Sequence
from pathlib import Path

import onnxruntime as ort
import pytest
import torch
from onnxscript import opset18
from onnxscript.function_libs.torch_lib.ops import core
from onnxscript.function_libs.torch_lib.tensor_typing import INT64, TReal

import aitune.torch as ait
from aitune.torch.libs.exporting import ONNXExporter
from aitune.torch.libs.exporting.patches.onnx import registry
from aitune.torch.utils.tensor import format_tensor_name
from tests.toy_models.rotary import RotaryLookup
from tests.utilities.helpers import make_graph_spec


@pytest.mark.parametrize("use_real_pairs", [False, True], ids=["complex", "real-pairs"])
def test_dynamo_export_complex_lookup(tmp_path: Path, use_real_pairs: bool) -> None:
    """Compare exported rotations with eager complex multiplication on new coordinates.

    Args:
        tmp_path: Directory for the exported ONNX model.
        use_real_pairs: Use real pairs throughout lookup and rotation.
    """
    angles = torch.arange(12, dtype=torch.float32).reshape(3, 4) / 4
    tables = list(torch.polar(torch.ones_like(angles), angles).split([1, 1, 2], dim=1))
    reference = RotaryLookup(tables).eval()
    model = RotaryLookup([torch.view_as_real(table) for table in tables]).eval() if use_real_pairs else reference
    positions = torch.tensor([[0, 1, 2], [1, 0, 2], [2, 1, 0]])
    x = torch.linspace(-1, 1, 48).reshape(1, 3, 2, 8)
    sample = ((positions, x), {})
    graph_spec = make_graph_spec(model.forward, sample, reference(positions, x))
    path = ONNXExporter(tmp_path / "lookup.onnx", use_dynamo=True).export(model, sample, graph_spec)

    session = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    new_positions = torch.tensor([[2, 0, 1], [0, 1, 0], [2, 1, 2]])
    inputs = {
        format_tensor_name("positions", "input"): new_positions.numpy(),
        format_tensor_name("x", "input"): x.numpy(),
    }
    (actual,) = session.run(None, inputs)
    torch.testing.assert_close(torch.from_numpy(actual), reference(new_positions, x))


class IndexedTable(torch.nn.Module):
    """Index a table and expose complex results as real pairs for ONNX Runtime."""

    def __init__(self, dtype: torch.dtype, layout: str) -> None:
        """Build a deterministic table.

        Args:
            dtype: Real or complex table dtype.
            layout: Index placement, including separated broadcast indices.
        """
        super().__init__()
        values = torch.arange(64, dtype=torch.float64).reshape(4, 4, 4)
        table = torch.complex(values / 7, -values / 11) if dtype.is_complex else values
        self.register_buffer("table", table.to(dtype))
        self.layout = layout

    def forward(self, indices: torch.Tensor) -> torch.Tensor:
        """Gather table values while retaining both components of complex elements.

        Args:
            indices: Integer indices or a one-dimensional boolean mask.

        Returns:
            Indexed values, with a final component axis for complex tables.
        """
        if self.layout == "middle":
            result = self.table[:, indices]
        elif self.layout == "separated":
            result = self.table[indices[:, None], :, indices[None, :]]
        else:
            result = self.table[indices]
        return torch.view_as_real(result) if result.is_complex() else result


@pytest.mark.parametrize("dtype", [torch.complex64, torch.complex128, torch.float32])
@pytest.mark.parametrize("layout", ["rows", "middle", "separated", "mask"])
def test_dynamo_export_index_layouts(tmp_path: Path, dtype: torch.dtype, layout: str) -> None:
    """Compare indexing with eager on new indices, including negative values.

    Args:
        tmp_path: Directory for the ONNX artifact.
        dtype: Real or complex table dtype.
        layout: Index placement or boolean mask case.
    """
    model = IndexedTable(dtype, layout).eval()
    indices = torch.tensor([True, False, True, False]) if layout == "mask" else torch.tensor([0, 1])
    sample = ((indices,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(indices))
    path = ONNXExporter(tmp_path / "index.onnx", use_dynamo=True).export(model, sample, graph_spec)
    session = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    new_indices = torch.tensor([False, True, False, True]) if layout == "mask" else torch.tensor([-1, 2])
    (actual,) = session.run(None, {format_tensor_name("indices", "input"): new_indices.numpy()})
    torch.testing.assert_close(torch.from_numpy(actual), model(new_indices))


def _negate_index(self: TReal, indices: Sequence[INT64 | None]) -> TReal:
    """Translate complex indexing and negate both components to expose a user override.

    Args:
        self: Table in real/imaginary representation.
        indices: Integer indices and skipped axes.

    Returns:
        Negated selected values in real/imaginary representation.
    """
    return opset18.Neg(core.aten_index(self, indices))


@pytest.mark.parametrize("dtype", [torch.complex64, torch.float32])
@pytest.mark.parametrize("is_complex", [False, True], ids=["real-override", "complex-override"])
def test_user_translation_overrides_only_its_input_kind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dtype: torch.dtype, is_complex: bool
) -> None:
    """Replace one input kind while preserving the other kind's original translation.

    Args:
        tmp_path: Directory for the ONNX artifact.
        monkeypatch: Isolate the user patch from other tests.
        dtype: Input kind used to check the selected translation.
        is_complex: Input kind handled by the user override.
    """

    def translations() -> dict[Callable, Callable | ait.ONNXTranslation]:
        """Return an indexing override as an ordinary Python function.

        Returns:
            A complex-input record or a plain real-input callable.
        """
        return {
            torch.ops.aten.index.Tensor: ait.ONNXTranslation(_negate_index, is_complex=True)
            if is_complex
            else _negate_index
        }

    monkeypatch.setattr(registry, "_patches", dict(registry._patches))
    ait.register_onnx_export_patch(ait.ONNXExportPatch("negate-index", translations=translations))
    model = IndexedTable(dtype, "rows").eval()
    indices = torch.tensor([0, 1])
    sample = ((indices,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(indices))
    path = ONNXExporter(tmp_path / "override.onnx", use_dynamo=True).export(model, sample, graph_spec)
    session = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    new_indices = torch.tensor([2, 0])
    (actual,) = session.run(None, {format_tensor_name("indices", "input"): new_indices.numpy()})
    expected = model(new_indices)
    if dtype.is_complex == is_complex:
        expected = -expected
    torch.testing.assert_close(torch.from_numpy(actual), expected)
