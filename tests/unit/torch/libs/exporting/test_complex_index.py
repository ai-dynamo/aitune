# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check Dynamo ONNX export of the multi-axis rotary lookup used by Z-Image."""

from pathlib import Path

import onnxruntime as ort
import pytest
import torch

from aitune.torch.libs.exporting import ONNXExporter
from aitune.torch.utils.tensor import format_tensor_name
from tests.utilities.helpers import make_graph_spec


class RotaryLookup(torch.nn.Module):
    """Apply a rotation to adjacent feature pairs using three position coordinates."""

    def __init__(self, tables: list[torch.Tensor]) -> None:
        """Keep the tables as tensor attributes so Torch lifts them as constants.

        Args:
            tables: Per-axis complex frequencies or their real and imaginary pairs.
        """
        super().__init__()
        self.tables = tables

    def forward(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """Rotate one sequence, broadcasting the frequencies across attention heads.

        Args:
            positions: Integer coordinates of shape (tokens, 3).
            x: Query or key of shape (1, tokens, heads, features).

        Returns:
            Rotated query or key with the original shape and dtype.
        """
        rows = [table[positions[:, axis]] for axis, table in enumerate(self.tables)]
        pairs = x.float().unflatten(-1, (-1, 2))
        if self.tables[0].is_complex():
            freqs = torch.cat(rows, dim=-1)[None, :, None, :]
            rotated = torch.view_as_complex(pairs) * freqs
            return torch.view_as_real(rotated).flatten(-2).to(x.dtype)

        # Concatenate frequencies while keeping the final cosine/sine axis intact.
        freqs = torch.cat(rows, dim=-2)[None, :, None, :, :]
        cos, sin = freqs.unbind(-1)
        real, imag = pairs.unbind(-1)
        result = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
        return result.flatten(-2).to(x.dtype)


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
