# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small rotary lookup shared by exporter and backend workflow tests."""

import torch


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
