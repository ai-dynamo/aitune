# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numeric outputs shared by eager recording and candidate validation."""

from collections.abc import Iterator, Sequence

import numpy as np
import torch


def numeric_outputs(output: object, path: str = "output") -> Iterator[tuple[str, torch.Tensor | int | float]]:
    """Visit the same numeric leaves when recording and checking a nested output.

    Args:
        output: Module return value or one of its children.
        path: Location relative to the module return value.

    Yields:
        Each output path and its tensor or scalar value.
    """
    if isinstance(output, torch.Tensor | int | float):
        yield path, output
    elif isinstance(output, np.ndarray):
        yield path, torch.from_numpy(output)
    elif isinstance(output, dict):
        for key, value in output.items():
            yield from numeric_outputs(value, f"{path}[{key!r}]")
    elif isinstance(output, Sequence) and not isinstance(output, str):
        for index, value in enumerate(output):
            yield from numeric_outputs(value, f"{path}[{index}]")
