# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for PyTorch release checks."""

import pytest
import torch

from aitune.torch.utils.version import is_torch_version


@pytest.mark.parametrize(
    "installed,expected",
    [("2.9.0", True), ("2.9.1+cu130", True), ("2.9.0.dev20250901", True), ("2.10.0", False), ("3.9.0", False)],
)
def test_is_torch_version(monkeypatch, installed, expected):
    monkeypatch.setattr(torch, "__version__", installed)
    assert is_torch_version(2, 9) is expected
