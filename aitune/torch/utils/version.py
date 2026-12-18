# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch release checks."""

import torch
from packaging.version import Version


def is_torch_version(major: int, minor: int) -> bool:
    """Check the installed PyTorch major and minor version.

    Args:
        major: Expected major version.
        minor: Expected minor version.

    Returns:
        Whether both components match, regardless of patch version or build suffix.
    """
    return Version(torch.__version__).release[:2] == (major, minor)
