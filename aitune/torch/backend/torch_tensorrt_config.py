# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compilation settings shared by the Torch-TensorRT backends."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

try:
    import torch_tensorrt
    from torch_tensorrt.dynamo import CompilationSettings
except (ImportError, RuntimeError, OSError):
    torch_tensorrt = None

    if not TYPE_CHECKING:

        @dataclass
        class CompilationSettings:
            """Fallback settings for configuring a backend when Torch-TensorRT is unavailable."""

            workspace_size: int = 0
            min_block_size: int = 5
            disable_tf32: bool = False
            require_full_compilation: bool = False
            truncate_double: bool = False
            use_distributed_mode_trace: bool = False


__all__ = ["CompilationSettings", "TorchTensorRTConfig", "torch_tensorrt"]


@dataclass
class TorchTensorRTConfig(CompilationSettings):
    """Torch-TensorRT settings with float64 engine inputs and weights cast to float32 by default."""

    truncate_double: bool = True
