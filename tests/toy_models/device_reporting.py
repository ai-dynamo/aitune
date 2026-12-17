# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model and wrapper shared by device reporting tests."""

from unittest.mock import Mock

import torch

from aitune.torch.module.wrapper_module import Module, ModuleState
from aitune.torch.tune_strategy.tune_strategy import DummyTuneStrategy

EXECUTION_DEVICE = torch.device("cuda:1")


class DeviceReportingModel(torch.nn.Module):
    """Keep the first parameter in a nested encoder and a second one in the decoder."""

    def __init__(self):
        """Create two independently tunable children."""
        super().__init__()
        self.encoder = torch.nn.Sequential(torch.nn.Linear(2, 2))
        self.decoder = torch.nn.Linear(2, 2)


def wrap_child(parent: torch.nn.Module, name: str, tuned: bool = True) -> Module:
    """Simulate a child running on the execution device without requiring CUDA.

    Args:
        parent: Model containing the child.
        name: Attribute identifying the child to wrap.
        tuned: Whether the wrapper should report a tuned backend.

    Returns:
        The installed wrapper so the caller can offload its parameters.
    """
    wrapper = Module(getattr(parent, name), name, strategy=DummyTuneStrategy())
    setattr(parent, name, wrapper)
    if tuned:
        wrapper._self_state = ModuleState.TUNED
        wrapper._self_wrapper = Mock(device=EXECUTION_DEVICE)
    return wrapper
