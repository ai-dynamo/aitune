# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inductor candidates shared by the synthetic and OLMoE generation benchmarks."""

import aitune.torch as ait
from aitune.torch.backend import TorchInductorAotBackend, TorchInductorJitBackend
from aitune.torch.task.profiling import ProfilingConfig

PROMPT_LENGTH = 128
WARMUP = 3
REPEATS = 10


def inductor_strategy(choice: str) -> ait.MaxThroughputStrategy:
    """Profile both Inductor candidates or force one while retaining its timing.

    Args:
        choice: Inductor build mode or automatic selection.

    Returns:
        A separate throughput strategy per graph, constrained to batch size one.
    """
    candidates = {"aot": TorchInductorAotBackend, "jit": TorchInductorJitBackend}
    modes = ("aot", "jit") if choice == "auto" else (choice,)
    strategy = ait.MaxThroughputStrategy(
        [candidates[mode]() for mode in modes], profiling_config=ProfilingConfig(batch_sizes=[1])
    )
    strategy.enable_find_max_batch_size(False)
    strategy.enable_performance_validation(choice == "auto")
    return strategy
