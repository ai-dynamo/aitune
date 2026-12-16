# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Profiling configuration."""

from collections.abc import Sequence
from dataclasses import dataclass

from aitune.exceptions import AITuneUserInputError
from aitune.torch.task.profiling.measuring_stop_strategy import MeasuringStopStrategy, NumStepsMeasuringStopStrategy
from aitune.torch.task.profiling.measuring_strategy import MeasuringStrategy, ModelExecutionTimeMeasuringStrategy
from aitune.torch.task.profiling.profiling_stop_strategy import (
    ProfilingStopStrategy,
    ThroughputSaturatedProfilingStopStrategy,
)


@dataclass(init=False)
class ProfilingConfig:
    """Configuration for profiling.

    Each scan copies the profiling stop policy, and each boundary measurement
    copies the measurement stop policy. Their counters and windows are isolated;
    the measuring_strategy instance itself is reused.

    Attributes:
        batch_sizes: List of batch sizes to profile.
        batching: Whether profiling should batch samples together.
        measuring_strategy: Strategy to measure the model.
        measurement_stop_strategy: Strategy to stop collecting measurements.
        profiling_stop_strategy: Strategy to stop profiling.
    """

    batch_sizes: list[int]
    batching: bool
    measuring_strategy: MeasuringStrategy
    measurement_stop_strategy: MeasuringStopStrategy
    profiling_stop_strategy: ProfilingStopStrategy

    def __init__(
        self,
        batch_sizes: Sequence[int],
        batching: bool = True,
        measuring_strategy: MeasuringStrategy | None = None,
        measurement_stop_strategy: MeasuringStopStrategy | None = None,
        profiling_stop_strategy: ProfilingStopStrategy | None = None,
    ):
        """Store batch sizes for repeated profiling passes and resolve default strategies.

        Args:
            batch_sizes: Finite sequence of candidate batch sizes.
            batching: Whether to batch samples together during profiling.
            measuring_strategy: Measurement strategy, or None to use the default.
            measurement_stop_strategy: Measurement stop policy, or None to use the default.
            profiling_stop_strategy: Profiling stop policy, or None to use the default.

        Raises:
            AITuneUserInputError: If batch_sizes is not a sequence.
            ValueError: If batch_sizes is empty.
        """
        if not isinstance(batch_sizes, Sequence):
            raise AITuneUserInputError("batch_sizes must be a finite sequence, such as a list, tuple, or range.")
        self.batch_sizes = list(batch_sizes)
        if not self.batch_sizes:
            raise ValueError("batch_sizes must be provided")
        self.batching = batching
        self.measuring_strategy = (
            measuring_strategy if measuring_strategy is not None else ModelExecutionTimeMeasuringStrategy()
        )
        self.measurement_stop_strategy = (
            measurement_stop_strategy if measurement_stop_strategy is not None else NumStepsMeasuringStopStrategy()
        )
        self.profiling_stop_strategy = (
            profiling_stop_strategy
            if profiling_stop_strategy is not None
            else ThroughputSaturatedProfilingStopStrategy()
        )
