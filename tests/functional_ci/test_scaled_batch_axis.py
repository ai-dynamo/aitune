# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune a child whose input has twice as many rows as the pipeline batch."""

from collections.abc import Callable
from functools import partial

import pytest
import torch
from torch import nn

import aitune.torch as ait
from aitune.torch.dynamic_shapes import DynamicShapes
from aitune.torch.task.profiling import AllSamplesProfilingStopStrategy, ProfilingConfig
from aitune.torch.task.profiling.measuring_stop_strategy import NumStepsMeasuringStopStrategy
from aitune.torch.task.profiling.measuring_strategy import ModelExecutionTimeMeasuringStrategy
from aitune.torch.tune_strategy.performance_validation import PerformanceValidationMode
from tests.functional_ci.backends import BackendCase, with_backends
from tests.functional_ci.lifecycle import assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import IN_FEATURES, make_input, make_mlp


class DoubledBatchPipeline(nn.Module):
    def __init__(self, projection: nn.Module | ait.Module):
        super().__init__()
        self.projection = projection

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Process two distinct inputs in one child call, then combine the paired results.
        positive, negative = self.projection(torch.cat((value, -value), dim=0)).chunk(2, dim=0)
        return positive - negative


class MixedBatchProjection(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.projection = make_mlp(device)

    def forward(self, doubled: torch.Tensor, conditioning: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Keep the axes independent in the child. The pipeline combines the corresponding rows.
        return self.projection(doubled), self.projection(conditioning)


@pytest.mark.matrix("aot_tuning.models.scaled-batch-axis")
@with_backends("base")
def test_tune_child_with_doubled_batch_axis(case: BackendCase, device: torch.device):
    backend = case.factory()
    child = ait.Module(make_mlp(device), "projection", strategy=pinned_strategy(backend))
    pipeline = DoubledBatchPipeline(child).eval()
    reference = DoubledBatchPipeline(make_mlp(device)).eval()

    # The child sees 4 and 6 rows. Treating the minimum of 4 rows as a logical batch
    # during export would produce an 8-row example outside the recorded range.
    ait.tune(
        pipeline,
        list(make_input(device, batch_size=6).unbind(0)),
        batch_sizes=[2, 3],
        device=device,
        ignore_failing_modules=False,
    )

    (graph_spec,) = child.graph_specs
    (input_spec,) = graph_spec.input_spec.tensor_specs
    assert input_spec.get_batch_axis_multipliers() == {0: 2}
    assert (input_spec.min_shape[0], input_spec.max_shape[0]) == (4, 6)
    assert selected_backend(child, type(backend)).key() == backend.key()
    assert_matches_eager(pipeline, reference, device, case.tolerance, batch_sizes=(2, 3), seeds=(5, 7))


@pytest.mark.matrix("aot_tuning.models.scaled-batch-axis-with-explicit-bounds")
@with_backends("base")
def test_tune_child_with_inferred_and_explicit_batch_bounds(case: BackendCase, device: torch.device):
    backend = case.factory()
    dynamic_shapes: DynamicShapes = {
        "conditioning": (ait.BatchDim("conditioning_batch", min=1, opt=3, max=8), IN_FEATURES)
    }
    child = ait.Module(
        MixedBatchProjection(device).eval(),
        "mixed-batch-projection",
        strategy=pinned_strategy(backend),
        dynamic_shapes=dynamic_shapes,
    )
    pipeline = partial(_run_mixed_batch_pipeline, child)
    reference = partial(_run_mixed_batch_pipeline, MixedBatchProjection(device).eval())

    # Both samples satisfy the explicit bounds. Taking the smallest logical minimum
    # and avoiding batch-one specialization yields batch 2, outside the inferred 3–4 range.
    ait.tune(
        pipeline,
        list(make_input(device, batch_size=4).unbind(0)),
        batch_sizes=[3, 4],
        max_num_batches_per_batch_size=1,
        device=device,
        ignore_failing_modules=False,
    )

    (graph_spec,) = child.graph_specs
    doubled, conditioning = graph_spec.input_spec.tensor_specs
    assert doubled.get_batch_axis_multipliers() == {0: 2}
    assert (doubled.min_shape[0], doubled.max_shape[0]) == (6, 8)
    assert conditioning.get_batch_axis_multipliers() == {0: 1}
    assert (conditioning.min_shape[0], conditioning.max_shape[0]) == (3, 4)
    assert graph_spec.dynamic_shapes == dynamic_shapes
    assert selected_backend(child, type(backend)).key() == backend.key()
    assert_matches_eager(pipeline, reference, device, case.tolerance, batch_sizes=(3, 4), seeds=(5, 7))


@pytest.mark.matrix("aot_tuning.models.scaled-batch-profiling")
@with_backends("base")
def test_profile_child_with_doubled_batch_axis(
    case: BackendCase, device: torch.device, monkeypatch: pytest.MonkeyPatch
):
    backend = case.factory()
    strategy = ait.MaxThroughputStrategy(
        [backend],
        profiling_config=ProfilingConfig(
            batch_sizes=[1, 3, 4],
            measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=3, warmup_samples=1),
            profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
        ),
    )
    strategy.enable_performance_validation(PerformanceValidationMode.DIAGNOSTIC).enable_find_max_batch_size(False)
    child = ait.Module(make_mlp(device), "profiled-projection", strategy=strategy)
    pipeline = DoubledBatchPipeline(child).eval()
    reference = DoubledBatchPipeline(make_mlp(device)).eval()

    measured_rows: set[tuple[int, int]] = set()
    measure = ModelExecutionTimeMeasuringStrategy.do_measurement

    def record_measurement(self, batch_size, model, sample, **kwargs):
        args, _ = sample
        measured_rows.add((batch_size, args[0].shape[0]))
        return measure(self, batch_size, model, sample, **kwargs)

    monkeypatch.setattr(ModelExecutionTimeMeasuringStrategy, "do_measurement", record_measurement)
    # Recording batch 1 keeps the export example within bounds even with the old preparation code.
    # The old profiling cap still admits batch 4 and passes 8 rows to backend inference.
    ait.tune(
        pipeline,
        list(make_input(device, batch_size=3).unbind(0)),
        batch_sizes=[1, 3],
        max_num_batches_per_batch_size=1,
        device=device,
        ignore_failing_modules=False,
    )

    assert measured_rows == {(1, 2), (3, 6)}
    assert strategy.perf_validation_results
    assert selected_backend(child, type(backend)).key() == backend.key()
    assert_matches_eager(pipeline, reference, device, case.tolerance, batch_sizes=(1, 3), seeds=(5, 7))


def _run_mixed_batch_pipeline(
    projection: Callable[..., tuple[torch.Tensor, torch.Tensor]], value: torch.Tensor
) -> torch.Tensor:
    doubled, conditioning = projection(torch.cat((value, -value), dim=0), value * 0.5)
    positive, negative = doubled.chunk(2, dim=0)
    return positive - negative + conditioning
