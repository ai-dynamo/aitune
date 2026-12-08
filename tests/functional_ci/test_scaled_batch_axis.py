# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune a child whose input has twice as many rows as the pipeline batch."""

from collections.abc import Callable
from functools import partial
from pathlib import Path

import pytest
import torch
from torch import nn

import aitune.torch as ait
from aitune.torch.artifact import bounded_tensor_specs
from aitune.torch.backend import TorchEagerBackend
from aitune.torch.dynamic_shapes import DynamicShapes
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState, PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.task.profiling import AllSamplesProfilingStopStrategy, ProfilingConfig
from aitune.torch.task.profiling.measuring_stop_strategy import NumStepsMeasuringStopStrategy
from aitune.torch.task.profiling.measuring_strategy import ModelExecutionTimeMeasuringStrategy
from aitune.torch.tune_strategy.performance_validation import PerformanceValidationMode
from tests.functional_ci.backends import BackendCase, with_backends
from tests.functional_ci.lifecycle import assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import IN_FEATURES, OUT_FEATURES, make_input, make_mlp
from tests.functional_ci.test_jit import JitMLP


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


@pytest.fixture
def measured_rows(monkeypatch: pytest.MonkeyPatch) -> set[tuple[int, int]]:
    rows: set[tuple[int, int]] = set()
    measure = ModelExecutionTimeMeasuringStrategy.do_measurement

    def record_measurement(self, batch_size, model, sample, **kwargs):
        args, _ = sample
        rows.add((batch_size, args[0].shape[0]))
        return measure(self, batch_size, model, sample, **kwargs)

    monkeypatch.setattr(ModelExecutionTimeMeasuringStrategy, "do_measurement", record_measurement)
    return rows


@pytest.mark.matrix("aot_tuning.models.scaled-batch-axis", "modes.aot-save-load")
@with_backends("base")
def test_tune_child_with_doubled_batch_axis(case: BackendCase, device: torch.device, tmp_path: Path):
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

    checkpoint = tmp_path / "scaled-batch-axis.ait"
    ait.save(child, checkpoint)
    child.deactivate()
    restored = ait.load(make_mlp(device, seed=1), checkpoint)
    assert isinstance(restored, ait.Module)
    try:
        assert selected_backend(restored, type(backend)).key() == backend.key()
        restored_module = restored.module
        assert isinstance(restored_module, TunedModule)
        (restored_metadata,) = restored_module.backends
        (restored_input,) = restored_metadata.tensor_specs
        assert restored_input.get_batch_axis_multipliers() == {0: 2}
        assert (restored_input.min_shape[0], restored_input.max_shape[0]) == (4, 6)
        assert_matches_eager(
            DoubledBatchPipeline(restored).eval(), reference, device, case.tolerance, batch_sizes=(2, 3), seeds=(5, 7)
        )
    finally:
        restored.deactivate()


@pytest.mark.matrix("aot_tuning.models.scaled-batch-axis-with-explicit-bounds")
@pytest.mark.parametrize("explicit_doubled", [False, True], ids=["inferred-doubled", "explicit-doubled"])
@with_backends("base")
def test_tune_child_with_inferred_and_explicit_batch_bounds(
    case: BackendCase, explicit_doubled: bool, device: torch.device
):
    backend = case.factory()
    dynamic_shapes: DynamicShapes = {
        "conditioning": (ait.BatchDim("conditioning_batch", min=1, opt=3, max=8), IN_FEATURES)
    }
    if explicit_doubled:
        # Physical bounds 5..9 give logical bounds ceil(5/2)..floor(9/2), namely 3..4.
        dynamic_shapes["doubled"] = (ait.BatchDim("doubled_batch", min=5, opt=6, max=9), IN_FEATURES)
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
    output_bounds = bounded_tensor_specs(graph_spec, "output")
    assert [(spec.min_shape, spec.max_shape) for spec in output_bounds] == [
        ((6, OUT_FEATURES), (8, OUT_FEATURES)),
        ((3, OUT_FEATURES), (4, OUT_FEATURES)),
    ]
    assert selected_backend(child, type(backend)).key() == backend.key()
    assert_matches_eager(pipeline, reference, device, case.tolerance, batch_sizes=(3, 4), seeds=(5, 7))


@pytest.mark.matrix("aot_tuning.models.scaled-batch-profiling")
@pytest.mark.parametrize(
    ("recorded_batches", "profile_batches", "expected_rows"),
    [
        ([1, 3], [1, 3, 4], {(1, 2), (3, 6)}),
        ([2, 3], [1, 2, 4], {(2, 4)}),
        ([3, 5], [1, 2, 8], {(5, 10)}),
    ],
    ids=["minimum-one", "minimum-above-one", "no-candidate-in-range"],
)
@with_backends("base")
def test_profile_child_with_doubled_batch_axis(
    case: BackendCase,
    recorded_batches,
    profile_batches,
    expected_rows,
    device: torch.device,
    measured_rows: set[tuple[int, int]],
):
    backend = case.factory()
    strategy = ait.MaxThroughputStrategy(
        [backend],
        profiling_config=ProfilingConfig(
            batch_sizes=profile_batches,
            measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=3, warmup_samples=1),
            profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
        ),
    )
    strategy.enable_performance_validation(PerformanceValidationMode.DIAGNOSTIC).enable_find_max_batch_size(False)
    child = ait.Module(make_mlp(device), "profiled-projection", strategy=strategy)
    pipeline = DoubledBatchPipeline(child).eval()
    reference = DoubledBatchPipeline(make_mlp(device)).eval()

    # Observe the actual backend inputs, including the eager baseline, rather than only the selected winner.
    ait.tune(
        pipeline,
        list(make_input(device, batch_size=max(recorded_batches)).unbind(0)),
        batch_sizes=recorded_batches,
        max_num_batches_per_batch_size=1,
        device=device,
        ignore_failing_modules=False,
    )

    assert measured_rows == expected_rows
    assert strategy.perf_validation_results
    assert selected_backend(child, type(backend)).key() == backend.key()
    assert_matches_eager(pipeline, reference, device, case.tolerance, batch_sizes=recorded_batches, seeds=(5, 7))


@pytest.mark.matrix("strategies.find-max-batch-size/aot-tune", "aot_tuning.models.scaled-batch-discovery")
@with_backends("base")
def test_discovery_skips_lower_batches_and_explores_above_recorded_maximum(
    case: BackendCase, device: torch.device, measured_rows: set[tuple[int, int]]
):
    backend = case.factory()
    strategy = ait.MaxThroughputStrategy(
        [backend],
        profiling_config=ProfilingConfig(
            batch_sizes=[1, 2, 4, 8],
            measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=3, warmup_samples=1),
            profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
        ),
    )
    strategy.enable_performance_validation(PerformanceValidationMode.DIAGNOSTIC).enable_find_max_batch_size(True)
    child = ait.Module(make_mlp(device), "discovered-projection", strategy=strategy)
    pipeline = DoubledBatchPipeline(child).eval()
    reference = DoubledBatchPipeline(make_mlp(device)).eval()
    try:
        ait.tune(
            pipeline,
            list(make_input(device, batch_size=5).unbind(0)),
            batch_sizes=[3, 5],
            max_num_batches_per_batch_size=1,
            device=device,
            ignore_failing_modules=False,
        )
        assert measured_rows == {(4, 8), (8, 16)}
        assert strategy.perf_validation_results
        assert selected_backend(child, type(backend)).key() == backend.key()
        (graph_spec,) = child.graph_specs
        shared_range = graph_spec.batch_size_range()
        assert shared_range is not None
        minimum, maximum = shared_range
        assert minimum == 3
        assert maximum >= 5
        (tensor_spec,) = graph_spec.input_spec.tensor_specs
        assert tensor_spec.max_shape[0] == maximum * 2
        assert_matches_eager(
            pipeline, reference, device, case.tolerance, batch_sizes=sorted({3, 5, maximum}), seeds=(5, 7)
        )
    finally:
        child.deactivate()


@pytest.mark.matrix("strategies.{strategy_id}/aot-tune", "aot_tuning.models.scaled-batch-performance-validation")
@pytest.mark.parametrize("strategy_id", ["one-backend", "first-wins"])
@with_backends("base")
def test_performance_validation_uses_shared_scaled_batch_range(
    case: BackendCase, strategy_id: str, device: torch.device, measured_rows: set[tuple[int, int]]
):
    backend = case.factory()
    profiling_config = ProfilingConfig(
        batch_sizes=[1, 2, 4, 8],
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=3, warmup_samples=1),
        profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
    )
    strategy = (
        ait.OneBackendStrategy(backend, profiling_config=profiling_config)
        if strategy_id == "one-backend"
        else ait.FirstWinsStrategy([backend], profiling_config=profiling_config)
    )
    strategy.enable_performance_validation(PerformanceValidationMode.DIAGNOSTIC)
    strategy.enable_find_max_batch_size(False)
    child = ait.Module(
        MixedBatchProjection(device).eval(),
        "validated-mixed-projection",
        strategy=strategy,
        dynamic_shapes={
            "doubled": (ait.BatchDim("doubled_batch", min=5, opt=6, max=9), IN_FEATURES),
            "conditioning": (ait.BatchDim("conditioning_batch", min=1, opt=3, max=8), IN_FEATURES),
        },
    )
    pipeline = partial(_run_mixed_batch_pipeline, child)
    reference = partial(_run_mixed_batch_pipeline, MixedBatchProjection(device).eval())
    try:
        ait.tune(
            pipeline,
            list(make_input(device, batch_size=4).unbind(0)),
            batch_sizes=[3, 4],
            max_num_batches_per_batch_size=1,
            device=device,
            ignore_failing_modules=False,
        )
        assert measured_rows == {(4, 8)}
        assert strategy.perf_validation_results
        assert selected_backend(child, type(backend)).key() == backend.key()
        assert_matches_eager(pipeline, reference, device, case.tolerance, batch_sizes=(3, 4), seeds=(5, 7))
    finally:
        child.deactivate()


@pytest.mark.matrix("jit_tuning.models.scaled-batch-axis")
@with_backends("base")
def test_jit_profiles_recorded_sample_without_logical_batch_metadata(
    case: BackendCase, device: torch.device, monkeypatch: pytest.MonkeyPatch
):
    measurements: list[tuple[object, int, int]] = []
    measure = ModelExecutionTimeMeasuringStrategy.do_measurement

    def record_measurement(self, batch_size, model, sample, **kwargs):
        events = measure(self, batch_size, model, sample, **kwargs)
        args, _ = sample
        measurements.append((model.__self__, batch_size, args[0].shape[0]))
        return events

    monkeypatch.setattr(ModelExecutionTimeMeasuringStrategy, "do_measurement", record_measurement)
    backend = case.factory()
    strategy = ait.MaxThroughputStrategy(
        [backend],
        profiling_config=ProfilingConfig(
            batch_sizes=[1, 2, 4, 8],
            measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=3, warmup_samples=1),
            profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
        ),
    )
    strategy.enable_performance_validation(PerformanceValidationMode.DIAGNOSTIC).enable_find_max_batch_size(False)
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 2
    jit_config.batch_axis_required = False
    jit_config.strategy = strategy
    reference = DoubledBatchPipeline(make_mlp(device)).eval()
    with prepare_for_jit_tuning():
        child = JitMLP(make_mlp(device))
    pipeline = DoubledBatchPipeline(child).eval()

    with torch.no_grad():
        pipeline(make_input(device, batch_size=2))
        pipeline(make_input(device, batch_size=3))

    (head,) = PatchedModule.heads
    assert head._state == ModuleState.TUNED
    tuned = head._wrapper
    assert isinstance(tuned, TunedModule)
    (selected,) = tuned.backends.values()
    try:
        assert type(selected) is type(backend)
        assert selected.key() == backend.key()
        (metadata,) = tuned.backends
        (tensor_spec,) = metadata.tensor_specs
        # Live JIT calls have no AOT batch-size context. The varying axis is not a known logical batch axis.
        assert tensor_spec.get_batch_axis_multipliers() == {}
        assert (tensor_spec.min_shape[0], tensor_spec.max_shape[0]) == (4, 6)
        assert {(batch, rows) for _, batch, rows in measurements} == {(1, 4)}
        # JIT clones the configured strategy, so check the backends that actually ran measurements.
        assert any(measured_backend is selected for measured_backend, _, _ in measurements)
        assert any(
            isinstance(measured_backend, TorchEagerBackend) and measured_backend is not selected
            for measured_backend, _, _ in measurements
        )
        assert_matches_eager(pipeline, reference, device, case.tolerance, batch_sizes=(2, 3), seeds=(5, 7))
    finally:
        selected.deactivate()


def _run_mixed_batch_pipeline(
    projection: Callable[..., tuple[torch.Tensor, torch.Tensor]], value: torch.Tensor
) -> torch.Tensor:
    doubled, conditioning = projection(torch.cat((value, -value), dim=0), value * 0.5)
    positive, negative = doubled.chunk(2, dim=0)
    return positive - negative + conditioning
