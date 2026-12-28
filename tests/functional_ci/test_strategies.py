# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Strategy selection, fallback, performance validation, max-batch discovery, and dry-run."""

import time
from collections.abc import Callable
from functools import partial

import pytest
import torch

import aitune.torch as ait
from aitune.torch.backend import (
    Backend,
    TensorRTBackend,
    TorchEagerBackend,
    TorchInductorAotBackend,
    TorchInductorJitBackend,
)
from aitune.torch.backend.backend import BackendState
from aitune.torch.distributed import DistributedOutcome
from aitune.torch.dynamic_shapes import DynamicShapes
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState as JITModuleState
from aitune.torch.jit.patched_module import PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module.wrapper_module import ModuleState
from aitune.torch.task.profiling import AllSamplesProfilingStopStrategy, NumStepsMeasuringStopStrategy, ProfilingConfig
from aitune.torch.task.profiling.measuring_strategy import ModelExecutionTimeMeasuringStrategy
from aitune.torch.task.profiling.metrics import BoundaryLatencies
from aitune.torch.tune_strategy.max_throughput_strategy import MaxThroughputProfilingResult
from aitune.torch.tune_strategy.performance_validation import PerformanceValidationMode
from aitune.torch.tune_strategy.profiling_tune_strategy import ProfilingTuneStrategy
from tests.functional_ci.backends import (
    BACKENDS,
    TORCH_TENSORRT_2_11,
    TORCH_TENSORRT_SYMINT_REASON,
    BackendCase,
    with_backends,
)
from tests.functional_ci.known_failures import (
    TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL,
    TORCH_TENSORRT_UNBOUNDED_RANGE_PROFILING_XFAIL,
)
from tests.functional_ci.lifecycle import TENSORRT_FP32, assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import (
    IN_FEATURES,
    DoubledBatchPipeline,
    MixedBatchProjection,
    make_input,
    make_mlp,
    run_mixed_batch_pipeline,
)
from tests.functional_ci.test_jit import JitMLP
from tests.toy_backends import BuildFailsBackend

TORCH_TENSORRT_SYMINT_PROFILING_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_11,
    reason=TORCH_TENSORRT_SYMINT_REASON,
    raises=pytest.RaisesExc(AssertionError, match=r"^assert \[\]"),
    strict=True,
)
TORCH_TENSORRT_PROFILING_XFAILS = (
    TORCH_TENSORRT_SYMINT_PROFILING_XFAIL,
    TORCH_TENSORRT_UNBOUNDED_RANGE_PROFILING_XFAIL,
)


class SlowInductorAotBackend(TorchInductorAotBackend):
    """Real Inductor AOT build, which offloads the module to the CPU, with slow inference so that eager wins."""

    _build_mode = TorchInductorAotBackend._build_mode
    _execution_modes = TorchInductorAotBackend._execution_modes

    def _infer(self, *args, **kwargs):
        time.sleep(0.01)
        return super()._infer(*args, **kwargs)


class MinimumBatchMLP(torch.nn.Module):
    """Reject requests below the supported batch size, including during profiling."""

    def __init__(self, device: torch.device, min_batch_size: int, multiplier: int):
        super().__init__()
        self.projection = make_mlp(device)
        self.min_batch_size = min_batch_size * multiplier
        self.max_batch_size = 5 * multiplier

    def forward(self, x):
        if not self.min_batch_size <= x.shape[0] <= self.max_batch_size:
            raise ValueError(f"Batch {x.shape[0]} outside {self.min_batch_size}..{self.max_batch_size}")
        return self.projection(x)


PROFILING_STRATEGIES: dict[str, Callable[[list[Backend]], ProfilingTuneStrategy]] = {
    "max-throughput": ait.MaxThroughputStrategy,
    "min-latency": ait.MinLatencyStrategy,
    "latency-budget": lambda backends: ait.LatencyBudgetStrategy(latency_budget_ms=10_000, backends=backends),
}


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


def _tune(strategy, device: torch.device, dry_run: bool = False, batch_sizes: tuple[int, ...] = (2,)) -> ait.Module:
    """Tune the toy MLP on `batch_sizes` with `strategy`; one batch size means static shapes."""
    tuned = ait.Module(make_mlp(device), "mlp", strategy=strategy)
    ait.tune(tuned, list(make_input(device).unbind(0)), batch_sizes=list(batch_sizes), device=device, dry_run=dry_run)
    return tuned


@pytest.mark.matrix("strategies.first-wins/aot-tune", "strategies.first-wins/selection-checked")
def test_first_wins_falls_back_after_build_failure(device: torch.device):
    """A backend that fails to build is skipped and the next candidate is selected."""
    strategy = ait.FirstWinsStrategy([BuildFailsBackend(RuntimeError), TorchInductorAotBackend()])
    strategy.enable_performance_validation(False).enable_find_max_batch_size(False)
    tuned = _tune(strategy, device)
    selected_backend(tuned, TorchInductorAotBackend)
    assert_matches_eager(tuned, make_mlp(device), device, TENSORRT_FP32)


@pytest.mark.matrix("strategies.{strategy_id}/aot-tune", "strategies.validation-diagnostic/aot-tune")
@pytest.mark.parametrize("strategy_id", PROFILING_STRATEGIES)
def test_profiling_strategy_diagnostic(strategy_id: str, device: torch.device):
    """Profiling strategies pick one of the candidates and record the eager comparison in diagnostic mode."""
    strategy = PROFILING_STRATEGIES[strategy_id]([
        TorchEagerBackend(),
        TorchInductorAotBackend(),
        BACKENDS["tensorrt"].factory(),
    ])
    strategy.enable_performance_validation(PerformanceValidationMode.DIAGNOSTIC).enable_find_max_batch_size(False)
    tuned = _tune(strategy, device)
    assert type(selected_backend(tuned)) in {TorchEagerBackend, TorchInductorAotBackend, TensorRTBackend}
    assert strategy.perf_validation_results
    assert_matches_eager(tuned, make_mlp(device), device, TENSORRT_FP32)


@pytest.mark.matrix("strategies.{strategy_id}/aot-tune", "aot_tuning.models.minimum-batch-{bounds}")
@pytest.mark.parametrize("strategy_id", PROFILING_STRATEGIES)
@pytest.mark.parametrize("bounds", ["recorded", "explicit"])
@pytest.mark.parametrize("multiplier", [1, 2], ids=["ordinary-batch", "doubled-batch"])
@with_backends("base")
def test_profiling_respects_minimum_batch_size(
    case: BackendCase, strategy_id: str, bounds: str, multiplier: int, device: torch.device
):
    min_batch_size = 2 if bounds == "explicit" else 3
    backend = case.factory()
    strategy = PROFILING_STRATEGIES[strategy_id]([backend])
    strategy.profiling_config = ProfilingConfig(
        batch_sizes=[1, 2, 4, 8],
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=2, warmup_samples=1),
        profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
    )
    strategy.enable_find_max_batch_size(False)
    strategy.enable_performance_validation(PerformanceValidationMode.DIAGNOSTIC)
    shapes: DynamicShapes | None = (
        {"x": (ait.BatchDim("batch", min=2 * multiplier, max=5 * multiplier), IN_FEATURES)}
        if bounds == "explicit"
        else None
    )
    tuned = ait.Module(
        MinimumBatchMLP(device, min_batch_size, multiplier).eval(),
        "minimum-batch-mlp",
        strategy=strategy,
        dynamic_shapes=shapes,
    )
    reference = MinimumBatchMLP(device, min_batch_size, multiplier).eval()

    def pipeline(value):
        return tuned(value.repeat_interleave(multiplier, dim=0))[::multiplier]

    def reference_pipeline(value):
        return reference(value.repeat_interleave(multiplier, dim=0))[::multiplier]

    try:
        ait.tune(
            pipeline,
            list(make_input(device, batch_size=5).unbind(0)),
            batch_sizes=[3, 5],
            device=device,
            ignore_failing_modules=False,
        )
        assert selected_backend(tuned, type(backend)).key() == backend.key()
        # A failed eager baseline must not silently turn this into candidate-only profiling.
        assert strategy.perf_validation_results
        if strategy_id == "min-latency":
            assert strategy.backend_results is not None
            assert strategy.backend_results[-1]["selected_batch_size"] == min_batch_size
        assert_matches_eager(
            pipeline,
            reference_pipeline,
            device,
            case.tolerance,
            batch_sizes=(min_batch_size, 5),
        )
    finally:
        tuned.deactivate()


@pytest.mark.matrix("strategies.find-max-batch-size/aot-tune", "strategies.find-max-batch-size/selection-checked")
def test_find_max_batch_size(device: torch.device):
    """Max-batch discovery extends the dynamic TensorRT range beyond the recorded batch sizes."""
    strategy = ait.OneBackendStrategy(BACKENDS["tensorrt"].factory()).enable_performance_validation(False)
    tuned = _tune(strategy, device, batch_sizes=(1, 2))
    (graph_spec,) = tuned.graph_specs
    shared_range = graph_spec.batch_size_range()
    assert shared_range is not None
    _, max_batch_size = shared_range
    assert max_batch_size > 2
    assert_matches_eager(tuned, make_mlp(device), device, TENSORRT_FP32, batch_sizes=(max_batch_size,))


@pytest.mark.matrix("strategies.dry-run/aot-tune")
def test_dry_run_keeps_eager(device: torch.device):
    """A dry run checks the strategy without building or activating a backend."""
    tuned = _tune(pinned_strategy(TorchInductorAotBackend()), device, dry_run=True)
    assert tuned.state != ModuleState.TUNED
    assert_matches_eager(tuned, make_mlp(device), device, TENSORRT_FP32)


@pytest.mark.matrix("strategies.eager-after-offload/aot-tune", "strategies.eager-after-offload/selection-checked")
@pytest.mark.parametrize(
    ("backends", "mode"),
    [
        pytest.param(
            lambda: [TorchEagerBackend(), SlowInductorAotBackend()],
            PerformanceValidationMode.DISABLED,
            id="eager-candidate-wins",
        ),
        pytest.param(lambda: [SlowInductorAotBackend()], PerformanceValidationMode.ENABLED, id="eager-baseline-wins"),
    ],
)
def test_eager_selected_after_inductor_aot_offload(backends, mode, device: torch.device):
    """Eager wins after the Inductor AOT build offloaded the module, as a candidate or as the validation baseline."""
    strategy = ait.MaxThroughputStrategy(backends())
    strategy.enable_performance_validation(mode).enable_find_max_batch_size(False)
    tuned = _tune(strategy, device)
    assert selected_backend(tuned, TorchEagerBackend).state == BackendState.ACTIVE
    assert next(tuned.parameters()).device == device
    assert_matches_eager(tuned, make_mlp(device), device, BACKENDS["torch-eager"].tolerance)


@pytest.mark.matrix("strategies.max-throughput/{workflow}-tune")
@pytest.mark.parametrize("workflow", ["aot", "jit"])
@torch.no_grad()
def test_automatic_selection_filters_oversized_graphs(workflow, device: torch.device, mocker):
    """Simulate room for two copies, then replay all three graphs with real Inductor runners."""

    def signatures(value):
        return value, value[:, None], value[:, None, None]

    reference = make_mlp(device)
    weight_bytes = sum(p.numel() * p.element_size() for p in reference.parameters())
    mocker.patch("aitune.torch.tune_strategy.resolver.coordinator").collect_results.return_value = (
        DistributedOutcome((None,)),
        [(3, (weight_bytes, 2 * weight_bytes))],
    )
    measured = []

    def measure(self, backend, *args, **kwargs):
        measured.append(type(backend))
        # Ensure JIT beats the eager baseline independently of CI timing noise.
        latency = 1.0 if isinstance(backend, TorchInductorJitBackend) else 2.0
        return MaxThroughputProfilingResult(
            selected_batch_size=2, boundary_latencies=BoundaryLatencies(latency, latency)
        )

    mocker.patch.object(ait.MaxThroughputStrategy, "_measure", measure)
    strategy = ait.resolve_strategy().enable_find_max_batch_size(False)
    value = make_input(device)
    if workflow == "aot":
        model = ait.Module(JitMLP(make_mlp(device)), "encoder", strategy=strategy)

        def pipeline(batch):
            return tuple(model(x) for x in signatures(batch))

        ait.tune(pipeline, list(value.unbind()), batch_sizes=[2], device=device, ignore_failing_modules=False)
        tuned = model.module
    else:
        jit_config.mode = JITMode.TUNE_EAGER
        jit_config.strategy = strategy
        jit_config.device = device
        jit_config.min_samples = 3
        jit_config.batch_axis_required = False
        with prepare_for_jit_tuning():
            model = JitMLP(make_mlp(device))
        for x in signatures(value):
            model(x)
        (head,) = PatchedModule.heads
        tuned = head._wrapper

    assert isinstance(tuned, TunedModule)
    assert [type(backend) for backend in tuned.backends.values()] == [TorchInductorJitBackend] * 3
    assert set(measured) == {TorchEagerBackend, TorchInductorJitBackend}
    try:
        for x in reversed(signatures(make_input(device, seed=7))):
            BACKENDS["inductor-jit"].tolerance.assert_close(model(x), reference(x))
    finally:
        tuned.deactivate()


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
@with_backends("base", marks={"torch-tensorrt-jit": TORCH_TENSORRT_PROFILING_XFAILS})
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
@with_backends("base", marks={"torch-tensorrt-jit": TORCH_TENSORRT_PROFILING_XFAILS})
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
    pipeline = partial(run_mixed_batch_pipeline, child)
    reference = partial(run_mixed_batch_pipeline, MixedBatchProjection(device).eval())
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
@with_backends("base", marks={"torch-tensorrt-jit": TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL})
def test_jit_profiles_shape_boundaries_without_logical_batch_metadata(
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
    assert head._state == JITModuleState.TUNED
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
        # JIT clones the strategy. Check both shapes on the selected backend and the eager baseline.
        expected_measurements = {(1, 4), (1, 6)}
        candidate_measurements = {
            (batch, rows) for measured_backend, batch, rows in measurements if measured_backend is selected
        }
        eager_measurements = {
            (batch, rows)
            for measured_backend, batch, rows in measurements
            if isinstance(measured_backend, TorchEagerBackend) and measured_backend is not selected
        }
        assert candidate_measurements == expected_measurements
        assert eager_measurements == expected_measurements
        assert_matches_eager(pipeline, reference, device, case.tolerance, batch_sizes=(2, 3), seeds=(5, 7))
    finally:
        selected.deactivate()
