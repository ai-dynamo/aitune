# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Profiling strategies respect logical batch bounds when executing real backends."""

from functools import partial

import pytest
import torch

from aitune.exceptions import AITuneUserInputError
from aitune.torch import (
    BatchDim,
    FirstWinsStrategy,
    LatencyBudgetStrategy,
    MaxThroughputStrategy,
    MinLatencyStrategy,
    OneBackendStrategy,
)
from aitune.torch.backend import TorchEagerBackend
from aitune.torch.task.profiling import (
    AllSamplesProfilingStopStrategy,
    ModelExecutionTimeMeasuringStrategy,
    NumStepsMeasuringStopStrategy,
    ProfilingConfig,
)
from tests.utilities.helpers import make_graph_spec, make_sample_store, update_input_spec

STRATEGY_FACTORIES = [
    pytest.param(MaxThroughputStrategy, id="max-throughput"),
    pytest.param(MinLatencyStrategy, id="min-latency"),
    pytest.param(partial(LatencyBudgetStrategy, latency_budget_ms=10_000), id="latency-budget"),
]


class BoundedProjection(torch.nn.Module):
    def __init__(self, min_rows, max_rows):
        super().__init__()
        self.projection = torch.nn.Linear(4, 4)
        self.min_rows = min_rows
        self.max_rows = max_rows

    def forward(self, x):
        if not self.min_rows <= x.shape[0] <= self.max_rows:
            raise ValueError(f"Input rows {x.shape[0]} outside {self.min_rows}..{self.max_rows}")
        return self.projection(x)


class BoundedPairProjection(torch.nn.Module):
    def forward(self, x, y):
        if not 4 <= x.shape[0] <= 8 or not 10 <= y.shape[0] <= 12:
            raise ValueError("Input batch does not fit both explicit ranges")
        return x + y.reshape(x.shape[0], 2, 4).sum(dim=1)


def make_bounded_pair_graph():
    model = BoundedPairProjection()
    sample = ((torch.randn(5, 4), torch.randn(10, 4)), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]), batch_size=5)
    update_input_spec(graph_spec, ((torch.randn(6, 4), torch.randn(12, 4)), {}), batch_size=6)
    graph_spec.dynamic_shapes = {
        "x": (BatchDim("x_batch", min=4, max=8), 4),
        "y": (BatchDim("y_batch", min=10, max=12), 4),
    }
    return model, sample, graph_spec


@pytest.mark.parametrize("strategy_factory", STRATEGY_FACTORIES)
@pytest.mark.parametrize("performance_mode", ["disabled", "diagnostic"])
@pytest.mark.parametrize(
    ("recorded_min", "recorded_max", "multiplier", "explicit_bounds", "candidates", "expected_sweep"),
    [
        (2, 3, 1, None, [1, 2, 4], [2]),
        (3, 5, 2, None, [1, 2, 4, 8], [4]),
        (3, 4, 2, (5, 10), [1, 2, 4, 8], [4]),
        (3, 5, 1, None, [1, 2, 8], [5]),
        (4, 4, 2, None, [1, 2, 4, 8], [1]),
    ],
    ids=["minimum-above-one", "scaled-axis", "explicit-physical-bounds", "no-candidate-in-range", "no-detected-axis"],
)
def test_profiling_executes_only_allowed_batch_sizes(
    strategy_factory,
    performance_mode,
    recorded_min,
    recorded_max,
    multiplier,
    explicit_bounds,
    candidates,
    expected_sweep,
    tmp_path,
):
    min_rows, max_rows = explicit_bounds or (recorded_min * multiplier, recorded_max * multiplier)
    model = BoundedProjection(min_rows, max_rows).eval()
    sample = ((torch.randn(recorded_min * multiplier, 4),), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]), batch_size=recorded_min)
    update_input_spec(graph_spec, ((torch.randn(recorded_max * multiplier, 4),), {}), batch_size=recorded_max)
    if explicit_bounds is not None:
        graph_spec.dynamic_shapes = {"x": (BatchDim("batch", min=min_rows, max=max_rows), 4)}
    samples = make_sample_store([sample], tmp_path)
    strategy = strategy_factory(
        backends=[TorchEagerBackend()],
        profiling_config=ProfilingConfig(
            batch_sizes=candidates,
            measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=2, warmup_samples=1),
            profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
        ),
    )
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    strategy.enable_performance_validation(performance_mode)

    backend = strategy.tune(model, "bounded-projection", graph_spec, samples, torch.device("cpu"), tmp_path)
    try:
        minimum = recorded_min if recorded_min != recorded_max else 1
        expected = [minimum] if isinstance(strategy, MinLatencyStrategy) else expected_sweep
        assert strategy.backend_results[-1]["selected_batch_size"] in expected
        if performance_mode == "diagnostic":
            assert strategy.perf_validation_results
        torch.testing.assert_close(backend.infer(*sample[0]), model(*sample[0]))
    finally:
        backend.deactivate()


@pytest.mark.parametrize("strategy_factory", STRATEGY_FACTORIES)
def test_profiling_intersects_scaled_input_ranges(strategy_factory, tmp_path):
    model, sample, graph_spec = make_bounded_pair_graph()
    strategy = strategy_factory(
        backends=[TorchEagerBackend()],
        profiling_config=ProfilingConfig(
            batch_sizes=[1, 2, 4, 8],
            measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=2, warmup_samples=1),
            profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
        ),
    )
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    strategy.enable_performance_validation("diagnostic")
    samples = make_sample_store([sample], tmp_path)

    backend = strategy.tune(model, "two-inputs", graph_spec, samples, torch.device("cpu"), tmp_path)
    try:
        expected = 5 if isinstance(strategy, MinLatencyStrategy) else 6
        assert strategy.backend_results[-1]["selected_batch_size"] == expected
        assert strategy.perf_validation_results
    finally:
        backend.deactivate()


@pytest.mark.parametrize("strategy_id", ["one-backend", "first-wins"])
def test_performance_validation_profiles_shared_logical_maximum(strategy_id, monkeypatch, tmp_path):
    model, sample, graph_spec = make_bounded_pair_graph()
    profiling_config = ProfilingConfig(
        batch_sizes=[1, 2, 4, 8],
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=2, warmup_samples=1),
        profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
    )
    eager = TorchEagerBackend()
    strategy = (
        OneBackendStrategy(eager, profiling_config=profiling_config)
        if strategy_id == "one-backend"
        else FirstWinsStrategy([eager], profiling_config=profiling_config)
    )
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    strategy.enable_performance_validation("diagnostic")
    measured = set()
    measure = ModelExecutionTimeMeasuringStrategy.do_measurement

    def record_measurement(self, batch_size, backend, inputs, **kwargs):
        args, _ = inputs
        measured.add((batch_size, args[0].shape[0], args[1].shape[0]))
        return measure(self, batch_size, backend, inputs, **kwargs)

    monkeypatch.setattr(ModelExecutionTimeMeasuringStrategy, "do_measurement", record_measurement)
    samples = make_sample_store([sample], tmp_path)
    backend = strategy.tune(model, "shared-validation", graph_spec, samples, torch.device("cpu"), tmp_path)
    try:
        assert measured == {(6, 6, 12)}
        assert strategy.perf_validation_results
        torch.testing.assert_close(backend.infer(*sample[0]), model(*sample[0]))
    finally:
        backend.deactivate()


@pytest.mark.parametrize(
    ("candidates", "explicit_max"),
    [([1, 2, 3, 4, 8], None), ([1, 2, 4, 8], None), ([1, 2, 4, 8], 12), ([8, 2, 4, 1], None)],
    ids=["minimum-filter", "logical-normalization", "search-beyond-explicit-maximum", "user-order"],
)
def test_batch_discovery_uses_user_candidates_in_logical_units(candidates, explicit_max, monkeypatch, tmp_path):
    model = BoundedProjection(6, 32).eval()
    sample = ((torch.randn(6, 4),), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]), batch_size=3)
    update_input_spec(graph_spec, ((torch.randn(10, 4),), {}), batch_size=5)
    if explicit_max is not None:
        graph_spec.dynamic_shapes = {"x": (BatchDim("batch", min=6, max=explicit_max), 4)}
    strategy = MaxThroughputStrategy(
        [TorchEagerBackend()],
        profiling_config=ProfilingConfig(
            batch_sizes=candidates,
            measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=2, warmup_samples=1),
            profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
        ),
    )
    strategy.enable_find_max_batch_size(True)
    strategy.enable_correctness_check(False)
    strategy.enable_performance_validation("diagnostic")
    measured = []
    measure = ModelExecutionTimeMeasuringStrategy.do_measurement

    def record_measurement(self, batch_size, backend, inputs, **kwargs):
        args, _ = inputs
        entry = (batch_size, args[0].shape[0])
        if not measured or measured[-1] != entry:
            measured.append(entry)
        return measure(self, batch_size, backend, inputs, **kwargs)

    monkeypatch.setattr(ModelExecutionTimeMeasuringStrategy, "do_measurement", record_measurement)
    samples = make_sample_store([sample], tmp_path)
    backend = strategy.tune(model, "discovered-batch", graph_spec, samples, torch.device("cpu"), tmp_path)
    try:
        expected = [(batch, batch * 2) for batch in candidates if batch >= 3]
        # Discovery preserves order and the upper search range; later comparison sweeps may use sorted subsets.
        assert measured[: len(expected)] == expected
        assert set(measured) == set(expected)
        assert strategy.perf_validation_results
    finally:
        backend.deactivate()


def test_batch_discovery_rejects_candidates_all_below_minimum(tmp_path):
    model = BoundedProjection(6, 32).eval()
    sample = ((torch.randn(6, 4),), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]), batch_size=3)
    update_input_spec(graph_spec, ((torch.randn(10, 4),), {}), batch_size=5)
    strategy = MaxThroughputStrategy([TorchEagerBackend()], profiling_config=ProfilingConfig(batch_sizes=[1, 2]))
    samples = make_sample_store([sample], tmp_path)

    with pytest.raises(AITuneUserInputError, match="minimum logical batch size 3"):
        strategy.tune(model, "no-discovery-candidate", graph_spec, samples, torch.device("cpu"), tmp_path)
