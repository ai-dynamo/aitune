# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import logging
import os
import socket
import sys
from datetime import timedelta
from functools import partial
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from aitune.torch.backend import Backend
from aitune.torch.backend.torch_eager import TorchEagerBackend
from aitune.torch.distributed import DistributedOutcome, coordinator
from aitune.torch.task.find_max_batch_size import find_max_throughput_for_backend
from aitune.torch.task.profiling import NumStepsMeasuringStopStrategy, ProfilingConfig, ProfilingResultEvent
from aitune.torch.task.profiling.measuring_strategy import MeasuringStrategy
from aitune.torch.task.profiling.metrics import BoundaryLatencies
from aitune.torch.task.profiling.profiling import ProfilingStatus, profile, profile_backend
from aitune.torch.task.profiling.profiling_stop_strategy import (
    AllSamplesProfilingStopStrategy,
    ThroughputSaturatedProfilingStopStrategy,
)
from aitune.torch.tune_strategy.latency_budget_strategy import LatencyBudgetProfilingResult, LatencyBudgetStrategy
from aitune.torch.tune_strategy.max_throughput_strategy import MaxThroughputProfilingResult, MaxThroughputStrategy
from aitune.torch.tune_strategy.min_latency_strategy import MinLatencyProfilingResult, MinLatencyStrategy
from aitune.torch.utils.shape_samples import shape_boundary_samples
from tests.toy_backends import SleepBackend
from tests.utilities.helpers import make_graph_spec, make_sample_store, update_input_spec


class ShapeTimings(MeasuringStrategy):
    def __init__(self, latencies, warmup=False):
        self.latencies = latencies
        self.warmup = warmup
        self.calls = {}
        self.order = []

    def do_measurement(self, batch_size, model, sample, **kwargs):
        args, call_kwargs = sample
        model(*args, **call_kwargs)
        width = args[0].shape[1]
        assert args[0].shape[0] == batch_size
        key = (batch_size, width)
        self.calls[key] = self.calls.get(key, 0) + 1
        if not self.order or self.order[-1] != key:
            self.order.append(key)
        latency = self.latencies[batch_size][width // 4 - 1]
        if latency is None:
            raise RuntimeError("Cannot measure this shape")
        if self.warmup and self.calls[key] == 1:
            latency = 1000
        return [ProfilingResultEvent(0, "model", "backend", batch_size, "inference", execution_time=latency * 1e6)]


def setup_profile(tmp_path, latencies, *, static=False, stop=None, warmup=False, recorded_max_batch_size=4):
    model = torch.nn.Identity()
    first = ((torch.ones(1, 4),), {})
    graph = make_graph_spec(model.forward, first, batch_size=1)
    width = 4 if static else 8
    update_input_spec(graph, ((torch.ones(1, width),), {}), batch_size=1)
    update_input_spec(graph, ((torch.ones(recorded_max_batch_size, width),), {}), batch_size=recorded_max_batch_size)
    timings = ShapeTimings(latencies, warmup=warmup)
    config = ProfilingConfig(
        batch_sizes=list(latencies),
        measuring_strategy=timings,
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=1, warmup_samples=1),
        profiling_stop_strategy=stop or AllSamplesProfilingStopStrategy(),
    )
    backend = Mock(spec=Backend)
    backend.describe.return_value = "backend"
    backend.key.return_value = "backend"
    return backend, graph, make_sample_store([first], tmp_path), config, timings


def test_both_shapes_are_measured_within_each_batch_and_warmups_are_separate(tmp_path):
    backend, graph, samples, config, timings = setup_profile(tmp_path, {1: (2, 8), 2: (4, 18)}, warmup=True)
    status = profile_backend(
        backend,
        "model",
        graph,
        samples,
        config,
        sample_preparer=partial(shape_boundary_samples, graph_spec=graph, preserve_batch_axes=config.batching),
    )

    assert status.status is ProfilingStatus.Status.SUCCESS
    assert timings.order == [(1, 4), (1, 8), (2, 4), (2, 8)]
    assert status.results.batch_latencies(config.measurement_stop_strategy) == {
        1: (2, 8),
        2: (4, 18),
    }


def test_static_shapes_are_measured_once(tmp_path):
    backend, graph, samples, config, timings = setup_profile(tmp_path, {1: (2, 2), 2: (4, 4)}, static=True)
    status = profile_backend(
        backend,
        "model",
        graph,
        samples,
        config,
        sample_preparer=partial(shape_boundary_samples, graph_spec=graph, preserve_batch_axes=config.batching),
    )

    assert timings.order == [(1, 4), (2, 4)]
    assert all(len(batch.sample_events) == 1 for batch in status.results.batches)
    assert status.results.batch_latencies(config.measurement_stop_strategy)[1] == (2,)


def test_recorded_boundaries_keep_complete_calls_in_minimum_first_order(tmp_path):
    """Use real calls even when the longest history was recorded before the shortest.

    Args:
        tmp_path: Directory for the recorded samples.
    """
    model = torch.nn.Identity()
    middle = ((torch.full((1, 6), 6.0),), {})
    largest = ((), {"input": torch.full((2, 8), 8.0)})
    smallest = ((torch.full((1, 4), 4.0),), {})
    graph = make_graph_spec(model.forward, middle, batch_size=1)
    update_input_spec(graph, largest, batch_size=2)
    update_input_spec(graph, smallest, batch_size=1)
    samples = make_sample_store([middle, largest, smallest], tmp_path)

    minimum, maximum = shape_boundary_samples(samples[0], graph, preserve_batch_axes=True, recorded_samples=samples)

    torch.testing.assert_close(minimum, smallest)
    torch.testing.assert_close(maximum, largest)


def test_missing_boundary_resizes_only_the_unavailable_call():
    """Reject partial shape matches when the largest dimensions occur in separate calls."""

    def forward(keys, values):
        """Return two tensors with independent sequence lengths.

        Args:
            keys: First tensor.
            values: Second tensor.

        Returns:
            Both tensors unchanged.
        """
        return keys, values

    first = ((torch.ones(1, 4), torch.ones(1, 2)), {})
    second = ((torch.full((1, 2), 2.0), torch.full((1, 4), 2.0)), {})
    minimum = ((torch.full((1, 2), 3.0), torch.full((1, 2), 3.0)), {})
    graph = make_graph_spec(forward, first, batch_size=1)
    update_input_spec(graph, second, batch_size=1)
    update_input_spec(graph, minimum, batch_size=1)

    low, high = shape_boundary_samples(
        first, graph, preserve_batch_axes=False, recorded_samples=[first, second, minimum]
    )

    torch.testing.assert_close(low, minimum)
    torch.testing.assert_close(high, ((torch.ones(1, 4), torch.ones(1, 4)), {}))


def test_empty_recorded_axis_expands_to_max_shape(torch_device):
    model = torch.nn.Identity()
    first = ((torch.empty(1, 0, dtype=torch.int64, device=torch_device),), {})
    graph = make_graph_spec(model.forward, first, batch_size=1)
    larger = torch.ones(1, 8, dtype=torch.int64, device=torch_device)
    update_input_spec(graph, ((larger,), {}), batch_size=1)

    (min_args, _), (max_args, _) = shape_boundary_samples(first, graph, preserve_batch_axes=True)

    assert min_args[0].shape == (1, 0)
    torch.testing.assert_close(max_args[0], torch.zeros_like(larger))


def test_backend_profile_defaults_to_one_recorded_sample_even_with_dynamic_shapes(tmp_path):
    backend, graph, samples, config, timings = setup_profile(tmp_path, {1: (2, 8), 2: (4, 18)})

    status = profile_backend(backend, "model", graph, samples, config)

    assert status.status is ProfilingStatus.Status.SUCCESS
    assert timings.order == [(1, 4), (2, 4)]
    assert len(status.results.entries) == 4
    assert status.results.batch_latencies(config.measurement_stop_strategy) == {1: (2,), 2: (4,)}


def test_backend_profile_can_measure_three_prepared_samples_per_batch(tmp_path):
    backend, graph, samples, config, timings = setup_profile(tmp_path, {1: (2, 8, 18), 2: (4, 18, 32)}, warmup=True)

    def prepare_samples(sample):
        return tuple(((torch.ones(1, width),), {}) for width in (4, 8, 12))

    status = profile_backend(backend, "model", graph, samples, config, sample_preparer=prepare_samples)

    assert status.status is ProfilingStatus.Status.SUCCESS
    assert timings.order == [(batch, width) for batch in (1, 2) for width in (4, 8, 12)]
    assert status.results.batch_latencies(config.measurement_stop_strategy) == {
        1: (2, 8, 18),
        2: (4, 18, 32),
    }
    assert len(status.results.entries) == 12


def test_prepared_sample_group_must_not_be_empty(tmp_path):
    backend, graph, samples, config, timings = setup_profile(tmp_path, {1: (2, 8)})

    status = profile_backend(backend, "model", graph, samples, config, sample_preparer=lambda sample: ())

    assert status.status is ProfilingStatus.Status.FAILURE
    assert "at least one sample" in str(status.error)
    assert timings.order == []


def test_failed_max_shape_keeps_only_earlier_complete_batch_pairs(tmp_path):
    backend, graph, samples, config, _ = setup_profile(tmp_path, {1: (2, 8), 2: (4, None)})

    status = profile_backend(
        backend,
        "model",
        graph,
        samples,
        config,
        sample_preparer=partial(shape_boundary_samples, graph_spec=graph, preserve_batch_axes=config.batching),
    )

    assert [batch.batch_size for batch in status.results.batches] == [1]
    batch = status.results.batches[0]
    assert len(batch.sample_events) == 2
    assert all(event.batch_size == 1 for event in batch.sample_events[0] + batch.sample_events[1])


def test_generic_dataset_profile_measures_one_sample_per_batch():
    timings = ShapeTimings({1: (2, 2), 2: (4, 4)})
    config = ProfilingConfig(
        batch_sizes=[1, 2],
        measuring_strategy=timings,
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=1, warmup_samples=1),
        profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
    )

    status = profile(Mock(), torch.ones(4, 4), config)

    assert status.status is ProfilingStatus.Status.SUCCESS
    assert timings.order == [(1, 4), (2, 4)]
    assert all(len(batch.sample_events) == 1 for batch in status.results.batches)
    assert [event.batch_size for event in status.results.entries] == [1, 1, 2, 2]


@pytest.mark.parametrize(
    "latencies,expected_batches",
    [
        ({1: (10, 10), 2: (20, 10), 4: (1, 1)}, (1, 2)),
        ({1: (10, 10), 2: (10, 20), 4: (20, 30)}, (1, 2, 4)),
    ],
)
def test_saturation_uses_min_shape_after_collecting_both(tmp_path, latencies, expected_batches):
    backend, graph, samples, config, timings = setup_profile(
        tmp_path,
        latencies,
        stop=ThroughputSaturatedProfilingStopStrategy(throughput_backoff_limit=0),
    )
    status = profile_backend(
        backend,
        "model",
        graph,
        samples,
        config,
        sample_preparer=partial(shape_boundary_samples, graph_spec=graph, preserve_batch_axes=config.batching),
    )

    assert status.status is ProfilingStatus.Status.SUCCESS
    assert timings.order == [(batch, width) for batch in expected_batches for width in (4, 8)]


@pytest.mark.parametrize("strategy_type", [MaxThroughputStrategy, partial(LatencyBudgetStrategy, latency_budget_ms=20)])
@pytest.mark.parametrize("static,latencies,expected_latency", [(False, (6, 8), 48**0.5), (True, (6, 6), 6)])
def test_throughput_uses_one_metric_for_selection_and_reports(
    tmp_path, static, latencies, expected_latency, strategy_type
):
    first_batch_latencies = (20, 20) if static else (2, 18)
    backend, graph, samples, config, _ = setup_profile(
        tmp_path, {1: first_batch_latencies, 2: latencies}, static=static
    )
    strategy = strategy_type(backends=[backend], profiling_config=config)
    result = strategy._measure(backend, "model", graph, samples, config)

    assert result.selected_batch_size == 2
    assert result.metric == pytest.approx(2000 / expected_latency)
    assert result.to_json_dict("throughput") == {
        "throughput": pytest.approx(2000 / expected_latency),
        "latency": pytest.approx(expected_latency),
        "selected_batch_size": 2,
    }


@pytest.mark.parametrize(
    "strategy_type,result_type",
    [
        (MaxThroughputStrategy, MaxThroughputProfilingResult),
        (partial(LatencyBudgetStrategy, latency_budget_ms=20), LatencyBudgetProfilingResult),
    ],
)
def test_throughput_combines_shapes_after_reducing_each_shape_across_ranks(strategy_type, result_type):
    strategy = strategy_type(backends=[SleepBackend(sleep_time=0)])

    result = strategy._aggregate_result([
        result_type(selected_batch_size=2, boundary_latencies=BoundaryLatencies(1, 9)),
        result_type(selected_batch_size=2, boundary_latencies=BoundaryLatencies(4, 4)),
    ])

    assert result.boundary_latencies == BoundaryLatencies(4, 9)
    assert result.metric == pytest.approx(2000 / 6)
    assert result.to_json_dict("throughput") == {
        "throughput": pytest.approx(2000 / 6),
        "latency": pytest.approx(6),
        "selected_batch_size": 2,
    }


def test_max_throughput_selects_batch_using_worst_rank_at_each_boundary(tmp_path, mocker):
    _, graph, samples, config, _ = setup_profile(tmp_path, {1: (1, 100), 2: (60, 60)})
    peer_latencies = {1: BoundaryLatencies(25, 25), 2: BoundaryLatencies(60, 60)}

    def collect_results(local_latencies, local_error):
        assert local_error is None
        return DistributedOutcome((None, None)), [local_latencies, peer_latencies]

    coordinator = mocker.patch("aitune.torch.tune_strategy.max_throughput_strategy.coordinator")
    coordinator.collect_results.side_effect = collect_results
    strategy = MaxThroughputStrategy(backends=[TorchEagerBackend()], profiling_config=config)
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    strategy.enable_performance_validation(False)

    strategy.tune(torch.nn.Identity(), "model", graph, samples, torch.device("cpu"), tmp_path)

    measurements = strategy.backend_results
    assert measurements is not None
    assert measurements[0]["selected_batch_size"] == 2
    assert measurements[0]["throughput"] == pytest.approx(2000 / 60)
    assert measurements[0]["latency"] == pytest.approx(60)


@pytest.mark.parametrize(
    ("rank_zero_batch_2", "peer_batch_2", "expected_batch", "expected_latency"),
    [((15, 18), (10, 12), 2, (15 * 18) ** 0.5), ((7, 8), (10, 21), 1, (9 * 10) ** 0.5)],
    ids=["ranks-prefer-different-batches", "peer-exceeds-budget"],
)
def test_latency_budget_selects_a_batch_that_works_on_every_rank(
    tmp_path, mocker, rank_zero_batch_2, peer_batch_2, expected_batch, expected_latency
):
    _, graph, samples, config, _ = setup_profile(tmp_path, {1: (4, 6), 2: rank_zero_batch_2})
    peer_latencies = {1: BoundaryLatencies(9, 10), 2: BoundaryLatencies(*peer_batch_2)}

    def collect_results(local_latencies, local_error):
        assert local_error is None
        return DistributedOutcome((None, None)), [local_latencies, peer_latencies]

    strategy_coordinator = mocker.patch(
        "aitune.torch.tune_strategy.latency_budget_strategy.coordinator", wraps=coordinator
    )
    strategy_coordinator.collect_results.side_effect = collect_results
    strategy = LatencyBudgetStrategy(latency_budget_ms=20, backends=[TorchEagerBackend()], profiling_config=config)
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    strategy.enable_performance_validation(False)

    strategy.tune(torch.nn.Identity(), "model", graph, samples, torch.device("cpu"), tmp_path)

    measurements = strategy.backend_results
    assert measurements is not None
    assert measurements[0]["selected_batch_size"] == expected_batch
    assert measurements[0]["latency"] == pytest.approx(expected_latency)
    assert measurements[0]["throughput"] == pytest.approx(expected_batch * 1000 / expected_latency)


def test_batch_discovery_keeps_min_shape_policy_while_strategy_uses_both_shapes(tmp_path):
    backend, graph, samples, config, _ = setup_profile(tmp_path, {1: (2, 18), 2: (6, 8)})

    discovery_batch, throughput, _ = find_max_throughput_for_backend(backend, "model", graph, samples, config)
    strategy = MaxThroughputStrategy(backends=[backend], profiling_config=config)
    result = strategy._measure(backend, "model", graph, samples, config)

    assert discovery_batch == 1
    assert throughput == pytest.approx(500)
    assert result.selected_batch_size == 2
    assert result.metric == pytest.approx(2000 / (6 * 8) ** 0.5)


@pytest.mark.parametrize("recorded_max_batch_size", [2, 8])
@pytest.mark.parametrize("strategy_type", [MaxThroughputStrategy, partial(LatencyBudgetStrategy, latency_budget_ms=20)])
def test_boundary_selection_keeps_candidates_above_discovery_winner(tmp_path, recorded_max_batch_size, strategy_type):
    _, graph, samples, config, _ = setup_profile(
        tmp_path, {1: (2, 18), 2: (6, 20), 4: (12, 16)}, recorded_max_batch_size=recorded_max_batch_size
    )
    strategy = strategy_type(backends=[TorchEagerBackend()], profiling_config=config)
    strategy.enable_correctness_check(False)
    strategy.enable_performance_validation(False)

    # Discovery prefers batch 1 (500 samples/s), but batch 4 has the best boundary score.
    # Keep discovery enabled so this covers the ceiling applied by the full tuning path.
    strategy.tune(torch.nn.Identity(), "model", graph, samples, torch.device("cpu"), tmp_path)

    assert graph.batch_size_range() == (1, max(recorded_max_batch_size, 4))
    measurements = strategy.backend_results
    assert measurements is not None
    assert measurements[0]["selected_batch_size"] == 4
    assert measurements[0]["throughput"] == pytest.approx(4000 / (12 * 16) ** 0.5)
    assert measurements[0]["latency"] == pytest.approx((12 * 16) ** 0.5)


@pytest.mark.parametrize("static,latencies,expected_latency", [(False, (2, 18), 6), (True, (2, 2), 2)])
def test_min_latency_uses_one_metric_for_selection_and_reports(tmp_path, static, latencies, expected_latency):
    backend, graph, samples, config, _ = setup_profile(tmp_path, {1: latencies}, static=static)
    strategy = MinLatencyStrategy(backends=[backend], profiling_config=config)
    result = strategy._measure(backend, "model", graph, samples, config)

    assert result.metric == pytest.approx(expected_latency)
    assert result.to_json_dict("latency")["latency"] == pytest.approx(expected_latency)
    assert strategy._fmt_result(result) == f"{expected_latency:.3f} ms"


def test_min_latency_combines_shapes_after_reducing_each_shape_across_ranks():
    strategy = MinLatencyStrategy(backends=[SleepBackend(sleep_time=0)])

    result = strategy._aggregate_result([
        MinLatencyProfilingResult(boundary_latencies=BoundaryLatencies(1, 9)),
        MinLatencyProfilingResult(boundary_latencies=BoundaryLatencies(4, 4)),
    ])

    assert result.boundary_latencies == BoundaryLatencies(4, 9)
    assert result.metric == pytest.approx(6)
    assert result.to_json_dict("latency")["latency"] == pytest.approx(6)


@pytest.mark.parametrize(
    "strategy_type,result_type",
    [
        (MaxThroughputStrategy, MaxThroughputProfilingResult),
        (partial(LatencyBudgetStrategy, latency_budget_ms=20), LatencyBudgetProfilingResult),
    ],
)
def test_throughput_boundary_validation_uses_each_batch_size_regardless_of_report_label(
    monkeypatch, strategy_type, result_type
):
    backend = Mock(spec=Backend)
    strategy = strategy_type(backends=[backend])
    monkeypatch.setattr(strategy, "_metric_label", "latency")
    strategy._baseline_result = result_type(selected_batch_size=1, boundary_latencies=BoundaryLatencies(10, 10))
    result = result_type(selected_batch_size=2, boundary_latencies=BoundaryLatencies(10, 20))

    comparison = strategy._record_perf_result(backend, result)

    assert comparison is not None
    assert comparison.speedup == pytest.approx(2**0.5)
    assert comparison.passed


@pytest.mark.parametrize("mode", ["enabled", "diagnostic"])
def test_measurement_keeps_regressing_result_for_baseline_comparison(tmp_path, mode):
    backend, graph, samples, config, _ = setup_profile(tmp_path, {1: (1, 12), 2: (10, 10)})
    strategy = MaxThroughputStrategy(backends=[backend], profiling_config=config)
    strategy.enable_performance_validation(mode)
    strategy._baseline_result = MaxThroughputProfilingResult(
        selected_batch_size=1,
        boundary_latencies=BoundaryLatencies(10, 10),
    )
    result = strategy._measure(backend, "model", graph, samples, config)

    assert result.selected_batch_size == 1
    assert result.metric == pytest.approx(1000 / 12**0.5)
    comparison = strategy._record_perf_result(backend, result)
    assert comparison is not None
    assert comparison.passed is False
    assert comparison.speedup == pytest.approx(10 / 12**0.5)
    assert strategy.perf_validation_results == [comparison]


@pytest.mark.parametrize("mode", ["enabled", "diagnostic"])
def test_backend_comparison_records_results_before_excluding_candidate(tmp_path, monkeypatch, mode):
    backend, graph, samples, config, _ = setup_profile(tmp_path, {1: (1, 12), 2: (10, 10)})
    backend.is_active = False
    strategy = MaxThroughputStrategy(backends=[backend], profiling_config=config)
    strategy.enable_performance_validation(mode)
    strategy._baseline_result = MaxThroughputProfilingResult(
        selected_batch_size=1,
        boundary_latencies=BoundaryLatencies(10, 10),
    )
    strategy.backend_results = [{"backend": "backend", "success": True}]
    monkeypatch.setattr(strategy, "_build_and_validate_backend", lambda *args: backend)

    selected = strategy._run_backends(torch.nn.Identity(), "model", graph, samples, torch.device("cpu"), tmp_path)

    assert strategy.backend_results[0]["throughput"] == pytest.approx(1000 / 12**0.5)
    assert strategy.backend_results[0]["selected_batch_size"] == 1
    assert len(strategy.perf_validation_results) == 1
    assert strategy.perf_validation_results[0].passed is False
    assert strategy.perf_validation_results[0].speedup == pytest.approx(10 / 12**0.5)
    if mode == "enabled":
        assert selected is None
    else:
        assert selected is not None
        assert selected.backend is backend


@pytest.mark.parametrize("violating_latencies", [(16, 1), (1, 16)])
def test_budget_checks_both_shapes_before_score_and_stops_scan(tmp_path, violating_latencies):
    backend, graph, samples, config, timings = setup_profile(
        tmp_path,
        {1: (8, 8), 2: violating_latencies, 4: (1, 1)},
    )
    strategy = LatencyBudgetStrategy(latency_budget_ms=15, backends=[backend], profiling_config=config)
    config = strategy._get_graph_profiling_config(graph)
    result = strategy._measure(backend, "model", graph, samples, config)

    assert result.selected_batch_size == 1
    assert timings.order == [(1, 4), (1, 8), (2, 4), (2, 8)]


def test_backend_selection_and_speedup_use_aggregate_throughput(tmp_path):
    backend, graph, samples, config, _ = setup_profile(tmp_path, {1: (2, 18), 2: (6, 8)})
    strategy = MaxThroughputStrategy(backends=[backend], profiling_config=config)
    result = strategy._measure(backend, "model", graph, samples, config)
    baseline = MaxThroughputProfilingResult(
        selected_batch_size=1,
        boundary_latencies=BoundaryLatencies(1000 / 350, 18),
    )
    strategy._baseline_result = baseline

    assert strategy._is_better(result, baseline)
    assert result.boundary_latencies is not None
    assert strategy._passes_boundary_validation(result.selected_batch_size, result.boundary_latencies)
    comparison = strategy._record_perf_result(backend, result)
    assert comparison is not None
    candidate_throughput = 2000 / (6 * 8) ** 0.5
    eager_throughput = 1000 / ((1000 / 350) * 18) ** 0.5
    assert comparison.speedup == pytest.approx(candidate_throughput / eager_throughput)
    assert strategy._fmt_result(result) == "288.68 samples/s, mean latency: 6.928 ms"


@pytest.mark.parametrize(
    "latencies,expected_speedup,passed,static",
    [
        ((5, 20), 1.0, False, False),
        ((10.4, 5), (100 / 52) ** 0.5, True, False),
        ((20, 20), 0.5, False, False),
        ((10, 2.5), 2.0, True, False),
        ((5, 5), 2.0, True, True),
    ],
)
@pytest.mark.parametrize("mode", ["enabled", "diagnostic"])
@pytest.mark.parametrize("strategy_type", [MinLatencyStrategy, MaxThroughputStrategy])
def test_boundary_strategies_log_geometric_mean_speedup(
    tmp_path, caplog, latencies, expected_speedup, passed, static, mode, strategy_type
):
    caplog.set_level(logging.INFO)
    _, graph, samples, config, candidate_timings = setup_profile(tmp_path, {1: latencies}, static=static)
    eager_timings = ShapeTimings({1: (10, 10)})

    class BackendTimings(MeasuringStrategy):
        def do_measurement(self, batch_size, model, sample, **kwargs):
            timings = eager_timings if kwargs["backend_details"].startswith("TorchEagerBackend(") else candidate_timings
            return timings.do_measurement(batch_size, model, sample, **kwargs)

    messages = []
    config.measuring_strategy = BackendTimings()
    strategy = strategy_type(
        backends=[SleepBackend(sleep_time=0)],
        profiling_config=config,
        sink=lambda message, *args: messages.append(message % args if args else message),
    )
    strategy.enable_find_max_batch_size(False)
    strategy.enable_correctness_check(False)
    strategy.enable_performance_validation(mode)
    selected = strategy.tune(torch.nn.Identity(), "model", graph, samples, torch.device("cpu"), tmp_path)

    message = next(message for message in messages if "backend profiled" in message)
    number = f"{expected_speedup:.2f}x"
    label = "faster" if expected_speedup >= 1.0 else "slower"
    assert f"speedup={number}" in message
    assert label in message
    expected_latency = 10 / expected_speedup
    assert f"latency: {expected_latency:.3f} ms" in message
    backend_results = strategy.backend_results
    assert backend_results is not None
    assert backend_results[0]["latency"] == pytest.approx(expected_latency)
    expected_metric = expected_latency if strategy_type is MinLatencyStrategy else 1000 / expected_latency
    assert strategy.perf_validation_results[0].metric == pytest.approx(expected_metric)
    if strategy_type is not MinLatencyStrategy:
        assert backend_results[0]["throughput"] == pytest.approx(expected_metric)
    assert strategy.perf_validation_results[0].speedup == pytest.approx(expected_speedup)
    assert strategy.perf_validation_results[0].passed is passed
    candidate_selected = passed or mode == "diagnostic"
    assert isinstance(selected, SleepBackend if candidate_selected else TorchEagerBackend)
    if candidate_selected:
        best = next(message for message in messages if "new best" in message)
        assert f"speedup={number}" in best
        summary = next(message for message in messages if "speedup:" in message)
        assert f"speedup: {number}" in summary
        if strategy_type is MinLatencyStrategy:
            assert f"10.000 → {expected_latency:.3f} ms" in summary
        else:
            assert f"100.00 → {expected_metric:.2f} samples/s" in summary


@pytest.mark.skipif(
    sys.platform == "darwin" or not dist.is_available() or not dist.is_gloo_available(),
    reason="Requires multiprocess Gloo support on Linux",
)
@pytest.mark.parametrize("violating_rank", [0, 1])
def test_latency_budget_stops_all_ranks_after_any_rank_exceeds_budget(tmp_path, violating_rank):
    mp.spawn(
        _latency_budget_stop_worker,
        args=(str(tmp_path), violating_rank),
        nprocs=2,
        join=True,
    )

    for rank in range(2):
        result = json.loads((tmp_path / f"rank-{rank}.json").read_text())
        assert result["selected_batch_size"] == 1
        assert result["measured_shapes"] == [[1, 4], [1, 8], [2, 4], [2, 8]]


@pytest.mark.skipif(
    sys.platform == "darwin" or not dist.is_available() or not dist.is_gloo_available(),
    reason="Requires multiprocess Gloo support on Linux",
)
def test_latency_budget_keeps_rank_zero_saturation_policy(tmp_path):
    mp.spawn(
        _latency_budget_stop_worker,
        args=(str(tmp_path), None),
        nprocs=2,
        join=True,
    )

    for rank in range(2):
        result = json.loads((tmp_path / f"rank-{rank}.json").read_text())
        assert result["selected_batch_size"] == 4
        assert result["measured_shapes"] == [[1, 4], [1, 8], [2, 4], [2, 8], [4, 4], [4, 8]]


def _latency_budget_stop_worker(rank, result_dir, violating_rank):
    interfaces = {name for _, name in socket.if_nameindex()}
    os.environ["GLOO_SOCKET_IFNAME"] = "lo" if "lo" in interfaces else "lo0"
    result_path = Path(result_dir)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{result_path / 'rendezvous'}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=30),
    )
    try:
        rank_path = result_path / f"samples-{rank}"
        rank_path.mkdir()
        if violating_rank is None:
            # Only rank one saturates at batch two; rank zero continues the sweep.
            batch_two = (20, 20) if rank == 1 else (8, 8)
            latencies = {1: (8, 8), 2: batch_two, 4: (20, 20)}
            stop = ThroughputSaturatedProfilingStopStrategy(throughput_backoff_limit=0)
            budget = 25
        else:
            batch_two = (8, 16) if rank == violating_rank else (8, 8)
            latencies = {1: (8, 8), 2: batch_two, 4: (32, 32)}
            stop = AllSamplesProfilingStopStrategy()
            budget = 15
        backend, graph, samples, config, timings = setup_profile(rank_path, latencies, stop=stop)
        strategy = LatencyBudgetStrategy(latency_budget_ms=budget, backends=[backend], profiling_config=config)
        profiling_config = strategy._get_graph_profiling_config(graph)
        result = strategy._measure(backend, "model", graph, samples, profiling_config)
        (result_path / f"rank-{rank}.json").write_text(
            json.dumps({
                "selected_batch_size": result.selected_batch_size,
                "measured_shapes": timings.order,
            })
        )
    finally:
        dist.destroy_process_group()
