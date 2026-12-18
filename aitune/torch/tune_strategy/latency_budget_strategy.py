# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Latency budget tune strategy."""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Any

from aitune.torch.backend import Backend
from aitune.torch.distributed import coordinator, distributed_context
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_store import SampleStore
from aitune.torch.task.profiling import ProfilingConfig
from aitune.torch.task.profiling.events import ProfilingResultEvent, get_inference_events
from aitune.torch.task.profiling.measuring_stop_strategy import MeasuringStopStrategy
from aitune.torch.task.profiling.metrics import (
    BoundaryLatencies,
    get_latency,
    get_matching_batch_sizes,
    throughput_speedup,
)
from aitune.torch.task.profiling.profiling import ProfilingStatus, profile_backend
from aitune.torch.task.profiling.profiling_stop_strategy import ProfilingStopStrategy
from aitune.torch.tune_strategy.profiling_tune_strategy import (
    BackendProfilingResult,
    ProfilingTuneStrategy,
    _TuneCandidate,
)
from aitune.torch.utils.shape_samples import shape_boundary_samples
from aitune.utils import validation

if TYPE_CHECKING:
    from aitune.torch.task.profiling import ProfilingResults


@dataclass(kw_only=True)
class LatencyBudgetProfilingResult(BackendProfilingResult):
    """Profiling result for latency-budget selection."""

    selected_batch_size: int
    boundary_latencies: BoundaryLatencies | None = field(repr=False)

    @property
    def metric(self) -> float:
        """Return the aggregate throughput used for selection, reports, and speedup."""
        if self.boundary_latencies is None:
            raise ValueError("Latency budget profiling requires boundary measurements")
        return self.boundary_latencies.throughput(self.selected_batch_size)

    def to_json_dict(self, metric_label: str) -> dict[str, int | float]:
        """Return aggregate throughput and latency for the selected batch size."""
        result = super().to_json_dict(metric_label)
        if self.boundary_latencies is None:
            raise ValueError("Latency budget profiling requires boundary measurements")
        result["latency"] = self.boundary_latencies.latency
        return result


@dataclass
class _LatencyBudgetProfilingStopStrategy(ProfilingStopStrategy):
    """Stop on any sample's budget violation, otherwise consult primary-sample saturation."""

    latency_budget_ms: float
    measurement_stop_strategy: MeasuringStopStrategy
    base_strategy: ProfilingStopStrategy

    def should_stop_samples(self, samples: Sequence[list[ProfilingResultEvent]]) -> bool:
        """Require every sample to meet the budget; saturation uses the primary one."""
        budget_exceeded = False
        # Coordinate measurement errors before gathering budget decisions so a
        # failing rank cannot leave its peers waiting in a different collective.
        with coordinator.raise_if_any_rank_fails("Checking profiling latency budget"):
            for events in samples:
                measured = self.measurement_stop_strategy.get_events(events)
                if measured and get_latency(measured) > self.latency_budget_ms:
                    budget_exceeded = True
                    break
        # Every rank must stop on a budget violation. The profiler still uses
        # rank zero's decision for the configured saturation strategy below.
        if any(coordinator.collect(budget_exceeded)):
            return True
        return self.base_strategy.should_stop(samples[0])

    def should_stop(self, results: list[ProfilingResultEvent]) -> bool:
        """Apply the same policy to a single-shape caller."""
        return self.should_stop_samples((results,))


class LatencyBudgetStrategy(ProfilingTuneStrategy):
    """Searches for max throughput while satisfying a latency budget.

    Each backend is profiled across the configured batch-size sweep. Both shape
    latencies must be at most ``latency_budget_ms`` before a batch is scored.
    Eligible batches are ranked by aggregate throughput, which is also used in
    reports and speedup. Reported latency is the geometric mean of both boundaries.

    TorchEager is profiled as a performance-validation baseline when validation is enabled.
    If no user-provided backend satisfies the latency budget, the strategy raises.
    """

    _title = "Latency Budget Strategy"
    _description = "evaluate all backends, return max throughput backend within latency budget"
    _metric_label = "throughput"
    _metric_unit = "samples/s"
    _value_fmt = ".2f"

    def __init__(self, latency_budget_ms: float, *args, **kwargs):
        """Initializes LatencyBudgetStrategy.

        Args:
            latency_budget_ms: Maximum allowed mean latency in milliseconds.
            args: Positional arguments passed to ``ProfilingTuneStrategy``.
            kwargs: Keyword arguments passed to ``ProfilingTuneStrategy``.
        """
        validation.positive(latency_budget_ms)
        super().__init__(*args, **kwargs)
        self.latency_budget_ms = latency_budget_ms

    def _get_discovery_batch_bound(self, selected_batch_size: int, results: "ProfilingResults") -> int:
        # Discovery ranks one sample. Keep every measured batch for boundary scoring.
        return max(event.batch_size for event in get_inference_events(results.entries))

    def _measure(
        self,
        backend: Backend,
        name: str,
        graph_spec: GraphSpec,
        samples: SampleStore,
        profiling_cfg: ProfilingConfig,
    ) -> LatencyBudgetProfilingResult:
        """Profiles the backend and returns the max-throughput result within the latency budget."""
        profiling_results = profile_backend(
            backend,
            name,
            graph_spec,
            samples,
            profiling_cfg,
            sample_preparer=partial(
                shape_boundary_samples,
                graph_spec=graph_spec,
                preserve_batch_axes=profiling_cfg.batching,
                recorded_samples=samples,
            ),
        )
        local_error: Exception | None = None
        latencies_by_batch: dict[int, BoundaryLatencies] = {}
        try:
            if profiling_results.status != ProfilingStatus.Status.SUCCESS:
                raise profiling_results.error or RuntimeError("Profiling failed")
            latencies_by_batch = {
                batch_size: BoundaryLatencies.from_samples(sample_latencies)
                for batch_size, sample_latencies in profiling_results.results.batch_latencies(
                    profiling_cfg.measurement_stop_strategy
                ).items()
            }
        except Exception as error:
            local_error = error

        outcome, gathered_latencies = coordinator.collect_results(latencies_by_batch, local_error)
        outcome.raise_if_failed(f"Processing profiling results for {backend.describe()}", local_error)

        # Rank zero selects once, using both boundaries from every rank.
        candidate: LatencyBudgetProfilingResult | None = None
        context = distributed_context()
        with coordinator.raise_if_any_rank_fails(
            f"Selecting a batch within the latency budget for {backend.describe()}"
        ):
            if not context.is_multi_process or context.rank == 0:
                candidate = _find_best_latency_budget_candidate(gathered_latencies, self.latency_budget_ms)
        candidate = coordinator.broadcast_from_rank0(candidate)
        if candidate is None:
            raise RuntimeError(
                f"No profile result satisfied latency budget {self.latency_budget_ms:.3f} ms "
                f"for backend {backend.describe()}"
            )

        return candidate

    def _is_better(self, result: BackendProfilingResult, other: BackendProfilingResult) -> bool:
        return result.metric > other.metric

    def _speedup(self, result: BackendProfilingResult, baseline_result: BackendProfilingResult) -> float:
        return result.metric / baseline_result.metric

    def _boundary_speedup(
        self, candidate_latency: float, eager_latency: float, *, candidate_batch_size: int, eager_batch_size: int
    ) -> float:
        return throughput_speedup(
            candidate_latency,
            eager_latency,
            candidate_batch_size=candidate_batch_size,
            eager_batch_size=eager_batch_size,
        )

    def _get_profiling_config(self, batching: bool, min_batch_size: int, max_batch_size: int) -> ProfilingConfig:
        profiling_config = super()._get_profiling_config(batching, min_batch_size, max_batch_size)
        return replace(
            profiling_config,
            profiling_stop_strategy=_LatencyBudgetProfilingStopStrategy(
                latency_budget_ms=self.latency_budget_ms,
                measurement_stop_strategy=profiling_config.measurement_stop_strategy,
                base_strategy=profiling_config.profiling_stop_strategy,
            ),
        )

    def _resolve_winner(self, best: _TuneCandidate | None) -> _TuneCandidate:
        if best is None:
            raise RuntimeError(f"No backend satisfied latency budget {self.latency_budget_ms:.3f} ms")
        return super()._resolve_winner(best)

    def _describe_parts(self) -> list[str]:
        return [
            *super()._describe_parts(),
            f"latency_budget_ms: {self.latency_budget_ms:g}",
        ]

    def to_json_dict(self) -> dict[str, Any]:
        """Returns config dict for the strategy."""
        result = super().to_json_dict()
        result["latency_budget_ms"] = self.latency_budget_ms
        return result


def _find_best_latency_budget_candidate(
    gathered_latencies: list[dict[int, BoundaryLatencies]],
    latency_budget_ms: float,
) -> LatencyBudgetProfilingResult | None:
    """Rank batches that meet the budget at both boundaries on all ranks."""
    best: LatencyBudgetProfilingResult | None = None
    for batch_size in sorted(get_matching_batch_sizes(gathered_latencies)):
        latencies = BoundaryLatencies.worst_across_ranks([rank[batch_size] for rank in gathered_latencies])
        within_budget = max(latencies.min_shape, latencies.max_shape) <= latency_budget_ms
        if not within_budget:
            continue

        # The geometric mean cannot make an over-budget boundary eligible.
        # Calculate ranking scores only after both independent checks pass.
        candidate = LatencyBudgetProfilingResult(
            selected_batch_size=batch_size,
            boundary_latencies=latencies,
        )
        if best is None or candidate.metric > best.metric:
            best = candidate

    return best
