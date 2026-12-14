# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared base for profiling-based tune strategies.

A profiling strategy profiles a TorchEager baseline, then builds, validates, and
profiles every user-provided backend, selecting the one whose profiled metric is
best. Subclasses define the metric (throughput, latency, ...) by setting a few
class attributes and implementing a small set of hooks; ``MaxThroughputStrategy``,
``MinLatencyStrategy``, and ``LatencyBudgetStrategy`` are the concrete implementations.
"""

import logging
import shutil
import traceback
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from aitune.torch.backend import Backend
from aitune.torch.distributed import coordinator
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.onnx_module import OnnxModule
from aitune.torch.module.sample_store import SampleStore
from aitune.torch.task.profiling import ProfilingConfig
from aitune.torch.task.profiling.metrics import BoundaryLatencies
from aitune.torch.tune_data.reporting import report_backend_metric, report_graph_baseline_metric
from aitune.torch.tune_strategy.formatting import fmt_speedup_comparison, fmt_speedup_msg
from aitune.torch.tune_strategy.multi_backend_strategy import MultiBackendStrategy
from aitune.torch.tune_strategy.performance_validation import PerformanceValidationMode
from aitune.torch.utils.module import get_default_backend_for_module
from aitune.utils.logging import log

_MIN_BOUNDARY_SPEEDUP = 0.95


@dataclass
class _TuneCandidate:
    backend: Backend
    result: "BackendProfilingResult"


@dataclass(kw_only=True)
class BackendProfilingResult(ABC):
    """A selected batch's metric and boundary measurements for validation."""

    selected_batch_size: int
    # Optional for strategies that still produce a single metric. Boundary means
    # support selection and eager validation; raw timing events stay in the profiler.
    boundary_latencies: BoundaryLatencies | None = field(default=None, repr=False)

    @property
    @abstractmethod
    def metric(self) -> float:
        """Returns the scalar metric used to compare candidates."""
        ...

    def to_json_dict(self, metric_label: str) -> dict[str, int | float]:
        """Returns fields stored in strategy_results for this backend."""
        return {
            metric_label: self.metric,
            "selected_batch_size": self.selected_batch_size,
        }


@dataclass
class BackendPerfResult:
    """Profiled metric and speedup result for a single backend."""

    backend_description: str
    metric: float
    baseline_metric: float
    speedup: float
    passed: bool


class ProfilingTuneStrategy(MultiBackendStrategy):
    """Base class for strategies that select a backend by a profiled metric.

    Subclasses set ``_title``, ``_description``, ``_metric_label`` (e.g. "throughput"),
    ``_metric_unit`` (e.g. "samples/s") and ``_value_fmt`` (a ``format`` spec such as ".2f"),
    and implement :meth:`_measure`, :meth:`_is_better`, and :meth:`_speedup`.

    TorchEager is profiled in ``_pre_tune`` as a baseline (not injected into the backends
    list) unless performance validation is disabled. In enabled mode (default), the
    strategy falls back to TorchEager when no user-provided backend beats it. In diagnostic
    mode, the eager comparison is reported but does not affect selection. In disabled mode,
    eager profiling and comparison are skipped.
    """

    _title: str = ""
    _description: str = ""
    _metric_label: str = ""
    _metric_unit: str = ""
    _value_fmt: str = ".2f"

    def __init__(
        self,
        backends: list[Backend],
        profiling_config: ProfilingConfig | None = None,
        **kwargs: Any,
    ):
        """Initializes strategy.

        Args:
            backends: List of backends to tune.
            profiling_config: Profiling configuration shared by strategy profiling tasks.
            kwargs: Additional arguments passed to the parent class (e.g. ``sink``).
        """
        super().__init__(backends=backends, profiling_config=profiling_config, **kwargs)
        self._performance_validation_mode = PerformanceValidationMode.ENABLED

        self.perf_validation_results: list[BackendPerfResult] = []
        self._baseline_backend: Backend | None = None
        self._baseline_result: BackendProfilingResult | None = None

    def enable_performance_validation(
        self, mode: PerformanceValidationMode | str | bool = PerformanceValidationMode.ENABLED
    ) -> "ProfilingTuneStrategy":
        """Set how eager-baseline performance data affects backend selection.

        Args:
            mode: ``ENABLED`` applies the eager comparison as a selection gate, ``DIAGNOSTIC`` records the
                comparison without affecting selection, and ``DISABLED`` skips eager-baseline profiling.
                If eager baseline profiling fails in ``ENABLED`` mode, the strategy logs the failure
                and selects among successful user backends without the eager comparison.
                For compatibility, ``True`` maps to ``ENABLED`` and ``False`` maps to ``DISABLED``.
        """
        if isinstance(mode, bool):
            mode = PerformanceValidationMode.ENABLED if mode else PerformanceValidationMode.DISABLED
        self._performance_validation_mode = PerformanceValidationMode(mode)
        return self

    @property
    def performance_validation_mode(self) -> PerformanceValidationMode:
        """Return the configured performance validation mode."""
        return self._performance_validation_mode

    def to_json_dict(self) -> dict[str, Any]:
        """Returns config dict for the strategy."""
        return {
            "backends": [b.describe() for b in self._backends],
            "performance_validation_mode": self._performance_validation_mode.value,
            "profiling_config": self._profiling_config_to_json_dict(),
        }

    @abstractmethod
    def _measure(
        self,
        backend: Backend,
        name: str,
        graph_spec: GraphSpec,
        samples: SampleStore,
        profiling_cfg: ProfilingConfig,
    ) -> BackendProfilingResult:
        """Profiles the backend and returns its result."""
        ...

    @abstractmethod
    def _is_better(self, result: BackendProfilingResult, other: BackendProfilingResult) -> bool:
        """Returns True when ``result`` is better than ``other``."""
        ...

    @abstractmethod
    def _speedup(self, result: BackendProfilingResult, baseline_result: BackendProfilingResult) -> float:
        """Returns the speedup of ``result`` relative to ``baseline_result`` (>1 is faster)."""
        ...

    def _boundary_speedup(
        self, candidate_latency: float, eager_latency: float, *, candidate_batch_size: int, eager_batch_size: int
    ) -> float:
        """Compare one measured boundary using the strategy's performance metric.

        Strategies that attach boundary measurements must supply this comparison.
        """
        raise NotImplementedError(f"{type(self).__name__} must define how to compare boundary measurements")

    def _fmt(self, value: float) -> str:
        """Formats a metric value with its unit, e.g. ``12.34 samples/s``."""
        return f"{format(value, self._value_fmt)} {self._metric_unit}"

    def _passes_boundary_validation(self, batch_size: int, latencies: BoundaryLatencies) -> bool:
        """Compare both boundaries against eager after measurements are available.

        Keep main's baseline policy: compare with eager's selected result. The
        caller records this outcome in every comparison mode; only enabled mode
        excludes a failing result from selection.
        """
        baseline = self._baseline_result
        if baseline is None or baseline.boundary_latencies is None:
            return True
        eager = baseline.boundary_latencies
        return all(
            self._boundary_speedup(
                candidate_latency,
                eager_latency,
                candidate_batch_size=batch_size,
                eager_batch_size=baseline.selected_batch_size,
            )
            >= _MIN_BOUNDARY_SPEEDUP
            for candidate_latency, eager_latency in (
                (latencies.min_shape, eager.min_shape),
                (latencies.max_shape, eager.max_shape),
            )
        )

    def _fmt_result(self, result: BackendProfilingResult) -> str:
        """Include mean latency when a throughput result also records it."""
        formatted = self._fmt(result.metric)
        metrics = result.to_json_dict(self._metric_label)
        if self._metric_label == "throughput" and "latency" in metrics:
            formatted += f", mean latency: {metrics['latency']:.3f} ms"
        return formatted

    def _aggregate_result(
        self,
        gathered_results: list[BackendProfilingResult],
    ) -> BackendProfilingResult:
        """Aggregate profiling results into a deterministic distributed result."""
        result = gathered_results[0]
        batch_sizes = [candidate.selected_batch_size for candidate in gathered_results]
        if any(batch_size != batch_sizes[0] for batch_size in batch_sizes[1:]):
            details = ", ".join(f"rank {rank}: {batch_size!r}" for rank, batch_size in enumerate(batch_sizes))
            raise RuntimeError(f"Distributed selected profiling batch size differs across ranks: {details}")

        updates: dict[str, Any] = {}
        if hasattr(result, "throughput"):
            updates["throughput"] = min(candidate.throughput for candidate in gathered_results)
        if hasattr(result, "latency"):
            updates["latency"] = max(candidate.latency for candidate in gathered_results)
        boundaries = [candidate.boundary_latencies for candidate in gathered_results]
        if all(boundary is not None for boundary in boundaries):
            updates["boundary_latencies"] = BoundaryLatencies(
                max(boundary.min_shape for boundary in boundaries if boundary is not None),
                max(boundary.max_shape for boundary in boundaries if boundary is not None),
            )
        if updates:
            return replace(result, **updates)

        worst = gathered_results[0]
        for candidate in gathered_results[1:]:
            if self._is_better(worst, candidate):
                worst = candidate
        return worst

    def _measure_distributed(
        self,
        backend: Backend,
        name: str,
        graph_spec: GraphSpec,
        samples: SampleStore,
        profiling_cfg: ProfilingConfig,
    ) -> BackendProfilingResult | None:
        """Measure locally and return an aggregated result only if every rank succeeds."""
        local_error: Exception | None = None
        result: BackendProfilingResult | None = None
        try:
            result = self._measure(backend, name, graph_spec, samples, profiling_cfg)
        except Exception as e:
            local_error = e
        outcome, gathered_results = coordinator.collect_results(result, local_error)
        if not outcome.succeeded:
            return None
        if result is None:
            raise RuntimeError("Profiling succeeded on all ranks but produced no result")
        return self._aggregate_result(gathered_results)

    def _pre_tune(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        samples: SampleStore,
        device: torch.device,
        cache_dir: Path,
    ):
        """Calls super()._pre_tune() (finds max batch size) then profiles TorchEager as baseline."""
        super()._pre_tune(module, name, graph_spec, samples, device, cache_dir)
        module_type = "Onnx" if isinstance(module, OnnxModule) else "TorchEager"
        self.perf_validation_results = []
        self._baseline_backend = None
        self._baseline_result = None

        if self._performance_validation_mode is PerformanceValidationMode.DISABLED:
            log("⚠️ Performance validation against TorchEager baseline is disabled.", sink=self._sink)
            return

        if self._performance_validation_mode is PerformanceValidationMode.DIAGNOSTIC:
            log(
                "ℹ️ Performance validation is diagnostic-only; eager comparison will not affect backend selection.",
                sink=self._sink,
            )

        profiling_cfg = self._get_graph_profiling_config(graph_spec)

        baseline_cache_dir = cache_dir / "baseline"
        shutil.rmtree(baseline_cache_dir, ignore_errors=True)
        baseline_cache_dir.mkdir(parents=True)
        local_error: Exception | None = None
        backend = get_default_backend_for_module(module)
        result: BackendProfilingResult | None = None
        try:
            with coordinator.raise_if_any_rank_fails("Building TorchEager baseline"):
                backend = backend.build(module, graph_spec, samples, device, baseline_cache_dir)
            result = self._measure(backend, name, graph_spec, samples, profiling_cfg)
        except Exception as e:
            local_error = e
            error_log = self._log_file(baseline_cache_dir, "error.log")
            error_log.write_text("".join(traceback.format_exception(e)))

        outcome, gathered_results = coordinator.collect_results(result, local_error)
        if backend.is_active:
            backend.deactivate()

        if not outcome.succeeded:
            log(
                "⚠️ %s baseline failed (log: %s), performance check skipped",
                module_type,
                self._log_file(baseline_cache_dir, "error.log"),
                sink=self._sink,
            )
            return

        if result is None:
            raise RuntimeError("Baseline profiling succeeded on all ranks but produced no result")
        result = self._aggregate_result(gathered_results)
        self._baseline_backend = backend
        self._baseline_result = result
        metrics = result.to_json_dict(self._metric_label)
        for metric in ("throughput", "latency"):
            if metric in metrics:
                report_graph_baseline_metric(metric, metrics[metric])
        log("📊 %s baseline: %s", module_type, self._fmt_result(result), sink=self._sink)

    def _tune(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        samples: SampleStore,
        device: torch.device,
        cache_dir: Path,
    ) -> Backend:
        """Tune a torch module with the provided graph specification and samples."""
        log(
            "⏳ Executing strategy `%s` on module `%s` (graph: %s)",
            self.__class__.__name__,
            name,
            graph_spec.name,
            sink=self._sink,
        )
        best = self._run_backends(module, name, graph_spec, samples, device, cache_dir)
        winner = self._resolve_winner(best)
        winner.backend.activate()
        log("🎯 Strategy %s execution finished:", self.__class__.__name__, sink=self._sink)
        log(
            "✅ Selected %s for module %s and graph spec %s.",
            winner.backend.describe(),
            name,
            graph_spec,
            sink=self._sink,
        )
        log(
            "   Batch size: %s, %s: %s",
            winner.result.selected_batch_size,
            self._metric_label,
            self._fmt_result(winner.result),
            sink=self._sink,
        )
        return winner.backend

    def _report_backend_metrics(self, backend_description: str, metrics: dict[str, int | float]) -> None:
        """Record every measured performance metric for a backend."""
        for metric in ("throughput", "latency"):
            if metric in metrics:
                report_backend_metric(metric, backend_description, metrics[metric])

    def _run_backends(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        samples: SampleStore,
        device: torch.device,
        cache_dir: Path,
    ) -> _TuneCandidate | None:
        """Builds, validates, and profiles each backend; returns the best candidate but inactive."""
        best: _TuneCandidate | None = None

        for backend in self._backends:
            profiling_cfg = self._get_graph_profiling_config(graph_spec)
            log_file = self._log_file(cache_dir / backend.key(), "build.log")
            built = self._build_and_validate_backend(backend, module, name, graph_spec, samples, device, cache_dir)
            if built is None:
                continue
            result = self._measure_distributed(
                built,
                name,
                graph_spec,
                samples,
                profiling_cfg,
            )
            if built.is_active:
                built.deactivate()

            if result is None:
                log("❌ backend failed (log file: %s)", log_file, depth=2, sink=self._sink)
                continue

            try:
                metrics = result.to_json_dict(self._metric_label)
                self.backend_results[-1].update(metrics)
                self._report_backend_metrics(built.describe(), metrics)
                batch_size = result.selected_batch_size
                perf_result = self._record_perf_result(built, result)
                speedup = (
                    fmt_speedup_comparison(perf_result.speedup, perf_result.speedup >= 1.0)
                    if perf_result is not None
                    else "n/a"
                )
                log(
                    "✅ backend profiled - %s: %s, speedup=%s, batch size: %s",
                    self._metric_label,
                    self._fmt_result(result),
                    speedup,
                    batch_size,
                    depth=2,
                    sink=self._sink,
                )
                if (
                    self.performance_validation_mode is PerformanceValidationMode.ENABLED
                    and result.boundary_latencies is not None
                    and perf_result is not None
                    and not perf_result.passed
                ):
                    # Measurements and geometric-mean speedup have already been reported.
                    # Only eligibility changes here; diagnostic mode keeps the backend.
                    continue
                if best is None or self._is_better(result, best.result):
                    log(
                        "🎯 new best %s for %s is %s, speedup=%s, batch size: %s",
                        self._metric_label,
                        built.describe(),
                        self._fmt_result(result),
                        speedup,
                        batch_size,
                        depth=2,
                        sink=self._sink,
                    )
                    best = _TuneCandidate(backend=built, result=result)
            except Exception:
                log("❌ backend failed (log file: %s)", log_file, depth=2, sink=self._sink)
        return best

    def _record_perf_result(self, backend: Backend, result: BackendProfilingResult) -> BackendPerfResult | None:
        """Record eager speedup and the separate boundary-validation outcome.

        When both results include boundaries, report the geometric mean of their
        speedups, but require each boundary to reach the validation threshold.
        Each strategy calculates speedup from the same metric used in reports.
        The caller applies that gate only in enabled mode, after reporting.
        """
        metric = result.metric
        if self._baseline_result is None or self._baseline_result.metric <= 0 or metric <= 0:
            return None
        speedup = self._speedup(result, self._baseline_result)
        perf_result = BackendPerfResult(
            backend_description=backend.describe(),
            metric=metric,
            baseline_metric=self._baseline_result.metric,
            speedup=speedup,
            passed=(
                self._passes_boundary_validation(result.selected_batch_size, result.boundary_latencies)
                if result.boundary_latencies is not None and self._baseline_result.boundary_latencies is not None
                else speedup >= 1.0
            ),
        )
        self.perf_validation_results.append(perf_result)
        return perf_result

    def _resolve_winner(self, best: _TuneCandidate | None) -> _TuneCandidate:
        """Returns the winning candidate, falling back to the TorchEager baseline when appropriate."""
        use_baseline = (
            self._performance_validation_mode is not PerformanceValidationMode.DISABLED
            and self._baseline_backend is not None
            and self._baseline_result is not None
            and (
                best is None
                or (
                    self._performance_validation_mode is PerformanceValidationMode.ENABLED
                    and not self._is_better(best.result, self._baseline_result)
                )
            )
        )
        if use_baseline:
            if best is not None and best.backend.is_active:
                best.backend.deactivate()
            reason = (
                "no user backend succeeded"
                if best is None
                else f"best user backend ({self._fmt_result(best.result)}) did not beat baseline"
            )
            log(
                "ℹ️ Falling back to TorchEager baseline (%s): %s",
                self._fmt_result(self._baseline_result),
                reason,
                sink=self._sink,
            )
            return _TuneCandidate(
                backend=self._baseline_backend,
                result=self._baseline_result,
            )
        if best is None:
            log(
                "ℹ️ No correct backend found. Backends considered: %s",
                ", ".join([b.describe() for b in self._backends]),
                sink=self._sink,
            )
            raise RuntimeError("No correct backend found")
        return best

    def _post_tune(self, backend: Backend | None, name: str, graph_spec: GraphSpec, samples: SampleStore):
        """Emits a speedup line after tuning completes."""
        super()._post_tune(backend, name, graph_spec, samples)
        if backend is None:
            return
        result = next(
            (r for r in self.perf_validation_results if r.backend_description == backend.describe()),
            None,
        )
        if result is None:
            if backend is self._baseline_backend:
                self._log_baseline_selected(backend)
            return
        detail = f"{format(result.baseline_metric, self._value_fmt)} → {self._fmt(result.metric)}"
        msg_short = fmt_speedup_msg(result.speedup, detail, name, backend.describe())
        if self._logger.isEnabledFor(logging.INFO):
            log(msg_short, sink=self._sink)
        else:
            msg_full = f"[AITune] {msg_short}"
            log(msg_full, sink=self._logger.warning)

    def _log_baseline_selected(self, backend: Backend) -> None:
        """Emit an explicit message when the TorchEager baseline is the selected backend."""
        value = f" ({self._fmt_result(self._baseline_result)})" if self._baseline_result is not None else ""
        msg = f"ℹ️ Baseline was selected: {backend.describe()}{value}"
        if not self._logger.isEnabledFor(logging.INFO):
            return
        log(msg, sink=self._sink)

    def _get_graph_profiling_config(self, graph_spec: GraphSpec) -> ProfilingConfig:
        """Use the same logical input bounds as export-sample preparation."""
        shared_range = graph_spec.batch_size_range() if graph_spec.input_spec.has_batch_axis() else None
        min_batch_size, max_batch_size = shared_range or (1, 1)
        return self._get_profiling_config(
            batching=shared_range is not None and max_batch_size > 1,
            min_batch_size=min_batch_size,
            max_batch_size=max_batch_size,
        )

    def _get_profiling_config(self, batching: bool, min_batch_size: int, max_batch_size: int) -> ProfilingConfig:
        """Keep sweep candidates inside the shared logical range, falling back to its maximum."""
        batch_sizes = sorted({
            batch_size
            for batch_size in self.profiling_config.batch_sizes
            if min_batch_size <= batch_size <= max_batch_size
        })
        return replace(
            self.profiling_config,
            batch_sizes=batch_sizes or [max_batch_size],
            batching=batching,
        )

    def _describe_parts(self) -> list[str]:
        """Returns the parts of the description."""
        return [
            f"name: {self._title}",
            f"description: {self._description}",
            "backends:",
            *[f"  {backend.describe()}" for backend in self._backends],
        ]
