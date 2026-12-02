# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Performance validation mixin for tune strategy."""

import logging
import shutil
import traceback
from dataclasses import dataclass, replace
from pathlib import Path

import torch
import torch.nn as nn

from aitune.torch.backend.backend import Backend
from aitune.torch.distributed import coordinator
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_store import SampleStore
from aitune.torch.task.find_max_batch_size import find_max_throughput_for_backend
from aitune.torch.task.profiling import (
    ProfilingConfig,
)
from aitune.torch.tune_data.reporting import report_backend_metric, report_graph_baseline_metric
from aitune.torch.tune_strategy.formatting import fmt_speedup_comparison, fmt_speedup_msg, fmt_speedup_msg_short
from aitune.torch.tune_strategy.performance_validation import PerformanceValidationMode
from aitune.torch.tune_strategy.tune_strategy import TuneStrategy
from aitune.torch.utils.module import get_default_backend_for_module
from aitune.utils.logging import log


@dataclass
class PerformanceValidationMixinResult:
    """Throughput and speedup result for a single backend."""

    backend_description: str
    throughput: float
    baseline_throughput: float
    speedup: float
    passed: bool


class PerformanceValidationMixin(TuneStrategy):
    """TuneStrategy mixin that validates each backend against a TorchEager throughput baseline.

    Unless performance validation is disabled, profiles TorchEager during _pre_tune with the strategy profiling
    config narrowed to the resolved batch size (from graph_spec.get_max_batch_size() when a batch axis is
    recognized, or the recorded logical batch size otherwise) to establish a baseline.
    For every candidate backend, profiles with the same task-local profiling config and appends a
    PerformanceValidationMixinResult. In enabled mode, backends with speedup below the configured threshold
    are rejected. Diagnostic mode records the same results without affecting backend selection.

    Note:
        min_speedup_threshold_percent defaults to 1.0, requiring a measurable 1% speedup in enabled mode.
        Performance validation is enabled by default.
    """

    def __init__(
        self,
        *args,
        min_speedup_threshold_percent: float = 1.0,
        **kwargs,
    ):
        """Initialize performance validation defaults.

        Args:
            *args: Positional arguments forwarded through cooperative multiple inheritance.
            min_speedup_threshold_percent: Required relative speedup, in percent, in enabled mode.
                Defaults to 1.0.
            **kwargs: Keyword arguments forwarded through cooperative multiple inheritance.
        """
        super().__init__(*args, **kwargs)
        self._performance_validation_mode = PerformanceValidationMode.ENABLED
        self.min_speedup_threshold_percent = min_speedup_threshold_percent
        self.perf_validation_results: list[PerformanceValidationMixinResult] = []
        self._baseline_throughput: float | None = None
        self._baseline_backend: Backend | None = None
        self._resolved_batch_size: int | None = None
        self._use_batching: bool = True

    def enable_performance_validation(
        self, mode: PerformanceValidationMode | str | bool = PerformanceValidationMode.ENABLED
    ) -> "PerformanceValidationMixin":
        """Set how eager-baseline performance data affects backend selection.

        Args:
            mode: ``ENABLED`` applies the eager comparison as a selection gate, ``DIAGNOSTIC`` records the
                comparison without affecting selection, and ``DISABLED`` skips eager-baseline profiling.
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

    def _pre_tune(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        samples: SampleStore,
        device: torch.device,
        cache_dir: Path,
    ):
        """Runs pre-tune setup and profiles TorchEager when performance validation is enabled."""
        super()._pre_tune(module, name, graph_spec, samples, device, cache_dir)
        self.perf_validation_results = []
        self._baseline_throughput = None
        self._baseline_backend = None
        self._resolved_batch_size = None
        self._use_batching = True

        if self._performance_validation_mode is PerformanceValidationMode.DISABLED:
            log("⚠️ Performance validation against eager baseline is disabled.", sink=self._sink)
            return

        if self._performance_validation_mode is PerformanceValidationMode.DIAGNOSTIC:
            log(
                "ℹ️ Performance validation is diagnostic-only; eager comparison will not affect backend selection.",
                sink=self._sink,
            )

        log("🔄 Profiling eager baseline...please wait", sink=self._sink)

        self._use_batching = graph_spec.has_batch_axis()
        self._resolved_batch_size = (
            graph_spec.get_max_batch_size(normalized=True)
            if self._use_batching
            else (graph_spec.input_spec.recorded_batch_size or 1)
        )

        profiling_cfg = self._profiling_config_for_batch_size(self._resolved_batch_size, batching=self._use_batching)

        baseline_cache_dir = cache_dir / "perf_validation_baseline"
        shutil.rmtree(baseline_cache_dir, ignore_errors=True)
        baseline_cache_dir.mkdir(parents=True)
        backend = get_default_backend_for_module(module)
        local_error: Exception | None = None
        batch_size = None
        throughput = None
        try:
            with coordinator.raise_if_any_rank_fails("Building performance validation baseline"):
                backend = backend.build(module, graph_spec, samples, device, baseline_cache_dir)
            batch_size, throughput, _ = find_max_throughput_for_backend(
                backend, name, graph_spec, samples, profiling_cfg
            )
        except Exception as e:
            local_error = e
            error_log = self._log_file(baseline_cache_dir, "error.log")
            error_log.write_text("".join(traceback.format_exception(e)))

        if not coordinator.outcome(local_error).succeeded:
            if backend.is_active:
                backend.deactivate()
            log(
                "⚠️ Performance validation baseline failed (log: %s), performance check skipped",
                self._log_file(baseline_cache_dir, "error.log"),
                sink=self._sink,
            )
            return

        if batch_size is None or throughput is None:
            raise RuntimeError("Performance validation baseline succeeded on all ranks but produced no result")
        self._baseline_throughput = throughput
        self._baseline_backend = backend
        report_graph_baseline_metric("throughput", throughput)
        log(
            "📊 Eager baseline: batch size=%s, throughput=%.2f samples/s",
            batch_size,
            throughput,
            sink=self._sink,
        )

    def _build_validate_and_check_perf(
        self,
        backend: Backend,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        samples: SampleStore,
        device: torch.device,
        cache_dir: Path,
        *,
        raise_on_failure: bool = False,
    ) -> Backend | None:
        """Build, correctness-validate, then profile and check throughput against baseline.

        Returns the built backend, or None when correctness fails
        (raise_on_failure=False) or performance check rejects it
        (speedup below threshold).
        """
        built = self._build_and_validate_backend(
            backend, module, name, graph_spec, samples, device, cache_dir, raise_on_failure=raise_on_failure
        )
        if built is None:
            return None

        if (
            self._performance_validation_mode is PerformanceValidationMode.DISABLED
            or self._baseline_throughput is None
            or self._resolved_batch_size is None
        ):
            return built

        description = backend.describe()
        profiling_cfg = self._profiling_config_for_batch_size(self._resolved_batch_size, batching=self._use_batching)

        local_error: Exception | None = None
        batch_size = None
        throughput = None
        try:
            batch_size, throughput, _ = find_max_throughput_for_backend(built, name, graph_spec, samples, profiling_cfg)
        except Exception as e:
            local_error = e

        if not coordinator.outcome(local_error).succeeded:
            log("⚠️ Performance profiling failed for %s, performance check skipped", description, sink=self._sink)
            return built

        if batch_size is None or throughput is None:
            raise RuntimeError(f"Performance profiling of {description} succeeded on all ranks but produced no result")

        if self._baseline_throughput == 0:
            log("⚠️ Baseline throughput is 0 for %s, performance check skipped", description, sink=self._sink)
            return built

        speedup = throughput / self._baseline_throughput
        passed = speedup >= (1.0 + self.min_speedup_threshold_percent / 100.0)

        report_backend_metric("throughput", description, throughput)
        self.perf_validation_results.append(
            PerformanceValidationMixinResult(
                backend_description=description,
                throughput=throughput,
                baseline_throughput=self._baseline_throughput,
                speedup=speedup,
                passed=passed,
            )
        )

        log(
            "📊 %s: batch size=%s, throughput=%.2f samples/s, speedup=%s",
            description,
            batch_size,
            throughput,
            fmt_speedup_comparison(speedup, passed),
            sink=self._sink,
        )

        if not passed and self._performance_validation_mode is PerformanceValidationMode.ENABLED:
            return None

        return built

    def _profiling_config_for_batch_size(self, batch_size: int, *, batching: bool | None = None) -> ProfilingConfig:
        """Returns the strategy profiling config narrowed to one validation batch size."""
        return replace(
            self.profiling_config,
            batch_sizes=[batch_size],
            batching=self.profiling_config.batching if batching is None else batching,
        )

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

        detail = f"{result.baseline_throughput:.2f} → {result.throughput:.2f} samples/s"
        if self._logger.isEnabledFor(logging.INFO):
            log(fmt_speedup_msg_short(result.speedup, detail), sink=self._sink)
        else:
            log(
                f"[AITune] {fmt_speedup_msg(result.speedup, detail, name, backend.describe())}",
                sink=self._logger.warning,
            )

    def _log_baseline_selected(self, backend: Backend) -> None:
        """Emit an explicit message when the TorchEager baseline is the selected backend."""
        throughput = f" ({self._baseline_throughput:.2f} samples/s)" if self._baseline_throughput is not None else ""
        msg = f"ℹ️ Baseline was selected: {backend.describe()}{throughput}"
        if not self._logger.isEnabledFor(logging.INFO):
            return
        log(msg, sink=self._sink)
