# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Measure in-process memory use during transfers, ONNX export and multi-graph tuning.

Each scenario runs in one process. RSS covers the Python process. Device
usage includes native runners and other GPU users. Both peaks are sampled
every 10 ms and can miss short allocations. PyTorch also provides allocator
high-water marks. All memory values are MiB. See the microbenchmark README
for standalone comparisons on an idle GPU.
"""

import argparse
import json
import os
import platform
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from statistics import median

import psutil
import pytest
import torch
from torch import nn

if __name__ == "__main__":
    # Measure the checkout in the working directory when running this file from another branch.
    sys.path.insert(0, str(Path.cwd()))

import aitune.torch as ait
from aitune.torch.backend import Backend, TorchInductorAotBackend
from aitune.torch.config import config
from aitune.torch.libs.exporting import ONNXExporter, TorchExporter
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module.wrapper_module import ModuleState
from aitune.torch.module_registry import MODULE_REGISTRY
from aitune.torch.utils.module import move_module_to_device
from tests.toy_backends import BuildFailsBackend
from tests.utilities.helpers import make_recorded_graph_spec

_SCENARIOS = ("transfer", "torch-export", "dynamo", "legacy", "failed-export", "graphs", "fallback")
_MIB = 1024**2
_PROCESS = psutil.Process()


def _snapshot() -> dict[str, float]:
    free, total = torch.cuda.mem_get_info()
    return {
        "rss": _PROCESS.memory_info().rss / _MIB,
        "device": (total - free) / _MIB,
        "allocated": torch.cuda.memory_allocated() / _MIB,
        "reserved": torch.cuda.memory_reserved() / _MIB,
    }


def _sample_peaks(stop: threading.Event, device: int) -> dict[str, float]:
    # CUDA's current device is thread-local.
    with torch.cuda.device(device):
        peaks = _snapshot()
        while not stop.wait(0.01):
            for key, value in _snapshot().items():
                peaks[key] = max(peaks[key], value)
    return peaks


@contextmanager
def _measure(rows: dict[str, dict[str, float]], label: str) -> Generator[None, None, None]:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = _snapshot()
    stop = threading.Event()
    with ThreadPoolExecutor(max_workers=1) as pool:
        sampler = pool.submit(_sample_peaks, stop, torch.cuda.current_device())
        begin = time.perf_counter()
        try:
            yield
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            end = _snapshot()
        finally:
            stop.set()
        peaks = sampler.result()
    peaks["allocated"] = torch.cuda.max_memory_allocated() / _MIB
    peaks["reserved"] = torch.cuda.max_memory_reserved() / _MIB
    rows[label] = {"seconds": elapsed}
    for key, value in start.items():
        rows[label][f"{key}_start"] = value
        rows[label][f"{key}_peak"] = max(value, end[key], peaks[key])
        rows[label][f"{key}_end"] = end[key]
        rows[label][f"{key}_change"] = end[key] - value


def _transfer(rows: dict[str, dict[str, float]], weight_mib: int, device: torch.device) -> None:
    # Many allocations exercise heap reuse. A single large allocation may be
    # returned to the OS automatically as soon as the tensor dies.
    model = nn.ModuleList(nn.Linear(512, 512, bias=False) for _ in range(weight_mib))
    for iteration in range(1, 11):
        with _measure(rows, f"to-cuda/{iteration}"):
            move_module_to_device(model, device)
        assert all(parameter.device == device for parameter in model.parameters())
        with _measure(rows, f"to-cpu/{iteration}"):
            move_module_to_device(model, "cpu")
        assert all(parameter.device.type == "cpu" for parameter in model.parameters())


class FailingProjection(nn.Linear):
    """Leave a host copy in a failed trace so a retained exception can keep it alive."""

    def __init__(self, *args, **kwargs) -> None:
        """Initialize the projection before tracing.

        Args:
            *args: Positional arguments for nn.Linear.
            **kwargs: Keyword arguments for nn.Linear.
        """
        super().__init__(*args, **kwargs)
        self.staged: weakref.ReferenceType[torch.Tensor] | None = None

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002 - match nn.Linear.forward
        if torch.jit.is_tracing():
            staged = self.weight.detach().cpu()
            self.staged = weakref.ref(staged)
            raise RuntimeError(f"Injected export failure after staging {staged.numel()} elements")
        return super().forward(input)


def _torch_export(rows: dict[str, dict[str, float]], weight_mib: int, device: torch.device) -> None:
    """Compare tracing peaks with the same CUDA weights and inputs.

    Args:
        rows: Measurements for each capture.
        weight_mib: Size of the projection weights in MiB.
        device: CUDA target for both modes.
    """
    model = nn.Linear(4096, 64 * weight_mib, bias=False, device=device).eval()
    value = torch.randn(2, 4096, device=device)
    sample = ((value,), {})
    spec = make_recorded_graph_spec(model, sample)
    expected = model(value)
    for iteration in range(1, 6):
        for strict, label in ((True, "strict"), (False, "non-strict")):
            with _measure(rows, f"{label}/{iteration}"):
                result = TorchExporter(strict=strict).export(model, sample, spec, device=device)
            torch.testing.assert_close(result.exported_program.module()(value), (expected,))
            del result


def _export(
    rows: dict[str, dict[str, float]], scenario: str, weight_mib: int, directory: Path, device: torch.device
) -> None:
    projection = FailingProjection if scenario == "failed-export" else nn.Linear
    model = projection(4096, 64 * weight_mib, bias=False, device=device).eval()
    sample = ((torch.randn(2, 4096, device=device),), {})
    spec = make_recorded_graph_spec(model, sample)
    path = directory / f"{scenario}.onnx"
    exporter = ONNXExporter(path, use_dynamo=scenario == "dynamo")
    for iteration in range(1, 6):
        label = f"{scenario}/{iteration}"
        if isinstance(model, FailingProjection):
            model.staged = None
            with _measure(rows, label):
                with pytest.raises(RuntimeError, match="Injected export failure") as failure:
                    exporter.export(model, sample, spec, device=device)
            # Keep the error available for diagnostics through the end measurement.
            assert model.staged is not None, "The failed trace did not record a staged tensor"
            rows[label]["staged_live"] = weight_mib if model.staged() is not None else 0
            del failure
            assert not path.exists()
        else:
            # Start each measurement on CUDA, including when the previous export offloaded the model.
            if model.weight.device != device:
                move_module_to_device(model, device)
            with _measure(rows, label):
                exporter.export(model, sample, spec, device=device)
            assert path.stat().st_size > 0


class MeasuredStrategy(ait.OneBackendStrategy):
    """Record memory before the next build can reuse the previous runner's space."""

    def __init__(
        self, backend: Backend, rows: dict[str, dict[str, float]], label: str, runners: list[weakref.ReferenceType]
    ):
        super().__init__(backend)
        self.enable_performance_validation(False)
        self.enable_find_max_batch_size(False)
        self.rows = rows
        self.label = label
        self.runners = runners

    def tune(self, *args, **kwargs) -> Backend:
        torch.cuda.synchronize()
        metrics = {f"{key}_end": value for key, value in _snapshot().items()}
        metrics["runners_live"] = sum(ref() is not None for ref in self.runners)
        self.rows[self.label] = metrics
        backend = super().tune(*args, **kwargs)
        # Track the package itself. The backend remains reachable for reactivation.
        assert isinstance(backend, TorchInductorAotBackend) and backend._runner is not None
        self.runners.append(weakref.ref(backend._runner))
        torch.cuda.synchronize()
        metrics["device_active"] = _snapshot()["device"]
        return backend


def _tune(rows: dict[str, dict[str, float]], scenario: str, weight_mib: int, device: torch.device) -> None:
    fallback = scenario == "fallback"
    model = nn.Linear(4096, 64 * weight_mib, bias=False, device=device).eval()
    value = torch.randn(2, 4096, device=device)
    expected = model(value)
    runners: list[weakref.ReferenceType] = []
    wrapped = ait.Module(
        model,
        scenario,
        strategies=[
            MeasuredStrategy(TorchInductorAotBackend(), rows, f"{scenario}/before-1", runners),
            MeasuredStrategy(
                BuildFailsBackend(torch.OutOfMemoryError) if fallback else TorchInductorAotBackend(),
                rows,
                f"{scenario}/before-2",
                runners,
            ),
            MeasuredStrategy(TorchInductorAotBackend(), rows, f"{scenario}/before-3", runners),
        ],
    )

    def pipeline(x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return wrapped(x), wrapped(x[:, None]), wrapped(x[:, None, None])

    with _measure(rows, scenario):
        ait.tune(pipeline, list(value.unbind()), batch_sizes=[2], device=value.device, ignore_failing_modules=fallback)
    rows[scenario]["runners_live"] = sum(ref() is not None for ref in runners)
    assert len(wrapped.graph_specs) == 3
    assert f"{scenario}/before-2" in rows
    if fallback:
        assert f"{scenario}/before-3" not in rows
        assert wrapped.state == ModuleState.PASSTHROUGH
    else:
        assert isinstance(wrapped.module, TunedModule)
        assert [type(backend) for backend in wrapped.module.backends.values()] == [TorchInductorAotBackend] * 3
    torch.testing.assert_close(
        pipeline(value), (expected, expected[:, None], expected[:, None, None]), rtol=1e-4, atol=1e-5
    )


@torch.no_grad()
def _run(scenario: str, weight_mib: int, directory: Path, device: torch.device) -> dict[str, dict[str, float]]:
    rows: dict[str, dict[str, float]] = {}
    with torch.random.fork_rng(devices=[device]):
        torch.manual_seed(0)
        if scenario == "transfer":
            _transfer(rows, weight_mib, device)
        elif scenario == "torch-export":
            _torch_export(rows, weight_mib, device)
        elif scenario in {"graphs", "fallback"}:
            _tune(rows, scenario, weight_mib, device)
        else:
            _export(rows, scenario, weight_mib, directory, device)
    _summarize(rows, scenario)
    return rows


def _summarize(rows: dict[str, dict[str, float]], scenario: str) -> None:
    """Summarize resident memory after warmup and the memory released between builds.

    Args:
        rows: Measurements for this scenario, updated in place.
        scenario: Workload that produced the measurements.
    """
    if scenario in {"graphs", "fallback"}:
        graph_count = 3 if scenario == "graphs" else 2
        for index in range(1, graph_count):
            current = rows[f"{scenario}/before-{index}"]
            following = rows[f"{scenario}/before-{index + 1}"]
            current["device_released"] = current["device_active"] - following["device_end"]
        return

    phases = {"transfer": ("to-cuda", "to-cpu"), "torch-export": ("strict", "non-strict")}.get(scenario, (scenario,))
    for phase in phases:
        samples = [row for label, row in rows.items() if label.startswith(f"{phase}/")]
        # Keep iteration 1 separately so a persistent allocation on the first export is visible.
        rows[f"{phase}/steady"] = {key: median(sample[key] for sample in samples[1:]) for key in samples[0]}


def _settings(scenario: str, weight_mib: int) -> dict[str, str | int]:
    """Return the configuration that must match when comparing runs.

    Args:
        scenario: Workload to measure.
        weight_mib: Size of the model weights in MiB.

    Returns:
        Model size, hardware and software versions.
    """
    return {
        "scenario": scenario,
        "weight_mib": weight_mib,
        "gpu": torch.cuda.get_device_name(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "onnx": version("onnx"),
        "onnxscript": version("onnxscript"),
    }


def _report(rows: dict[str, dict[str, float]], baseline: dict[str, dict[str, float]] | None = None) -> None:
    columns = (
        "rss_peak",
        "rss_end",
        "rss_change",
        "device_peak",
        "device_end",
        "device_change",
        "device_active",
        "device_released",
        "runners_live",
        "allocated_peak",
        "allocated_end",
        "allocated_change",
        "reserved_end",
        "staged_live",
        "seconds",
    )
    print("Change from baseline (MiB and seconds)" if baseline else "Measurements (MiB and seconds)")
    print(f"{'phase':<18}", *(f"{key:>14}" for key in columns))
    for label, metrics in rows.items():
        fields = []
        for key in columns:
            if key not in metrics:
                fields.append(f"{'-':>14}")
            elif baseline:
                fields.append(f"{metrics[key] - baseline[label][key]:+14.3f}")
            else:
                fields.append(f"{metrics[key]:14.3f}")
        print(f"{label:<18}", *fields)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Memory lifecycle measurements require CUDA")
@pytest.mark.parametrize("scenario", _SCENARIOS)
def test_memory_lifecycle(scenario: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, record_property) -> None:
    """Report each workload without enforcing hardware-dependent memory thresholds.

    Args:
        scenario: Operation to measure.
        tmp_path: Isolated directory for reports and exports.
        monkeypatch: Enable production garbage collection during measurement.
        record_property: JUnit property writer for samples and environment details.
    """
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    monkeypatch.setattr(config, "_tuning_data_output_path", tmp_path / "tuning-report.json")
    weight_mib = 64
    settings = _settings(scenario, weight_mib)
    record_property(
        "benchmark_environment", {**settings, "commit": os.getenv("GITHUB_SHA"), "runner": os.getenv("RUNNER_NAME")}
    )
    rows = _benchmark(scenario, weight_mib, tmp_path)
    record_property("memory_lifecycle", json.dumps(rows))
    _report(rows)


def _benchmark(scenario: str, weight_mib: int, directory: Path) -> dict[str, dict[str, float]]:
    """Release registered runners between independent scenarios."""
    rows = {}
    device = torch.device("cuda", torch.cuda.current_device())
    for name in _SCENARIOS if scenario == "all" else (scenario,):
        try:
            rows.update(_run(name, weight_mib, directory, device))
        finally:
            for module in MODULE_REGISTRY.modules.values():
                module.deactivate()
            MODULE_REGISTRY.clear()
    return rows


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("all", *_SCENARIOS), default="all")
    parser.add_argument("--weight-mib", type=int, default=64)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--baseline", type=Path)
    args = parser.parse_args()
    if args.weight_mib < 1:
        parser.error("--weight-mib must be positive")
    settings = _settings(args.scenario, args.weight_mib)
    baseline = json.loads(args.baseline.read_text()) if args.baseline else None
    if baseline and baseline["settings"] != settings:
        parser.error(f"Baseline settings {baseline['settings']} differ from {settings}")
    print(f"Measuring {ait.__file__} with {settings}")
    with tempfile.TemporaryDirectory() as directory:
        config.cache_dir = Path(directory) / "cache"
        config.tuning_data_output_path = Path(directory) / "tuning-report.json"
        rows = _benchmark(args.scenario, args.weight_mib, Path(directory))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps({"settings": settings, "rows": rows}, indent=2) + "\n")
    _report(rows)
    if baseline:
        _report(rows, baseline["rows"])


if __name__ == "__main__":
    _main()
