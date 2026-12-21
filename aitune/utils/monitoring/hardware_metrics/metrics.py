# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Metrics providers for hardware metrics."""

import atexit
import sys
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import psutil
import torch
from pynvml import (
    nvmlDeviceGetCount,
    nvmlDeviceGetHandleByIndex,
    nvmlDeviceGetMemoryInfo,
    nvmlDeviceGetPowerUsage,
    nvmlDeviceGetUtilizationRates,
    nvmlInit,
    nvmlShutdown,
)


class AbstractHardwareMetricProvider(ABC):
    """Abstract base class for hardware metric providers."""

    @abstractmethod
    def get_metrics(self) -> dict[str, Any]:
        """Gets the metrics."""
        return {}


class HostMetricProvider(AbstractHardwareMetricProvider):
    """Host metric provider."""

    def get_metrics(self) -> dict[str, Any]:
        """Gets the metrics."""
        cpu_percent = psutil.cpu_percent()
        memory = psutil.virtual_memory()
        metrics = {
            "host_cpu_percent": cpu_percent,
            "host_memory_used": memory.used,
            "host_memory_free": memory.available,
            "process_rss": psutil.Process().memory_info().rss,
        }
        if sys.platform == "linux":
            metrics.update(_linux_memory_metrics())
        return metrics


class TorchMetricProvider(AbstractHardwareMetricProvider):
    """Torch metric provider."""

    def get_metrics(self) -> dict[str, Any]:
        """Gets the metrics."""
        metrics = {
            "torch_allocated": torch.cuda.memory_allocated(),
            "torch_reserved": torch.cuda.memory_reserved(),
        }
        host_stats = getattr(torch.cuda, "host_memory_stats", None)
        if host_stats is not None and torch.cuda.is_initialized():
            pinned = host_stats()
            # PyTorch renamed the host allocator counters across supported versions.
            if "active_bytes.current" in pinned:
                metrics["torch_pinned_active"] = pinned["active_bytes.current"]
                metrics["torch_pinned_reserved"] = pinned["allocated_bytes.current"]
            elif "reserved_bytes.current" in pinned:
                metrics["torch_pinned_active"] = pinned["allocated_bytes.current"]
                metrics["torch_pinned_reserved"] = pinned["reserved_bytes.current"]
        return metrics


class NvmlMetricProvider(AbstractHardwareMetricProvider):
    """Nvml metric provider."""

    def __init__(self):
        """Initializes the NvmlMetricProvider."""
        nvmlInit()
        self.handles = [nvmlDeviceGetHandleByIndex(i) for i in range(nvmlDeviceGetCount())]
        self._closed = False
        atexit.register(self.close)

    def get_metrics(self) -> dict[str, Any]:
        """Gets the metrics."""
        metrics = {}
        for index, handle in enumerate(self.handles):
            memory_info = nvmlDeviceGetMemoryInfo(handle)
            utilization = nvmlDeviceGetUtilizationRates(handle)
            # NVML returns power in milliwatts (mW). Convert to watts: power_W = power_mW / 1000
            power_usage_milliwatts = nvmlDeviceGetPowerUsage(handle)
            metrics[f"cuda:{index}_memory_used"] = memory_info.used
            metrics[f"cuda:{index}_memory_free"] = memory_info.free
            metrics[f"cuda:{index}_memory_total"] = memory_info.total
            metrics[f"cuda:{index}_utilization"] = utilization.gpu
            metrics[f"cuda:{index}_power_usage_milliwatts"] = power_usage_milliwatts
        return metrics

    def close(self):
        """Closes the NvmlMetricProvider."""
        if self._closed:
            return
        self._closed = True
        self.handles = []
        nvmlShutdown()


def _linux_memory_metrics() -> dict[str, int]:
    """Distinguish process RSS from cgroup v2 charges such as cached ONNX files.

    Returns:
        Available counters in bytes. Containers may hide procfs or cgroup files.
    """
    metrics = {}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in {"RssAnon", "RssFile"}:
                name = "process_rss_anon" if key == "RssAnon" else "process_rss_file"
                metrics[name] = int(value.split()[0]) * 1024
        for entry in Path("/proc/self/cgroup").read_text().splitlines():
            if not entry.startswith("0::/"):
                continue
            group = Path(entry.removeprefix("0::/"))
            if ".." in group.parts:
                continue
            path = Path("/sys/fs/cgroup") / group / "memory.stat"
            for line in path.read_text().splitlines():
                key, value = line.split()
                if key in {"anon", "file"}:
                    metrics[f"cgroup_{key}"] = int(value)
    except (OSError, ValueError):
        # Optional OS counters should never prevent the other providers from reporting.
        return metrics
    return metrics
