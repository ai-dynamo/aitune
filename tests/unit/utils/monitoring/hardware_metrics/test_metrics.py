# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for hardware metric providers."""

import sys
from pathlib import Path

import pytest
import torch

from aitune.utils.monitoring.hardware_metrics.metrics import (
    HostMetricProvider,
    NvmlMetricProvider,
    TorchMetricProvider,
)


def test_host_metric_provider_get_metrics_has_expected_keys():
    """Test that HostMetricProvider.get_metrics returns expected keys."""
    provider = HostMetricProvider()
    metrics = provider.get_metrics()
    assert "host_cpu_percent" in metrics
    assert "host_memory_used" in metrics
    assert "host_memory_free" in metrics

    # CPU percent should be between 0 and 100
    assert 0 <= metrics["host_cpu_percent"] <= 100

    # Memory values should be positive
    assert metrics["host_memory_used"] >= 0
    assert metrics["host_memory_free"] >= 0
    assert metrics["process_rss"] > 0


@pytest.mark.skipif(sys.platform != "linux", reason="Linux procfs and cgroup v2 counters")
@pytest.mark.parametrize("group", ["worker", "hidden", "unavailable"])
def test_host_metrics_distinguish_process_and_cgroup_memory(group, monkeypatch):
    """Report available counters in bytes when a container hides some memory files.

    Args:
        group: Simulate readable, inaccessible or absent cgroup v2 accounting.
        monkeypatch: Supply fixed procfs and cgroup contents.
    """
    files = {
        "/proc/self/status": "RssAnon: 123 kB\nRssFile: 45 kB\n",
        "/proc/self/cgroup": "0::/jobs/worker\n" if group != "unavailable" else "1:cpu:/jobs/worker\n",
        "/sys/fs/cgroup/jobs/worker/memory.stat": "anon 456789\nfile 234567\n",
    }

    def read_text(path):
        if group == "hidden" and path.name == "memory.stat":
            raise PermissionError(path)
        return files[str(path)]

    monkeypatch.setattr(Path, "read_text", read_text)
    metrics = HostMetricProvider().get_metrics()

    assert metrics["process_rss_anon"] == 123 * 1024
    assert metrics["process_rss_file"] == 45 * 1024
    if group == "worker":
        assert metrics["cgroup_anon"] == 456789
        assert metrics["cgroup_file"] == 234567
    else:
        assert "cgroup_anon" not in metrics
        assert "cgroup_file" not in metrics


@pytest.mark.parametrize(
    "stats",
    [
        pytest.param(None, id="missing-api"),
        pytest.param({}, id="no-counters"),
        pytest.param({"active_bytes.current": 128, "allocated_bytes.current": 512}, id="active-allocated"),
        pytest.param({"allocated_bytes.current": 128, "reserved_bytes.current": 512}, id="allocated-reserved"),
    ],
)
def test_pinned_memory_metrics_across_torch_versions(stats, monkeypatch):
    """Map both PyTorch counter layouts to the same pinned memory measurements.

    Args:
        stats: Host allocator statistics, or None for a missing API.
        monkeypatch: Supply CUDA statistics without a GPU.
    """
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda: 10)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 20)
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    if stats is None:
        monkeypatch.delattr(torch.cuda, "host_memory_stats", raising=False)
    else:
        monkeypatch.setattr(torch.cuda, "host_memory_stats", lambda: stats, raising=False)

    metrics = TorchMetricProvider().get_metrics()

    assert metrics["torch_allocated"] == 10
    assert metrics["torch_reserved"] == 20
    if stats:
        assert metrics["torch_pinned_active"] == 128
        assert metrics["torch_pinned_reserved"] == 512
    else:
        assert "torch_pinned_active" not in metrics
        assert "torch_pinned_reserved" not in metrics


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_torch_metric_provider_get_metrics_has_expected_keys():
    """Test that TorchMetricProvider.get_metrics returns expected keys."""
    provider = TorchMetricProvider()
    metrics = provider.get_metrics()
    assert "torch_allocated" in metrics
    assert "torch_reserved" in metrics

    # Memory values should be non-negative
    assert metrics["torch_allocated"] >= 0
    assert metrics["torch_reserved"] >= 0
    if hasattr(torch.cuda, "host_memory_stats") and torch.cuda.host_memory_stats():
        assert metrics["torch_pinned_reserved"] >= metrics["torch_pinned_active"] >= 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_nvml_metric_provider_get_metrics_has_expected_keys():
    """Test that NvmlMetricProvider.get_metrics returns expected keys for each GPU."""
    provider = NvmlMetricProvider()
    metrics = provider.get_metrics()

    num_gpus = len(provider.handles)
    for i in range(num_gpus):
        assert f"cuda:{i}_memory_used" in metrics
        assert f"cuda:{i}_memory_free" in metrics
        assert f"cuda:{i}_memory_total" in metrics
        assert f"cuda:{i}_utilization" in metrics
        assert f"cuda:{i}_power_usage_milliwatts" in metrics

        assert metrics[f"cuda:{i}_memory_used"] >= 0
        assert metrics[f"cuda:{i}_memory_free"] >= 0
        assert metrics[f"cuda:{i}_memory_total"] >= 0

        # Utilization should be 0-100
        assert 0 <= metrics[f"cuda:{i}_utilization"] <= 100

        # Power usage in milliwatts should be non-negative
        assert metrics[f"cuda:{i}_power_usage_milliwatts"] >= 0
