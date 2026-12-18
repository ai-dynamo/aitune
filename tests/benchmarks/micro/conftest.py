# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write microbenchmark measurements to JSON when a report path is configured."""

import json
import os
from pathlib import Path

import pytest


def pytest_configure(config: pytest.Config) -> None:
    """Collect results once, on the controller when pytest uses workers.

    Args:
        config: Configuration for this pytest process.
    """
    path = os.environ.get("AITUNE_MICROBENCHMARK_RESULTS")
    if path and not hasattr(config, "workerinput"):
        config.pluginmanager.register(_MicrobenchmarkReport(Path(path)))


class _MicrobenchmarkReport:
    """Collect the same per-call measurements that pytest publishes in JUnit."""

    def __init__(self, path: Path) -> None:
        """Start an empty report for this session.

        Args:
            path: Destination for the JSON report.
        """
        self.path = path
        self.benchmarks: dict[str, dict[str, object]] = {}

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        """Keep timings only for cases that pass their correctness checks.

        Args:
            report: Result of one setup, call, or teardown phase.
        """
        if not report.passed:
            self.benchmarks.pop(report.nodeid, None)
            return
        if report.when != "call":
            return

        properties = dict(report.user_properties)
        if "benchmark_environment" not in properties:
            return

        operations = {}
        for name in list(properties):
            if name.endswith("_samples_us"):
                operation = name.removesuffix("_samples_us")
                operations[operation] = {
                    "median_us": properties.pop(f"{operation}_median_us"),
                    "samples_us": properties.pop(name),
                }

        self.benchmarks[report.nodeid] = {
            "environment": properties.pop("benchmark_environment"),
            "operations": operations,
            **properties,
        }

    def pytest_sessionfinish(self, exitstatus: int) -> None:
        """Save the run status so consumers can identify incomplete runs.

        Args:
            exitstatus: Pytest exit code for the whole session.
        """
        results = {"schema_version": 1, "exit_code": exitstatus, "benchmarks": self.benchmarks}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(results, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
