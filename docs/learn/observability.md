---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "Observability"
---

AITune exposes observability through logs, build logs, tuning telemetry, NVTX ranges, and optional hardware metrics. Use these signals to understand which graph was tuned, which backend won, why candidates failed, and how much hardware each phase used.

## Logging level

AITune emits progress messages at **INFO** level (strategy steps, backend selection, build status, validation, etc.). If the root or `aitune` logger is left at its default level (often WARNING), those messages are not shown.

**Enable INFO for better verbosity:**

```python
import logging

logging.basicConfig(level=logging.INFO, force=True)
```

With INFO (or DEBUG for more detail), you will see messages such as:

- Which strategy and backend are running
- Build and validation progress
- Selected backend and high-level timing

## Backend build output

AITune appends backend build and validation diagnostics to `build.log` in each backend's cache
directory. The tuning strategy reports progress, build and validation status, profiling results,
and backend selection separately at INFO level.

To also see logged warnings and errors, including full exception tracebacks for failed candidates,
set this variable before importing AITune.

```bash
export AITUNE_CONSOLE_OUTPUT=1
```

| Backend output | Default console | Console with `AITUNE_CONSOLE_OUTPUT=1` | `build.log` |
|---|---|---|---|
| Logged warnings, errors and exception tracebacks | Hidden | Shown | Saved |
| Backend and library INFO and DEBUG records | Hidden | Hidden | Saved |
| Raw stdout and stderr, including compiler graph dumps | Hidden | Hidden | Saved |

The configured logging level still determines which records are emitted. For example, enable DEBUG
logging before tuning to capture more detail in the build log. AITune redirects native stdout and
stderr at the process level, so unrelated output from other threads can also appear in the file.

## Tuning telemetry

AITune always collects tuning telemetry for each run, graph, and backend attempt. The report includes backend build status, selected backends, and failure information. When performance validation is enabled, it also includes throughput measurements and baseline throughput. See [Performance Validation](../guides/advanced/tuning_workflow.md#performance-validation) for advanced mode configuration.

By default, telemetry is written to:

```text
~/.cache/aitune/tuning_data/report.json
```

Override the path with `AITUNE_TUNING_DATA_PATH`:

```bash
export AITUNE_TUNING_DATA_PATH=/tmp/aitune-report.json
```

or in Python:

```python
import aitune.torch as ait

ait.config.tuning_data_output_path = "/tmp/aitune-report.json"
```

In distributed runs, AITune adds the rank to its default report filename. Paths supplied through the environment,
configuration, or `snapshot_tuning_data(path)` are used exactly as provided, so assign a distinct path on each rank.

You can also snapshot telemetry during a long-running process:

```python
from aitune.torch import snapshot_tuning_data

snapshot_tuning_data()
```

## NVTX and hardware metrics

Set `AITUNE_NVTX_EVENTS=1` to emit NVTX annotations for Nsight Systems. Set `AITUNE_HARDWARE_METRICS=1` to collect GPU/CPU utilization, memory, and power metrics during tuning and annotated inference windows.

Hardware metrics are written to a timestamped CSV file by default. Set `AITUNE_HARDWARE_METRICS_PATH` to choose a fixed output path.

See [Profiling and Hardware Metrics](../guides/advanced/profiling_and_hardware_metrics.md) for the full workflow.

## Runtime attribution

After tuning, `aitune.torch.profile(...)` produces a structured per-run report that measures wall time per run and attributes CPU and device time across both AITune-managed regions and untuned module regions (including method-style entry points like `vae.decode`), with an explicit residual covering time spent outside any region. The profile combines PyTorch Profiler data with AITune wrapper annotations and returns in-memory data plus a Markdown renderer. A raw Chrome trace is written only when you pass an explicit `trace_file`.

```python
import json
from pathlib import Path

import aitune.torch as ait

profile = ait.profile(
    obj=model,
    input_data=inputs,
    trace_file="trace.json",
)

Path("profile.json").write_text(json.dumps(profile.data, indent=2) + "\n")
Path("profile.md").write_text(profile.markdown())
```

See [Performance Profile](../guides/advanced/performance_profile.md) for the full workflow.

## Environment variable reference

| Variable | Purpose |
|----------|---------|
| `AUTOWRAPT_BOOTSTRAP=aitune_enable_jit_tuning` | Enable JIT tuning without adding an import to the target script |
| `AITUNE_CACHE_DIR` | AOT cache directory, defaulting to `~/.cache/aitune` |
| `AITUNE_JIT_CACHE_DIR` | JIT build-artifact and log directory, defaulting to `~/.cache/aitune.jit` |
| `AITUNE_CACHE_MIN_FREE_BYTES` | Minimum free-space warning threshold for cache writes, defaulting to 50 GiB |
| `AITUNE_KERNEL_GENERATION_TIMEOUT` | Maximum time in seconds to wait for kernel generators, defaulting to 21600 (six hours) |
| `AITUNE_CONSOLE_OUTPUT=1` | Show logged backend warnings, errors and full tracebacks on the console |
| `AITUNE_TUNING_DATA_PATH` | Override the tuning telemetry JSON output path |
| `AITUNE_NVTX_EVENTS=1` | Enable NVTX profiling annotations |
| `AITUNE_HARDWARE_METRICS=1` | Collect hardware metrics during annotated regions |
| `AITUNE_HARDWARE_METRICS_PATH` | Override the hardware metrics CSV output path |
| `AITUNE_TRANSFORMERS_INTEGRATION` | Enable or disable Transformers integration, defaulting to enabled |
| `AITUNE_DIFFUSERS_INTEGRATION` | Enable or disable Diffusers integration, defaulting to enabled |
| `AITUNE_INSPECT_DEBUG=1` | Enable verbose AOT inspect traversal diagnostics |
| `AITUNE_INSPECT_DEBUG_RAISE=1` | Raise inspect traversal errors instead of ignoring them |

## Maximum verbosity

For the most visible tuning process:

1. Set the logging level to INFO (or DEBUG) in your script so AITune’s own messages are shown.
2. Set `AITUNE_CONSOLE_OUTPUT=1` for backend warnings and errors. See `build.log` for detailed compiler output.
3. Set `AITUNE_TUNING_DATA_PATH` when you want a predictable telemetry report path.
4. Set `AITUNE_NVTX_EVENTS=1` and `AITUNE_HARDWARE_METRICS=1` for profiling runs.

```bash
export AITUNE_CONSOLE_OUTPUT=1
export AITUNE_TUNING_DATA_PATH=/tmp/aitune-report.json
python your_tuning_script.py
```

```python
import logging

logging.basicConfig(level=logging.INFO, force=True)

# ... your tuning code ...
```

See also `aitune.utils.setup_logging`, `control_output`, and the tuning-data reporting API.
