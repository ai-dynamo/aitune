---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# Microbenchmarks

The CPU cases measure tensor flattening, output reconstruction and restoration
in microseconds per call. The CUDA cases measure memory use during transfers,
export and tuning. They skip when CUDA is unavailable.

Run from the repository root:

```bash
python -m pytest -q -s -n 0 tests/benchmarks/micro \
    -o junit_family=legacy \
    --junitxml=microbenchmark-results.xml
```

Compare matching cases on the same idle machine and software environment without
coverage. The benchmarks report measurements without enforcing latency or memory
thresholds.

CI runs the **Microbenchmarks** job and uploads the `microbenchmark-results` artifact.

## Compare memory use across revisions

Use the same script and Python environment for both checkouts. Start in the
candidate checkout and replace `/path/to/main` with the baseline checkout.
Run one scenario per process to isolate allocator and compiler caches. Repeated
operations within each scenario share a process, including ONNX exports.

```bash
probe="$PWD/tests/benchmarks/micro/torch/test_memory_lifecycle.py"
(cd /path/to/main && python "$probe" --scenario dynamo --output /tmp/aitune-main.json)
python "$probe" --scenario dynamo --baseline /tmp/aitune-main.json --output /tmp/aitune-branch.json
```

The script prints the imported AITune path, absolute measurements and candidate
minus baseline differences. It checks the scenario, weight size, GPU model and
software versions before comparison. Use `--weight-mib` to change the default
64 MiB of weights in both commands. Omitting `--scenario` runs every scenario in order.
Use individual scenarios supported by both checkouts when comparing revisions.

| Scenario | What to compare |
| --- | --- |
| `transfer` | Ten CPU to CUDA round trips. Check RSS after moving to CUDA and device memory after moving back to CPU. |
| `torch-export` | Compare strict and non-strict capture on identical CUDA weights. Subtract `allocated_start` from `allocated_peak` for each mode to estimate additional PyTorch memory. Both programs must match eager. |
| `dynamo`, `legacy` | Five ONNX exports with each exporter. Every measurement starts with weights on CUDA. Compare peak GPU allocation, memory at return and host RSS across revisions. Dynamo offloads weights before ONNX optimization. |
| `failed-export` | Five failed legacy exports. `staged_live` gives the MiB of staged weights still reachable while the exception is held. |
| `graphs` | Three AOTInductor builds. Check the count of earlier runners still alive before each build and device memory released between builds. |
| `fallback` | The second build fails. Check memory after returning to eager inference with the original weights. |

For repeated operations, compare `/1` with `/steady`, the per-metric median of
subsequent iterations. The JSON and JUnit results retain every iteration.
`*_change` is the end value minus the start value within a single operation.
For graph builds, `device_released` is the drop from the active runner to the
start of the next build. Positive values mean memory was freed.

Memory is in MiB and elapsed time is in seconds. RSS measures resident memory
of the Python process. Device usage includes native runtimes and other GPU users.
The sampler checks both every 10 ms and can miss brief peaks. PyTorch reports
its own allocated and reserved peaks directly. Use an idle GPU for comparisons.
