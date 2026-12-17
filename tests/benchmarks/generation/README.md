---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# Autoregressive generation

Use this benchmark to check whether the backend that wins during tuning also runs a growing
KV cache faster. Run on an idle BF16-capable CUDA GPU with the test dependencies installed
and the Transformers 5 integration enabled. No weights or tokenizer downloads are required.

The **Microbenchmarks** CI job runs five backend combinations at two generation lengths
serially after uploading the CPU results.
Open **Run autoregressive generation benchmarks** for the timings or download the
`generation-results` artifact for the JUnit report. To reproduce the run locally, use

```bash
python -m pytest -q -s -n 0 tests/benchmarks/generation \
    -o junit_family=legacy --junitxml=generation-results.xml
```

Compare `jit-jit` with `jit-aot` first. Both use TorchInductor JIT for prefill. Only the decode
backend changes. The other cases are native PyTorch, `aot-aot`, and `auto`. All tuned cases
use `ait.tune()` with batch size one. The two names describe the Inductor build modes in
prefill and decode order. Fixed cases profile one candidate per graph with eager fallback
disabled. The automatic case compares both Inductor candidates per graph and allows eager
fallback. Check the selected backends and candidate results in the console or JUnit properties.

The seeded decoder uses 16 layers, 16 heads of width 128, and a real `DynamicCache`.
Prefill consumes 128 tokens and predicts the first output. Each of the next 31 or 63 predictions
uses the previous greedy token and the same cache. The 32-token case ends with 159 cached
tokens and the 64-token case ends with 191. Each length is tuned separately so the automatic
selection can account for its recorded range of cache lengths.
The model uses a small residual stream and no experts. Its timings describe
the toy workload and cannot establish the cause of a slowdown in a full MoE model.

| Result | What it measures |
| --- | --- |
| `decode_profiles` | Candidate latency in ms from AITune profiling at the recorded shape boundaries, with throughput in samples per second. |
| `independent` | Average ms per step for 31 or 63 calls, each with a separate copy of the same prefilled cache and the same token. Copies are prepared before timing. |
| `stateful` | Average ms per step for 31 or 63 consecutive calls with token feedback and cache growth. |
| `synchronized` | The stateful loop with a CUDA synchronization after every prediction. |
| `generation` | Total ms for a new cache, prefill and 31 or 63 consecutive decode steps. |

Wall times include dispatch and greedy token selection. Each timed region waits for CUDA
at both ends. The benchmark discards three warmups and reports ten samples and their median
without latency thresholds. Compare rankings across cases. The profiler measures backend
calls directly, so subtracting its result from loop timing cannot isolate cache overhead.

The smaller functional test compares logits and each layer's keys and values with eager
incremental decoding. It also checks each greedy prediction against eager attention over
the complete prefix. Run it independently with
`python -m pytest -q tests/functional_ci/test_transformers_dynamic_cache.py -k autoregressive_decode`.
