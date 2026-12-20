---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# Microbenchmarks

Measure CPU graph matching, tensor flattening, input preparation, output reconstruction, and restoration overhead.
The retention cases include a small CPU cache update. The other cases exclude model execution.
Use the [generation benchmarks](../generation/README.md) to measure end-to-end inference.

The shared-dimension benchmark measures repeated `GraphSpec.batch_size_range()` calls
for 1, 8, and 32 cache layers. It excludes recording and the first lookup that builds
the graph's index of shared axes.

Run from the repository root:

```bash
python -m pytest -q -s -n 0 tests/benchmarks/micro \
    -o junit_family=legacy \
    --junitxml=microbenchmark-results.xml
```

Compare matching cases on the same idle machine and software environment, without
coverage. Results include repeated samples, medians, and environment details.
Timings use microseconds per call unless stated otherwise. There are no latency thresholds.

CI runs the **Microbenchmarks** job and uploads the `microbenchmark-results` artifact.

## Forward and hook replacement

Run the [wrapper benchmark](torch/module/test_forward_hook_replacement.py) separately with

```bash
python -m pytest -q -s -n 0 tests/benchmarks/micro/torch/module/test_forward_hook_replacement.py
```

`replace_forward_and_hooks` measures one round trip from the AITune proxy to the original
forward method and back, including saving, clearing and restoring the hook dictionaries.
The timer excludes hook callbacks, graph matching, model execution and backend dispatch.
Use the no-hook case to measure the fixed cost. Compare it with one and eight pairs of
pre-forward and forward hooks under the same garbage collection setting.

## Decode sample retention

Run the [six retention cases](torch/module/test_decode_retention.py) with

```bash
python -m pytest -q -s -n 0 tests/benchmarks/micro/torch/module/test_decode_retention.py \
    -o junit_family=legacy --junitxml=retention-results.xml
```

Each case starts with 128 cached tokens and records 31 or 63 single-token calls. All cases
use a Transformers 5 `DynamicCache` with 16 layers, batch one, and two BF16 heads of width
16 per layer. These reduced dimensions keep CPU CI small. Absolute storage and timing
results depend on the cache dimensions and filesystem.

| Policy | Saved calls | Maximum-length input for profiling |
| --- | --- | --- |
| `first` | First only, explicit limit of one | Resized first call |
| `auto` | First and final, the default | Recorded final call |
| `all` | Every step | Recorded final call |

The recorder receives no advance notice of the final step. For this growing cache, `auto`
writes the first snapshot to disk and replaces the latest snapshot in memory. The recording
time includes writing the final snapshot when the benchmark requests the samples.

Compare medians across five requests after one warmup, in milliseconds per request.

- `recording` includes recording all calls, growing the cache, and writing retained snapshots.
- `stored_bytes` reports the total serialized sample file sizes in bytes.
- `preparation` includes loading and selecting both shape boundaries and any required resizing.
- `eager_warmup` loads each retained sample once and runs the cache update through
  `TorchEagerBackend`. This measures CPU replay with the filesystem cache available.
  Backend construction, Inductor compilation, and GPU execution are excluded.

## Cache overhead

Run just the [cache cases](torch/module/test_cache_overhead.py) with
`python -m pytest -q -s -n 0 tests/benchmarks/micro/torch/module/test_cache_overhead.py`.
Each case runs with cyclic garbage collection both enabled and disabled.

| Timings | What to compare |
| --- | --- |
| `cache_metadata`, `flat_metadata` | Build strict input metadata from the cache or a tuple containing the same tensors. |
| `graph_lookup` | Look up a previously hashed key in the recorded graph table. This excludes metadata construction. |
| `graph_match` | Build the dispatch key from live inputs and look up the graph, including the first hash and comparison. Use this to compare matching costs across revisions. |
| `flatten_tensors`, `prepare_inputs` | Compare extracting tensor references with extraction plus layout handling. |
| `restore_outputs` | Replay fixed tensor results into a separate caller-owned cache and reconstruct the output. |

### Transformers DynamicCache

These cases require Transformers 5 and the enabled AITune integration. Compare 1 and 32 layers.
Prefill starts with an empty cache. `new_cache_and_restore` creates a fresh cache on each call so
replay always adds the same number of layers. `new_cache` measures construction alone.

Decode starts with 32 tokens per layer. Compare contiguous and strided key/value tensors with
identical shapes. In `decode-aliased`, both fields in each layer reference the same strided view.
`apply_input_layout` measures the graph's layout handling on already flattened inputs, including
alias detection. `make_contiguous` calls PyTorch directly on every input, so it copies shared
views twice. Compare `prepare_inputs` across revisions for the full cost including flattening.
Restoration reuses fixed 33-token results, keeping the workload bounded across repetitions.

Use `cache_metadata` to measure recording, which collects complete shape information.
Dispatch reads tensor ranks and the current cache layout. Its cost is included in `graph_match`.

### Ring buffer

The recorded update writes two frames across the end of a 5-frame or 4,096-frame buffer.
Compare `copy_frames` (a direct tensor copy), `restore_outputs` (copy back into the existing tensor),
and `replace_frames` (install the returned tensor). The write itself runs before timing.

The measurements overlap. For example, `prepare_inputs` includes flattening. Compare individual
operations across runs without adding their medians together.
