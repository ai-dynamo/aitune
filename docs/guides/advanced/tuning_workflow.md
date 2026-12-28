---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "Tuning Workflow"
---

This guide provides an in-depth look at AITune's tuning process, explaining how samples are gathered, how modules are tuned, and how strategies and backends work together to optimize your models.

## Overview

The AITune tuning workflow is structured as follows:

1. **Sample Gathering**: Execute the model with different batch sizes to collect metadata
2. **Graph Detection**: Identify unique computational graphs based on input characteristics
3. **Module Tuning**: Optimize each wrapped module sequentially
4. **Strategy Execution**: Apply a tuning strategy to select the best backend
5. **Backend Activation**: Set up the optimized backends for inference

## The Tuning Process

Use separate `AITUNE_CACHE_DIR` values for independent tuning jobs. Overlapping `ait.tune()` calls
on the same cache raise `AITuneUserInputError`. AITune keeps a `.aitune.lock` file in the cache
even after `clear_cache=True`. Distributed ranks share the root lock and take exclusive locks in
their own subdirectories. If hosts share a cache, the filesystem and mount options must support
cross-host `flock` on regular files.

The lock only covers `ait.tune()`, so it does not protect samples recorded
by calling wrapped modules before tuning.

### 1. Sample Gathering Phase

When you call `ait.tune()`, AITune first enters the sample gathering phase:

```python
import aitune.torch as ait

# Wrap your module
module = ait.Module(model, "my_model")

# Tune with different batch sizes
ait.tune(module, dataset, batch_sizes=[1, 2, 4, 8])
```

During this phase:

- The function/model is executed with samples from the dataset
- Each execution uses a different batch size (from `batch_sizes` parameter)
- **Metadata is recorded** for each execution:
  - Input/Output shapes, dtypes, and structure
  - Batch size information (stored in global context)
- Wrapped modules automatically detect and record this metadata

**Key Point**: At least 2 different batch sizes are required to detect batch dimensions. If only one batch size is provided, AITune assumes static shapes.

#### Sample Generation

AITune uses `samples_generator` to iterate through the dataset:

```python
for batch_size, args, kwargs in samples_generator(dataset, batch_sizes, max_num_batches_per_batch_size):
    with global_context:
        global_context.set(BATCH_SIZE_KEY, batch_size)
        with torch.no_grad():
            func(*args, **kwargs)
```

- **`batch_size`**: Current batch size being processed
- **`args`, `kwargs`**: Actual data samples for this batch
- **`max_num_batches_per_batch_size`**: Limits how many model executions are done per batch size (useful to limit large datasets). `None` uses every batch; zero uses none.

The global context tracks the current batch size, allowing wrapped modules to correlate shape changes with batch size changes.

### 2. Graph Detection

As samples are collected, wrapped modules detect unique computational graphs:

```python
# Example: Different input structures create different graphs
x = torch.randn(1, 10)
module(x)  # Graph 0
module(x, mask=True)  # Graph 1 (additional argument)
module(x=x, mask=True)  # Graph 1 (equivalent positional/keyword call)
module(torch.randn(1, 10, 5))  # Graph 2 (different tensor rank)
```

**Graph Identity Rules**:

- The same forward parameters passed positionally or by keyword → same graph
- Additional or omitted parameters may produce different graphs
- Tensors with different ranks → different graphs
- Different tensor shapes but same rank → same graph (dynamic shapes)
- Different non-tensor arguments (in strict mode) → different graphs

Note:

- If strict mode is turned off, only tensor data is taken into account when detecting graphs. The strict mode can be turned off with:

```python
import aitune.torch as ait

ait.config.strict_mode = False  # by default this is turned on.
```

AITune observes every recorded call for graph discovery. By default, it keeps the first input sample per
graph for correctness checks and warmup. A calibrating TensorRT backend can use up to 100 calls per graph
in a separate calibration set. See [Choosing sample limits for calibration](../backends/tensorrt_backend.md#choosing-sample-limits-for-calibration).

Each unique graph is represented by a `GraphSpec` containing:

- **Name**: Unique identifier (e.g., "0", "1", "2")
- **Input Spec**: `SampleMetadata` describing expected inputs
- **Output Spec**: `SampleMetadata` describing expected outputs

**Batch and Dynamic Dimensions**:

After seeing multiple samples, AITune identifies:

- **Batch dimensions** (e.g., `batch0`): Scale proportionally with batch size
- **Dynamic dimensions** (e.g., `dim0`): Vary independently of batch size
- **Static dimensions**: Never change

Example:

```text
# After seeing samples: with batch_size=1 and batch_size=2
tensor[1, 10, 512] # for batch_size=1
tensor[2, 50, 512] # for batch_size=2

# Detected shape are:
tensor['batch0', 'dim1', 512]  # First dim is batch, second is dynamic, third is static
```

See also [Execution Graphs](execution_graphs.md) - in depth explanation of detecting graphs and sample metadata.

### 3. Module-by-Module Tuning

After sample gathering, AITune tunes each wrapped module sequentially:

```python
for module in MODULE_REGISTRY.modules.values():
    # Deactivate other modules to free memory
    for other_module in MODULE_REGISTRY.modules.values():
        if other_module != module:
            other_module.deactivate()

    # Tune this module
    module.tune(device=device, dry_run=dry_run)
```

**Why Sequential?**

- **Memory Management**: Deactivating other modules frees GPU memory for tuning
- **Isolation**: Prevents interference between module optimizations
- **Predictability**: Each module gets full system resources

For each module, each graph is tuned separately, i.e., a strategy is called for data captured for the specific graph only and:

- Strategy tries to build a backend or backends and select the best one
- Each backend is validated against outputs, i.e., tensor shapes, values, NaNs (not a number)
- Strategies also profile a Torch eager baseline and reject or fall back from correct backends that do not beat the
  baseline

In both AOT and JIT tuning, AITune deactivates each selected runner before tuning the next graph
of the same module. It loads the runners together before releasing the original weights. If activation
fails, AITune releases the runners so the original module can run when fallback is enabled.
All selected runners still need to fit together for inference.

For CUDA modules with multiple recorded graphs, automatic selection estimates the cost of one
copy of the module parameters per graph. If that estimate exceeds GPU capacity, the resolver
keeps only backends that use **native weights**, meaning each runner uses the original
module's parameter storage directly. Torch Inductor JIT is currently the only automatic
candidate that qualifies. An automatic `compilation="aot"` request fails resolution in this case
and follows the usual tuning failure policy. Explicit backend lists and pinned backends
remain eligible. Each rank counts its local DTensor shards and the full size of replicated
parameters against its own GPU capacity. If any rank exceeds its capacity, all ranks apply
the same restriction. The estimate excludes activations, workspaces and other modules,
so passing this check does not guarantee that all runners will fit.

Calling `ait.jit_config.resolve_strategy(module)` for inspection is local, so rank zero can
inspect the configuration independently. During AOT and JIT tuning, ranks must agree on
the graph count and finish local graph setup before any rank starts evaluating candidates.

Profiling a JIT candidate can move the original weights back to CUDA. If an AOT backend wins,
AITune moves eligible weights to CPU before reloading its runner. This avoids holding both copies
on the GPU and keeps the original weights available for fallback. Application-managed distributed
placements and tensors marked with `keep_on_device` are preserved.

At INFO level, AITune logs memory in GiB on each source GPU before offloading and after cleanup.
CUDA parameter and buffer sizes describe the module. PyTorch allocated and reserved memory cover
the process, and free GPU memory covers the device. Concurrent allocations can hide a successful
offload in the process totals. A failed memory query logs a warning and the transfer continues.
Enable [hardware metrics](profiling_and_hardware_metrics.md#hardware-metrics) to track usage over time.

#### Export memory

Torch Inductor AOT tries non-strict Torch Export first. Strict tracing can clone real weights.
After a capture failure, AITune retries with strict tracing on CPU or when free GPU memory exceeds
the parameter size. An out-of-memory error ends the attempt immediately. AITune skips the strict
retry if it cannot read GPU memory or the module uses distributed CUDA execution, since one rank's
memory reading cannot establish that the copy fits on every rank. The original weights stay on the
target device through compilation.

TensorRT and ONNX Runtime use non-strict Torch Export for Dynamo ONNX export. AITune captures
the module on its target device, translates the graph to ONNX, then moves eligible weights to CPU
before optimization and serialization. This also applies to TensorRT quantization builds that
use Dynamo. If capture fails, the backend reports the error without retrying strict tracing.
Legacy tracing offloads weights after a successful export. PyTorch's native ONNX shape inference
can retain the original weight storage when it encounters an error, even if export succeeds.
AITune serializes legacy ONNX exports within the process and clears the native constant map after
each attempt. If the installed PyTorch version cannot run this cleanup, AITune logs a warning
and preserves the export result.

Torch Export tracing mode is independent of AITune's graph matching rules. The memory estimate
excludes activations and compiler workspaces, so a build can still run out of memory.

With hardware metrics enabled, compare `process_rss` before and after ONNX export or CPU-to-CUDA
transfers. On Linux, `process_rss_anon` and `process_rss_file` separate anonymous and file-backed
resident pages. Where available, `cgroup_anon` and `cgroup_file` cover the entire cgroup, and
`torch_pinned_active` and `torch_pinned_reserved` describe PyTorch's pinned host allocator.
All memory counters above are in bytes.

### 4. Strategy Execution

The tuning strategy determines which backend(s) to try and how to select the best one. AITune provides five built-in strategies.

#### Performance Validation

AITune validates backend performance against Torch eager by default. Most users should keep this behavior unchanged:
AITune profiles an eager baseline, compares correctness-passing backends against it, and avoids selecting an
optimization that does not improve performance.

Change the performance validation mode only when collecting comparison data, diagnosing backend performance, or
intentionally skipping the eager comparison.

Performance validation has three modes:

| Mode | Eager baseline | Comparison metrics | Effect on backend selection |
|---|---|---|---|
| `ENABLED` (default) | Profiled | Reported when available | Uses the eager comparison as a selection gate when the baseline succeeds. |
| `DIAGNOSTIC` | Profiled | Reported | The comparison is recorded but does not affect selection. |
| `DISABLED` | Skipped | Not reported | Backend selection is independent of eager. |

Configure the mode on a tune strategy:

```python
from aitune.torch import PerformanceValidationMode

strategy.enable_performance_validation(PerformanceValidationMode.DIAGNOSTIC)
```

The method also accepts serialized string values:

```python
strategy.enable_performance_validation("diagnostic")
```

Boolean values remain available as a shorthand. `True` maps to `ENABLED`, and `False` maps to `DISABLED`:

```python
strategy.enable_performance_validation(False)
```

Use `DIAGNOSTIC` when you want eager and backend performance measurements for analytics but need backend selection to
remain independent of that comparison. This is useful for evaluating thresholds, investigating benchmark noise, or
collecting data before enabling a performance gate in a new environment.

Use `DISABLED` when the eager comparison is not meaningful or when you intentionally want to avoid its tuning-time
cost. This skips eager-baseline profiling, comparison, and speedup reporting. Profiling strategies still measure user
backends because those measurements are required to select a winner.

For `OneBackendStrategy` and `FirstWinsStrategy`, `ENABLED` rejects a correctness-passing backend when its throughput
does not exceed the eager baseline by the configured threshold. The default threshold is 1%, controlled by
`min_speedup_threshold_percent`.

For `MaxThroughputStrategy`, `MinLatencyStrategy`, and `LatencyBudgetStrategy`, `ENABLED` includes eager in the final
selection decision. If the eager baseline fails to build or profile, AITune logs the failure and selects among
successful user backends without the eager comparison. `DIAGNOSTIC` records the eager comparison but selects the
best successful user backend.
`DISABLED` skips eager profiling and also selects among successful user backends only.

The profiler can measure one or more caller-prepared samples within each batch size. `profile()` and
`profile_backend()` keep their original single-sample defaults. A backend caller can explicitly provide a
`sample_preparer` to expand the recorded input into a group of samples; the profiler measures that group in order.
The first sample is primary for default saturation decisions.

`MaxThroughputStrategy`, `MinLatencyStrategy`, and `LatencyBudgetStrategy` explicitly prepare minimum and maximum
recorded non-batch shapes, with minimum first. Identical shapes produce one sample. Profiling retains the measurements
normally; at backend comparison time, enabled validation
requires both boundary speedups to reach at least 0.95 relative to the matching boundary of eager's selected result.
Rejected backends retain their reported metrics and speedup. Diagnostic mode records the same comparison without
excluding the backend. Latency-budget tuning requires both latencies to satisfy the budget before scoring a batch.
Batches and eligible backends are ranked by geometric-mean throughput or latency.
Geometric-mean batch ranking belongs to the tuning strategy. The shared max-batch discovery helper continues
to choose its batch using min-shape throughput.
Selection, reported metrics, and speedups use the same aggregate measurements.
Saturation uses only minimum-shape measurements, after both shapes are collected;
either shape exceeding the latency budget on any rank stops a latency-budget scan on all ranks.
Saturation decisions continue to use rank zero's measurements.
The existing flat `ProfilingResults.entries` remains available. Grouped measurements are in `ProfilingResults.batches`;
each `BatchProfilingResults` contains its `batch_size` and `sample_events`, one event list per input sample. A batch is
retained only after every supplied sample has been measured. Warmup and stability windows are applied independently
to each sample. Shape-specific interpretation and combined scoring belong to the strategy, not the profiler.

In `DIAGNOSTIC` mode, profiling strategies can still use eager as a fallback when no user backend succeeds. The mode
prevents performance comparison from affecting selection; it does not remove the available fallback.

`MinLatencyStrategy` uses one aggregate latency for selection, reports, and speedup. For a single input shape, this
is the measured latency; for minimum and maximum shapes, it is their geometric mean. Speedup is the eager aggregate
latency divided by the backend aggregate latency. For example, boundary speedups of `2x` and `0.5x` produce a speedup
of `1.00x`. Performance validation checks each boundary independently, so the geometric mean cannot hide a boundary
regression.

`MaxThroughputStrategy` and `LatencyBudgetStrategy` follow the same aggregation rule at each batch size. Throughput
is the batch size times 1000 divided by the aggregate latency in milliseconds. They select the batch and backend with the highest
aggregate throughput and uses that value for reports and speedup. The reported `latency` is the aggregate latency
at the selected batch size. Eager and candidate results may select different batch sizes; speedup compares their
aggregate throughputs, while validation checks throughput at each boundary independently. In distributed tuning,
all three strategies take the slowest rank at each boundary before calculating the aggregate metric.

`ENABLED` and `DIAGNOSTIC` add the cost of building and profiling the eager baseline. Tuning telemetry records the
baseline and backend performance metrics, from which speedup can be derived; AITune also writes the calculated speedup
to its logs. `DISABLED` avoids that additional baseline work. See [Observability](../../learn/observability.md) for
telemetry output and [Profiling and Hardware Metrics](profiling_and_hardware_metrics.md) for profiling tools.

#### FirstWinsStrategy

Tries backends in priority order and returns the first one that builds, validates correctness, and meets the performance threshold against the Torch eager baseline. Not every backend can handle every model (e.g., TensorRT may fail during ONNX export, Torch Inductor may hit graph breaks), so this strategy provides automatic fallback instead of aborting.

```python
strategy = ait.FirstWinsStrategy([
    ait.backend.TensorRTBackend(),
    ait.backend.TorchInductorJitBackend(),
])
```

**Workflow**:

1. Try each backend in order
2. Build the backend with the module and graph spec
3. Check inference behavior against recorded metadata
4. Profile against the Torch eager baseline
5. Return the first backend that passes the performance threshold

**Use Case**: Fast tuning with automatic fallback, especially for models you haven't validated against every backend.

#### OneBackendStrategy

Uses exactly one backend, failing immediately with the original error if it cannot build or validate correctness. Unlike `FirstWinsStrategy` with a single backend, `OneBackendStrategy` surfaces build and correctness exceptions rather than catching them. If the backend is correct but does not pass the eager performance gate, it falls back to `TorchEagerBackend`.

```python
strategy = ait.OneBackendStrategy(ait.backend.TorchInductorJitBackend())
```

**Workflow**:

1. Build the specified backend
2. Validate correctness
3. Profile against the Torch eager baseline
4. Return the backend when it passes the performance threshold, or fall back to the eager baseline when it is correct but slower

**Use Case**: Production with a validated backend where you want deterministic behavior.

#### MaxThroughputStrategy

Before actual tuning, this strategy tries to estimate `max_batch_size`. It does so by incrementing `batch_size` (in powers of 2) and measuring throughput using the original module. The `max_batch_size` is picked for the best throughput and then is used for selecting the best backend:

```python
strategy = ait.MaxThroughputStrategy([
    ait.backend.TensorRTBackend(),
    ait.backend.TorchInductorJitBackend(),
    ait.backend.TorchEagerBackend(),
])
```

**Workflow**:

1. Estimate `max_batch_size`
2. Try each backend in order
3. Build and validate each working backend
4. Profile throughput for each backend given `max_batch_size`
5. Return the fastest user backend when it beats the Torch eager baseline, otherwise fall back to eager

**Use Case**: When performance is critical and you want the absolute fastest backend.

### 5. Backend Building and Validation

A backend represents a different technology for tuning a torch module, e.g., `TensorRT`, `TorchInductor`, and it is used by a strategy. Before it is used, it acts as a blueprint, i.e., it is copied, and each copy is used to build, validate, and activate a particular tuned module. This is done so that it has no side-effects on different modules or graphs.

Each backend is a small state machine that enforces safe usage:

- `INIT` → `ACTIVE`: `build()` succeeds. A build is allowed only once and must set up a runnable backend.
- `ACTIVE` → `INACTIVE`: `deactivate()` releases resources (and clears compiler/runtime caches).
- `INACTIVE` → `ACTIVE`: `activate()` restores the backend for inference.
- `CHECKPOINT_LOADED` → `ACTIVE` or `DEPLOYED`: A backend created from a checkpoint can be activated for tinkering or
  deployed for final use.
- `DEPLOYED` → `RELEASED`: `deactivate()` releases a deployed backend permanently. It cannot be activated again;
  load a new checkpoint instance to resume inference. Repeated deactivation is harmless.

The backend's state is governed by the strategy and the user must not change it. After a module is successfully tuned, it can be used to do inference - the backend will be in `ACTIVE` or `DEPLOYED` states.

#### Validation Phase

After building a backend, the strategy tries to validate it. This is enabled by default and can be turned off with `strategy.enable_correctness_check(False)`.

The checks run the candidate on recorded samples. They verify that outputs are finite and have the expected
tensor shapes, and that recorded input changes match the expected tensor shapes and non-tensor values after the call.
For graphs with detected dynamic axes, AITune also runs inference at the recorded minimum and maximum shapes and
checks the output shapes. Compare the tuned and original pipelines on representative requests to assess numerical
agreement and application quality.

### 6. Backend Activation

After tuning is complete, all tuned modules are activated:

```python
for module in MODULE_REGISTRY.modules.values():
    module.activate()
```

**Activation** means:

1. Load the optimized backend into memory
2. Prepare for inference
3. Route future calls to the optimized backend

Now your model is ready for optimized inference!

## Workflow Customization

Use [Extending AITune](extending_aitune.md) to implement a backend or strategy in your own package.

## Monitoring the Workflow

AITune provides detailed logging throughout the tuning process.

Example logs from tuning ResNet (an example is placed in the `examples/ResNet` folder):

```text
2026-02-04 13:32:38,340 - INFO - ════════════════════════════════════════════════════════════════
2026-02-04 13:32:38,340 - INFO - 🎯 Tuning module: `example-resnet50` (all graphs)
2026-02-04 13:32:38,342 - INFO - ------------------------------------------------------------
2026-02-04 13:32:38,342 - INFO - 🚀 Tuning graph `0` for module `example-resnet50`:
2026-02-04 13:32:38,342 - INFO -   number of parameters: 25557032
2026-02-04 13:32:38,342 - INFO -   number of layers: 10
2026-02-04 13:32:38,342 - INFO -   precisions: torch.float32
```

Now the logs will show the inputs and outputs of the module:

```text
2026-02-04 13:32:38,342 - INFO -   graph_spec:
2026-02-04 13:32:38,343 - INFO -     input_spec:
 Tensors:
╒═══════════════╤═════════════════╤═════════════════════════╤══════════════════╤══════════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape                   │ Min Shape        │ Max Shape        │ Dtype         │
╞═══════════════╪═════════════════╪═════════════════════════╪══════════════════╪══════════════════╪═══════════════╡
│ x             │ x               │ ['batch0', 3, 224, 224] │ [1, 3, 224, 224] │ [4, 3, 224, 224] │ torch.float32 │
╘═══════════════╧═════════════════╧═════════════════════════╧══════════════════╧══════════════════╧═══════════════╛

2026-02-04 13:32:38,343 - INFO -     output_spec:
 Tensors:
╒═══════════════╤═════════════════╤══════════════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape            │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪══════════════════╪═════════════╪═════════════╪═══════════════╡
│ output        │ ()              │ ['batch0', 1000] │ [1, 1000]   │ [4, 1000]   │ torch.float32 │
╘═══════════════╧═════════════════╧══════════════════╧═════════════╧═════════════╧═══════════════╛
```

As you can see, AITune detected the batch axis as the first one, hence the name `batch0` and input shapes `3x224x224`, i.e., batch of images, and output shape `1000`, i.e., batch of categories.

Next, you can see the Max Throughput Strategy builds backends one by one:

```text
2026-02-04 13:32:38,343 - INFO -   num samples: 1
2026-02-04 13:32:38,343 - INFO -   device: cuda:0
2026-02-04 13:32:38,343 - INFO -   cache_dir: /home/pbazan/.cache/aitune/example-resnet50/0
2026-02-04 13:32:38,343 - INFO -   strategy:
2026-02-04 13:32:38,343 - INFO -     name: Max Throughput Strategy
2026-02-04 13:32:38,343 - INFO -     description: evaluate all backends, return backend with maximum throughput
2026-02-04 13:32:38,343 - INFO -     backends:
2026-02-04 13:32:38,343 - INFO -       TensorRTBackend(quantization_config=ONNXQuantizationConfig(precision='int8', calibration_method='max', use_model_opt_post_processing=False))
2026-02-04 13:32:38,343 - INFO -       TensorRTBackend(use_dynamo=False,quantization_config=ONNXQuantizationConfig(precision='int8', calibration_method='max', use_model_opt_post_processing=False))
2026-02-04 13:32:38,343 - INFO -       TensorRTBackend(quantization_config=ONNXAutoCastConfig(precision='fp16', keep_io_types=True))
2026-02-04 13:32:38,343 - INFO -       TensorRTBackend(use_dynamo=False,quantization_config=ONNXAutoCastConfig(precision='fp16', keep_io_types=True))
2026-02-04 13:32:38,343 - INFO -       TorchAOBackend(quantization_config=Int8WeightOnlyConfig())
2026-02-04 13:32:38,343 - INFO -       TorchInductorJitBackend(autocast_enabled=True,autocast_dtype=torch.float16)
2026-02-04 13:32:38,343 - INFO -       TorchEagerBackend()
2026-02-04 13:32:38,343 - INFO - ⏳ Executing strategy `MaxThroughputStrategy` on module `example-resnet50` (graph: 0)
2026-02-04 13:32:38,343 - INFO - 🤖 backend: TensorRTBackend(quantization_config=ONNXQuantizationConfig(precision='int8', calibration_method='max', use_model_opt_post_processing=False))
2026-02-04 13:32:38,343 - INFO -     🔄 in progress...please wait
2026-02-04 13:32:58,024 - INFO -     ✅ backend built
2026-02-04 13:32:58,030 - INFO -     ✅ backend validated
2026-02-04 13:32:58,044 - INFO -     ✅ backend profiled - throughput: 10051.17 samples/s, batch size: 4
2026-02-04 13:32:58,044 - INFO -     🎯 new best throughput for TensorRTBackend(quantization_config=ONNXQuantizationConfig(precision='int8', calibration_method='max', use_model_opt_post_processing=False)) is 10051.17 samples/s, batch size: 4
2026-02-04 13:32:58,044 - INFO -     ⏱️ completed in 19.70s
2026-02-04 13:32:58,044 - INFO - 🤖 backend: TensorRTBackend(use_dynamo=False,quantization_config=ONNXQuantizationConfig(precision='int8', calibration_method='max', use_model_opt_post_processing=False))
2026-02-04 13:32:58,044 - INFO -     🔄 in progress...please wait
2026-02-04 13:33:14,828 - INFO -     ✅ backend built
2026-02-04 13:33:14,829 - INFO -     ✅ backend validated
2026-02-04 13:33:14,843 - INFO -     ✅ backend profiled - throughput: 10624.58 samples/s, batch size: 4
2026-02-04 13:33:14,843 - INFO -     🎯 new best throughput for TensorRTBackend(use_dynamo=False,quantization_config=ONNXQuantizationConfig(precision='int8', calibration_method='max', use_model_opt_post_processing=False)) is 10624.58 samples/s, batch size: 4
2026-02-04 13:33:14,844 - INFO -     ⏱️ completed in 16.80s
2026-02-04 13:33:14,845 - INFO - 🤖 backend: TensorRTBackend(quantization_config=ONNXAutoCastConfig(precision='fp16', keep_io_types=True))
2026-02-04 13:33:14,845 - INFO -     🔄 in progress...please wait
2026-02-04 13:33:36,037 - INFO -     ✅ backend built
2026-02-04 13:33:36,038 - INFO -     ✅ backend validated
2026-02-04 13:33:36,054 - INFO -     ✅ backend profiled - throughput: 7812.03 samples/s, batch size: 4
2026-02-04 13:33:36,054 - INFO -     ⏱️ completed in 21.21s
2026-02-04 13:33:36,056 - INFO - 🤖 backend: TensorRTBackend(use_dynamo=False,quantization_config=ONNXAutoCastConfig(precision='fp16', keep_io_types=True))
2026-02-04 13:33:36,056 - INFO -     🔄 in progress...please wait
2026-02-04 13:33:55,150 - INFO -     ✅ backend built
2026-02-04 13:33:55,151 - INFO -     ✅ backend validated
2026-02-04 13:33:55,167 - INFO -     ✅ backend profiled - throughput: 8096.70 samples/s, batch size: 4
2026-02-04 13:33:55,167 - INFO -     ⏱️ completed in 19.11s
2026-02-04 13:33:55,169 - INFO - 🤖 backend: TorchAOBackend(quantization_config=Int8WeightOnlyConfig())
2026-02-04 13:33:55,169 - INFO -     🔄 in progress...please wait
2026-02-04 13:34:04,296 - INFO -     ✅ backend built
2026-02-04 13:34:04,305 - INFO -     ✅ backend validated
2026-02-04 13:34:10,986 - INFO -     ✅ backend profiled - throughput: 23666.16 samples/s, batch size: 4
2026-02-04 13:34:10,986 - INFO -     🎯 new best throughput for TorchAOBackend(quantization_config=Int8WeightOnlyConfig()) is 23666.16 samples/s, batch size: 4
2026-02-04 13:34:10,995 - INFO -     ⏱️ completed in 15.83s
2026-02-04 13:34:10,995 - INFO - 🤖 backend: TorchInductorJitBackend(autocast_enabled=True,autocast_dtype=torch.float16)
2026-02-04 13:34:10,996 - INFO -     🔄 in progress...please wait
2026-02-04 13:34:24,011 - INFO -     ✅ backend built
2026-02-04 13:34:24,013 - INFO -     ✅ backend validated
2026-02-04 13:34:32,533 - INFO -     ✅ backend profiled - throughput: 3637.62 samples/s, batch size: 4
2026-02-04 13:34:32,533 - INFO -     ⏱️ completed in 21.54s
2026-02-04 13:34:32,533 - INFO - 🤖 backend: TorchEagerBackend()
2026-02-04 13:34:32,533 - INFO -     🔄 in progress...please wait
2026-02-04 13:34:32,536 - INFO -     ✅ backend built
2026-02-04 13:34:32,538 - INFO -     ✅ backend validated
2026-02-04 13:34:32,580 - INFO -     ✅ backend profiled - throughput: 2974.79 samples/s, batch size: 4
2026-02-04 13:34:32,580 - INFO -     ⏱️ completed in 47.56ms
```

Finally the winning backend is presented:

```text
2026-02-04 13:34:32,580 - INFO - 🎯 Strategy MaxThroughputStrategy execution finished:
2026-02-04 13:34:32,581 - INFO - ✅ Selected TorchAOBackend(quantization_config=Int8WeightOnlyConfig()) for module example-resnet50 and graph spec Name=0
Input_spec:
Tensors:
╒═══════════════╤═════════════════╤═════════════════════════╤══════════════════╤══════════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape                   │ Min Shape        │ Max Shape        │ Dtype         │
╞═══════════════╪═════════════════╪═════════════════════════╪══════════════════╪══════════════════╪═══════════════╡
│ x             │ x               │ ['batch0', 3, 224, 224] │ [1, 3, 224, 224] │ [4, 3, 224, 224] │ torch.float32 │
╘═══════════════╧═════════════════╧═════════════════════════╧══════════════════╧══════════════════╧═══════════════╛
Output_spec:
Tensors:
╒═══════════════╤═════════════════╤══════════════════╤═════════════╤═════════════╤═══════════════╕
│ Access Path   │ Semantic Path   │ Shape            │ Min Shape   │ Max Shape   │ Dtype         │
╞═══════════════╪═════════════════╪══════════════════╪═════════════╪═════════════╪═══════════════╡
│ output        │ ()              │ ['batch0', 1000] │ [1, 1000]   │ [4, 1000]   │ torch.float32 │
╘═══════════════╧═════════════════╧══════════════════╧═════════════╧═════════════╧═══════════════╛
.
2026-02-04 13:34:32,581 - INFO -    Batch size: 4, throughput: 23666.16 samples/s
2026-02-04 13:34:32,581 - INFO - ⏱️ Tune `MaxThroughputStrategy`: completed in 1.90min
2026-02-04 13:34:32,581 - INFO - ✅ Tuning module: `example-resnet50` (all graphs) completed.
2026-02-04 13:34:32,581 - INFO - ════════════════════════════════════════════════════════════════
```

If you do not see logs, make sure the logger is configured to at least `INFO` level:

```python
import logging

logging.basicConfig(level="INFO", force=True)
```

## See Also

- [Execution Graphs](execution_graphs.md) - Understanding graph detection
- [Tune Strategies](../tune_strategies/tune_strategies.md) - Strategy reference
