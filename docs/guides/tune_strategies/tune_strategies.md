---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "Tune Strategies Guide"
---

Tune strategies determine how AITune selects and configures backends during the tuning process. They provide flexibility in balancing performance, reliability, and tuning time.

## Overview

AITune supports two ways to specify a tuning strategy:

- **Dynamic strategy (default):** Use `resolve_strategy()`. Backends are chosen automatically for each module, based on its properties and user criteria. This allows different modules to get different, compatible backend candidates.
- **Manual strategy:** Specify an explicit strategy class with a fixed backend list. The same backends are used for all modules.

When using the dynamic strategy with `compilation="any"`, the candidate backends below are tried in order:

| Candidate | Ordinary module | Distributed module |
|---|---|---|
| TensorRT (Dynamo) | Yes | — |
| TensorRT (`use_dynamo=False`) | Yes | — |
| TorchInductor AOT | Yes | Yes |
| TorchInductor JIT | Yes | Yes |

Use the dynamic resolver when AITune should select candidates for each module:

```python
strategy = ait.resolve_strategy(
    objective="throughput",
    compilation="any",  # default
)
```

`compilation` accepts `"aot"`, `"jit"`, or `"any"`. The `"any"` value allows candidates using either supported
build mode. The initial implementation uses module format, topology, and compilation mode to select candidates.

Concrete strategy classes are the manual API. Their backend lists are always explicit:

```python
strategy = ait.MaxThroughputStrategy(
    backends=[ait.backend.TensorRTBackend(), ait.backend.TorchInductorJitBackend()],
)
```

Profiling determines the winning backend; candidate order is not a performance ranking.
`FirstWinsStrategy` owns a separate fallback order because it stops at the first backend that passes its checks.

`objective="throughput"` creates a `MaxThroughputStrategy`; adding
`constraints=[ait.Constraint.max_latency_ms(20)]` creates a
`LatencyBudgetStrategy` with a 20 ms limit. `objective="latency"` creates a `MinLatencyStrategy`. Each constraint is a
small typed value, so more constraint kinds can be composed later without adding parameters to `resolve_strategy()`.

AITune provides five built-in strategies:

- **OneBackendStrategy**: Uses a single specified backend
- **FirstWinsStrategy**: Tries backends in order, uses the first that succeeds
- **MaxThroughputStrategy**: Profiles all backends, selects the one with the highest throughput
- **MinLatencyStrategy**: Profiles all backends, selects the one with the lowest latency
- **LatencyBudgetStrategy**: Profiles all backends, selects the highest throughput result that stays within a latency budget

## Existing ONNX models

For `OnnxModule`, dynamic resolution selects only candidates tagged for ONNX input: `ONNXRuntimeBackend` and
`TensorRTBackend`. Explicit strategies must likewise contain only ONNX-compatible backends. See
[Tune an existing ONNX model](../onnx_tuning.md) for a complete example.

## Why Backends Can Fail

Not every backend can successfully tune every model. Each backend relies on a different compilation or export technology, and each has its own limitations:

- **TensorRT** exports PyTorch modules to ONNX; existing `OnnxModule` graphs skip export. Models with unsupported operators, complex dynamic control flow, or symbolic shape constraints may fail during ONNX export or TensorRT engine building. Memory constraints can also prevent the engine from being built.
- **Torch Inductor** uses `torch.compile`, which may encounter *graph breaks* on unsupported Python constructs or operations, causing partial or failed compilation.
- **TorchAO** applies quantization transformations that may not support all layer types or model architectures.
- **Torch-TensorRT** combines PyTorch's compiler with TensorRT, inheriting potential limitations from both.

Because of these differences, a backend that fails on one model may succeed on another, and vice versa. This is the core motivation behind strategies like `FirstWinsStrategy`: by trying multiple backends in priority order, you get automatic fallback when your preferred backend cannot handle a particular model.

## Performance Validation

Strategies validate both correctness and performance before accepting a tuned backend. By default, AITune profiles a
`TorchEagerBackend` baseline and avoids selecting an optimization that does not improve performance.

Most users do not need to configure this behavior. For diagnostic analytics or to skip the eager comparison, see
[Performance Validation](../advanced/tuning_workflow.md#performance-validation).

## Choosing a Strategy

Use the table below as a quick decision guide. If you already know a backend is compatible and stable in production, start with `OneBackendStrategy`. Choose `FirstWinsStrategy` when tuning time is the priority. Use `MinLatencyStrategy` for per-request latency or `MaxThroughputStrategy` for throughput.

| Strategy                  | When to Use                                   | Tuning Time | Reliability             | Performance                     |
|---------------------------|-----------------------------------------------|-------------|-------------------------|---------------------------------|
| OneBackendStrategy        | Known backend works, production               | Fast        | High (if backend works) | Depends on backend              |
| FirstWinsStrategy         | Want reliability, quick tuning                | Fast-Medium | Very High               | Good                            |
| MaxThroughputStrategy     | Maximum throughput, batch workloads           | Slow        | High                    | Best throughput                 |
| MinLatencyStrategy        | Minimum latency at the smallest allowed batch N | Slow        | High                    | Best latency at N     |
| LatencyBudgetStrategy     | Maximum throughput with a latency SLO         | Slow        | High                    | Best throughput under budget    |

## OneBackendStrategy

Uses exactly one backend, failing immediately with the original error if it cannot build or validate correctness. If the backend is correct but does not pass the eager performance gate, the strategy falls back to `TorchEagerBackend`. Use this when you have already validated that a backend works and want deterministic, reproducible behavior in production.

<Note>
`OneBackendStrategy` may look equivalent to `FirstWinsStrategy` with a single backend, but the key difference is error handling: `OneBackendStrategy` raises the backend's original build and correctness exceptions, while `FirstWinsStrategy` catches errors and tries the next candidate.

</Note>
### Usage

```python
from aitune.torch.backend import TensorRTBackend, TensorRTBackendConfig
import aitune.torch as ait

# Configure backend
config = TensorRTBackendConfig()
backend = TensorRTBackend(config)

# Create strategy
strategy = ait.OneBackendStrategy(backend=backend)

# Use in tuning
model = ait.Module(model, "my-model", strategy=strategy)
ait.tune(model, input_data)
```

### When to Use

✅ **Good for**:

- Production environments with validated backends
- Reproducible results
- Fast tuning cycles
- Specific backend requirements

❌ **Not ideal for**:

- Experimentation (no fallback)
- Unknown models (might fail)
- Maximum performance discovery

## FirstWinsStrategy

Tries backends in priority order and returns the first one that successfully builds, passes correctness checks, and meets the performance threshold. If a backend fails or is slower than the Torch eager baseline, the strategy moves on to the next candidate instead of aborting. If no candidate passes the configured checks, the strategy raises an error. By default, AOT `ait.tune()` keeps
the original module when tuning fails. Set `ignore_failing_modules=False` to surface the error. Order candidates
by your preference, such as TensorRT first and Torch Inductor second.

### Usage

```python
from aitune.torch.backend import (
    TensorRTBackend,
    TensorRTBackendConfig,
    TorchInductorJitBackend,
)
import aitune.torch as ait

# List backends in the order you want to try them
backends = [
    TensorRTBackend(config=TensorRTBackendConfig()),
    TorchInductorJitBackend(),
]

# Create strategy
strategy = ait.FirstWinsStrategy(backends=backends)

# Use in tuning
model = ait.Module(model, "my-model", strategy=strategy)
ait.tune(model, input_data)
```

### How It Works

1. Tries first backend (e.g., TensorRT)
2. If successful → uses it, done
3. If fails or is slower than the Torch eager baseline → tries next backend
4. Repeats until a backend succeeds or all fail

### When to Use

✅ **Good for**:

- Experimentation with unknown or diverse models
- CI/CD pipelines where different models may need different backends
- Trying a preferred backend before other candidates
- Quick validation that *something* works before investing in backend-specific tuning

❌ **Not ideal for**:

- Maximum performance (stops at first success, not the fastest)
- When you already know which backend works (use `OneBackendStrategy` instead)
- Detailed performance comparison (use `MaxThroughputStrategy` instead)

### Best Practices

1. Put the candidates you prefer first.
2. Make candidates comparable when practical, for example by using the same precision.

## MaxThroughputStrategy

Tries all backends, profiles their performance, and by default selects the fastest backend that beats the Torch eager
baseline or falls back to eager. Advanced performance-validation modes can make selection independent of eager; see
[Performance Validation](../advanced/tuning_workflow.md#performance-validation).

### Usage

```python
from aitune.torch.backend import (
    TensorRTBackend,
    TensorRTBackendConfig,
    TorchInductorJitBackend,
    TorchAOBackend,
    TorchAOBackendConfig,
)
import aitune.torch as ait

# List all candidate backends
backends = [
    TensorRTBackend(config=TensorRTBackendConfig()),
    TorchInductorJitBackend(),
    TorchAOBackend(config=TorchAOBackendConfig(quantization="fp8wo")),
]

# Create strategy
strategy = ait.MaxThroughputStrategy(
    backends=backends,
)

# Use in tuning
model = ait.Module(model, "my-model", strategy=strategy)
ait.tune(model, input_data)
```

### How It Works

1. Tries to build with each backend
2. For successful backends:
   - Runs warmup iterations
   - Measures throughput over N iterations
   - Records performance metrics
3. Compares throughput with the Torch eager baseline
4. Selects the fastest user backend when it beats the baseline, otherwise falls back to Torch eager

At each batch size, the strategy measures the minimum and maximum input shapes and uses their geometric-mean
latency to calculate aggregate throughput. Static shapes are measured once. Selection, reported throughput,
and speedup all use this aggregate throughput; the reported latency is the aggregate latency at the selected
batch size. Performance validation checks each boundary independently so an aggregate improvement cannot hide
a boundary regression.

### When to Use

✅ **Good for**:

- Production deployment planning
- Maximum performance requirements
- Comparing backend options
- When tuning time is not critical

❌ **Not ideal for**:

- Quick experiments (slow)
- Development iteration (overkill)
- Memory-constrained systems (keeps multiple builds)

### Maximum-batch discovery

The batch sizes supplied to `ait.tune()` let AITune record representative module inputs while running your
application. They do not establish which batch size gives the best throughput. Maximum-batch discovery measures
the original module at different batch sizes and selects the tested size with the highest throughput. It can
extend the recorded upper bound before compiling backend candidates.

The two `batch_sizes` settings control different steps:

- `ait.tune(..., batch_sizes=[2, 4])` runs the application at batches 2 and 4 to record module inputs.
- `ProfilingConfig(batch_sizes=[1, 2, 4, 8])` configures the sizes to explore during discovery and later backend profiling.
  Discovery can therefore explore batch 8 even though it was not supplied to `tune()`.
  Pass a finite sequence such as a list, tuple, or range. If you have a finite generator, convert it to a list first.

For an existing `model`, `dataset`, and list of `backends`:

```python
import aitune.torch as ait
from aitune.torch.task.profiling import ProfilingConfig

strategy = ait.MaxThroughputStrategy(
    backends=backends,
    profiling_config=ProfilingConfig(batch_sizes=[1, 2, 4, 8]),
)
tuned_model = ait.Module(model, strategy=strategy)
ait.tune(tuned_model, dataset, batch_sizes=[2, 4])
```

For a module that receives these batches directly and has no explicit input bounds, recording establishes a
minimum batch size of 2 and a maximum of 4. Discovery skips batch 1 because it is below that minimum, leaving
batches 2, 4, and 8 to try. The configured stopping strategy may end the search before all sizes are tested.
Discovery selects the tested batch size with the highest throughput. If batch 8 wins, the recorded maximum
becomes 8. If batch 2 or 4 wins, the maximum stays at 4 because discovery preserves batches already recorded.
The minimum remains 2.

Maximum-batch discovery is enabled by default for AOT tuning. Choose discovery sizes the model can execute;
explicit input bounds still control backend compilation. Use `strategy.enable_find_max_batch_size(False)` to
skip discovery. Backend profiling then stays within the recorded or explicitly configured input bounds;
in this example, it uses batches 2 and 4.

## MinLatencyStrategy

Tries all backends, profiles their latency at the smallest allowed logical batch size, and selects the backend with the lowest latency that beats the Torch eager baseline. This is batch size 1 when the input bounds allow it. Use this instead of `MaxThroughputStrategy` when you care about per-request response time rather than throughput.

### Usage

```python
from aitune.torch.backend import TensorRTBackend, TorchInductorJitBackend
from aitune.torch.task.profiling import (
    ModelExecutionTimeMeasuringStrategy,
    NumStepsMeasuringStopStrategy,
    ProfilingConfig,
)
from aitune.torch.task.profiling.profiling_stop_strategy import AllSamplesProfilingStopStrategy
import aitune.torch as ait

backends = [
    TensorRTBackend(),
    TorchInductorJitBackend(),
]

strategy = ait.MinLatencyStrategy(
    backends=backends,
    profiling_config=ProfilingConfig(
        batch_sizes=[1],
        measuring_strategy=ModelExecutionTimeMeasuringStrategy(),
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=50),
        profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
    ),
)

model = ait.Module(model, "my-model", strategy=strategy)
ait.tune(model, input_data)
```

`MinLatencyStrategy` profiles the smallest allowed logical batch regardless of `profiling_config.batch_sizes`.
For example, recording batches 3 and 5 gives a minimum of 3 unless explicit input shapes override that range.

All three profiling strategies intersect the input batch ranges after dividing physical axis sizes by their
recorded multipliers. Throughput and latency-budget strategies filter their configured candidates against both
ends of this shared logical range. If no candidate fits, they profile its maximum. Without detected batch axes,
profiling uses a logical batch size of 1. Strategies that profile shape boundaries can still vary dynamic axes
across their recorded bounds. Maximum-batch discovery, when enabled, is a separate step that can extend
the upper bound before profiling. Torch Export selects its example batch from the same shared range, so a scaled
input stays within its physical bounds during both export and profiling.

For each shape boundary, the three profiling strategies prefer a stored call that matches all
input shapes. They ignore batch axes when a separate batch sweep handles them. This keeps a
decode token and its position paired with the corresponding cache history. If no stored call
matches a boundary, AITune resizes the first call to that shape.

With the default [`config.max_num_samples_stored = "auto"`](../aot_tuning.md#global-configuration),
AITune keeps up to two complete calls per graph. For a growing cache these are the first and last
decode calls. If shapes vary out of order, AITune keeps the observed minimum and maximum when whole
calls match them. A static graph keeps its first call. An explicit integer keeps the first calls in
recording order, so a limit of two may miss the last decode call.

`OneBackendStrategy` and `FirstWinsStrategy` use the upper bound of that same range for their eager and candidate
performance-validation measurements. Without detected batch axes, validation uses the recorded sample unchanged.

### When to Use

✅ **Good for**:

- Real-time inference at batch size 1
- Latency-sensitive serving (e.g. per-request inference)
- Comparing backend options by response time

❌ **Not ideal for**:

- Batch workloads where throughput matters more (use `MaxThroughputStrategy`)

## LatencyBudgetStrategy

Tries all backends, profiles throughput and latency across the configured batch sizes, filters out results above the latency budget, and selects the backend/batch-size pair with the highest remaining throughput. The tuning report records `throughput`, `latency`, and `selected_batch_size` for each successful backend. If no user-provided backend satisfies the budget, tuning raises.

Each batch must meet the latency budget at both input shape boundaries on every rank. Eligible batches use the same
aggregate throughput and latency as `MaxThroughputStrategy` for selection, reports, and speedup. A geometric mean
below the budget cannot make a batch eligible when either boundary exceeds the budget.

### Usage

```python
from aitune.torch.backend import TensorRTBackend, TorchInductorJitBackend
import aitune.torch as ait

strategy = ait.LatencyBudgetStrategy(
    latency_budget_ms=50.0,
    backends=[
        TensorRTBackend(),
        TorchInductorJitBackend(),
    ],
)

model = ait.Module(model, "my-model", strategy=strategy)
ait.tune(model, input_data, batch_sizes=[1, 2, 4, 8, 16])
```

### When to Use

✅ **Good for**:

- Services with a latency SLO
- Batch-size tuning where larger batches improve throughput but may exceed latency targets
- Selecting the fastest compliant backend for online inference

❌ **Not ideal for**:

- Strict minimum-latency workloads (use `MinLatencyStrategy`)
- Pure offline batch workloads with no latency constraint (use `MaxThroughputStrategy`)

## Best Practices

1. **Development**: Use `FirstWinsStrategy` with fallback
2. **Production**: Use `OneBackendStrategy` with validated backend
3. **Benchmarking**: Use `MaxThroughputStrategy` to find the best option, or `LatencyBudgetStrategy` when you have a latency SLO
4. **Always Validate**: Test tuned models before deployment
5. **Cache Results**: Save tuned models to avoid re-tuning

## Next Steps

- Learn about specific backends: [TensorRT](../backends/tensorrt_backend.md), [ONNXRuntime](../backends/onnx_runtime_backend.md), [Torch-TensorRT](../backends/torch_tensorrt_jit_backend.md), [TorchAO](../backends/torchao_backend.md), [Inductor](../backends/torch_inductor_jit_backend.md)
- Explore [Deployment Guide](../deployment/deployment.md)
- Review [AOT Tuning](../aot_tuning.md) for strategy usage
