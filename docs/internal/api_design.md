---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# How to compose the current AITune API

Start with [the torch exports](../../aitune/torch/__init__.py) and the [generated inventory](api_inventory.md).
Use the [backend inventory](backend_inventory.md) to compare devices, module formats, build and execution
modes, shape handling and configuration options. Query one backend directly from the checked-out source
with `python3 scripts/generate_api_inventory.py --backend TensorRTBackend`.
Search for the symbol, then follow its source link for behavior. The inventory includes internal package
exports to help trace dependencies. Check the [user guides](../guides/) and examples for supported usage.
This guide describes the checked-out library. Design prototypes live outside that API.

## Start with the inference call

The application owns the workload, preprocessing, model construction, placement, state resets and task
quality. AITune records calls to selected module boundaries within that workload. A callable can run a
single model, a pipeline or a generation loop. Use representative inputs that exercise each expected path.
See [Why AITune](../learn/why_aitune.md), [concepts](../learn/concepts.md) and
[design decisions](../guides/advanced/design_decisions.md).

Start with the highest-level API that meets the workload's requirements. Choose **AOT** when the application
can supply representative inputs for a separate tuning run. Choose **JIT** when ordinary inference calls
should supply the samples. The examples below are alternatives. Start each with a fresh model or pipeline.

| Decision | Explicit AOT workflow | Automatic JIT workflow |
| --- | --- | --- |
| Where to intercept | Wrap the boundaries returned by inspection. | Enable interception before construction. Actual calls establish the module hierarchy. |
| What to record | Pass representative data and a callable to `ait.tune`. | Run normal inference with representative requests. |
| Where to configure selection | Use the defaults or pass a strategy to `ait.wrap`. | Use the defaults or set `ait.jit_config.strategy`. |
| When to tune | Call `ait.tune` explicitly. | Tune eligible modules as they become ready or enable tuning after a recording phase. |

**Workflow and backend compilation are independent.** The workflow controls discovery and timing.
The [backend inventory](backend_inventory.md) describes how each candidate builds. An explicit AOT run
can evaluate JIT backends. The [ResNet JIT example](../../tests/functional/pytorch/jit/016_jit_resnet_torchtrt_aot_backend.py)
uses an AOT backend.

## AOT workflow

### Start with the defaults

Use the same three calls for a model or pipeline. AITune resolves compatible candidates for each module
and optimizes throughput by default.

```python
import aitune.torch as ait

info = ait.inspect(model, inputs)
model = ait.wrap(model, info.get_modules())
ait.tune(model, inputs)
```

- [Inspection](../../aitune/torch/inspecting/inspecting.py) runs inference. Select boundaries with depth,
  [execution ratio or count](../../aitune/torch/inspecting/module_info.py). Set `min_depth=1` to look below
  an eligible module root. With a custom `inference_function=run`, call `ait.tune(run, inputs)`
  and ensure `run` accesses the wrapped objects.
- [Wrapping](../../aitune/torch/inspecting/wrapping.py) returns a proxy for a selected root. Otherwise it
  replaces children in place and returns the original container. Always retain the return value.
  Choose disjoint boundaries. A root selection ends wrapping.
- [Tuning](../../aitune/torch/tuning.py) records samples through the callable, then tunes registered modules.
  It returns `None`. Use the wrapped objects for inference. Supply representative batch sizes for
  batch-axis detection. See the [AOT guide](../guides/aot_tuning.md) and [input handling](../../aitune/torch/dataloader.py).

### Change the objective for all selected modules

If the goal is lower latency, let the resolver choose compatible candidates. Change only the strategy
passed to `wrap`. This objective applies to each recorded graph. Measure the complete request separately.

```python
info = ait.inspect(model, inputs)
strategy = ait.resolve_strategy(objective="latency")
model = ait.wrap(model, info.get_modules(), strategy=strategy)
ait.tune(model, inputs)
```

### Restrict the backend candidates

If deployment requires a particular compilation mode, use `ait.resolve_strategy(compilation="aot")`
or `ait.resolve_strategy(compilation="jit")`. Supply an explicit list when the deployment permits only
specific backends or needs specific build options. For example, to compare throughput on a single-GPU
PyTorch model using TensorRT and Inductor only, use this strategy in the same `wrap` call.

```python
strategy = ait.MaxThroughputStrategy(
    backends=[ait.backend.TensorRTBackend(), ait.backend.TorchInductorJitBackend()],
)
```

### Configure one module differently

Use a direct `ait.Module` wrapper when one boundary needs its own strategy, explicit input dimensions
or graph-specific policies. Keep `ait.wrap` for modules that share the same configuration.

For a pipeline with two direct module children, use the same composition as
[FLUX](../../examples/FLUX/flux/tune.py#L144). This example uses the current API.

```python
info = ait.inspect(pipe, inputs, min_depth=1)
common = [m for m in info.get_modules() if m.module is not pipe.decoder]
pipe = ait.wrap(pipe, common)
pipe.decoder = ait.Module(
    pipe.decoder,
    name="decoder",
    strategy=ait.OneBackendStrategy(ait.backend.TorchInductorJitBackend()),
)
ait.tune(pipe, inputs)
```

1. Bulk wrap once, **before** direct wrappers. It clears the [module registry](../../aitune/torch/module_registry.py).
   Exclude individually wrapped objects from the bulk selection. For a fully manual workflow, assign
   each wrapper directly as in [ParakeetCTC](../../examples/ParakeetCTC/parakeet_ctc/model.py#L64).
2. Bulk child names follow inspected object paths. A direct [Module](../../aitune/torch/module/wrapper_module.py)
   defaults to the qualified class name. Provide unique stable names when classes repeat. The registry
   uses these names as keys. Use `dynamic_shapes=` on the direct wrapper for explicit input dimensions.
3. With `call_tree=True`, bulk wrapping uses inspection metadata to keep externally accessed weights on
   device during offload. A manually constructed wrapper lacks that metadata. Check shared weights before
   changing the boundary. See [wrapping tests](../../tests/unit/torch/inspecting/test_wrapping.py).

## JIT workflow

### Start with eager tuning

Use **eager** mode (the default, `JITMode.TUNE_EAGER`) when each module's first calls are representative
and tuning can start as soon as that module is ready. A classifier that sees one fixed-size batch per
request is a good fit.
Enable JIT for an existing script without editing it.

```bash
AUTOWRAPT_BOOTSTRAP=aitune_enable_jit_tuning python inference.py
```

For the Python examples below, activate JIT **before constructing the model**. The
[patcher](../../aitune/torch/jit/patcher.py) intercepts construction of eligible modules. Inference drives
recording and tuning automatically.

```python
import aitune.torch.jit.enable

model = build_model()
model(inputs)
```

### Decide when recording is complete

| Workload | Choose | Reason |
| --- | --- | --- |
| Predictable calls with representative inputs from the start | Default eager | The first eligible call can trigger tuning. |
| A known number of calls per module covers the expected shapes | Eager with a higher `min_samples` | Each module can decide when it has enough observations. |
| A denoiser runs repeatedly before a decoder runs once, or requests exercise different paths | Deferred | The application can finish representative requests before any module starts tuning. |
| The call pattern is unknown | Inspect first | Review the executed hierarchy and signatures before choosing a trigger. |

**The threshold counts calls to each module.** Suppose a denoiser runs 20 times per image. With
`min_samples=4` and `batch_axis_required=False`, it can start tuning on the fourth step of the first
image, before the decoder runs. Choose deferred mode if the full generation pass needs to finish first.

### Collect more samples in eager mode

Keep eager mode when a per-module count is sufficient. For example, the following configuration waits
for four calls from a fixed-shape workload. Configure JIT before building the model.

```python
import aitune.torch as ait
import aitune.torch.jit.enable

ait.jit_config.min_samples = 4
ait.jit_config.batch_axis_required = False

model = build_model()
for batch in batches:
    model(batch)
```

With the default `min_samples=1`, eager tuning skips the dynamic-axis check. Above one, the default
`batch_axis_required=True` also requires a detected dynamic input axis in at least one recorded graph.
Keep that check when you expect varying shapes and supply representative sizes. See the
[eager readiness tests](../../tests/unit/torch/jit/test_patched_module_eager.py).

### Defer tuning until a full workload has run

Use **deferred** mode when the application knows which requests cover the workload. Run at least one
complete step and exercise the expected branches and shapes before calling `tune.deferred()`.

```python
import aitune.torch as ait
import aitune.torch.jit.enable
from aitune.torch.jit import tune
from aitune.torch.jit.config import JITMode

ait.jit_config.mode = JITMode.TUNE_DEFERRED
pipe = build_pipeline()
for request in representative_requests:
    pipe(request)

tune.deferred()       # Enable tuning on subsequent forward calls.
pipe(next_request)    # Record each eligible call, then tune the module.
pipe(later_request)   # Successfully tuned modules use their selected backends.
```

The [deferred marker](../../aitune/torch/jit/tune.py) requires `TUNE_DEFERRED`. It returns before compilation.
Tuning runs in the normal forward path, preserving pipeline-managed device placement. Deferred readiness
uses the marker and a recorded call instead of the eager sample and dynamic-axis thresholds.
Selection still happens per module and graph. The marker does not evaluate the pipeline as a whole.
See the [Stable Diffusion example](../../tests/functional/pytorch/jit/014_jit_sd15_deferred.py)
and [deferred tests](../../tests/unit/torch/jit/test_patched_module_deferred.py).

### Inspect an unfamiliar workload

Use the [inspection entry point](../../aitune/torch/jit/enable_inspection.py) in a separate run. It sets
`JITMode.INSPECT` and captures the executed hierarchy and signatures without compiling candidates.
Run representative branches before saving the report. See the [JIT inspection guide](../guides/jit_inspect.md).

```python
import aitune.torch.jit.enable_inspection as inspection

model = build_model()
model(inputs)
inspection.save_report("inspection.html", "My model")
```

### Change the objective or limit interception

Both tuning modes use the same strategy configuration. For a latency objective, set
`ait.jit_config.strategy = ait.resolve_strategy(objective="latency")` before inference. If the deployment
requires explicit candidates, assign a strategy such as the [AOT example](#restrict-the-backend-candidates)
to `ait.jit_config.strategy`. Changing the strategy leaves the tuning trigger unchanged.

If the process creates unrelated models, use `@ait.patch_for_jit_tuning` on the model factory in place
of process-wide activation. Only construction inside the decorated call is intercepted. The returned
modules remain instrumented when inference runs outside the factory.

### Trace eligibility, fallback and placement

- **Boundaries.** `patch_exclude` filters package prefixes and fully qualified classes during construction.
  `skip_modules` uses class names during execution. `min_parameters` is an inclusive lower bound.
  The default `max_depth_level=1` admits only top-level calls. Increase it to allow child candidates.
- **Fallback.** [PatchedModule](../../aitune/torch/jit/patched_module.py) tries the parent first.
  Success removes interception from its descendants. A recoverable tuning failure or a graph break detected
  with `detect_graph_breaks=True` can leave the parent in eager execution and let eligible children tune.
- **Strategy.** [JIT configuration](../../aitune/torch/jit/config.py) defaults to `ait.resolve_strategy()`.
  JIT clones the resolved strategy per module and disables maximum-batch-size search when supported
  because it relies on recorded samples. See [strategy tests](../../tests/unit/torch/jit/test_build_strategy.py).
- **Multiple ranks.** The application initializes the process group and places or shards the model.
  All ranks must reach readiness on the same forward and execute modules in the same order.
  In deferred mode, call `tune.deferred()` on every rank after recording. It synchronizes the ranks
  before the next forward. Divergent control flow can deadlock. See [multi-GPU tuning](../guides/multi_gpu.md#jit-tuning)
  and the [JIT tuning guide](../guides/jit_tuning.md).

## Choose the correct configuration level

| What the caller controls | Current owner and contract |
| --- | --- |
| Implementation and build flags | Pass configured [backend instances](../../aitune/torch/backend/__init__.py) to strategies. Each [Backend](../../aitune/torch/backend/backend.py) owns build, activation, inference, serialization and deployment. Inspect its config and supported module formats and execution modes. |
| One policy for recorded graphs | In AOT, pass `strategy=` to `wrap` or `Module`. In JIT, set `ait.jit_config.strategy`. [resolve_strategy](../../aitune/torch/tune_strategy/resolver.py) defers candidate resolution to the module. Explicit strategies take `backend=` or `backends=`. Check inherited constructors and performance validation before assuming a pinned backend always wins. |
| Different graphs of one AOT wrapper | Use `strategies=` in place of `strategy=`. A list follows recorded graph order. A mapping uses sample metadata. These keys identify graph inputs within the wrapper. See [LLM prefill and decode](../../examples/LLM/llm/tune.py#L97) and [wrapper tests](../../tests/unit/torch/module/test_wrapper_module.py). |
| Graph correctness | [GraphSpec](../../aitune/torch/module/graph_spec.py) and [forward effects](../../aitune/torch/module/forward_effects_spec.py) describe shapes, input mutations and output aliases. Verify consecutive calls for [Transformers StaticCache](../../tests/functional_ci/test_transformers_static_cache.py). Backend checks alone cannot establish task quality. |
| Selection and dispatch | [TuneStrategy](../../aitune/torch/tune_strategy/tune_strategy.py) selects per graph. [Module.tune](../../aitune/torch/module/wrapper_module.py#L328) installs AOT dispatch and [PatchedModule.tune](../../aitune/torch/jit/patched_module.py) installs JIT dispatch. Both workflows select within module boundaries. |

## Follow the workflow across subsystems

- **Measurement.** Distinguish [candidate profiling](../../aitune/torch/task/profiling/) from user-facing
  [ait.profile](../../aitune/torch/performance/profile.py) and [tuning telemetry](../../aitune/torch/tune_data/reporting.py).
  Use the [hardware metrics guide](../guides/advanced/profiling_and_hardware_metrics.md) for GPU and
  CPU utilization, memory and power sampling. These observations describe individual attempts.
- **Extensions.** [Custom backends and strategies](../guides/advanced/extending_aitune.md) can live in
  the application. A backend implements an execution path. A strategy evaluates candidates and returns
  a ready backend. For function-level changes, start with the [kernel provider guide](../guides/advanced/kernel_provider.md)
  and the [KernelGenerator interface](../../aitune/torch/kernel_forge/kernel_provider/kernel_generator.py).
- **Persistence and serving.** Use `ait.save` and assign the result of `ait.load` on a compatible target.
  A loaded deployment cannot enter a fresh tuning pass. Check [checkpoints](../../aitune/torch/checkpoint/),
  `Module.artifact()`, [Triton](../../aitune/triton/) and [Dynamo](../../aitune/dynamo/) for deployment contracts.
  For multiple ranks, trace [coordination](../../aitune/torch/distributed.py) and the application's launcher.

## Maintain the inventories

Run `python3 scripts/generate_api_inventory.py` from the repository root to regenerate both files.
Use `--check` for a read-only comparison. Use `--backend CLASS` to print a single entry without writing files.
The [generator](../../scripts/generate_api_inventory.py) reads source without importing AITune. It follows literal
package `__all__` lists and includes selected supporting declarations in `RELATED`. Add documented direct
imports there when they fall outside package exports. Runtime-generated members and third-party defaults
require separate inspection. The [backend renderer](../../scripts/backend_inventory.py) reads configuration
fields and their docstrings. It supplements them with curated usage notes about runtime requirements and
interactions. Review these notes alongside validation and build changes. Add referenced literal aliases to
`BACKEND_OPTIONS` in the generator. Update this guide when a composition rule or ownership boundary changes.
