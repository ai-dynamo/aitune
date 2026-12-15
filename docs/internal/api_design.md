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

## Configure one module differently

For a pipeline with two direct module children, use the same composition as
[FLUX](../../examples/FLUX/flux/tune.py#L144). This example uses the current API.

```python
info = ait.inspect(pipe, inputs, min_depth=1)
common = [m for m in info.get_modules() if m.module is not pipe.decoder]
pipe = ait.wrap(pipe, common, strategy=ait.resolve_strategy())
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

## Choose the correct configuration level

| What the caller controls | Current owner and contract |
| --- | --- |
| Implementation and build flags | Pass configured [backend instances](../../aitune/torch/backend/__init__.py) to strategies. Each [Backend](../../aitune/torch/backend/backend.py) owns build, activation, inference, serialization and deployment. Inspect its config and supported module formats and execution modes. |
| One policy for recorded graphs | Pass `strategy=` to `wrap` or `Module`. [resolve_strategy](../../aitune/torch/tune_strategy/resolver.py) defers candidate resolution to the module. Explicit strategies take `backend=` or `backends=`. Check inherited constructors and performance validation before assuming a pinned backend always wins. |
| Different graphs of one module | Use `strategies=` in place of `strategy=`. A list follows recorded graph order. A mapping uses sample metadata. These keys identify graph inputs within the wrapper. See [LLM prefill and decode](../../examples/LLM/llm/tune.py#L97) and [wrapper tests](../../tests/unit/torch/module/test_wrapper_module.py). |
| Graph correctness | [GraphSpec](../../aitune/torch/module/graph_spec.py) and [forward effects](../../aitune/torch/module/forward_effects_spec.py) describe shapes, input mutations and output aliases. Verify consecutive calls for [Transformers StaticCache](../../tests/functional_ci/test_transformers_static_cache.py). Backend checks alone cannot establish task quality. |
| Selection and dispatch | [TuneStrategy](../../aitune/torch/tune_strategy/tune_strategy.py) selects per graph. [Module.tune](../../aitune/torch/module/wrapper_module.py#L328) installs dispatch for that module. Today's top-level `tune` has no runtime objective or cross-module plan selection. |

## Follow the workflow across subsystems

- **AOT and JIT.** Explicit AOT calls and [import-time JIT activation](../../aitune/torch/jit/enable.py) have
  separate entry points. Check [jit_config](../../aitune/torch/jit/config.py) for inspection, eager and
  [deferred tuning](../../aitune/torch/jit/tune.py). A backend's compilation mode is independent of these
  workflows. An explicit AOT script can use a JIT backend.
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
