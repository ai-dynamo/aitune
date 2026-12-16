---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# AGENTS.md: tests/functional_ci

Fast GPU functional tests for the AITune public API. Most tests tune a small seeded toy model with a backend from
`BACKENDS` and compare the output with eager PyTorch. Strategy and kernel-selector tests build their own backends.

```bash
pytest -rfEs tests/functional_ci                                        # whole suite, needs CUDA
pytest tests/functional_ci/test_shapes.py -k tensorrt                   # one file, backend ids with "tensorrt"
AITUNE_MATRIX_RESULTS=matrix.json pytest tests/functional_ci            # also write the feature-matrix JSON
```

CI runs the suite in the `Functional CI tests` step of the `Functional CI GPU` job in `.github/workflows/ci.yml`.
Nightly also runs it on the CUDA x torch matrix in the `Functional CI tests` step of the
`pytorch-gpu-cuda-python-matrix` job in `.github/workflows/dispatch.compatibility.yml`. That job uploads no
artifacts; read the results in the job logs.
The suite fails (does not skip) when CUDA is not available.

## Rules

- Use plain `torch` toy models with no weight downloads. Integration tests may use real library state objects,
  such as Transformers `StaticCache`, with a locally constructed configuration and a tiny PyTorch module.
  Keep full third-party models and pretrained weights in the
  [example integration workflow](../../.github/workflows/dispatch.integration.yml).
- Keep toys realistic. If a toy finds a backend gap that also affects real models, fix AITune, not the toy.
- Give each test a `@pytest.mark.matrix(...)` marker for the feature-matrix cells that it proves.

Backend tests (tests that use `BACKENDS`) also follow these rules:

- Pin the backend with `pinned_strategy(backend)` from `lifecycle.py`.
- Verify that the expected backend was selected. Use `selected_backend` for single-graph AOT checks, or
  `run_lifecycle` when testing checkpoint reload. For other workflows, verify selection at the graph or module
  boundary under test. An eager fallback can produce matching outputs.
- Compare with eager through `run_lifecycle` or `assert_matches_eager` and the backend tolerance.
- Write one test per backend group or outcome. Select the group with `with_backends(...)`, not an `if` in the body.
  Use-case tests select all backends with `with_backends("base")`.

## Use-case tests

The main flow of the feature matrix has three dimensions:

1. Tuning workflow: `aot_tuning` (`ait.tune`) and `jit_tuning` (JIT `tune_eager`). Use-case matrix coverage for
   JIT `tune_deferred` is planned.
2. Use case: the model flow under test, for example `models.graph-breaks`.
3. Backend: every backend in `BACKENDS`.

For example, `aot_tuning.models.graph-breaks/inductor-jit` covers the graph-break use case through the explicit AOT
tuning workflow using the Torch Inductor JIT backend. The workflow prefix and backend column describe separate choices.

Put each use case in its own `test_<use_case>.py` file, for example `test_graph_breaks.py`. In that file, write one
test per tuning workflow and run it on all backends with `with_backends("base")`. Prefix the matrix cell with the
tuning workflow, for example `@pytest.mark.matrix("jit_tuning.models.graph-breaks")`. Mark each backend that does not
support the use case in that workflow with a strict `xfail` (see [Known failures](#known-failures)).

`test_strategies.py` and `test_kernel_selector.py` test strategy selection and `KernelSelectorBackend`, so they build
their own strategies.

## Files

| File | Content |
| --- | --- |
| `backends.py` | `BACKENDS` table, `Tag` names, `with_backends()` |
| `lifecycle.py` | `Tolerance`, `TENSORRT_FP32`, `pinned_strategy`, `run_lifecycle`, `assert_matches_eager`, `selected_backend` |
| `models.py` | Seeded toys: `make_mlp`, `make_image_model`, `make_input`, `seeded` |
| `flux.py` | Toy Flux pipeline (`ToyFluxPipeline`): Flux component names and call shape, small linear modules |
| `artifacts.py` | Runs exported artifacts (`pt2`, `tensorrt_plan`, `onnx`) in their native runtime, without AITune |
| `conftest.py` | `device` fixture, cleanup after each test, `matrix` marker and JSON writer |
| `test_wrap_shared_weights.py` | `wrap` on modules from `inspect(..., call_tree=True)` on toys from `tests/toy_models/call_tree_models.py` with shared weights: without the call tree they fail after offloading, with it they match eager (`export` backends, which build ahead of time and offload) |
| `test_transformers_static_cache.py` | Real Transformers `StaticCache` with lazy and initialized state on every backend: AOT tuning and checkpoint reload, plus JIT tuning and consecutive decode updates; no model downloads |
| `test_transformers_encoder_decoder_cache.py` | Real `EncoderDecoderCache` with nested lazy or initialized static caches on every backend: AOT save/load, JIT tuning, cross-attention readiness, and independent callers; no model downloads |
| `test_ring_buffer_cache.py` | Streaming audio convolution with a registered fixed-size ring buffer: tensor offsets, wrap-around, independent streams, AOT save/load, and JIT tuning |
| `test_<use_case>.py` | One use case on all backends, one test per tuning type: `test_graph_breaks.py`, `test_multiple_graphs.py`, `test_pipelines.py`, `test_forward_hooks.py` |
| other `test_*.py` | One file per feature area: lifecycle, shapes, topology, JIT, strategies, precision, ONNX input, pipelines, kernel selector, inspect call tree (`test_inspect_call_tree.py`, no backend) |

## Backends

`BACKENDS` in `backends.py` maps a backend id to a `BackendCase`:

- `factory`: builds a new `Backend`.
- `tolerance`: allowed difference from eager.
- `tags`: features that the backend is tested on. Every backend has `base`.
- `artifact_format`: deployable format; set only for backends with `export`.

The backend id is the pytest parametrize id and the feature-matrix column.

| Backend id           | Backend class | Tolerance | Tags (besides `base`) |
|----------------------| --- | --- | --- |
| `torch-eager`        | `TorchEagerBackend` | default | - |
| `inductor-aot`       | `TorchInductorAotBackend` | default | `export` (`pt2`) |
| `torch-tensorrt-aot` | `TorchTensorRTAotBackend` | `TENSORRT_FP32` | - |
| `tensorrt`           | `TensorRTBackend` | `TENSORRT_FP32` | `export` (`tensorrt_plan`), `onnx_input` |
| `tensorrt-trace`     | `TensorRTBackend` (`use_dynamo=False`) | `TENSORRT_FP32` | - |
| `onnxruntime-cuda`   | `ONNXRuntimeBackend` (CUDA EP) | `TENSORRT_FP32` | `export` (`onnx`), `onnx_input` |
| `torchao-int8wo`     | `TorchAOBackend` (`int8wo`) | `rtol=atol=5e-2` | - |
| `inductor-jit`       | `TorchInductorJitBackend` | default | - |
| `torch-tensorrt-jit` | `TorchTensorRTJitBackend` | `TENSORRT_FP32` | - |

Torch-TensorRT AOT and JIT cases use the backend constructors with their default configuration, matching the
user-facing setup. Do not override compilation settings to work around failures in these cases.
Standalone `tensorrt` cases also use the backend defaults. `tensorrt_backend(**overrides)` builds TensorRT variants;
`test_precision.py` uses it for fp16, int8, fp8, nvfp4, and CUDA graphs.

To add a backend, add one `BACKENDS` entry. Give it `base` and only the tags that pass on CI.

## Tags

A tag is a feature that a backend supports and is tested on. `with_backends(*tags)` runs the test for each backend
that has all of them. It raises `ValueError` when no backend matches.
Before selecting tags for a test, read the actual `Tag` names and each backend's `tags` in
`tests/functional_ci/backends.py`. Treat that code as the source of truth if the summary below differs.

| Tag | Meaning | Tests |
| --- | --- | --- |
| `base` | Every backend; use-case tests | `test_<use_case>.py`, `test_backend_lifecycle`, `test_jit_tuning`, `test_shapes.py`, `test_partial_wrap_multigraph` |
| `export` | `module.artifact()` runs in its native runtime | `test_exported_artifact` |
| `onnx_input` | Tune an existing ONNX file (inline or external data) | `test_existing_onnx` |

To add a tag, add the name to `Tag`, add it to the backends that pass, and use it in `with_backends`.

### Known failures

Put a strict mark on one backend case through `marks=`:

```python
@with_backends(
    "base",
    marks={"torch-tensorrt-aot": pytest.mark.xfail(TORCH_2_8_TO_2_10, reason="... (aitune#118)", strict=True)},
)
```

`marks` raises `ValueError` for a backend id that the tags do not select. Do not call `pytest.xfail()` in a
test body, and do not use string conditions on params. Use public issue references such as `aitune#118`, not
internal bug IDs.

## Feature matrix and IDs

A cell ID has the form `<table>.<row>` or `<table>.<row>/<column>`.
`@pytest.mark.matrix(*templates)` lists the cells that a test proves.
`conftest.py` formats each template with `str.format`:

- `{backend}` is the backend id of the `case` param.
- Other names are pytest params, for example `{case_id}`, `{strategy_id}`, `{mode.value}`.
- A template without `/` gets `/{backend}` added only when `case` resolves to a backend.

Use-case cells prefix the table with the tuning workflow: `<tuning>.<table>.<row>/<backend>`.

Cell state is the worst outcome of its tests: `failed` > `skipped` > `passed`. A strict `xfail` that fails counts as
`skipped`; a strict XPASS counts as `failed`. Cell IDs are not validated against the matrix; only the template
formatting is checked.

| Table | Row examples | Column |
| --- | --- | --- |
| `aot_tuning.models`, `jit_tuning.models` | `tensor-inputs`, `static-shapes`, `single-graph`, `multiple-graphs`, `graph-breaks`, `pipelines`, `forward-hooks`, `dynamic-batch-recorded`, `dynamic-batch-user`, `dynamic-non-batch`, `non-tensor-inputs`, `nested-inputs`, `structured-outputs`, `shared-weights-<toy>` | backend id or `kernel-selector` |
| `modes` | `aot-tune`, `aot-save-load`, `aot-inspect-wrap`, `aot-export`, `aot-existing-onnx`, `jit-tune_eager`, `jit-tune_deferred`, `jit-inspect` | backend id or `kernel-selector` |
| `strategies` | `one-backend`, `first-wins`, `max-throughput`, `min-latency`, `latency-budget`, `validation-diagnostic`, `find-max-batch-size`, `dry-run`, `eager-after-offload` | `aot-tune`, `jit-tune`, `selection-checked` |
| `topology` | backend id or `kernel-selector` | `single-gpu` |
| `other` | `autocast-fp16`, `onnx-int8`, `modelopt-int8`, `modelopt-fp8`, `modelopt-nvfp4`, `cuda-graphs-fp32`, `tensorrt-multi-profile` | `functional-ci` |
| `other` | `hardware-metrics` | none |
| `other` | `input-float16`, `input-float32`, `input-bfloat16`, `input-int32`, `input-int64` | backend id |
| `inspecting` | `call-tree`, `call-tree-signatures` | `aot` (later `jit`) |

Examples:

```python
@pytest.mark.matrix("aot_tuning.models.graph-breaks")   # aot_tuning.models.graph-breaks/tensorrt, ...
@pytest.mark.matrix("modes.aot-export")                  # modes.aot-export/tensorrt, ...
@pytest.mark.matrix("topology.{backend}/single-gpu")     # topology.inductor-aot/single-gpu, ...
@pytest.mark.matrix("modes.jit-{mode.value}")            # modes.jit-tune_eager/inductor-jit, ...
```

With `AITUNE_MATRIX_RESULTS=<path>`, the session writes:

```json
{"run": {"date": "...", "source": "<run URL or SHA>"},
 "cells": {"modes.aot-export/tensorrt": {"state": "passed", "run": "passed: 1 test(s)"}}}
```

For a `skipped` or `failed` cell, `run` is `<state>: <test id> (<reason>)`. CI uploads the JSON with the JUnit XML.
