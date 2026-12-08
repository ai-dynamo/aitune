---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "Changelog"
---
# Changelog

## 0.8.0 (unreleased)

- feat: restore recorded input mutations and output-to-input object identity across TorchInductor AOT, Torch-TensorRT AOT, ONNX Runtime, and TensorRT, including checkpoint save/load, so compiled modules can update caller-owned caches and state used by later calls
- feat: support Transformers 4.x and 5.x `StaticCache` tensors and initialization metadata across compiled calls and checkpoint save/load, allowing supported generation workflows to retain cache updates and lazy initialization state
- feat: support Transformers `EncoderDecoderCache` with static self-attention and cross-attention caches, restoring per-layer `is_updated` flags so later decode calls reuse initialized cross-attention state; dynamic caches remain unsupported
- feat: record module calls and model-defined methods with `ait.inspect(..., call_tree=True)` to show where work runs in a model or pipeline; the tree includes call counts, timings, tensor bytes in and out, and external module moves, with `CallTree.to_dict()` for JSON export
- feat: keep shared weights on the device when tuning offloads a module wrapped from call-tree inspection, preventing failures when surrounding code still reads those weights; `shared_weights_of(call_tree, module)` explains which weights must stay, and the kept set survives checkpoint save/load
- feat: record call signatures, module parameter shapes, and the source of arguments and results in the call tree, helping engineers identify input variation and tensor dependencies when choosing tuning boundaries
- feat: compare eager and tuned call trees by stable call paths and per-sample timings, exposing gains that vary with input shape; a separate timing pass avoids structure-tracking overhead, while `max_timing_depth` controls replay cost and defaults to timing root calls only
- feat: export nested Python inputs and structured outputs through a shared flat tensor interface for Torch Export and ONNX, preserving the model's Python call structure around compiled tensor execution
- feat: register custom ONNX operator translations with `ONNXExportPatch` and `register_onnx_export_patch`, extending TensorRT and ONNX Runtime export without modifying AITune's exporters
- feat: add the `torch215` installation extra for PyTorch and Torch-TensorRT 2.15 environments, including the versions used by the NVIDIA PyTorch 26.10 container
- feat: add explicit FP32 and FP16 source variants to the YOLO example, with checkpoint and Triton validation for each, so users can compare supplied exports through the same deployment workflow
- fix: release replicated Diffusers context-parallel weights before loading a compiled AOT artifact to reduce peak GPU memory use, while preserving application-owned distributed placement
- fix: export tensor-parallel modules for AOT backends by handling `DTensorSpec` metadata that previously caused Torch Export to reject them
- fix: keep inferred varying input axes dynamic during AOT export rather than specializing them to a sample shape, so compiled artifacts can accept other supported shapes in the recorded range
- fix: preserve module buffers during reference validation of stateful backends and check post-call input state against eager execution, preventing validation from changing the reference state or overlooking missing state updates
- fix: copy recorded in-place tensor updates back to direct arguments and tensors nested only in tuples, so callers observe updates even when replacing a backend buffer cannot change the original input
- fix: handle TensorRT outputs that alias input buffers and avoid CUDA graph capture for those engines, preventing capture warmup from applying caller-owned state updates more than once
- fix: preserve positional and keyword call layout during recording, export, and backend dispatch, allowing decorated modules that enforce keyword arguments to run through compiled backends
- fix: use full object paths such as `blocks.0.attn` when wrapping modules, preventing modules with the same short name from sharing a registry entry or cache directory and leaving some modules untuned; nested wrapped modules rebuild their cache once
- fix: support Torch-TensorRT 2.15 configuration by removing assumptions about the deleted `enabled_precisions` and `use_explicit_typing` settings, avoiding backend configuration and description failures
- fix: preserve BF16 ONNX input bindings and output copies on CPU and CUDA, avoiding unsupported NumPy conversions and retaining output dtype
- fix: preserve BF16 through ONNX convolution and permutation export; ONNX Runtime Dynamo export selects opset 22 for BF16 models unless an opset is explicitly requested
- fix: export RMSNorm through both legacy and Dynamo ONNX paths while preserving its computation and output dtypes, including legacy exports at opsets 15–17 that previously lacked a translation
- fix: preserve the application's selected CUDA device in Dynamo inference executor threads, preventing requests from running on a different GPU than the model
- fix: reuse Voxtral Realtime decode graphs across `generate()` calls by tracking convolution padding-cache tensors instead of treating each cache object as a different input graph
- fix: honor the inclusive JIT `min_parameters` threshold, allowing modules with exactly the configured parameter count, including parameter-free modules at the default of zero, to be tuned
- fix: exclude AITune's own wrappers and export adapters from recursive JIT patching, preventing inspection or compilation of user modules from instrumenting AITune internals; source ONNX modules remain inspectable
- fix: inspect models containing `torch.compile` or `nn.Module.compile()` regions without tracing inspection timers inside compiled code; compiled regions are measured as single calls
- fix: record the wrapped module's `forward` when inspecting wrapped or tuned models, so eager and tuned call trees can be matched without wrapper-internal methods obscuring the comparison
- fix: apply the configured relative throughput-gain threshold correctly when detecting saturation, avoiding early termination of batch-size profiling for gains that meet the threshold
- fix: reduce Python overhead when flattening tensor inputs and restoring supported output containers by reusing prepared access and reconstruction paths; custom objects and input/output aliases retain general restoration
- fix: preserve tensor batches returned by custom data collators as one positional input, preventing tuning from unpacking a batch into separate model arguments
- fix: restore logging handlers created during output capture before temporary streams close, preventing later log messages from failing with closed-stream errors
- fix: retain input and configuration checks when Python runs with `-O` by replacing production assertions with explicit errors
- fix: constrain Dynamo runtime versions to the supported health-response format and SentencePiece to versions compatible with protobuf 6, avoiding serving setup and example dependency failures
- fix: stop `ensure_enough_samples()` and `inspect()` from looping forever on an empty map-style dataset such as an empty `TensorDataset`, and report an empty dataset passed to `inspect()`, `tune()` or `samples_generator()`, including an empty `DynamicShapeDataset`, with `AITuneEmptyDatasetError` (an `AITuneUserInputError` and a `ValueError`) instead of `ZeroDivisionError` or no batches
- fix: keep profiling batches and Torch Export examples within shared logical input bounds, including recorded or explicit minimums and scaled axes; minimum-latency profiling now uses and reports the smallest allowed batch instead of always generating batch 1
- fix: derive artifact output bounds from the same normalized logical input range, preventing explicit scaled batch axes from multiplying output bounds twice
- fix: skip maximum-batch discovery candidates below the shared logical input minimum while preserving the configured order and ability to search beyond the observed maximum
- breaking change: remove `GraphSpec.get_min_batch_size()`, `GraphSpec.get_max_batch_size()`, and the unused `TensorSpec` batch-size getters; use `GraphSpec.batch_size_range()` for logical bounds and `TensorSpec.min_shape` and `max_shape` for physical dimensions
- breaking change: checkpoints for the updated compiled backends require flat tensor and forward-effects metadata that older checkpoints do not contain; retune and save new checkpoints with 0.8.0 before deploying them with this release
- breaking change: `inspect()` no longer reports individual modules inside a compiled region in its per-module results; it warns for each compiled region, and `torch.compiler.set_stance("force_eager")` restores inspection of its children
- breaking change: checkpoint saving no longer writes a separate SHA sums file beside the `.ait` archive; hashes remain inside the checkpoint, and scripts that consume the sidecar must read the archive's checksum manifest instead

## 0.7.0

- feat: support tuning existing ONNX models with ONNX Runtime and TensorRT
- feat: expose portable deployment artifacts for ONNX Runtime, TensorRT, and TorchInductor AOT models, including required additional files and representative inputs
- feat: publish tuned artifacts or existing ONNX, TensorRT, and PT2 files as Triton model repositories with backend-specific configurations
- feat: generate Triton Model Analyzer configurations and representative Perf Analyzer input data during artifact publication
- feat: resolve default AOT and JIT strategies per module using source format, execution topology, and compilation mode
- feat: add tuning objectives and composable constraints through `resolve_strategy`, initially supporting maximum latency
- feat: report the execution device of AOT- and JIT-tuned submodules through Diffusers and Transformers `device` properties
- feat: extend Python support to 3.13 and 3.14 and add PyTorch 2.13 and 2.14 dependency extras
- feat: expose ONNX graph metadata during module inspection and add a CUDA 13 ONNX Runtime installation extra
- fix: reuse an already extracted checkpoint only when its SHA sums match the archive, and redo an interrupted extraction on the next load
- fix: release original module storage and cached GPU allocations before restoring AOT backends during `aitune.load()`, reducing peak GPU memory usage
- fix: retain disk-backed warmup samples after deployment for TorchInductor JIT, Torch-TensorRT JIT, and TorchAO so checkpoints saved after deployment can be restored without retaining sample tensors in memory
- fix: save Torch-TensorRT AOT models whose inputs include non-tensor values
- fix: `inspect()` accepts `MinMaxRandomDataset`, directly or through `DataLoaderFactory`, and no longer replaces the factory's dataset
- fix: AOT tuning writes and clears module caches under `config.cache_dir` instead of always using `AITUNE_CACHE_DIR`
- fix: restore forward pre-hooks and forward hooks when unpatching modules during JIT inspection
- fix: save and restore tuned modules nested inside pipeline components
- fix: topologically sort Dynamo-exported ONNX graphs before saving
- fix: generate integer and boolean random inputs, collate every mixed-call sample, and honor a zero batch limit
- fix: move Torch eager modules back to their execution device when activating the backend
- breaking change: concrete strategy constructors now require explicit backend candidates; use `resolve_strategy` for dynamic defaults
- breaking change: TorchInductor JIT, Torch-TensorRT JIT, and TorchAO checkpoints now require disk-backed warmup samples; legacy checkpoints with inline sample data are no longer supported
- breaking change: `InputConfig` requires an explicit `max_value` for integer and boolean random inputs; use `max_value=2` to sample both boolean values
- breaking change: Python 3.10 is no longer supported; the supported range is Python 3.11 through 3.14

## 0.6.0

- feat: multi-GPU AOT/JIT tuning for application-managed tensor and context parallelism, including collective backend selection, correctness, and profiling
- feat: serve application-managed multi-GPU models through one collective Dynamo worker
- feat: default to `MaxThroughputStrategy` for both JIT and AOT tuning, with mode-specific backend candidates
- feat: adapt default backend candidates to tuning mode and module topology, with TorchInductor AOT/JIT defaults for distributed JIT tuning and distributed tracing for Torch-TensorRT AOT
- feat: cache TensorRT CUDA graphs per static profile with bounded aged LFU, optional LRU, and fallback for dynamic shapes or capture failure
- feat: extend `enable_performance_validation` with `ENABLED`, `DIAGNOSTIC`, and `DISABLED` modes, including diagnostic-only eager comparison and positional boolean compatibility
- feat: add a WAN 2.1 context-parallel tuning and Dynamo serving example
- feat: add experimental automatic kernel selection to accelerate inference with JIT and AOT backends
- feat: add experimental attention optimization with Torch SDPA, SageAttention, and FlashAttention-4, with saved provider selections for reuse
- feat: help engineers locate GPU bottlenecks by linking CUDA kernel activity to model modules and functional calls
- feat: introduce explicit backend artifacts declaration
- feat: forward-signature preservation for bound, decorated, and wrapped `partial`/`partialmethod` callables
- fix: reduce memory usage in multi-module tuning by storing recorded samples on disk and loading them lazily during backend warmup
- fix: reject backends that do not reproduce eager post-call input mutations such as cache population and index updates
- fix: configured autocast is applied consistently during JIT warmup and inference
- fix: preserve nested input structure for static and dynamic Torch Export and ONNX Dynamo shapes
- fix: Torch-TensorRT JIT configurations are portable across CUDA devices and ranks
- fix: validate ONNX Runtime execution providers during backend build
- fix: surface rejected TensorRT optimization profiles, input shapes, and tensor addresses
- fix: preserve forward signatures across callable wrappers and AOT inspection instrumentation
- fix: normalize backend device and configuration descriptions
- breaking change: custom backends now use `BuildMode` and must explicitly opt into multi-GPU execution
- breaking change: rename `enable_performance_validation(enable=...)` to `enable_performance_validation(mode=...)`

## 0.5.0
- feat: allow AOT modules to declare explicit dynamic input shapes
- feat: Add `MinLatencyStrategy` tune strategy that profiles all backends and selects the one with the lowest latency
- feat: Add `LatencyBudgetStrategy` tune strategy that maximizes throughput while satisfying a latency budget
- feat: validate model correctness at min and max dynamic shape boundaries
- feat: capture JIT inspection details and config in tuning data reports - full inspection for `deferred` mode and basic for the `eager` mode
- feat: defer JIT deferred-mode tuning until the next normal forward pass after `aitune.torch.jit.tune.deferred()`
- breaking change: treat calls that pass the same forward parameters positionally or by keyword as the same graph; existing tuned checkpoints must be regenerated
- breaking change: use forward parameter paths instead of `args_*` and `kwargs_*` names in metadata reports and TensorRT optimization profiles; custom profiles must use the new paths
- breaking change: `aitune.torch.jit.tune.deferred()` now marks tuning to run on the next forward pass instead of tuning immediately
- breaking change: replace `FindMaxBatchSizeMixinConfig` and `PerformanceValidationMixinConfig` with a single strategy-level `ProfilingConfig`

## 0.4.1
- fix: use the recorded global batch size for baseline performance profiling
- fix: align Torch-TensorRT defaults and JIT inspection CUDA synchronization
- fix: remove memory spike during measuring performance baseline
- fix: remove memory spike for torch inductor jit backend with autocast
- fix: default profiling measurements to fixed-step sampling after warmup
- fix: compute profiling throughput from mean latency
- fix: stabilize optional CV-window profiling with warmup exclusion, max-sample bounds, and clearer failure errors
- fix: relax the default stable-window CV threshold to 10%
- fix: validate ratio and positive profiling configuration values
- breaking change: rename profiling and inspection threshold arguments to ratio-based names
- breaking change: replace `enable_validate_against_baseline(False)` with `enable_performance_validation(False)` as the single performance validation toggle

## 0.4.0
- feat: JIT tuning supports tune strategy selection via `aitune.torch.jit_config.strategy` (e.g. `MaxThroughputStrategy`); default remains `FirstWinsStrategy`
- feat: Add performance validation to tuning strategies. Backends with no speedup relative to TorchEagerBackend are skipped.
- feat: Deferred mode for Just-in-Time (JIT) tuning - explicit tuning trigger post whole pipeline or model pass, useful for image and video generation pipelines
- feat: Torch Inductor Ahead-of-Time (AoT) backend support added
- feat: ONNXRuntime backend support - CUDA and TensorRT execution providers
- feat: Extend TorchAO backend for NVFP4DQ and MXFP8DQ dynamic quantization options
- feat: Extend TensorRT backend for NVFP4 quantization options
- feat: Dynamo worker support - serve AITune-tuned models as Dynamo endpoints
- feat: New hardware metrics collection via subprocess-based hardware monitor
- feat: Hardware metrics output path can be configured via AITUNE_HARDWARE_METRICS_PATH environment variable
- feat: Locator now traverses `collections.UserDict` subclasses (e.g. `transformers.BatchEncoding`) like plain `dict`, restoring tensor shape tracking for sentence-transformers 5.4.0
- feat: JIT tuning can exclude packages or module classes from automatic tuning via `aitune.torch.jit_config.patch_exclude`
- feat: Add hardware metrics snapshot and enable/disable them at runtime
- feat: Tuning data collection emits a JSON report covering run, module, graph, and backend build stages - controlled via AITUNE_TUNING_DATA_COLLECTION environment variable
- feat: Tuning data output path can be configured via AITUNE_TUNING_DATA_PATH environment variable
- feat: Display speedup summary at WARNING level so it's visible at the default Python log level
- fix: Preserve externally-registered forward hooks (e.g. `capture_outputs` from transformers≥ 5) across the AOT and JIT save/restore cycle — hooks registered after AITune wraps a module are no longer lost on the first forward pass
- fix: Remove `transformers<5` restriction — AITune now supports transformers 5.x
- fix: Drop `enabled_precisions={float16}` default from Torch-TensorRT AOT and JIT backends; engine now matches the model's loaded dtype
- fix: Store checkpoint backend artifacts and SHA entries with relative paths so `.ait` archives remain portable after copy or move
- chore: Split hardware metrics table if there is a multi-gpu system
- chore: Renamed TorchInductorBackend to TorchInductorJitBackend - breaking change
- breaking change: NVTX_ENABLE environment variable renamed to AITUNE_NVTX_EVENTS
- breaking change: Removed SystemMonitor class from public API; use new hardware metrics collection instead
- breaking change: Removed system_resource_monitor function from public API
- breaking change: Removed enable_gpu_memory_logging function from public API
- breaking change: Removed `aitune.torch.jit_config.backends` — set `config.strategy = FirstWinsStrategy(backends=[...])` to customize backends


## 0.3.0
- feat: JIT tuning requires single sample only - tune on first model call
- feat: JIT tuning default fallback to Torch Inductor backend
- feat: allow to override tuning device in JIT tuning, when set to none, use the module device
- feat: add support for multi-profile engine with auto generated and user provided profiles in TensorRT backend
- fix: handling dynamic shapes in TorchTensorRT AoT backend
- fix: creating calibration data for ModelOpt ONNX PTQ in TensorRT backend
- misc: added documentation


## 0.2.0

- feat: introduce Just-in-Time (JIT) tuning: no-code model tuning controlled through import or environment flag
- feat: introduce Just-in-Time (JIT) inspect: no-code model analysis controlled through import or environment flag
- feat: module inspect considers lists and dicts for Torch module containers
- feat: add support for forward hooks for AOT and JIT tuning
- feat: add support for CUDA graphs for TensorRT backend
- feat: changing default ONNX export path to dynamo (torch.onnx.export(dynamo=True))
- feat: add ONNX AutoCast in TensorRT Backend for mixed precision through TensorRT ModelOpt
- feat: extend collecting profiling metrics through nvtx annotations
- feat: suppress console output during tuning and save logs to file - controlled through verbose flag
- feat: add support for dataclasses and user custom object in module.forward arguments
- feat: add support for kv cache for LLMs
- feat: add support for Static/Dynamic HuggingFace for TorchInductor backend
- feat: optimize handling input/output metadata
- feat: reduce CPU/GPU memory usage during tuning offloading modules to meta
- fix: prevent cache dir override when there are two similar modules in JIT tuning
- fix: dynamic shapes configuration for ONNX Dynamo export path in TensorRT Backend
- fix: bfloat16 support in TensorRT Backend
- fix: profiling of models without batching supported
- misc: extends examples and improved dependencies


## 0.1.0

- feat: add AITune features scoped for the first release
- feat: introduce Ahead-of-Time tuning for low-code model inspection and tuning
