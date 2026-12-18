---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "TensorRT Backend Guide"
---

The TensorRT backend provides highly optimized inference using NVIDIA's TensorRT engine. It offers the best performance for production deployments on NVIDIA GPUs and seamlessly integrates [TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer) for advanced quantization workflows.

## Existing ONNX models

`TensorRTBackend` accepts an existing ONNX file through `OnnxModule` and builds an engine without PyTorch export. Export settings such as `use_dynamo` and `opset_version` do not apply to this path.

Only `TensorRTBackend` and `ONNXRuntimeBackend` support tuning `OnnxModule`. Configure an explicit backend list, as shown in [Tune an existing ONNX model](../onnx_tuning.md).

## Overview

The TensorRT backend:

- **High Performance**: Maximum inference speed on NVIDIA GPUs
- **Dynamic Shapes**: Supports optimization profiles for variable input sizes
- **Quantization**: INT8, FP8, INT4, FP16/BF16 autocast, and mixed precision support
- **CUDA Graphs**: Cached per static profile by default, with normal execution for dynamic ranges or capture failure
- **Model Optimizer Integration**: Advanced quantization via TensorRT Model Optimizer
- **Flexible Export**: Supports both Dynamo and script-based ONNX export

## Quick Start

### Basic Usage

```python
from aitune.torch.backend import TensorRTBackend, TensorRTBackendConfig, ONNXAutoCastConfig, ONNXQuantizationConfig, TorchQuantizationConfig
import aitune.torch as ait

# Configure TensorRT backend
config = TensorRTBackendConfig(use_dynamo=True)
backend = TensorRTBackend(config)

# Use with tuning
from aitune.torch.tune_strategy import OneBackendStrategy
strategy = OneBackendStrategy(backend=backend)

model = ait.Module(model, "my-model", strategy=strategy)
ait.tune(model, input_data)
```

### With FP16 Precision

```python
config = TensorRTBackendConfig(
    quantization_config=ONNXAutoCastConfig(precision="fp16"),
    workspace_size=1 << 30,  # 1GB workspace
)
backend = TensorRTBackend(config)
```

### With CUDA Graphs

```python
config = TensorRTBackendConfig(
    use_cuda_graphs=True,  # Enable CUDA graphs
)
backend = TensorRTBackend(config)
```

## Export a Tuned Artifact

After tuning, retrieve the same `DeploymentArtifact` contract used by the ONNX backend:

```python
artifact = model.artifact()
artifact.model.export_files("deployment/model.plan")

print(artifact.model.format)  # tensorrt_plan
print(artifact.runtime.name)  # tensorrt
profiles = artifact.model.metadata["optimization_profiles"]
print(artifact.model.metadata["optimization_profile_count"])
print(artifact.runtime.options)
```

Each optimization profile is a dictionary keyed by executable input name, in engine input order.
Each input contains `min_shape`, `opt_shape`, and `max_shape` tuples. These exact ranges are
preserved alongside the overall input bounds; multiple profiles can leave gaps within those bounds.
Runtime options preserve `use_cuda_graphs`, `max_cuda_graphs`, and `cuda_graph_cache_policy` as plain values
for deployment adapters to interpret.

The exported file is the TensorRT plan. The profile metadata is embedded in the deployment record;
AITune's profile sidecar remains part of its checkpoint, and is not needed to execute the exported plan.
`model.artifact()` constructs and validates the deployment record when called. The backend retains
the finalized tensor names and profile metadata after deactivation, so generation does not require
reloading the engine. The method also works after restoring and deploying a checkpoint.

Output bounds come from the shapes recorded while tuning. `model.artifact()` therefore validates each
custom TensorRT input profile against the recorded input bounds. It rejects a profile that extends an
input beyond those bounds because sound output bounds cannot be inferred in general. Include the profile
boundary shapes in the tuning samples when the engine must also be exported as a deployment artifact.

## Configuration Options

### TensorRTBackendConfig

```python
@dataclass
class TensorRTBackendConfig(BackendConfig):
    use_dynamo: bool = True
    workspace_size: int | None = None
    opset_version: int | None = None
    optimization_level: int | None = None
    compatibility_level: int | None = None
    timing_cache: Path | None = None
    profiles: TensorRTProfileMode | list[TensorRTProfile] = TensorRTProfileMode.SINGLE
    device: str = "cuda"
    quantization_config: ONNXAutoCastConfig | ONNXQuantizationConfig | TorchQuantizationConfig | None = None
    enable_tf32: bool = True
    use_cuda_graphs: bool = True
    max_cuda_graphs: int = 8
    cuda_graph_cache_policy: Literal["lru", "lfu"] = "lfu"
```

### use_dynamo

Use `torch.dynamo` for ONNX export (recommended).

```python
# Use Dynamo export (recommended)
config = TensorRTBackendConfig(use_dynamo=True)

# Use script-based export (fallback)
config = TensorRTBackendConfig(use_dynamo=False)
```

**When to use**:

- `True` (default): Better compatibility with modern PyTorch models
- `False`: Legacy models or when Dynamo export fails

### workspace_size

Maximum memory workspace for TensorRT engine building.

```python
config = TensorRTBackendConfig(
    workspace_size=1 << 30,  # 1GB
)

# Or larger for complex models
config = TensorRTBackendConfig(
    workspace_size=4 << 30,  # 4GB
)
```

**Guidelines**:

- Default: TensorRT chooses automatically
- Larger workspace → More optimization opportunities → Longer build time
- Recommended: 1-4GB for most models

### opset_version

ONNX opset version for export.

```python
config = TensorRTBackendConfig(
    opset_version=17,  # Use ONNX opset 17
)
```

**Guidelines**:

- Default: Latest stable opset
- Specify only if you need a particular opset for compatibility

### optimization_level

TensorRT builder optimization level (0-5).

```python
config = TensorRTBackendConfig(
    optimization_level=5,  # Maximum optimization
)
```

**Levels**:

- `0`: No optimization
- `3`: Default (balanced)
- `5`: Maximum optimization (longer build time)

### compatibility_level

Hardware compatibility level for the engine.

```python
import tensorrt as trt

config = TensorRTBackendConfig(
    compatibility_level=trt.HardwareCompatibilityLevel.AMPERE_PLUS,
)
```

**Options**:

- `None`: Optimized for current GPU
- Specific level: Portable across compatible GPUs

### timing_cache

Path to timing cache for faster subsequent builds.

```python
from pathlib import Path

config = TensorRTBackendConfig(
    timing_cache=Path("/path/to/timing_cache.bin"),
)
```

**Benefits**:

- Faster engine rebuilds
- Reuse timing information across builds
- Especially useful during development

### profiles

Controls how TensorRT configures the minimum, preferred, and maximum input shapes. The default is
`TensorRTProfileMode.SINGLE`. See [TensorRT Optimization Profiles](tensorrt_optimization_profiles.md) for
profile modes, sample collection, and custom shape ranges.

### device

Device for TensorRT engine.

```python
config = TensorRTBackendConfig(
    device="cuda",  # Default
)
```

### quantization_config

For `OnnxModule`, use `ONNXAutoCastConfig` or `ONNXQuantizationConfig`. `TorchQuantizationConfig` requires a PyTorch module and raises an error for `OnnxModule`.

TensorRT backend supports multiple quantization methods through TensorRT Model Optimizer integration. Use `ONNXAutoCastConfig` for FP16/BF16 mixed precision, `ONNXQuantizationConfig` for ONNX INT8/FP8/INT4 quantization, and `TorchQuantizationConfig` for ModelOpt PyTorch quantization presets.

```python
# FP16/BF16 mixed precision autocast
config = TensorRTBackendConfig(
    quantization_config=ONNXAutoCastConfig(precision="fp16"),
)

# or

# ONNX quantization
config = TensorRTBackendConfig(
    quantization_config=ONNXQuantizationConfig(
        precision="int8",
        calibration_method="max",
        modelopt_kwargs={"nodes_to_exclude": [".*time_embedder.*"]},
    ),
)

# or

# ModelOpt PyTorch quantization presets
config = TensorRTBackendConfig(
    quantization_config=TorchQuantizationConfig(quantization_config="FP8_DEFAULT_CFG"),
)
```

**ONNX.** Use `modelopt_kwargs` to pass additional options to [ModelOpt's ONNX quantizer](https://nvidia.github.io/Model-Optimizer/reference/generated/modelopt.onnx.quantization.quantize.html).
In the INT8 example above, `nodes_to_exclude` uses a regular expression to skip quantization for
ONNX nodes whose names contain `time_embedder`. Check the node names in the exported graph, as
they can differ from PyTorch module names.

To skip nodes during INT4 quantization, use `nodes_to_exclude`. With `calibration_method="rtn_dq"`,
this requires ModelOpt 0.35.0 or later. ModelOpt 0.33.0 through 0.47.1 ignore `op_types_to_exclude` for INT4.

Set `precision` and `calibration_method` directly on `ONNXQuantizationConfig`. AITune rejects
overrides for `quantize_mode`, `calibration_method`, model paths and calibration inputs in `modelopt_kwargs`.

**PyTorch.** `TorchQuantizationConfig` accepts a ModelOpt preset name or a configuration dictionary.
For example, to [skip specific layers](https://nvidia.github.io/Model-Optimizer/guides/_quant_cfg.html#skipping-specific-layers),
copy the FP8 preset and append the exclusion last so it takes precedence over earlier matching rules.

```python
from copy import deepcopy

import modelopt.torch.quantization as mtq

custom = deepcopy(mtq.FP8_DEFAULT_CFG)
custom["quant_cfg"].append({"quantizer_name": "*time_embedder*", "enable": False})
config = TensorRTBackendConfig(quantization_config=TorchQuantizationConfig(quantization_config=custom))
```

For ModelOpt versions before 0.44, use `custom["quant_cfg"]["*time_embedder*"] = {"enable": False}` instead of appending a rule.

With ModelOpt 0.48 or newer, Dynamo export for PyTorch INT8, FP8, and NVFP4 quantization defaults to
ONNX opset 23 and rejects lower opsets.

For NVFP4 linear layers, the batch and sequence dimensions can vary. Use rank 2 or 3 inputs
with a fixed last dimension divisible by 16. Use max calibration for weights because ModelOpt
recomputes scales from the original weights when packing them for TensorRT.

### Choosing sample limits for calibration

For ModelOpt calibration, pass the quantizing strategy to `ait.Module` or `ait.wrap` before recording.
Each limit applies **per execution graph** and accepts a positive integer or `float("inf")` for all calls.
Each call counts as one sample, even if it contains a batch.

| Setting | Default | What AITune keeps |
| --- | ---: | --- |
| `max_num_samples_stored` | 1 | The first calls for correctness checks, warmup and sample-based TensorRT profiles. Backends can include these samples in checkpoints. |
| `max_num_calibration_samples` | 100 | A separate sample of calls for calibration only. These inputs use disk space in the tuning cache and are excluded from checkpoints. |

By default, if a graph runs 200 times, AITune keeps the first call for regular use and randomly
selects 100 calls for calibration using a fixed seed. AITune still observes every call for graph discovery.

More samples can improve calibration accuracy by covering a wider range of activations, but they
use more disk space in `AITUNE_CACHE_DIR` and can increase host memory use and tuning time.

```python
import aitune.torch as ait

# Keep more calls for calibration without increasing warmup or checkpoint size.
ait.config.max_num_calibration_samples = 128
```

With JIT tuning or a strategy supplied only at `Module.tune(strategy=...)`, TensorRT warns and
calibrates on regular samples. ONNX autocast always uses regular samples because it requires a
single batch matching the ONNX input shape. The weight-only `rtn_dq` method skips calibration.

To apply a new limit to a tuned module, call `module.enable_recording(force=True)` and run `ait.tune`
again. This keeps the original strategy. To change strategies, wrap the model again.

### enable_tf32

Enable TF32 tensor cores on Ampere+ GPUs.

```python
config = TensorRTBackendConfig(
    enable_tf32=True,  # Default
)
```

**Benefits**:

- Faster FP32 operations on Ampere and newer GPUs
- No accuracy loss for most models
- Recommended to keep enabled

### use_cuda_graphs

CUDA graphs are enabled by default for engines with fixed input shapes and for optimization profiles
where `min == opt == max` for every dimension of every input. Profiles containing a dynamic range use
ordinary TensorRT execution, even when a request happens to match their optimum shape. Inputs used as
shape tensors also use ordinary execution because fixed dimensions do not guarantee fixed shape values.
Engines whose outputs alias input buffers also use ordinary execution so capture warmup and replay
cannot apply an in-place state update multiple times. State returned through independent output buffers
can use CUDA graphs; those buffers are copied before restoring the caller's state.

Each eligible profile is captured lazily when admitted to the cache. Its graph, execution context, input buffers,
and output allocator are cached together while sharing the engine. Switching back to a previously used
static profile replays its cached graph without recapture while it remains in the cache. The cache holds
up to `max_cuda_graphs` entries (default: 8). The default aged LFU policy can execute an uncached profile
normally to preserve frequently used graphs and avoid repeated capture. The optional LRU policy always
admits uncached profiles, releasing the least recently used graph when full. All TensorRT profiles remain available.
Deactivation releases the cache and usage history; activation starts with an empty cache.

If capture fails, the backend logs a warning, releases the graph cache after execution finishes, and runs the current
and subsequent calls without CUDA graphs. It does not retry capture on shape changes after a failure.
Normal TensorRT execution errors still propagate. A newly loaded backend attempts capture again.

Results are copied out of reusable CUDA graph buffers, including outputs used to update
mutable input state. This keeps independent caches isolated when they use the same backend,
at the cost of copying those state outputs on each call.

Set `use_cuda_graphs=False` to disable capture explicitly:

```python
config = TensorRTBackendConfig(
    use_cuda_graphs=False,
)
```

**Benefits**:

- Reduced CPU overhead
- Better performance for small models
- Reuse of cached graphs when switching between static profiles

**Limitations**:

- Requests that capture a graph are slower, including recapture after eviction
- Each cached static profile retains its own context and buffers, increasing device memory use
- Not beneficial for very large models

### max_cuda_graphs

Maximum resident CUDA graphs per backend, as a positive integer (default: `8`). This limits cached graphs,
not the number of TensorRT optimization profiles or their total memory usage. It is a count limit, not a
device-memory budget.

```python
config = TensorRTBackendConfig(max_cuda_graphs=16)
```

With LRU, cycling through nine static profiles in an eight-entry cache causes eviction and recapture on
every request after warmup. Default LFU admission avoids admitting profiles on equal frequency, allowing
uncached requests to execute normally instead of repeatedly replacing graphs.

### cuda_graph_cache_policy

Choose `"lfu"` (default) or `"lru"`. LRU always admits an uncached eligible profile, evicting the least
recently used graph when full. LFU uses recent request frequency to protect hot profiles:

- Count every eligible profile request, including requests executed without a cached graph.
- Halve all counts using integer division every 1,024 eligible requests, before counting that request.
  Aging follows request traffic, not elapsed time, so historical popularity fades as new requests arrive.
- Fill free cache slots immediately. When full, choose the least frequently used resident, breaking
  frequency ties by least recent use.
- Admit an incoming profile only if its count is strictly higher than the victim's. Otherwise, execute
  normally on the base context without capturing or evicting a graph. Rejected requests still contribute
  to future admission. This does not disable CUDA graphs or indicate a capture failure.

```python
config = TensorRTBackendConfig(max_cuda_graphs=8, cuda_graph_cache_policy="lfu")
```

Set `cuda_graph_cache_policy="lru"` to always admit the most recently requested profiles.
Saved configurations with an explicit policy retain that choice; configurations without the field use LFU.

Frequency history is bounded by the engine's eligible profiles, independently of the graph cache size.
LFU can protect recurring hot shapes from occasional requests for other shapes, while LRU responds
immediately to changes in the working set. Neither policy accounts for graph memory size or capture cost.
The CUDA graph CI benchmark compares normal execution, LRU, and LFU using identical request sequences,
reporting latency, capture counts, and requests served by graphs. LFU is the default to avoid the repeated
capture overhead observed when the working set exceeds cache capacity. It is not faster for every workload.

## Optimization Profiles

See the [TensorRT Optimization Profiles guide](tensorrt_optimization_profiles.md) to configure shape ranges
for your workload.

## ONNX Export Patches

The TensorRT and ONNX Runtime backends automatically prepare these patches when exporting PyTorch
modules to ONNX in AOT and JIT tuning.

- `rms_norm`: exports RMSNorm (`aten::rms_norm` and `aten._fused_rms_norm`) below opset 23.
- `bf16_einsum`: exports BF16 `Einsum` axis permutations as `Transpose` in Dynamo export.
- `complex_index`: exports complex tensor indexing in Dynamo export using real/imaginary pairs. This
  supports lookups such as rotary frequency tables while preserving the original model's complex arithmetic.

To fix another operator, register a patch before you tune:

```python
import aitune.torch as ait

def my_op_symbolic(g, input):
    return g.op("Neg", input)

ait.register_onnx_export_patch(ait.ONNXExportPatch(name="my_op", symbolics={"mylib::my_op": (my_op_symbolic, 18)}))
```

A patch can define any of these fixes:

- `symbolics`: legacy tracer translations (`use_dynamo=False`) by operator name, each with its lowest opset.
  AITune registers them only while it exports.
- `translations`: a function that returns Dynamo translations (`use_dynamo=True`) by Torch operator.
  Supply a single callable for real inputs. For complex inputs, wrap a callable or the installed
  ONNX Script version's typed overloads in `ait.ONNXTranslation(..., is_complex=True)`.
  ONNX Script represents complex inputs as real tensors with a final real/imaginary axis.
- `onnx_rewrite`: a function that rewrites the ONNX model from Dynamo export before AITune saves it.

A patch that you register replaces a built-in patch's translation of the same operator and input kind
(real or complex), for example with your own `aten::rms_norm` translation. Real and complex translations
for the same operator can coexist. AITune rejects two user patches that translate the same operator
and input kind.

By default, a user patch that fails to prepare or register stops the export. Set
`skip_on_registration_error=True` for an optional patch. AITune logs its name and the error,
discards that patch's translations and rewrite for this export, and continues with the other patches.
Built-in patches enable this flag. AITune tries the patch again on the next export.

The flag applies only to setup. Duplicate registrations, errors while translating a graph, and errors
while rewriting a model still stop the export. If the model needs a skipped translation and Torch
has no alternative, conversion fails for that model.

For example, an optional patch can provide a complex indexing translation using the same `translations` hook.

```python
import torch
import aitune.torch as ait

def complex_index_translations():
    from onnxscript.function_libs.torch_lib.ops import core

    return {
        torch.ops.aten.index.Tensor: ait.ONNXTranslation(core.aten_index, is_complex=True)
    }

ait.register_onnx_export_patch(
    ait.ONNXExportPatch(
        name="my-complex-index",
        translations=complex_index_translations,
        skip_on_registration_error=True,
    )
)
```

Keep optional imports inside the translation provider so AITune can handle a missing dependency
during setup. Both backends use the same patch registration API.

## Troubleshooting

### Issue: ONNX export fails

**Solution**: Try disabling Dynamo export:

```python
config = TensorRTBackendConfig(use_dynamo=False)
```

If an operator has no ONNX translation, register an [ONNX export patch](#onnx-export-patches) for it.

### Issue: Engine build fails due to memory

**Solution**: Reduce workspace size:

```python
config = TensorRTBackendConfig(workspace_size=512 << 20)  # 512MB
```

### Issue: Runtime shape not supported

**Error**: `Input shape X exceeds max profile shape Y`

**Solution**: Update profiles to cover your runtime shapes:

```python
profiles = [
    TensorRTProfile()
        .add_input_shape("input", min_shape=(1, 3, 224, 224), opt_shape=(4, 3, 224, 224), max_shape=(16, 3, 224, 224))
]
config = TensorRTBackendConfig(profiles=profiles)
```

### Issue: Slow first inference

**Cause**: This is expected when using CUDA graphs (graph capture overhead).

**Solution**: Warmup with a few inference calls before measuring performance.

### Issue: INT8 accuracy drop

**Solution**: Try different quantization algorithms:

```python
# Try 'entropy' instead of 'max'
quantization_config = ONNXQuantizationConfig(
    precision="int8",
    calibration_method="entropy",
)
```

## Best Practices

1. **Use FP16**: Use `ONNXAutoCastConfig(precision="fp16")` for FP16 mixed precision without a full quantization pass
2. **Enable TF32**: Keep `enable_tf32=True` on Ampere+ GPUs
3. **Profile Carefully**: Ensure optimization profiles cover all runtime shapes
4. **Timing Cache**: Use timing cache during development for faster iteration
5. **CUDA Graphs**: Enable for latency-sensitive small models
6. **Workspace Size**: Start with 1-2 GB and, increase if the build fails
7. **Quantization**: Validate accuracy with a representative test set

## Next Steps

- Learn about [Torch-TensorRT JIT Backend](torch_tensorrt_jit_backend.md)
- Learn about [Torch-TensorRT AOT Backend](torch_tensorrt_aot_backend.md)
- Explore [Tune Strategies](../tune_strategies/tune_strategies.md)
- Review [Deployment Guide](../deployment/deployment.md)
