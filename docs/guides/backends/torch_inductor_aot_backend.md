---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "Torch Inductor AOT Backend Guide"
---

The Torch Inductor AOT backend compiles models Ahead-of-Time using PyTorch's AOT Inductor
(`torch._inductor.aoti_compile_and_package`). The result is a self-contained `.pt2` artifact
that can be saved, loaded, and executed without Python graph tracing. AITune performs
Python-side static input shape checks before invoking the compiled runner.

Requires **PyTorch ≥ 2.6**.

## Overview

- **AOT Compilation**: Model compiled once, loaded as a native artifact at inference time
- **Portable Artifact**: `.pt2` file contains everything needed to run inference
- **Dynamic Shapes**: Batch and spatial dimensions automatically detected and marked dynamic
- **No Python Graph Tracing**: Static input shape checks precede the compiled runner
- **Save / Load**: Artifact persists across sessions via `ait.save` / `ait.load`

## Quick Start

```python
import aitune.torch as ait
from aitune.torch.backend import TorchInductorAotBackend
from aitune.torch.tune_strategy import OneBackendStrategy

backend = TorchInductorAotBackend()
strategy = OneBackendStrategy(backend)

model = ait.Module(model, "my-model", strategy=strategy)
ait.tune(model, input_data, batch_sizes=[1, 2])

# Persist the compiled artifact
ait.save(model, "my_model.ait")
```

Loading in a later session:

```python
import aitune.torch as ait
from aitune.torch.backend import TorchInductorAotBackend
from aitune.torch.tune_strategy import OneBackendStrategy

model = ait.Module(original_model, "my-model", strategy=OneBackendStrategy(TorchInductorAotBackend()))
ait.load(model, "my_model.ait")
```

## Configuration Options

### TorchInductorAotBackendConfig

```python
@dataclass
class TorchInductorAotBackendConfig(BackendConfig):
    inductor_configs: dict[str, Any] | None = None
```

#### inductor_configs

Pass any key from `torch._inductor.config` directly to the compiler:

```python
from aitune.torch.backend import TorchInductorAotBackend, TorchInductorAotBackendConfig

# Default — no extra inductor options
backend = TorchInductorAotBackend()

# Enable max-autotune kernel search
config = TorchInductorAotBackendConfig(inductor_configs={"max_autotune": True})
backend = TorchInductorAotBackend(config=config)

# Coordinate-descent kernel tuning
config = TorchInductorAotBackendConfig(
    inductor_configs={
        "max_autotune": True,
        "coordinate_descent_tuning": True,
    }
)
backend = TorchInductorAotBackend(config=config)
```

See all available keys:

```python
import torch
torch._inductor.list_options()
```

## Dynamic Shapes

By default, dynamic shapes are inferred automatically from the data samples passed to `ait.tune`.

- **Batch axis**: detected when the same tensor dimension varies proportionally with `batch_size`
- **Spatial / sequence axes**: detected when a dimension varies independently of batch size

```python
# Two samples with different spatial sizes → H and W detected as dynamic
data_224 = torch.randn(3, 224, 224, device="cuda")
data_256 = torch.randn(3, 256, 256, device="cuda")

# batch_sizes=[1] keeps samples separate (no cross-shape stacking)
ait.tune(module, [data_224, data_256], batch_sizes=[1])
```

<Note>
When input samples have different spatial sizes, use `batch_sizes=[1]` to prevent the
data loader from stacking tensors of mismatched shapes.

</Note>
The backend uses `torch.export.Dim.DYNAMIC` for inferred varying batch, spatial, and sequence axes.
PyTorch infers valid ranges and divisibility constraints, but export fails if an axis must become static.
These hints do not guarantee support for every size between the recorded minimum and maximum.

When recorded samples do not cover the full production range, provide explicit bounded dimensions on `ait.Module`.
See [User-provided dynamic shapes](../aot_tuning.md#user-provided-dynamic-shapes) and the runnable
[ResNet dynamic-shapes example](../../../examples/ResNet/README.md#user-provided-dynamic-shapes).

## Static input shape safety

`TorchExporter` records the rank and **static** dimensions of each tensor input from the successful export.
The AOT backend checks the flat tensors against these shapes immediately before calling its compiled runner. A different size on a static axis raises a
`AITuneUserInputError` before compiled kernels execute, including when the tuned module
uses `check_graph=False`. Requested dynamic dimensions that export specializes
are checked as static. Symbolic axes are left symbolic; this check does **not**
validate their bounds, relationships, dtype, or strides. Export and inference share
the recorded flat tensor input order, including tensors inside structured arguments.
Input mutation and structured output restoration are unchanged.

The check never switches to eager/JIT execution, recompiles on demand, or makes
an incompatible variable-length input supported. Tune with representative samples
or explicit dynamic shapes when variable dimensions are required. Their successful
export and compilation must still be validated for the model.

Shape metadata persists in AITune checkpoints. Older checkpoints without this
metadata must be rebuilt/re-tuned before inference. Optional deployment metadata
is independent of these checks. Calling an exported `.pt2` package directly,
outside this AITune backend, does not invoke the Python shape check.

## Save and Load

```python
# After tuning
ait.save(model, "model.ait")

# In a new process — original weights still needed for Module wrapping,
# but inference runs entirely through the compiled runner
model = ait.Module(original_model, "my-model",
                   strategy=OneBackendStrategy(TorchInductorAotBackend()))
ait.load(model, "model.ait")
result = model(input_tensor)
```

After `ait.tune` completes, the original module is offloaded to CPU to free GPU memory.
The compiled `.pt2` runner is fully self-contained for inference.

## Deployment Artifact

Request a deployment record from a tuned module and copy its package:

```python
artifact = model.artifact()
package_path = artifact.model.export_files("deployment/model.pt2")
```

The returned `DeploymentArtifact` contains:

- `model.format="pt2"`, the package path, and `model.metadata["structured_call"]`,
  which indicates whether the call uses nested inputs or container outputs.
- `runtime.name="aotinductor"` with empty runtime options. Inductor configuration
  controls compilation and is already reflected in the package.
- Bounded input and output tensor specs named `INPUT__0`, `OUTPUT__0`, and so on,
  in PyTorch's flattened call order.

The backend creates this record only when `artifact()` is called. It retains the
tensor ordering captured during build, so the record can also be requested after
deactivation or directly from a backend restored from a checkpoint, without loading
the compiled runner. Calls with non-tensor leaves currently raise an error when
requesting the record; this does not prevent tuning or inference.

## Comparison with Torch Inductor JIT Backend

| Feature                  | AOT Backend                     | JIT Backend                  |
|--------------------------|---------------------------------|------------------------------|
| **Compilation time**     | At `tune()` call                | At first inference call      |
| **Artifact persistence** | Yes (`.pt2` file)               | No                           |
| **Python overhead**      | Input/output adaptation and static shape checks | Minimal (compiled graph)     |
| **Dynamic shapes**       | Inferred or explicitly configured | Configurable via `dynamic=`  |
| **Save / Load**          | Supported                       | Supported (recompiles)       |
| **Requires PyTorch**     | ≥ 2.6                           | Any                          |

## Next Steps

- Compare with [Torch Inductor JIT Backend](torch_inductor_jit_backend.md) for JIT compilation
- Compare with [TensorRT Backend](tensorrt_backend.md) for maximum performance
- Learn about [Tune Strategies](../tune_strategies/tune_strategies.md)
- Review [Deployment Guide](../deployment/deployment.md)
