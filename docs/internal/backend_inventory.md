---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
---
# AITune backend source index

Start with the [backend exports](../../aitune/torch/backend/__init__.py) for the classes available through
`aitune.torch.backend`. Follow re-exports to the class and config definitions for signatures and defaults.
Read the [base backend](../../aitune/torch/backend/backend.py) for inherited capabilities. Check the
implementation for overrides and runtime validation. For composite backends, also check the delegate.
See [API design](api_design.md) for how backend choices fit into AOT and JIT tuning.

| Exported backend | Implementation | Guide |
| --- | --- | --- |
| `KernelSelectorBackend` | [Source](../../aitune/torch/backend/kernel_selector_backend.py) | [Kernel Selector](../guides/backends/kernel_selector_backend.md) |
| `ONNXRuntimeBackend` | [Source](../../aitune/torch/backend/onnx_runtime_backend.py) | [ONNX Runtime](../guides/backends/onnx_runtime_backend.md) |
| `TensorRTBackend` | [Source](../../aitune/torch/backend/tensorrt/tensorrt_backend.py) | [TensorRT](../guides/backends/tensorrt_backend.md) |
| `TorchAOBackend` | [Source](../../aitune/torch/backend/torchao_backend.py) | [TorchAO](../guides/backends/torchao_backend.md) |
| `TorchEagerBackend` | [Source](../../aitune/torch/backend/torch_eager.py) | [Performance Profiling](../guides/advanced/performance_profile.md) |
| `TorchInductorAotBackend` | [Source](../../aitune/torch/backend/torch_inductor_aot_backend.py) | [Torch Inductor AOT](../guides/backends/torch_inductor_aot_backend.md) |
| `TorchInductorJitBackend` | [Source](../../aitune/torch/backend/torch_inductor_jit_backend.py) | [Torch Inductor JIT](../guides/backends/torch_inductor_jit_backend.md) |
| `TorchTensorRTAotBackend` | [Source](../../aitune/torch/backend/torch_tensorrt_aot_backend.py) | [Torch-TensorRT AOT](../guides/backends/torch_tensorrt_aot_backend.md) |
| `TorchTensorRTJitBackend` | [Source](../../aitune/torch/backend/torch_tensorrt_jit_backend.py) | [Torch-TensorRT JIT](../guides/backends/torch_tensorrt_jit_backend.md) |
