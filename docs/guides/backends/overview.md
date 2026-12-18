---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "Backend Overview"
---

Use this overview to find the backend guide for your model or deployment target. A backend builds and runs a
candidate implementation. The tuning strategy decides which candidates to evaluate and which one to use.
See [Core Concepts](../../learn/concepts.md#backends-and-strategies) and
[Tune Strategies](../tune_strategies/tune_strategies.md).

Start with [backend exports](../../../aitune/torch/backend/__init__.py) for the classes available through
`aitune.torch.backend`. Follow the implementation links below to class and configuration definitions for
signatures and defaults. Read the [base backend](../../../aitune/torch/backend/backend.py) for inherited
capabilities, then check overrides, runtime requirements and validation in each implementation. For composite
backends, also check the delegate.

| Backend | What it runs | Implementation |
| --- | --- | --- |
| [TensorRT](tensorrt_backend.md) | Builds and runs a TensorRT engine from a PyTorch module or existing ONNX model. | [Source](../../../aitune/torch/backend/tensorrt/tensorrt_backend.py) |
| [Torch-TensorRT JIT](torch_tensorrt_jit_backend.md) | Integrates TensorRT through PyTorch's `torch.compile`. | [Source](../../../aitune/torch/backend/torch_tensorrt_jit_backend.py) |
| [Torch-TensorRT AOT](torch_tensorrt_aot_backend.md) | Compiles with Torch-TensorRT ahead of backend execution. | [Source](../../../aitune/torch/backend/torch_tensorrt_aot_backend.py) |
| [Torch Inductor JIT](torch_inductor_jit_backend.md) | Compiles through PyTorch's `torch.compile` with Inductor. | [Source](../../../aitune/torch/backend/torch_inductor_jit_backend.py) |
| [Torch Inductor AOT](torch_inductor_aot_backend.md) | Builds a compiled Inductor artifact for reuse. | [Source](../../../aitune/torch/backend/torch_inductor_aot_backend.py) |
| [TorchAO](torchao_backend.md) | Applies TorchAO quantization to PyTorch modules. | [Source](../../../aitune/torch/backend/torchao_backend.py) |
| [ONNX Runtime](onnx_runtime_backend.md) | Runs an exported PyTorch module or existing ONNX model with an ONNX Runtime execution provider. | [Source](../../../aitune/torch/backend/onnx_runtime_backend.py) |
| [Kernel Selector](kernel_selector_backend.md) | Evaluates kernel implementations for supported PyTorch functions before building through a delegate backend. This backend is experimental. | [Source](../../../aitune/torch/backend/kernel_selector_backend.py) |
| [Torch Eager](../advanced/performance_profile.md) | Runs the original PyTorch module as a profiling baseline. | [Source](../../../aitune/torch/backend/torch_eager.py) |

For an existing ONNX file, use the [guide to tuning an existing ONNX model](../onnx_tuning.md) to choose between TensorRT and
ONNX Runtime. To provide your own backend, see [Extending AITune](../advanced/extending_aitune.md).
