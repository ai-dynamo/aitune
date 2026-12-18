# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch tuning module."""

# configuring some variables before importing other modules
from aitune.torch.config import aitune_cache_dir, config  # noqa: I001

from aitune.torch.checkpoint.local_torch_storage import LocalTorchStorage
from aitune.torch.kernel_forge.module_function_kernel_profiler import ModuleFunctionKernelProfiler
from aitune.torch.dataloader import DataLoaderFactory
from aitune.torch.call_tree import CallNode, CallTree, SharedWeight, WeightAccess
from aitune.torch.dynamic_shapes import BatchDim, DynamicDim
from aitune.torch.inspecting import inspect, wrap
from aitune.torch.libs.exporting.patches.onnx import ONNXExportPatch, register_onnx_export_patch
from aitune.torch.module import Module
from aitune.torch.performance import PerformanceProfile, profile
from aitune.torch.tune_strategy import (
    Constraint,
    FirstWinsStrategy,
    LatencyBudgetStrategy,
    MaxThroughputStrategy,
    MinLatencyStrategy,
    OneBackendStrategy,
    PerformanceValidationMode,
    TuneStrategy,
    resolve_strategy,
)
from aitune.torch.tune_data.reporting import snapshot_tuning_data
from aitune.torch.tuning import load, save, tune
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import PatchedModule
from aitune.torch.jit.patcher import patch_for_jit_tuning
from aitune.torch.jit.registration import JITRegistration, register_for_jit_tuning

__all__ = [
    "aitune_cache_dir",
    "config",
    "jit_config",
    "inspect",
    "wrap",
    "tune",
    "load",
    "save",
    "snapshot_tuning_data",
    "ONNXExportPatch",
    "register_onnx_export_patch",
    "ModuleFunctionKernelProfiler",
    "PerformanceProfile",
    "profile",
    "CallNode",
    "CallTree",
    "SharedWeight",
    "WeightAccess",
    "Module",
    "DynamicDim",
    "BatchDim",
    "PatchedModule",
    "TuneStrategy",
    "OneBackendStrategy",
    "Constraint",
    "FirstWinsStrategy",
    "LatencyBudgetStrategy",
    "MaxThroughputStrategy",
    "MinLatencyStrategy",
    "PerformanceValidationMode",
    "resolve_strategy",
    "LocalTorchStorage",
    "DataLoaderFactory",
    "patch_for_jit_tuning",
    "register_for_jit_tuning",
    "JITRegistration",
]

if config.enable_diffusers_integration:
    import aitune.torch.integrations.diffusers  # noqa: F401

if config.enable_transformers_integration:
    import aitune.torch.integrations.transformers  # noqa: F401
