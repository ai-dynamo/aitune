# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""vLLM-Omni integrations."""

import torch

try:
    from vllm.model_executor.layers.linear import ColumnParallelLinear, RowParallelLinear
    from vllm_omni.diffusion.data import DiffusionParallelConfig

    from aitune.torch.integrations import register_distributed_module_detector

    def _is_parallel_diffusion_module(module: torch.nn.Module) -> bool:
        for child in module.modules():
            # Omni 0.28's Klein transformer can keep its default config even when vLLM shards its linear layers.
            if isinstance(child, (ColumnParallelLinear, RowParallelLinear)) and child.tp_size > 1:
                return True
            parallel_config = getattr(child, "parallel_config", None)
            if not isinstance(parallel_config, DiffusionParallelConfig):
                continue
            if parallel_config.tensor_parallel_size > 1 or parallel_config.sequence_parallel_size > 1:
                return True
        return False

    register_distributed_module_detector("vllm_omni_diffusion_parallel", _is_parallel_diffusion_module)
except ImportError:
    pass
