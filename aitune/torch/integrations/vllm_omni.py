# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""vLLM-Omni integrations."""

import torch

try:
    from vllm_omni.diffusion.data import DiffusionParallelConfig

    from aitune.torch.integrations import register_distributed_module_detector

    def _is_parallel_diffusion_module(module: torch.nn.Module) -> bool:
        for child in module.modules():
            parallel_config = getattr(child, "parallel_config", None)
            if not isinstance(parallel_config, DiffusionParallelConfig):
                continue
            if parallel_config.tensor_parallel_size > 1 or parallel_config.sequence_parallel_size > 1:
                return True
        return False

    register_distributed_module_detector("vllm_omni_diffusion_parallel", _is_parallel_diffusion_module)
except ImportError:
    pass
