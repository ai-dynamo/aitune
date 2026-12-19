# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce the optional cache output of a Transformers text encoder."""

import torch
from transformers import DynamicCache
from transformers.modeling_outputs import BaseModelOutputWithPast


class CacheEncoder(torch.nn.Module):
    """Create a cache only when the caller requests one and tracing permits it."""

    def forward(
        self, value: torch.Tensor, past_key_values: DynamicCache | None = None, use_cache: bool = True
    ) -> BaseModelOutputWithPast:
        """Return hidden states and the cache that a subsequent call can extend.

        Args:
            value: Token features in batch, sequence, channel order.
            past_key_values: Optional caller-owned cache.
            use_cache: Whether to create a cache when the caller omits it.

        Returns:
            A Transformers output whose mapping omits absent optional fields.
        """
        # Qwen2.5-VL avoids creating a cache under the legacy tracer, which expects tensor outputs.
        if use_cache and past_key_values is None and not torch.jit.is_tracing():
            past_key_values = DynamicCache()
        if past_key_values is not None:
            keys = value.unsqueeze(1) + 1
            past_key_values.update(keys, keys * 3, 0)
        # Transformers 5 renamed the second field from past_key_values to cache.
        return BaseModelOutputWithPast(value * 2, past_key_values)
