# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small causal decoder shared by the GPU benchmark and functional tests."""

import torch
from torch import nn
from torch.nn.functional import scaled_dot_product_attention
from transformers import DynamicCache


class CausalDecoder(nn.Module):
    """Run a multi-token prefill or a single decode token against a caller-owned cache."""

    def __init__(self, layers: int, heads: int):
        """Build attention layers with a narrow residual stream to keep the workload small.

        Args:
            layers: Number of key/value pairs to update.
            heads: Number of attention heads per layer.
        """
        super().__init__()
        self.heads = heads
        self.embedding = nn.Embedding(256, 128)
        self.qkv = nn.ModuleList(nn.Linear(128, 3 * heads * 128, bias=False) for _ in range(layers))
        self.output = nn.ModuleList(nn.Linear(heads * 128, 128, bias=False) for _ in range(layers))
        self.lm_head = nn.Linear(128, 256, bias=False)
        # Give greedy decoding a clear margin across BF16 implementations and vary the
        # next token. Compare the logits and cache as well to check attention numerics.
        with torch.no_grad():
            self.lm_head.weight.copy_(self.embedding.weight.roll(1, dims=0) / 128)

    def forward(self, input_ids: torch.Tensor, cache: DynamicCache) -> tuple[torch.Tensor, DynamicCache]:
        """Attend to the supplied history and score the next token.

        Args:
            input_ids: A full prompt or one predicted token per sequence.
            cache: Empty for prefill, then reused for every decode step.

        Returns:
            Next-token logits and the updated input cache.
        """
        batch, length = input_ids.shape
        hidden = self.embedding(input_ids)
        for index, (project, output) in enumerate(zip(self.qkv, self.output, strict=True)):
            qkv = project(hidden).view(batch, length, 3, self.heads, 128)
            query, key, value = qkv.transpose(1, 3).unbind(dim=2)
            keys, values = cache.update(key, value, index)
            # A single query is at the end of the sequence and can see the entire history.
            context = scaled_dot_product_attention(query, keys, values, is_causal=length > 1)
            hidden = hidden + output(context.transpose(1, 2).flatten(2)) / len(self.qkv)
        return self.lm_head(hidden[:, -1]), cache


def decode(model, token: torch.Tensor, cache: DynamicCache, steps: int, *, synchronize: bool = False):
    """Feed each prediction back into the decoder without resetting the cache.

    Args:
        model: Eager or tuned decoder.
        token: First prediction from prefill, shaped as a batch of single tokens.
        cache: Prefilled state owned by this request.
        steps: Number of additional predictions.
        synchronize: Wait for CUDA after each step to measure the cost of serial execution.

    Returns:
        Final prediction and the updated cache.
    """
    for _ in range(steps):
        logits, cache = model(token, cache)
        token = logits.argmax(dim=-1, keepdim=True)
        if synchronize:
            torch.cuda.synchronize(token.device)
    return token, cache


def generate(model, prompt: torch.Tensor, steps: int):
    """Run a fresh prefill followed by greedy decoding.

    Args:
        model: Eager or tuned decoder.
        prompt: Batched prompt token IDs.
        steps: Decode calls after the prompt produces the first prediction.

    Returns:
        Final prediction and the request's cache.
    """
    logits, cache = model(prompt, DynamicCache())
    return decode(model, logits.argmax(dim=-1, keepdim=True), cache, steps)
