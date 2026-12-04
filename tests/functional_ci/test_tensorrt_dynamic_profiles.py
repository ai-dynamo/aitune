# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bucket variable-length encoder inputs in TensorRT and reload the tuned engine."""

from pathlib import Path

import pytest
import torch
from torch import nn

import aitune.torch as ait
from aitune.torch.backend import DynamicTensorRTProfiles, TensorRTBackend, TensorRTBucketStrategy
from aitune.torch.dataloader import DynamicShapeDataset
from aitune.torch.utils.tensor import format_tensor_name
from tests.functional_ci.backends import tensorrt_backend
from tests.functional_ci.lifecycle import TENSORRT_FP32, pinned_strategy, selected_backend
from tests.functional_ci.models import seeded

VOCAB_SIZE = 64
HIDDEN_SIZE = 16


class ToyEncoder(nn.Module):
    def __init__(self, device: torch.device, seed: int = 0):
        super().__init__()
        with seeded(device, seed):
            self.embedding = nn.Embedding(VOCAB_SIZE, HIDDEN_SIZE, device=device)
            self.qkv = nn.Linear(HIDDEN_SIZE, 3 * HIDDEN_SIZE, device=device)
            self.norm = nn.LayerNorm(HIDDEN_SIZE, device=device)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.embedding(input_ids)
        query, key, value = self.qkv(hidden).chunk(3, dim=-1)
        scores = (query @ key.transpose(-2, -1)) * HIDDEN_SIZE**-0.5
        weights = scores.masked_fill(~attention_mask.unsqueeze(1), -1e4).softmax(dim=-1)
        return self.norm(hidden + weights @ value)


def make_inputs(shape: tuple[int, ...], generator: torch.Generator) -> dict[str, torch.Tensor]:
    input_ids = torch.randint(VOCAB_SIZE, shape, device=generator.device, generator=generator)
    attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
    attention_mask[..., -1] = False
    return {"input_ids": input_ids, "attention_mask": attention_mask}


@pytest.mark.matrix("other.tensorrt-dynamic-profiles")
@pytest.mark.parametrize(
    ("strategy", "buckets"),
    [
        pytest.param(TensorRTBucketStrategy.LINEAR, ((4, 10), (11, 16)), id="linear"),
        pytest.param(TensorRTBucketStrategy.LOG, ((4, 8), (9, 16)), id="log"),
    ],
)
def test_tensorrt_dynamic_profiles(
    device: torch.device, tmp_path: Path, strategy: TensorRTBucketStrategy, buckets: tuple[tuple[int, int], ...]
):
    backend = tensorrt_backend(profiles=DynamicTensorRTProfiles(strategy=strategy, num_buckets=2))
    tuned = ait.Module(ToyEncoder(device).eval(), "encoder", strategy=pinned_strategy(backend))
    generator = torch.Generator(device=device).manual_seed(7)
    samples = DynamicShapeDataset([make_inputs((length,), generator) for length in (4, 16)])
    ait.tune(tuned, samples, batch_sizes=[2, 4], device=device, ignore_failing_modules=False)

    checkpoint = tmp_path / "encoder.ait"
    ait.save(tuned, checkpoint)
    tuned.deactivate()
    restored = ait.load(ToyEncoder(device, seed=1).eval(), checkpoint)
    assert isinstance(restored, ait.Module)
    selected_backend(restored, TensorRTBackend)

    artifact = restored.artifact()
    profiles = artifact.model.metadata["optimization_profiles"]
    assert len(profiles) == len(buckets)
    for profile, (start, end) in zip(profiles, buckets, strict=True):
        for name in ("input_ids", "attention_mask"):
            bounds = profile[format_tensor_name(name, "input")]
            assert bounds["min_shape"] == (2, start)
            assert bounds["max_shape"] == (4, end)

    reference = ToyEncoder(device).eval()
    with torch.no_grad():
        for batch_size, length in ((2, 5), (3, 9), (4, 13)):
            inputs = make_inputs((batch_size, length), generator)
            TENSORRT_FP32.assert_close(restored(**inputs), reference(**inputs))
