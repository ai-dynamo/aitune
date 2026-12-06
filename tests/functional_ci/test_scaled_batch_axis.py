# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune a child whose input has twice as many rows as the pipeline batch."""

import pytest
import torch
from torch import nn

import aitune.torch as ait
from tests.functional_ci.backends import BackendCase, with_backends
from tests.functional_ci.lifecycle import assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import make_input, make_mlp


class DoubledBatchPipeline(nn.Module):
    def __init__(self, projection: nn.Module | ait.Module):
        super().__init__()
        self.projection = projection

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        # Process two distinct inputs in one child call, then combine the paired results.
        positive, negative = self.projection(torch.cat((value, -value), dim=0)).chunk(2, dim=0)
        return positive - negative


@pytest.mark.matrix("aot_tuning.models.scaled-batch-axis")
@with_backends("base")
def test_tune_child_with_doubled_batch_axis(case: BackendCase, device: torch.device):
    backend = case.factory()
    child = ait.Module(make_mlp(device), "projection", strategy=pinned_strategy(backend))
    pipeline = DoubledBatchPipeline(child).eval()
    reference = DoubledBatchPipeline(make_mlp(device)).eval()

    # The child sees 4 and 6 rows. Treating the minimum of 4 rows as a logical batch
    # during export would produce an 8-row example outside the recorded range.
    ait.tune(
        pipeline,
        list(make_input(device, batch_size=6).unbind(0)),
        batch_sizes=[2, 3],
        device=device,
        ignore_failing_modules=False,
    )

    (graph_spec,) = child.graph_specs
    (input_spec,) = graph_spec.input_spec.tensor_specs
    assert input_spec.get_batch_axis_multipliers() == {0: 2}
    assert (input_spec.min_shape[0], input_spec.max_shape[0]) == (4, 6)
    assert selected_backend(child, type(backend)).key() == backend.key()
    assert_matches_eager(pipeline, reference, device, case.tolerance, batch_sizes=(2, 3), seeds=(5, 7))
