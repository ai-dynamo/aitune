# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU cost of resolving batch bounds for a cache with a shared sequence length."""

import pytest
import torch

from aitune.torch.dynamic_shapes import BatchDim, DynamicDim
from aitune.torch.module.locator import InputAdapter, Locator, ObjectType, TensorInputRule
from tests.benchmarks.micro.reporting import record_timings
from tests.utilities.helpers import make_graph_spec, update_input_spec


class CacheTensors(list):
    """Alternating key and value tensors, one pair per layer."""


def _describe(port: Locator, cache: CacheTensors):
    """Tie all sequence axes to one dimension.

    Args:
        port: Path to the cache.
        cache: Recorded key and value tensors.

    Returns:
        The number of tensors and their shared sequence rules.
    """
    rules = tuple(
        TensorInputRule(Locator((*port.path_iter(), (index, ObjectType.SEQUENCE))), axis=-2)
        for index in range(len(cache))
    )
    return len(cache), rules


@pytest.mark.parametrize("layers", [1, 8, 32])
def test_shared_dimension_batch_range(layers, record_property):
    """Measure repeated batch range queries after recording and index construction.

    Args:
        layers: Number of key and value pairs.
        record_property: Pytest fixture for reporting timings.
    """
    count = 2 * layers
    small = CacheTensors(torch.empty(2, 2, 8, 4, device="cpu") for _ in range(count))
    large = CacheTensors(torch.empty(4, 2, 16, 4, device="cpu") for _ in range(count))
    Locator.register_user_type(CacheTensors, input_adapter=InputAdapter("benchmark.cache.v1", describe=_describe))
    try:
        graph = make_graph_spec(lambda cache: None, ((small,), {}), batch_size=2)
        update_input_spec(graph, ((large,), {}), batch_size=4)
    finally:
        Locator.unregister_user_type(CacheTensors)

    # The last tensor supplies the length inherited by all preceding tensors.
    length = DynamicDim("length", min=1, max=32)
    graph.dynamic_shapes = {("cache", count - 1): (BatchDim("batch", min=1, max=8), 2, length, 4)}
    first, _ = graph.input_spec.tensor_data[0]
    assert graph.get_shared_input_dimension(first) == (2, length)
    assert graph.batch_size_range() == (2, 4)
    record_timings({"batch_size_range": graph.batch_size_range}, gc_enabled=False, record_property=record_property)
