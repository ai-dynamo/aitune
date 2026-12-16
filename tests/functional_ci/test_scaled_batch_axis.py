# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune a child whose input has twice as many rows as the pipeline batch."""

from functools import partial
from pathlib import Path

import pytest
import torch

import aitune.torch as ait
from aitune.torch.artifact import bounded_tensor_specs
from aitune.torch.dynamic_shapes import DynamicShapes
from aitune.torch.module.tuned_module import TunedModule
from tests.functional_ci.backends import TORCH_TENSORRT_SYMINT_XFAIL, BackendCase, with_backends
from tests.functional_ci.known_failures import TORCH_TENSORRT_UNBOUNDED_RANGE_XFAIL
from tests.functional_ci.lifecycle import assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import (
    IN_FEATURES,
    OUT_FEATURES,
    DoubledBatchPipeline,
    MixedBatchProjection,
    make_input,
    make_mlp,
    run_mixed_batch_pipeline,
)


@pytest.mark.matrix("aot_tuning.models.scaled-batch-axis", "modes.aot-save-load")
@with_backends(
    "base", marks={"torch-tensorrt-jit": (TORCH_TENSORRT_SYMINT_XFAIL, TORCH_TENSORRT_UNBOUNDED_RANGE_XFAIL)}
)
def test_tune_child_with_doubled_batch_axis(case: BackendCase, device: torch.device, tmp_path: Path):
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

    checkpoint = tmp_path / "scaled-batch-axis.ait"
    ait.save(child, checkpoint)
    child.deactivate()
    restored = ait.load(make_mlp(device, seed=1), checkpoint)
    assert isinstance(restored, ait.Module)
    try:
        assert selected_backend(restored, type(backend)).key() == backend.key()
        restored_module = restored.module
        assert isinstance(restored_module, TunedModule)
        (restored_metadata,) = restored_module.backends
        (restored_input,) = restored_metadata.tensor_specs
        assert restored_input.get_batch_axis_multipliers() == {0: 2}
        assert (restored_input.min_shape[0], restored_input.max_shape[0]) == (4, 6)
        assert_matches_eager(
            DoubledBatchPipeline(restored).eval(), reference, device, case.tolerance, batch_sizes=(2, 3), seeds=(5, 7)
        )
    finally:
        restored.deactivate()


@pytest.mark.matrix("aot_tuning.models.scaled-batch-axis-with-explicit-bounds")
@pytest.mark.parametrize("explicit_doubled", [False, True], ids=["inferred-doubled", "explicit-doubled"])
@with_backends("base")
def test_tune_child_with_inferred_and_explicit_batch_bounds(
    case: BackendCase, explicit_doubled: bool, device: torch.device
):
    backend = case.factory()
    dynamic_shapes: DynamicShapes = {
        "conditioning": (ait.BatchDim("conditioning_batch", min=1, opt=3, max=8), IN_FEATURES)
    }
    if explicit_doubled:
        # Physical bounds 5..9 give logical bounds ceil(5/2)..floor(9/2), namely 3..4.
        dynamic_shapes["doubled"] = (ait.BatchDim("doubled_batch", min=5, opt=6, max=9), IN_FEATURES)
    child = ait.Module(
        MixedBatchProjection(device).eval(),
        "mixed-batch-projection",
        strategy=pinned_strategy(backend),
        dynamic_shapes=dynamic_shapes,
    )
    pipeline = partial(run_mixed_batch_pipeline, child)
    reference = partial(run_mixed_batch_pipeline, MixedBatchProjection(device).eval())

    # Both samples satisfy the explicit bounds. Taking the smallest logical minimum
    # and avoiding batch-one specialization yields batch 2, outside the inferred 3–4 range.
    ait.tune(
        pipeline,
        list(make_input(device, batch_size=4).unbind(0)),
        batch_sizes=[3, 4],
        max_num_batches_per_batch_size=1,
        device=device,
        ignore_failing_modules=False,
    )

    (graph_spec,) = child.graph_specs
    doubled, conditioning = graph_spec.input_spec.tensor_specs
    assert doubled.get_batch_axis_multipliers() == {0: 2}
    assert (doubled.min_shape[0], doubled.max_shape[0]) == (6, 8)
    assert conditioning.get_batch_axis_multipliers() == {0: 1}
    assert (conditioning.min_shape[0], conditioning.max_shape[0]) == (3, 4)
    assert graph_spec.dynamic_shapes == dynamic_shapes
    output_bounds = bounded_tensor_specs(graph_spec, "output")
    assert [(spec.min_shape, spec.max_shape) for spec in output_bounds] == [
        ((6, OUT_FEATURES), (8, OUT_FEATURES)),
        ((3, OUT_FEATURES), (4, OUT_FEATURES)),
    ]
    assert selected_backend(child, type(backend)).key() == backend.key()
    assert_matches_eager(pipeline, reference, device, case.tolerance, batch_sizes=(3, 4), seeds=(5, 7))
