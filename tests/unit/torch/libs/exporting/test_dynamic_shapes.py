# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for flat-boundary dynamic-shape helpers."""

import pytest
import torch

from aitune.torch.dynamic_shapes import BatchDim, DynamicDim
from aitune.torch.libs.exporting.dynamic_shapes import build_dynamic_shapes, prepare_export_sample
from tests.utilities.helpers import make_graph_spec, update_input_spec


def nested_inputs(x, cache, options):
    return x, cache, options


def first_value(values):
    return values[0]


def single_input(x):
    return x


def two_inputs(x, y):
    return x, y


def flat_shapes(graph_spec, *, use_dynamic=True):
    dynamic_shapes = build_dynamic_shapes(graph_spec, use_dynamic=use_dynamic)
    assert dynamic_shapes is not None
    return dynamic_shapes["flat_inputs"]


def dynamic_graph_spec(first, second, *, first_batch_size=2, second_batch_size=2):
    sample = ((first,), {})
    graph_spec = make_graph_spec(single_input, sample, batch_size=first_batch_size)
    update_input_spec(graph_spec, ((second,), {}), batch_size=second_batch_size)
    return sample, graph_spec


def test_build_dynamic_shapes_returns_none_for_static_inputs():
    sample = ((torch.randn(2, 32),), {})
    graph_spec = make_graph_spec(single_input, sample, batch_size=2)

    assert build_dynamic_shapes(graph_spec) is None


@pytest.mark.parametrize(
    ("first", "second", "batch_sizes", "dynamic_axes"),
    [
        pytest.param((1, 32), (2, 32), (1, 2), {0}, id="batch"),
        pytest.param((2, 5), (2, 7), (2, 2), {1}, id="sequence"),
        pytest.param((1, 5), (2, 7), (1, 2), {0, 1}, id="batch-and-sequence"),
    ],
)
def test_build_dynamic_shapes_marks_varying_axes(first, second, batch_sizes, dynamic_axes):
    _, graph_spec = dynamic_graph_spec(
        torch.randn(*first),
        torch.randn(*second),
        first_batch_size=batch_sizes[0],
        second_batch_size=batch_sizes[1],
    )

    (axes,) = flat_shapes(graph_spec)

    assert axes.keys() == dynamic_axes
    assert all(dimension is torch.export.Dim.DYNAMIC for dimension in axes.values())


def test_build_dynamic_shapes_requires_inferred_batch_axes_to_stay_dynamic():
    _, graph_spec = dynamic_graph_spec(
        torch.randn(2, 4),
        torch.randn(4, 4),
        first_batch_size=1,
        second_batch_size=2,
    )

    (automatic_axes,) = flat_shapes(graph_spec)
    (bounded_axes,) = flat_shapes(graph_spec, use_dynamic=False)

    assert automatic_axes[0] is torch.export.Dim.DYNAMIC
    assert (bounded_axes[0].min, bounded_axes[0].max) == (2, 4)


def test_build_dynamic_shapes_preserves_flat_tensor_order_for_nested_inputs():
    sample = (
        (
            torch.randn(2, 4),
            [torch.randn(2, 4), None],
            {"mask": torch.randn(2, 4), "scale": 1.0},
        ),
        {},
    )
    graph_spec = make_graph_spec(nested_inputs, sample, batch_size=2)
    update_input_spec(
        graph_spec,
        (
            (
                torch.randn(3, 4),
                [torch.randn(3, 4), None],
                {"mask": torch.randn(3, 4), "scale": 1.0},
            ),
            {},
        ),
        batch_size=3,
    )

    shapes = flat_shapes(graph_spec)

    assert len(shapes) == len(graph_spec.input_spec.tensor_data) == 3
    assert all(0 in axes for axes in shapes)


def test_bounded_dynamic_shape_uses_an_identifier_for_nested_tensor_paths():
    """Use a valid symbolic dimension name without changing the recorded bounds.

    Args:
        None.

    Returns:
        None.
    """
    sample = ((torch.ones(1), [torch.ones(1, 2)], {}), {})
    graph_spec = make_graph_spec(nested_inputs, sample, batch_size=1)
    update_input_spec(graph_spec, ((torch.ones(1), [torch.ones(1, 4)], {}), {}), batch_size=1)

    _, cache_axes = flat_shapes(graph_spec, use_dynamic=False)

    assert cache_axes[1].__name__.isidentifier()
    assert (cache_axes[1].min, cache_axes[1].max) == (2, 4)


@pytest.mark.parametrize("use_dynamic", [True, False], ids=["dynamic-hints", "bounded"])
def test_build_dynamic_shapes_shares_matching_dimensions(use_dynamic):
    sample = ((torch.randn(2, 5), torch.randn(2, 5)), {})
    graph_spec = make_graph_spec(two_inputs, sample, batch_size=2)
    update_input_spec(graph_spec, ((torch.randn(2, 9), torch.randn(2, 9)), {}), batch_size=2)

    x_shapes, y_shapes = flat_shapes(graph_spec, use_dynamic=use_dynamic)

    assert x_shapes[1] is y_shapes[1]
    if not use_dynamic:
        assert (x_shapes[1].min, x_shapes[1].max) == (5, 9)


def test_build_dynamic_shapes_honors_explicit_definitions():
    sample = ((torch.randn(2, 4), torch.randn(2, 4)), {})
    graph_spec = make_graph_spec(two_inputs, sample, batch_size=2)
    graph_spec.dynamic_shapes = {
        "x": (BatchDim("batch", min=1, opt=2, max=8), DynamicDim("sequence", min=1, opt=4, max=16)),
        "y": (BatchDim("batch", min=1, opt=2, max=8), DynamicDim("sequence", min=1, opt=4, max=16)),
    }

    x_shapes, y_shapes = flat_shapes(graph_spec)
    explicit_x, explicit_y = flat_shapes(graph_spec, use_dynamic=False)

    assert x_shapes[0] is y_shapes[0]
    assert (x_shapes[0].min, x_shapes[0].max) == (1, 8)
    assert (x_shapes[1].min, x_shapes[1].max) == (1, 16)
    assert explicit_x[1] is explicit_y[1]
    assert explicit_x[1].__name__ == "sequence"


@pytest.mark.parametrize(
    ("first", "second", "batch_sizes", "expected_shape"),
    [
        pytest.param((2, 1), (2, 3), (2, 2), (2, 2), id="dynamic-axis"),
        pytest.param((1, 4), (2, 4), (1, 2), (2, 4), id="batch-axis"),
        pytest.param((2, 3), (2, 5), (2, 2), (2, 3), id="already-large"),
    ],
)
def test_prepare_export_sample_avoids_size_one_dynamic_hints(first, second, batch_sizes, expected_shape):
    sample, graph_spec = dynamic_graph_spec(
        torch.randn(*first),
        torch.randn(*second),
        first_batch_size=batch_sizes[0],
        second_batch_size=batch_sizes[1],
    )

    args, _ = prepare_export_sample(sample, graph_spec)

    assert args[0].shape == expected_shape


@pytest.mark.parametrize(
    "runtime_tail",
    [
        pytest.param([], id="missing-leaf"),
        pytest.param([None], id="changed-leaf-type"),
    ],
)
def test_prepare_export_sample_tolerates_runtime_structure_changes(runtime_tail):
    recorded = (([torch.ones(1), torch.ones(1)],), {})
    graph_spec = make_graph_spec(first_value, recorded, torch.ones(1))
    update_input_spec(graph_spec, (([torch.ones(3), torch.ones(3)],), {}))
    runtime_sample = (([torch.ones(1), *runtime_tail],), {})

    args, kwargs = prepare_export_sample(runtime_sample, graph_spec)

    assert args[0][0].shape == (2,)
    assert args[0][1:] == runtime_tail
    assert kwargs == {}


@pytest.mark.parametrize(
    ("min_batch_size", "max_batch_size", "expected_batch_size"),
    [(1, 1, 1), (1, 8, 2), (4, 8, 4), (4, 4, 4), (4, 1024, 4)],
    ids=["static-one", "dynamic-from-one", "minimum-above-two", "static-above-two", "large-maximum"],
)
def test_prepare_export_sample_uses_smallest_valid_batch(min_batch_size, max_batch_size, expected_batch_size):
    # Start at the maximum so this also verifies that preparation reduces an oversized example.
    tensor = torch.ones(max_batch_size, 3)
    sample = ((), {"x": tensor})
    graph_spec = make_graph_spec(single_input, sample, batch_size=max_batch_size)
    update_input_spec(graph_spec, ((), {"x": torch.ones(min_batch_size, 3)}), batch_size=min_batch_size)

    args, kwargs = prepare_export_sample(sample, graph_spec)

    assert args == ()
    assert kwargs["x"].shape == (expected_batch_size, 3)
    assert min_batch_size <= kwargs["x"].shape[0] <= max_batch_size
    assert tensor.shape == (max_batch_size, 3)


def test_prepare_export_sample_preserves_keyword_call_layout():
    first = torch.randn(1, 4)
    second = torch.randn(2, 4)
    sample = ((), {"x": first})
    graph_spec = make_graph_spec(single_input, sample, first, batch_size=1)
    update_input_spec(graph_spec, ((), {"x": second}), batch_size=2)

    args, kwargs = prepare_export_sample(sample, graph_spec)

    assert args == ()
    assert kwargs["x"].shape == (2, 4)


def test_prepare_export_sample_normalizes_doubled_batch_axis():
    sample = ((torch.randn(4, 3),), {})
    graph_spec = make_graph_spec(single_input, sample, batch_size=2)
    update_input_spec(graph_spec, ((torch.randn(6, 3),), {}), batch_size=3)

    (x,), _ = prepare_export_sample(sample, graph_spec)

    assert x.shape == (4, 3)


def test_prepare_export_sample_intersects_explicit_physical_batch_bounds():
    sample = ((torch.randn(4, 3), torch.randn(2, 5)), {})
    graph_spec = make_graph_spec(two_inputs, sample, batch_size=2)
    update_input_spec(graph_spec, ((torch.randn(6, 3), torch.randn(3, 5)), {}), batch_size=3)
    graph_spec.dynamic_shapes = {
        "x": (BatchDim("x_batch", min=4, max=6), 3),
        "y": (BatchDim("y_batch", min=2, max=8), 5),
    }

    (x, y), _ = prepare_export_sample(sample, graph_spec)

    assert (x.shape, y.shape) == ((4, 3), (2, 5))


def test_prepare_export_sample_expands_keyword_sequence_axis():
    """Keep keyword inputs when expanding a size-one non-batch dynamic axis."""
    first = torch.zeros(2, 1)
    sample = ((), {"x": first})
    graph_spec = make_graph_spec(single_input, sample, first, batch_size=2)
    update_input_spec(graph_spec, ((), {"x": torch.zeros(2, 6)}), batch_size=2)

    args, kwargs = prepare_export_sample(sample, graph_spec)

    assert args == ()
    assert kwargs["x"].shape == (2, 2)
    assert first.shape == (2, 1)
