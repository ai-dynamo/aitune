# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for graph spec."""

import pytest
import torch

from aitune.torch.dynamic_shapes import BatchDim, DynamicDim
from aitune.torch.module.forward_effects_spec import ForwardEffectsSpec
from aitune.torch.module.forward_signature import ForwardSignature
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_metadata import SampleMetadata
from tests.utilities.helpers import make_graph_spec, make_input_metadata, update_input_spec


def _forward(x, y):
    return x, y


FORWARD_SIGNATURE = ForwardSignature.from_callable(_forward)


def _input_metadata(*shapes: tuple[int, ...], batch_size: int | None = None) -> SampleMetadata:
    inputs = {name: torch.randn(*shape) for name, shape in zip(("x", "y"), shapes, strict=True)}
    return SampleMetadata.from_inputs(inputs, batch_size=batch_size)


def _output_metadata(*shapes: tuple[int, ...], batch_size: int | None = None) -> SampleMetadata:
    outputs = tuple(torch.randn(*shape) for shape in shapes)
    return SampleMetadata.from_outputs(outputs[0] if len(outputs) == 1 else outputs, batch_size=batch_size)


def _graph_spec(batch_size: int | None = None) -> GraphSpec:
    return GraphSpec(
        name="test_graph",
        input_spec=_input_metadata((1, 3), (2, 5), batch_size=batch_size),
        output_spec=_output_metadata((1, 7), batch_size=batch_size),
        forward_signature=FORWARD_SIGNATURE,
        forward_effects_spec=ForwardEffectsSpec(None),
    )


def _batching_graph_spec() -> GraphSpec:
    def forward(x, *, mask):
        return x, mask

    forward_signature = ForwardSignature.from_callable(forward)
    input_spec = make_input_metadata(
        forward_signature,
        ((torch.randn(2, 3),), {"mask": torch.randn(4, 5)}),
        batch_size=2,
    )
    input_spec.update_shapes_seen(
        make_input_metadata(
            forward_signature,
            ((torch.randn(3, 3),), {"mask": torch.randn(6, 5)}),
            batch_size=3,
        )
    )
    return GraphSpec(
        name="batching_graph",
        input_spec=input_spec,
        output_spec=_output_metadata((2, 7), batch_size=2),
        forward_signature=forward_signature,
        forward_effects_spec=ForwardEffectsSpec(None),
    )


def test_update_shapes_seen_updates_input_and_output_specs():
    graph_spec = _graph_spec(batch_size=1)
    inputs_metadata = _input_metadata((4, 3), (8, 5), batch_size=4)
    outputs_metadata = _output_metadata((4, 7), batch_size=4)

    graph_spec.update_shapes_seen(inputs_metadata, outputs_metadata)

    assert graph_spec.input_spec.tensor_specs[0].shape == ["batch0", 3]
    assert graph_spec.input_spec.tensor_specs[0].min_shape == [1, 3]
    assert graph_spec.input_spec.tensor_specs[0].max_shape == [4, 3]
    assert graph_spec.input_spec.tensor_specs[1].shape == ["batch0", 5]
    assert graph_spec.input_spec.tensor_specs[1].min_shape == [2, 5]
    assert graph_spec.input_spec.tensor_specs[1].max_shape == [8, 5]
    assert graph_spec.output_spec.tensor_specs[0].shape == ["batch0", 7]
    assert graph_spec.output_spec.tensor_specs[0].max_shape == [4, 7]


def test_graph_spec_tracks_post_call_input_metadata():
    input_spec = _input_metadata((1, 3), (2, 5))
    post_input_spec = _input_metadata((4, 3), (2, 5))
    graph_spec = GraphSpec(
        name="test_graph",
        input_spec=input_spec,
        output_spec=_output_metadata((1, 7)),
        forward_signature=FORWARD_SIGNATURE,
        forward_effects_spec=ForwardEffectsSpec(None),
        post_input_spec=post_input_spec,
    )

    assert graph_spec.input_spec is input_spec
    assert graph_spec.post_input_spec is post_input_spec


def test_graph_spec_allows_missing_post_call_metadata():
    input_spec = _input_metadata((1, 3), (2, 5))
    graph_spec = GraphSpec(
        name="test_graph",
        input_spec=input_spec,
        output_spec=_output_metadata((1, 7)),
        forward_signature=FORWARD_SIGNATURE,
        forward_effects_spec=ForwardEffectsSpec(None),
    )

    assert graph_spec.post_input_spec is None


def test_make_batch_preserves_call_layout_and_resizes_inputs():
    graph_spec = _batching_graph_spec()

    args, kwargs = graph_spec.make_batch(
        (),
        {"mask": torch.randn(2, 5), "x": torch.randn(1, 3)},
        batch_size=5,
    )

    assert args == ()
    assert kwargs["x"].shape == (5, 3)
    assert kwargs["mask"].shape == (10, 5)


@pytest.mark.parametrize("max_batch_size", [2, 8])
def test_update_max_batch_size_updates_input_and_output_specs(max_batch_size):
    graph_spec = _batching_graph_spec()
    graph_spec.output_spec = _output_metadata((2, 7), (4, 9), (5,), batch_size=2)
    graph_spec.output_spec.update_shapes_seen(_output_metadata((3, 11), (6, 9), (5,), batch_size=3))

    graph_spec.update_max_batch_size(max_batch_size)

    expected_max = max(3, max_batch_size)
    tensor_specs = {locator.path: tensor_spec for locator, tensor_spec in graph_spec.input_spec.tensor_data}
    assert tensor_specs["x"].min_shape == [2, 3]
    assert tensor_specs["x"].max_shape == [expected_max, 3]
    assert tensor_specs["mask"].min_shape == [4, 5]
    assert tensor_specs["mask"].max_shape == [2 * expected_max, 5]
    output_specs = graph_spec.output_spec.tensor_specs
    assert output_specs[0].min_shape == [2, 7]
    assert output_specs[0].max_shape == [expected_max, 11]
    assert output_specs[1].min_shape == [4, 9]
    assert output_specs[1].max_shape == [2 * expected_max, 9]
    assert output_specs[2].min_shape == output_specs[2].max_shape == [5]


def test_update_max_batch_size_preserves_outputs_without_known_batch_axes():
    graph_spec = _batching_graph_spec()

    graph_spec.update_max_batch_size(8)

    assert graph_spec.output_spec.tensor_specs[0].min_shape == [2, 7]
    assert graph_spec.output_spec.tensor_specs[0].max_shape == [2, 7]


@pytest.mark.parametrize("second_input_max, expected_max", [(4, 4), (16, 8)])
def test_effective_output_shapes_intersect_explicit_and_scaled_input_batch_ranges(second_input_max, expected_max):
    graph_spec = _graph_spec(batch_size=1)
    graph_spec.output_spec = _output_metadata((2, 7), (5,), batch_size=1)
    graph_spec.update_shapes_seen(
        _input_metadata((4, 3), (8, 5), batch_size=4),
        _output_metadata((8, 11), (5,), batch_size=4),
    )
    graph_spec.dynamic_shapes = {"x": (BatchDim("batch", min=2, max=8), 3)}
    graph_spec.input_spec.tensor_specs[1].max_shape[0] = 2 * second_input_max
    batched, static = graph_spec.output_spec.tensor_specs

    assert graph_spec.get_effective_output_shapes(batched) == ([4, 7], [2 * expected_max, 11])
    assert graph_spec.get_effective_output_shapes(static) == ([5], [5])
    assert batched.min_shape == [2, 7]
    assert batched.max_shape == [8, 11]


def test_effective_output_shapes_reject_disjoint_input_batch_ranges():
    graph_spec = _batching_graph_spec()
    graph_spec.dynamic_shapes = {"x": (BatchDim("batch", min=8, max=16), 3)}

    with pytest.raises(ValueError, match="no shared logical batch range"):
        graph_spec.get_effective_output_shapes(graph_spec.output_spec.tensor_specs[0])


def test_effective_output_shapes_preserve_observations_without_logical_input_batch_axes():
    graph_spec = _graph_spec(batch_size=1)
    graph_spec.update_shapes_seen(
        _input_metadata((4, 3), (8, 5), batch_size=4),
        _output_metadata((4, 7), batch_size=4),
    )
    graph_spec.dynamic_shapes = {
        "x": (DynamicDim("length", min=1, max=16), 3),
        "y": (DynamicDim("other_length", min=1, max=32), 5),
    }

    assert graph_spec.get_effective_output_shapes(graph_spec.output_spec.tensor_specs[0]) == ([1, 7], [4, 7])


def test_get_max_batch_size_returns_largest_local_batch_axis():
    graph_spec = _graph_spec(batch_size=1)
    graph_spec.update_shapes_seen(
        _input_metadata((4, 3), (8, 5), batch_size=4),
        _output_metadata((4, 7), batch_size=4),
    )

    assert graph_spec.get_max_batch_size() == 8


def test_get_max_batch_size_normalized_divides_batch_axes_by_multipliers():
    graph_spec = _graph_spec(batch_size=1)
    graph_spec.update_shapes_seen(
        _input_metadata((4, 3), (8, 5), batch_size=4),
        _output_metadata((4, 7), batch_size=4),
    )

    assert graph_spec.get_max_batch_size(normalized=True) == 4


def test_get_max_batch_size_returns_one_without_batch_axes():
    graph_spec = _graph_spec()

    assert graph_spec.get_max_batch_size() == 1
    assert graph_spec.get_max_batch_size(normalized=True) == 1


def test_get_min_batch_size_returns_smallest_local_batch_axis():
    graph_spec = _graph_spec(batch_size=1)
    graph_spec.update_shapes_seen(
        _input_metadata((4, 3), (8, 5), batch_size=4),
        _output_metadata((4, 7), batch_size=4),
    )

    assert graph_spec.get_min_batch_size() == 1


def test_get_min_batch_size_normalized_divides_batch_axes_by_multipliers():
    def forward(x):
        return x

    # A module that receives a doubled batch, recorded at logical batch sizes 2 and 3.
    graph_spec = make_graph_spec(forward, ((torch.randn(4, 3),), {}), batch_size=2)
    update_input_spec(graph_spec, ((torch.randn(6, 3),), {}), batch_size=3)

    assert (graph_spec.get_min_batch_size(), graph_spec.get_max_batch_size()) == (4, 6)
    assert (graph_spec.get_min_batch_size(normalized=True), graph_spec.get_max_batch_size(normalized=True)) == (2, 3)


def test_get_shared_batch_size_range_intersects_explicit_and_inferred_ranges():
    def forward(x, y):
        return x

    # x receives a doubled batch, recorded at logical batch sizes 3 and 4.
    graph_spec = make_graph_spec(forward, ((torch.randn(6, 3), torch.randn(3, 3)), {}), batch_size=3)
    update_input_spec(graph_spec, ((torch.randn(8, 3), torch.randn(4, 3)), {}), batch_size=4)
    assert graph_spec.get_shared_batch_size_range() == (3, 4)

    graph_spec.dynamic_shapes = {"y": (BatchDim("batch", min=4, opt=4, max=8), 3)}
    assert graph_spec.get_shared_batch_size_range() == (4, 4)

    graph_spec.dynamic_shapes = {"y": (BatchDim("batch", min=5, opt=6, max=8), 3)}
    assert graph_spec.get_shared_batch_size_range() is None


def test_get_shared_batch_size_range_divides_explicit_bounds_by_multiplier():
    def forward(x, y):
        return x

    # x receives a doubled batch, recorded at logical batch sizes 1 and 8; y is inferred.
    graph_spec = make_graph_spec(forward, ((torch.randn(2, 3), torch.randn(1, 3)), {}), batch_size=1)
    update_input_spec(graph_spec, ((torch.randn(16, 3), torch.randn(8, 3)), {}), batch_size=8)

    # Explicit x bounds are physical rows: only logical batch 2 keeps x within 3..4 rows.
    graph_spec.dynamic_shapes = {"x": (BatchDim("batch", min=3, opt=4, max=4), 3)}
    assert graph_spec.get_shared_batch_size_range() == (2, 2)

    # 10..16 rows of x are logical batches 5..8, which y's inferred 1..8 still covers.
    graph_spec.dynamic_shapes = {"x": (BatchDim("batch", min=10, opt=16, max=16), 3)}
    assert graph_spec.get_shared_batch_size_range() == (5, 8)


def test_get_min_batch_size_returns_none_without_batch_axes():
    graph_spec = _graph_spec()

    assert graph_spec.get_min_batch_size() is None


def test_explicit_shapes_override_inferred_ranges():
    graph_spec = _graph_spec(batch_size=1)
    graph_spec.dynamic_shapes = {
        "x": (BatchDim("batch", min=1, opt=2, max=4), 3),
        "y": (2, DynamicDim("sequence", min=1, opt=8, max=16)),
    }
    tensor_data = {locator.path: (locator, tensor_spec) for locator, tensor_spec in graph_spec.input_spec.tensor_data}

    assert graph_spec.get_effective_input_shapes(*tensor_data["x"]) == ([1, 3], [2, 3], [4, 3])
    assert graph_spec.get_effective_input_shapes(*tensor_data["y"]) == ([2, 1], [2, 8], [2, 16])
    assert graph_spec.get_min_batch_size() == 1


def test_to_dict_and_from_dict_round_trip():
    graph_spec = _graph_spec(batch_size=1)
    graph_spec.update_shapes_seen(
        _input_metadata((4, 3), (8, 5), batch_size=4),
        _output_metadata((4, 7), batch_size=4),
    )

    restored = GraphSpec.from_dict(graph_spec.to_dict())

    assert restored == graph_spec


def test_explicit_shapes_round_trip(tmp_path):
    graph_spec = _graph_spec(batch_size=1)
    graph_spec.dynamic_shapes = {
        "x": (BatchDim("batch", min=1, opt=2, max=4), 3),
        ("options", "mask"): (2, DynamicDim("sequence", min=1, opt=8, max=16)),
    }

    state = graph_spec.to_dict()
    checkpoint = tmp_path / "graph_spec.pt"
    torch.save(state, checkpoint)
    restored = GraphSpec.from_dict(torch.load(checkpoint, weights_only=False))

    assert state["dynamic_shapes"] == graph_spec.dynamic_shapes
    assert restored == graph_spec


def test_from_dict_rejects_invalid_type():
    with pytest.raises(ValueError, match="Invalid dictionary format for GraphSpec"):
        GraphSpec.from_dict({"type": "TensorSpec"})


def test_string_representations_include_graph_name_and_specs():
    graph_spec = _graph_spec()

    assert str(graph_spec).startswith("Name=test_graph\nInput_spec:")
    assert "Output_spec:" in str(graph_spec)
    assert repr(graph_spec) == str(graph_spec)
