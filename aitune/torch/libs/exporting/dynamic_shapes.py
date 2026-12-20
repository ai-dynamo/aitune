# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build dynamic shape rules and safe example inputs for exporters."""

import logging
from collections.abc import Sequence
from copy import deepcopy
from typing import Any, cast

import torch

from aitune.torch.dynamic_shapes import BatchDim, ShapeDefinition
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_store import Sample
from aitune.torch.module.tensor_spec import TensorSpec
from aitune.torch.utils.tensor import format_tensor_name

logger = logging.getLogger(__name__)

TorchDynamicShapes = dict[str, tuple[dict[int, Any], ...]]


def log_dynamic_shapes(dynamic_shapes: dict[str, Any] | None) -> None:
    """Write each dynamic shape rule to the debug log."""
    if dynamic_shapes is None:
        return

    logger.debug("Extracted dynamic shapes:")

    def _print(value: Any, path: str) -> None:
        """Log each value in a nested shape rule with its full path."""
        if isinstance(value, dict):
            for key, child in value.items():
                _print(child, f"{path}[{key!r}]")
        elif isinstance(value, list | tuple):
            for index, child in enumerate(value):
                _print(child, f"{path}[{index}]")
        elif isinstance(value, torch.export.dynamic_shapes._Dim):
            logger.debug("  %s: min:%d, max:%d, %s", path, value.min, value.max, str(value).split(".")[-1])
        elif value is not None:
            logger.debug("  %s: %s", path, value)

    _print(dynamic_shapes, "dynamic_shapes")


def make_batch_dim(tensor_specs: Sequence[TensorSpec]) -> torch.export.Dim | None:
    """Create one shared export dimension for all recorded batch axes.

    Axis multipliers convert recorded sizes to logical batch sizes: axes of size B and 2*B
    share the same batch dimension. Return None when no batch axis exists or its range is static.
    """
    if not any(ts.has_batch_axis() for ts in tensor_specs):
        return None
    min_val = float("inf")
    max_val = 0
    for tensor_spec in tensor_specs:
        for axis, multiplier in tensor_spec.get_batch_axis_multipliers().items():
            min_val = min(min_val, tensor_spec.min_shape[axis] // multiplier)
            max_val = max(max_val, tensor_spec.max_shape[axis] // multiplier)
    if min_val == max_val:
        return None
    return torch.export.Dim("batch", min=int(min_val), max=int(max_val))


def axis_dims_for_tensor(
    tensor_spec: TensorSpec,
    batch_dim: Any,
    *,
    tensor_name: str,
    use_dynamic: bool = True,
    dim_cache: dict[str | tuple[int, int], torch.export.Dim] | None = None,
    shared_axes: dict[int, str] | None = None,
) -> dict[int, Any]:
    """Build export rules that keep recorded varying axes dynamic.

    Dynamic hints let Torch Export infer valid ranges and divisibility guards, but reject
    specialization to a constant. AUTO would allow an observed varying axis to become static.

    Args:
        tensor_spec: Recorded tensor metadata.
        batch_dim: Shared logical batch dimension, if any.
        tensor_name: Name used for inferred dimensions.
        use_dynamic: Use dynamic hints for axes without a shared name.
        dim_cache: Previously built named dimensions and inferred ranges.
        shared_axes: Adapter group name for each shared non-batch axis.

    Returns:
        Export rules keyed by axis.
    """
    axis_dims: dict[int, Any] = {}
    if batch_dim is not None:
        for axis, multiplier in tensor_spec.get_batch_axis_multipliers().items():
            if use_dynamic:
                axis_dims[axis] = torch.export.Dim.DYNAMIC
            else:
                axis_dims[axis] = batch_dim if multiplier == 1 else multiplier * batch_dim
    for index, entry in enumerate(tensor_spec.shape):
        if not isinstance(entry, str) or not entry.startswith("dim"):
            continue
        if tensor_spec.min_shape[index] == tensor_spec.max_shape[index]:
            continue
        name = shared_axes.get(index) if shared_axes is not None else None
        if use_dynamic and name is None:
            axis_dims[index] = torch.export.Dim.DYNAMIC
            continue
        key = (tensor_spec.min_shape[index], tensor_spec.max_shape[index])
        cache_key = name if name is not None else key
        if dim_cache is not None and cache_key in dim_cache:
            axis_dims[index] = dim_cache[cache_key]
            continue
        dim = torch.export.Dim(name or f"{tensor_name}_dim_{index}", min=key[0], max=key[1])
        if dim_cache is not None:
            dim_cache[cache_key] = dim
        axis_dims[index] = dim
    return axis_dims


def axis_dims_for_shape_definition(
    definition: ShapeDefinition,
    dim_cache: dict[str, Any],
    *,
    use_dynamic: bool = True,
    shared_axes: dict[int, str] | None = None,
) -> dict[int, Any]:
    """Build export rules from a shape definition provided by the user.

    Args:
        definition: User-defined tensor dimensions.
        dim_cache: Previously built explicit dimensions keyed by name.
        use_dynamic: Use dynamic hints for independent non-batch axes.
        shared_axes: Adapter axes that require named dimensions.

    Returns:
        Export rules keyed by axis.
    """
    axis_dims = {}
    for axis, dimension in enumerate(definition):
        if isinstance(dimension, int):
            continue
        if use_dynamic and not isinstance(dimension, BatchDim) and (shared_axes is None or axis not in shared_axes):
            axis_dims[axis] = torch.export.Dim.DYNAMIC(min=dimension.min, max=dimension.max)
            continue
        if dimension.name not in dim_cache:
            dim_cache[dimension.name] = torch.export.Dim(
                dimension.name,
                min=dimension.min,
                max=dimension.max,
            )
        axis_dims[axis] = dim_cache[dimension.name]
    return axis_dims


def _shared_axis_names(graph_spec: GraphSpec) -> dict[int, str]:
    """Reserve user dimension names before assigning one name per adapter group.

    Torch Export identifies dimensions by name even when they come from separate
    caches. A user definition on a later input can otherwise tie unrelated axes.

    Args:
        graph_spec: Recorded input groups and explicit shape definitions.

    Returns:
        A distinct export name for each graph-wide group.
    """
    reserved = {
        dim.name for definition in graph_spec.dynamic_shapes.values() for dim in definition if not isinstance(dim, int)
    }
    names = {}
    for _, group in graph_spec.input_spec.input_tensor_rules.values():
        if group in names:
            continue
        base = f"aitune_shared_axis_{group}"
        name = base
        suffix = 1
        while name in reserved:
            name = f"{base}_{suffix}"
            suffix += 1
        names[group] = name
        reserved.add(name)
    return names


def build_dynamic_shapes(
    graph_spec: GraphSpec,
    *,
    use_dynamic: bool = True,
) -> TorchDynamicShapes | None:
    """Build constraints for the flat tensor boundary passed to ``torch.export``.

    One axis dictionary is emitted per recorded input tensor, including an empty dictionary for
    a static tensor. For recorded paths ``x`` and ``("state", "bias")`` with batch axis zero,
    the rule is ``{"flat_inputs": ({0: batch}, {0: batch})}``. The key names the adapter's
    variadic parameter, not an original module argument. Return None when all rules are empty.

    Explicit user definitions replace inferred rules for their tensor. Inferred varying axes use
    DYNAMIC hints, or named bounded dimensions when use_dynamic is False. Named batch axes share
    a logical batch dimension with recorded multipliers. Bounded inferred axes with equal min/max
    ranges reuse a dimension, which also constrains their sizes to match. Explicit names share
    dimensions for batch axes and, when use_dynamic is False, for non-batch axes.
    Input adapters can also tie non-batch axes that must vary together.

    Generated dimension names use a sanitized tensor path and its input index. The sanitized path
    gives Torch Export a valid identifier; the index prevents different paths that sanitize to the
    same text from colliding. These names label symbolic dimensions, not ONNX tensor inputs.

    Args:
        graph_spec: Graph containing recorded tensor shapes and any explicit shape definitions.
        use_dynamic: Use DYNAMIC hints for inferred varying axes when True, or named bounded dimensions
            when False. Explicit batch dimensions retain their user-provided names in either mode.

    Returns:
        Shape rules under flat_inputs in recorded tensor order, or None when every input is static.
    """
    input_spec = graph_spec.input_spec
    inferred_tensor_specs = [
        tensor_spec
        for locator, tensor_spec in input_spec.tensor_data
        if graph_spec.get_shape_definition(locator) is None
    ]
    batch_dim = make_batch_dim(inferred_tensor_specs)
    shared_names = _shared_axis_names(graph_spec)
    dim_cache: dict[str | tuple[int, int], torch.export.Dim] = {}
    explicit_dim_cache: dict[str, Any] = {}

    result = []
    has_dynamic_axes = False
    for input_index, (locator, tensor_spec) in enumerate(input_spec.tensor_data):
        definition = graph_spec.get_shape_definition(locator)
        shared_axes: dict[int, str] = {}
        entry = input_spec.input_tensor_rules.get(locator)
        if entry is not None:
            rule, group = entry
            rank = len(tensor_spec.shape)
            if not rule.infer_shape_only and rule.axis is not None and -rank <= rule.axis < rank:
                shared_axes[rule.axis % rank] = shared_names[group]
        if definition is not None:
            dims = axis_dims_for_shape_definition(
                definition, explicit_dim_cache, use_dynamic=use_dynamic, shared_axes=shared_axes
            )
        elif tensor_spec.has_batch_axis() or tensor_spec.has_dynamic_axis():
            dims = axis_dims_for_tensor(
                tensor_spec,
                batch_dim,
                tensor_name=f"{format_tensor_name(locator.path, 'input')}_{input_index}",
                use_dynamic=use_dynamic,
                dim_cache=dim_cache,
                shared_axes=shared_axes,
            )
        else:
            dims = {}
        shared = graph_spec.get_shared_input_dimension(locator)
        if definition is None and shared is not None:
            axis, dimension = shared
            dims[axis] = axis_dims_for_shape_definition((dimension,), explicit_dim_cache, use_dynamic=False)[0]
        result.append(dims)
        has_dynamic_axes |= bool(dims)

    return {"flat_inputs": tuple(result)} if has_dynamic_axes else None


def prepare_export_sample(sample: Sample, graph_spec: GraphSpec) -> Sample:
    """Prepare a sample that keeps dynamic axes visible to Torch Export.

    Size-one examples can cause tracing to specialize a dimension intended to vary. Choose a batch
    above one when the recorded range permits it, and repeat size-one non-batch dynamic axes.
    For example, an observed sequence range 1..3 uses length 2 when the sample has length 1.
    These are tracing examples, not additional observations: recorded metadata remains unchanged,
    and the returned call preserves the sample's positional and keyword layout.
    """
    input_spec = graph_spec.input_spec

    if input_spec.has_batch_axis():
        # make_batch multiplies each axis, so select its logical batch from the shared physical constraints.
        min_batch_size, max_batch_size = graph_spec.batch_size_range() or (1, 1)
        # Use the smallest allowed batch, avoiding size-one specialization when the range permits it.
        batch_size = min(max_batch_size, max(min_batch_size, 2))
        args, kwargs = graph_spec.make_batch(*sample, batch_size=batch_size)
    else:
        args, kwargs = deepcopy(sample)

    call_layout = graph_spec.forward_signature.capture_call_layout(args, kwargs)
    forward_inputs = graph_spec.forward_signature.normalize(args, kwargs)
    for locator, tensor_spec in input_spec.tensor_data:
        try:
            tensor = locator.get_value(forward_inputs.arguments)
        except (IndexError, KeyError):
            continue
        if not isinstance(tensor, torch.Tensor):
            continue
        modified = False
        definition = graph_spec.get_shape_definition(locator)
        if definition is not None:
            dynamic_axes = [axis for axis, dimension in enumerate(definition) if not isinstance(dimension, int)]
        else:
            dynamic_axes = [
                axis
                for axis, entry in enumerate(tensor_spec.shape)
                if (
                    isinstance(entry, str)
                    and entry.startswith("dim")
                    and tensor_spec.min_shape[axis] < tensor_spec.max_shape[axis]
                    and tensor_spec.max_shape[axis] >= 2
                )
            ]
            # A single observation can hide a dynamic axis inherited from another adapter input.
            shared = graph_spec.get_shared_input_dimension(locator)
            if shared is not None and shared[0] not in dynamic_axes:
                dynamic_axes.append(shared[0])
        for axis in dynamic_axes:
            if tensor.shape[axis] <= 1:
                tensor = torch.cat([tensor, tensor], dim=axis)
                modified = True
        if modified:
            forward_inputs.arguments = cast(dict[str, Any], locator.set_value(forward_inputs.arguments, tensor))
    return call_layout.restore(forward_inputs.arguments)
