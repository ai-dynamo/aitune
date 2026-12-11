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
    tensor_spec,
    batch_dim: Any,
    *,
    tensor_name: str,
    use_dynamic: bool = True,
    dim_cache: dict | None = None,
    shared_axes: dict[int, str] | None = None,
) -> dict[int, Any]:
    """Build export rules that keep recorded varying axes dynamic.

    Dynamic hints let Torch Export infer valid ranges and divisibility guards, but reject
    specialization to a constant. AUTO would allow an observed varying axis to become static.

    The caller translates shared-axis rules stored in GraphSpec.input_spec into shared_axes for
    this tensor. Those rules declare non-batch axes on different tensors that must have equal sizes.
    For those axes, use a named Dim even when use_dynamic is True. Reusing the same name through
    dim_cache makes the equality explicit instead of leaving Torch Export to infer it. For example,
    passing shared_axes={2: "cache_length"} for both cache keys and values ties their sequence lengths
    when axis 2 varies. The adapter supplies this relationship; matching sizes alone do not declare it.

    Args:
        tensor_spec: Recorded tensor shape, bounds, and batch-axis multipliers.
        batch_dim: Shared batch dimension, or None when no varying batch dimension exists.
        tensor_name: Prefix for names of dimensions without an adapter-provided name.
        use_dynamic: Use DYNAMIC hints for axes without an explicit equality relationship.
            If False, use named bounded dimensions for all varying axes.
        dim_cache: Cache shared across tensor calls. Adapter names identify shared dimensions;
            other named non-batch dimensions reuse entries by their recorded minimum and maximum.
        shared_axes: Export names derived from the graph's recorded tensor rules, keyed by non-negative
            non-batch axis index. Equal names reuse a Dim when the calls share dim_cache.

    Returns:
        Mapping from varying axis indices to export dimensions or dynamic hints. Static axes are omitted.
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

    The caller derives shared_axes from GraphSpec.input_spec. Keep named dimensions for batch axes
    and those shared axes, even when use_dynamic is True. Here the user's dimension names determine
    reuse; shared_axes selects the axes but does not replace those names. Shared axes therefore need
    matching user definitions.

    Args:
        definition: User-provided fixed sizes and dynamic dimension definitions for one tensor.
        dim_cache: Named dimensions shared across calls, keyed by the user's dimension names.
        use_dynamic: Use bounded DYNAMIC hints for non-batch axes that are not declared shared.
            If False, retain names for every dynamic dimension.
        shared_axes: Export names derived from the graph's recorded tensor rules, keyed by non-negative
            non-batch axis index. Only the indices are used here; names come from definition.

    Returns:
        Mapping from explicitly dynamic axis indices to named dimensions or bounded dynamic hints.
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

    Explicit user definitions replace inferred rules for their tensor. Inferred varying axes normally
    use DYNAMIC hints, or named bounded dimensions when use_dynamic is False. Shared-axis relationships
    are recorded in graph_spec.input_spec.input_tensor_rules, where input adapters declare non-batch
    axes that must stay equal across tensors, such as key and value cache lengths. Translate those
    rules into shared_axes mappings for the per-tensor helpers; these mappings are export details,
    not additional graph configuration. Those axes use shared named dimensions in both modes.
    Generated names identify a group within one input object, so two independent caches do not
    acquire an equality constraint just because
    their adapters use the same group number.

    Named batch axes share a batch dimension with recorded multipliers. Other bounded inferred
    non-batch axes reuse dimensions by their minimum and maximum, which also constrains their sizes
    to match. Explicit definitions share dimensions by the user's names for batch axes, adapter-declared
    shared axes, and all dynamic axes when use_dynamic is False.

    Args:
        graph_spec: Graph containing recorded input shapes, explicit definitions, and adapter tensor rules.
        use_dynamic: Use dynamic hints where no named shared dimension is required. If False, use named bounded
            dimensions.

    Returns:
        Constraints under the adapter parameter name flat_inputs, in recorded tensor order, or None when every input
        is static.
    """
    input_spec = graph_spec.input_spec
    inferred_tensor_specs = [
        tensor_spec
        for locator, tensor_spec in input_spec.tensor_data
        if graph_spec.get_shape_definition(locator) is None
    ]
    batch_dim = make_batch_dim(inferred_tensor_specs)
    dim_cache: dict = {}
    explicit_dim_cache: dict[str, Any] = {}

    result = []
    has_dynamic_axes = False
    for locator, tensor_spec in input_spec.tensor_data:
        definition = graph_spec.get_shape_definition(locator)
        shared_axes = {}
        if (entry := input_spec.input_tensor_rules.get(locator)) is not None:
            rule, group = entry
            if rule.axis is not None:
                shared_axes[rule.axis % len(tensor_spec.shape)] = f"aitune_shared_axis_{group}"
        if definition is not None:
            dims = axis_dims_for_shape_definition(
                definition, explicit_dim_cache, use_dynamic=use_dynamic, shared_axes=shared_axes
            )
        elif tensor_spec.has_batch_axis() or tensor_spec.has_dynamic_axis():
            dims = axis_dims_for_tensor(
                tensor_spec,
                batch_dim,
                tensor_name=locator.display_path,
                use_dynamic=use_dynamic,
                dim_cache=dim_cache,
                shared_axes=shared_axes,
            )
        else:
            dims = {}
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
        min_batch_size = graph_spec.get_min_batch_size() or 1
        max_batch_size = graph_spec.get_max_batch_size()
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
        for axis in dynamic_axes:
            if tensor.shape[axis] <= 1:
                tensor = torch.cat([tensor, tensor], dim=axis)
                modified = True
        if modified:
            forward_inputs.arguments = cast(dict[str, Any], locator.set_value(forward_inputs.arguments, tensor))
    return call_layout.restore(forward_inputs.arguments)
