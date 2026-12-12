# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check the rank and static input dimensions of an exported AOT graph.

This is not a symbolic constraint validator: ``None`` preserves a symbolic axis
without attempting to reconstruct its bounds or relationships. Static dimensions
come from the final export, not the observed samples or requested dynamic shapes.
"""

import torch
from torch.export.graph_signature import InputKind

from aitune.exceptions import AITuneUserInputError
from aitune.torch.module.graph_spec import GraphSpec

StaticInputShapes = tuple[tuple[int | None, ...], ...]


def capture_static_input_shapes(exported: torch.export.ExportedProgram, graph_spec: GraphSpec) -> StaticInputShapes:
    """Read final exported user shapes in the shared flat tensor input order.

    TorchExporter and backend inference both use GraphSpec's recorded tensor order.
    Lifted parameters/buffers are excluded, and repeated tensor inputs retain one
    entry per recorded path. No model forward, extra export or tensor copy occurs.
    """
    placeholders = [node for node in exported.graph.nodes if node.op == "placeholder"]
    user_values = [
        node.meta["val"]
        for node, spec in zip(placeholders, exported.graph_signature.input_specs, strict=True)
        if spec.kind == InputKind.USER_INPUT
    ]
    if len(user_values) != len(graph_spec.input_spec.tensor_data):
        raise RuntimeError("Exported AOT user inputs do not match the recorded flat tensor input count")

    shapes = []
    for (locator, _), value in zip(graph_spec.input_spec.tensor_data, user_values, strict=True):
        if not isinstance(value, torch.Tensor):
            raise RuntimeError(f"Exported AOT input '{locator.display_path}' is not a tensor")
        # Export can retain a constant-valued SymInt after specializing a requested dynamic axis.
        # maybe_as_int reads only constant expressions; it never guards/concretizes a symbolic axis.
        shapes.append(tuple(size if isinstance(size, int) else size.node.maybe_as_int() for size in value.shape))
    return tuple(shapes)


def check_static_input_shapes(
    shapes: StaticInputShapes,
    graph_spec: GraphSpec,
    flat_inputs: tuple[torch.Tensor, ...],
) -> None:
    """Check the tensors that will be passed to the compiled runner."""
    for (locator, _), expected, value in zip(graph_spec.input_spec.tensor_data, shapes, flat_inputs, strict=True):
        actual = tuple(value.shape)
        if len(actual) != len(expected) or any(
            size is not None and actual[axis] != size for axis, size in enumerate(expected)
        ):
            raise AITuneUserInputError(
                f"Compiled AOT input '{locator.display_path}' has shape {actual}, but the exported graph "
                f"requires {expected} (None denotes a symbolic dimension). Re-tune with representative "
                "samples or explicit dynamic shapes; the incompatible compiled runner was not called."
            )
