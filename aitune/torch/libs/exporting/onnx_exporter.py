# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export modules to ONNX through a flat tensor interface."""

import logging
import threading
from collections import defaultdict
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import cast

import onnx
import onnx_ir as ir
import onnxscript
import torch
import torch.nn as nn
from onnx_ir.passes.common import NameFixPass, TopologicalSortPass
from packaging.version import Version

from aitune.torch.dynamic_shapes import DynamicDim
from aitune.torch.libs.exporting.dynamic_shapes import build_dynamic_shapes, log_dynamic_shapes
from aitune.torch.libs.exporting.patches.onnx import (
    merge_dynamo_translations,
    register_legacy_symbolics,
    rewrite_onnx_model,
)
from aitune.torch.libs.exporting.preparation import (
    TensorExportPreparation,
    export_needs_named_inputs,
    prepare_tensor_export,
)
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_store import Sample
from aitune.torch.utils.memory import release_transient_memory
from aitune.torch.utils.module import offload
from aitune.torch.utils.tensor import format_tensor_name
from aitune.utils.monitoring import annotate

logger = logging.getLogger(__name__)

# Legacy tracing and its cleanup both modify PyTorch's process-wide ONNX constant map.
_legacy_export_lock = threading.RLock()


class ONNXExporter:
    """Export a module to ONNX through AITune's flat tensor interface.

    For ``module(x, state={"bias": bias})`` returning ``{"result": x + bias}``, the artifact
    has tensor inputs for x and bias and one tensor output for result. Names come from recorded paths;
    Python containers and non-tensor sample values are handled by the adapter during export.
    Runtime code must supply the named tensors and restore the original output structure.

    Both export modes use the same prepared adapter. Dynamo receives Torch dynamic-shape constraints;
    the legacy tracer receives ONNX dynamic-axis annotations. The selected mode is used without fallback.
    Both modes apply every registered ONNX export patch.
    Export returns the artifact path after ONNX structural validation, which does not establish numerical
    equivalence with the original module. An incomplete artifact is removed on failure when possible.

    User tensor outputs precede internal mutation outputs in the graph's forward effects specification order.
    For ``cache[0] = x + 1; return x * 2``, the two outputs carry the user result and updated cache.
    Runtime restoration consumes the second internally. Legacy tracing annotates varying state axes
    from post-call metadata, since an update can create a tensor absent from the original inputs.

    Args:
        output_path: Destination for the ONNX artifact.
        use_dynamo: Use Dynamo export if True; otherwise use the legacy tracer.
        opset_version: ONNX operator-set version, or None to use Torch's default.
        custom_translation_table: Additional Dynamo translations. Registered AITune patches take precedence.
    """

    def __init__(
        self,
        output_path: Path,
        use_dynamo: bool = False,
        opset_version: int | None = None,
        *,
        custom_translation_table: dict[Callable, Callable] | None = None,
    ):
        """Initialize the output path and ONNX export mode."""
        self.use_dynamo = use_dynamo
        self.opset_version = opset_version
        self.output_path = output_path
        self.custom_translation_table = custom_translation_table or {}

    @annotate("ONNX export")
    @release_transient_memory(release_host=True)
    def export(
        self,
        module: nn.Module,
        sample: Sample,
        graph_spec: GraphSpec,
        verbose: bool = False,
        *,
        device: torch.device | str | None = None,
    ) -> Path:
        """Prepare a tensor-only example call and export it to ONNX.

        ``verbose`` controls Torch exporter output; AITune diagnostics use logger configuration.
        ``device`` moves sample tensors only, so the caller must place the module separately.
        Dynamo uses non-strict Torch Export on that device and offloads eligible weights to CPU
        before ONNX optimization. Callers must restore placement before using the module again.
        """
        logger.info("Exporting PyTorch module to ONNX: %s", self.output_path)

        try:
            use_named_inputs = self.use_dynamo and export_needs_named_inputs()
            preparation = prepare_tensor_export(
                module, sample, graph_spec, device=device, use_named_inputs=use_named_inputs
            )
            if self.use_dynamo:
                self._export_dynamo(preparation, graph_spec, verbose, use_named_inputs=use_named_inputs)
            else:
                self._export_trace(preparation, graph_spec, verbose)
            self.verify_model(self.output_path)
        except Exception as error:
            logger.error("Failed to export model to ONNX: %s", error)
            if self.output_path.exists():
                try:
                    self.output_path.unlink()
                except Exception as cleanup_error:
                    logger.info("Failed to remove incomplete ONNX file: %s", cleanup_error)
            raise

        logger.info("Successfully exported and verified ONNX model: %s", self.output_path)
        return self.output_path

    @staticmethod
    def verify_model(onnx_path: str | Path) -> None:
        """Validate an ONNX artifact."""
        onnx.checker.check_model(onnx_path)

    def _export_dynamo(
        self,
        preparation: TensorExportPreparation,
        graph_spec: GraphSpec,
        verbose: bool | None = None,
        *,
        use_named_inputs: bool,
    ) -> None:
        """Export, sort, and save the prepared adapter with Dynamo.

        Request an in-memory ONNX program so dependency ordering can be repaired before serialization.
        The existing unbind/Split optimizer workaround requires producers before their consumers.
        Save with external tensor data enabled so large weights can be stored outside the graph file.
        """
        dynamic_shapes = build_dynamic_shapes(graph_spec)
        log_dynamic_shapes(dynamic_shapes)
        input_names = self._input_names(graph_spec)
        output_names = list(graph_spec.output_names())
        shapes = dynamic_shapes["flat_inputs"] if use_named_inputs and dynamic_shapes else dynamic_shapes
        # Torch 2.8 rejects mutated inputs while grad mode is enabled; the exported graph is inference-only.
        with torch.no_grad():
            # Capture device-dependent branches before offload. Passing a captured program
            # prevents ONNX from retrying with a strict trace that can clone all the weights.
            program = torch.export.export(
                preparation.adapter, preparation.flat_inputs, dynamic_shapes=shapes, strict=False
            )
            onnx_program = torch.onnx.export(
                program,
                args=preparation.flat_inputs,
                kwargs=None,
                dynamo=True,
                opset_version=self.opset_version,
                input_names=input_names,
                output_names=output_names,
                dynamic_shapes=shapes,
                optimize=False,
                custom_translation_table={**self.custom_translation_table, **merge_dynamo_translations()},
                verbose=verbose,
            )
            if onnx_program is None:
                raise RuntimeError("Dynamo ONNX export did not return an ONNX program; cannot save the artifact.")
            offload(preparation.adapter.module, device="cpu")
            onnx_program.optimize()
        _name_optimized_graph_interface(onnx_program.model, input_names, output_names)
        rewrite_onnx_model(onnx_program.model)
        # onnxscript 0.5.x optimizer can emit unbind's Split after its consumers; re-sort before saving.
        TopologicalSortPass()(onnx_program.model)
        onnx_program.save(self.output_path, external_data=True)

    def _export_trace(
        self,
        preparation: TensorExportPreparation,
        graph_spec: GraphSpec,
        verbose: bool | None = None,
    ) -> None:
        """Export the prepared adapter with the legacy ONNX tracer."""
        # Torch's annotation separates list and dict forms; our mapping can contain both.
        dynamic_axes = cast(dict[str, list[int]] | dict[str, dict[int, str]], self._create_dynamic_axes(graph_spec))
        with _legacy_export_lock, nullcontext() if torch.onnx.is_in_onnx_export() else register_legacy_symbolics():
            try:
                torch.onnx.export(
                    preparation.adapter,
                    args=preparation.flat_inputs,
                    kwargs=None,
                    f=self.output_path.as_posix(),
                    dynamo=False,
                    input_names=self._input_names(graph_spec),
                    output_names=list(graph_spec.output_names()),
                    opset_version=self.opset_version,
                    dynamic_axes=dynamic_axes,
                    verbose=verbose,
                )
            finally:
                _clear_legacy_onnx_constants()

    @staticmethod
    def _input_names(graph_spec: GraphSpec) -> list[str]:
        """Return names for flat inputs in their recorded order."""
        return [format_tensor_name(locator.path, "input") for locator, _ in graph_spec.input_spec.tensor_data]

    @staticmethod
    def _create_dynamic_axes(graph_spec: GraphSpec) -> dict[str, list[int] | dict[int, str]]:
        """Create dynamic-axis rules for the legacy ONNX tracer."""
        # Inferred axes use index lists; explicit definitions use axis-name dictionaries.
        dynamic_axes: defaultdict[str, list[int] | dict[int, str]] = defaultdict(list)

        for locator, tensor_spec in graph_spec.input_spec.tensor_data:
            definition = graph_spec.get_shape_definition(locator)
            if definition is not None:
                axes = {
                    axis: dimension.name
                    for axis, dimension in enumerate(definition)
                    if isinstance(dimension, DynamicDim)
                }
                if axes:
                    dynamic_axes[format_tensor_name(locator.path, "input")] = axes
                continue

            for axis, (min_size, max_size) in enumerate(
                zip(tensor_spec.min_shape, tensor_spec.max_shape, strict=False)
            ):
                if min_size != max_size:
                    cast(list[int], dynamic_axes[format_tensor_name(locator.path, "input")]).append(axis)

        for locator, tensor_spec in graph_spec.output_spec.tensor_data:
            for axis, (min_size, max_size) in enumerate(
                zip(tensor_spec.min_shape, tensor_spec.max_shape, strict=False)
            ):
                if min_size != max_size:
                    cast(list[int], dynamic_axes[format_tensor_name(locator.path, "output")]).append(axis)

        ONNXExporter._add_state_dynamic_axes(dynamic_axes, graph_spec)
        return dynamic_axes

    @staticmethod
    def _add_state_dynamic_axes(dynamic_axes: dict, graph_spec: GraphSpec) -> None:
        """Declare dynamic axes for outputs that carry changed input tensors.

        Use post-call bounds because a mutation can create or resize a tensor, for example replacing
        a None cache slot with an input-dependent result. With observed sizes (2, 4) and (3, 4), axis
        zero of that internal state output is dynamic even though no pre-call cache tensor existed.
        Ignore missing post-call specifications and static axes. Only extra mutation outputs are added
        here; a changed tensor already returned as a user output uses the ordinary output annotations.
        """
        if graph_spec.post_input_spec is None:
            return

        post_tensor_specs = dict(graph_spec.post_input_spec.tensor_data)
        for mutation in graph_spec.extra_tensor_mutations():
            tensor_spec = post_tensor_specs.get(mutation.locator)
            if tensor_spec is None:
                continue
            for axis, (min_size, max_size) in enumerate(
                zip(tensor_spec.min_shape, tensor_spec.max_shape, strict=False)
            ):
                if min_size != max_size:
                    dynamic_axes[format_tensor_name(mutation.locator.path, "state")].append(axis)


def _clear_legacy_onnx_constants() -> None:
    """Release weights retained by PyTorch's native ONNX shape inference pass.

    PyTorch can swallow a shape inference error (for example, the 2 GiB protobuf limit)
    after the native pass stores initializers in ConstantValueMap. The pass clears the map
    on entry, so running it on an empty graph releases those tensors on either export outcome.
    """
    try:
        if torch.onnx.is_in_onnx_export():
            # A rejected nested export must leave the outer trace's constants intact.
            return
        # The private API requires an opset, but the empty graph has no operators.
        torch._C._jit_pass_onnx_graph_shape_type_inference(torch._C.Graph(), {}, 18)
    except Exception as error:
        # A missing or changed private API must not replace the export result.
        logger.warning("Could not clear legacy ONNX shape inference constants. Weights may remain allocated: %s", error)


def _name_optimized_graph_interface(model: ir.Model, input_names: list[str], output_names: list[str]) -> None:
    """Repair and restore the optimized graph interface when upstream does not.

    ONNX Script 0.6.0 added output alias separation and name deduplication. AITune runs
    optimization after Torch names the interface, so restore unique names on every Torch version.

    Args:
        model: Optimized ONNX model to update in place.
        input_names: Names in graph input order.
        output_names: Names in graph output order.

    Raises:
        RuntimeError: The graph input or output count does not match the corresponding names.
    """
    repair_names = Version(onnxscript.__version__) < Version("0.6.0")
    graph = model.graph
    interface = (
        ("inputs", graph.inputs, input_names),
        ("outputs", graph.outputs, output_names),
    )
    for kind, values, names in interface:
        if len(values) != len(names):
            raise RuntimeError(f"Dynamo ONNX export produced {len(values)} graph {kind}; expected {len(names)}.")

    if repair_names:
        _separate_aliased_outputs(graph)

    for _, values, names in interface:
        if len(set(names)) != len(names):
            continue
        for value, name in zip(values, names, strict=True):
            value.name = name

    interface_names = {value.name for values in (graph.inputs, graph.outputs) for value in values}
    if repair_names and len(interface_names) != len(graph.inputs) + len(graph.outputs):
        NameFixPass()(model)


def _separate_aliased_outputs(graph: ir.Graph) -> None:
    """Give each output its own value without changing the computation."""
    seen = set(graph.inputs)
    for index, value in enumerate(graph.outputs):
        if value not in seen:
            seen.add(value)
            continue
        alias = ir.Value(
            name=value.name,
            type=value.type,
            shape=value.shape,
            doc_string=value.doc_string,
            metadata_props=dict(value.metadata_props),
        )
        graph.append(ir.node("Identity", inputs=[value], outputs=[alias]))
        graph.outputs[index] = alias
