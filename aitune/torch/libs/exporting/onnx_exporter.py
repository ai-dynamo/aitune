# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export modules to ONNX through a flat tensor interface."""

import logging
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import cast

import onnx
import onnx_ir as ir
import onnxscript
import torch
import torch.nn as nn
from onnx_ir.passes.common import NameFixPass, TopologicalSortPass
from packaging.version import Version

from aitune.exceptions import AITuneUserInputError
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
from aitune.torch.libs.exporting.tensor_export_adapter import MissingOutputKey
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_store import Sample
from aitune.torch.utils.tensor import format_tensor_name

logger = logging.getLogger(__name__)

_LEGACY_INPUT_FACTORIES: dict[type, Callable[[GraphSpec, Sample, str], Sample | None]] = {}


def register_legacy_onnx_input_factory(
    output_type: type, factory: Callable[[GraphSpec, Sample, str], Sample | None]
) -> None:
    """Register an integration that can make an implicit input explicit for tracing.

    Args:
        output_type: Exact type of the missing value in the recorded output template.
        factory: Return an equivalent sample with fresh state, or None for unsupported calls.
    """
    _LEGACY_INPUT_FACTORIES[output_type] = factory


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
        """
        logger.info("Exporting PyTorch module to ONNX: %s", self.output_path)

        try:
            if self.use_dynamo:
                use_named_inputs = export_needs_named_inputs()
                preparation = prepare_tensor_export(
                    module, sample, graph_spec, device=device, use_named_inputs=use_named_inputs
                )
                self._export_dynamo(preparation, graph_spec, verbose, use_named_inputs=use_named_inputs)
            else:
                self._export_legacy(module, sample, graph_spec, verbose, device)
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
        input_names = list(graph_spec.export_input_names.values())
        output_names = list(graph_spec.output_names())
        # Torch 2.8 rejects mutated inputs while grad mode is enabled; the exported graph is inference-only.
        with torch.no_grad():
            onnx_program = torch.onnx.export(
                preparation.adapter,
                args=preparation.flat_inputs,
                kwargs=None,
                dynamo=True,
                opset_version=self.opset_version,
                input_names=input_names,
                output_names=output_names,
                dynamic_shapes=dynamic_shapes["flat_inputs"] if use_named_inputs and dynamic_shapes else dynamic_shapes,
                custom_translation_table=self.custom_translation_table | merge_dynamo_translations(),
                verbose=verbose,
            )
        if onnx_program is None:
            raise RuntimeError("Dynamo ONNX export did not return an ONNX program; cannot save the artifact.")
        _name_optimized_graph_interface(onnx_program.model, input_names, output_names)
        rewrite_onnx_model(onnx_program.model)
        # onnxscript 0.5.x optimizer can emit unbind's Split after its consumers; re-sort before saving.
        TopologicalSortPass()(onnx_program.model)
        onnx_program.save(self.output_path, external_data=True)

    def _export_legacy(
        self,
        module: nn.Module,
        sample: Sample,
        graph_spec: GraphSpec,
        verbose: bool,
        device: torch.device | str | None,
    ) -> None:
        """Retry once when tracing omits an output that an integration can recreate.

        Args:
            module: Original module to trace.
            sample: Recorded call before forward.
            graph_spec: Recorded tensor interface and forward effects.
            verbose: Whether to enable Torch exporter diagnostics.
            device: Optional destination for sample tensors.

        Raises:
            MissingOutputKey: No integration can recover the omitted output safely.
            AITuneUserInputError: The explicit input still cannot reproduce the recorded outputs.
        """
        preparation = prepare_tensor_export(module, sample, graph_spec, device=device)
        try:
            self._export_trace(preparation, graph_spec, verbose)
            return
        except MissingOutputKey as error:
            (key,) = error.args
            effects = graph_spec.forward_effects_spec
            template = effects.output_template
            # A second trace must not consume input state changed by the first call.
            if not isinstance(template, dict) or effects.input_mutations or effects.structure_effects:
                raise
            factory = _LEGACY_INPUT_FACTORIES.get(type(template.get(key)))
            retry = factory(graph_spec, sample, key) if factory is not None else None
            if retry is None:
                raise

        # Leave the exception handler before tracing again to release the first forward's tensors.
        preparation = prepare_tensor_export(module, retry, graph_spec, device=device)
        try:
            self._export_trace(preparation, graph_spec, verbose)
        except MissingOutputKey as error:
            raise AITuneUserInputError(
                f"Legacy ONNX tracing still omitted recorded output {error} after supplying its input. "
                "Use a module that returns the recorded outputs during tracing."
            ) from error

    def _export_trace(
        self,
        preparation: TensorExportPreparation,
        graph_spec: GraphSpec,
        verbose: bool | None = None,
    ) -> None:
        """Export the prepared adapter with the legacy ONNX tracer."""
        # Torch's annotation separates list and dict forms; our mapping can contain both.
        dynamic_axes = cast(dict[str, list[int]] | dict[str, dict[int, str]], self._create_dynamic_axes(graph_spec))
        with register_legacy_symbolics():
            torch.onnx.export(
                preparation.adapter,
                args=preparation.flat_inputs,
                kwargs=None,
                f=self.output_path.as_posix(),
                dynamo=False,
                input_names=list(graph_spec.export_input_names.values()),
                output_names=list(graph_spec.output_names()),
                opset_version=self.opset_version,
                dynamic_axes=dynamic_axes,
                verbose=verbose,
            )

    @staticmethod
    def _create_dynamic_axes(graph_spec: GraphSpec) -> dict[str, list[int] | dict[int, str]]:
        """Create dynamic-axis rules for the legacy ONNX tracer."""
        # Use index lists for fully inferred inputs and dictionaries for named dimensions.
        dynamic_axes: defaultdict[str, list[int] | dict[int, str]] = defaultdict(list)
        # ONNX treats equal names as equal dimensions, even across different inputs.
        reserved_names: set[str] = set()
        for definition in graph_spec.dynamic_shapes.values():
            reserved_names.update(dim.name for dim in definition if isinstance(dim, DynamicDim))

        for locator, tensor_spec in graph_spec.input_spec.tensor_data:
            input_name = graph_spec.export_input_names[locator]
            definition = graph_spec.get_shape_definition(locator)
            if definition is not None:
                axes = {
                    axis: dimension.name
                    for axis, dimension in enumerate(definition)
                    if isinstance(dimension, DynamicDim)
                }
                if axes:
                    dynamic_axes[input_name] = axes
                continue

            bounds = zip(tensor_spec.min_shape, tensor_spec.max_shape, strict=False)
            inferred_axes = [axis for axis, (minimum, maximum) in enumerate(bounds) if minimum != maximum]
            shared = graph_spec.get_shared_input_dimension(locator)
            if shared is not None:
                # The tracer needs names for every dynamic axis on an input with a named shared axis.
                shared_axis, dimension = shared
                axes = {
                    axis: _reserve_dimension_name(f"{input_name}_dim_{axis}", reserved_names)
                    for axis in inferred_axes
                    if axis != shared_axis
                }
                axes[shared_axis] = dimension.name
                dynamic_axes[input_name] = axes
            elif inferred_axes:
                dynamic_axes[input_name] = inferred_axes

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
        for locator, state_name in graph_spec.state_output_names.items():
            tensor_spec = post_tensor_specs.get(locator)
            if tensor_spec is None:
                continue
            for axis, (min_size, max_size) in enumerate(
                zip(tensor_spec.min_shape, tensor_spec.max_shape, strict=False)
            ):
                if min_size != max_size:
                    dynamic_axes[state_name].append(axis)


def _reserve_dimension_name(base: str, reserved: set[str]) -> str:
    """Reserve a distinct ONNX symbol for an independently inferred axis.

    Args:
        base: Preferred name derived from the input name and axis.
        reserved: Configured and previously generated names, updated in place.

    Returns:
        The base name with a numeric suffix only when needed.
    """
    name = base
    suffix = 2
    while name in reserved:
        name = f"{base}_{suffix}"
        suffix += 1
    reserved.add(name)
    return name


def _name_optimized_graph_interface(model: ir.Model, input_names: list[str], output_names: list[str]) -> None:
    """Repair and restore the optimized graph interface when upstream does not.

    ONNX Script 0.6.0 added output alias separation and name deduplication. Torch 2.11
    moved interface naming after optimization.

    Args:
        model: Optimized ONNX model to update in place.
        input_names: Names in graph input order.
        output_names: Names in graph output order.

    Raises:
        RuntimeError: The graph input or output count does not match the corresponding names.
    """
    repair_names = Version(onnxscript.__version__) < Version("0.6.0")
    restore_names = Version(torch.__version__).release[:2] < (2, 11)
    if not repair_names and (
        not restore_names or len(set(input_names)) != len(input_names) or len(set(output_names)) != len(output_names)
    ):
        return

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

    if restore_names:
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
