# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ONNX export through the flat tensor boundary."""

import gc
import weakref

import onnx
import onnx_ir as ir
import onnxruntime as ort
import pytest
import torch
from packaging.version import Version

from aitune.torch.dynamic_shapes import BatchDim, DynamicDim
from aitune.torch.libs.exporting import ONNXExporter
from aitune.torch.libs.exporting.patches.onnx.einsum import lower_bf16_einsum_permutations
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.utils.tensor import format_tensor_name
from tests.toy_models import ToyNestedInputModel
from tests.utilities.helpers import make_graph_spec, make_recorded_graph_spec, requires_cuda, update_input_spec


class NestedModule(torch.nn.Module):
    def forward(self, x, state):
        return {"result": x + state["bias"]}


class Add(torch.nn.Module):
    def forward(self, x, y):
        return x + y


@pytest.mark.parametrize("use_dynamo", [False, True], ids=["trace", "dynamo"])
def test_export_runs_nested_input_and_output_model(tmp_path, use_dynamo):
    model = NestedModule().eval()
    x = torch.ones(2)
    bias = torch.full((2,), 3.0)
    sample = ((x, {"bias": bias}), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]))
    output_path = tmp_path / f"nested-{use_dynamo}.onnx"

    result = ONNXExporter(output_path, use_dynamo=use_dynamo).export(model, sample, graph_spec)

    exported = onnx.load(result)
    assert [value.name for value in exported.graph.input] == [
        format_tensor_name("x", "input"),
        format_tensor_name(("state", "bias"), "input"),
    ]
    assert [value.name for value in exported.graph.output] == [format_tensor_name("result", "output")]
    session = ort.InferenceSession(result.as_posix(), providers=["CPUExecutionProvider"])
    (actual,) = session.run(
        None,
        {
            format_tensor_name("x", "input"): x.numpy(),
            format_tensor_name(("state", "bias"), "input"): bias.numpy(),
        },
    )
    torch.testing.assert_close(torch.from_numpy(actual), x + bias)


def test_dynamo_export_preserves_names_for_aliased_outputs(mocker, tmp_path):
    class AliasedOutputs(torch.nn.Module):
        def forward(self, x):
            hidden = x + 1
            return {"hidden": hidden, "states": (hidden * 0.5, hidden), "passthrough": x}

    model = AliasedOutputs().eval()
    x = torch.ones(2)
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))
    export = mocker.spy(torch.onnx, "export")

    path = ONNXExporter(tmp_path / "aliased.onnx", use_dynamo=True).export(model, sample, graph_spec)

    session = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    names = list(graph_spec.output_names())
    input_name = format_tensor_name("x", "input")
    assert export.call_args.kwargs["input_names"] == [input_name]
    assert export.call_args.kwargs["output_names"] == names
    assert [input_.name for input_ in session.get_inputs()] == [input_name]
    assert [output.name for output in session.get_outputs()] == names
    hidden, reduced, alias, passthrough = session.run(names, {input_name: x.numpy()})
    torch.testing.assert_close(torch.from_numpy(hidden), x + 1)
    torch.testing.assert_close(torch.from_numpy(reduced), (x + 1) * 0.5)
    torch.testing.assert_close(torch.from_numpy(alias), x + 1)
    torch.testing.assert_close(torch.from_numpy(passthrough), x)


@pytest.mark.skipif(
    Version(torch.__version__).release[:2] >= (2, 11),
    reason="Torch 2.11 and later reject duplicate names during export",
)
def test_dynamo_export_keeps_unique_names_for_colliding_output_paths(tmp_path):
    """Keep the exporter's distinct output names when two paths format to the same name."""

    class CollidingOutputs(torch.nn.Module):
        def forward(self, x):
            """Return distinct tensors under keys that format to the same ONNX name."""
            return {"a-b": x + 1, "a_b": x + 2}

    model = CollidingOutputs().eval()
    x = torch.ones(2)
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))
    assert graph_spec.output_names() == ("output_a_b", "output_a_b")

    path = ONNXExporter(tmp_path / "colliding.onnx", use_dynamo=True).export(model, sample, graph_spec)

    assert len({value.name for value in onnx.load(path).graph.output}) == 2
    session = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    first, second = session.run(None, {format_tensor_name("x", "input"): x.numpy()})
    torch.testing.assert_close(torch.from_numpy(first), x + 1)
    torch.testing.assert_close(torch.from_numpy(second), x + 2)


@pytest.mark.parametrize("missing", ["inputs", "outputs"])
def test_dynamo_export_rejects_incomplete_graph_interface(missing, mocker, tmp_path):
    model = torch.nn.Identity().eval()
    x = torch.ones(2)
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))
    export = mocker.patch("torch.onnx.export")
    graph = export.return_value.model.graph
    graph.inputs = [ir.Value()]
    graph.outputs = [ir.Value()]
    setattr(graph, missing, [])

    with pytest.raises(RuntimeError, match=rf"produced 0 graph {missing}; expected 1"):
        ONNXExporter(tmp_path / "incomplete.onnx", use_dynamo=True).export(model, sample, graph_spec)
    export.return_value.save.assert_not_called()


@pytest.mark.skipif(
    tuple(int(component) for component in torch.__version__.split(".")[:2]) < (2, 9),
    reason="Requires PyTorch 2.9 or newer",
)
def test_dynamo_export_preserves_nested_dynamic_shapes(tmp_path):
    model = ToyNestedInputModel().eval()
    samples = model.samples(batch_sizes=[2, 4])
    graph_spec = model.graph_spec(batch_sizes=[2, 4])
    output_path = tmp_path / "nested-dynamic.onnx"

    ONNXExporter(output_path, use_dynamo=True).export(model, samples[0], graph_spec)

    exported = onnx.load(output_path)
    assert len(exported.graph.input) == len(graph_spec.input_spec.tensor_data)
    assert any(
        dimension.dim_param
        for value_info in exported.graph.input
        for dimension in value_info.type.tensor_type.shape.dim
    )


@requires_cuda
def test_dynamo_offloads_after_cuda_capture_before_optimization(monkeypatch, tmp_path):
    """Keep the CUDA branch and its weights when optimizing ONNX on the host.

    Args:
        monkeypatch: Check module placement during real ONNX optimization.
        tmp_path: Directory for the serialized model.
    """

    class DeviceProjection(torch.nn.Linear):
        def forward(self, input):  # noqa: A002 - match nn.Linear.forward
            return super().forward(input) + (1 if input.is_cuda else -1)

    model = DeviceProjection(4, 4, device="cuda").eval()
    x = torch.randn(2, 4, device="cuda")
    expected = model(x).detach().cpu()
    sample = ((x,), {})
    graph_spec = make_recorded_graph_spec(model, sample)
    optimize = torch.onnx.ONNXProgram.optimize
    placements = []

    def observe_optimization(program):
        placements.append(model.weight.device.type)
        optimize(program)

    monkeypatch.setattr(torch.onnx.ONNXProgram, "optimize", observe_optimization)
    path = ONNXExporter(tmp_path / "projection.onnx", use_dynamo=True).export(
        model, sample, graph_spec, device=x.device
    )

    assert placements == ["cpu"]
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (actual,) = session.run(None, {session.get_inputs()[0].name: x.cpu().numpy()})
    torch.testing.assert_close(torch.from_numpy(actual), expected)


def test_dynamo_capture_failure_does_not_retry_with_strict_tracing(mocker, tmp_path):
    """Propagate the capture error without attempting a second weight copy.

    Args:
        mocker: Simulate an unsupported operation during capture.
        tmp_path: Directory for the export attempt.
    """
    model = torch.nn.Linear(4, 4).eval()
    sample = ((torch.ones(2, 4),), {})
    graph_spec = make_recorded_graph_spec(model, sample)
    capture = mocker.patch("torch.export.export", side_effect=RuntimeError("capture failed"))
    path = tmp_path / "projection.onnx"

    with pytest.raises(RuntimeError, match="capture failed"):
        ONNXExporter(path, use_dynamo=True).export(model, sample, graph_spec)

    assert [call.kwargs["strict"] for call in capture.call_args_list] == [False]
    assert not path.exists()


def test_dynamo_export_sorts_program_before_saving(mocker, tmp_path):
    """Keep the ONNX graph in dependency order before writing the artifact."""
    model = torch.nn.Identity().eval()
    x = torch.ones(2)
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))
    output_path = tmp_path / "sorted.onnx"
    export = mocker.patch("torch.onnx.export")
    export.return_value.model.graph.inputs = [ir.Value()]
    export.return_value.model.graph.outputs = [ir.Value(name=graph_spec.output_names()[0])]
    sort = mocker.patch("aitune.torch.libs.exporting.onnx_exporter.TopologicalSortPass")
    mocker.patch("onnx.checker.check_model")
    operations = mocker.Mock()
    operations.attach_mock(export.return_value.optimize, "optimize")
    operations.attach_mock(sort.return_value, "sort")
    operations.attach_mock(export.return_value.save, "save")

    ONNXExporter(output_path, use_dynamo=True).export(model, sample, graph_spec)

    assert operations.mock_calls == [
        mocker.call.optimize(),
        mocker.call.sort(export.return_value.model),
        mocker.call.save(output_path, external_data=True),
    ]
    assert export.call_args.kwargs["optimize"] is False
    assert "f" not in export.call_args.kwargs


@pytest.mark.parametrize("use_dynamo", [False, True], ids=["trace", "dynamo"])
@pytest.mark.parametrize("fail_export", [False, True], ids=["success", "failure"])
def test_export_releases_legacy_shape_inference_weights(tmp_path, monkeypatch, use_dynamo, fail_export):
    """Release initializer storage even when the legacy exporter hides a shape inference error.

    Args:
        tmp_path: Directory for the exported model.
        monkeypatch: Simulate the native pass retaining an initializer without a 2 GiB model.
        use_dynamo: Check that Dynamo leaves the legacy exporter's state alone.
        fail_export: Fail serialization after the shape inference error.
    """
    model = torch.nn.Linear(4, 4).eval()
    sample = ((torch.ones(2, 4),), {})
    graph_spec = make_recorded_graph_spec(model, sample)
    exporter = ONNXExporter(tmp_path / "linear.onnx", use_dynamo=use_dynamo)
    export = torch.onnx.export
    infer = getattr(torch._C, "_jit_pass_onnx_graph_shape_type_inference", None)
    if infer is None:
        pytest.skip("This PyTorch build has no legacy ONNX shape inference pass")
    retained = {}

    def infer_shapes(graph, params, opset):
        """Mirror the native map lifetime while exercising the installed PyTorch binding."""
        infer(graph, params, opset)
        retained.clear()

    def export_with_retained_weight(*args, **kwargs):
        """Simulate an initializer that survives the last shape inference pass."""
        result = export(*args, **kwargs)
        retained["weight"] = model.weight.detach()
        if fail_export:
            raise RuntimeError("serialization failed")
        return result

    monkeypatch.setattr(torch._C, "_jit_pass_onnx_graph_shape_type_inference", infer_shapes)
    monkeypatch.setattr(torch.onnx, "export", export_with_retained_weight)
    if fail_export:
        with pytest.raises(RuntimeError, match="serialization failed"):
            exporter.export(model, sample, graph_spec)
        assert not exporter.output_path.exists()
    else:
        path = exporter.export(model, sample, graph_spec)
        assert path.is_file()
    assert bool(retained) == use_dynamo


def test_trace_export_keeps_valid_model_without_cleanup_api(tmp_path, monkeypatch, caplog):
    """Keep the exported model usable when the native cleanup binding is unavailable.

    Args:
        tmp_path: Directory for the verified model.
        monkeypatch: Hide the private API after PyTorch finishes tracing.
        caplog: Capture the cleanup warning.
    """
    model = torch.nn.Linear(4, 4).eval()
    x = torch.ones(2, 4)
    sample = ((x,), {})
    graph_spec = make_recorded_graph_spec(model, sample)
    export = torch.onnx.export

    def export_without_cleanup_api(*args, **kwargs):
        """Allow the installed exporter to use its own bindings before hiding one."""
        result = export(*args, **kwargs)
        monkeypatch.delattr(torch._C, "_jit_pass_onnx_graph_shape_type_inference", raising=False)
        return result

    monkeypatch.setattr(torch.onnx, "export", export_without_cleanup_api)
    path = ONNXExporter(tmp_path / "linear.onnx").export(model, sample, graph_spec)

    assert "Could not clear legacy ONNX shape inference constants" in caplog.text
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    (actual,) = session.run(None, {session.get_inputs()[0].name: x.numpy()})
    torch.testing.assert_close(torch.from_numpy(actual), model(x))


def test_trace_cleanup_failure_preserves_export_error(tmp_path, mocker, caplog):
    """Report a broken native cleanup API without masking the original export failure.

    Args:
        tmp_path: Directory for the export attempt.
        mocker: Fail both export and the native cleanup call.
        caplog: Capture the secondary diagnostic.
    """
    model = Add()
    sample = ((torch.ones(2), torch.ones(2)), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]))
    mocker.patch("torch.onnx.export", side_effect=RuntimeError("serialization failed"))
    mocker.patch.object(
        torch._C, "_jit_pass_onnx_graph_shape_type_inference", side_effect=RuntimeError("cleanup failed"), create=True
    )

    with pytest.raises(RuntimeError, match="serialization failed"):
        ONNXExporter(tmp_path / "model.onnx").export(model, sample, graph_spec)
    assert "cleanup failed" in caplog.text


def test_nested_legacy_export_does_not_modify_outer_symbolics(tmp_path, mocker):
    model = Add().eval()
    sample = ((torch.ones(2), torch.ones(2)), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]))
    mocker.patch("torch.onnx.is_in_onnx_export", return_value=True)
    mocker.patch("torch.onnx.export", side_effect=RuntimeError("nested export rejected"))
    register = mocker.patch("torch.onnx.register_custom_op_symbolic")
    unregister = mocker.patch("torch.onnx.unregister_custom_op_symbolic")

    with pytest.raises(RuntimeError, match="nested export rejected"):
        ONNXExporter(tmp_path / "model.onnx").export(model, sample, graph_spec)

    register.assert_not_called()
    unregister.assert_not_called()


def test_trace_export_uses_explicit_dynamic_axis_names(tmp_path):
    model = Add().eval()
    sample = ((torch.ones(2, 4), torch.ones(2, 4)), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]))
    graph_spec.dynamic_shapes = {
        "x": (BatchDim("batch", min=1, opt=2, max=8), DynamicDim("sequence", min=1, opt=4, max=16)),
        "y": (BatchDim("batch", min=1, opt=2, max=8), DynamicDim("sequence", min=1, opt=4, max=16)),
    }
    output_path = tmp_path / "explicit-dynamic.onnx"

    ONNXExporter(output_path).export(model, sample, graph_spec)

    exported = onnx.load(output_path)
    dimensions = [dimension.dim_param for dimension in exported.graph.input[0].type.tensor_type.shape.dim]
    assert dimensions == ["batch", "sequence"]


def test_trace_export_marks_mutable_state_output_as_dynamic(tmp_path):
    class ReplaceCache(torch.nn.Module):
        def forward(self, x, cache):
            cache[0] = x + 1
            return x * 2

    model = ReplaceCache().eval()
    sample = ((torch.ones(2, 4), [None]), {})
    graph_spec = make_recorded_graph_spec(model, sample, strict=True)
    second_x = torch.ones(3, 4)
    second_cache = [None]
    model(second_x, second_cache)
    update_input_spec(graph_spec, ((second_x, [None]), {}), strict=True)
    assert graph_spec.post_input_spec is not None
    graph_spec.post_input_spec.update_shapes_seen(
        SampleMetadata.from_inputs({"x": second_x, "cache": second_cache}, strict=True)
    )
    output_path = tmp_path / "dynamic-state.onnx"

    ONNXExporter(output_path).export(model, sample, graph_spec)

    exported = onnx.load(output_path)
    state_output = next(
        output for output in exported.graph.output if output.name == format_tensor_name(("cache", 0), "state")
    )
    assert state_output.type.tensor_type.shape.dim[0].dim_param


@pytest.mark.parametrize("use_dynamo", [False, True], ids=["trace", "dynamo"])
def test_successful_export_reclaims_unreachable_host_tensors(tmp_path, monkeypatch, use_dynamo):
    """Reclaim temporary host storage before returning a verified ONNX file."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    model = torch.nn.Linear(4, 4).eval()
    sample = ((torch.ones(2, 4),), {})
    graph_spec = make_recorded_graph_spec(model, sample)
    exporter = ONNXExporter(tmp_path / "linear.onnx", use_dynamo=use_dynamo)
    verify = exporter.verify_model
    references = []

    def verify_with_temporary_copy(path):
        verify(path)
        # Model a conversion pass that leaves a CPU copy in an unreachable cycle.
        staged = model.weight.detach().clone()
        references.append(weakref.ref(staged))
        cycle: list[object] = [staged]
        cycle.append(cycle)

    monkeypatch.setattr(exporter, "verify_model", verify_with_temporary_copy)
    # Only explicit collection by the exporter should be able to break the cycle.
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        path = exporter.export(model, sample, graph_spec)
        assert path.stat().st_size > 0
        assert len(references) == 1
        assert references[0]() is None
    finally:
        if was_enabled:
            gc.enable()


@pytest.mark.parametrize("use_dynamo", [False, True])
def test_failed_export_releases_temporary_tensors_while_error_is_logged(tmp_path, mocker, use_dynamo):
    """Keeping a conversion error for diagnostics should not retain its intermediate tensors."""
    model = Add()
    sample = ((torch.ones(2), torch.ones(2)), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]))
    references = []

    def stage_weights():
        staged = torch.ones(256)
        references.append(weakref.ref(staged))
        raise ValueError("could not stage weights")

    def fail_conversion(*args, **kwargs):
        intermediate = torch.ones(128)
        references.append(weakref.ref(intermediate))
        try:
            stage_weights()
        except ValueError as cause:
            raise RuntimeError("failed conversion") from cause

    mocker.patch("torch.onnx.export", side_effect=fail_conversion)
    with pytest.raises(RuntimeError, match="failed conversion") as error:
        ONNXExporter(tmp_path / "model.onnx", use_dynamo=use_dynamo).export(model, sample, graph_spec)

    assert error.traceback[-1].name == "fail_conversion"
    assert isinstance(error.value.__cause__, ValueError)
    assert str(error.value.__cause__) == "could not stage weights"
    assert all(ref() is None for ref in references)


def test_failed_export_removes_incomplete_artifact(mocker, tmp_path):
    class Identity(torch.nn.Module):
        def forward(self, x):
            return x

    model = Identity().eval()
    x = torch.ones(2)
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))
    output_path = tmp_path / "incomplete.onnx"

    def fail_after_creating_artifact(*args, **kwargs):
        del args
        output_path.write_bytes(b"incomplete")
        raise RuntimeError("export failed")

    mocker.patch("torch.onnx.export", side_effect=fail_after_creating_artifact)

    with pytest.raises(RuntimeError, match="export failed"):
        ONNXExporter(output_path).export(model, sample, graph_spec)

    assert not output_path.exists()


@pytest.mark.parametrize(
    ("equation", "dtype", "opset"),
    [
        ("ij->i", ir.DataType.BFLOAT16, 22),  # reduction
        ("ii->i", ir.DataType.BFLOAT16, 22),  # diagonal
        ("...ij->...ji", ir.DataType.BFLOAT16, 22),  # implicit axes
        ("ij->ji", ir.DataType.FLOAT, 22),
        ("ij->ji", ir.DataType.BFLOAT16, 28),
    ],
)
def test_einsum_lowering_leaves_other_equations_and_supported_types_unchanged(equation, dtype, opset):
    value = ir.Value(name="x", type=ir.TensorType(dtype))
    node = ir.Node("", "Einsum", [value], {"equation": ir.AttrString("equation", equation)})
    graph = ir.Graph([value], node.outputs, nodes=[node], opset_imports={"": opset})

    lower_bf16_einsum_permutations(ir.Model(graph, ir_version=10))

    assert node.op_type == "Einsum"
    assert node.attributes["equation"].as_string() == equation
