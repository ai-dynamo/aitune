# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Original ONNX tensor names survive the ordinary torch recording workflow."""

import pickle
from collections import OrderedDict, UserDict

import onnx
import pytest
import torch
from onnx import TensorProto, helper

from aitune.global_context import BATCH_SIZE_KEY, global_context
from aitune.torch.backend.tensorrt.modelopt_calibration import prepare_calibration_data
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.onnx_module import OnnxModule
from aitune.torch.module.recording_module import RecordingModule
from aitune.torch.module.tensor_spec import TensorSpec


@pytest.fixture
def named_source(tmp_path):
    path = tmp_path / "source.onnx"
    model = helper.make_model(
        helper.make_graph(
            [helper.make_node("Sub", ["input.1", "kwargs"], ["output.1"])],
            "subtract",
            [helper.make_tensor_value_info(name, TensorProto.FLOAT, ["N", 3]) for name in ["input.1", "kwargs"]],
            [helper.make_tensor_value_info("output.1", TensorProto.FLOAT, ["N", 3])],
        ),
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8,
    )
    onnx.save(model, path)
    source = OnnxModule(path)
    yield source
    source.deactivate()


def _sample(layout, batch):
    x, y = torch.full((batch, 3), 5.0), torch.ones(batch, 3)
    if layout == "positional":
        return (x, y), {}
    if layout == "named":
        return (), {"kwargs": y, "input.1": x}  # Deliberately reverse ONNX graph order.
    return (x,), {"kwargs": y}


def _record(source, layout, tmp_path):
    recorder = RecordingModule(source, "onnx", cache_dir_resolver=lambda: tmp_path / "onnx")
    with global_context:
        for batch in [1, 4]:
            global_context.set(BATCH_SIZE_KEY, batch)
            args, kwargs = _sample(layout, batch)
            torch.testing.assert_close(recorder(*args, **kwargs)["output.1"], torch.full((batch, 3), 4.0))
    return recorder, recorder.graph_specs[0]


@pytest.mark.parametrize("layout", ["positional", "named", "mixed"])
def test_recording_uses_torch_shapes_and_preserves_original_names(named_source, layout, tmp_path):
    recorder, graph = _record(named_source, layout, tmp_path)

    class Subtract(torch.nn.Module):
        def forward(self, x, y):
            return {"output.1": x - y}

    eager = RecordingModule(Subtract(), "torch", cache_dir_resolver=lambda: tmp_path / "torch")
    with global_context:
        for batch in [1, 4]:
            global_context.set(BATCH_SIZE_KEY, batch)
            eager(torch.full((batch, 3), 5.0), torch.ones(batch, 3))
    for observed, expected in zip(
        graph.input_spec.tensor_specs, eager.graph_specs[0].input_spec.tensor_specs, strict=True
    ):
        assert observed.shape == expected.shape
        assert observed.min_shape == expected.min_shape == [1, 3]
        assert observed.max_shape == expected.max_shape == [4, 3]
        assert observed.get_batch_axis_multipliers() == expected.get_batch_axis_multipliers() == {0: 1}
    for metadata in [graph.input_spec, graph.post_input_spec]:
        assert {spec.name for _, spec in metadata.tensor_data} == {"input.1", "kwargs"}
    assert graph.output_spec.tensor_specs[0].name == "output.1"
    restored = GraphSpec.from_dict(pickle.loads(pickle.dumps(graph.to_dict())))
    args, kwargs = restored.make_batch(*_sample(layout, 1), 3)
    normalized = restored.forward_signature.normalize(args, kwargs)
    assert all(
        locator.get_value(normalized.arguments).shape == (3, 3) for locator, _ in restored.input_spec.tensor_data
    )
    assert restored.get_effective_input_shapes(*restored.input_spec.tensor_data[0]) == ([1, 3], [4, 3], [4, 3])
    calibration = prepare_calibration_data([_sample(layout, 1)], restored)
    assert set(calibration) == {"input.1", "kwargs"}
    assert calibration["input.1"].sum() == 15
    assert calibration["kwargs"].sum() == 3
    assert len(recorder.graph_specs) == 1


@pytest.mark.parametrize("layout", ["positional", "named", "mixed"])
def test_onnx_backend_skips_export_and_roundtrips_names(named_source, layout, tmp_path, monkeypatch):
    from aitune.torch.backend.onnx_runtime_backend import ONNXRuntimeBackend
    from aitune.torch.libs.exporting import ONNXExporter
    from aitune.torch.module.tuned_module import TunedModule

    recorder, graph = _record(named_source, layout, tmp_path)
    monkeypatch.setattr(ONNXRuntimeBackend, "_get_execution_providers", lambda self: ["CPUExecutionProvider"])

    def unexpected_export(*args, **kwargs):
        pytest.fail("An existing ONNX model must not be exported")

    monkeypatch.setattr(ONNXExporter, "export", unexpected_export)
    backend = ONNXRuntimeBackend()
    backend._device = torch.device("cpu")
    restored = None
    try:
        backend._build(named_source, graph, recorder.samples_for_graph_spec(graph), tmp_path)
        assert backend._onnx_model_artifact.path == named_source.path
        assert named_source._session is None
        state = pickle.loads(pickle.dumps(backend.to_dict()))
        restored = ONNXRuntimeBackend.from_dict(None, state)
        restored.activate()
        tuned = TunedModule(OrderedDict({graph.input_spec: restored}), "onnx", graph.forward_signature)
        for batch in [1, 3]:
            args, kwargs = _sample(layout, batch)
            torch.testing.assert_close(tuned(*args, **kwargs)["output.1"], torch.full((batch, 3), 4.0))
        assert "input_names" not in graph.forward_signature.to_dict()
    finally:
        backend._deactivate()
        if restored is not None:
            restored._deactivate()


def test_tensor_names_do_not_affect_graph_identity():
    original = TensorSpec.from_tensor(torch.ones(2, 3), batch_size=2)
    named = TensorSpec.from_dict(original.to_dict())
    named.name = "input.1"
    assert named == original
    assert hash(named) == hash(original)
    assert pickle.loads(pickle.dumps(named)).name == "input.1"
    assert TensorSpec.from_dict(named.to_dict()).name == "input.1"
    restored = TensorSpec.__new__(TensorSpec)
    restored.__setstate__((
        None,
        {key: value for key, value in original.to_dict().items() if key not in {"name", "type"}},
    ))
    assert restored.name is None
    assert restored == original


@pytest.mark.parametrize("layout", ["positional", "named", "mixed"])
@pytest.mark.parametrize("profile_mode", ["single", "samples", "explicit", "user"])
def test_tensorrt_profiles_and_bindings_use_original_names(named_source, layout, profile_mode, tmp_path):
    from types import SimpleNamespace

    from aitune.torch.backend.tensorrt.tensorrt_backend import TensorRTBackend, TensorRTProfileMode
    from aitune.torch.backend.tensorrt.tensorrt_profile import TensorRTProfile
    from aitune.torch.dynamic_shapes import BatchDim

    _, graph = _record(named_source, layout, tmp_path)
    backend = TensorRTBackend()
    backend._graph_spec = graph
    expected = ([1, 3], [4, 3], [4, 3])
    if profile_mode == "samples":
        backend._config.profiles = TensorRTProfileMode.SAMPLES_USED
        expected = ([2, 3], [2, 3], [2, 3])
    elif profile_mode == "explicit":
        graph.dynamic_shapes = {
            loc.path: (BatchDim("batch", min=1, opt=2, max=8), 3) for loc, _ in graph.input_spec.tensor_data
        }
        expected = ([1, 3], [2, 3], [8, 3])
    elif profile_mode == "user":
        profile = TensorRTProfile()
        for locator, _ in graph.input_spec.tensor_data:
            profile.add_input_shape(locator.path, (1, 3), (2, 3), (8, 3))
        backend._config.profiles = [profile]
        expected = ([1, 3], [2, 3], [8, 3])
    profiles = backend.get_profiles(graph, [_sample(layout, 2)])
    assert len(profiles) == (2 if profile_mode == "samples" else 1)
    assert set(profiles[0]) == {"input.1", "kwargs"}
    for shapes in profiles[0].values():
        assert tuple(list(shape) for shape in shapes) == expected
    if profile_mode == "samples":
        # The exact sample profile keeps the original names, as does the range fallback.
        assert set(profiles[1]) == {"input.1", "kwargs"}
        for shapes in profiles[1].values():
            assert tuple(list(shape) for shape in shapes) == ([1, 3], [4, 3], [4, 3])
    backend._engine_info = SimpleNamespace(input_names=["input.1", "kwargs"])
    args, kwargs = _sample(layout, 2)
    arguments = graph.forward_signature.normalize(args, kwargs).arguments
    inputs = backend._prepare_inputs(arguments, graph)
    first, second = inputs["input.1"], inputs["kwargs"]
    assert isinstance(first, torch.Tensor)
    assert isinstance(second, torch.Tensor)
    torch.testing.assert_close(first, torch.full((2, 3), 5.0))
    torch.testing.assert_close(second, torch.ones(2, 3))
    backend._output_allocator = SimpleNamespace(outputs={"output.1": first - second})
    torch.testing.assert_close(backend._prepare_outputs_for_return(arguments)["output.1"], torch.full((2, 3), 4.0))


def test_torch_export_uses_flat_tensor_names(tmp_path):
    from aitune.torch.libs.exporting import ONNXExporter
    from aitune.torch.utils.tensor import format_tensor_name

    class Double(torch.nn.Module):
        def forward(self, x):
            return x * 2

    source = Double()
    recorder = RecordingModule(source, "torch", cache_dir_resolver=lambda: tmp_path / "torch")
    with global_context:
        for batch in [1, 4]:
            global_context.set(BATCH_SIZE_KEY, batch)
            recorder(torch.ones(batch, 3))
    graph = recorder.graph_specs[0]
    graph.input_spec.tensor_specs[0].name = "original.input"
    graph.output_spec.tensor_specs[0].name = "original.output"
    input_name = format_tensor_name(graph.input_spec.tensor_data[0][0].path, "input")
    output_name = format_tensor_name(graph.output_spec.tensor_data[0][0].path, "output")
    exporter = ONNXExporter(tmp_path / "export.onnx", use_dynamo=False)
    assert exporter._create_dynamic_axes(graph) == {input_name: [0], output_name: [0]}
    exported = onnx.load(exporter.export(source, ((torch.ones(2, 3),), {}), graph))
    assert [value.name for value in exported.graph.input] == [input_name]
    assert [value.name for value in exported.graph.output] == [output_name]


@pytest.mark.parametrize("use_dynamo", [False, True], ids=["trace", "dynamo"])
def test_mapping_entry_and_attribute_have_distinct_tensor_bindings(tmp_path, use_dynamo):
    """Keep both tensor values addressable by the input names in the exported model.

    Args:
        tmp_path: Directory for recorded samples and the exported ONNX model.
        use_dynamo: Select Dynamo or legacy ONNX tracing.
    """
    import onnxruntime as ort

    from aitune.torch.libs.exporting import ONNXExporter

    class SubtractBias(torch.nn.Module):
        def forward(self, payload):
            return payload["bias"] - payload.bias

    payload = UserDict(bias=torch.full((2, 3), 5.0))
    vars(payload)["bias"] = torch.ones(2, 3)
    sample = ((payload,), {})
    model = SubtractBias()
    recorder = RecordingModule(model, "bias", cache_dir_resolver=lambda: tmp_path)
    recorder(payload)
    (graph,) = recorder.graph_specs

    restored = GraphSpec.from_dict(pickle.loads(pickle.dumps(graph.to_dict())))
    calibration = prepare_calibration_data([sample], restored)
    assert len(calibration) == 2
    exporter = ONNXExporter(tmp_path / "bias.onnx", use_dynamo=use_dynamo)
    path = exporter.export(model, sample, graph)
    session = ort.InferenceSession(path.as_posix(), providers=["CPUExecutionProvider"])
    entry, attribute = session.get_inputs()
    assert {entry.name, attribute.name} == set(calibration)
    torch.testing.assert_close(torch.from_numpy(calibration[entry.name]), payload["bias"])
    torch.testing.assert_close(torch.from_numpy(calibration[attribute.name]), vars(payload)["bias"])
    (result,) = session.run(None, calibration)
    torch.testing.assert_close(torch.from_numpy(result), model(payload))


def test_tensor_profiles_reserve_existing_input_names(tmp_path):
    """Keep the original bias_attr key when generating a name for the bias attribute.

    Args:
        tmp_path: Directory for recorded samples.
    """
    from aitune.torch.backend.tensorrt.tensorrt_backend import TensorRTBackend, TensorRTBackendConfig
    from aitune.torch.backend.tensorrt.tensorrt_profile import TensorRTProfile

    class Combine(torch.nn.Module):
        def forward(self, payload):
            return payload["bias"] + payload.bias + payload["bias_attr"]

    payload = UserDict(bias=torch.ones(2, 3), bias_attr=torch.full((2, 3), 2.0))
    vars(payload)["bias"] = torch.full((2, 3), 3.0)
    recorder = RecordingModule(Combine(), "bias", cache_dir_resolver=lambda: tmp_path)
    recorder(payload)
    (graph,) = recorder.graph_specs
    sample = ((payload,), {})
    calibration = prepare_calibration_data([sample], graph)
    assert len(calibration) == 3
    torch.testing.assert_close(torch.from_numpy(calibration["input_payload_bias"]), payload["bias"])
    torch.testing.assert_close(torch.from_numpy(calibration["input_payload_bias_attr"]), payload["bias_attr"])

    profile = TensorRTProfile()
    for key in ("bias", "bias_attr"):
        profile.add_input_shape(("payload", key), (1, 3), (2, 3), (4, 3))
    for backend in (TensorRTBackend(), TensorRTBackend(TensorRTBackendConfig(profiles=[profile]))):
        (resolved,) = backend.get_profiles(graph, [sample])
        assert set(resolved) == set(calibration)


def test_legacy_onnx_preserves_dynamic_entry_and_attribute_updates(tmp_path):
    """Keep distinct dynamic state outputs when forward updates both tensors.

    Args:
        tmp_path: Directory for recorded samples and the exported ONNX model.
    """
    from aitune.torch.libs.exporting import ONNXExporter

    class UpdateBias(torch.nn.Module):
        def forward(self, payload):
            payload["bias"] = payload["bias"] + 1
            payload.bias = payload.bias + 2
            return payload["bias"] - payload.bias

    def make_payload(size):
        payload = UserDict(bias=torch.ones(size, 3))
        vars(payload)["bias"] = torch.zeros(size, 3)
        return payload

    model = UpdateBias()
    recorder = RecordingModule(model, "updates", cache_dir_resolver=lambda: tmp_path)
    recorder(make_payload(2))
    recorder(make_payload(4))
    (graph,) = recorder.graph_specs
    exporter = ONNXExporter(tmp_path / "updates.onnx", use_dynamo=False)
    exported = onnx.load(exporter.export(model, ((make_payload(2),), {}), graph))
    assert len(set(graph.output_names())) == 3
    assert tuple(output.name for output in exported.graph.output) == graph.output_names()
    assert all(value.type.tensor_type.shape.dim[0].dim_param for value in exported.graph.input)
    assert all(value.type.tensor_type.shape.dim[0].dim_param for value in exported.graph.output)
