# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TensorRTRuntime."""

import weakref
from collections import OrderedDict

import pytest
import torch

from aitune.torch.backend import TensorRTBackend
from aitune.torch.backend.backend import Backend, BackendState
from aitune.torch.backend.tensorrt.tensorrt_engine_info import TensorRTEngineInfo
from aitune.torch.backend.tensorrt.tensorrt_runtime import (
    SharedActivationMemory,
    TensorRTRuntime,
)
from aitune.torch.module.forward_signature import ForwardSignature
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.module.tuned_module import TunedModule


@pytest.fixture
def mock_trt(mocker):
    """Fixture that mocks TensorRT functionality."""
    mock_trt = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_runtime.trt")

    # Set up TensorIOMode enum
    class MockTensorIOMode:
        INPUT = 0
        OUTPUT = 1

    mock_trt.TensorIOMode = MockTensorIOMode

    # Create mock runtime
    mock_runtime = mocker.MagicMock()
    mock_trt.Runtime.return_value = mock_runtime

    # Create mock engine from runtime
    mock_engine = mocker.MagicMock()
    mock_runtime.deserialize_cuda_engine.return_value = mock_engine

    # Create mock execution context from engine
    mock_context = mocker.MagicMock()
    mock_engine.create_execution_context.return_value = mock_context

    # Set up other mock components
    mock_trt.Logger.WARNING = 1
    mock_trt.Logger.return_value = mocker.MagicMock()

    # Set up tensor methods to match create_execution_context implementation
    tensor_names = ["input", "output"]
    # We need to set num_io_tensors and get_tensor_name
    mock_engine.num_io_tensors = len(tensor_names)
    mock_engine.get_tensor_name.side_effect = lambda i: tensor_names[i]

    # Configure tensor modes, shapes and dtypes
    mock_engine.get_tensor_mode.side_effect = lambda name: (
        MockTensorIOMode.INPUT if name == "input" else MockTensorIOMode.OUTPUT
    )
    mock_engine.get_tensor_dtype.return_value = "float32"  # Any dtype will do for testing
    mock_context.get_tensor_shape.return_value = [1, 3, 224, 224]  # Example shape

    return mock_trt, mock_engine, mock_context


@pytest.fixture
def decoder(mock_trt, mocker):
    """Load two real backend runners against CPU stand-ins for TensorRT engines."""
    trt, _, _ = mock_trt
    engines = [mocker.MagicMock(device_memory_size_v2=size, num_io_tensors=0) for size in (512, 2048)]
    for engine in engines:
        engine.create_execution_context.side_effect = lambda *args, engine=engine: mocker.MagicMock(engine=engine)
    trt.Runtime.return_value.deserialize_cuda_engine.side_effect = engines
    mocker.patch("aitune.torch.backend.tensorrt.tensorrt_runtime.TensorRTEngineInfo")
    mocker.patch("aitune.torch.backend.tensorrt.tensorrt_backend.cuda_set_device")
    mocker.patch("torch.cuda.device")
    mocker.patch("torch.cuda.current_stream")
    mocker.patch("torch.cuda.Stream", side_effect=lambda: mocker.Mock())
    mocker.patch("torch.cuda.Event")
    mocker.patch.object(TensorRTRuntime, "load_engine", return_value=b"plan")
    mocker.patch.object(TensorRTBackend, "_load_trt_optimization_profiles", return_value=[])
    mocker.patch.object(TensorRTBackend, "_create_output_allocator")
    signature = ForwardSignature.from_callable(lambda x: x)
    backends: OrderedDict[SampleMetadata, Backend] = OrderedDict()
    for value in (1, 2):
        backend = TensorRTBackend()
        backend.state = BackendState.INACTIVE
        backend._device = torch.device("cpu")
        backend._engine_artifact = backend._trt_optimization_profiles_artifact = mocker.Mock()
        backends[SampleMetadata.from_inputs(signature.normalize((value,), {}).arguments, strict=True)] = backend
    return TunedModule(backends, "decoder", signature)


def test_module_shares_largest_buffer_with_captured_profiles(decoder, mock_trt):
    """The base contexts and later CUDA graph contexts must see the same stable address."""
    trt, _, _ = mock_trt
    decoder.activate()
    first, second = decoder.backends.values()
    pointer, size = first._base_context.set_device_memory.call_args.args
    assert pointer % 256 == 0
    assert size == 2048
    for backend in (first, second):
        backend._base_context.engine.create_execution_context.assert_called_once_with(
            trt.ExecutionContextAllocationStrategy.USER_MANAGED
        )
        backend._base_context.set_device_memory.assert_called_once_with(pointer, size)
    first._cuda_graphs.static_profile_indices.add(0)
    first._set_optimization_profiles({"x": torch.ones(1)})
    assert first._context is not first._base_context
    first._context.set_device_memory.assert_called_once_with(pointer, size)
    memory = weakref.ref(first._activation_memory)
    first.deactivate()
    assert memory() is not None
    decoder.deactivate()
    assert memory() is None


def test_last_tuned_engine_joins_without_reloading_or_changing_config(decoder):
    first, last = decoder.backends.values()
    last.activate()
    original = last._base_context
    config = last._config.to_dict()
    decoder.activate()
    assert last._config.to_dict() == config
    assert last._base_context is not original
    assert last._base_context.engine is original.engine
    assert last._base_context.set_device_memory.call_args == first._base_context.set_device_memory.call_args
    last._base_context.set_device_memory.assert_called_once()


def test_single_engine_shares_memory_with_its_cuda_graph(decoder):
    decoder.backends.popitem()
    decoder.activate()
    (runner,) = decoder.backends.values()
    base = runner._base_context
    pointer, size = base.set_device_memory.call_args.args
    assert size == 512
    runner._set_optimization_profiles({"x": torch.ones(1)})
    assert runner._context is not base
    runner._context.set_device_memory.assert_called_once_with(pointer, size)
    decoder.activate()
    assert runner._base_context is base
    base.set_device_memory.assert_called_once()


def test_shared_allocation_failure_rolls_back_all_graphs(decoder, mocker):
    mocker.patch.object(SharedActivationMemory, "allocate", side_effect=torch.OutOfMemoryError("decoder activations"))
    with pytest.raises(torch.OutOfMemoryError, match="decoder activations"):
        decoder.activate()
    assert all(backend.state == BackendState.INACTIVE for backend in decoder.backends.values())


def test_legacy_bindings_keep_independent_contexts(decoder, mock_trt):
    trt, _, _ = mock_trt
    del trt.IExecutionContext.set_device_memory
    decoder.activate()
    for backend in decoder.backends.values():
        backend._base_context.engine.create_execution_context.assert_called_once_with()
        backend._base_context.set_device_memory.assert_not_called()


def test_shared_buffer_is_exclusive_through_stream_completion(decoder, mocker):
    decoder.activate()
    first, second = decoder.backends.values()
    mocker.patch("torch.cuda.stream")
    first._graph_spec = mocker.Mock()
    first._cuda_graphs.clear()
    mocker.patch.object(first, "_prepare_inputs", return_value={"x": torch.ones(1)})
    mocker.patch.object(first, "_set_input_tensors")
    mocker.patch.object(first, "_prepare_outputs_for_return")

    def synchronize():
        assert not second._activation_memory.lock.acquire(blocking=False)

    first._cuda_stream.synchronize.side_effect = synchronize
    first.infer()
    first._cuda_stream.synchronize.assert_called_once()
    assert not second._activation_memory.lock.locked()


def test_create_execution_context(mock_trt, mocker):
    """Test create_execution_context method."""

    mock_trt_module, mock_engine, mock_context = mock_trt
    # Mock TensorRTEngineInfo
    mock_engine_info = mocker.MagicMock()
    mock_engine_info_class = mocker.patch(
        "aitune.torch.backend.tensorrt.tensorrt_runtime.TensorRTEngineInfo", return_value=mock_engine_info
    )

    # Create builder
    runtime = TensorRTRuntime()

    # Create mock engine bytes
    engine_bytes = b"mock engine bytes"

    # Create execution context
    context, bindings, input_names, output_names, engine_info = runtime.create_execution_context(engine_bytes)

    # Verify TensorRT interactions
    mock_trt_module.Runtime.assert_called_once()
    mock_trt_module.Runtime().deserialize_cuda_engine.assert_called_once_with(engine_bytes)
    mock_engine.create_execution_context.assert_called_once()

    # Verify returned values
    assert context is mock_context
    assert isinstance(bindings, dict)
    # Verify input and output names are populated
    assert len(input_names) > 0
    assert len(output_names) > 0
    # We expect 'input' to be in the input names and 'output' to be in output names
    # due to our fixture setup

    assert "input" in input_names
    assert "output" in output_names
    # Verify TensorRTEngineInfo was created and returned with the engine
    mock_engine_info_class.assert_called_once_with(engine=mock_engine)
    assert engine_info is mock_engine_info


def test_engine_info_discovers_output_input_aliases(mocker):
    mock_trt = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_engine_info.trt")
    mock_trt.TensorIOMode.INPUT = "input"
    mock_trt.TensorIOMode.OUTPUT = "output"
    mocker.patch(
        "aitune.torch.backend.tensorrt.tensorrt_engine_info._get_dtype_mapping",
        return_value={"float32": torch.float32},
    )
    engine = mocker.MagicMock()
    engine.num_io_tensors = 2
    engine.get_tensor_name.side_effect = lambda index: ("cache_input", "cache_output")[index]
    engine.get_tensor_mode.side_effect = lambda name: "input" if name == "cache_input" else "output"
    engine.get_tensor_dtype.return_value = "float32"
    engine.get_tensor_shape.return_value = (2,)
    engine.get_aliased_input_tensor.return_value = "cache_input"

    engine_info = TensorRTEngineInfo(engine)

    assert engine_info.output_input_aliases == {"cache_output": "cache_input"}


def test_load_engine(tmp_path):
    """Test load_engine method."""
    # Create mock engine file
    engine_content = b"mock engine content"
    engine_path = tmp_path / "tensorrt" / "test_model.plan"
    engine_path.parent.mkdir(parents=True, exist_ok=True)

    engine_path.write_bytes(engine_content)

    # Create builder
    runtime = TensorRTRuntime()

    # Load engine
    loaded_engine = runtime.load_engine(engine_path)

    # Verify loaded content
    assert loaded_engine == engine_content


def test_load_engine_file_not_found(tmp_path):
    """Test load_engine method with non-existent engine file."""
    # Create builder
    runtime = TensorRTRuntime()

    # Engine path that doesn't exist
    engine_path = tmp_path / "nonexistent.plan"

    # Load should fail
    with pytest.raises(FileNotFoundError):
        runtime.load_engine(engine_path)
