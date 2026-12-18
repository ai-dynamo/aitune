# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import itertools
from types import SimpleNamespace

import onnx
import pytest
import torch
import torch.nn as nn
from onnx import TensorProto, helper

from aitune.torch.dataloader import DataLoaderFactory, InputConfig, MinMaxRandomDataset
from aitune.torch.distributed import DistributedOutcome
from aitune.torch.inspecting import inspect, module_inspector
from aitune.torch.inspecting.inspecting import _run_inference, _synchronize_inspection_result
from aitune.torch.inspecting.module_info import InspectedModulesInfo, ModuleInfo, OnnxModuleInfo
from aitune.torch.module import OnnxModule
from tests.utilities.helpers import xfail_fullgraph_under_force_eager

TEST_NUMBER_OF_ITERATIONS = 10


@pytest.fixture
def simple_model():
    """Create a simple model for testing."""
    return nn.Sequential(nn.Linear(10, 20), nn.ReLU(), nn.Linear(20, 5))


@pytest.fixture
def nested_model():
    """Create a nested model for testing."""

    class NestedModule(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(10, 10)
            self.relu = nn.ReLU()

        def forward(self, x):
            return self.relu(self.linear(x))

    return NestedModule()


@pytest.fixture
def custom_object():
    """Create a custom object for testing."""

    class CustomObject:
        def __init__(self):
            self.num_iterations = 4
            self.linear1 = nn.Linear(10, 10)
            self.relu = nn.ReLU()
            self.linear2 = nn.Linear(10, 10)

        def __call__(self, x):
            # Call linear1 multiple times
            for _ in range(self.num_iterations):
                x = self.linear1(x)
            # Then continue with the rest of the forward pass
            x = self.relu(x)
            x = self.linear2(x)
            return x

    return CustomObject()


@pytest.fixture
def sample_dataset():
    """Create a sample dataset for testing."""
    return torch.randn(10, 10)  # 10 samples of size 10


def test_inspect_simple_model(simple_model, sample_dataset):
    """Test inspecting a simple model."""
    # When inspecting the model
    modules_info = inspect(simple_model, sample_dataset)

    # Then verify the results
    assert isinstance(modules_info, InspectedModulesInfo)

    modules = modules_info.get_modules()

    assert len(modules) > 0
    assert all(isinstance(info, ModuleInfo) for info in modules)

    # Check that the model was executed
    assert any(info.forward_called for info in modules)
    assert any(info.execution_count > 0 for info in modules)
    assert any(info.total_execution_time > 0 for info in modules)


@pytest.mark.parametrize("wrap_in_factory", [False, True])
def test_inspect_min_max_random_dataset(simple_model, wrap_in_factory):
    """Test inspecting with a MinMaxRandomDataset, directly or through a DataLoaderFactory."""
    dataset = MinMaxRandomDataset(3, [InputConfig((10,), (10,))])
    factory = DataLoaderFactory(dataset)

    modules_info = inspect(
        simple_model, factory if wrap_in_factory else dataset, number_of_iterations=4, warmup_iterations=2
    )

    assert any(info.execution_count == 4 for info in modules_info.get_modules())
    assert factory.dataset is dataset


@pytest.mark.parametrize("dataset", [[], torch.utils.data.TensorDataset(torch.empty(0, 10))])
def test_inspect_rejects_empty_dataset(simple_model, dataset):
    """Test that inspecting an empty dataset raises a clear error instead of hanging."""
    with pytest.raises(ValueError, match="Dataset is empty"):
        inspect(simple_model, dataset, number_of_iterations=4, warmup_iterations=2)


def test_inspect_onnx_module_reports_declared_graph(tmp_path):
    path = tmp_path / "double.onnx"
    graph = helper.make_graph(
        [helper.make_node("Add", ["x", "x"], ["y"])],
        "double",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 3])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 3])],
    )
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8), path)

    source = OnnxModule(path)
    graph_info = source.graph_info
    assert graph_info.opsets == {"": 17}
    assert graph_info.opset_version == 17
    assert graph_info.operators == {"Add"}
    assert graph_info.input_names == ["x"]
    assert graph_info.output_names == ["y"]
    assert graph_info.input_dtypes == {"x": "FLOAT"}
    assert graph_info.output_dtypes == {"y": "FLOAT"}
    assert graph_info.input_shapes == {"x": ["batch", 3]}
    assert graph_info.output_shapes == {"y": ["batch", 3]}

    dataset = [{"x": torch.randn(3)} for _ in range(2)]
    report = inspect(source, dataset, number_of_iterations=1, warmup_iterations=1)
    (module_info,) = report.get_modules()
    assert isinstance(module_info, OnnxModuleInfo)
    assert module_info.module is source
    assert module_info.onnx_graph is graph_info
    assert module_info.execution_count == 1


def test_inspect_synchronizes_complete_inference_calls(mocker, simple_model, sample_dataset):
    """Test that inspection synchronizes ranks around complete model calls."""
    barrier = mocker.patch("aitune.torch.inspecting.inspecting.coordinator.barrier")
    broadcast = mocker.patch(
        "aitune.torch.inspecting.inspecting.coordinator.broadcast_from_rank0",
        side_effect=lambda value: value,
    )

    modules_info = inspect(simple_model, sample_dataset, number_of_iterations=3, warmup_iterations=2)

    assert barrier.call_count == 2 * (3 + 2)
    modules = modules_info.get_modules()
    broadcast.assert_called_once_with((
        modules_info._total_execution_time,
        tuple(
            (
                module.object_path,
                f"{module.module_type.__module__}.{module.module_type.__qualname__}",
                module.execution_count,
                module.total_execution_time,
            )
            for module in modules
        ),
    ))


def test_inspection_inference_coordinates_failures(mocker):
    error = RuntimeError("inference failed")
    outcome = mocker.patch(
        "aitune.torch.inspecting.inspecting.coordinator.outcome",
        return_value=DistributedOutcome(("RuntimeError",)),
    )
    mocker.patch("aitune.torch.inspecting.inspecting.coordinator.barrier")

    with pytest.raises(RuntimeError, match="inference failed"):
        _run_inference(mocker.Mock(side_effect=error), (), {})

    outcome.assert_called_once_with(error)


def test_inspection_uses_rank_zero_order_and_timings_for_selection(mocker):
    modules = [
        ModuleInfo(module=nn.ReLU(), name="first", object_path="first", execution_count=1, total_execution_time=0.9),
        ModuleInfo(module=nn.ReLU(), name="second", object_path="second", execution_count=1, total_execution_time=0.1),
    ]
    module_type = "torch.nn.modules.activation.ReLU"
    broadcast = mocker.patch(
        "aitune.torch.inspecting.inspecting.coordinator.broadcast_from_rank0",
        return_value=(1.0, (("second", module_type, 1, 0.8), ("first", module_type, 1, 0.2))),
    )

    total_execution_time, synchronized_modules = _synchronize_inspection_result(2.0, modules)
    modules_info = InspectedModulesInfo(total_execution_time, number_of_batches=1)
    for module in synchronized_modules:
        modules_info.add_module(module)

    assert [module.name for module in modules_info.get_modules()] == ["second", "first"]
    assert [module.name for module in modules_info.get_modules(limit=1)] == ["second"]
    assert [module.name for module in modules_info.get_modules(min_execution_ratio=0.5)] == ["second"]
    broadcast.assert_called_once_with((2.0, (("first", module_type, 1, 0.9), ("second", module_type, 1, 0.1))))


def test_inspection_rejects_modules_that_do_not_match_rank_zero(mocker):
    modules = [
        ModuleInfo(module=nn.ReLU(), name="local", object_path="local", execution_count=1, total_execution_time=0.1)
    ]
    mocker.patch(
        "aitune.torch.inspecting.inspecting.coordinator.broadcast_from_rank0",
        return_value=(1.0, (("remote", "torch.nn.modules.activation.ReLU", 1, 0.1),)),
    )

    with pytest.raises(RuntimeError, match="modules differ from rank zero"):
        _synchronize_inspection_result(1.0, modules)


def test_inspect_nested_model(nested_model, sample_dataset):
    """Test inspecting a nested model."""
    # When inspecting the nested model
    modules_info = inspect(nested_model.linear, sample_dataset, number_of_iterations=TEST_NUMBER_OF_ITERATIONS)

    # Then verify the results
    assert isinstance(modules_info, InspectedModulesInfo)

    modules = modules_info.get_modules()

    assert len(modules) > 0

    # Verify execution tracking
    assert modules[0].module == nested_model.linear
    assert modules[0].forward_called is True
    assert modules[0].execution_count == TEST_NUMBER_OF_ITERATIONS


def test_inspect_nested_model_with_inference_function(nested_model, sample_dataset):
    """Test inspecting a nested model with an inference function."""

    def inference_function(x):
        return nested_model.forward(x)

    # When inspecting the nested model
    modules_info = inspect(
        nested_model,
        sample_dataset,
        inference_function=inference_function,
        number_of_iterations=TEST_NUMBER_OF_ITERATIONS,
    )

    # Then verify the results
    assert isinstance(modules_info, InspectedModulesInfo)

    modules = modules_info.get_modules()

    assert len(modules) > 0

    # Verify execution tracking
    assert modules[0].module == nested_model
    assert modules[0].forward_called is True
    assert modules[0].execution_count == TEST_NUMBER_OF_ITERATIONS


def test_inspect_with_dataloader(simple_model):
    """Test inspecting with a DataLoader."""
    from aitune.torch.dataloader import DataLoaderFactory

    # Create a simple dataloader
    dataset = torch.randn(10, 10)
    dataloader = DataLoaderFactory(dataset=dataset)

    # When inspecting with dataloader
    modules_info = inspect(simple_model, dataloader)

    # Then verify the results
    assert isinstance(modules_info, InspectedModulesInfo)

    modules = modules_info.get_modules()

    assert len(modules) > 0
    assert any(info.forward_called for info in modules)


def test_inspect_with_complex_output(sample_dataset):
    """Test inspecting a model with complex output types."""

    class ComplexOutputModel(nn.Module):
        def forward(self, x):
            return {"output1": x + 1, "output2": (x * 2, x * 3), "output3": [x, x + 1]}

    model = ComplexOutputModel()

    # When inspecting the model
    modules_info = inspect(model, sample_dataset)

    # Then verify the results
    assert isinstance(modules_info, InspectedModulesInfo)

    modules = modules_info.get_modules()

    assert len(modules) > 0

    # Check output type tracking
    module_info = next(iter(modules))
    assert len(module_info.output_types) > 0
    assert module_info.output_types[0]["type"] == "dict"


def test_inspect_with_cuda(simple_model, sample_dataset):
    """Test inspecting a model on CUDA if available."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    # Move model and data to CUDA
    model = simple_model.cuda()
    dataset = sample_dataset.cuda()

    # When inspecting on CUDA
    modules_info = inspect(model, dataset)

    # Then verify the results
    assert isinstance(modules_info, InspectedModulesInfo)

    modules = modules_info.get_modules()

    assert len(modules) > 0
    assert any(info.forward_called for info in modules)
    assert any(info.total_execution_time > 0 for info in modules)


def test_inspect_with_mixed_precision(sample_dataset):
    """Test inspecting a model with mixed precision."""

    class MixedPrecisionModel(nn.Module):
        def __init__(self):
            super().__init__()
            # First layer in float16
            self.linear1 = nn.Linear(10, 20).to(torch.float16)
            self.relu = nn.ReLU()
            # Second layer in float32
            self.linear2 = nn.Linear(20, 5).to(torch.float32)

        def forward(self, x):
            # Convert input to float16 for first layer
            x = x.to(torch.float16)
            x = self.linear1(x)
            x = self.relu(x)
            # Convert to float32 for second layer
            x = x.to(torch.float32)
            x = self.linear2(x)
            return x

    model = MixedPrecisionModel()

    # When inspecting the model
    modules_info = inspect(model, sample_dataset)

    # Then verify the results
    assert isinstance(modules_info, InspectedModulesInfo)

    modules = modules_info.get_modules()

    assert len(modules) > 0

    # Check precision tracking
    module_info = next(iter(modules))
    precisions = module_info.precisions
    assert torch.float16 in precisions
    assert torch.float32 in precisions


def test_inspect_with_invalid_input():
    """Test inspecting with invalid input."""
    # When inspecting with invalid input
    with pytest.raises(TypeError):
        inspect(None, torch.randn(10, 10))


def test_inspect_with_multiple_forward_calls(simple_model, sample_dataset):
    """Test inspecting with multiple forward calls."""
    # When inspecting with multiple forward calls
    modules_info = inspect(simple_model, sample_dataset)

    # Then verify execution tracking
    module_info = next(iter(modules_info.get_modules()))
    assert module_info.execution_count > 0
    assert module_info.total_execution_time > 0
    assert module_info.average_execution_time > 0


def test_inspect_with_custom_object(sample_dataset):
    """Test inspecting a custom object with PyTorch modules."""

    class CustomObject:
        def __init__(self):
            self.model = nn.Sequential(nn.Linear(10, 20), nn.ReLU())
            self.extra_data = torch.randn(5, 5)

        def __call__(self, x):
            return self.model(x)

    custom_obj = CustomObject()

    # When inspecting custom object
    modules_info = inspect(custom_obj, sample_dataset)

    # Then verify the results
    assert isinstance(modules_info, InspectedModulesInfo)

    modules = modules_info.get_modules()

    assert len(modules) > 0
    assert any(info.forward_called for info in modules)


def test_inspect_with_custom_object_without_modules(sample_dataset):
    """Test inspecting a custom object without PyTorch modules."""

    class CustomObject:
        def __init__(self):
            self.data = torch.randn(10, 10)

        def __call__(self, x):
            return x + self.data

    custom_obj = CustomObject()

    # When inspecting custom object without modules
    modules_info = inspect(custom_obj, sample_dataset)

    # Then verify the results
    assert isinstance(modules_info, InspectedModulesInfo)
    assert len(modules_info.get_modules()) == 0  # No modules to inspect


def test_inspect_with_custom_object_with_attributes(sample_dataset):
    """Test inspecting a custom object with various attribute types."""

    class CustomObject:
        def __init__(self):
            self.model = nn.Linear(10, 20)
            self.data = torch.randn(5, 5)
            self.list_data = [1, 2, 3]
            self.dict_data = {"key": "value"}

        def __call__(self, x):
            return self.model(x)

    custom_obj = CustomObject()

    # When inspecting custom object with various attributes
    modules_info = inspect(custom_obj, sample_dataset)

    # Then verify the results
    assert isinstance(modules_info, InspectedModulesInfo)

    modules = modules_info.get_modules()

    assert len(modules) > 0
    assert any(info.forward_called for info in modules)


def test_get_modules_after_inspection(custom_object, sample_dataset):
    """Test getting executed modules after inspection."""
    # When inspecting custom object with various attributes
    modules_info = inspect(custom_object, sample_dataset, number_of_iterations=TEST_NUMBER_OF_ITERATIONS)

    # Then verify the results
    executed_modules = modules_info.get_modules()

    assert len(executed_modules) == 3
    assert executed_modules[0].name == "linear1"
    assert executed_modules[0].execution_count == TEST_NUMBER_OF_ITERATIONS * custom_object.num_iterations
    for idx in [1, 2]:
        assert executed_modules[idx].name in ["linear2", "relu"]
        assert executed_modules[idx].execution_count == TEST_NUMBER_OF_ITERATIONS


def test_get_modules_preserves_discovery_order_by_default():
    """Test getting modules without filtering preserves discovery order."""
    modules_info = InspectedModulesInfo(total_execution_time=1.0, number_of_batches=1)
    for name, execution_time in [("first", 0.1), ("second", 0.3), ("third", 0.2)]:
        modules_info.add_module(
            ModuleInfo(
                module=nn.ReLU(),
                name=name,
                execution_count=1,
                total_execution_time=execution_time,
                object_path=name,
            )
        )

    executed_modules = modules_info.get_modules()

    assert [module.name for module in executed_modules] == ["first", "second", "third"]


def test_get_modules_with_limit_orders_by_execution_time():
    """Test limiting modules selects the modules with the highest execution time."""
    modules_info = InspectedModulesInfo(total_execution_time=1.0, number_of_batches=1)
    for name, execution_time in [("first", 0.1), ("second", 0.3), ("third", 0.2)]:
        modules_info.add_module(
            ModuleInfo(
                module=nn.ReLU(),
                name=name,
                execution_count=1,
                total_execution_time=execution_time,
                object_path=name,
            )
        )

    executed_modules = modules_info.get_modules(limit=2)

    assert [module.name for module in executed_modules] == ["second", "third"]


def test_get_modules_with_min_execution_ratio():
    """Test getting executed modules with a minimum execution ratio."""
    modules_info = InspectedModulesInfo(total_execution_time=1.0, number_of_batches=1)
    modules_info.add_module(
        ModuleInfo(
            module=nn.Linear(10, 10),
            name="linear1",
            execution_count=TEST_NUMBER_OF_ITERATIONS * 4,
            total_execution_time=0.3,
            object_path="linear1",
        )
    )
    modules_info.add_module(
        ModuleInfo(
            module=nn.ReLU(),
            name="relu",
            execution_count=TEST_NUMBER_OF_ITERATIONS,
            total_execution_time=0.2,
            object_path="relu",
        )
    )
    modules_info.add_module(
        ModuleInfo(
            module=nn.Linear(10, 10),
            name="linear2",
            execution_count=TEST_NUMBER_OF_ITERATIONS,
            total_execution_time=0.1,
            object_path="linear2",
        )
    )

    executed_modules = modules_info.get_modules(min_execution_ratio=0.25)

    assert len(executed_modules) == 1
    assert executed_modules[0].name == "linear1"
    assert executed_modules[0].execution_count == TEST_NUMBER_OF_ITERATIONS * 4


@pytest.mark.parametrize("min_execution_ratio", [-0.01, 1.01])
def test_get_modules_rejects_invalid_min_execution_ratio(min_execution_ratio: float):
    """Test rejecting invalid minimum execution ratios."""
    modules_info = InspectedModulesInfo(total_execution_time=1.0, number_of_batches=1)

    with pytest.raises(ValueError, match="value must be between 0 and 1"):
        modules_info.get_modules(min_execution_ratio=min_execution_ratio)


def test_get_modules_after_inspection_with_limit(custom_object, sample_dataset, mocker):
    """Test getting executed modules with a limit."""
    # Make every module call take one fake time unit so ordering by total time is deterministic
    mocker.patch(
        "aitune.torch.inspecting.module_inspector.time",
        SimpleNamespace(perf_counter=itertools.count().__next__),
    )
    # When inspecting custom object with various attributes
    modules_info = inspect(custom_object, sample_dataset, number_of_iterations=TEST_NUMBER_OF_ITERATIONS)

    # Then verify the results
    executed_modules = modules_info.get_modules(limit=2)
    assert len(executed_modules) == 2
    assert executed_modules[0].name == "linear1"
    assert executed_modules[0].execution_count == TEST_NUMBER_OF_ITERATIONS * custom_object.num_iterations

    assert executed_modules[1].name in ["linear2", "relu"]
    assert executed_modules[1].execution_count == TEST_NUMBER_OF_ITERATIONS


class _Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(10, 10)
        self.out = nn.Linear(10, 10)

    def forward(self, x):
        return self.out(torch.relu(self.proj(x)))


class _ModelWithEncoder(nn.Module):
    def __init__(self, encoder: nn.Module):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(10, 5)

    def forward(self, x):
        return self.head(self.encoder(x))


def _inspected_counts(model: nn.Module, min_depth: int = 1) -> dict[str | None, int]:
    with torch.no_grad():
        modules_info = inspect(
            model, torch.randn(4, 10), number_of_iterations=2, warmup_iterations=1, min_depth=min_depth
        )
    return {info.object_path: info.execution_count for info in modules_info.get_modules()}


def test_inspect_model_with_a_part_compiled_with_fullgraph():
    """A ``torch.compile(fullgraph=True)`` part is timed as one call; the calls Dynamo traces inside it are not."""
    torch._dynamo.reset()
    model = _ModelWithEncoder(_Encoder())
    # The eager backend still traces with Dynamo, which is what failed, without compiling kernels.
    compiled_forward = torch.compile(model.encoder.forward, fullgraph=True, backend="eager")
    model.encoder.forward = compiled_forward

    assert _inspected_counts(model) == {".encoder": 2, ".head": 2}
    assert model.encoder.forward is compiled_forward


@pytest.mark.parametrize("fullgraph", [False, True])
def test_inspect_model_with_a_part_compiled_with_module_compile(fullgraph):
    """``nn.Module.compile()`` compiles the whole call, so the compiled module is timed from outside it as one call."""
    torch._dynamo.reset()
    model = _ModelWithEncoder(_Encoder())
    model.encoder.compile(fullgraph=fullgraph, backend="eager")
    compiled_call = model.encoder._compiled_call_impl

    assert _inspected_counts(model) == {".encoder": 2, ".head": 2}
    assert model.encoder._compiled_call_impl is compiled_call


def test_inspect_model_with_a_child_compiled_with_torch_compile():
    """``torch.compile(module)`` gives an ``OptimizedModule`` child, timed as one call."""
    torch._dynamo.reset()
    encoder = torch.compile(_Encoder(), backend="eager")
    assert isinstance(encoder, nn.Module)
    model = _ModelWithEncoder(encoder)

    assert _inspected_counts(model) == {".encoder": 2, ".head": 2}


def test_inspect_model_compiled_whole_around_a_compiled_part():
    """A ``nn.Module.compile()`` part inside a ``fullgraph=True`` compiled model is traced, not timed."""
    torch._dynamo.reset()
    model = _ModelWithEncoder(_Encoder())
    model.encoder.compile(backend="eager")
    model.compile(fullgraph=True, backend="eager")

    assert _inspected_counts(model, min_depth=0) == {"": 2}


def _compiled_module_warnings(warning) -> list[str]:
    messages = [call.args[0] % call.args[1:] for call in warning.call_args_list]
    return [message for message in messages if "compiled with torch.compile" in message]


def _compile_encoder(model: _ModelWithEncoder, how: str, fullgraph: bool) -> None:
    if how == "forward":
        model.encoder.forward = torch.compile(model.encoder.forward, fullgraph=fullgraph, backend="eager")
    elif how == "module.compile":
        model.encoder.compile(fullgraph=fullgraph, backend="eager")
    else:
        encoder = torch.compile(model.encoder, fullgraph=fullgraph, backend="eager")
        assert isinstance(encoder, nn.Module)
        model.encoder = encoder


@pytest.mark.parametrize("fullgraph", [False, True])
@pytest.mark.parametrize("how", ["forward", "module.compile", "torch.compile"])
def test_inspect_warns_about_compiled_modules_whose_submodules_were_not_inspected(mocker, how, fullgraph):
    torch._dynamo.reset()
    model = _ModelWithEncoder(_Encoder())
    _compile_encoder(model, how, fullgraph)
    warning = mocker.patch.object(module_inspector.logger, "warning")

    _inspected_counts(model)

    assert _compiled_module_warnings(warning) == [
        ".encoder is compiled with torch.compile; the modules inside it were not inspected. To inspect them, run "
        'ait.inspect under torch.compiler.set_stance("force_eager").'
    ]


@pytest.mark.parametrize("how", ["model.compile", "torch.compile"])
def test_inspect_warning_names_a_compiled_root_the_model(mocker, how):
    torch._dynamo.reset()
    model = _ModelWithEncoder(_Encoder())
    if how == "model.compile":
        model.compile(backend="eager")
    else:
        compiled = torch.compile(model, backend="eager")
        assert isinstance(compiled, nn.Module)
        model = compiled
    warning = mocker.patch.object(module_inspector.logger, "warning")

    _inspected_counts(model, min_depth=0)

    (message,) = _compiled_module_warnings(warning)
    assert message.startswith("The model is compiled with torch.compile;")


def test_inspect_does_not_warn_about_unused_submodules_under_force_eager(mocker):
    """Under ``force_eager`` the compiled part's used submodules ran; an unused one stays uncounted without a warning."""

    class EncoderWithUnusedChild(_Encoder):
        def __init__(self):
            super().__init__()
            self.unused = nn.Linear(10, 10)

    torch._dynamo.reset()
    model = _ModelWithEncoder(EncoderWithUnusedChild())
    model.encoder.compile(backend="eager")
    warning = mocker.patch.object(module_inspector.logger, "warning")

    with torch.compiler.set_stance("force_eager"):
        assert _inspected_counts(model, min_depth=2) == {".encoder.proj": 2, ".encoder.out": 2}

    assert _compiled_module_warnings(warning) == []


@pytest.mark.parametrize("how", ["decorator", "call"])
def test_inspect_does_not_warn_about_a_disabled_forward(mocker, how):
    """A ``torch.compiler.disable``'d ``forward`` runs eagerly; its module is not a compiled module."""

    class DisabledEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.unused = nn.Linear(10, 10)  # registered but never called, so a false "compiled" verdict warns

        @torch.compiler.disable
        def forward(self, x):
            return x

    class EagerEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.unused = nn.Linear(10, 10)

        def forward(self, x):
            return x

    torch._dynamo.reset()
    model = _ModelWithEncoder(DisabledEncoder() if how == "decorator" else EagerEncoder())
    if how == "call":
        model.encoder.forward = torch.compiler.disable(model.encoder.forward)
    warning = mocker.patch.object(module_inspector.logger, "warning")

    _inspected_counts(model, min_depth=2)

    assert _compiled_module_warnings(warning) == []


class _EagerBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.lin = nn.Linear(10, 10)

    @torch.compiler.disable
    def forward(self, x):
        return self.lin(x)


class _EncoderWithEagerBlock(_Encoder):
    def __init__(self):
        super().__init__()
        self.eager_block = _EagerBlock()

    def forward(self, x):
        return self.out(self.eager_block(self.proj(x)))


class _EncoderWithBlocks(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(10, 10), nn.Linear(10, 10)])

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x


@pytest.mark.parametrize("force_eager", [False, True])
@pytest.mark.parametrize("how", ["forward", "module.compile", "torch.compile"])
@pytest.mark.parametrize("encoder_class", [_EncoderWithEagerBlock, _EncoderWithBlocks])
def test_inspect_warns_only_when_the_compiled_part_was_traced(mocker, encoder_class, how, force_eager):
    """Modules below a ``torch.compiler.disable`` call are counted, but their traced siblings still need the warning.

    The submodules of a container such as ``nn.ModuleList`` count as called by the compiled part directly.
    """
    torch._dynamo.reset()
    model = _ModelWithEncoder(encoder_class())
    _compile_encoder(model, how, fullgraph=False)
    warning = mocker.patch.object(module_inspector.logger, "warning")

    with torch.compiler.set_stance("force_eager" if force_eager else "default"):
        _inspected_counts(model, min_depth=2)

    expected = [] if force_eager else [".encoder is compiled with torch.compile;"]
    assert [message.split(" the modules")[0] for message in _compiled_module_warnings(warning)] == expected


@xfail_fullgraph_under_force_eager
def test_inspect_under_force_eager_inspects_inside_compiled_parts(mocker):
    torch._dynamo.reset()
    model = _ModelWithEncoder(_Encoder())
    model.encoder.compile(fullgraph=True, backend="eager")
    warning = mocker.patch.object(module_inspector.logger, "warning")

    with torch.compiler.set_stance("force_eager"):
        counts = _inspected_counts(model, min_depth=2)

    assert counts == {".encoder.proj": 2, ".encoder.out": 2}
    assert _compiled_module_warnings(warning) == []


@pytest.mark.parametrize("fullgraph", [False, pytest.param(True, marks=xfail_fullgraph_under_force_eager)])
def test_inspect_under_force_eager_counts_a_module_compile_part_once(fullgraph):
    """Under ``force_eager`` the compiled call runs eagerly and reaches the ``forward`` wrapper; count the call once."""
    torch._dynamo.reset()
    model = _ModelWithEncoder(_Encoder())
    model.encoder.compile(fullgraph=fullgraph, backend="eager")

    with torch.compiler.set_stance("force_eager"):
        assert _inspected_counts(model) == {".encoder": 2, ".head": 2}
