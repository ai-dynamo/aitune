# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for dynamic strategy and backend resolution."""

from unittest.mock import Mock

import pytest
import torch

from aitune.torch.backend import (
    ModuleFormat,
    ONNXRuntimeBackend,
    TensorRTBackend,
    TorchEagerBackend,
    TorchInductorAotBackend,
    TorchInductorJitBackend,
)
from aitune.torch.jit.config import Config
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.onnx_module import OnnxModule
from aitune.torch.module.wrapper_module import Module
from aitune.torch.tune_strategy import (
    Constraint,
    FirstWinsStrategy,
    LatencyBudgetStrategy,
    MaxThroughputStrategy,
    MinLatencyStrategy,
    resolve_strategy,
)
from aitune.torch.tune_strategy.resolver import materialize_strategy
from tests.utilities.helpers import make_recorded_graph_spec, make_sample_store


class DistributedModule(torch.nn.Identity):
    __module__ = "torch.distributed.test"


@pytest.fixture
def dry_run(tmp_path):
    def run(strategy, module):
        sample = ((torch.ones(1, 2),), {})
        graph_spec = make_recorded_graph_spec(module, sample, name="identity")
        samples = make_sample_store([sample], tmp_path)
        strategy.tune_dry_run(module, "identity", graph_spec, samples, torch.device("cpu"), tmp_path)
        return strategy.to_json_dict()["backends"]

    return run


@pytest.mark.parametrize("distributed", [False, True])
def test_dynamic_strategy_dry_run_uses_recorded_contract(distributed, dry_run):
    module = DistributedModule() if distributed else torch.nn.Identity()
    strategy = materialize_strategy(resolve_strategy(), module)
    assert isinstance(strategy, MaxThroughputStrategy)

    descriptions = dry_run(strategy, module)

    expected = [TorchInductorAotBackend, TorchInductorJitBackend]
    if not distributed:
        expected = [TensorRTBackend, TensorRTBackend, *expected]
    assert [type(backend) for backend in strategy._backends] == expected
    assert descriptions == [backend.describe() for backend in strategy._backends]


@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize(
    "strategy_type", [FirstWinsStrategy, MaxThroughputStrategy, MinLatencyStrategy, LatencyBudgetStrategy]
)
def test_explicit_candidates_are_preserved(strategy_type, empty, dry_run):
    backends = [] if empty else [TorchEagerBackend()]
    strategy = (
        strategy_type(backends=backends, latency_budget_ms=10)
        if strategy_type is LatencyBudgetStrategy
        else strategy_type(backends=backends)
    )

    assert dry_run(strategy, DistributedModule()) == [backend.describe() for backend in backends]


@pytest.mark.parametrize("distributed", [False, True])
def test_jit_defaults_resolve_for_module_topology(distributed, dry_run):
    module = DistributedModule() if distributed else torch.nn.Identity()
    strategy = Config().resolve_strategy(module)

    assert isinstance(strategy, MaxThroughputStrategy)
    descriptions = dry_run(strategy, module)
    expected = [TorchInductorAotBackend, TorchInductorJitBackend]
    if not distributed:
        expected = [TensorRTBackend, TensorRTBackend, *expected]
    assert [type(backend) for backend in strategy._backends] == expected
    assert descriptions == [backend.describe() for backend in strategy._backends]


def test_resolve_strategy_captures_dynamic_request():
    strategy = resolve_strategy(objective="throughput", compilation="any")

    assert strategy.to_json_dict() == {
        "objective": "throughput",
        "compilation": "any",
        "constraints": [],
        "backends": "resolved for each module",
    }


@pytest.mark.parametrize(
    "compilation,expected",
    [
        ("aot", [TensorRTBackend, TensorRTBackend, TorchInductorAotBackend]),
        ("jit", [TorchInductorJitBackend]),
        ("any", [TensorRTBackend, TensorRTBackend, TorchInductorAotBackend, TorchInductorJitBackend]),
    ],
)
def test_dynamic_strategy_uses_compilation_mode(compilation, expected):
    strategy = materialize_strategy(resolve_strategy(compilation=compilation), torch.nn.Identity())

    assert isinstance(strategy, MaxThroughputStrategy)
    assert [type(backend) for backend in strategy._backends] == expected


def test_dynamic_strategy_uses_distributed_candidates():
    strategy = materialize_strategy(resolve_strategy(), DistributedModule())

    assert isinstance(strategy, MaxThroughputStrategy)
    assert [type(backend) for backend in strategy._backends] == [TorchInductorAotBackend, TorchInductorJitBackend]


def test_dynamic_strategy_uses_only_onnx_compatible_candidates(tmp_path):
    module = OnnxModule(tmp_path / "model.onnx")

    strategy = materialize_strategy(resolve_strategy(), module)

    assert isinstance(strategy, MaxThroughputStrategy)
    assert [type(backend) for backend in strategy._backends] == [
        TensorRTBackend,
        ONNXRuntimeBackend,
    ]
    assert all(ModuleFormat.ONNX in backend._supported_modules for backend in strategy._backends)


def test_dynamic_strategy_rejects_jit_compilation_for_onnx_module(tmp_path):
    module = OnnxModule(tmp_path / "model.onnx")

    with pytest.raises(RuntimeError, match="No default backends support module 'OnnxModule'.*compilation='jit'"):
        materialize_strategy(resolve_strategy(compilation="jit"), module)


def test_dynamic_strategy_returns_fresh_backends():
    request = resolve_strategy()
    first = materialize_strategy(request, torch.nn.Identity())
    second = materialize_strategy(request, torch.nn.Identity())

    assert isinstance(first, MaxThroughputStrategy)
    assert isinstance(second, MaxThroughputStrategy)
    assert first is not second
    assert all(left is not right for left, right in zip(first._backends, second._backends, strict=True))


@pytest.mark.parametrize(
    "device, graph_count, capacity, shared_only",
    [("cuda:0", 3, 191, True), ("cuda:0", 3, 192, False), ("cuda:0", 1, 63, False), ("cpu", 3, 191, False)],
)
def test_multi_graph_dry_run_checks_weight_copies_before_build(mocker, device, graph_count, capacity, shared_only):
    """Three signatures need three 64-byte copies if each runner owns its weights."""
    model = Module(torch.nn.Linear(4, 4, bias=False, dtype=torch.float32), "projection")
    model.enable_recording()
    for rank in range(1, graph_count + 1):
        model(torch.ones((1,) * rank + (4,)))
    assert len(model.graph_specs) == graph_count
    mocker.patch.object(torch.cuda, "get_device_properties", return_value=Mock(total_memory=capacity))
    dry_run = mocker.spy(MaxThroughputStrategy, "tune_dry_run")

    model.tune(device=device, dry_run=True)

    expected = [TorchInductorJitBackend().describe()]
    if not shared_only:
        expected = materialize_strategy(resolve_strategy(), torch.nn.Identity()).to_json_dict()["backends"]
    assert [call.args[0].to_json_dict()["backends"] for call in dry_run.call_args_list] == [expected] * graph_count


def test_jit_resolution_keeps_only_shared_weights_when_copies_exceed_capacity(mocker, caplog):
    """Reproduce the 38 GiB transformer estimate without allocating its weights."""
    module = torch.nn.Module()
    weights = torch.empty(19 * 1024**3, dtype=torch.bfloat16, device="meta")
    module.register_parameter("weight", torch.nn.Parameter(weights))
    mocker.patch.object(torch.cuda, "get_device_properties", return_value=Mock(total_memory=95 * 1024**3))
    config = Config()

    strategy = config.resolve_strategy(module, graph_count=3, device=torch.device("cuda:1"))

    assert strategy.to_json_dict()["backends"] == [TorchInductorJitBackend().describe()]
    assert "Skipping automatic backends with separate weight copies" in caplog.text
    assert "3 graphs" in caplog.text
    assert "38.00 GiB" in caplog.text
    assert "95.00 GiB" in caplog.text
    # The same request can be reused for a smaller set of graphs.
    caplog.clear()
    smaller = config.resolve_strategy(module, graph_count=2, device=torch.device("cuda:1"))
    assert TorchInductorAotBackend().describe() in smaller.to_json_dict()["backends"]
    assert "Skipping automatic backends" not in caplog.text


def test_multi_graph_capacity_check_preserves_explicit_backends(mocker):
    strategy = FirstWinsStrategy([TorchInductorAotBackend()])
    module = torch.nn.Linear(4, 4, bias=False)
    config = Config(strategy=strategy)
    properties = mocker.patch.object(torch.cuda, "get_device_properties", return_value=Mock(total_memory=80))

    assert config.resolve_strategy(module, graph_count=3, device=torch.device("cuda:0")) is strategy
    properties.assert_not_called()


def test_per_graph_strategy_keeps_user_backend_and_filters_automatic_candidates(mocker):
    explicit = FirstWinsStrategy([TorchInductorAotBackend()])
    model = Module(torch.nn.Linear(4, 4, bias=False), "projection", strategies=[explicit, resolve_strategy()])
    model.enable_recording()
    model(torch.ones(1, 4))
    model(torch.ones(1, 1, 4))
    mocker.patch.object(torch.cuda, "get_device_properties", return_value=Mock(total_memory=80))

    first, second = model._get_strategies_for_graph_specs(
        None, model.graph_specs, dry_run=False, device=torch.device("cuda:0")
    )

    assert first is explicit
    assert first.to_json_dict()["backends"] == [TorchInductorAotBackend().describe()]
    assert second.to_json_dict()["backends"] == [TorchInductorJitBackend().describe()]


def test_multi_graph_resolution_skips_application_managed_placement(mocker):
    model = torch.nn.Sequential(DistributedModule(), torch.nn.Linear(4, 4))
    properties = mocker.patch.object(torch.cuda, "get_device_properties")

    strategy = Config().resolve_strategy(model, graph_count=3, device=torch.device("cuda:0"))

    assert TorchInductorAotBackend().describe() in strategy.to_json_dict()["backends"]
    properties.assert_not_called()


def test_replicated_weights_must_fit_on_the_smallest_gpu(mocker):
    module = torch.nn.Linear(4, 4, bias=False)
    mocker.patch.object(torch.cuda, "get_device_properties", return_value=Mock(total_memory=256))
    mocker.patch("aitune.torch.tune_strategy.resolver.coordinator.collect", return_value=[256, 128])

    strategy = Config().resolve_strategy(module, graph_count=3, device=torch.device("cuda:0"))

    assert strategy.to_json_dict()["backends"] == [TorchInductorJitBackend().describe()]


def test_automatic_aot_only_request_reports_insufficient_capacity(mocker):
    model = Module(torch.nn.Linear(4, 4, bias=False), "projection", strategy=resolve_strategy(compilation="aot"))
    model.enable_recording()
    model(torch.ones(1, 4))
    model(torch.ones(1, 1, 4))
    mocker.patch.object(torch.cuda, "get_device_properties", return_value=Mock(total_memory=80))

    with pytest.raises(RuntimeError, match="compilation='aot'.*shared weights"):
        model.tune(device="cuda:0", dry_run=True)


def test_aot_wrapper_materializes_strategy_for_each_module():
    request = resolve_strategy()
    ordinary = Module(torch.nn.Identity(), "ordinary", strategy=request)
    distributed = Module(DistributedModule(), "distributed", strategy=request)
    graph_spec = Mock(spec=GraphSpec)

    ordinary_strategy = ordinary._get_strategies_for_graph_specs(None, [graph_spec], dry_run=False)[0]
    distributed_strategy = distributed._get_strategies_for_graph_specs(None, [graph_spec], dry_run=False)[0]

    assert isinstance(ordinary_strategy, MaxThroughputStrategy)
    assert isinstance(distributed_strategy, MaxThroughputStrategy)
    assert [type(backend) for backend in ordinary_strategy._backends] == [
        TensorRTBackend,
        TensorRTBackend,
        TorchInductorAotBackend,
        TorchInductorJitBackend,
    ]
    assert [type(backend) for backend in distributed_strategy._backends] == [
        TorchInductorAotBackend,
        TorchInductorJitBackend,
    ]


def test_dynamic_strategy_applies_find_max_batch_size_configuration():
    request = resolve_strategy().enable_find_max_batch_size(False)

    strategy = materialize_strategy(request, torch.nn.Identity())

    assert isinstance(strategy, MaxThroughputStrategy)
    assert strategy._enable_find_max_batch_size is False


def test_dynamic_strategy_maps_latency_objective():
    strategy = materialize_strategy(resolve_strategy(objective="latency"), torch.nn.Identity())

    assert isinstance(strategy, MinLatencyStrategy)


def test_dynamic_strategy_maps_latency_limit():
    strategy = materialize_strategy(resolve_strategy(constraints=[Constraint.max_latency_ms(20)]), torch.nn.Identity())

    assert isinstance(strategy, LatencyBudgetStrategy)
    assert strategy.latency_budget_ms == 20


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"objective": "unknown"}, " Input should be 'throughput' or 'latency'"),
        ({"compilation": "unknown"}, "Input should be 'aot', 'jit' or 'any'"),
        ({"compilation": "mixed"}, "Input should be 'aot', 'jit' or 'any'"),
        (
            {"objective": "latency", "constraints": [Constraint.max_latency_ms(20)]},
            "only valid with objective='throughput'",
        ),
    ],
)
def test_resolve_strategy_rejects_invalid_options(kwargs, error):
    with pytest.raises(ValueError, match=error):
        resolve_strategy(**kwargs)


def test_max_latency_constraint_rejects_non_positive_value():
    with pytest.raises(ValueError, match="Constraint\nvalue\n  Input should be greater than 0"):
        Constraint.max_latency_ms(0)


def test_resolve_strategy_rejects_duplicate_constraint_types():
    with pytest.raises(ValueError, match="Only one constraint with metric='latency' and relation='at_most'"):
        resolve_strategy(constraints=[Constraint.max_latency_ms(10), Constraint.max_latency_ms(20)])
