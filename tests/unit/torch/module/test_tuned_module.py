# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for tuned module."""

from collections import OrderedDict
from unittest.mock import Mock

import pytest
import torch

from aitune.torch.backend.activation import ActivationContext
from aitune.torch.backend.backend import Backend, BackendState, BuildMode, ExecutionMode
from aitune.torch.backend.torch_inductor_aot_backend import TorchInductorAotBackend
from aitune.torch.backend.torch_inductor_jit_backend import TorchInductorJitBackend
from aitune.torch.config import AITuneConfig
from aitune.torch.module.forward_signature import ForwardSignature
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.module.sample_store import SampleStore
from aitune.torch.module.tuned_module import TunedModule
from tests.toy_backends import SleepBackend
from tests.utilities.helpers import make_graph_spec


def get_tuned_module(check_graph=True, strict_mode=False):
    config = AITuneConfig()
    config.strict_mode = strict_mode
    forward_signature = ForwardSignature.from_callable(lambda x: x)
    graph1 = SampleMetadata.from_inputs(
        forward_signature.normalize((1,), {}).arguments,
        strict=strict_mode,
    )
    graph2 = SampleMetadata.from_inputs(
        forward_signature.normalize((torch.randn(2),), {}).arguments,
        strict=strict_mode,
    )
    backend1 = Mock()
    backend2 = Mock()
    backends = OrderedDict({graph1: backend1, graph2: backend2})

    module = TunedModule(
        backends=backends,
        check_graph=check_graph,
        config=config,
        module_name="test",
        forward_signature=forward_signature,
    )
    return backend1, backend2, module


@pytest.mark.parametrize("ignored_at_tuning", [False, True])
def test_dispatch_explains_identity_comparison(ignored_at_tuning):
    """Diagnose fresh instances and types that were ignored during tuning.

    Args:
        ignored_at_tuning: Whether the recorded graph omitted the opaque input.
    """

    x = torch.ones(2)
    inputs = {"x": x} if ignored_at_tuning else {"x": x, "ctx": [object()]}
    recorded = SampleMetadata.from_inputs(inputs, strict=True)
    backend = Mock(spec=Backend)
    module = TunedModule(
        OrderedDict({recorded: backend}),
        module_name="test",
        forward_signature=ForwardSignature.from_callable(lambda x, ctx: x),
        config=AITuneConfig(),
    )
    with pytest.raises(RuntimeError, match="No backend found") as error:
        module(x, [object()])
    assert "Locator.ignore_type(object)" in str(error.value)
    assert "by identity" in str(error.value)
    assert ("may have been ignored during tuning" in str(error.value)) == ignored_at_tuning

    with pytest.raises(RuntimeError, match="No backend found") as error:
        module(x, [lambda t: t + 1])
    assert "Locator." not in str(error.value)

    with pytest.raises(RuntimeError, match="No backend found") as error:
        module(x.unsqueeze(0), [object()])
    assert "Locator." not in str(error.value)
    backend.infer.assert_not_called()


def test_unique_backend():
    metadata = Mock(spec=SampleMetadata)
    backend = Mock(spec=Backend)
    backends = OrderedDict({metadata: backend})
    forward_signature = ForwardSignature.from_callable(lambda x: x)
    module = TunedModule(
        backends=backends,
        check_graph=False,
        module_name="test",
        forward_signature=forward_signature,
    )

    module(2)
    backend.infer.assert_called_with(2)


@pytest.mark.parametrize("check_graph", [True, False])
def test_multiple_dict_backends(check_graph):
    backend1, backend2, module = get_tuned_module(check_graph, strict_mode=True)

    module(1)
    backend1.infer.assert_called_with(1)
    x = torch.randn(8)
    module(x)
    backend2.infer.assert_called_with(x)

    with pytest.raises(RuntimeError):
        module("unseen")


@pytest.mark.parametrize("check_graph", [True, False])
def test_equivalent_call_layouts_use_same_backend(check_graph):
    def forward(x, y):
        return x + y

    config = AITuneConfig()
    config.strict_mode = True
    signature = ForwardSignature.from_callable(forward)
    forward_inputs = signature.normalize((1, 2), {})
    metadata = SampleMetadata.from_inputs(forward_inputs.arguments, strict=True)
    backend = Mock()
    module = TunedModule(
        OrderedDict({metadata: backend}),
        module_name="test",
        check_graph=check_graph,
        config=config,
        forward_signature=signature,
    )

    module(1, 2)
    backend.infer.assert_called_with(1, 2)
    module(1, y=2)
    backend.infer.assert_called_with(1, y=2)
    module(x=1, y=2)
    backend.infer.assert_called_with(x=1, y=2)
    module(y=2, x=1)
    backend.infer.assert_called_with(y=2, x=1)

    assert backend.infer.call_count == 4


class RunnerGroup:
    """Make the complete set of runners visible to each member after activation."""

    def __init__(self, device):
        self.runners = []
        self.ready = False

    def finalize(self):
        assert all(runner.state in (BackendState.ACTIVE, BackendState.DEPLOYED) for runner in self.runners)
        self.ready = True
        self.runners.clear()


class CustomBackend(SleepBackend):
    """Share a resource using the existing backend implementation hooks."""

    _build_mode = BuildMode.AHEAD_OF_TIME
    _execution_modes = frozenset({ExecutionMode.SINGLE_GPU})
    group: RunnerGroup | None = None

    def _activate(self):
        context = self._activation_context
        if context is None:
            return
        self.group = context.resource(type(self), self.device, RunnerGroup)
        assert not self.group.ready
        self.group.runners.append(self)

    def _deploy(self):
        self._activate()

    def _deactivate(self):
        self.group = None


def _custom_module(state):
    _, _, module = get_tuned_module()
    runners = (CustomBackend(), CustomBackend())
    for metadata, runner in zip(module.backends, runners, strict=True):
        runner._device = torch.device("cpu")
        runner.state = state
        module.backends[metadata] = runner
    return module, runners


def test_activation_resources_are_local_to_a_module_and_activation():
    module, (first, second) = _custom_module(BackendState.INACTIVE)
    other, others = _custom_module(BackendState.INACTIVE)
    module.activate()
    other.activate()
    original = first.group
    assert original is not None and original.ready and second.group is original
    assert all(runner.group is not original for runner in others)
    module.activate()
    assert first.group is original
    module.deactivate()
    module.activate()
    assert first.group is not None and first.group is second.group and first.group is not original


def test_checkpoint_uses_deployment_device_for_shared_resources():
    module, (first, second) = _custom_module(BackendState.CHECKPOINT_LOADED)
    second._device = torch.device("cuda:1")
    module.deploy(torch.device("cpu"))
    assert first.group is not None and first.group is second.group and first.group.ready


def test_standalone_activation_does_not_reuse_module_resources():
    module, (first, _) = _custom_module(BackendState.INACTIVE)
    module.activate()
    module.deactivate()
    first.activate()
    assert first.is_active and first.group is None


def test_module_passes_same_context_to_active_and_inactive_runners():
    first, last, module = get_tuned_module()
    first.is_active = False
    last.is_active = True
    module.activate()
    context = first.activate.call_args.kwargs["context"]
    assert isinstance(context, ActivationContext)
    last.activate.assert_called_once_with(context=context)


def test_activation_resources_are_isolated_by_device_and_backend():
    context = ActivationContext()
    cpu = torch.device("cpu")
    group = context.resource(CustomBackend, cpu, RunnerGroup)
    assert group is not context.resource(SleepBackend, cpu, RunnerGroup)
    assert group is not context.resource(CustomBackend, torch.device("cuda:1"), RunnerGroup)


def test_finalization_failure_releases_all_deployed_runners(mocker):
    module, runners = _custom_module(BackendState.CHECKPOINT_LOADED)
    mocker.patch.object(RunnerGroup, "finalize", side_effect=RuntimeError("shared resource failed"))
    with pytest.raises(RuntimeError, match="shared resource failed"):
        module.deploy(torch.device("cpu"))
    assert all(runner.state == BackendState.RELEASED and runner.group is None for runner in runners)


def test_activation_failure_releases_previously_loaded_graphs():
    """A module that cannot load all graphs must release the runners it loaded."""
    first, second, module = get_tuned_module()
    first.is_active = second.is_active = False
    second.activate.side_effect = torch.OutOfMemoryError("second graph")

    with pytest.raises(torch.OutOfMemoryError, match="second graph"):
        module.activate()

    first.deactivate.assert_called_once()


def test_deactivate():
    backend1, backend2, module = get_tuned_module(check_graph=True)

    module.deactivate()

    backend1.deactivate.assert_called()
    backend2.deactivate.assert_called()


def test_artifact_delegates_to_the_unique_backend():
    expected = object()
    backend = Mock(spec=Backend)
    backend.artifact.return_value = expected
    module = TunedModule(
        backends=OrderedDict({Mock(spec=SampleMetadata): backend}),
        check_graph=False,
        module_name="test",
        forward_signature=ForwardSignature.from_callable(lambda x: x),
    )

    assert module.artifact() is expected


def test_artifact_rejects_multiple_compiled_graphs():
    _, _, module = get_tuned_module()

    with pytest.raises(RuntimeError, match="has 2 compiled graphs"):
        module.artifact()


def test_serialization(tmp_path):
    """Test serialization and deserialization of TunedModule."""
    kwargs = {}
    signature = ForwardSignature.from_callable(lambda x: x)
    graph1 = SampleMetadata.from_inputs(signature.normalize((1,), kwargs).arguments, strict=True)
    graph2 = SampleMetadata.from_inputs(signature.normalize((torch.randn(2),), kwargs).arguments, strict=True)
    backend1 = TorchInductorJitBackend()
    backend2 = TorchInductorJitBackend()
    backend1._orig_module = Mock(spec=torch.nn.Module)
    backend2._orig_module = Mock(spec=torch.nn.Module)
    backend1._samples = SampleStore.from_samples([((1,), {})], tmp_path, "graph1")
    backend2._samples = SampleStore.from_samples([((torch.randn(2),), {})], tmp_path, "graph2")
    backends: OrderedDict[SampleMetadata, Backend] = OrderedDict({graph1: backend1, graph2: backend2})

    module = TunedModule(
        backends=backends,
        check_graph=True,
        module_name="test",
        forward_signature=signature,
    )
    # Serialize
    state_dict = module.to_dict()

    # Deserialize
    new_module = TunedModule.from_dict(Mock(spec=torch.nn.Module), state_dict)
    assert new_module._check_graph == module._check_graph
    assert new_module._forward_signature == signature
    assert len(new_module._backends) == len(module._backends)
    assert all(k1 == k2 for k1, k2 in zip(new_module._backends.keys(), module._backends.keys(), strict=False))


def test_deserialize_aot_preserves_distributed_module_placement(mocker):
    """AOT deserialization must not offload an application-placed distributed module to meta."""
    signature = ForwardSignature.from_callable(lambda x: x)
    metadata = SampleMetadata.from_inputs(signature.normalize((torch.randn(2),), {}).arguments, strict=True)
    backend = TorchInductorAotBackend()
    backend._compiled_model_artifact = Mock()
    backend._device = torch.device("cuda:0")
    sample = ((torch.randn(2),), {})
    backend._graph_spec = make_graph_spec(lambda x: x, sample, sample[0][0], strict=True)
    tuned_module = TunedModule(
        backends=OrderedDict({metadata: backend}),
        check_graph=True,
        module_name="test",
        forward_signature=signature,
    )
    module = torch.nn.Linear(2, 2)
    # The module starts on CPU; distributed placement makes that placement application-managed, so AOT
    # deserialization must preserve it instead of applying the ordinary-module meta offload.
    mocker.patch("aitune.torch.utils.module.has_distributed_placement", return_value=True)

    TunedModule.from_dict(module, tuned_module.to_dict())

    assert next(module.parameters()).device.type == "cpu"


@pytest.mark.parametrize("is_any_jit", [False, True])
def test_deserialize_cleans_offloaded_weights_before_restoring_backend(mocker, is_any_jit):
    module = torch.nn.Linear(2, 2)
    signature = ForwardSignature.from_callable(module.forward)
    metadata = SampleMetadata.from_inputs(signature.normalize((torch.randn(2),), {}).arguments, strict=True)
    events = []

    def cleanup():
        assert module.weight.device.type == "meta"
        events.append("cleanup")

    mocker.patch("aitune.torch.utils.module.cleanup_memory", side_effect=cleanup)
    backend_class = TorchInductorJitBackend if is_any_jit else TorchInductorAotBackend
    backend = Mock(spec=Backend)

    def restore(original_module, backend_state):
        assert original_module is module
        assert events == ([] if is_any_jit else ["cleanup"])
        assert module.weight.device.type == ("cpu" if is_any_jit else "meta")
        events.append("restore")
        return backend

    mocker.patch.object(backend_class, "from_dict", side_effect=restore)
    mocker.patch("aitune.torch.module.tuned_module.global_config.device_after_tuning", "meta")
    state = {
        TunedModule.IS_ANY_JIT_KEY: is_any_jit,
        TunedModule.BACKENDS_KEY: [(metadata.to_dict(), {TunedModule.TYPE_KEY: backend_class.__name__})],
        TunedModule.CHECK_GRAPH_KEY: True,
        TunedModule.FORWARD_SIGNATURE_KEY: signature.to_dict(),
    }

    TunedModule.from_dict(module, state)

    assert events == (["restore"] if is_any_jit else ["cleanup", "restore"])
