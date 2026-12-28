# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Functional coverage for one module called with several input signatures."""

from collections.abc import Generator
from contextlib import contextmanager

import pytest
import torch
from torch import nn

import aitune.torch as ait
from aitune.torch.backend import Backend, TensorRTBackend, TorchTensorRTJitBackend
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState, PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module.wrapper_module import ModuleState as AOTModuleState
from tests.functional_ci.backends import BackendCase, tensorrt_backend, with_backends
from tests.functional_ci.known_failures import TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL
from tests.functional_ci.lifecycle import TENSORRT_FP32, assert_matches_eager, pinned_strategy
from tests.functional_ci.models import make_input, make_mlp


class SingleGraphsMLP(nn.Module):
    """Accept flat or sequence inputs, with an optional residual."""

    def __init__(self, device: torch.device, seed: int = 0):
        super().__init__()
        self.mlp = make_mlp(device, seed)

    def forward(self, x: torch.Tensor, residual: torch.Tensor | None = None) -> torch.Tensor:
        return self.mlp(x if residual is None else x + residual)


def _split_input_for_multiple_graphs(x: torch.Tensor) -> tuple[tuple[torch.Tensor, ...], ...]:
    """Return three signatures: flat `(B, F)`, sequence `(B, 3, F)`, and `(x, residual)`."""
    return (x,), (x.unsqueeze(1).repeat(1, 3, 1),), (x, x * 0.5)


class MultipleGraphsMLP(nn.Module):
    """Call the same child with all three signatures on every parent forward."""

    def __init__(self, device: torch.device, seed: int = 0):
        super().__init__()
        self.encoder: nn.Module | ait.Module = SingleGraphsMLP(device, seed)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return tuple(self.encoder(*args) for args in _split_input_for_multiple_graphs(x))


def _assert_backends(module: TunedModule, backend: Backend) -> None:
    """Each of the three graphs has its own copy of the pinned backend."""
    backends = list(module.backends.values())
    assert [type(selected) for selected in backends] == [type(backend)] * 3
    assert len({id(selected) for selected in backends}) == 3
    assert all(selected is not backend for selected in backends)


def _record_active_runners_before_build(backend: Backend, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    backend_type = type(backend)
    build = backend_type.build
    runners: list[Backend] = []
    active_counts: list[int] = []

    def build_graph(self, *args, **kwargs):
        active_counts.append(sum(runner.is_active for runner in runners))
        runner = build(self, *args, **kwargs)
        runners.append(runner)
        return runner

    monkeypatch.setattr(backend_type, "build", build_graph)
    return active_counts


@pytest.mark.matrix("aot_tuning.models.multiple-graphs/tensorrt")
def test_tensorrt_shared_memory_replay(device: torch.device):
    """Alternate three static graphs and check outputs across replays."""
    model = MultipleGraphsMLP(device)
    reference = MultipleGraphsMLP(device)
    backend = tensorrt_backend(use_cuda_graphs=True)
    assert isinstance(model.encoder, nn.Module)
    model.encoder = ait.Module(model.encoder, "encoder", strategy=pinned_strategy(backend))
    value = make_input(device)
    ait.tune(model, list(value.unbind()), batch_sizes=[value.shape[0]], device=device)
    tuned = model.encoder.module
    assert isinstance(tuned, TunedModule)
    _assert_backends(tuned, backend)
    runners = [runner for runner in tuned.backends.values() if isinstance(runner, TensorRTBackend)]
    assert len(runners) == 3
    assert runners[0]._activation_memory is not None
    assert all(runner._activation_memory is runners[0]._activation_memory for runner in runners)
    assert_matches_eager(model, reference, device, TENSORRT_FP32, batch_sizes=(value.shape[0],), seeds=(6, 7, 8))
    assert all(runner._cuda_graphs.profiles for runner in runners)


@pytest.mark.matrix("aot_tuning.models.multiple-graphs")
@with_backends("base")
def test_multiple_graphs_aot_tunning(case: BackendCase, device: torch.device, tmp_path, monkeypatch):
    """AOT tuning makes one graph per signature of the shared child; all graphs survive save and load."""
    backend = case.factory()
    reference = MultipleGraphsMLP(device)
    model = MultipleGraphsMLP(device)
    assert isinstance(model.encoder, nn.Module)
    model.encoder = ait.Module(model.encoder, "encoder", strategy=pinned_strategy(backend))
    value = make_input(device)
    active_counts = _record_active_runners_before_build(backend, monkeypatch)
    ait.tune(model, list(value.unbind(0)), batch_sizes=[value.shape[0]], device=device)

    assert active_counts == [0, 0, 0]
    assert len(model.encoder.graph_specs) == 3
    assert isinstance(model.encoder.module, TunedModule)
    _assert_backends(model.encoder.module, backend)
    assert_matches_eager(model, reference, device, case.tolerance, batch_sizes=(2,))

    for seed in (6, 7):
        model.encoder.deactivate()
        assert all(not runner.is_active for runner in model.encoder.module.backends.values())
        model.encoder.activate()
        assert all(runner.is_active for runner in model.encoder.module.backends.values())
        assert_matches_eager(model, reference, device, case.tolerance, seeds=(seed,))

    checkpoint = tmp_path / "multiple_graphs.ait"
    ait.save(model, checkpoint)
    model.encoder.deactivate()
    restored = ait.load(MultipleGraphsMLP(device, seed=1), checkpoint)
    assert isinstance(restored, MultipleGraphsMLP)
    assert isinstance(restored.encoder, ait.Module)
    assert isinstance(restored.encoder.module, TunedModule)
    _assert_backends(restored.encoder.module, backend)
    assert_matches_eager(restored, reference, device, case.tolerance, batch_sizes=(2,))


@contextmanager
def _fail_second_graph(backend: Backend, phase: str, monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Fail one graph and check runner lifetimes outside AITune's fallback handler.

    Args:
        backend: Pinned backend whose graph instances are built by the strategy.
        phase: Fail during the second build or while reloading the second runner.
        monkeypatch: Replace lifecycle calls only for this backend type.

    Yields:
        Control to the tuning workflow with failure injection active.
    """
    backend_type = type(backend)
    build = backend_type.build
    activate = backend_type.activate
    built: list[Backend] = []
    active_before_build = []
    active_at_failure = []

    def build_graph(self, *args, **kwargs):
        active_before_build.append(sum(runner.is_active for runner in built))
        if phase == "build" and len(built) == 1:
            raise torch.OutOfMemoryError("second graph build")
        runner = build(self, *args, **kwargs)
        built.append(runner)
        return runner

    def activate_graph(self, *, context=None):
        if phase == "reactivate" and len(built) == 3 and self is built[1]:
            active_at_failure.extend(runner.is_active for runner in built)
            raise torch.OutOfMemoryError("second graph reload")
        activate(self, context=context)

    monkeypatch.setattr(backend_type, "build", build_graph)
    monkeypatch.setattr(backend_type, "activate", activate_graph)
    yield

    # A different backend failure must not pass just because eager inference works.
    assert active_before_build == ([0, 0] if phase == "build" else [0, 0, 0])
    if phase == "reactivate":
        assert active_at_failure == [True, False, True]
    assert all(not runner.is_active for runner in built)


@pytest.mark.matrix("aot_tuning.models.multiple-graphs")
@pytest.mark.parametrize("phase", ["build", "reactivate"])
@with_backends("base")
def test_multiple_graphs_aot_fallback(case: BackendCase, phase: str, device: torch.device, monkeypatch):
    """Restore the original module when a later graph cannot build or reload.

    Args:
        case: Backend and numerical tolerance from the base matrix.
        phase: Lifecycle operation that fails.
        device: CUDA device for the model and samples.
        monkeypatch: Inject a failure into the pinned backend.
    """
    backend = case.factory()
    model = MultipleGraphsMLP(device)
    assert isinstance(model.encoder, nn.Module)
    model.encoder = ait.Module(model.encoder, "encoder", strategy=pinned_strategy(backend))
    value = make_input(device)
    with _fail_second_graph(backend, phase, monkeypatch):
        ait.tune(model, list(value.unbind()), batch_sizes=[value.shape[0]], device=device, ignore_failing_modules=True)

    assert model.encoder.state == AOTModuleState.PASSTHROUGH
    assert all(parameter.device == device for parameter in model.parameters())
    assert_matches_eager(model, MultipleGraphsMLP(device), device, case.tolerance, seeds=(7,))


@pytest.mark.matrix("jit_tuning.models.multiple-graphs")
@pytest.mark.parametrize("phase", ["build", "reactivate"])
@with_backends("base")
@torch.no_grad()
def test_multiple_graphs_jit_fallback(case: BackendCase, phase: str, device: torch.device, monkeypatch):
    """Restore eager inference for every signature after a JIT tuning failure.

    Args:
        case: Backend and numerical tolerance from the base matrix.
        phase: Lifecycle operation that fails.
        device: CUDA device for the model and samples.
        monkeypatch: Inject a failure into the pinned backend.
    """
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 3
    jit_config.batch_axis_required = False
    jit_config.strategy = pinned_strategy(backend)
    reference = SingleGraphsMLP(device)
    with prepare_for_jit_tuning():
        model = SingleGraphsMLP(device)

    with _fail_second_graph(backend, phase, monkeypatch):
        for args in _split_input_for_multiple_graphs(make_input(device)):
            model(*args)

    (head,) = PatchedModule.heads
    assert head._state == ModuleState.EAGER
    assert all(parameter.device == device for parameter in model.parameters())
    assert_matches_eager(
        lambda value: tuple(model(*args) for args in reversed(_split_input_for_multiple_graphs(value))),
        lambda value: tuple(reference(*args) for args in reversed(_split_input_for_multiple_graphs(value))),
        device,
        case.tolerance,
        seeds=(7,),
    )


@pytest.mark.matrix("jit_tuning.models.multiple-graphs")
@with_backends("base", marks={"torch-tensorrt-jit": TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL})
def test_multiple_graphs_jit_tunning(case: BackendCase, device: torch.device, monkeypatch):
    """JIT tuning records every signature, then tunes one graph per signature."""
    backend = case.factory()
    if isinstance(backend, TorchTensorRTJitBackend):
        from torch_tensorrt.dynamo import CompilationSettings

        # Raise instead of silently running the graph in PyTorch when TensorRT cannot build it.
        compile_config = backend._config.compile_config
        assert isinstance(compile_config, CompilationSettings)
        compile_config.pass_through_build_failures = True
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 6
    jit_config.strategy = pinned_strategy(backend)
    reference = SingleGraphsMLP(device)
    # Patch the child directly: a patched parent would be the head, with only one signature.
    with prepare_for_jit_tuning():
        model = SingleGraphsMLP(device)

    active_counts = _record_active_runners_before_build(backend, monkeypatch)
    with torch.no_grad():
        for batch_size in (1, 4):
            for args in _split_input_for_multiple_graphs(make_input(device, batch_size=batch_size)):
                model(*args)

    assert active_counts == [0, 0, 0]
    (head,) = PatchedModule.heads
    assert head._name.split(" ")[0] == "SingleGraphsMLP"
    assert head._state == ModuleState.TUNED
    assert isinstance(head._wrapper, TunedModule)
    _assert_backends(head._wrapper, backend)
    assert_matches_eager(
        lambda value: tuple(model(*args) for args in _split_input_for_multiple_graphs(value)),
        lambda value: tuple(reference(*args) for args in _split_input_for_multiple_graphs(value)),
        device,
        case.tolerance,
        batch_sizes=(1, 4),
        seeds=(7,),
    )
