# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dynamic batch and spatial shape constraints across backends."""

from functools import partial
from unittest.mock import patch

import pytest
import torch
from packaging.version import Version
from torch import nn
from torch._dynamo.exc import BackendCompilerFailed

import aitune.torch as ait
from aitune.exceptions import AITuneUserInputError
from aitune.torch.backend.torch_inductor_aot_backend import TorchInductorAotBackend
from aitune.torch.dynamic_shapes import DynamicShapes
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState, PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.libs.exporting import torch_exporter
from aitune.torch.module.recording_module import RecordingModule
from aitune.torch.module.tuned_module import TunedModule
from tests.functional_ci.backends import (
    BACKENDS,
    TORCH_TENSORRT_2_11,
    TORCH_TENSORRT_SYMINT_REASON,
    TORCH_TENSORRT_SYMINT_XFAIL,
    TORCH_TENSORRT_VERSION,
    BackendCase,
    with_backends,
)
from tests.functional_ci.known_failures import (
    TORCH_TENSORRT_SYMINT_REMOVAL_FALLBACK_XFAIL,
    TORCH_TENSORRT_SYMINT_REMOVAL_XFAIL,
    TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL,
    TORCH_TENSORRT_UNBOUNDED_RANGE_XFAIL,
)
from tests.functional_ci.lifecycle import TENSORRT_FP32, assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import IN_FEATURES, make_image_model, make_input, make_mlp, seeded
from tests.functional_ci.test_jit import JitMLP
from tests.toy_models.export_models import CodesModel

TORCH_2_8_TO_2_10 = Version(torch.__version__).release[:2] in ((2, 8), (2, 9), (2, 10))


class IndexedSequenceCache(nn.Module):
    """Update one position of a caller-owned sequence cache and return a non-aliasing output."""

    def __init__(self, device: torch.device, seed: int = 0):
        super().__init__()
        self.register_buffer("scale", torch.tensor(float(seed + 1), device=device))

    def forward(self, x, state):
        projected = x * self.scale
        index = torch.tensor([0], device=x.device)
        state["cache"].index_copy_(1, index, projected[:, :1])
        return {"value": projected + state["cache"]}


class QueryMemoryModel(nn.Module):
    """Attend over memory whose length varies independently of the query length."""

    def __init__(self, device: torch.device, seed: int = 0):
        super().__init__()
        self.register_buffer("scale", torch.tensor(float(seed + 1), device=device))

    def forward(self, query, memory):
        scores = query @ memory.transpose(-1, -2) / 2
        return scores.softmax(dim=-1) @ memory * self.scale


def sequence_cache_pipeline(model, value):
    return model(value, {"cache": torch.full_like(value, 0.25)})


def check_sequence_mutations(model, case, device, backend_type):
    selected_backend(model, backend_type)
    reference = IndexedSequenceCache(device)
    with torch.no_grad():
        for batch_size, length in ((1, 2), (2, 4), (2, 5), (1, 6)):
            value = torch.arange(batch_size * length * 4, device=device).reshape(batch_size, length, 4).float() / 8
            state = {"cache": torch.full_like(value, 0.25)}
            expected_state = {"cache": state["cache"].clone()}
            for offset in (1.0, 3.0):
                expected = reference(value + offset, expected_state)
                actual = model(value + offset, state)
                assert actual["value"].shape == value.shape
                case.tolerance.assert_close(actual, expected)
                case.tolerance.assert_close(state["cache"], expected_state["cache"])
                case.tolerance.assert_close(state["cache"][:, 1:], torch.full_like(value[:, 1:], 0.25))


def query_memory_pipeline(model, value):
    return model(value, value.flip(1))


def check_query_memory_shapes(model, case, device, backend_type, inputs):
    selected_backend(model, backend_type)
    reference = QueryMemoryModel(device)
    with torch.no_grad():
        for query, memory in inputs:
            actual = model(query, memory)
            assert actual.shape == query.shape
            case.tolerance.assert_close(actual, reference(query, memory))


@pytest.mark.matrix("aot_tuning.models.static-shapes/inductor-aot", "modes.aot-save-load/inductor-aot")
def test_inductor_aot_checks_static_code_shape_after_tune_and_load(device, tmp_path):
    """Reject a shorter sequence before native execution, including after reload.

    Args:
        device: CUDA device used for tuning and inference.
        tmp_path: Temporary directory for the saved AITune checkpoint.
    """
    codes = torch.arange(16 * 55, device=device).reshape(1, 16, 55)
    reference = CodesModel().to(device)
    tuned = ait.Module(CodesModel().to(device), "codes", strategy=pinned_strategy(TorchInductorAotBackend()))
    ait.tune(tuned, [codes[0]], batch_sizes=[1], device=device)

    def check_inputs(module):
        """Check eager parity for 55 frames and rejection for 49 frames.

        Args:
            module: Tuned or reloaded module that wraps the compiled runner.
        """
        backend = selected_backend(module, TorchInductorAotBackend)
        torch.testing.assert_close(module(codes + 7), reference(codes + 7), rtol=0, atol=0)
        # Keep incompatible inputs out of native code even if the guard regresses.
        with patch.object(backend, "_runner") as runner:
            with pytest.raises(AITuneUserInputError, match="exported graph requires"):
                module(codes[:, :, :49].contiguous())
            runner.assert_not_called()

    check_inputs(tuned)
    checkpoint = tmp_path / "codes.ait"
    ait.save(tuned, checkpoint)
    tuned.deactivate()
    check_inputs(ait.load(CodesModel().to(device), checkpoint))


@pytest.mark.matrix("aot_tuning.models.dynamic-batch-recorded")
@with_backends(
    "base",
    marks={
        "torch-tensorrt-jit": (
            pytest.mark.xfail(
                TORCH_TENSORRT_2_11,
                reason=TORCH_TENSORRT_SYMINT_REASON,
                raises=pytest.RaisesExc(AssertionError, match=r"^expected one selected backend, found 0\b"),
                strict=True,
            ),
            TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL,
        ),
    },
)
def test_recorded_batch_range(case: BackendCase, device: torch.device):
    """Batch bounds come from recorded batch sizes; seen and unseen in-range batch sizes match eager."""
    backend = case.factory()
    tuned = ait.Module(make_mlp(device), "mlp", strategy=pinned_strategy(backend))
    ait.tune(tuned, list(make_input(device, batch_size=8).unbind(0)), batch_sizes=[1, 4], device=device)

    (graph_spec,) = tuned.graph_specs
    assert graph_spec.batch_size_range() == (1, 4)
    selected_backend(tuned, type(backend))
    assert_matches_eager(tuned, make_mlp(device), device, case.tolerance, batch_sizes=(1, 2, 3, 4))


@pytest.mark.matrix("jit_tuning.models.dynamic-batch-recorded")
@with_backends("base", marks={"torch-tensorrt-jit": TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL})
def test_recorded_batch_range_jit(case: BackendCase, device: torch.device):
    """Infer batch bounds from live traffic and serve unseen in-range batch sizes."""
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 3
    jit_config.strategy = pinned_strategy(backend)
    reference = make_mlp(device)
    with prepare_for_jit_tuning():
        model = JitMLP(make_mlp(device))

    with torch.no_grad():
        model(make_input(device, batch_size=1))
        model(make_input(device, batch_size=4))
        (head,) = PatchedModule.heads
        assert isinstance(head._wrapper, RecordingModule)
        (graph_spec,) = head._wrapper.graph_specs
        (tensor_spec,) = graph_spec.input_spec.tensor_specs
        assert tensor_spec.min_shape == [1, IN_FEATURES]
        assert tensor_spec.max_shape == [4, IN_FEATURES]
        model(make_input(device, batch_size=1))
    assert head._state == ModuleState.TUNED
    assert isinstance(head._wrapper, TunedModule)
    (selected,) = head._wrapper.backends.values()
    assert type(selected) is type(backend)
    assert_matches_eager(model, reference, device, case.tolerance, batch_sizes=(1, 2, 3, 4))


@pytest.mark.matrix("aot_tuning.models.dynamic-batch-user")
@with_backends(
    "base", marks={"torch-tensorrt-jit": (TORCH_TENSORRT_SYMINT_XFAIL, TORCH_TENSORRT_UNBOUNDED_RANGE_XFAIL)}
)
def test_explicit_batch_dim(case: BackendCase, device: torch.device):
    """A user `BatchDim` makes the batch dimension dynamic beyond the single recorded batch size."""
    backend = case.factory()
    dynamic_shapes: DynamicShapes = {"input": (ait.BatchDim("batch", min=1, max=8, opt=4), IN_FEATURES)}
    tuned = ait.Module(make_mlp(device), "mlp", strategy=pinned_strategy(backend), dynamic_shapes=dynamic_shapes)
    ait.tune(tuned, list(make_input(device, batch_size=2).unbind(0)), batch_sizes=[2], device=device)

    (graph_spec,) = tuned.graph_specs
    assert graph_spec.dynamic_shapes == dynamic_shapes
    selected_backend(tuned, type(backend))
    assert_matches_eager(tuned, make_mlp(device), device, case.tolerance, batch_sizes=(1, 5, 8))


@pytest.mark.matrix("aot_tuning.models.dynamic-non-batch")
@with_backends(
    "base",
    marks={
        # AITune's `_activate` reloads the artifact via `torch_tensorrt.load`, which wraps the loader assertion in ValueError.
        "torch-tensorrt-aot": pytest.mark.xfail(
            TORCH_2_8_TO_2_10,
            reason="PyTorch 2.8–2.10's exported-program loader rejects symbolic 4D image strides (aitune#118)",
            raises=ValueError,
            strict=True,
        ),
        "torch-tensorrt-jit": (TORCH_TENSORRT_SYMINT_XFAIL, TORCH_TENSORRT_SYMINT_REMOVAL_XFAIL),
    },
)
def test_explicit_spatial_dims(case: BackendCase, device: torch.device, tmp_path):
    """Tune from one 24x24 sample with a user `BatchDim` and spatial `DynamicDim`, then run other batch and image sizes.

    The tuned module and the module reloaded from its checkpoint both match eager at sizes that were not recorded.
    """
    backend = case.factory()
    spatial = ait.DynamicDim("spatial", min=16, opt=24, max=32)
    dynamic_shapes: DynamicShapes = {"input": (ait.BatchDim("batch", min=1, opt=2, max=2), 3, spatial, spatial)}
    tuned = ait.Module(
        make_image_model(device), "image", strategy=pinned_strategy(backend), dynamic_shapes=dynamic_shapes
    )
    generator = torch.Generator(device=device).manual_seed(1)
    samples = list(torch.randn(1, 3, 24, 24, device=device, generator=generator).unbind(0))
    ait.tune(tuned, samples, batch_sizes=[1], device=device, ignore_failing_modules=False)

    (graph_spec,) = tuned.graph_specs
    assert graph_spec.dynamic_shapes == dynamic_shapes
    selected_backend(tuned, type(backend))
    reference = make_image_model(device)
    values = [
        torch.randn(batch_size, 3, size, size, device=device, generator=generator)
        for batch_size, size in ((1, 16), (2, 24), (2, 32), (1, 23))
    ]
    with torch.no_grad():
        for value in values:
            case.tolerance.assert_close(tuned(value), reference(value))

    ait.save(tuned, tmp_path / "model.ait")
    tuned.deactivate()
    # Other weights than the tuned model, so outputs match only if `ait.load` restores the checkpoint weights.
    restored = ait.load(make_image_model(device, seed=1), tmp_path / "model.ait")
    assert isinstance(restored, ait.Module)
    selected_backend(restored, type(backend))
    with torch.no_grad():
        for value in values:
            case.tolerance.assert_close(restored(value), reference(value))


@pytest.mark.matrix("jit_tuning.models.dynamic-non-batch")
@with_backends(
    "base",
    marks={
        "torch-tensorrt-aot": pytest.mark.xfail(
            TORCH_2_8_TO_2_10,
            reason="PyTorch 2.8–2.10's exported-program loader rejects symbolic 4D image strides (aitune#118)",
            raises=AssertionError,
            strict=True,
        ),
        "torch-tensorrt-jit": TORCH_TENSORRT_SYMINT_REMOVAL_FALLBACK_XFAIL,
    },
)
def test_explicit_spatial_dims_jit(case: BackendCase, device: torch.device):
    """Infer spatial and batch bounds from traffic and serve an unrecorded image size."""
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 3
    jit_config.strategy = pinned_strategy(backend)
    reference = make_image_model(device)
    with prepare_for_jit_tuning():
        model = JitMLP(make_image_model(device))

    generator = torch.Generator(device=device).manual_seed(1)
    with torch.no_grad():
        model(torch.randn(1, 3, 16, 16, device=device, generator=generator))
        model(torch.randn(4, 3, 32, 32, device=device, generator=generator))
        (head,) = PatchedModule.heads
        assert isinstance(head._wrapper, RecordingModule)
        (graph_spec,) = head._wrapper.graph_specs
        (tensor_spec,) = graph_spec.input_spec.tensor_specs
        assert tensor_spec.has_dynamic_axis()
        assert tensor_spec.min_shape == [1, 3, 16, 16]
        assert tensor_spec.max_shape == [4, 3, 32, 32]
        model(torch.randn(1, 3, 16, 16, device=device, generator=generator))
    assert head._state == ModuleState.TUNED
    assert isinstance(head._wrapper, TunedModule)
    (selected,) = head._wrapper.backends.values()
    assert type(selected) is type(backend)
    value = torch.randn(4, 3, 23, 23, device=device, generator=generator)
    assert_matches_eager(
        lambda x: model(value[: x.shape[0]]),
        lambda x: reference(value[: x.shape[0]]),
        device,
        case.tolerance,
        batch_sizes=(2, 3),
    )


@pytest.mark.matrix("aot_tuning.models.dynamic-non-batch/torch-tensorrt-aot")
def test_spatial_dims_export_retry(device: torch.device):
    """Torch-TensorRT AOT exports again with bounded dynamic hints if strict export rejects the user's spatial dims.

    `PixelUnshuffle(2)` needs even H and W, but the `DynamicDim` allows odd sizes, so strict export fails once.
    """
    with seeded(device, 0):
        model = nn.Sequential(
            nn.Unflatten(1, (1, -1)),
            nn.PixelUnshuffle(2),
            nn.Conv2d(4, 4, kernel_size=3, padding=1),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(1),
        )
        model = model.to(device).eval()
        values = [torch.randn(1, size, size, device=device) for size in (16, 24, 32, 22)]
    with torch.no_grad():
        expected = [model(value) for value in values]

    backend = BACKENDS["torch-tensorrt-aot"].factory()
    spatial = ait.DynamicDim("spatial", min=16, opt=24, max=32)
    tuned = ait.Module(
        model,
        "even-spatial",
        strategy=pinned_strategy(backend),
        dynamic_shapes={"input": (1, spatial, spatial)},
    )
    with patch.object(torch_exporter, "_as_dynamic_hints", wraps=torch_exporter._as_dynamic_hints) as retry:
        ait.tune(tuned, list(values[1].unbind(0)), batch_sizes=[1], device=device)
    retry.assert_called_once()
    selected_backend(tuned, type(backend))
    with torch.no_grad():
        for value, output in zip(values, expected, strict=True):
            TENSORRT_FP32.assert_close(tuned(value), output)


@pytest.mark.matrix("aot_tuning.models.dynamic-non-batch", "aot_tuning.models.mutable-inputs")
@with_backends(
    "base",
    marks={
        "torch-tensorrt-jit": pytest.mark.xfail(
            reason=(
                "Torch-TensorRT JIT index_put conversion fails broadcasting after index_copy_ (aitune#190); "
                "input writes can also be dropped (pytorch/TensorRT#4894)"
            ),
            raises=(AssertionError, BackendCompilerFailed),
            strict=True,
        ),
    },
)
def test_dynamic_sequence_mutation_lifecycle(case: BackendCase, device: torch.device, tmp_path):
    """Indexed cache writes preserve dynamic output shapes and untouched positions through save/load."""
    backend = case.factory()
    batch = ait.BatchDim("batch", min=1, opt=2, max=2)
    sequence = ait.DynamicDim("sequence", min=2, opt=4, max=6)
    shape = (batch, sequence, 4)
    tuned = ait.Module(
        IndexedSequenceCache(device),
        "sequence-cache",
        strategy=pinned_strategy(backend),
        dynamic_shapes={"x": shape, ("state", "cache"): shape},
    )

    ait.tune(
        partial(sequence_cache_pipeline, tuned),
        list(torch.ones(4, 4, 4, device=device).unbind(0)),
        batch_sizes=[2],
        device=device,
        ignore_failing_modules=False,
    )

    check_sequence_mutations(tuned, case, device, type(backend))
    checkpoint = tmp_path / "sequence-cache.ait"
    ait.save(tuned, checkpoint)
    tuned.deactivate()
    restored = ait.load(IndexedSequenceCache(device, seed=1), checkpoint)
    assert isinstance(restored, ait.Module)
    check_sequence_mutations(restored, case, device, type(backend))


@pytest.mark.matrix("aot_tuning.models.dynamic-non-batch")
@with_backends(
    "base",
    marks={
        "torch-tensorrt-jit": pytest.mark.xfail(
            TORCH_TENSORRT_VERSION is not None and Version("2.13") <= TORCH_TENSORRT_VERSION < Version("2.14"),
            reason="Torch-TensorRT Python runtime releases shape inputs before infer_shapes (pytorch/TensorRT#4995)",
            raises=RuntimeError,
            strict=True,
        ),
    },
)
def test_independent_sequence_lengths_lifecycle(case: BackendCase, device: torch.device, tmp_path):
    """Equal sequence bounds do not force query and memory lengths to match after compilation or reload."""
    backend = case.factory()
    batch = ait.BatchDim("batch", min=1, opt=2, max=2)
    tuned = ait.Module(
        QueryMemoryModel(device),
        "query-memory",
        strategy=pinned_strategy(backend),
        dynamic_shapes={
            "query": (batch, ait.DynamicDim("query_length", min=2, opt=4, max=6), 4),
            "memory": (batch, ait.DynamicDim("memory_length", min=2, opt=4, max=6), 4),
        },
    )

    generator = torch.Generator(device=device).manual_seed(7)
    samples = torch.randn(4, 4, 4, device=device, generator=generator)
    ait.tune(
        partial(query_memory_pipeline, tuned),
        list(samples.unbind(0)),
        batch_sizes=[2],
        device=device,
        ignore_failing_modules=False,
    )
    inputs = [
        (
            torch.randn(batch_size, query_length, 4, device=device, generator=generator),
            torch.randn(batch_size, memory_length, 4, device=device, generator=generator),
        )
        for batch_size, query_length, memory_length in ((1, 2, 6), (2, 6, 2), (2, 3, 5), (1, 4, 4))
    ]

    check_query_memory_shapes(tuned, case, device, type(backend), inputs)
    checkpoint = tmp_path / "query-memory.ait"
    ait.save(tuned, checkpoint)
    tuned.deactivate()
    restored = ait.load(QueryMemoryModel(device, seed=1), checkpoint)
    assert isinstance(restored, ait.Module)
    check_query_memory_shapes(restored, case, device, type(backend), inputs)
