# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune models whose related tensor inputs live in nested frozen dataclasses."""

from dataclasses import dataclass
from functools import partial

import pytest
import torch
from torch import nn
from torch._dynamo.exc import BackendCompilerFailed

import aitune.torch as ait
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState, PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.task.correctness import CorrectnessDynamicShapeError
from aitune.torch.task.profiling import AllSamplesProfilingStopStrategy, NumStepsMeasuringStopStrategy, ProfilingConfig
from aitune.torch.tune_strategy.performance_validation import PerformanceValidationMode
from tests.functional_ci.backends import (
    TORCH_TENSORRT_2_11,
    TORCH_TENSORRT_SYMINT_ERROR,
    TORCH_TENSORRT_SYMINT_REASON,
    BackendCase,
    with_backends,
)
from tests.functional_ci.known_failures import (
    TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL,
    TORCH_TENSORRT_UNBOUNDED_RANGE_XFAIL,
)
from tests.functional_ci.lifecycle import assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import make_input, make_mlp


@dataclass(frozen=True)
class Modality:
    latent: torch.Tensor
    timesteps: torch.Tensor
    enabled: bool = True

    def __post_init__(self):
        assert self.latent.shape[:2] == self.timesteps.shape


@dataclass(frozen=True)
class VideoRequest:
    modalities: tuple[Modality, ...]
    label: str = "video"


class FrozenDataclassModel(nn.Module):
    def __init__(self, device: torch.device):
        super().__init__()
        self.mlp = make_mlp(device)

    def forward(self, requests: tuple[VideoRequest, ...]):
        (request,) = requests
        (modality,) = request.modalities
        hidden = modality.latent + modality.timesteps.unsqueeze(-1)
        scale = 2.0 if modality.enabled and request.label == "video" else 1.0
        return self.mlp(hidden) * scale


def frozen_dataclass_pipeline(model, value):
    latent = torch.stack((value, value.flip(-1)), dim=1)
    modality = Modality(latent, latent.mean(-1))
    return model((VideoRequest((modality,)),))


@pytest.mark.matrix("aot_tuning.models.frozen-dataclass-inputs")
@with_backends(
    "base",
    marks={
        "torch-tensorrt-jit": (
            pytest.mark.xfail(
                TORCH_TENSORRT_2_11,
                reason=TORCH_TENSORRT_SYMINT_REASON,
                raises=pytest.RaisesExc(
                    (BackendCompilerFailed, CorrectnessDynamicShapeError), match=TORCH_TENSORRT_SYMINT_ERROR
                ),
                strict=True,
            ),
            TORCH_TENSORRT_UNBOUNDED_RANGE_XFAIL,
        )
    },
)
def test_frozen_dataclass_inputs(case: BackendCase, device: torch.device):
    backend = case.factory()
    strategy = pinned_strategy(backend)
    strategy.enable_performance_validation(PerformanceValidationMode.DIAGNOSTIC)
    strategy.profiling_config = ProfilingConfig(
        batch_sizes=[4],
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=2, warmup_samples=1),
        profiling_stop_strategy=AllSamplesProfilingStopStrategy(),
    )
    tuned = ait.Module(FrozenDataclassModel(device).eval(), "frozen-dataclass", strategy=strategy)
    reference = FrozenDataclassModel(device).eval()

    ait.tune(
        partial(frozen_dataclass_pipeline, tuned),
        list(make_input(device, batch_size=4).unbind(0)),
        batch_sizes=[1, 4],
        max_num_batches_per_batch_size=1,
        device=device,
        ignore_failing_modules=False,
    )

    (graph_spec,) = tuned.graph_specs
    assert graph_spec.batch_size_range() == (1, 4)
    assert selected_backend(tuned, type(backend)).key() == backend.key()
    # Profiling constructs batch four from the first recorded batch-one sample; failures must not be swallowed.
    assert strategy.perf_validation_results
    assert_matches_eager(
        partial(frozen_dataclass_pipeline, tuned),
        partial(frozen_dataclass_pipeline, reference),
        device,
        case.tolerance,
        batch_sizes=(1, 3, 4),
        seeds=(5, 7),
    )


@pytest.mark.matrix("jit_tuning.models.frozen-dataclass-inputs")
@with_backends("base", marks={"torch-tensorrt-jit": TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL})
def test_frozen_dataclass_inputs_jit(case: BackendCase, device: torch.device):
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 2
    jit_config.strategy = pinned_strategy(backend)
    reference = FrozenDataclassModel(device).eval()
    with prepare_for_jit_tuning():
        model = FrozenDataclassModel(device).eval()

    with torch.no_grad():
        frozen_dataclass_pipeline(model, make_input(device, batch_size=1))
        frozen_dataclass_pipeline(model, make_input(device, batch_size=4))

    (head,) = PatchedModule.heads
    assert head._state == ModuleState.TUNED
    assert isinstance(head._wrapper, TunedModule)
    (selected,) = head._wrapper.backends.values()
    assert type(selected) is type(backend)
    assert selected.key() == backend.key()
    (input_spec,) = head._wrapper.backends
    assert [(spec.min_shape[0], spec.max_shape[0]) for spec in input_spec.tensor_specs] == [(1, 4), (1, 4)]
    assert_matches_eager(
        partial(frozen_dataclass_pipeline, model),
        partial(frozen_dataclass_pipeline, reference),
        device,
        case.tolerance,
        batch_sizes=(1, 3, 4),
        seeds=(5, 7),
    )
