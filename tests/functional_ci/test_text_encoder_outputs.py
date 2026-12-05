# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text encoder outputs retain named and positional access when consumed by a pipeline."""

from functools import partial
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.clip.modeling_clip import CLIPTextModelOutput

import aitune.torch as ait
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState, PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module.tuned_module import TunedModule
from tests.functional_ci.backends import BackendCase, with_backends
from tests.functional_ci.lifecycle import assert_matches_eager, pinned_strategy, selected_backend
from tests.functional_ci.models import make_input, make_mlp


class ToyTextEncoder(nn.Module):
    def __init__(self, device: torch.device, with_projection: bool, seed: int = 0):
        super().__init__()
        self.projection = make_mlp(device, seed)
        self.with_projection = with_projection

    def forward(
        self, value: torch.Tensor, output_hidden_states: bool = False
    ) -> BaseModelOutputWithPooling | CLIPTextModelOutput:
        hidden = self.projection(value).unsqueeze(1)
        pooled = hidden.mean(dim=1)
        hidden_states = (hidden * 0.5, hidden) if output_hidden_states else None
        # Use the real output classes: plain dicts do not implement CLIP's positional access.
        if self.with_projection:
            return CLIPTextModelOutput(text_embeds=pooled, last_hidden_state=hidden, hidden_states=hidden_states)
        return BaseModelOutputWithPooling(last_hidden_state=hidden, pooler_output=pooled, hidden_states=hidden_states)


@pytest.mark.matrix("aot_tuning.models.text-encoder-outputs", "modes.aot-save-load")
@pytest.mark.parametrize("with_projection", [False, True], ids=["hidden-first", "pooled-first"])
@with_backends("base")
def test_text_encoder_outputs_aot(case: BackendCase, with_projection: bool, device: torch.device, tmp_path: Path):
    backend = case.factory()
    reference = ToyTextEncoder(device, with_projection).eval()
    tuned = ait.Module(
        ToyTextEncoder(device, with_projection).eval(), "text-encoder", strategy=pinned_strategy(backend)
    )
    ait.tune(
        partial(_encode_prompt, tuned),
        list(make_input(device, batch_size=4).unbind(0)),
        batch_sizes=[1, 4],
        device=device,
        ignore_failing_modules=False,
    )
    assert selected_backend(tuned, type(backend)).key() == backend.key()
    assert_matches_eager(
        partial(_encode_prompt, tuned),
        partial(_encode_prompt, reference),
        device,
        case.tolerance,
        batch_sizes=(1, 3, 4),
        seeds=(5, 7),
    )

    checkpoint = tmp_path / "text-encoder.ait"
    ait.save(tuned, checkpoint)
    tuned.deactivate()
    restored = ait.load(ToyTextEncoder(device, with_projection, seed=1).eval(), checkpoint)
    assert isinstance(restored, ait.Module)
    assert selected_backend(restored, type(backend)).key() == backend.key()
    assert_matches_eager(
        partial(_encode_prompt, restored),
        partial(_encode_prompt, reference),
        device,
        case.tolerance,
        batch_sizes=(1, 3, 4),
        seeds=(5, 7),
    )


@pytest.mark.matrix("jit_tuning.models.text-encoder-outputs")
@pytest.mark.parametrize("with_projection", [False, True], ids=["hidden-first", "pooled-first"])
@with_backends("base")
def test_text_encoder_outputs_jit(case: BackendCase, with_projection: bool, device: torch.device):
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = 2
    jit_config.strategy = pinned_strategy(backend)
    reference = ToyTextEncoder(device, with_projection).eval()
    with prepare_for_jit_tuning():
        model = ToyTextEncoder(device, with_projection).eval()

    with torch.no_grad():
        _encode_prompt(model, make_input(device, batch_size=1))
        _encode_prompt(model, make_input(device, batch_size=4))

    (head,) = PatchedModule.heads
    assert head._state == ModuleState.TUNED
    assert isinstance(head._wrapper, TunedModule)
    (selected,) = head._wrapper.backends.values()
    assert type(selected) is type(backend)
    assert selected.key() == backend.key()
    assert_matches_eager(
        partial(_encode_prompt, model),
        partial(_encode_prompt, reference),
        device,
        case.tolerance,
        batch_sizes=(1, 3, 4),
        seeds=(5, 7),
    )


@torch.no_grad()
def _encode_prompt(model, value: torch.Tensor) -> tuple:
    output = model(value, output_hidden_states=True)
    assert isinstance(output, BaseModelOutputWithPooling | CLIPTextModelOutput)
    # Diffusers uses positional access for the first output and attributes for intermediate layers.
    # A dict-only numerical comparison misses reordered keys and stale attribute values.
    first = output[0]
    pooled = first if first.ndim == 2 else output.pooler_output
    pooled = pooled.to(device=value.device, dtype=value.dtype)
    assert output.hidden_states is not None
    assert output.attentions is None
    expected_keys = (
        ("text_embeds", "last_hidden_state", "hidden_states")
        if isinstance(output, CLIPTextModelOutput)
        else ("last_hidden_state", "pooler_output", "hidden_states")
    )
    assert tuple(output.keys()) == expected_keys
    for key in output:
        assert output[key] is getattr(output, key)
    return output.to_tuple(), pooled, output.hidden_states[-2]
