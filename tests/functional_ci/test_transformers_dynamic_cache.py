# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune a growing Transformers DynamicCache without model downloads."""

from collections.abc import Callable
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from torch import nn
from transformers import DynamicCache, DynamicLayer
from transformers.models.llama import LlamaConfig
from transformers.models.mistral import MistralConfig

import aitune.torch as ait
from aitune.torch.backend import Backend, ONNXRuntimeBackend, TorchInductorAotBackend, TorchInductorJitBackend
from aitune.torch.jit.config import JITMode
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState, PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module.tuned_module import TunedModule
from tests.functional_ci.backends import BACKENDS, BackendCase, with_backends
from tests.functional_ci.lifecycle import (
    Tolerance,
    assert_matches_eager,
    assert_onnx_provider_active,
    pinned_strategy,
    selected_backend,
)
from tests.functional_ci.models import make_input, seeded
from tests.toy_models.autoregressive import CausalDecoder, generate
from tests.toy_models.cache_encoder import CacheEncoder

HEAD_DIM = 32
DECODE_STEPS = 3


class DynamicCacheModel(nn.Module):
    """Project token features and append them to one cache layer."""

    def __init__(self, device: torch.device, seed: int = 0):
        """Initialize a deterministic token projection.

        Args:
            device: Device for the projection.
            seed: Seed for the projection weights.
        """
        super().__init__()
        with seeded(device, seed):
            self.projection = nn.Linear(HEAD_DIM, HEAD_DIM, bias=False, device=device)

    def forward(
        self, token: torch.Tensor, past_key_values: DynamicCache
    ) -> tuple[torch.Tensor, torch.Tensor, DynamicCache]:
        """Append projected tokens to the supplied cache.

        Args:
            token: Input token features.
            past_key_values: Caller-owned cache to update.

        Returns:
            Updated keys, updated values, and the original cache object.
        """
        key = self.projection(token)
        keys, values = past_key_values.update(key, key * 2, 0)
        return keys, values, past_key_values


@pytest.mark.matrix("aot_tuning.models.transformers-dynamic-cache")
@with_backends("base")
@pytest.mark.parametrize("cache_state", ["bare", "lazy", "sliding"])
def test_dynamic_cache_aot(case: BackendCase, device: torch.device, tmp_path: Path, cache_state: str) -> None:
    """Check prefill, decode, and caller cache updates after AOT tuning and checkpoint reload.

    Args:
        case: Backend factory and numerical tolerance.
        device: Device for model parameters and inputs.
        tmp_path: Directory for checkpoint artifacts.
        cache_state: Initial cache state to exercise.
    """
    _check_dynamic_cache_aot(case, device, tmp_path, cache_state)


@pytest.mark.matrix("aot_tuning.models.transformers-dynamic-cache")
@with_backends(
    "base",
    marks={
        "tensorrt-trace": pytest.mark.xfail(
            reason="TorchScript ONNX cat rejects rank-1 empty tensor inputs concatenated with rank-4 KV tensors",
            raises=AssertionError,
            strict=True,
        ),
    },
)
def test_dynamic_cache_aot_empty(case: BackendCase, device: torch.device, tmp_path: Path) -> None:
    """Check AOT tuning and reload for an initialized cache with empty tensors.

    Args:
        case: Backend factory and numerical tolerance.
        device: Device for model parameters and inputs.
        tmp_path: Directory for checkpoint artifacts.
    """
    _check_dynamic_cache_aot(case, device, tmp_path, "empty")


def _check_dynamic_cache_aot(case: BackendCase, device: torch.device, tmp_path: Path, cache_state: str) -> None:
    """Check prefill, decode, and caller cache updates after AOT tuning and checkpoint reload.

    Args:
        case: Backend factory and numerical tolerance.
        device: Device for model parameters and inputs.
        tmp_path: Directory for checkpoint artifacts.
        cache_state: Initial cache state to exercise.
    """
    backend = case.factory()
    tuned = ait.Module(DynamicCacheModel(device).eval(), "dynamic-cache", strategy=pinned_strategy(backend))

    def pipeline(value: torch.Tensor) -> None:
        """Record prefill and decode calls on a fresh cache.

        Args:
            value: Representative token tensor.
        """
        _record_updates(tuned, value, cache_state)

    restored = None
    try:
        with torch.no_grad():
            ait.tune(pipeline, [_input(device)[0]], batch_sizes=[1], device=device, ignore_failing_modules=False)
        _assert_pinned_backends(tuned.module, backend, cache_state)
        _check_updates(tuned, device, case.tolerance, cache_state)

        checkpoint = tmp_path / "dynamic_cache.ait"
        ait.save(tuned, checkpoint)
        tuned.deactivate()
        restored = ait.load(DynamicCacheModel(device, seed=1).eval(), checkpoint)
        assert isinstance(restored, ait.Module)
        _assert_pinned_backends(restored.module, backend, cache_state)
        _check_updates(restored, device, case.tolerance, cache_state)
    finally:
        if isinstance(restored, ait.Module):
            restored.deactivate()
        tuned.deactivate()


@pytest.mark.matrix("jit_tuning.models.transformers-dynamic-cache")
@with_backends("base")
@pytest.mark.parametrize("cache_state", ["bare", "sliding"])
def test_dynamic_cache_jit(case: BackendCase, device: torch.device, cache_state: str) -> None:
    """Check prefill, decode, and caller cache updates after JIT tuning.

    Args:
        case: Backend factory and numerical tolerance.
        device: Device for model parameters and inputs.
        cache_state: Start with a bare cache or a configured sliding window.
    """
    backend = case.factory()
    jit_config.mode = JITMode.TUNE_EAGER
    jit_config.device = device
    jit_config.min_samples = DECODE_STEPS + 1
    jit_config.batch_axis_required = False
    jit_config.strategy = pinned_strategy(backend)
    with prepare_for_jit_tuning():
        model = DynamicCacheModel(device).eval()
    with torch.no_grad():
        _record_updates(model, _input(device), cache_state)
    (head,) = PatchedModule.heads
    assert head._state == ModuleState.TUNED
    tuned = head._wrapper
    try:
        _assert_pinned_backends(tuned, backend, cache_state)
        _check_updates(model, device, case.tolerance, cache_state)
    finally:
        if isinstance(tuned, TunedModule):
            tuned.deactivate()


@pytest.mark.matrix("aot_tuning.models.transformers-dynamic-cache/tensorrt-trace")
@torch.no_grad()
def test_legacy_onnx_explicit_cache_outputs(device: torch.device) -> None:
    """Check legacy TensorRT tracing with a fresh cache supplied by the caller.

    Args:
        device: CUDA device for tuning and inference.
    """
    case = BACKENDS["tensorrt-trace"]
    backend = case.factory()
    reference = CacheEncoder().eval()
    tuned = ait.Module(deepcopy(reference), "cache-encoder", strategy=pinned_strategy(backend))

    def encode(model: Callable, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the encoder output and the caller's updated cache tensors.

        Args:
            model: Eager or tuned encoder.
            value: Batch of single-token features.

        Returns:
            Hidden states, keys and values for comparison.
        """
        cache = DynamicCache()
        output = model(value.unsqueeze(1), past_key_values=cache)
        assert output.past_key_values is cache
        layer = cache.layers[0]
        assert isinstance(layer, DynamicLayer)
        assert layer.keys is not None and layer.values is not None
        return output.last_hidden_state, layer.keys, layer.values

    try:
        sample = make_input(device, batch_size=1)[0]
        ait.tune(
            lambda value: encode(tuned, value), [sample], batch_sizes=[1], device=device, ignore_failing_modules=False
        )
        assert selected_backend(tuned, type(backend)).key() == backend.key()
        assert_matches_eager(
            lambda value: encode(tuned, value),
            lambda value: encode(reference, value),
            device,
            case.tolerance,
            batch_sizes=(1,),
        )
    finally:
        tuned.deactivate()


@pytest.mark.matrix("strategies.autoregressive-decode/aot-tune", "strategies.autoregressive-decode/selection-checked")
@pytest.mark.parametrize("decode_backend", [TorchInductorJitBackend, TorchInductorAotBackend], ids=["jit", "aot"])
@torch.no_grad()
def test_autoregressive_decode(device: torch.device, decode_backend: type[Backend]) -> None:
    """Compare incremental Inductor and eager state, then verify tokens against the full prefix.

    Args:
        device: CUDA device for the model and inputs.
        decode_backend: Backend pinned to the decode graph after Inductor JIT prefill.
    """
    with seeded(device, 0):
        reference = CausalDecoder(layers=2, heads=2).to(device).eval()
    prefill, decode = TorchInductorJitBackend(), decode_backend()
    tuned = ait.Module(deepcopy(reference), "decoder", strategies=[pinned_strategy(prefill), pinned_strategy(decode)])
    prompt = torch.arange(8, device=device).unsqueeze(0)
    try:
        ait.tune(
            lambda ids: generate(tuned, ids, DECODE_STEPS),
            [prompt[0]],
            batch_sizes=[1],
            device=device,
            ignore_failing_modules=False,
        )
        assert isinstance(tuned.module, TunedModule)
        assert [backend.key() for backend in tuned.module.backends.values()] == [prefill.key(), decode.key()]

        tolerance = Tolerance()
        cache, history = DynamicCache(), DynamicCache()
        prefix = token = prompt
        for _ in range(DECODE_STEPS + 1):
            # A single query and a full prefix can use different CUDA kernels. Compare
            # floating-point state with the same call shapes and check greedy tokens both ways.
            expected, _ = reference(token, history)
            full_logits, _ = reference(prefix, DynamicCache())
            logits, returned = tuned(token, cache)
            assert returned is cache
            assert len(cache.layers) == len(history.layers) == 2
            tolerance.assert_close(logits, expected)
            for layer, eager_layer in zip(cache.layers, history.layers, strict=True):
                assert isinstance(layer, DynamicLayer) and isinstance(eager_layer, DynamicLayer)
                assert layer.get_seq_length() == prefix.shape[1]
                tolerance.assert_close(layer.keys, eager_layer.keys)
                tolerance.assert_close(layer.values, eager_layer.values)
            token = logits.argmax(dim=-1, keepdim=True)
            assert torch.equal(token, expected.argmax(dim=-1, keepdim=True))
            assert torch.equal(token, full_logits.argmax(dim=-1, keepdim=True))
            prefix = torch.cat((prefix, token), dim=1)
    finally:
        tuned.deactivate()


def _make_cache(device: torch.device, cache_state: str) -> DynamicCache:
    """Build a cache in the state required by the test case.

    Args:
        device: Device for any initialized tensors.
        cache_state: Whether to start with a bare, lazy, sliding, or initialized empty cache.

    Returns:
        A new cache in the requested state.
    """
    if cache_state == "bare":
        return DynamicCache()
    if cache_state == "sliding":
        # Two prefill tokens and three decode steps cover growth and eviction.
        return DynamicCache(config=MistralConfig(num_hidden_layers=1, sliding_window=4))
    config = LlamaConfig(
        num_hidden_layers=1, num_attention_heads=1, num_key_value_heads=1, hidden_size=HEAD_DIM, head_dim=HEAD_DIM
    )
    cache = DynamicCache(config=config)
    if cache_state == "empty":
        cache.early_initialization(1, 1, HEAD_DIM, torch.float32, device)
    return cache


def _input(device: torch.device) -> torch.Tensor:
    """Create a representative token tensor.

    Args:
        device: Device for the input.

    Returns:
        A tensor with one batch, head, and token.
    """
    return torch.ones(1, 1, 1, HEAD_DIM, device=device)


def _record_updates(model: Callable, value: torch.Tensor, cache_state: str) -> None:
    """Run prefill followed by consecutive decode calls.

    Args:
        model: Model or wrapper to call.
        value: Representative token tensor.
        cache_state: Initial cache state to record.
    """
    cache = _make_cache(value.device, cache_state)
    model(value.expand(-1, -1, 2, -1), cache)
    for step in range(1, DECODE_STEPS + 1):
        model(value * (step + 1), cache)


def _assert_pinned_backends(tuned: object, backend: Backend, cache_state: str) -> None:
    """Check that prefill and decode both selected the requested backend.

    Args:
        tuned: Wrapper containing the tuned graphs.
        backend: Backend pinned for this case.
        cache_state: Sliding caches separate prefill, growth and eviction positions.
    """
    assert isinstance(tuned, TunedModule)
    expected_graphs = 4 if cache_state == "sliding" else 2
    assert len(tuned.backends) == expected_graphs
    for selected in tuned.backends.values():
        assert type(selected) is type(backend)
        assert selected.key() == backend.key()
        if isinstance(selected, ONNXRuntimeBackend):
            assert_onnx_provider_active(selected)


def _check_updates(model: Callable, device: torch.device, tolerance: Tolerance, cache_state: str) -> None:
    """Compare interleaved caller caches with eager inference.

    Args:
        model: Tuned callable to compare.
        device: Device for inputs and the eager model.
        tolerance: Allowed numerical difference from eager.
        cache_state: Initial cache state for each caller.
    """
    reference = DynamicCacheModel(device).eval()
    assert_matches_eager(
        lambda value: _run_updates(model, value, cache_state),
        lambda value: _run_updates(reference, value, cache_state),
        device,
        tolerance,
        batch_sizes=(1,),
    )


def _run_updates(model: Callable, value: torch.Tensor, cache_state: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Run interleaved prefill and decode calls with independent caches.

    Args:
        model: Tuned or eager model.
        value: Seeded input batch from the shared eager comparison.
        cache_state: Initial cache state for each caller.

    Returns:
        Key and value snapshots after each call and after both callers finish each step.
    """
    caches = [_make_cache(value.device, cache_state) for _ in range(2)]
    token = value[:, None, None, :HEAD_DIM]
    snapshots = []
    for step in range(DECODE_STEPS + 1):
        for index, cache in enumerate(caches):
            current = token * (index + step + 1)
            if step == 0:
                current = current.expand(-1, -1, 2, -1)
            previous_layer = cache.layers[0] if cache.layers else None
            assert previous_layer is None or isinstance(previous_layer, DynamicLayer)
            # Interleave a strided caller with a contiguous one on the same decode graph.
            if step and index == 1:
                assert previous_layer is not None
                assert previous_layer.keys is not None and previous_layer.values is not None
                previous_layer.keys = previous_layer.keys.transpose(-2, -1).contiguous().transpose(-2, -1)
                previous_layer.values = previous_layer.values.transpose(-2, -1).contiguous().transpose(-2, -1)
                assert not previous_layer.keys.is_contiguous() and not previous_layer.values.is_contiguous()
            previous_keys = previous_layer.keys if previous_layer is not None else None
            keys, values, returned_cache = model(current, cache)
            assert returned_cache is cache
            assert cache.get_seq_length() == step + 2
            layer = cache.layers[0]
            assert isinstance(layer, DynamicLayer)
            if previous_layer is not None:
                assert layer is previous_layer
            # Sliding layers return the full context and retain only the next step's history.
            if cache_state == "sliding":
                _, _, window = next(iter(cache))
                assert window is not None and window.device == current.device
                torch.testing.assert_close(window, torch.tensor(4, device=current.device))
            else:
                assert keys is layer.keys and values is layer.values
            assert keys is not None and values is not None
            assert keys is not previous_keys
            # A backend may reuse output buffers on the next call.
            snapshots.append((keys.clone(), values.clone()))
        # Re-read both caches to catch one caller overwriting the other's state.
        for cache in caches:
            layer = cache.layers[0]
            assert isinstance(layer, DynamicLayer)
            assert layer.keys is not None and layer.values is not None
            snapshots.append((layer.keys.clone(), layer.values.clone()))
    return snapshots
