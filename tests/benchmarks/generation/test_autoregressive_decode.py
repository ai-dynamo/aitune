# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare Inductor profiling results with a complete greedy generation loop on CUDA."""

from copy import deepcopy
from statistics import median
from time import perf_counter

import pytest
import torch
import transformers
from transformers import DynamicCache, DynamicLayer

import aitune.torch as ait
from aitune.torch.backend import TorchInductorAotBackend, TorchInductorJitBackend
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.task.profiling import ProfilingConfig
from tests.functional_ci.models import seeded
from tests.toy_models.autoregressive import CausalDecoder, decode, generate

PROMPT_LENGTH = 128
LAYERS = 16
HEADS = 16
WARMUP = 3
REPEATS = 10


@pytest.mark.parametrize("decode_steps", [31, 63], ids=["32-tokens", "64-tokens"])
@pytest.mark.parametrize(
    ("prefill", "decode_mode"),
    [
        pytest.param("native", "native", id="native"),
        pytest.param("jit", "jit", id="jit-jit"),
        pytest.param("jit", "aot", id="jit-aot"),
        pytest.param("aot", "aot", id="aot-aot"),
        pytest.param("auto", "auto", id="auto"),
    ],
)
@torch.no_grad()
def test_autoregressive_decode(prefill, decode_mode, decode_steps, torch_device, record_property):
    """Measure one batch of greedy generation with a growing Transformers cache.

    Args:
        prefill: Backend choice for the prompt.
        decode_mode: Backend choice for single-token decode.
        decode_steps: Number of predictions after the first token produced by prefill.
        torch_device: Benchmark device from the shared test fixture.
        record_property: Pytest callback for JUnit measurements.
    """
    if torch_device.type != "cuda" or not torch.cuda.is_bf16_supported():
        pytest.skip("Requires CUDA with BF16 support")
    environment = {
        "gpu": torch.cuda.get_device_name(torch_device),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "dtype": "bfloat16",
        "prompt_length": PROMPT_LENGTH,
        "decode_steps": decode_steps,
        "layers": LAYERS,
        "heads": HEADS,
        "warmup": WARMUP,
        "repeats": REPEATS,
    }
    record_property("environment", environment)
    print(environment)
    with seeded(torch_device, 0):
        reference = CausalDecoder(LAYERS, HEADS).to(device=torch_device, dtype=torch.bfloat16).eval()
    prompt = torch.arange(PROMPT_LENGTH, device=torch_device).unsqueeze(0)
    if prefill == "native":
        _benchmark(reference, prompt, decode_steps, record_property)
        return

    prefill_strategy, decode_strategy = _strategy(prefill), _strategy(decode_mode)
    tuned = ait.Module(deepcopy(reference), "decoder", strategies=[prefill_strategy, decode_strategy])
    try:
        ait.tune(
            lambda ids: generate(tuned, ids, decode_steps),
            [prompt[0]],
            batch_sizes=[1],
            device=torch_device,
            ignore_failing_modules=False,
        )
        assert isinstance(tuned.module, TunedModule)
        for phase, choice, strategy, backend in zip(
            ("prefill", "decode"),
            (prefill, decode_mode),
            (prefill_strategy, decode_strategy),
            tuned.module.backends.values(),
            strict=True,
        ):
            if choice != "auto":
                expected = TorchInductorJitBackend() if choice == "jit" else TorchInductorAotBackend()
                assert backend.key() == expected.key()
            record_property(f"{phase}_backend", backend.describe())
            record_property(f"{phase}_profiles", strategy.backend_results)
            print(f"{phase}: selected={backend.describe()}, profiles={strategy.backend_results}")
        _check_generation(tuned, reference, prompt, decode_steps)
        _benchmark(tuned, prompt, decode_steps, record_property)
    finally:
        tuned.deactivate()


def _strategy(choice: str) -> ait.MaxThroughputStrategy:
    """Profile both Inductor candidates or force one while retaining its timing.

    Args:
        choice: Inductor build mode or automatic selection.

    Returns:
        A separate throughput strategy per graph, constrained to batch size one.
    """
    candidates = {"aot": TorchInductorAotBackend, "jit": TorchInductorJitBackend}
    modes = ("aot", "jit") if choice == "auto" else (choice,)
    strategy = ait.MaxThroughputStrategy(
        [candidates[mode]() for mode in modes], profiling_config=ProfilingConfig(batch_sizes=[1])
    )
    strategy.enable_find_max_batch_size(False)
    strategy.enable_performance_validation(choice == "auto")
    return strategy


def _check_generation(tuned, reference, prompt, decode_steps: int):
    """Check all predictions and final key/value histories before timing.

    Args:
        tuned: Wrapped decoder with the selected backends active.
        reference: Original eager decoder.
        prompt: Batched prompt shared by both runs.
        decode_steps: Number of single-token calls to check after prefill.
    """
    cache, expected_cache = DynamicCache(), DynamicCache()
    token = prompt
    for step in range(decode_steps + 1):
        expected, _ = reference(token, expected_cache)
        logits, returned = tuned(token, cache)
        assert returned is cache
        assert cache.get_seq_length() == PROMPT_LENGTH + step
        torch.testing.assert_close(logits, expected, rtol=0.02, atol=0.01)
        token = logits.argmax(dim=-1, keepdim=True)
        assert torch.equal(token, expected.argmax(dim=-1, keepdim=True))
    assert len(cache.layers) == LAYERS
    for layer, expected_layer in zip(cache.layers, expected_cache.layers, strict=True):
        assert isinstance(layer, DynamicLayer) and isinstance(expected_layer, DynamicLayer)
        torch.testing.assert_close(layer.keys, expected_layer.keys, rtol=0.02, atol=0.03)
        torch.testing.assert_close(layer.values, expected_layer.values, rtol=0.02, atol=0.03)


def _benchmark(model, prompt, decode_steps: int, record_property):
    """Report warm generation time and amortized decode latency without thresholds.

    Args:
        model: Native or tuned decoder.
        prompt: Batched prompt used to initialize every request.
        decode_steps: Number of single-token calls per request.
        record_property: Pytest callback for raw timing samples and medians.
    """
    for operation in ("independent", "stateful", "synchronized", "generation"):
        samples = []
        for _ in range(WARMUP + REPEATS):
            elapsed = _measure(model, prompt, operation, decode_steps)
            samples.append(elapsed if operation == "generation" else elapsed / decode_steps)
        samples = samples[WARMUP:]
        record_property(f"{operation}_samples_ms", samples)
        record_property(f"{operation}_median_ms", median(samples))
        unit = "request" if operation == "generation" else "step"
        print(f"{operation}: {median(samples):.3f} ms/{unit}, samples={samples}")


def _measure(model, prompt, operation: str, decode_steps: int) -> float:
    """Time one request, preparing independent caches and decode inputs outside the timer.

    Args:
        model: Native or tuned decoder.
        prompt: Batched prompt.
        operation: Independent decode, stateful decode with or without step synchronization, or generation.
        decode_steps: Number of single-token calls in the timed region.

    Returns:
        Elapsed wall time in milliseconds including completion of queued CUDA work.
    """
    if operation == "generation":
        torch.cuda.synchronize(prompt.device)
        start = perf_counter()
        generate(model, prompt, decode_steps)
    else:
        token, cache = generate(model, prompt, 0)
        # Each independent call mutates a separate copy of the same prefill history.
        histories = [deepcopy(cache) for _ in range(decode_steps)] if operation == "independent" else []
        torch.cuda.synchronize(prompt.device)
        start = perf_counter()
        if histories:
            for history in histories:
                decode(model, token, history, 1)
        else:
            decode(model, token, cache, decode_steps, synchronize=operation == "synchronized")
    torch.cuda.synchronize(prompt.device)
    return (perf_counter() - start) * 1000
