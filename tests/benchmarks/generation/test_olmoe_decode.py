# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare isolated profiling and consecutive decode calls on a local OLMoE checkpoint."""

import os
from copy import deepcopy
from statistics import median
from time import perf_counter

import pytest
import torch
import transformers
from transformers import AutoModelForCausalLM, DynamicCache

import aitune.torch as ait
from aitune.torch.backend import TorchInductorAotBackend, TorchInductorJitBackend
from aitune.torch.module.sample_store import Sample
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.utils.shape_samples import shape_boundary_samples
from tests.benchmarks.generation.inductor import PROMPT_LENGTH, REPEATS, WARMUP, inductor_strategy


@pytest.mark.parametrize("new_tokens", [32, 64])
@pytest.mark.parametrize("decode_mode", ["jit", "aot", "auto"])
@torch.no_grad()
def test_olmoe_decode(new_tokens, decode_mode, torch_device, record_property, monkeypatch):
    """Hold JIT prefill fixed while comparing Inductor decode candidates with real expert routing.

    Args:
        new_tokens: Fixed generation length including the prediction from prefill.
        decode_mode: Inductor build mode or automatic selection between JIT and AOT.
        torch_device: Benchmark GPU.
        record_property: Pytest callback for JUnit measurements.
        monkeypatch: Scope the recording limit to this benchmark case.
    """
    checkpoint = os.environ.get("AITUNE_OLMOE_CHECKPOINT")
    if not checkpoint:
        pytest.skip("Set AITUNE_OLMOE_CHECKPOINT to a local allenai/OLMoE-1B-7B-0924 snapshot")
    if torch_device.type != "cuda" or not torch.cuda.is_bf16_supported():
        pytest.skip("Requires CUDA with BF16 support")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True, dtype=torch.bfloat16)
    assert model.config.model_type == "olmoe"
    model.to(torch_device).eval()
    prompt = torch.ones((1, PROMPT_LENGTH), device=torch_device, dtype=torch.long)
    environment = {
        "gpu": torch.cuda.get_device_name(torch_device),
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "prompt_length": PROMPT_LENGTH,
        "new_tokens": new_tokens,
        "decode_mode": decode_mode,
    }
    record_property("environment", environment)
    print(environment)
    expected, calls = _capture_decode(model, prompt, new_tokens)
    _time_generation(model, prompt, new_tokens, "eager", record_property)

    # Prefill predicts the first token. Retain every decode call so the profiler
    # can use the actual last token and its history at the maximum cache length.
    monkeypatch.setattr(ait.config, "max_num_samples_stored", len(calls))
    prefill, decode = inductor_strategy("jit"), inductor_strategy(decode_mode)
    tuned = ait.Module(model, "OlmoeForCausalLM", strategies=[prefill, decode])
    try:
        ait.tune(
            lambda ids: _generate(tuned, ids, new_tokens),
            [prompt[0]],
            batch_sizes=[1],
            device=torch_device,
            ignore_failing_modules=False,
        )
        assert isinstance(tuned.module, TunedModule)
        prompt_backend, token_backend = tuned.module.backends.values()
        assert prompt_backend.key() == TorchInductorJitBackend().key()
        if decode_mode != "auto":
            forced = TorchInductorJitBackend() if decode_mode == "jit" else TorchInductorAotBackend()
            assert token_backend.key() == forced.key()
        record_property("decode_backend", token_backend.describe())
        record_property("decode_profiles", decode.backend_results)
        print(f"Decode selected {token_backend.describe()}, profiles={decode.backend_results}")

        # Measure the original workload before replay can warm additional shapes or trigger recompiles.
        actual = _time_generation(tuned, prompt, new_tokens, "tuned", record_property)
        assert actual.shape == expected.shape == (1, PROMPT_LENGTH + new_tokens)
        matches = torch.equal(actual, expected)
        record_property("matches_eager_tokens", matches)
        print(f"Greedy tokens match eager={matches}")
        _compare_decode(tuned, calls, torch_device, record_property)
    finally:
        tuned.deactivate()


def _generate(model, prompt, new_tokens):
    """Run the same fixed-length Transformers request for recording and measurement.

    Args:
        model: Original or tuned causal LM.
        prompt: Batched prompt token IDs.
        new_tokens: Number of predictions.

    Returns:
        Prompt and generated token IDs.
    """
    return model.generate(
        input_ids=prompt,
        attention_mask=torch.ones_like(prompt),
        min_new_tokens=new_tokens,
        max_new_tokens=new_tokens,
        cache_implementation="dynamic",
        disable_compile=True,
        do_sample=False,
        return_dict_in_generate=False,
    )


def _capture_decode(model, prompt, new_tokens):
    """Save each eager call before mutation so both backends can replay the same token history.

    Args:
        model: Unwrapped OLMoE model.
        prompt: Batched input token IDs.
        new_tokens: Number of predictions.

    Returns:
        Eager generated IDs and independent snapshots of the single-token calls.
    """
    calls: list[Sample] = []

    def capture(module, args, kwargs):
        """Copy each populated cache before the next prediction extends it.

        Args:
            module: Root causal LM invoked by generate.
            args: Positional forward inputs.
            kwargs: Keyword forward inputs, including the caller-owned cache.
        """
        cache = kwargs["past_key_values"]
        assert isinstance(cache, DynamicCache)
        if cache.get_seq_length():
            assert cache.get_seq_length() == PROMPT_LENGTH + len(calls)
            calls.append(deepcopy((args, kwargs)))

    with model.register_forward_pre_hook(capture, with_kwargs=True):
        expected = _generate(model, prompt, new_tokens)
    assert len(calls) == new_tokens - 1
    return expected, calls


def _time_generation(model, prompt, new_tokens, name, record_property):
    """Measure a complete request with one CUDA wait at each end.

    Args:
        model: Original or tuned causal LM.
        prompt: Batched prompt token IDs.
        new_tokens: Number of predictions.
        name: Eager or tuned result label.
        record_property: Pytest callback for JUnit measurements.

    Returns:
        Token IDs from the final request.
    """
    samples = []
    for _ in range(WARMUP + REPEATS):
        torch.cuda.synchronize(prompt.device)
        start = perf_counter()
        output = _generate(model, prompt, new_tokens)
        torch.cuda.synchronize(prompt.device)
        samples.append((perf_counter() - start) * 1000)
    _report(name, samples, "request", record_property)
    return output


def _compare_decode(tuned, calls, device, record_property):
    """Compare shape synthesis, step synchronization and cache reuse independently.

    Args:
        tuned: Active two-graph wrapper.
        calls: Original eager decode inputs in generation order.
        device: Benchmark GPU.
        record_property: Pytest callback for JUnit measurements.
    """
    _, graph = tuned.graph_specs
    first, resized = shape_boundary_samples(calls[0], graph, preserve_batch_axes=False)
    for name, inputs in (("first", [first]), ("resized_last", [resized]), ("recorded_last", [calls[-1]])):
        samples = [_replay(tuned, inputs, device, shared=False, sync=False) for _ in range(WARMUP + REPEATS)]
        _report(name, samples, "step", record_property)

    for shared in (False, True):
        for sync in (False, True):
            name = "shared" if shared else "independent"
            if sync:
                name += "_synchronized"
            samples = [_replay(tuned, calls, device, shared=shared, sync=sync) for _ in range(WARMUP + REPEATS)]
            _report(name, samples, "step", record_property)


def _replay(tuned, calls, device, *, shared: bool, sync: bool) -> float:
    """Replay fixed tokens with independent histories or one growing cache.

    Args:
        tuned: Active wrapper, including graph matching and dispatch.
        calls: Eager samples or a single boundary sample.
        device: Benchmark GPU.
        shared: Carry the first sample's cache through all subsequent calls.
        sync: Wait for CUDA after each prediction.

    Returns:
        Mean wall time per call in milliseconds, excluding input copies.
    """
    inputs = deepcopy(calls)
    cache = inputs[0][1]["past_key_values"]
    initial_length = cache.get_seq_length()
    if shared:
        for _, kwargs in inputs:
            kwargs["past_key_values"] = cache

    torch.cuda.synchronize(device)
    start = perf_counter()
    for args, kwargs in inputs:
        tuned(*args, **kwargs)
        if sync:
            torch.cuda.synchronize(device)
    torch.cuda.synchronize(device)
    elapsed = (perf_counter() - start) * 1000
    assert cache.get_seq_length() == initial_length + (len(inputs) if shared else 1)
    return elapsed / len(inputs)


def _report(name, samples, unit, record_property):
    """Publish warmed wall times and their median.

    Args:
        name: Measurement label.
        samples: Milliseconds per call or request, including warmup.
        unit: Step or request.
        record_property: Pytest callback for JUnit measurements.
    """
    measured = samples[WARMUP:]
    record_property(f"{name}_samples_ms", measured)
    record_property(f"{name}_median_ms", median(measured))
    print(f"{name} {median(measured):.3f} ms/{unit}, samples={measured}")
