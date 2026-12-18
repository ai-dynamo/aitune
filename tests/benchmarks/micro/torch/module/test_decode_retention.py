# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure the CPU cost of retaining decode calls with a growing Transformers cache."""

from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import pytest
import torch

from aitune.torch.backend import TorchEagerBackend
from aitune.torch.config import AITuneConfig, config
from aitune.torch.module.recording_module import RecordingModule
from aitune.torch.utils.shape_samples import shape_boundary_samples

PROMPT_LENGTH = 128
LAYERS = 16
REPEATS = 5


class _CacheUpdate(torch.nn.Module):
    """Grow each layer by one token without attention or expert computation."""

    def forward(self, token, cache):
        """Append one key and value per layer.

        Args:
            token: Single-token features encoding the current position.
            cache: Caller-owned decode history.

        Returns:
            Updated cache consumed by the next step.
        """
        for layer in range(LAYERS):
            cache.update(token, token, layer)
        return cache


@pytest.mark.parametrize("steps", [31, 63])
@pytest.mark.parametrize("policy", ["first", "first-last", "all"])
@torch.no_grad()
def test_decode_retention(steps, policy, tmp_path, record_property):
    """Compare persisted bytes and total CPU time per request for three sample policies.

    Args:
        steps: Single-token calls after prefill.
        policy: Retain the first call, both endpoints, or every call.
        tmp_path: Isolated directory for sample files and backend metadata.
        record_property: Pytest callback for JUnit measurements.
    """
    transformers = pytest.importorskip("transformers")
    if not transformers.__version__.startswith("5.") or not config.enable_transformers_integration:
        pytest.skip("Requires the Transformers 5 cache integration.")

    model = _CacheUpdate().eval()
    backend = TorchEagerBackend()
    tokens = [
        torch.full((1, 2, 1, 16), position, dtype=torch.bfloat16)
        for position in range(PROMPT_LENGTH, PROMPT_LENGTH + steps)
    ]
    timings = {"recording": [], "preparation": [], "eager_warmup": []}
    sizes = []
    expected_count = {"first": 1, "first-last": 2, "all": steps}[policy]
    try:
        # Discard one full request so all stages see the same warmup policy.
        for _ in range(REPEATS + 1):
            with TemporaryDirectory(dir=tmp_path) as directory:
                root = Path(directory)
                graph, samples, elapsed = _record(model, transformers.DynamicCache(), tokens, policy, root)
                timings["recording"].append(elapsed)
                assert len(samples) == expected_count
                sizes.append(sum(path.stat().st_size for path in root.rglob("*.pt")))

                start = perf_counter()
                low, high = shape_boundary_samples(
                    samples[0], graph, preserve_batch_axes=False, recorded_samples=samples
                )
                timings["preparation"].append((perf_counter() - start) * 1000)
                assert low[0][1].get_seq_length() == PROMPT_LENGTH
                assert high[0][1].get_seq_length() == PROMPT_LENGTH + steps - 1
                torch.testing.assert_close(low[0][0], tokens[0])
                torch.testing.assert_close(high[0][0], tokens[0] if policy == "first" else tokens[-1])

                if not backend.is_active:
                    backend.build(model, graph, samples, torch.device("cpu"), tmp_path)
                start = perf_counter()
                for args, kwargs in samples.iter_samples(backend.device):
                    backend.infer(*args, **kwargs)
                timings["eager_warmup"].append((perf_counter() - start) * 1000)
    finally:
        if backend.is_active:
            backend.deactivate()

    environment = {
        "policy": policy,
        "decode_steps": steps,
        "stored_calls": expected_count,
        "torch": str(torch.__version__),
        "transformers": transformers.__version__,
        "torch_threads": torch.get_num_threads(),
    }
    record_property("benchmark_environment", environment)
    record_property("stored_bytes", median(sizes[1:]))
    print(f"{environment}, stored_bytes={median(sizes[1:])}")
    for name, durations in timings.items():
        measured = durations[1:]
        record_property(f"{name}_samples_ms", measured)
        record_property(f"{name}_median_ms", median(measured))
        print(f"{name} {median(measured):.3f} ms/request, samples={measured}")


def _record(model, cache, tokens, policy, root):
    """Record every step while varying which snapshots reach the disk-backed sample store.

    Args:
        model: CPU module that updates the cache.
        cache: Fresh Transformers cache.
        tokens: Features for all decode steps.
        policy: Sample retention policy for this request.
        root: Empty request directory.

    Returns:
        Decode graph, its sample store, and recording time in milliseconds.
    """
    history = torch.zeros(1, 2, PROMPT_LENGTH, 16, dtype=torch.bfloat16)
    for layer in range(LAYERS):
        cache.update(history, history, layer)
    settings = AITuneConfig()
    settings.max_num_samples_stored = len(tokens) if policy == "all" else 1
    recorder = RecordingModule(model, "decode", config=settings, cache_dir_resolver=lambda: root)

    start = perf_counter()
    for index, token in enumerate(tokens):
        # The request length is known here. Opening the second slot only at the
        # last step avoids serializing every intermediate history.
        if policy == "first-last" and index == len(tokens) - 1:
            settings.max_num_samples_stored = 2
        recorder(token, cache)
    elapsed = (perf_counter() - start) * 1000
    assert cache.get_seq_length() == PROMPT_LENGTH + len(tokens)
    (graph,) = recorder.graph_specs
    return graph, recorder.samples_for_graph_spec(graph), elapsed
