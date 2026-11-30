# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare eager, Inductor, and bucketed TensorRT inference on ModernBERT FiQA batches."""

import argparse
from collections import Counter
from time import perf_counter

import numpy as np
import tensorrt
import torch
from generator import TOKEN_LENGTHS, TOKENIZER_REPO, TOKENIZER_REVISION, FiQABatchGenerator
from tabulate import tabulate
from torch import nn
from torch.nn.functional import cosine_similarity
from transformers import AutoModel

from aitune.torch import Module, OneBackendStrategy, tune
from aitune.torch.backend import (
    DynamicTensorRTProfiles,
    TensorRTBackend,
    TensorRTBackendConfig,
    TensorRTBucketStrategy,
)
from aitune.torch.config import config as global_config
from aitune.torch.dataloader import DynamicShapeDataset
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module_registry import MODULE_REGISTRY

BATCH_SIZES = (1, 8, 32)
MIN_COSINE = 0.99
BUCKETS = {TensorRTBucketStrategy.LINEAR: 4, TensorRTBucketStrategy.LOG: 3}


class ModernBERT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            TOKENIZER_REPO,
            revision=TOKENIZER_REVISION,
            attn_implementation="sdpa",
            reference_compile=False,
            dtype=torch.float32,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batches", type=int, default=100, help="Number of measured FiQA batches per batch size.")
    args = parser.parse_args()
    if args.batches < 1:
        parser.error("--batches must be positive")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    global_config.max_num_samples_stored = 2 * len(BATCH_SIZES)
    print(
        f"{torch.cuda.get_device_name()} | PyTorch {torch.__version__} | CUDA {torch.version.cuda} | "
        f"TensorRT {tensorrt.__version__}"
    )
    generator = FiQABatchGenerator(seed=1)
    requests = {
        size: [
            {name: torch.tensor(values, device="cuda") for name, values in generator.batch(size).items()}
            for _ in range(args.batches)
        ]
        for size in BATCH_SIZES
    }
    eager = ModernBERT().eval().cuda()
    tuning_samples = _tuning_samples()
    for batches in requests.values():
        _warmup(eager, batches)
    eager_times = {size: _measure(eager, batches) for size, batches in requests.items()}

    start = perf_counter()
    inductor = torch.compile(eager, dynamic=True)
    for batches in requests.values():
        _warmup(inductor, batches)
    compile_time = perf_counter() - start
    inductor_times = {size: _measure(inductor, batches) for size, batches in requests.items()}

    rows = []
    baselines = {size: (eager_times[size], inductor_times[size]) for size in requests}
    for size, batches in requests.items():
        rows.append(_row("eager", size, batches, eager_times[size], baselines[size]))
        minimum, maximum, _ = _validate(eager, inductor, batches, "inductor")
        rows.append(
            _row("inductor", size, batches, inductor_times[size], baselines[size], compile_time, minimum, maximum)
        )

    for strategy, count in BUCKETS.items():
        rows.extend(_compare(eager, requests, baselines, tuning_samples, strategy, count))

    print(
        tabulate(
            rows,
            headers=(
                "backend|batch|p50 ms|p90 ms|p99 ms|seq/s|valid tok/s|"
                "vs eager|vs inductor|build s|min cosine|max abs error"
            ).split("|"),
            floatfmt=("", "d", ".3f", ".3f", ".3f", ".1f", ".1f", ".2f", ".2f", ".2f", ".6f", ".3g"),
        )
    )


def _tuning_samples() -> DynamicShapeDataset:
    generator = FiQABatchGenerator(seed=0)
    targets = {TOKEN_LENGTHS.start, TOKEN_LENGTHS.stop - 1}
    samples = []
    while targets:
        batch = generator.batch(1)
        width = len(batch["input_ids"][0])
        if width in targets:
            samples.append({name: torch.tensor(values[0], device="cuda") for name, values in batch.items()})
            targets.remove(width)
    return DynamicShapeDataset(samples)


def _warmup(model, batches: list[dict[str, torch.Tensor]]) -> None:
    for batch in batches:
        model(**batch)
    torch.cuda.synchronize()


def _measure(model, batches: list[dict[str, torch.Tensor]]) -> np.ndarray:
    latencies = []
    for batch in batches:
        start = perf_counter()
        model(**batch)
        torch.cuda.synchronize()
        latencies.append(perf_counter() - start)
    return np.asarray(latencies)


def _compare(eager, requests, baselines, tuning_samples, strategy, count) -> list[tuple]:
    name = f"trt-{strategy.value}"
    config = TensorRTBackendConfig(
        profiles=DynamicTensorRTProfiles(strategy=strategy, num_buckets=count),
        enable_tf32=False,
    )
    tuning = OneBackendStrategy(TensorRTBackend(config))
    tuning.enable_find_max_batch_size(False)
    tuning.enable_performance_validation(False)
    # Apply the valid-token cosine check to the replay rather than the default tensor-wide check.
    tuning.enable_correctness_check(False)
    model = Module(ModernBERT().eval().cuda(), name, strategy=tuning)
    try:
        start = perf_counter()
        tune(model, tuning_samples, batch_sizes=list(BATCH_SIZES), device="cuda", ignore_failing_modules=False)
        build_time = perf_counter() - start
        tuned = model.module
        if not isinstance(tuned, TunedModule):
            raise RuntimeError(f"{name} did not produce a tuned module")
        (backend,) = tuned.backends.values()
        if not isinstance(backend, TensorRTBackend):
            raise RuntimeError(f"{name} did not select TensorRT")
        rows = []
        seen: Counter[int] = Counter()
        for size, batches in requests.items():
            minimum, maximum, profiles = _validate(eager, model, batches, name, backend)
            seen.update(profiles)
            print(f"{name}, batch={size}: zero-based profile indices in replay order: {profiles}")
            _warmup(model, batches)
            rows.append(
                _row(name, size, batches, _measure(model, batches), baselines[size], build_time, minimum, maximum)
            )
        if set(seen) != set(range(count)):
            raise RuntimeError(f"{name} only hit profiles {sorted(seen)}; increase --batches")
        print(f"{name}: profile counts {dict(sorted(seen.items()))}")
        return rows
    finally:
        model.deactivate()
        MODULE_REGISTRY.unregister(model.name)


def _validate(
    eager, model, batches, name: str, backend: TensorRTBackend | None = None
) -> tuple[float, float, list[int]]:
    minimums, maximums, profiles = [], [], []
    for batch in batches:
        valid = batch["attention_mask"].bool()
        expected = eager(**batch)[valid]
        actual = model(**batch)[valid]
        if backend is not None:
            context = backend._context
            if context is None:
                raise RuntimeError(f"{name} did not activate a TensorRT execution context")
            profiles.append(context.active_optimization_profile)
        minimums.append(cosine_similarity(expected, actual, dim=-1).amin())
        maximums.append((expected - actual).abs().amax())
    minimum = float(torch.stack(minimums).amin())
    if not minimum >= MIN_COSINE:
        size = batches[0]["input_ids"].shape[0]
        raise RuntimeError(f"{name}, batch={size}: min cosine {minimum:.6f} < {MIN_COSINE:.2f}")
    return minimum, float(torch.stack(maximums).amax()), profiles


def _row(name, size, batches, elapsed, baselines, build=0.0, cosine=1.0, error=0.0) -> tuple:
    total = elapsed.sum()
    valid_tokens = int(torch.stack([batch["attention_mask"].sum() for batch in batches]).sum())
    p50, p90, p99 = np.percentile(elapsed * 1000, [50, 90, 99])
    return (
        name,
        size,
        p50,
        p90,
        p99,
        size * len(batches) / total,
        valid_tokens / total,
        *(baseline.sum() / total for baseline in baselines),
        build,
        cosine,
        error,
    )


if __name__ == "__main__":
    main()
