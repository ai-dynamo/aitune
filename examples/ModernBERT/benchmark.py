# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Replay seeded FiQA batches through eager, Inductor, and saved TensorRT engines."""

import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import torch
from generator import COUNTS, DATA_PATH, EDGES, TOKENIZER_REPO, TOKENIZER_REVISION, FiQABatchGenerator
from tabulate import tabulate
from tune import BACKENDS, BATCH_SIZES, ModernBERT, configure_precision, get_backend, gpu_batch, validate

from aitune.torch import LocalTorchStorage, Module, load
from aitune.torch.backend import TensorRTBackend, TensorRTProfile
from aitune.torch.module import onnx_checkpoint_placeholder
from aitune.torch.module_registry import MODULE_REGISTRY


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Path for the benchmark results JSON.")
    parser.add_argument("--batches", type=int, default=128, help="Number of measured batches per batch size.")
    parser.add_argument("--seed", type=int, default=701, help="Replay seed; must differ from tuning seed 0.")
    args = parser.parse_args()
    if args.batches < 1 or args.seed == 0:
        parser.error("--batches must be positive and --seed must differ from tuning seed 0")
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}; choose a new --output")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")
    for name in BACKENDS:
        if not (args.checkpoints / f"{name}.ait").is_file():
            parser.error(f"missing {name}.ait in {args.checkpoints}; run tune.py first")

    configure_precision()
    eager = ModernBERT().eval().to("cuda")
    generator = FiQABatchGenerator(args.seed)
    batches = {size: [gpu_batch(generator.batch(size)) for _ in range(args.batches)] for size in BATCH_SIZES}
    storage = LocalTorchStorage(base_folder=args.checkpoints)
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "packages": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "tensorrt", "aitune")
        },
        "cuda": torch.version.cuda,
        "model": TOKENIZER_REPO,
        "revision": TOKENIZER_REVISION,
        "precision": "FP32; TF32 off; no quantization",
        "seed": args.seed,
        "measured_batches": args.batches,
        "length_edges": EDGES,
        "length_counts": COUNTS,
        "corpus_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "backends": {},
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in ("eager", "inductor", *BACKENDS):
        print(f"START {name}", flush=True)
        cases, backend_report = _replay(name, eager, batches, storage)
        report["cases"].extend(cases)
        report["backends"][name] = backend_report

    cases = report["cases"]
    rates = {(case["backend"], case["batch_size"]): case["samples_per_second"] for case in cases}
    for case in cases:
        for baseline in ("eager", "inductor"):
            case[f"speedup_vs_{baseline}"] = case["samples_per_second"] / rates[baseline, case["batch_size"]]
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _print_table(cases)
    print(f"Results: {args.output}")


def _replay(name: str, eager: ModernBERT, batches, storage: LocalTorchStorage) -> tuple[list[dict], dict]:
    start = perf_counter()
    module = None
    backend = None
    run = eager
    try:
        if name == "inductor":
            run = torch.compile(eager, backend="inductor", dynamic=True)
        elif name in BACKENDS:
            loaded = load(onnx_checkpoint_placeholder(), f"{name}.ait", storage=storage)
            if not isinstance(loaded, Module):
                raise RuntimeError(f"{name}.ait did not load a tuned module")
            module = loaded
            run = module
            backend = get_backend(module)
        load_seconds = perf_counter() - start
        _warmup(run, batches)
        report = {}
        if name == "inductor":
            report["compile_and_warmup_seconds"] = perf_counter() - start
        cases = [_benchmark(name, run, eager, requests, size, backend) for size, requests in batches.items()]
        if backend is not None:
            report["load_seconds"] = load_seconds
            _report_profiles(name, backend, cases, report)
        return cases, report
    finally:
        if module is not None:
            module.deactivate()
            MODULE_REGISTRY.unregister(module.name)


def _warmup(run, batches) -> None:
    for requests in batches.values():
        for batch in requests:
            run(**batch)
    torch.cuda.synchronize()


def _benchmark(name, run, eager, batches, size, backend: TensorRTBackend | None) -> dict:
    minimum, maximum, profiles = validate(run, eager, batches, backend)
    latencies = []
    torch.cuda.synchronize()
    for batch in batches:
        start = perf_counter()
        run(**batch)
        torch.cuda.synchronize()
        latencies.append(perf_counter() - start)
    seconds = sum(latencies)
    milliseconds = torch.tensor(latencies, dtype=torch.float64).mul(1000)
    p50, p90, p99 = milliseconds.quantile(torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64)).tolist()
    tokens = int(torch.stack([batch["attention_mask"].sum() for batch in batches]).sum())
    return {
        "backend": name,
        "batch_size": size,
        "p50_ms": p50,
        "p90_ms": p90,
        "p99_ms": p99,
        "samples_per_second": size * len(batches) / seconds,
        "tokens_per_second": tokens / seconds,
        "min_valid_token_cosine": minimum,
        "max_abs_error": maximum,
        "latencies_ms": milliseconds.tolist(),
        "profile_indices": profiles,
    }


def _report_profiles(name: str, backend: TensorRTBackend, cases: list[dict], report: dict) -> None:
    profiles = backend._trt_optimization_profiles
    report["actual_profiles"] = [TensorRTProfile.profile_to_dict(profile) for profile in profiles]
    seen: set[int] = set()
    for case in cases:
        counts = Counter(case["profile_indices"])
        seen.update(counts)
        case["profile_counts"] = [counts[index] for index in range(len(profiles))]
        print(f"{name}, batch={case['batch_size']}: profile counts {case['profile_counts']}")
    unused = sorted(set(range(len(profiles))) - seen)
    report["unused_profiles"] = unused
    if unused:
        print(f"{name}: unused profiles {unused}; no replay batch had a matching padded width")


def _print_table(cases: list[dict]) -> None:
    keys = (
        "backend",
        "batch_size",
        "p50_ms",
        "p90_ms",
        "p99_ms",
        "samples_per_second",
        "tokens_per_second",
        "speedup_vs_eager",
        "speedup_vs_inductor",
        "min_valid_token_cosine",
        "max_abs_error",
    )
    print(
        tabulate(
            [[case[key] for key in keys] for case in cases],
            headers="backend|batch|p50 ms|p90 ms|p99 ms|seq/s|valid tok/s|vs eager|vs inductor|min cosine|max abs error".split(
                "|"
            ),
            floatfmt=("", "d", ".3f", ".3f", ".3f", ".1f", ".1f", ".2f", ".2f", ".6f", ".3g"),
        )
    )


if __name__ == "__main__":
    main()
