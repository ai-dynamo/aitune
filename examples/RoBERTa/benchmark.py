# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark RoBERTa backends across the FiQA sequence-length sweep."""

import argparse
import hashlib
import importlib.metadata
import json
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import onnxruntime as ort
import torch
from generator import DATA_PATH, MODEL_ID, REVISION, TOKEN_LENGTHS, FiQABatches
from tabulate import tabulate
from tune import BATCH_SIZE, ONNX_BACKENDS, RoBERTa, configure_precision, get_backend

from aitune.torch import LocalTorchStorage, Module, load
from aitune.torch.backend import ONNXRuntimeBackend, TensorRTBackend, TensorRTProfile
from aitune.torch.module import onnx_checkpoint_placeholder
from aitune.torch.module_registry import MODULE_REGISTRY

BASELINE = "ait-ort-cuda"
WARMUP_CALLS = 4
Batch = dict[str, torch.Tensor]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Path for the benchmark results JSON.")
    parser.add_argument("--name", help="Name of the benchmark run.")
    parser.add_argument("--git-sha", help="Commit used for the benchmark.")
    parser.add_argument("--repeats", type=int, default=10, help="Timed calls per sequence length (default: 10).")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--backend", choices=ONNX_BACKENDS, help="Benchmark one backend.")
    mode.add_argument("--merge", nargs="+", type=Path, metavar="REPORT", help="Combine per-backend benchmark reports.")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}; choose a new --output")
    if args.merge is not None:
        _write_report(args.output, _merge_reports(args.merge))
        return
    _check_backend_args(args, parser)

    configure_precision()
    generator = FiQABatches()
    batches = {width: generator.fixed_batch(BATCH_SIZE, width) for width in TOKEN_LENGTHS}
    storage = LocalTorchStorage(base_folder=args.checkpoints)
    eager = RoBERTa().eval().to("cuda")
    probes = (TOKEN_LENGTHS[0], TOKEN_LENGTHS[-1])
    reference = {width: eager(**batches[width])[0, (0, -1)].float() for width in probes}
    del eager
    print(f"START {args.backend}", flush=True)
    cases, metadata = _replay(args.backend, batches, args.repeats, storage, reference)
    report = {
        "name": args.name,
        "git_sha": args.git_sha,
        "created_at": datetime.now(UTC).isoformat(),
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "packages": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "tensorrt", "aitune")
        },
        "cuda": torch.version.cuda,
        "onnxruntime": ort.__version__,
        "model": MODEL_ID,
        "revision": REVISION,
        "precision": "FP16 weights and logits; integer inputs",
        "baseline": BASELINE if args.backend == BASELINE else None,
        "repeats": args.repeats,
        "warmup_per_length": WARMUP_CALLS,
        "sequence_lengths": list(TOKEN_LENGTHS),
        "corpus_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "backends": {args.backend: metadata},
        "cases": cases,
    }
    _write_report(args.output, report)


def _check_backend_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    for option, value in (
        ("--checkpoints", args.checkpoints),
        ("--name", args.name),
        ("--git-sha", args.git_sha),
    ):
        if value is None:
            parser.error(f"{option} is required with --backend")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not (args.checkpoints / f"{args.backend}.ait").is_file():
        parser.error(f"missing {args.backend}.ait in {args.checkpoints}; run tune.py first")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")


def _merge_reports(paths: list[Path]) -> dict:
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    shared = reports[0].keys() - {"created_at", "baseline", "backends", "cases"}
    for path, report in zip(paths, reports, strict=True):
        if any(report[key] != reports[0][key] for key in shared):
            raise ValueError(f"{path} does not match the first benchmark report")
    names = [name for report in reports for name in report["backends"]]
    if sorted(names) != sorted(ONNX_BACKENDS):
        raise ValueError("Expected exactly one result for each configured backend")
    return reports[0] | {
        "created_at": datetime.now(UTC).isoformat(),
        "baseline": BASELINE,
        "backends": {name: metadata for report in reports for name, metadata in report["backends"].items()},
        "cases": [case for report in reports for case in report["cases"]],
    }


def _write_report(output: Path, report: dict) -> None:
    cases = report["cases"]
    if report["baseline"] is not None:
        rates = {case["sequence_length"]: case["samples_per_second"] for case in cases if case["backend"] == BASELINE}
        for case in cases:
            case["speedup_vs_ort"] = case["samples_per_second"] / rates[case["sequence_length"]]
    bucket_rows = []
    for name, metadata in report["backends"].items():
        if "actual_profiles" in metadata:
            metadata["buckets"] = _summarize_buckets(name, metadata["actual_profiles"], cases)
            bucket_rows.extend(metadata["buckets"])
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(payload)
    print(tabulate(_summarize_backends(cases), headers="keys", floatfmt=".2f"))
    if bucket_rows:
        print(tabulate(bucket_rows, headers="keys", floatfmt=".2f"))
    print(f"Results: {output}")


def _replay(
    name: str,
    batches: dict[int, Batch],
    repeats: int,
    storage: LocalTorchStorage,
    reference: dict[int, torch.Tensor],
) -> tuple[list[dict], dict]:
    start = perf_counter()
    module = None
    try:
        loaded = load(onnx_checkpoint_placeholder(), f"{name}.ait", storage=storage)
        if not isinstance(loaded, Module):
            raise RuntimeError(f"{name}.ait did not load a tuned module")
        module = loaded
        selected = get_backend(module)
        expected = ONNXRuntimeBackend if name == BASELINE else TensorRTBackend
        if not isinstance(selected, expected):
            raise RuntimeError(f"{name}.ait did not load {expected.__name__}")
        backend = selected if isinstance(selected, TensorRTBackend) else None
        report: dict = {"load_seconds": perf_counter() - start}
        report["min_probe_cosine"] = _check_outputs(name, module, batches, reference)
        cases = []
        for width, batch in batches.items():
            case = _benchmark(name, module, batch, width, repeats)
            if backend is not None:
                context = backend._context
                if context is None:
                    raise RuntimeError("TensorRT execution context is inactive")
                case["profile_usage"] = context.active_optimization_profile
            cases.append(case)
        if backend is not None:
            report["actual_profiles"] = [
                TensorRTProfile.profile_to_dict(profile) for profile in backend._trt_optimization_profiles
            ]
        return cases, report
    finally:
        if module is not None:
            module.deactivate()
            MODULE_REGISTRY.unregister(module.name)


def _check_outputs(
    name: str, run: Callable[..., torch.Tensor], batches: dict[int, Batch], reference: dict[int, torch.Tensor]
) -> float:
    minimum = 1.0
    for width, expected in reference.items():
        logits = run(**batches[width])
        if logits.dtype != torch.float16 or logits.shape != (BATCH_SIZE, width, 50265):
            raise RuntimeError(f"{name} returned unexpected logits at length {width}: {logits.shape}, {logits.dtype}")
        cosine = float(torch.nn.functional.cosine_similarity(logits[0, (0, -1)].float(), expected).amin())
        if not cosine >= 0.99:
            raise RuntimeError(f"{name} differs from eager at length {width}: cosine {cosine:.6f}")
        minimum = min(minimum, cosine)
    return minimum


def _benchmark(name: str, run: Callable[..., torch.Tensor], batch: Batch, width: int, repeats: int) -> dict:
    for _ in range(WARMUP_CALLS):
        run(**batch)
    torch.cuda.synchronize()

    latencies = []
    for _ in range(repeats):
        start: float = perf_counter()
        run(**batch)
        torch.cuda.synchronize()
        latencies.append(perf_counter() - start)
    milliseconds = torch.tensor(latencies, dtype=torch.float64).mul(1000)
    p50, p90, p99 = milliseconds.quantile(torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64)).tolist()
    rate = BATCH_SIZE * repeats / sum(latencies)
    return {
        "backend": name,
        "batch_size": BATCH_SIZE,
        "sequence_length": width,
        "p50_ms": p50,
        "p90_ms": p90,
        "p99_ms": p99,
        "samples_per_second": rate,
        "tokens_per_second": width * rate,
        "latencies_ms": milliseconds.tolist(),
    }


def _summarize_buckets(name: str, profiles: list[dict], cases: list[dict]) -> list[dict]:
    measured = {(case["backend"], case["sequence_length"]): case for case in cases}
    buckets = []
    next_width = TOKEN_LENGTHS.start
    for index, profile in enumerate(profiles):
        low, opt, high = (shape[1] for shape in profile["input_input_ids"])
        if low != next_width or not low <= opt <= high < TOKEN_LENGTHS.stop:
            raise RuntimeError(f"{name} profile {index} has an unexpected sequence range: {low}-{high}")
        elapsed_ms = baseline_ms = 0.0
        calls = 0
        for width in range(low, high + 1):
            case = measured[name, width]
            if case["profile_usage"] != index:
                raise RuntimeError(f"{name} length {width} used profile {case['profile_usage']}, expected {index}")
            elapsed_ms += sum(case["latencies_ms"])
            baseline_case = measured.get((BASELINE, width))
            if baseline_case is not None:
                baseline_ms += sum(baseline_case["latencies_ms"])
            calls += len(case["latencies_ms"])
        bucket = {
            "backend": name,
            "min_length": low,
            "midpoint": opt if len(profiles) > 1 else (low + high) // 2,
            "max_length": high,
            "samples_per_second": 1000 * BATCH_SIZE * calls / elapsed_ms,
        }
        if baseline_ms:
            bucket["speedup_vs_ort"] = baseline_ms / elapsed_ms
        buckets.append(bucket)
        next_width = high + 1
    if next_width != TOKEN_LENGTHS.stop:
        raise RuntimeError(f"{name} profiles do not cover all benchmark lengths")
    return buckets


def _summarize_backends(cases: list[dict]) -> list[dict]:
    summary = []
    for name in dict.fromkeys(case["backend"] for case in cases):
        latencies = []
        for case in cases:
            if case["backend"] == name:
                latencies.extend(case["latencies_ms"])
        summary.append({
            "backend": name,
            "p50_ms": float(torch.tensor(latencies, dtype=torch.float64).quantile(0.5)),
            "samples_per_second": 1000 * BATCH_SIZE * len(latencies) / sum(latencies),
        })
    return summary


if __name__ == "__main__":
    main()
