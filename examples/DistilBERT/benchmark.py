# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark DistilBERT backends across the FiQA sequence-length sweep."""

import argparse
import hashlib
import importlib.metadata
import json
from collections.abc import Callable
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import onnxruntime as ort
import torch
from generator import DATA_PATH, MODEL_ID, REVISION, TOKEN_LENGTHS, TRT_DEFAULT, FiQABatches, pad_batch, pad_trt_default
from tabulate import tabulate
from tune import BACKENDS_CONFIG, STATIC_WIDTHS, configure_precision, get_backend

from aitune.torch import LocalTorchStorage, Module, load
from aitune.torch.backend import ONNXRuntimeBackend, TensorRTBackend, TensorRTProfile
from aitune.torch.module import onnx_checkpoint_placeholder
from aitune.torch.module_registry import MODULE_REGISTRY

BASELINE = "ait-ort-cuda"
WARMUP_CALLS = 4
DEFAULT_REPEATS = 12
Batch = dict[str, torch.Tensor]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Path for the benchmark results JSON.")
    parser.add_argument("--name", help="Name of the benchmark run.")
    parser.add_argument("--git-sha", help="Commit used for the benchmark.")
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"Timed calls per sequence length (default: {DEFAULT_REPEATS}).",
    )
    parser.add_argument("--warmup", type=int, default=WARMUP_CALLS, help="Warm-up calls per sequence length.")
    parser.add_argument("--pad-multiple", type=int, choices=(1, 2, 4), default=1, help="Round input widths up.")
    parser.add_argument(
        "--sequence-lengths", type=int, nargs="+", help="Benchmark only these original sequence lengths."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--backend", type=str, help="Benchmark one backend.")
    mode.add_argument("--merge", nargs="+", type=Path, metavar="REPORT", help="Combine per-backend benchmark reports.")
    parser.add_argument("--trt-timings", action="store_true", help="Enable TensorRT timing measurements.")
    parser.add_argument("--backend-cfg-name", type=str, required=True, help="Profile configuration name.")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for tuning.")

    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}; choose a new --output")
    batch_size = args.batch_size
    if batch_size <= 0:
        parser.error("--batch-size must be positive")
    available_backends = BACKENDS_CONFIG.get(args.backend_cfg_name)
    if available_backends is None:
        parser.error(
            f"backend configuration '{args.backend_cfg_name}' is not available, available configurations: {list(BACKENDS_CONFIG.keys())}"
        )
    if args.merge is not None:
        _write_report(args.output, _merge_reports(args.merge, args.backend_cfg_name), args.batch_size)
        return
    if args.backend not in available_backends and args.backend not in STATIC_WIDTHS:
        parser.error(
            f"backend '{args.backend}' is not available in configuration '{args.backend_cfg_name}', available backends: {available_backends}"
        )

    _check_backend_args(args, parser)

    static_width = STATIC_WIDTHS.get(args.backend)
    lengths = sorted(set(args.sequence_lengths or ([static_width] if static_width is not None else TOKEN_LENGTHS)))
    configure_precision()
    generator = FiQABatches()
    batches = {
        width: pad_batch(generator.fixed_batch(batch_size, width), width + (-width % args.pad_multiple))
        for width in lengths
    }
    storage = LocalTorchStorage(base_folder=args.checkpoints)
    print(f"START {args.backend} @ {datetime.now(UTC).isoformat()}", flush=True)
    cases, metadata = _replay(
        args.backend,
        batches,
        args.repeats,
        args.warmup,
        storage,
        batch_size,
        args.trt_timings,
        allow_unsupported_widths=args.pad_multiple > 1,
    )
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
        "warmup_per_length": args.warmup,
        "pad_multiple": args.pad_multiple,
        "timing": {"tensorrt": "cuda_events" if args.trt_timings else "wall_clock", "onnxruntime": "wall_clock"},
        "sequence_lengths": lengths,
        "corpus_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "backends": {args.backend: metadata},
        "cases": cases,
    }
    _write_report(args.output, report, batch_size)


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
    if args.warmup < 0:
        parser.error("--warmup must be non-negative")
    if any(width not in TOKEN_LENGTHS for width in args.sequence_lengths or []):
        parser.error(f"--sequence-lengths must be in {TOKEN_LENGTHS.start}–{TOKEN_LENGTHS[-1]}")
    if (width := STATIC_WIDTHS.get(args.backend)) is not None and (
        args.pad_multiple != 1 or (args.sequence_lengths and set(args.sequence_lengths) != {width})
    ):
        parser.error(f"{args.backend} requires unpadded inputs of exactly {width} tokens")
    if not (args.checkpoints / f"{args.backend}.ait").is_file():
        parser.error(f"missing {args.backend}.ait in {args.checkpoints}; run tune.py first")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")


def _merge_reports(paths: list[Path], backend_cfg_name: str) -> dict:
    paths = [path for path in paths if path.exists()]
    if not paths:
        raise ValueError("No benchmark reports found")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    shared = reports[0].keys() - {
        "created_at",
        "baseline",
        "backends",
        "cases",
        "excluded_sequence_lengths",
        "sequence_lengths",
    }
    for path, report in zip(paths, reports, strict=True):
        if report.get("timing") != reports[0].get("timing") or any(report[key] != reports[0][key] for key in shared):
            raise ValueError(f"{path} does not match the first benchmark report")
    names = [name for report in reports for name in report["backends"]]
    if any(name not in BACKENDS_CONFIG[backend_cfg_name] and name not in STATIC_WIDTHS for name in names):
        raise ValueError(f"Unexpected backend names: {names}")
    return reports[0] | {
        "created_at": datetime.now(UTC).isoformat(),
        "baseline": BASELINE if BASELINE in names else None,
        "sequence_lengths": sorted({width for report in reports for width in report["sequence_lengths"]}),
        "backends": {name: metadata for report in reports for name, metadata in report["backends"].items()},
        "cases": [case for report in reports for case in report["cases"]],
    }


def _write_report(output: Path, report: dict, batch_size: int) -> None:
    cases = report["cases"]
    excluded = {
        length
        for metadata in report["backends"].values()
        for length in metadata.get("unsupported_sequence_lengths", [])
    }
    summary_lengths = [length for length in report["sequence_lengths"] if length not in excluded]
    if report.get("pad_multiple", 1) > 1:
        report["excluded_sequence_lengths"] = sorted(excluded)
    if report["baseline"] is not None:
        rates = {case["sequence_length"]: case["samples_per_second"] for case in cases if case["backend"] == BASELINE}
        for case in cases:
            if case["sequence_length"] in rates:
                case["speedup_vs_ort"] = case["samples_per_second"] / rates[case["sequence_length"]]
    bucket_rows = []
    for name, metadata in report["backends"].items():
        if "actual_profiles" in metadata:
            metadata["buckets"] = _summarize_buckets(
                name, metadata["actual_profiles"], cases, summary_lengths, batch_size
            )
            bucket_rows.extend(metadata["buckets"])
    payload = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as file:
        file.write(payload)
    summary_cases = [case for case in cases if case["sequence_length"] not in excluded]
    print(tabulate(_summarize_backends(summary_cases, batch_size), headers="keys", floatfmt=".2f"))
    if bucket_rows:
        print(tabulate(bucket_rows, headers="keys", floatfmt=".2f"))
    print(f"Results: {output}")


def _replay(
    name: str,
    batches: dict[int, Batch],
    repeats: int,
    warmup: int,
    storage: LocalTorchStorage,
    batch_size: int,
    trt_timings: bool = False,
    *,
    allow_unsupported_widths: bool = False,
) -> tuple[list[dict], dict]:
    start = perf_counter()
    module = None
    try:
        print(f"Loading {storage._get_target_folder_path(Path(name))}", flush=True)
        loaded = load(onnx_checkpoint_placeholder(), f"{name}.ait", storage=storage)
        if not isinstance(loaded, Module):
            raise RuntimeError(f"{name}.ait did not load a tuned module")
        module = loaded
        selected = get_backend(module)
        expected = ONNXRuntimeBackend if name == BASELINE else TensorRTBackend
        if not isinstance(selected, expected):
            raise RuntimeError(f"{name}.ait did not load {expected.__name__}")
        backend = selected if isinstance(selected, TensorRTBackend) else None
        unsupported: list[int] = []
        report: dict = {"load_seconds": perf_counter() - start, "unsupported_sequence_lengths": unsupported}
        if backend is not None:
            report["actual_profiles"] = [
                TensorRTProfile.profile_to_dict(profile) for profile in backend._trt_optimization_profiles
            ]
        width_ranges = [
            (shapes[0][1], shapes[2][1])
            for shapes in (profile["input_input_ids"] for profile in report.get("actual_profiles", []))
        ]
        cases = []
        for width, batch in batches.items():
            if name == TRT_DEFAULT:
                batch = pad_trt_default(batch)
            padded_width = batch["input_ids"].shape[1]
            if (
                allow_unsupported_widths
                and width_ranges
                and not any(low <= padded_width <= high for low, high in width_ranges)
            ):
                unsupported.append(width)
                continue
            case = _benchmark(name, module, batch, width, repeats, warmup, batch_size, backend, trt_timings)
            case["padded_sequence_length"] = padded_width
            if backend is not None:
                context = backend._context
                if context is None:
                    raise RuntimeError("TensorRT execution context is inactive")
                case["profile_usage"] = context.active_optimization_profile
            cases.append(case)
        return cases, report
    finally:
        if module is not None:
            module.deactivate()
            MODULE_REGISTRY.unregister(module.name)


def _benchmark(
    name: str,
    run: Callable[..., torch.Tensor],
    batch: Batch,
    width: int,
    repeats: int,
    warmup: int,
    batch_size: int,
    backend: TensorRTBackend | None,
    trt_timings: bool = False,
) -> dict:
    for _ in range(warmup):
        run(**batch)

    @contextmanager
    def timing(latencies_ms: list):
        start = perf_counter()
        yield
        elapsed = (perf_counter() - start) * 1000
        latencies_ms.append(elapsed)

    if backend is not None and trt_timings:
        print("Using TensorRT timings")

        @contextmanager
        def timing(latencies_ms: list):
            yield
            latencies_ms.append(backend._last_inference_ms)

    latencies_ms: list[float] = []
    for _ in range(repeats):
        with timing(latencies_ms):
            run(**batch)

    milliseconds = torch.tensor(latencies_ms, dtype=torch.float64)
    p50, p90, p95, p99 = milliseconds.quantile(torch.tensor([0.5, 0.9, 0.95, 0.99], dtype=torch.float64)).tolist()
    rate = 1000 * batch_size * repeats / sum(latencies_ms)
    return {
        "backend": name,
        "batch_size": batch_size,
        "sequence_length": width,
        "p50_ms": p50,
        "p90_ms": p90,
        "p95_ms": p95,
        "p99_ms": p99,
        "samples_per_second": rate,
        "tokens_per_second": width * rate,
        "latencies_ms": milliseconds.tolist(),
    }


def _summarize_buckets(
    name: str, profiles: list[dict], cases: list[dict], sequence_lengths: list[int], batch_size: int
) -> list[dict]:
    measured = {(case["backend"], case["sequence_length"]): case for case in cases}
    buckets = []
    for index, profile in enumerate(profiles):
        low, opt, high = (shape[1] for shape in profile["input_input_ids"])
        elapsed_ms = baseline_ms = 0.0
        calls = 0
        for width in sequence_lengths:
            case = measured.get((name, width))
            if case is None or case["profile_usage"] != index:
                continue
            elapsed_ms += sum(case["latencies_ms"])
            baseline_case = measured.get((BASELINE, width))
            if baseline_case is not None:
                baseline_ms += sum(baseline_case["latencies_ms"])
            calls += len(case["latencies_ms"])
        if not calls:
            continue
        bucket = {
            "backend": name,
            "min_length": low,
            "midpoint": opt,
            "max_length": high,
            "samples_per_second": 1000 * batch_size * calls / elapsed_ms,
        }
        if baseline_ms:
            bucket["speedup_vs_ort"] = baseline_ms / elapsed_ms
        buckets.append(bucket)
    return buckets


def _summarize_backends(cases: list[dict], batch_size: int) -> list[dict]:
    summary = []
    for name in dict.fromkeys(case["backend"] for case in cases):
        latencies = []
        for case in cases:
            if case["backend"] == name:
                latencies.extend(case["latencies_ms"])
        summary.append({
            "backend": name,
            "p50_ms": float(torch.tensor(latencies, dtype=torch.float64).quantile(0.5)),
            "samples_per_second": 1000 * batch_size * len(latencies) / sum(latencies),
        })
    return summary


if __name__ == "__main__":
    main()
