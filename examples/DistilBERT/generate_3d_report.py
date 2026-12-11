# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate a standalone 3D report from saved DistilBERT benchmark runs."""

import argparse
import json
from math import ceil, isfinite
from pathlib import Path

BATCH_SIZES = (2, 4, 8, 16, 32)
PROFILE_COUNTS = (4, 8, 16)
EXAMPLE_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name",
        default="bench",
        help="Base name of the benchmark runs (default: bench).",
    )
    parser.add_argument(
        "--checkpoints", type=Path, default=EXAMPLE_DIR / "checkpoints", help="Directory containing the benchmark runs."
    )
    parser.add_argument("--output", type=Path, help="Output HTML (default: distilbert-3d-report.html in checkpoints).")
    parser.add_argument("--full-precision", action="store_true", help="Keep full measurement precision in the HTML.")
    args = parser.parse_args()

    output = args.output or args.checkpoints / "distilbert-3d-report.html"
    if output.exists():
        parser.error(f"{output} already exists; choose a different --output.")
    try:
        data = _read_runs(args.checkpoints, name=args.name, full_precision=args.full_precision)
        template = (EXAMPLE_DIR / "report_3d.html").read_text(encoding="utf-8")
        payload = json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
        html = template.replace("<!-- BENCHMARK_DATA -->", payload)
        with output.open("x", encoding="utf-8") as stream:
            stream.write(html)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"Saved {output}")


def _read_runs(checkpoints: Path, *, name: str, full_precision: bool) -> dict:
    runs = {}
    lengths = None
    gpu = None
    for profiles in PROFILE_COUNTS:
        runs[profiles] = {}
        for batch in BATCH_SIZES:
            path = checkpoints / f"bench_{name}_{profiles}_buckets_{batch}" / "results.json"
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
                report_lengths = report["sequence_lengths"]
                report_gpu = report["gpu"]
                if lengths is None:
                    _check_sweep(report_lengths, report_gpu)
                    lengths, gpu = report_lengths, report_gpu
                if report_lengths != lengths or report_gpu != gpu:
                    raise ValueError("Sequence lengths and GPU must match across reports.")
                runs[profiles][batch] = _read_points(report["cases"], profiles, batch, lengths)
            except (OSError, KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"Could not read {path}: {exc}") from exc

    points = []
    for batches in runs.values():
        for series in batches.values():
            for measurements in series.values():
                points.extend(measurements)
    latency, throughput = zip(*points, strict=True)
    min_latency = min(latency)
    if not full_precision:
        _round_points(runs)
    return {
        "lengths": lengths,
        "runs": runs,
        "gpu": gpu,
        "runCount": sum(map(len, runs.values())),
        "latencyRange": [0.5 if min_latency > 0.5 else min_latency / 2, max(52, ceil(max(latency) * 1.05))],
        "throughputRange": [0, max(26000, 1000 * ceil(max(throughput) * 1.05 / 1000))],
    }


def _round_points(runs: dict[int, dict[int, dict[str, list[tuple[float, float]]]]]) -> None:
    for batches in runs.values():
        for series in batches.values():
            for measurements in series.values():
                measurements[:] = [(round(latency, 2), round(throughput, 2)) for latency, throughput in measurements]


def _check_sweep(lengths: list[int], gpu: str) -> None:
    if not isinstance(gpu, str) or not gpu:
        raise ValueError("Missing GPU name.")
    if len(lengths) < 2 or any(type(length) is not int for length in lengths):
        raise ValueError("Expected at least two integer sequence lengths.")
    if lengths[0] < 1 or lengths != list(range(lengths[0], lengths[-1] + 1)):
        raise ValueError("Sequence lengths must be positive and consecutive.")


def _read_points(
    cases: list[dict], profiles: int, batch: int, lengths: list[int]
) -> dict[str, list[tuple[float, float]]]:
    kinds = {
        "trt-default": "default",
        f"trt-linear-{profiles}": "linear",
        f"trt-log-{profiles}": "log",
        "ait-ort-cuda": "onnx",
    }
    by_kind: dict[str, dict[int, tuple[float, float]]] = {kind: {} for kind in kinds.values()}
    for case in cases:
        if (kind := kinds.get(case["backend"])) is None:
            continue
        length = case["sequence_length"]
        points = by_kind[kind]
        latency, throughput = case["p50_ms"], case["samples_per_second"]
        valid_values = isfinite(latency) and latency > 0 and isfinite(throughput) and throughput > 0
        if case["batch_size"] != batch or length in points or not valid_values:
            raise ValueError(f"Invalid or duplicate measurement for {kind}, batch {batch}, length {length}.")
        points[length] = (latency, throughput)

    series = {}
    for kind, points in by_kind.items():
        if points.keys() != set(lengths):
            raise ValueError(f"Expected one measurement per sequence length for {kind}, batch {batch}.")
        series[kind] = [points[length] for length in lengths]
    return series


if __name__ == "__main__":
    main()
