# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot DistilBERT throughput against latency across batch sizes."""

import argparse
import json
from math import isfinite
from pathlib import Path

from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

BATCH_SIZES = (2, 4, 8, 16, 32)
MARKERS = ("o", "s", "^", "D", "P")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoints",
        type=Path,
        default=Path(__file__).resolve().parent / "checkpoints",
        help="Directory containing the bench_bench_* benchmark runs.",
    )
    parser.add_argument("--profiles", type=int, choices=(4, 8, 16), default=4, help="TensorRT profile count.")
    parser.add_argument("--seq-len", type=int, default=100, help="Sequence length to plot.")
    parser.add_argument("--output-dir", type=Path, help="Directory for the plots (default: the checkpoints directory).")
    args = parser.parse_args()
    if args.seq_len <= 0:
        parser.error("--seq-len must be a positive integer.")

    output_dir = args.output_dir or args.checkpoints
    base = f"throughput-vs-latency-{args.profiles}-profiles-seq-{args.seq_len}"
    outputs = [output_dir / f"{base}{extension}" for extension in (".svg", ".png")]
    for output in outputs:
        if output.exists():
            parser.error(f"{output} already exists; choose an empty --output-dir.")

    styles = {
        "trt-default": ("TensorRT Default (1 profile)", "#315eab"),
        f"trt-linear-{args.profiles}": ("TensorRT Linear", "#13805d"),
        f"trt-log-{args.profiles}": ("TensorRT Log", "#b34b23"),
        "ait-ort-cuda": ("AITune ONNX Runtime CUDA", "#636769"),
    }
    try:
        measurements = _read_measurements(args.checkpoints, args.profiles, args.seq_len, tuple(styles))
        with rc_context({"svg.fonttype": "none"}):
            figure = _plot(measurements, styles, args.profiles, args.seq_len)
            for output in outputs:
                with output.open("xb") as stream:
                    figure.savefig(stream, format=output.suffix[1:], dpi=160)
                print(f"Saved {output}")
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


def _read_measurements(
    checkpoints: Path, profiles: int, seq_len: int, backends: tuple[str, ...]
) -> dict[int, dict[str, tuple[float, float]]]:
    measurements = {}
    for batch in BATCH_SIZES:
        path = checkpoints / f"bench_bench_{profiles}_buckets_{batch}" / "results.json"
        try:
            report = json.loads(path.read_text(encoding="utf-8"))
            measurements[batch] = _read_batch(report["cases"], batch, seq_len, backends)
        except (OSError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Could not read {path}: {exc}") from exc
    return measurements


def _read_batch(
    cases: list[dict], batch: int, seq_len: int, backends: tuple[str, ...]
) -> dict[str, tuple[float, float]]:
    points = {}
    for case in cases:
        if case["sequence_length"] != seq_len or case["batch_size"] != batch:
            continue
        backend = case["backend"]
        if backend not in backends:
            continue
        latency, throughput = case["p50_ms"], case["samples_per_second"]
        if backend in points or not (isfinite(latency) and latency > 0 and isfinite(throughput) and throughput > 0):
            raise ValueError(
                f"Invalid or duplicate measurement for {backend}, batch size {batch}, sequence length {seq_len}"
            )
        points[backend] = latency, throughput
    if missing := sorted(set(backends) - points.keys()):
        raise ValueError(
            f"Missing measurements for batch size {batch}, sequence length {seq_len}: {', '.join(missing)}"
        )
    return points


def _plot(
    measurements: dict[int, dict[str, tuple[float, float]]],
    styles: dict[str, tuple[str, str]],
    profiles: int,
    seq_len: int,
) -> Figure:
    figure = Figure(figsize=(10, 5.5), facecolor="#fbf9f1")
    ax = figure.subplots()
    figure.subplots_adjust(left=0.10, right=0.72, bottom=0.13, top=0.84)
    figure.suptitle("DistilBERT throughput vs. latency", fontsize=19, fontweight="bold", color="#193328")
    ax.set_title(f"{profiles}-profile sweep | Sequence length: {seq_len} tokens", loc="left", color="#395249")
    for backend, (label, color) in styles.items():
        x, y = zip(*(measurements[batch][backend] for batch in BATCH_SIZES), strict=True)
        ax.plot(x, y, color=color, label=label, linewidth=1.6)
        for latency, throughput, marker in zip(x, y, MARKERS, strict=True):
            ax.plot(
                latency,
                throughput,
                marker=marker,
                color=color,
                markersize=7,
                markeredgecolor="white",
                markeredgewidth=0.6,
            )
    ax.set(xlabel="Median batch latency (ms)", ylabel="Throughput (sequences/s)")
    ax.set_axisbelow(True)
    ax.grid(color="#e1e7de")
    ax.spines[["top", "right"]].set_visible(False)
    ax.add_artist(ax.legend(title="Backend", loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False))
    ax.legend(
        handles=[
            Line2D([], [], color="#193328", linestyle="none", marker=marker, label=str(batch))
            for batch, marker in zip(BATCH_SIZES, MARKERS, strict=True)
        ],
        title="Batch size",
        loc="upper left",
        bbox_to_anchor=(1.01, 0.62),
        frameon=False,
    )
    return figure


if __name__ == "__main__":
    main()
