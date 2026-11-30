# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot ModernBERT throughput at the measured TensorRT bucket edges."""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Path to benchmark.py's results.json.")
    parser.add_argument("--output", type=Path, help="Output image path (default: next to the results file).")
    parser.add_argument("--log-y", action="store_true", help="Use a logarithmic throughput axis.")
    args = parser.parse_args()

    series: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)
    try:
        report = json.loads(args.results.read_text(encoding="utf-8"))
        edges = sorted(set(report["bucket_edges"]))
        for case in report["cases"]:
            if (edge := case["sequence_length"]) is None:
                continue
            rates = series[case["backend"], case["batch_size"]]
            rate = case["samples_per_second"]
            label = f"{case['backend']}, batch {case['batch_size']}, edge {edge}"
            if edge in rates or edge not in edges or not isfinite(rate) or rate <= 0:
                raise ValueError(f"Invalid or duplicate bucket-edge measurement: {label}")
            rates[edge] = rate
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"Could not read {args.results}: {exc}")
    if not series:
        parser.error("No fixed bucket-edge results found; run benchmark.py first.")

    backends = sorted({backend for backend, _ in series})
    batches = sorted({batch for _, batch in series})
    line_styles = ("-", "--", ":", "-.")
    if len(backends) > 10 or len(batches) > len(line_styles):
        parser.error("The plot supports up to 10 backend colors and 4 batch size line styles.")
    palette = (
        "tab:blue",
        "tab:orange",
        "tab:green",
        "tab:red",
        "tab:purple",
        "tab:brown",
        "tab:pink",
        "tab:gray",
        "tab:olive",
        "tab:cyan",
    )
    colors = dict(zip(backends, palette, strict=False))
    styles = dict(zip(batches, line_styles, strict=False))

    figure = Figure(figsize=(13, 6), layout="constrained")
    ax = figure.subplots()
    for (backend, batch), rates in sorted(series.items()):
        ax.plot(
            range(len(edges)),
            [rates.get(edge, float("nan")) for edge in edges],
            color=colors[backend],
            linestyle=styles[batch],
            marker="o",
            markersize=3,
        )
    ax.set_xticks(range(len(edges)), [str(edge) for edge in edges])
    ax.set(
        xlabel="Bucket edge (tokens; equally spaced)",
        ylabel="Throughput (seq/s)",
        title="ModernBERT throughput at bucket edges",
        yscale="log" if args.log_y else "linear",
    )
    ax.grid(axis="y", which="both", alpha=0.25)
    backend_legend = ax.legend(
        handles=[Line2D([], [], color=color, label=name) for name, color in colors.items()],
        title="Backend",
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
    )
    ax.add_artist(backend_legend)
    ax.legend(
        handles=[Line2D([], [], color="black", linestyle=style, label=str(batch)) for batch, style in styles.items()],
        title="Batch size",
        loc="upper left",
        bbox_to_anchor=(1.01, 0.72),
    )

    suffix = "-log" if args.log_y else ""
    output = args.output or args.results.with_name(f"bucket-throughput{suffix}.png")
    figure.savefig(output, dpi=160, bbox_inches="tight", bbox_extra_artists=[backend_legend])
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
