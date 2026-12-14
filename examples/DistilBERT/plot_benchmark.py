# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Plot DistilBERT throughput, speedup, or latency by sequence length."""

import argparse
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.lines import Line2D


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Path to benchmark.py's results.json.")
    parser.add_argument("--output", type=Path, help="Output image path (default: SVG next to the results file).")
    plot_mode = parser.add_mutually_exclusive_group()
    plot_mode.add_argument("--log-y", action="store_true", help="Use a logarithmic throughput axis.")
    plot_mode.add_argument("--baseline", help="Plot speedup over this backend name on a linear axis.")
    plot_mode.add_argument("--latency", action="store_true", help="Plot median batch latency in milliseconds.")
    parser.add_argument(
        "--tokens-per-second", action="store_true", help="Plot tokens per second instead of sequences per second."
    )
    parser.add_argument(
        "--percentile", type=int, choices=(50, 90, 95), help="Plot latency speedup at this percentile with --baseline."
    )
    parser.add_argument(
        "--marker-results", type=Path, help="Overlay single-length backends using this report's baseline."
    )
    parser.add_argument("--note", help="Text to display below the plot title.")
    args = parser.parse_args()

    metric_key = _metric_key(args, parser)
    series, report, is_sweep, lengths = _read_series(args.results, metric_key, parser)
    if not series:
        parser.error("No fixed-length results found; run benchmark.py first.")
    if args.baseline:
        series = _relative_speedup(series, args, parser)
    markers = _read_markers(args, parser, metric_key, lengths)
    series.update(markers)
    marker_backends = {backend for backend, _ in markers}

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
    positions = lengths if is_sweep else range(len(lengths))
    for (backend, batch), measurements in sorted(series.items()):
        ax.plot(
            positions,
            [measurements.get(length, float("nan")) for length in lengths],
            color=colors[backend],
            linestyle=styles[batch],
            marker="o" if (backend, batch) in markers or not is_sweep else None,
            markersize=7 if (backend, batch) in markers else 3,
        )
    has_midpoints = _plot_midpoints(ax, report, colors, lengths) if is_sweep else False
    marker_lengths = {length for measurements in markers.values() for length in measurements}
    _set_sequence_ticks(ax, lengths, is_sweep, marker_lengths)
    title = "DistilBERT throughput across sequence lengths" if is_sweep else "DistilBERT throughput at bucket edges"
    title, ylabel, filename = _plot_labels(title, args)
    excluded = report.get("excluded_sequence_lengths", [])
    ax.set(
        xlim=(lengths[0], lengths[-1]) if excluded else None,
        xlabel=_xlabel(is_sweep, has_midpoints),
        ylabel=ylabel,
        title=_plot_title(title, args.note, excluded),
        yscale="log" if args.log_y else "linear",
    )
    ax.grid(axis="y", which="both", alpha=0.25)
    backend_legend = ax.legend(
        handles=[
            Line2D([], [], color=color, label=name, marker="o", linestyle="none")
            if name in marker_backends
            else Line2D([], [], color=color, label=name)
            for name, color in colors.items()
        ],
        title="Backend",
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
    )
    ax.add_artist(backend_legend)
    ax.legend(
        handles=[Line2D([], [], color="black", linestyle=style, label=str(batch)) for batch, style in styles.items()],
        title="Batch size",
        loc="lower left" if markers else "upper left",
        bbox_to_anchor=(1.01, 0 if markers else 0.72),
    )

    output = args.output or args.results.with_name(filename)
    figure.savefig(output, dpi=160, bbox_inches="tight", bbox_extra_artists=[backend_legend])
    print(f"Saved {output}")


def _metric_key(args: argparse.Namespace, parser: argparse.ArgumentParser) -> str:
    if args.percentile is not None:
        if not args.baseline or args.tokens_per_second:
            parser.error("--percentile requires --baseline and cannot be combined with --tokens-per-second.")
        return f"p{args.percentile}_ms"
    if args.latency:
        if args.tokens_per_second:
            parser.error("--latency cannot be combined with --tokens-per-second.")
        return "p50_ms"
    return "tokens_per_second" if args.tokens_per_second else "samples_per_second"


def _read_series(
    results: Path, metric_key: str, parser: argparse.ArgumentParser
) -> tuple[dict[tuple[str, int], dict[int, float]], dict, bool, list[int]]:
    series: dict[tuple[str, int], dict[int, float]] = defaultdict(dict)
    try:
        report = json.loads(results.read_text(encoding="utf-8"))
        is_sweep = "sequence_lengths" in report
        lengths = sorted(set(report["sequence_lengths" if is_sweep else "bucket_edges"]))
        for case in report["cases"]:
            if (length := case["sequence_length"]) is None:
                continue
            measurements = series[case["backend"], case["batch_size"]]
            value = case[metric_key]
            label = f"{case['backend']}, batch {case['batch_size']}, length {length}"
            if length in measurements or length not in lengths or not isfinite(value) or value <= 0:
                raise ValueError(f"Invalid or duplicate fixed-length measurement: {label}")
            measurements[length] = value
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(f"Could not read {results}: {exc}")
    return series, report, is_sweep, lengths


def _read_markers(
    args: argparse.Namespace, parser: argparse.ArgumentParser, metric_key: str, lengths: list[int]
) -> dict[tuple[str, int], dict[int, float]]:
    if args.marker_results is None:
        return {}
    if not args.baseline or args.percentile is None:
        parser.error("--marker-results requires --baseline and --percentile.")
    series, _, _, _ = _read_series(args.marker_results, metric_key, parser)
    speedups = _relative_speedup(series, args, parser)
    markers = {key: values for key, values in speedups.items() if key[0] != args.baseline}
    if not markers or any(len(values) != 1 or values.keys() - set(lengths) for values in markers.values()):
        parser.error("--marker-results must contain single-length backends within the plot range.")
    return markers


def _plot_midpoints(ax: Axes, report: dict, colors: dict[str, str], lengths: list[int]) -> bool:
    has_midpoints = False
    for backend, color in colors.items():
        for bucket in report.get("backends", {}).get(backend, {}).get("buckets", []):
            midpoint = bucket["midpoint"]
            if lengths[0] <= midpoint <= lengths[-1]:
                ax.axvline(midpoint, color=color, linestyle="--", alpha=0.45, linewidth=1, zorder=1)
                has_midpoints = True
    return has_midpoints


def _set_sequence_ticks(ax: Axes, lengths: list[int], is_sweep: bool, marker_lengths: set[int]) -> None:
    if not is_sweep:
        ax.set_xticks(range(len(lengths)), [str(length) for length in lengths])
        return
    low, high = lengths[0], lengths[-1]
    preferred = marker_lengths | {2**exponent for exponent in range(high.bit_length()) if low <= 2**exponent <= high}
    if not preferred:
        return
    # Prefer power-of-two labels when a regular tick would crowd them.
    minimum_gap = (high - low) * 0.04
    regular = [
        tick
        for tick in ax.get_xticks()
        if low <= tick <= high and all(abs(tick - length) > minimum_gap for length in preferred)
    ]
    ax.set_xticks(sorted([*preferred, *regular]))


def _xlabel(is_sweep: bool, has_midpoints: bool) -> str:
    xlabel = "Sequence length (tokens)" if is_sweep else "Bucket edge (tokens; equally spaced)"
    if has_midpoints:
        xlabel += "\nDashed vertical lines mark TensorRT profile midpoints"
    return xlabel


def _plot_title(title: str, note: str | None, excluded: list[int]) -> str:
    lines = [title]
    if note:
        lines.append(note)
    if excluded:
        lengths = ", ".join(map(str, excluded))
        lines.append(f"Lengths not supported by all engines (excluded from summaries): {lengths}")
    return "\n".join(lines)


def _plot_labels(title: str, args: argparse.Namespace) -> tuple[str, str, str]:
    if args.percentile is not None:
        percentile = f"P{args.percentile}"
        return (
            title.replace("throughput", f"{percentile} latency speedup"),
            f"Speedup vs {args.baseline} (x)",
            f"bucket-speedup-{percentile.lower()}.svg",
        )
    if args.latency:
        return title.replace("throughput", "latency"), "Median batch latency (ms)", "bucket-latency.svg"
    ylabel = "Throughput (tok/s)" if args.tokens_per_second else "Throughput (seq/s)"
    if args.baseline:
        title = title.replace("throughput", "speedup")
        ylabel = f"Speedup vs {args.baseline} (x)"
    suffix = "-log" if args.log_y else ""
    throughput = "bucket-token-throughput" if args.tokens_per_second else "bucket-throughput"
    filename = "bucket-speedup.svg" if args.baseline else f"{throughput}{suffix}.svg"
    return title, ylabel, filename


def _relative_speedup(
    series: dict[tuple[str, int], dict[int, float]], args: argparse.Namespace, parser: argparse.ArgumentParser
) -> dict[tuple[str, int], dict[int, float]]:
    speedups = {}
    for (backend, batch), measurements in series.items():
        baseline = series.get((args.baseline, batch), {})
        if missing := measurements.keys() - baseline.keys():
            parser.error(f"Baseline {args.baseline!r} has no measurement for batch {batch}, length {min(missing)}.")
        speedups[backend, batch] = {
            length: baseline[length] / value if args.percentile is not None else value / baseline[length]
            for length, value in measurements.items()
        }
    return speedups


if __name__ == "__main__":
    main()
