# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare end-to-end image generation with eager, compiled, and AITune vLLM-Omni."""

import json
import subprocess
import sys
from pathlib import Path
from statistics import mean, median
from tempfile import mkdtemp
from time import perf_counter

PROMPT = "A cat holding a sign that says hello world"
WARMUP_RUNS = 5
RUNS = 50


def benchmark(generate_image):
    for _ in range(WARMUP_RUNS):
        generate_image(PROMPT)

    latencies = []
    for _ in range(RUNS):
        start = perf_counter()
        # The returned CPU image means generation has completed in the GPU workers.
        generate_image(PROMPT)
        latencies.append(perf_counter() - start)

    return {
        "prompt": PROMPT,
        "warmup_requests": WARMUP_RUNS,
        "measured_requests": len(latencies),
        "total_time_s": sum(latencies),
        "mean_latency_s": mean(latencies),
        "median_latency_s": median(latencies),
        "images_per_second": len(latencies) / sum(latencies),
        "latencies_s": latencies,
    }


def main():
    script = Path(__file__).with_name("vllm_inference.py")
    results_root = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein"
    results_root.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="benchmark-", dir=results_root))
    print(f"Results: {run_dir}", flush=True)

    results = {}
    # Separate processes release model memory and compiler state between modes.
    for mode in ("baseline", "compile", "aitune"):
        path = run_dir / f"vllm-{mode}.json"
        subprocess.run(
            [sys.executable, str(script), "--mode", mode, "--benchmark", str(path)],
            check=True,
        )
        results[mode] = json.loads(path.read_text())
        print(f"{mode}: {results[mode]['mean_latency_s']:.3f} s/image", flush=True)

    speedups = {
        mode: results[mode]["total_time_s"] / results["aitune"]["total_time_s"] for mode in ("baseline", "compile")
    }
    summary = {"results": results, "aitune_speedup": speedups}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for mode, speedup in speedups.items():
        print(f"AITune speedup vs {mode}: {speedup:.2f}x")


if __name__ == "__main__":
    main()
