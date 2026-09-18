# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare end-to-end image generation with eager, compiled, and AITune vLLM-Omni."""

import argparse
import json
import subprocess
import sys
from contextlib import closing
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from vllm_inference import MODES, NUM_GPUS, OUTPUT_DIR, PARALLEL_CONFIG, PROMPT, create_omni, generate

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


def benchmark_mode(mode):
    with closing(create_omni(mode)) as omni:
        results = benchmark(lambda prompt: generate(omni, prompt))
    results.update(mode=mode, num_gpus=NUM_GPUS, parallel_config=PARALLEL_CONFIG)
    return results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=MODES)
    return parser.parse_args()


def main():
    args = parse_args()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if args.mode:
        output_path = OUTPUT_DIR / f"vllm-{args.mode}.json"
        output_path.write_text(json.dumps(benchmark_mode(args.mode), indent=2) + "\n")
        print(f"Benchmark: {output_path}")
        return

    results = {}
    # Separate processes release model memory and compiler state between modes.
    for mode in MODES:
        path = OUTPUT_DIR / f"vllm-{mode}.json"
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--mode", mode],
            check=True,
        )
        results[mode] = json.loads(path.read_text())
        print(f"{mode}: {results[mode]['mean_latency_s']:.3f} s/image", flush=True)

    speedups = {
        mode: results[mode]["total_time_s"] / results["aitune"]["total_time_s"] for mode in ("baseline", "compile")
    }
    summary = {"results": results, "aitune_speedup": speedups}
    (OUTPUT_DIR / "vllm-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for mode, speedup in speedups.items():
        print(f"AITune speedup vs {mode}: {speedup:.2f}x")


if __name__ == "__main__":
    main()
