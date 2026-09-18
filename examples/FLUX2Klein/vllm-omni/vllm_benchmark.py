# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare end-to-end image generation with eager, compiled, and AITune vLLM-Omni."""

import argparse
import json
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main():
    args = parse_args()
    results = {}
    for mode in MODES:
        with closing(create_omni(mode)) as omni:
            results[mode] = benchmark(lambda prompt: generate(omni, prompt))
        results[mode].update(mode=mode, num_gpus=NUM_GPUS, parallel_config=PARALLEL_CONFIG)
        print(f"{mode}: {results[mode]['mean_latency_s']:.3f} s/image", flush=True)

    speedups = {
        mode: results[mode]["mean_latency_s"] / results["aitune"]["mean_latency_s"] for mode in ("baseline", "compile")
    }
    summary = {"results": results, "aitune_speedup": speedups}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.output_dir / "vllm-benchmark.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    for mode, speedup in speedups.items():
        print(f"AITune speedup vs {mode}: {speedup:.2f}x")
    print(f"Results: {path}")


if __name__ == "__main__":
    main()
