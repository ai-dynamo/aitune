# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare end-to-end image generation with eager, compiled, and AITune vLLM-Omni."""

import argparse
import json
from contextlib import closing
from statistics import mean, median
from time import perf_counter

from vllm_common import Flux2KleinAITuneEngine, add_common_arguments, create_omni, generate

MODES = ("baseline", "compile", "aitune")
WARMUP_RUNS = 5
RUNS = 50


def benchmark(omni, prompt):
    for _ in range(WARMUP_RUNS):
        generate(omni, prompt)

    latencies = []
    for _ in range(RUNS):
        start = perf_counter()
        # The returned CPU image means generation has completed in the GPU workers.
        image = generate(omni, prompt)
        latencies.append(perf_counter() - start)

    return image, {
        "prompt": prompt,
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
    add_common_arguments(parser)
    return parser.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in MODES:
        engine_backend = Flux2KleinAITuneEngine if mode == "aitune" else None
        with closing(create_omni(args, enforce_eager=mode != "compile", engine_backend=engine_backend)) as omni:
            image, results[mode] = benchmark(omni, args.prompt)
        results[mode].update(mode=mode, model=args.model, tensor_parallel_size=args.tensor_parallel_size)
        image_path = args.output_dir / f"vllm-{mode}.png"
        image.save(image_path)
        print(f"Image: {image_path}")

    speedups = {
        mode: results[mode]["mean_latency_s"] / results["aitune"]["mean_latency_s"] for mode in ("baseline", "compile")
    }
    summary = {"results": results, "aitune_speedup": speedups}
    path = args.output_dir / "vllm-benchmark.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Results: {path}")


if __name__ == "__main__":
    main()
