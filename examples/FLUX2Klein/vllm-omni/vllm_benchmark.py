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

PROMPTS = (
    "A red apple on a wooden table.",
    "A snowy mountain at sunrise.",
    "A watercolor painting of a sailboat.",
    "A golden retriever running through a field of wildflowers, soft afternoon light.",
    "A small robot reading a book in a cozy library, warm lamps and wooden shelves.",
    "An aerial photograph of a winding river through a dense green forest, early morning mist.",
    "A glass vase filled with yellow tulips beside a window, reflections on a marble tabletop, natural light.",
    "A busy night market in a rainy city, colorful umbrellas, steaming food stalls, neon reflections on wet pavement.",
    "A detailed architectural photograph of a modern house on a rocky coast, floor-to-ceiling windows, "
    "a wooden terrace overlooking the ocean, distant waves and a cloudy sky, no people.",
    "A whimsical illustration of a tiny village built inside an enormous tree, spiral staircases connecting "
    "small houses, glowing windows, hanging gardens, a footbridge over a stream, fireflies at dusk.",
)
REPEATS = 5


def benchmark(generate_image):
    # Warm every prompt before timing so first-use compilation is outside the measurements.
    for prompt in PROMPTS:
        generate_image(prompt)

    samples = [{"prompt": prompt, "latencies_s": []} for prompt in PROMPTS]
    for _ in range(REPEATS):
        for sample in samples:
            start = perf_counter()
            # The returned CPU image means generation has completed in the GPU workers.
            generate_image(sample["prompt"])
            sample["latencies_s"].append(perf_counter() - start)

    for sample in samples:
        sample["mean_latency_s"] = mean(sample["latencies_s"])
    latencies = [latency for sample in samples for latency in sample["latencies_s"]]
    return {
        "warmup_requests": len(PROMPTS),
        "measured_requests": len(latencies),
        "total_time_s": sum(latencies),
        "mean_latency_s": mean(latencies),
        "median_latency_s": median(latencies),
        "images_per_second": len(latencies) / sum(latencies),
        "samples": samples,
    }


def main():
    script = Path(__file__).with_name("vllm_inference.py")
    output_dir = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein"
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = Path(mkdtemp(prefix="benchmark-", dir=output_dir))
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
