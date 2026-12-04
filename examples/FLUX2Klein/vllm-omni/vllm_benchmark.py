# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare end-to-end image generation with eager, compiled, and AITune vLLM-Omni."""

import argparse
import json
from contextlib import closing
from pathlib import Path
from statistics import mean, median
from time import perf_counter

from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

import aitune.torch as ait
from aitune.torch.distributed import distributed_output_path

OUTPUT_DIR = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein"
CHECKPOINT_PATH = OUTPUT_DIR / "vllm-transformer.ait"
NUM_GPUS = 2
PARALLEL_CONFIG = {"tensor_parallel_size": NUM_GPUS}
PROMPT = "A cat holding a sign that says hello world"
MODES = ("baseline", "compile", "aitune")
WARMUP_RUNS = 5
RUNS = 50


class Flux2KleinAITuneEngine(DiffusionEngine):
    """Select the AITune model runner for vLLM-Omni workers."""

    default_diffusion_model_runner_cls = "vllm_benchmark.Flux2KleinAITuneModelRunner"


class Flux2KleinAITuneModelRunner(DiffusionModelRunner):
    """Load the tuned transformer after vLLM-Omni constructs its pipeline."""

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        # An individually saved wrapper is the checkpoint's top-level module, represented by the empty device-map key.
        self.pipeline.transformer = ait.load(
            self.pipeline.transformer,
            distributed_output_path(CHECKPOINT_PATH),
            device_map={"": self.device},
        )


def benchmark(omni):
    for _ in range(WARMUP_RUNS):
        generate(omni, PROMPT)

    latencies = []
    for _ in range(RUNS):
        start = perf_counter()
        # The returned CPU image means generation has completed in the GPU workers.
        image = generate(omni, PROMPT)
        latencies.append(perf_counter() - start)

    return image, {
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


def generate(omni, prompt):
    outputs = omni.generate(
        {"prompt": prompt, "modalities": ["image"]},
        sampling_params_list=[
            OmniDiffusionSamplingParams(
                height=1024,
                width=1024,
                num_inference_steps=4,
                guidance_scale=1.0,
                max_sequence_length=512,
                seed=0,
                generator_device="cpu",
            )
        ],
        use_tqdm=False,
    )
    (image,) = extract_images_from_outputs(outputs)
    return image


def create_omni(mode):
    omni_args = {
        "model": "black-forest-labs/FLUX.2-klein-4B",
        "diffusion_load_format": "default",  # Native implementation, not the Diffusers adapter.
        "dtype": "bfloat16",
        "num_gpus": NUM_GPUS,
        "parallel_config": PARALLEL_CONFIG,
        "enforce_eager": mode != "compile",
    }
    if mode == "aitune":
        omni_args["engine_backend"] = Flux2KleinAITuneEngine
    return Omni(**omni_args)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for mode in MODES:
        with closing(create_omni(mode)) as omni:
            image, results[mode] = benchmark(omni)
        results[mode].update(mode=mode, num_gpus=NUM_GPUS, parallel_config=PARALLEL_CONFIG)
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
