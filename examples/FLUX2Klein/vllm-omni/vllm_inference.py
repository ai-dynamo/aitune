# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate an image with eager, torch.compile, or AITune-optimized vLLM-Omni."""

import argparse
from contextlib import closing
from pathlib import Path

from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

import aitune.torch as ait
from aitune.torch.distributed import distributed_output_path

CHECKPOINT_PATH = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein" / "vllm-transformer.ait"
NUM_GPUS = 2
PARALLEL_CONFIG = {"tensor_parallel_size": NUM_GPUS}
PROMPT = "A cat holding a sign that says hello world"


class Flux2KleinAITuneEngine(DiffusionEngine):
    """Select the AITune model runner for vLLM-Omni workers."""

    default_diffusion_model_runner_cls = "vllm_inference.Flux2KleinAITuneModelRunner"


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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "compile", "aitune"), default="aitune")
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


def main():
    args = parse_args()
    output_dir = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein"

    omni_args = {
        "model": "black-forest-labs/FLUX.2-klein-4B",
        "diffusion_load_format": "default",  # Native implementation, not the Diffusers adapter.
        "dtype": "bfloat16",
        "num_gpus": NUM_GPUS,
        "parallel_config": PARALLEL_CONFIG,
        "enforce_eager": args.mode != "compile",
    }
    if args.mode == "aitune":
        omni_args["engine_backend"] = Flux2KleinAITuneEngine

    with closing(Omni(**omni_args)) as omni:
        image = generate(omni, PROMPT)
        output_name = {
            "baseline": "vllm-eager.png",
            "compile": "vllm-compiled.png",
            "aitune": "vllm-aitune.png",
        }[args.mode]
        output_path = output_dir / output_name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)
        print(f"Image: {output_path}")


if __name__ == "__main__":
    main()
