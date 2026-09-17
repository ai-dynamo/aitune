# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate an image with native vLLM-Omni, with or without AITune."""

import argparse
from contextlib import closing
from pathlib import Path

from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

PROMPT = "A cat holding a sign that says hello world"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("baseline", "aitune"), default="aitune")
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
        "num_gpus": 1,
        "enforce_eager": True,
    }
    if args.mode == "aitune":
        from vllm_aitune_runner import CHECKPOINT_PATH, ENGINE_CLASS

        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(f"Run vllm_tune.py first to create {CHECKPOINT_PATH}")
        omni_args["engine_backend"] = ENGINE_CLASS

    with closing(Omni(**omni_args)) as omni:
        image = generate(omni, PROMPT)
        output_name = "vllm-eager.png" if args.mode == "baseline" else "vllm-reloaded.png"
        output_path = output_dir / output_name
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)
        print(f"Image: {output_path}")


if __name__ == "__main__":
    main()
