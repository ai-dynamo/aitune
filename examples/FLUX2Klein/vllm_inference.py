# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate an image with the AITune-optimized native vLLM-Omni transformer."""

from contextlib import closing
from pathlib import Path

from vllm_aitune_runner import CHECKPOINT_PATH, MODEL_RUNNER_CLASS
from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def main():
    output_dir = Path(__file__).resolve().parents[2] / "tuning" / "flux2-klein"
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Run vllm_tune.py first to create {CHECKPOINT_PATH}")

    with closing(
        Omni(
            model="black-forest-labs/FLUX.2-klein-4B",
            diffusion_load_format="default",
            dtype="bfloat16",
            num_gpus=1,
            enforce_eager=True,
            diffusion_model_runner_cls=MODEL_RUNNER_CLASS,
        )
    ) as omni:
        outputs = omni.generate(
            {"prompt": "A cat holding a sign that says hello world", "modalities": ["image"]},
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
        output_path = output_dir / "vllm-reloaded.png"
        image.save(output_path)
        print(f"Image: {output_path}")


if __name__ == "__main__":
    main()
