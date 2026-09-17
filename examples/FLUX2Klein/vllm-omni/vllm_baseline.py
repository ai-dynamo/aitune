# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate an image with native vLLM-Omni FLUX.2 Klein, without AITune or torch.compile."""

from contextlib import closing
from pathlib import Path

from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams


def main():
    with closing(
        Omni(
            model="black-forest-labs/FLUX.2-klein-4B",
            diffusion_load_format="default",  # Native implementation, not the Diffusers adapter.
            dtype="bfloat16",
            num_gpus=1,
            enforce_eager=True,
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
        output_path = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein" / "vllm-eager.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image.save(output_path)
        print(f"Image: {output_path}")


if __name__ == "__main__":
    main()
