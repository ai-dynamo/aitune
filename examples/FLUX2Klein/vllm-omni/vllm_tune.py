# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune the native vLLM-Omni FLUX.2 Klein transformer with AITune."""

from contextlib import closing
from pathlib import Path

import numpy as np
from vllm_aitune_runner import CHECKPOINT_PATH, TUNING_ENGINE_CLASS
from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

OUTPUT_DIR = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein"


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


def validate(eager, tuned):
    eager = np.asarray(eager, dtype=np.float32) / 255
    tuned = np.asarray(tuned, dtype=np.float32) / 255
    difference = tuned - eager
    rmse = float(np.sqrt(np.mean(difference**2)))
    max_difference = float(np.abs(difference).max())
    print(f"Image RMSE: {rmse:.6f}; max absolute difference: {max_difference:.6f}")
    assert rmse <= 0.02, f"Image RMSE {rmse:.6f} exceeds the 0.02 sanity threshold"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with closing(
        Omni(
            model="black-forest-labs/FLUX.2-klein-4B",
            diffusion_load_format="default",
            dtype="bfloat16",
            num_gpus=1,
            enforce_eager=True,
            engine_backend=TUNING_ENGINE_CLASS,
        )
    ) as omni:
        reference_prompt = "A cat holding a sign that says hello world"
        eager = generate(omni, reference_prompt)
        eager.save(OUTPUT_DIR / "vllm-eager.png")

        tuned = generate(omni, reference_prompt)
        tuned.save(OUTPUT_DIR / "vllm-tuned.png")
        validate(eager, tuned)

        print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
