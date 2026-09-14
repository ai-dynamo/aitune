# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the tuned FLUX.2 Klein model as separate ModularPipeline stages."""

import numpy as np
import torch
from model import OUTPUT_DIR
from modular_model import get_decoder, get_denoiser, get_encoder
from PIL import Image


def main():
    encoder = get_encoder()
    denoiser = get_denoiser()
    decoder = get_decoder()

    prompt_state = encoder(
        prompt="A cat holding a sign that says hello world",
        max_sequence_length=512,
    )
    denoiser_state = denoiser(
        **prompt_state.get_by_kwargs("denoiser_input_fields"),
        height=1024,
        width=1024,
        num_inference_steps=4,
        generator=torch.Generator("cpu").manual_seed(0),
    )
    modular = decoder(latents=denoiser_state.latents, output_type="np").images
    decoder.image_processor.numpy_to_pil(modular)[0].save(OUTPUT_DIR / "modular.png")

    reference = np.asarray(Image.open(OUTPUT_DIR / "tuned.png"), dtype=np.float32) / 255
    rmse = float(np.sqrt(np.mean((modular[0] - reference) ** 2)))
    print(f"Modular image RMSE against tuned Diffusers output: {rmse:.6f}")
    print(f"Image: {OUTPUT_DIR / 'modular.png'}")
    assert rmse <= 0.02, f"Image RMSE {rmse:.6f} exceeds the 0.02 sanity threshold"


if __name__ == "__main__":
    main()
