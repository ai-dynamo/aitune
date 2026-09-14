# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared FLUX.2 Klein loading and image generation."""

from pathlib import Path

import torch
from diffusers import Flux2KleinPipeline

OUTPUT_DIR = Path(__file__).resolve().parents[2] / "tuning" / "flux2-klein"
CHECKPOINT_PATH = OUTPUT_DIR / "model.ait"
MODEL_NAME = "black-forest-labs/FLUX.2-klein-4B"


def get_pipeline():
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires an NVIDIA GPU with CUDA available.")

    pipeline = Flux2KleinPipeline.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
    ).to("cuda:0")
    pipeline.set_progress_bar_config(disable=True)
    return pipeline


def generate(pipeline, prompt):
    return pipeline(
        prompt=prompt,
        height=1024,
        width=1024,
        guidance_scale=1.0,
        num_inference_steps=4,
        max_sequence_length=512,
        generator=torch.Generator("cpu").manual_seed(0),
        output_type="np",
    ).images
