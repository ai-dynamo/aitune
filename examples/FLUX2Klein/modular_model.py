# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""FLUX.2 Klein encode, denoise, and decode ModularPipeline stages."""

import torch
from diffusers import ModularPipeline
from model import CHECKPOINT_PATH, MODEL_NAME

import aitune.torch as ait


def get_encoder():
    blocks = _text_to_image_blocks()
    return _load_stage(blocks.sub_blocks["text_encoder"], ["text_encoder"])


def get_denoiser():
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Run tune.py first to create {CHECKPOINT_PATH}")
    blocks = _text_to_image_blocks()
    blocks.sub_blocks.pop("text_encoder")
    blocks.sub_blocks.pop("decode")
    return ait.load(_load_stage(blocks, ["transformer"]), CHECKPOINT_PATH)


def get_decoder():
    blocks = _text_to_image_blocks()
    return _load_stage(blocks.sub_blocks["decode"], ["vae"])


def _text_to_image_blocks():
    return ModularPipeline.from_pretrained(MODEL_NAME).blocks.get_workflow("text2image")


def _load_stage(blocks, model_components):
    stage = blocks.init_pipeline(MODEL_NAME)
    stage.load_components(names=model_components, torch_dtype=torch.bfloat16)
    stage.load_components()
    stage.to("cuda:0")
    stage.set_progress_bar_config(disable=True)
    return stage
