# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load a WAN pipeline for single-GPU or context-parallel execution."""

from typing import cast

import torch
import torch.distributed as dist
from diffusers import (
    AutoencoderKLWan,
    ContextParallelConfig,
    UniPCMultistepScheduler,
    WanPipeline,
    WanTransformer3DModel,
)
from transformers import (
    T5TokenizerFast,  # pyrefly: ignore[missing-module-attribute]
    UMT5Config,
    UMT5EncoderModel,
)

from wan.context_parallel import ContextParallelMode
from wan.defaults import DEFAULT_MODEL_NAME


def _get_meta_pipeline(model_name: str) -> WanPipeline:
    """Build WAN modules on meta for loading an AITune checkpoint."""
    config = WanPipeline.load_config(model_name)
    tokenizer = T5TokenizerFast.from_pretrained(model_name, subfolder="tokenizer")
    # The scheduler needs real CPU tensors and is not restored by ait.load.
    scheduler = UniPCMultistepScheduler.from_pretrained(model_name, subfolder="scheduler")
    # Not `WanPipeline.from_pretrained`: it downloads and loads all pretrained weights, which the meta load avoids.
    # `torch.device("meta")` puts every parameter and buffer created by the constructors on meta, including
    # non-persistent buffers. Config constructors leave modules in training mode, so call `eval()` below.
    with torch.device("meta"):
        vae = AutoencoderKLWan.from_config(AutoencoderKLWan.load_config(model_name, subfolder="vae"))
        text_encoder = UMT5EncoderModel(UMT5Config.from_pretrained(model_name, subfolder="text_encoder"))
        transformers = {
            name: WanTransformer3DModel.from_config(WanTransformer3DModel.load_config(model_name, subfolder=name))
            for name in ("transformer", "transformer_2")
            if (config.get(name) or [None])[0] is not None
        }
    cast(torch.nn.Module, text_encoder).to(dtype=torch.bfloat16)
    for transformer in transformers.values():
        keep_in_fp32 = set(transformer._keep_in_fp32_modules or ())
        for name, param in transformer.named_parameters():
            if keep_in_fp32.isdisjoint(name.split(".")):
                param.data = param.data.to(dtype=torch.bfloat16)
    for component in (vae, text_encoder, *transformers.values()):
        component.eval()
    return WanPipeline(
        vae=vae,
        text_encoder=text_encoder,
        tokenizer=tokenizer,
        scheduler=scheduler,
        boundary_ratio=config.get("boundary_ratio"),
        expand_timesteps=config.get("expand_timesteps", False),
        **transformers,
    )


def get_pipeline(
    model_name: str = DEFAULT_MODEL_NAME,
    device: str = "cuda",
    multi_gpu: bool = False,
    context_parallel: ContextParallelMode = ContextParallelMode.ULYSSES,
):
    """Load a pretrained WAN text-to-video pipeline.

    Args:
        model_name: Hugging Face model name or path.
        device: Device on which to load the pipeline. Use ``"meta"`` to build it for checkpoint loading.
        multi_gpu: Whether to apply Diffusers context parallelism.
        context_parallel: Context-parallel attention mode.

    Returns:
        The loaded WAN pipeline.
    """
    if device == "meta":
        pipeline = _get_meta_pipeline(model_name)
    else:
        vae = AutoencoderKLWan.from_pretrained(model_name, subfolder="vae", torch_dtype=torch.float32)
        pipeline = WanPipeline.from_pretrained(model_name, vae=vae, torch_dtype=torch.bfloat16).to(device)
    pipeline.set_progress_bar_config(disable=True)

    if multi_gpu:
        world_size = dist.get_world_size()
        configs = {
            ContextParallelMode.RING: ContextParallelConfig(ring_degree=world_size),
            ContextParallelMode.ULYSSES: ContextParallelConfig(ulysses_degree=world_size),
        }
        transformers = (pipeline.transformer, getattr(pipeline, "transformer_2", None))
        for transformer in filter(None, transformers):
            transformer.set_attention_backend("_native_cudnn")
            transformer.enable_parallelism(config=configs[context_parallel])

    torch.cuda.empty_cache()
    return pipeline
