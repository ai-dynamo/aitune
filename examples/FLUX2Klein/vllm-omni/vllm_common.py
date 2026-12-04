# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Share vLLM-Omni engine setup, image generation, and checkpoint loading between the example scripts."""

import os
from pathlib import Path

from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

import aitune.torch as ait
from aitune.torch.distributed import distributed_output_path

DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein"
# vLLM-Omni creates model runners from a class path in worker processes, so they cannot receive CLI arguments.
# The workers inherit this variable from the process that creates the engine.
CHECKPOINT_PATH_ENV = "VLLM_EXAMPLE_CHECKPOINT_PATH"


class Flux2KleinAITuneEngine(DiffusionEngine):
    """Select the AITune model runner for vLLM-Omni workers."""

    default_diffusion_model_runner_cls = "vllm_common.Flux2KleinAITuneModelRunner"


class Flux2KleinAITuneModelRunner(DiffusionModelRunner):
    """Load the tuned transformer after vLLM-Omni constructs its pipeline."""

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        # An individually saved wrapper is the checkpoint's top-level module, represented by the empty device-map key.
        self.pipeline.transformer = ait.load(
            self.pipeline.transformer,
            get_worker_checkpoint_path(),
            device_map={"": self.device},
        )


def add_common_arguments(parser):
    parser.add_argument("--model", default="black-forest-labs/FLUX.2-klein-4B")
    parser.add_argument("--tensor-parallel-size", type=int, default=2)
    parser.add_argument("--prompt", default="A cat holding a sign that says hello world")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)


def get_checkpoint_path(output_dir):
    return output_dir / "vllm-transformer.ait"


def create_omni(args, enforce_eager=True, engine_backend=None):
    os.environ[CHECKPOINT_PATH_ENV] = str(get_checkpoint_path(args.output_dir))
    omni_args = {
        "model": args.model,
        "diffusion_load_format": "default",  # Native implementation, not the Diffusers adapter.
        "dtype": "bfloat16",
        "num_gpus": args.tensor_parallel_size,
        "parallel_config": {"tensor_parallel_size": args.tensor_parallel_size},
        "enforce_eager": enforce_eager,
    }
    if engine_backend is not None:
        omni_args["engine_backend"] = engine_backend
    return Omni(**omni_args)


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


def get_worker_checkpoint_path():
    return distributed_output_path(Path(os.environ[CHECKPOINT_PATH_ENV]))
