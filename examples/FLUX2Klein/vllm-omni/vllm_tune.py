# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune the native vLLM-Omni FLUX.2 Klein transformer with AITune."""

from contextlib import closing
from pathlib import Path

from vllm_aitune_runner import TUNING_MODEL_RUNNER_CLASS
from vllm_inference import generate
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.entrypoints.omni import Omni

OUTPUT_DIR = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein"


class Flux2KleinAITuneTuningEngine(DiffusionEngine):
    """Select the AITune tuning runner for vLLM-Omni workers."""

    default_diffusion_model_runner_cls = TUNING_MODEL_RUNNER_CLASS


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with closing(
        Omni(
            model="black-forest-labs/FLUX.2-klein-4B",
            diffusion_load_format="default",
            dtype="bfloat16",
            num_gpus=1,
            enforce_eager=True,
            engine_backend=Flux2KleinAITuneTuningEngine,
        )
    ) as omni:
        reference_prompt = "A cat holding a sign that says hello world"
        generate(omni, reference_prompt)

        tuned = generate(omni, reference_prompt)
        tuned.save(OUTPUT_DIR / "vllm-tuned.png")


if __name__ == "__main__":
    main()
