# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune the native vLLM-Omni FLUX.2 Klein transformer with AITune."""

from contextlib import closing
from pathlib import Path

from vllm_aitune_runner import CHECKPOINT_PATH, TUNING_ENGINE_CLASS
from vllm_inference import generate
from vllm_omni.entrypoints.omni import Omni

OUTPUT_DIR = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein"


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

        print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
