# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load an AITune checkpoint inside a vLLM-Omni diffusion worker."""

from pathlib import Path

from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

import aitune.torch as ait

CHECKPOINT_PATH = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein" / "vllm-transformer.ait"
MODEL_RUNNER_CLASS = "vllm_aitune_runner.Flux2KleinAITuneModelRunner"
ENGINE_CLASS = "vllm_aitune_runner.Flux2KleinAITuneEngine"


class Flux2KleinAITuneEngine(DiffusionEngine):
    """Select the AITune model runner for vLLM-Omni workers."""

    default_diffusion_model_runner_cls = MODEL_RUNNER_CLASS


class Flux2KleinAITuneModelRunner(DiffusionModelRunner):
    """Load the tuned transformer after vLLM-Omni constructs its pipeline."""

    def load_model(self, *args, **kwargs):
        super().load_model(*args, **kwargs)
        # An individually saved wrapper is the checkpoint's top-level module, represented by the empty device-map key.
        self.pipeline.transformer = ait.load(
            self.pipeline.transformer,
            CHECKPOINT_PATH,
            device_map={"": self.device},
        )
