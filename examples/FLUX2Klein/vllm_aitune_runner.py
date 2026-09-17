# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load an AITune checkpoint inside a vLLM-Omni diffusion worker."""

from pathlib import Path

from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

import aitune.torch as ait
from aitune.torch.backend import TorchInductorJitBackend
from aitune.torch.module.wrapper_module import ModuleState

CHECKPOINT_PATH = Path(__file__).resolve().parents[2] / "tuning" / "flux2-klein" / "vllm-transformer.ait"
MODEL_RUNNER_CLASS = "vllm_aitune_runner.Flux2KleinAITuneModelRunner"


class Flux2KleinAITuneModelRunner(DiffusionModelRunner):
    """Load the tuned transformer after vLLM-Omni constructs its pipeline."""

    def load_model(self, memory_pool_context_fn=None, load_format="default", custom_pipeline_name=None):
        if not self.od_config.enforce_eager:
            raise ValueError("Flux2KleinAITuneModelRunner requires enforce_eager=True")
        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(f"Run vllm_tune.py first to create {CHECKPOINT_PATH}")

        super().load_model(
            memory_pool_context_fn=memory_pool_context_fn,
            load_format=load_format,
            custom_pipeline_name=custom_pipeline_name,
        )
        # An individually saved wrapper is the checkpoint's top-level module, represented by the empty device-map key.
        transformer = ait.load(
            self.pipeline.transformer,
            CHECKPOINT_PATH,
            device_map={"": self.device},
        )
        if transformer.state != ModuleState.TUNED:
            raise RuntimeError("AITune checkpoint did not produce a tuned transformer")
        (backend,) = transformer.module.backends.values()
        if not isinstance(backend, TorchInductorJitBackend):
            raise RuntimeError(f"Expected TorchInductorJitBackend, got {type(backend).__name__}")
        self.pipeline.transformer = transformer
        print(f"Backend: {backend.describe()}")
