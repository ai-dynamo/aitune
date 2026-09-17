# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Load an AITune checkpoint inside a vLLM-Omni diffusion worker."""

from pathlib import Path

from vllm.config import set_current_vllm_config
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

import aitune.torch as ait
from aitune.torch.backend import TorchInductorJitBackend, TorchInductorJitBackendConfig
from aitune.torch.distributed import coordinator, distributed_output_path
from aitune.torch.module.wrapper_module import ModuleState

CHECKPOINT_PATH = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein" / "vllm-transformer.ait"
MODEL_RUNNER_CLASS = "vllm_aitune_runner.Flux2KleinAITuneModelRunner"
ENGINE_CLASS = "vllm_aitune_runner.Flux2KleinAITuneEngine"
TUNING_MODEL_RUNNER_CLASS = "vllm_aitune_runner.Flux2KleinAITuneTuningModelRunner"
TUNING_ENGINE_CLASS = "vllm_aitune_runner.Flux2KleinAITuneTuningEngine"


class Flux2KleinAITuneEngine(DiffusionEngine):
    """Select the AITune model runner for vLLM-Omni workers."""

    default_diffusion_model_runner_cls = MODEL_RUNNER_CLASS


class Flux2KleinAITuneTuningEngine(DiffusionEngine):
    """Select the AITune tuning runner for vLLM-Omni workers."""

    default_diffusion_model_runner_cls = TUNING_MODEL_RUNNER_CLASS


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


class Flux2KleinAITuneTuningModelRunner(DiffusionModelRunner):
    """Record and tune the rank-local transformer inside each vLLM worker."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._aitune_transformer = None

    def execute_model(self, *args, **kwargs):
        request = args[0] if args else kwargs["req"]
        if not request.is_dummy_run() and self._aitune_transformer is None:
            self._wrap_transformer()

        output = super().execute_model(*args, **kwargs)
        if self._aitune_transformer is not None and self._aitune_transformer.state == ModuleState.RECORDING:
            self._tune_transformer()
        return output

    def _wrap_transformer(self):
        strategy = ait.OneBackendStrategy(
            TorchInductorJitBackend(
                TorchInductorJitBackendConfig(
                    dynamic=False,
                    options={"emulate_precision_casts": True},
                )
            )
        )
        strategy.enable_find_max_batch_size(False)
        strategy.enable_performance_validation(False)
        self._aitune_transformer = ait.Module(
            self.pipeline.transformer,
            name="vllm_transformer",
            strategy=strategy,
        )
        self.pipeline.transformer = self._aitune_transformer

    def _tune_transformer(self):
        with (
            set_forward_context(vllm_config=self.vllm_config, omni_diffusion_config=self.od_config),
            set_current_vllm_config(self.vllm_config),
        ):
            self._aitune_transformer.tune(device=None)
            self._aitune_transformer.activate()

        if self._aitune_transformer.state != ModuleState.TUNED:
            raise RuntimeError("AITune did not tune the vLLM transformer")
        backends = tuple(self._aitune_transformer.module.backends.values())
        if not backends or not all(isinstance(backend, TorchInductorJitBackend) for backend in backends):
            raise RuntimeError("AITune did not select TorchInductorJitBackend for every transformer graph")

        checkpoint_path = distributed_output_path(CHECKPOINT_PATH)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with coordinator.raise_if_any_rank_fails("Saving the tuned vLLM transformer"):
            ait.save(self._aitune_transformer, checkpoint_path)
