# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune the native vLLM-Omni FLUX.2 Klein transformer with AITune."""

from contextlib import closing

from vllm.config import set_current_vllm_config
from vllm_benchmark import CHECKPOINT_PATH, NUM_GPUS, OUTPUT_DIR, PARALLEL_CONFIG, PROMPT, generate
from vllm_omni.diffusion.diffusion_engine import DiffusionEngine
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner
from vllm_omni.entrypoints.omni import Omni

import aitune.torch as ait
from aitune.torch.backend import (
    TorchAOBackend,
    TorchAOBackendConfig,
    TorchEagerBackend,
    TorchInductorAotBackend,
    TorchInductorJitBackend,
    TorchTensorRTAotBackend,
    TorchTensorRTAotBackendConfig,
    TorchTensorRTConfig,
    TorchTensorRTJitBackend,
    TorchTensorRTJitBackendConfig,
)
from aitune.torch.distributed import coordinator, distributed_output_path
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module.wrapper_module import ModuleState
from aitune.torch.utils.module import is_distributed_module


class Flux2KleinAITuneTuningEngine(DiffusionEngine):
    """Select the AITune tuning runner for vLLM-Omni workers."""

    default_diffusion_model_runner_cls = "vllm_tune.Flux2KleinAITuneTuningModelRunner"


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
            self._tune_transformer(self._aitune_transformer)
        return output

    def _wrap_transformer(self):
        tensor_parallel_size = self.od_config.parallel_config.tensor_parallel_size
        with coordinator.raise_if_any_rank_fails("Checking vLLM transformer tensor parallelism"):
            if tensor_parallel_size > 1 and not is_distributed_module(self.pipeline.transformer):
                raise RuntimeError(
                    f"AITune did not detect the tensor-parallel vLLM transformer (TP={tensor_parallel_size})"
                )

        strategy = ait.MaxThroughputStrategy(
            backends=[
                # Native FLUX2 RoPE uses float64 constants, which TensorRT does not support.
                TorchTensorRTAotBackend(
                    TorchTensorRTAotBackendConfig(
                        compile_config=TorchTensorRTConfig(
                            truncate_double=True,
                            use_distributed_mode_trace=tensor_parallel_size > 1,
                        )
                    )
                ),
                TorchTensorRTJitBackend(
                    TorchTensorRTJitBackendConfig(compile_config=TorchTensorRTConfig(truncate_double=True))
                ),
                TorchInductorAotBackend(),
                TorchInductorJitBackend(),
                TorchAOBackend(TorchAOBackendConfig(quantization="int8wo")),
            ]
        )
        strategy.enable_find_max_batch_size(False)
        self._aitune_transformer = ait.Module(
            self.pipeline.transformer,
            name="vllm_transformer",
            strategy=strategy,
        )
        self.pipeline.transformer = self._aitune_transformer

    def _tune_transformer(self, transformer: ait.Module):
        with (
            set_forward_context(vllm_config=self.vllm_config, omni_diffusion_config=self.od_config),
            set_current_vllm_config(self.vllm_config),
        ):
            transformer.tune(device=None)
            transformer.activate()

        with coordinator.raise_if_any_rank_fails("Checking vLLM transformer backends before saving"):
            tuned = transformer.module
            if not isinstance(tuned, TunedModule):
                raise RuntimeError("AITune did not tune the vLLM transformer")
            for graph_index, backend in enumerate(tuned.backends.values()):
                if isinstance(backend, TorchEagerBackend):
                    raise RuntimeError(f"Graph {graph_index} fell back to TorchEagerBackend; not saving a checkpoint")

        checkpoint_path = distributed_output_path(CHECKPOINT_PATH)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        with coordinator.raise_if_any_rank_fails("Saving the tuned vLLM transformer"):
            ait.save(transformer, checkpoint_path)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with closing(
        Omni(
            model="black-forest-labs/FLUX.2-klein-4B",
            diffusion_load_format="default",
            dtype="bfloat16",
            num_gpus=NUM_GPUS,
            parallel_config=PARALLEL_CONFIG,
            enforce_eager=True,
            engine_backend=Flux2KleinAITuneTuningEngine,
        )
    ) as omni:
        generate(omni, PROMPT)

        tuned = generate(omni, PROMPT)
        tuned.save(OUTPUT_DIR / "vllm-tuned.png")


if __name__ == "__main__":
    main()
