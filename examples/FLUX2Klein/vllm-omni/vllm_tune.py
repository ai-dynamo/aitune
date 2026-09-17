# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune the native vLLM-Omni FLUX.2 Klein transformer with AITune."""

from contextlib import closing
from functools import partial
from pathlib import Path

import numpy as np
from vllm.config import set_current_vllm_config
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

import aitune.torch as ait
from aitune.torch.backend import TorchInductorJitBackend, TorchInductorJitBackendConfig
from aitune.torch.module.wrapper_module import ModuleState

OUTPUT_DIR = Path(__file__).resolve().parents[3] / "tuning" / "flux2-klein"
CHECKPOINT_PATH = OUTPUT_DIR / "vllm-transformer.ait"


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


def validate(eager, tuned):
    eager = np.asarray(eager, dtype=np.float32) / 255
    tuned = np.asarray(tuned, dtype=np.float32) / 255
    difference = tuned - eager
    rmse = float(np.sqrt(np.mean(difference**2)))
    max_difference = float(np.abs(difference).max())
    print(f"Image RMSE: {rmse:.6f}; max absolute difference: {max_difference:.6f}")
    assert rmse <= 0.02, f"Image RMSE {rmse:.6f} exceeds the 0.02 sanity threshold"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with closing(
        Omni(
            model="black-forest-labs/FLUX.2-klein-4B",
            diffusion_load_format="default",
            dtype="bfloat16",
            num_gpus=1,
            enforce_eager=True,
        )
    ) as omni:
        stage_client = omni.engine.stage_pools[0].stage_client
        worker = stage_client._engine.executor.driver_worker.worker
        pipeline = worker.model_runner.pipeline
        run_pipeline = partial(generate, omni)

        reference_prompt = "A cat holding a sign that says hello world"
        eager = run_pipeline(reference_prompt)
        eager.save(OUTPUT_DIR / "vllm-eager.png")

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
        pipeline.transformer = ait.Module(pipeline.transformer, name="vllm_transformer", strategy=strategy)

        with (
            set_forward_context(vllm_config=worker.vllm_config, omni_diffusion_config=worker.od_config),
            set_current_vllm_config(worker.vllm_config),
        ):
            ait.tune(
                run_pipeline,
                [{"prompt": "A small red robot reading a book in a sunlit garden"}],
                batch_sizes=[1],
                device="cuda:0",
                ignore_failing_modules=False,
            )

        assert pipeline.transformer.state == ModuleState.TUNED
        (backend,) = pipeline.transformer.module.backends.values()
        assert isinstance(backend, TorchInductorJitBackend)

        tuned = run_pipeline(reference_prompt)
        tuned.save(OUTPUT_DIR / "vllm-tuned.png")
        validate(eager, tuned)
        ait.save(pipeline.transformer, CHECKPOINT_PATH)

        print(f"Backend: {backend.describe()}")
        print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
