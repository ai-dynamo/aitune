# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate an image with the AITune-optimized native vLLM-Omni transformer."""

from contextlib import closing
from pathlib import Path

from vllm.config import set_current_vllm_config
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.utils.image_output import extract_images_from_outputs
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

import aitune.torch as ait
from aitune.torch.backend import TorchInductorJitBackend
from aitune.torch.module.wrapper_module import ModuleState


def main():
    output_dir = Path(__file__).resolve().parents[2] / "tuning" / "flux2-klein"
    checkpoint_path = output_dir / "vllm-transformer.ait"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Run vllm_tune.py first to create {checkpoint_path}")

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

        with (
            set_forward_context(vllm_config=worker.vllm_config, omni_diffusion_config=worker.od_config),
            set_current_vllm_config(worker.vllm_config),
        ):
            pipeline.transformer = ait.load(pipeline.transformer, checkpoint_path)

        assert pipeline.transformer.state == ModuleState.TUNED
        (backend,) = pipeline.transformer.module.backends.values()
        assert isinstance(backend, TorchInductorJitBackend)

        outputs = omni.generate(
            {"prompt": "A cat holding a sign that says hello world", "modalities": ["image"]},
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
        output_path = output_dir / "vllm-reloaded.png"
        image.save(output_path)
        print(f"Backend: {backend.describe()}")
        print(f"Image: {output_path}")


if __name__ == "__main__":
    main()
