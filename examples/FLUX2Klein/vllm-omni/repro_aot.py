# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Try AITune backends on a small native FLUX2 transformer without an Omni engine or model download."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from vllm.config import set_current_vllm_config
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.models.flux2.flux2_transformer import Flux2Transformer2DModel
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config

import aitune.torch as ait
from aitune.torch.backend import (
    TorchAOBackend,
    TorchAOBackendConfig,
    TorchInductorAotBackend,
    TorchInductorJitBackend,
    TorchTensorRTAotBackend,
    TorchTensorRTConfig,
    TorchTensorRTJitBackend,
    TorchTensorRTJitBackendConfig,
)
from aitune.torch.module.wrapper_module import ModuleState

BACKENDS = {
    "inductor-aot": TorchInductorAotBackend,
    "inductor-jit": TorchInductorJitBackend,
    "torch-trt-aot": TorchTensorRTAotBackend,
    # Native FLUX2 RoPE computes frequencies in float64, which TensorRT does not support.
    "torch-trt-jit": lambda: TorchTensorRTJitBackend(
        TorchTensorRTJitBackendConfig(compile_config=TorchTensorRTConfig(truncate_double=True))
    ),
    "torchao-int8": lambda: TorchAOBackend(TorchAOBackendConfig(quantization="int8wo")),
}


def reproduce(od_config, backend_name):
    transformer = (
        Flux2Transformer2DModel(
            in_channels=16,
            num_layers=1,
            num_single_layers=1,
            attention_head_dim=32,
            num_attention_heads=2,
            joint_attention_dim=32,
            timestep_guidance_channels=32,
            axes_dims_rope=(8, 8, 8, 8),
            guidance_embeds=False,
            od_config=od_config,
        )
        .eval()
        .to(device="cuda:0", dtype=torch.bfloat16)
    )
    # vLLM linear layers allocate empty weights; there is no checkpoint loader in this reproduction.
    with torch.no_grad():
        for name, parameter in transformer.named_parameters():
            if parameter.ndim > 1:
                parameter.normal_(std=0.02)
            else:
                parameter.fill_(0 if name.endswith("bias") else 1)

    strategy = ait.OneBackendStrategy(BACKENDS[backend_name]())
    strategy.enable_find_max_batch_size(False)
    strategy.enable_performance_validation(False)
    model = ait.Module(transformer, name="native_flux2_repro", strategy=strategy)

    # Match the runner: record under inference_mode, then tune after leaving it.
    with torch.inference_mode():
        inputs = {
            "hidden_states": torch.randn(1, 16, 16, device="cuda:0", dtype=torch.bfloat16),
            "encoder_hidden_states": torch.randn(1, 8, 32, device="cuda:0", dtype=torch.bfloat16),
            "timestep": torch.ones(1, device="cuda:0", dtype=torch.bfloat16),
            "img_ids": torch.zeros(16, 4, device="cuda:0"),
            "txt_ids": torch.zeros(8, 4, device="cuda:0"),
            "return_dict": False,
        }
        recorded = model(**inputs)[0]
        assert torch.isfinite(recorded).all()
        validation_inputs = {
            **inputs,
            "hidden_states": torch.randn_like(inputs["hidden_states"]),
            "encoder_hidden_states": torch.randn_like(inputs["encoder_hidden_states"]),
        }
        eager = transformer(**validation_inputs)[0]
    print("Eager forward and recording succeeded", flush=True)

    model.tune(device=None)
    model.activate()
    assert model.state == ModuleState.TUNED, model.state
    with torch.inference_mode():
        tuned = model(**validation_inputs)[0]
    print(f"Held-out max absolute error: {(tuned - eager).abs().max().item()}", flush=True)
    torch.testing.assert_close(tuned, eager, atol=0.02, rtol=0.02)
    print(f"{backend_name}: tuning and held-out inference succeeded ({model.state})", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=BACKENDS, default="inductor-aot")
    args = parser.parse_args()
    torch.cuda.set_device(0)
    torch.manual_seed(0)
    print(f"PyTorch {torch.__version__}; GPU: {torch.cuda.get_device_name(0)}", flush=True)
    print(f"Backend: {args.backend}", flush=True)
    od_config = OmniDiffusionConfig(num_gpus=1, enforce_eager=True)
    vllm_config = create_diffusion_vllm_config(torch.device("cuda:0"), od_config)
    with (
        TemporaryDirectory() as directory,
        set_current_vllm_config(vllm_config),
        set_forward_context(vllm_config=vllm_config, omni_diffusion_config=od_config),
    ):
        try:
            # Native vLLM layers require a TP group even when its size is one.
            init_distributed_environment(
                world_size=1,
                rank=0,
                local_rank=0,
                distributed_init_method=f"file://{Path(directory) / 'rendezvous'}",
            )
            initialize_model_parallel(tensor_parallel_size=1)
            reproduce(od_config, args.backend)
        finally:
            destroy_distributed_env()


if __name__ == "__main__":
    main()
