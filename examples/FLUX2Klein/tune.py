# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optimize the raw FLUX.2 Klein pipeline's transformer on one GPU."""

from pathlib import Path

import numpy as np
import torch
from diffusers import Flux2KleinPipeline

import aitune.torch as ait
from aitune.torch.backend import TorchInductorJitBackend, TorchInductorJitBackendConfig
from aitune.torch.module.wrapper_module import ModuleState


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("This example requires an NVIDIA GPU with CUDA available.")

    output_dir = Path(__file__).resolve().parents[2] / "tuning" / "flux2-klein"
    output_dir.mkdir(parents=True, exist_ok=True)
    pipeline = Flux2KleinPipeline.from_pretrained(
        "black-forest-labs/FLUX.2-klein-4B",
        torch_dtype=torch.bfloat16,
    ).to("cuda:0")
    pipeline.set_progress_bar_config(disable=True)

    def generate(prompt):
        return pipeline(
            prompt=prompt,
            height=1024,
            width=1024,
            guidance_scale=1.0,
            num_inference_steps=4,
            max_sequence_length=512,
            generator=torch.Generator("cpu").manual_seed(0),
            output_type="np",
        ).images

    # Keep the reference prompt out of the tuning data, and reset the seed on every call.
    reference_prompt = "A cat holding a sign that says hello world"
    eager = generate(reference_prompt)
    pipeline.image_processor.numpy_to_pil(eager)[0].save(output_dir / "eager.png")
    tuning_data = [{"prompt": "A small red robot reading a book in a sunlit garden"}]
    modules_info = ait.inspect(
        pipeline,
        tuning_data,
        inference_function=generate,
        number_of_iterations=1,
        warmup_iterations=1,
        max_depth=1,
    )
    modules_info.describe()

    strategy = ait.OneBackendStrategy(
        TorchInductorJitBackend(
            TorchInductorJitBackendConfig(
                fullgraph=True,
                dynamic=False,
                # Preserve eager BF16 rounding between fused operations.
                options={"emulate_precision_casts": True},
            )
        )
    )
    # Establish compiled execution without benchmarking or an eager performance fallback.
    strategy.enable_find_max_batch_size(False)
    strategy.enable_performance_validation(False)
    pipeline.transformer = ait.Module(pipeline.transformer, name="transformer", strategy=strategy)
    ait.tune(generate, tuning_data, batch_sizes=[1], device="cuda:0", ignore_failing_modules=False)

    assert pipeline.transformer.state == ModuleState.TUNED
    (backend,) = pipeline.transformer.module.backends.values()
    assert isinstance(backend, TorchInductorJitBackend)

    # Count actual backend executions during generation, not just successful backend selection.
    compiled_calls = 0
    infer = backend.infer

    def counted_infer(*args, **kwargs):
        nonlocal compiled_calls
        result = infer(*args, **kwargs)
        compiled_calls += 1
        return result

    backend.infer = counted_infer
    try:
        tuned = generate(reference_prompt)
    finally:
        backend.infer = infer

    assert compiled_calls == 4, f"Expected four compiled denoising calls, got {compiled_calls}"
    assert np.isfinite(eager).all() and np.isfinite(tuned).all(), "Non-finite image output"
    pipeline.image_processor.numpy_to_pil(tuned)[0].save(output_dir / "tuned.png")
    difference = tuned - eager
    rmse = float(np.sqrt(np.mean(difference**2)))
    max_difference = float(np.abs(difference).max())
    print(f"Backend: {backend.describe()}; denoising calls: {compiled_calls}")
    print(f"Image RMSE: {rmse:.6f}; max absolute difference: {max_difference:.6f}")
    print(f"Images: {output_dir / 'eager.png'} and {output_dir / 'tuned.png'}")
    # A pixel-space sanity check on [0, 1] images, not a perceptual-quality evaluation.
    assert rmse <= 0.02, f"Image RMSE {rmse:.6f} exceeds the 0.02 sanity threshold"


if __name__ == "__main__":
    main()
