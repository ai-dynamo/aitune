# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tune and validate the FLUX.2 Klein transformer, then save its AITune checkpoint."""

from functools import partial

import numpy as np
from model import CHECKPOINT_PATH, OUTPUT_DIR, generate, get_pipeline

import aitune.torch as ait
from aitune.torch.backend import TorchInductorJitBackend, TorchInductorJitBackendConfig
from aitune.torch.module.wrapper_module import ModuleState


def get_tuning_strategy():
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
    return strategy


def tune(pipeline, run_pipeline):
    tuning_data = [{"prompt": "A small red robot reading a book in a sunlit garden"}]
    modules_info = ait.inspect(
        pipeline,
        tuning_data,
        inference_function=run_pipeline,
        number_of_iterations=1,
        warmup_iterations=1,
        max_depth=1,
    )
    modules_info.describe()

    pipeline.transformer = ait.Module(pipeline.transformer, name="transformer", strategy=get_tuning_strategy())
    ait.tune(run_pipeline, tuning_data, batch_sizes=[1], device="cuda:0", ignore_failing_modules=False)

    assert pipeline.transformer.state == ModuleState.TUNED
    (backend,) = pipeline.transformer.module.backends.values()
    assert isinstance(backend, TorchInductorJitBackend)
    return backend


def validate(eager, tuned):
    assert np.isfinite(eager).all() and np.isfinite(tuned).all(), "Non-finite image output"
    difference = tuned - eager
    rmse = float(np.sqrt(np.mean(difference**2)))
    max_difference = float(np.abs(difference).max())
    print(f"Image RMSE: {rmse:.6f}; max absolute difference: {max_difference:.6f}")
    # A pixel-space sanity check on [0, 1] images, not a perceptual-quality evaluation.
    assert rmse <= 0.02, f"Image RMSE {rmse:.6f} exceeds the 0.02 sanity threshold"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pipeline = get_pipeline()
    run_pipeline = partial(generate, pipeline)

    # Keep the reference prompt out of the tuning data, and reset the seed on every call.
    reference_prompt = "A cat holding a sign that says hello world"
    eager = run_pipeline(reference_prompt)
    pipeline.image_processor.numpy_to_pil(eager)[0].save(OUTPUT_DIR / "eager.png")

    backend = tune(pipeline, run_pipeline)
    tuned = run_pipeline(reference_prompt)
    pipeline.image_processor.numpy_to_pil(tuned)[0].save(OUTPUT_DIR / "tuned.png")
    validate(eager, tuned)

    print(f"Backend: {backend.describe()}")
    print(f"Images: {OUTPUT_DIR / 'eager.png'} and {OUTPUT_DIR / 'tuned.png'}")
    ait.save(pipeline, CHECKPOINT_PATH)
    print(f"Checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
