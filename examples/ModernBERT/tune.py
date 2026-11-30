# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build and save ONNX Runtime and TensorRT checkpoints for ModernBERT."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from generator import TOKEN_LENGTHS, TOKENIZER_REPO, TOKENIZER_REVISION, FiQABatchGenerator
from torch import nn
from torch.nn.functional import cosine_similarity
from transformers import ModernBertForMaskedLM

from aitune.torch import LocalTorchStorage, Module, OneBackendStrategy, save, tune
from aitune.torch.backend import (
    Backend,
    DynamicTensorRTProfiles,
    ONNXRuntimeBackend,
    TensorRTBackend,
    TensorRTBackendConfig,
    TensorRTBucketStrategy,
    TensorRTProfile,
    TensorRTProfileMode,
)
from aitune.torch.config import config as global_config
from aitune.torch.dataloader import DynamicShapeDataset
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module_registry import MODULE_REGISTRY

BATCH_SIZES = (1, 8, 32)
MIN_COSINE = 0.90
BACKENDS = {
    "ait-ort-cuda": None,
    "trt-default": TensorRTProfileMode.SINGLE,
    "trt-linear-4": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LINEAR, num_buckets=4),
    "trt-log-4": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LOG, num_buckets=4),
}


class ModernBERT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = ModernBertForMaskedLM.from_pretrained(
            TOKENIZER_REPO,
            revision=TOKENIZER_REVISION,
            attn_implementation="sdpa",
            reference_compile=False,
            dtype=torch.float32,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).logits


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Directory for the .ait checkpoints.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")
    for name in BACKENDS:
        if (args.output / f"{name}.ait").exists():
            parser.error(f"refusing to overwrite {name}.ait; choose a new --output directory")

    configure_precision()
    generator = FiQABatchGenerator(seed=0)
    widths = (TOKEN_LENGTHS.start, TOKEN_LENGTHS.stop - 1)
    samples = DynamicShapeDataset([
        {key: value[0] for key, value in gpu_batch(generator.fixed_batch(1, width)).items()} for width in widths
    ])
    print(f"Tuning samples: {widths} tokens; recording batch sizes {BATCH_SIZES}")
    global_config.max_num_samples_stored = len(samples) * len(BATCH_SIZES)
    global_config.cache_dir = args.output / "aitune-cache"
    eager = ModernBERT().eval().to("cuda")
    storage = LocalTorchStorage(base_folder=args.output, remove_checkpoint_after_tune=True)
    for name, profiles in BACKENDS.items():
        if profiles is None:
            backend = ONNXRuntimeBackend()
        else:
            backend = TensorRTBackend(
                TensorRTBackendConfig(profiles=profiles, enable_tf32=False, use_cuda_graphs=False)
            )
        strategy = OneBackendStrategy(backend)
        strategy.enable_find_max_batch_size(False)
        strategy.enable_performance_validation(False)
        strategy.enable_correctness_check(False)
        model = Module(deepcopy(eager), name, strategy=strategy)
        try:
            start = perf_counter()
            tune(model, samples, batch_sizes=list(BATCH_SIZES), device="cuda", ignore_failing_modules=False)
            build_seconds = perf_counter() - start
            selected = get_backend(model)
            if not isinstance(selected, type(backend)):
                raise RuntimeError(f"{name} did not select {type(backend).__name__}")
            if profiles is not None and isinstance(selected, TensorRTBackend):
                check_profiles(name, selected, profiles)
            save(model, f"{name}.ait", storage=storage)
            print(f"Saved {args.output / (name + '.ait')}: build {build_seconds:.2f} s")
        finally:
            model.deactivate()
            MODULE_REGISTRY.unregister(model.name)


def configure_precision() -> None:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False


def gpu_batch(batch: dict[str, list[list[int]]]) -> dict[str, torch.Tensor]:
    return {name: torch.tensor(values, device="cuda") for name, values in batch.items()}


def get_backend(model: Module) -> Backend:
    tuned = model.module
    if not isinstance(tuned, TunedModule):
        raise RuntimeError(f"{model.name} did not produce a tuned module")
    (backend,) = tuned.backends.values()
    if isinstance(backend, ONNXRuntimeBackend):
        session = backend._session
        if session is None or session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError(f"{model.name} did not load ONNX Runtime's CUDA Execution Provider")
    return backend


def validate(run, eager, batches, backend: TensorRTBackend | None = None) -> tuple[float, float, list[int]]:
    minimums, maximums, profiles = [], [], []
    for batch in batches:
        original = {key: value.clone() for key, value in batch.items()}
        valid = batch["attention_mask"].bool()
        reference = eager(**batch)[valid]
        output = run(**batch)[valid] if run is not eager else reference
        if any(not torch.equal(value, original[key]) for key, value in batch.items()):
            raise RuntimeError("Inference modified input tensors")
        if backend is not None:
            context = backend._context
            if context is None:
                raise RuntimeError("TensorRT execution context is inactive")
            profiles.append(context.active_optimization_profile)
        minimums.append(cosine_similarity(reference, output, dim=-1).amin())
        maximums.append((reference - output).abs().amax())

    minimum, maximum = float(torch.stack(minimums).amin()), float(torch.stack(maximums).amax())
    if not minimum >= MIN_COSINE:
        raise RuntimeError(f"Min valid-token cosine {minimum:.6f} is below {MIN_COSINE:.2f}")
    if not torch.stack(maximums).isfinite().all():
        raise RuntimeError("Non-finite error in valid-token outputs")
    return minimum, maximum, profiles


def check_profiles(name: str, backend: TensorRTBackend, config: TensorRTProfileMode | DynamicTensorRTProfiles) -> None:
    profiles = [TensorRTProfile.profile_to_dict(profile) for profile in backend._trt_optimization_profiles]
    expected = config.num_buckets if isinstance(config, DynamicTensorRTProfiles) else 1
    if len(profiles) != expected:
        raise RuntimeError(f"{name} has {len(profiles)} profiles, expected {expected}")
    covered = {key: [] for key in profiles[0]}
    for index, profile in enumerate(profiles):
        print(f"{name} profile {index} (min/opt/max): {profile}")
        for key, (low, _, high) in profile.items():
            if low[0] != BATCH_SIZES[0] or high[0] != BATCH_SIZES[-1]:
                raise RuntimeError(f"{name} profile {index} does not cover batch sizes 1–32")
            covered[key].extend(range(low[1], high[1] + 1))
    if any(widths != list(TOKEN_LENGTHS) for widths in covered.values()):
        raise RuntimeError(f"{name} profiles do not cover all sequence lengths 32–256 exactly once")
    print(f"{name} covers batch 1–32 and sequence length 32–256")


if __name__ == "__main__":
    main()
