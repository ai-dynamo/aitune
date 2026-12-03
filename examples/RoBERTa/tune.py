# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build and save FP16 ONNX Runtime CUDA and TensorRT checkpoints for RoBERTa."""

import argparse
import logging
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from generator import MODEL_ID, REVISION, TOKEN_LENGTHS, FiQABatches
from torch import nn
from transformers import RobertaForMaskedLM

from aitune.torch import LocalTorchStorage, Module, OneBackendStrategy, PerformanceValidationMode, save, tune
from aitune.torch.backend import (
    Backend,
    DynamicTensorRTProfiles,
    ONNXExecutionProvider,
    ONNXRuntimeBackend,
    ONNXRuntimeBackendConfig,
    TensorRTBackend,
    TensorRTBackendConfig,
    TensorRTBucketStrategy,
    TensorRTProfile,
    TensorRTProfileMode,
)
from aitune.torch.backend.tensorrt import ONNXAutoCastConfig
from aitune.torch.config import config as global_config
from aitune.torch.dataloader import DynamicShapeDataset
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module_registry import MODULE_REGISTRY

BATCH_SIZE = 32
ONNX_BACKENDS = {
    "ait-ort-cuda": None,
    "trt-default": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LINEAR, num_buckets=1),
    "trt-linear-4": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LINEAR, num_buckets=4),
    "trt-log-4": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LOG, num_buckets=4),
}


class RoBERTa(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = RobertaForMaskedLM.from_pretrained(
            MODEL_ID,
            revision=REVISION,
            attn_implementation="sdpa",
            dtype=torch.float16,
            return_dict=False,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask)[0]


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", type=str, required=True, help="Backend to tune for.")
    parser.add_argument("--output", type=Path, required=True, help="Directory for the .ait checkpoints.")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")
    name = args.backend
    if name in ONNX_BACKENDS and (args.output / f"{name}.ait").exists():
        parser.error(f"refusing to overwrite {name}.ait; choose a new --output directory")

    configure_precision()
    generator = FiQABatches()
    widths = (TOKEN_LENGTHS.start, TOKEN_LENGTHS.stop - 1)
    samples = DynamicShapeDataset([
        {key: value[0] for key, value in generator.fixed_batch(1, width).items()} for width in widths
    ])
    print(f"Tuning samples: {widths} tokens; recording batch size {BATCH_SIZE}")
    global_config.max_num_samples_stored = len(samples)
    global_config.cache_dir = args.output / "aitune-cache"
    eager = RoBERTa().eval().to("cuda")
    storage = LocalTorchStorage(base_folder=args.output, remove_checkpoint_after_tune=True)
    if name in ONNX_BACKENDS:
        profiles = ONNX_BACKENDS[name]
        if profiles is None:
            backend = ONNXRuntimeBackend(
                ONNXRuntimeBackendConfig(
                    execution_provider=ONNXExecutionProvider.CUDA,
                )
            )
        else:
            backend = TensorRTBackend(
                TensorRTBackendConfig(
                    profiles=profiles,
                    opset_version=18,
                    quantization_config=ONNXAutoCastConfig(precision="fp16"),
                    optimization_level=3,
                )
            )
        strategy = OneBackendStrategy(backend)
        strategy.enable_find_max_batch_size(False)
        strategy.enable_performance_validation(PerformanceValidationMode.DIAGNOSTIC)
        strategy.enable_correctness_check(True)
        model = Module(deepcopy(eager), name, strategy=strategy)
        try:
            start = perf_counter()
            tune(model, samples, batch_sizes=[BATCH_SIZE], device="cuda", ignore_failing_modules=False)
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


def check_profiles(name: str, backend: TensorRTBackend, config: TensorRTProfileMode | DynamicTensorRTProfiles) -> None:
    profiles = [TensorRTProfile.profile_to_dict(profile) for profile in backend._trt_optimization_profiles]
    expected = config.num_buckets if isinstance(config, DynamicTensorRTProfiles) else 1
    if len(profiles) != expected:
        raise RuntimeError(f"{name} has {len(profiles)} profiles, expected {expected}")
    covered = {key: [] for key in profiles[0]}
    for index, profile in enumerate(profiles):
        print(f"{name} profile {index} (min/opt/max): {profile}")
        for key, (low, _, high) in profile.items():
            if low[0] != BATCH_SIZE or high[0] != BATCH_SIZE:
                raise RuntimeError(f"{name} profile {index} does not match batch size {BATCH_SIZE}")
            covered[key].extend(range(low[1], high[1] + 1))
    length_range = f"{TOKEN_LENGTHS[0]}-{TOKEN_LENGTHS[-1]}"
    if any(widths != list(TOKEN_LENGTHS) for widths in covered.values()):
        raise RuntimeError(f"{name} profiles do not cover all sequence lengths {length_range} exactly once")
    print(f"{name} covers batch {BATCH_SIZE} and sequence lengths {length_range}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
