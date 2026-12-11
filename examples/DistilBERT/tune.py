# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build and save FP16 ONNX Runtime CUDA and TensorRT checkpoints for DistilBERT."""

import argparse
import logging
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from generator import MODEL_ID, REVISION, TOKEN_LENGTHS, FiQABatches
from torch import nn
from transformers import DistilBertForMaskedLM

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
)
from aitune.torch.backend.tensorrt import ONNXAutoCastConfig
from aitune.torch.config import config as global_config
from aitune.torch.dataloader import DynamicShapeDataset
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module_registry import MODULE_REGISTRY

BACKENDS_CONFIG = {
    "4_buckets": {
        "ait-ort-cuda": None,
        "trt-default": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LINEAR, num_buckets=1),
        "trt-linear-4": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LINEAR, num_buckets=4),
        "trt-log-4": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LOG, num_buckets=4),
    },
    "8_buckets": {
        "ait-ort-cuda": None,
        "trt-default": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LINEAR, num_buckets=1),
        "trt-linear-8": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LINEAR, num_buckets=8),
        "trt-log-8": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LOG, num_buckets=8),
    },
    "16_buckets": {
        "ait-ort-cuda": None,
        "trt-default": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LINEAR, num_buckets=1),
        "trt-linear-16": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LINEAR, num_buckets=16),
        "trt-log-16": DynamicTensorRTProfiles(strategy=TensorRTBucketStrategy.LOG, num_buckets=16),
    },
    # "trt-manual-3": [
    #     TensorRTProfile().add_input_shape("input_ids", (32, 32), (32, 64), (32, 96)).add_input_shape("attention_mask", (32, 32), (32, 64), (32, 96)),
    #     TensorRTProfile().add_input_shape("input_ids", (32, 96), (32, 96), (32, 128)).add_input_shape("attention_mask", (32, 96), (32, 96), (32, 128)),
    #     TensorRTProfile().add_input_shape("input_ids", (32, 128), (32, 192), (32, 256)).add_input_shape("attention_mask", (32, 128), (32, 192), (32, 256)),
    # ],
}


class DistilBERT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = DistilBertForMaskedLM.from_pretrained(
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
    parser.add_argument("--backend-cfg-name", type=str, required=True, help="Profile configuration name.")
    parser.add_argument("--batch-size", type=int, default=1, help="Batch size for tuning.")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    available_backends = BACKENDS_CONFIG.get(args.backend_cfg_name)
    if available_backends is None:
        parser.error(
            f"backend configuration '{args.backend_cfg_name}' is not available, available configurations: {list(BACKENDS_CONFIG.keys())}"
        )

    name = args.backend
    if name not in available_backends:
        parser.error(f"backend '{name}' is not available. Available backends: {available_backends}")

    if name in available_backends and (args.output / f"{name}.ait").exists():
        parser.error(f"refusing to overwrite {name}.ait; choose a new --output directory")

    batch_size = args.batch_size
    if batch_size <= 0:
        parser.error("--batch-size must be positive")

    configure_precision()
    generator = FiQABatches()
    widths = (TOKEN_LENGTHS.start, TOKEN_LENGTHS.stop - 1)
    samples = DynamicShapeDataset([
        {key: value[0] for key, value in generator.fixed_batch(1, width).items()} for width in widths
    ])
    print(f"Tuning samples: {widths} tokens; recording batch size {batch_size}")
    global_config.max_num_samples_stored = len(samples)
    global_config.cache_dir = args.output / "aitune-cache"
    eager = DistilBERT().eval().to("cuda")
    storage = LocalTorchStorage(base_folder=args.output, remove_checkpoint_after_tune=True)
    if name in available_backends:
        profiles = available_backends[name]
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
            tune(model, samples, batch_sizes=[batch_size], device="cuda", ignore_failing_modules=False)
            build_seconds = perf_counter() - start
            selected = get_backend(model)
            if not isinstance(selected, type(backend)):
                raise RuntimeError(f"{name} did not select {type(backend).__name__}")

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


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
