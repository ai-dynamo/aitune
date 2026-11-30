# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build and save bucketed TensorRT checkpoints for ModernBERT."""

import argparse
from copy import deepcopy
from pathlib import Path
from time import perf_counter

import torch
from generator import TOKEN_LENGTHS, TOKENIZER_REPO, TOKENIZER_REVISION, FiQABatchGenerator
from torch import nn
from torch.nn.functional import cosine_similarity
from transformers import AutoModel

from aitune.torch import LocalTorchStorage, Module, OneBackendStrategy, save, tune
from aitune.torch.backend import DynamicTensorRTProfiles, TensorRTBackend, TensorRTBackendConfig, TensorRTBucketStrategy
from aitune.torch.config import config as global_config
from aitune.torch.dataloader import DynamicShapeDataset
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module_registry import MODULE_REGISTRY

BATCH_SIZES = (1, 8, 32)
MIN_COSINE = 0.99
BACKENDS = {
    f"trt-{strategy.value}-{count}": DynamicTensorRTProfiles(strategy=strategy, num_buckets=count)
    for strategy, count in (
        (TensorRTBucketStrategy.LINEAR, 4),
        (TensorRTBucketStrategy.LINEAR, 8),
        (TensorRTBucketStrategy.LOG, 4),
        (TensorRTBucketStrategy.LOG, 8),
    )
}


class ModernBERT(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(
            TOKENIZER_REPO,
            revision=TOKENIZER_REVISION,
            attn_implementation="sdpa",
            reference_compile=False,
            dtype=torch.float32,
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        return self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state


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
    samples = _tuning_samples(generator)
    validation_batches = [gpu_batch(generator.batch(size)) for size in BATCH_SIZES]
    global_config.max_num_samples_stored = len(samples) * len(BATCH_SIZES)
    global_config.cache_dir = args.output / "aitune-cache"
    eager = ModernBERT().eval().to("cuda")
    storage = LocalTorchStorage(base_folder=args.output, remove_checkpoint_after_tune=True)
    for name, profiles in BACKENDS.items():
        config = TensorRTBackendConfig(profiles=profiles, enable_tf32=False)
        strategy = OneBackendStrategy(TensorRTBackend(config))
        strategy.enable_find_max_batch_size(False)
        strategy.enable_performance_validation(False)
        strategy.enable_correctness_check(False)
        model = Module(deepcopy(eager), name, strategy=strategy)
        try:
            start = perf_counter()
            tune(model, samples, batch_sizes=list(BATCH_SIZES), device="cuda", ignore_failing_modules=False)
            build_seconds = perf_counter() - start
            get_backend(model)
            minimum, maximum, _ = validate(model, eager, validation_batches)
            save(model, f"{name}.ait", storage=storage)
            print(
                f"Saved {args.output / (name + '.ait')}: build {build_seconds:.2f} s, "
                f"min cosine {minimum:.6f}, max abs error {maximum:.3g}"
            )
        finally:
            model.deactivate()
            MODULE_REGISTRY.unregister(model.name)


def configure_precision() -> None:
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False


def gpu_batch(batch: dict[str, list[list[int]]]) -> dict[str, torch.Tensor]:
    return {name: torch.tensor(values, device="cuda") for name, values in batch.items()}


def get_backend(model: Module) -> TensorRTBackend:
    tuned = model.module
    if not isinstance(tuned, TunedModule):
        raise RuntimeError(f"{model.name} did not produce a tuned module")
    (backend,) = tuned.backends.values()
    if not isinstance(backend, TensorRTBackend):
        raise RuntimeError(f"{model.name} did not select TensorRT")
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


def _tuning_samples(generator: FiQABatchGenerator) -> DynamicShapeDataset:
    targets = {TOKEN_LENGTHS.start, TOKEN_LENGTHS.stop - 1}
    samples = [{name: tensor[0] for name, tensor in gpu_batch(generator.batch(1)).items()}]
    while targets:
        batch = generator.batch(1)
        width = len(batch["input_ids"][0])
        if width in targets:
            samples.append({name: tensor[0] for name, tensor in gpu_batch(batch).items()})
            targets.remove(width)
    return DynamicShapeDataset(samples)


if __name__ == "__main__":
    main()
