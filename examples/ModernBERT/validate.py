# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Validate ModernBERT checkpoints against eager PyTorch without timing inference."""

import argparse
from math import isfinite
from pathlib import Path

import torch
from benchmark import BASELINE, BATCH_SIZE, Batch
from generator import TOKEN_LENGTHS, FiQABatchGenerator
from torch.nn.functional import cosine_similarity
from tune import BACKENDS, ModernBERT, configure_precision, get_backend, gpu_batch

from aitune.torch import LocalTorchStorage, Module, load
from aitune.torch.backend import ONNXRuntimeBackend, TensorRTBackend
from aitune.torch.module import onnx_checkpoint_placeholder
from aitune.torch.module_registry import MODULE_REGISTRY

MIN_COSINE = 0.90


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--backend", choices=tuple(BACKENDS), help="Validate only this checkpoint (default: all).")
    parser.add_argument("--max-length", type=int, default=TOKEN_LENGTHS.stop - 1)
    args = parser.parse_args()
    if args.max_length not in TOKEN_LENGTHS:
        parser.error(f"--max-length must be between {TOKEN_LENGTHS.start} and {TOKEN_LENGTHS.stop - 1}")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")
    backends = (args.backend,) if args.backend else tuple(BACKENDS)
    for name in backends:
        if not (args.checkpoints / f"{name}.ait").is_file():
            parser.error(f"missing {name}.ait in {args.checkpoints}; run tune.py first")

    configure_precision()
    eager = ModernBERT().eval().to("cuda")
    generator = FiQABatchGenerator(seed=0)
    storage = LocalTorchStorage(base_folder=args.checkpoints)
    for name in backends:
        module = load(onnx_checkpoint_placeholder(), f"{name}.ait", storage=storage)
        if not isinstance(module, Module):
            raise RuntimeError(f"{name}.ait did not load a tuned module")
        try:
            expected = ONNXRuntimeBackend if name == BASELINE else TensorRTBackend
            if not isinstance(get_backend(module), expected):
                raise RuntimeError(f"{name}.ait did not load {expected.__name__}")
            minimum, maximum = float("inf"), 0.0
            for width in range(args.max_length, TOKEN_LENGTHS.start - 1, -1):
                batch = gpu_batch(generator.fixed_batch(BATCH_SIZE, width))
                cosine, error = _validate_batch(module, eager, batch, name, width)
                minimum, maximum = min(minimum, cosine), max(maximum, error)
            print(
                f"{name}: lengths {TOKEN_LENGTHS.start}-{args.max_length}, "
                f"min cosine {minimum:.6f}, max absolute error {maximum:.6g}",
                flush=True,
            )
        finally:
            module.deactivate()
            MODULE_REGISTRY.unregister(module.name)


def _validate_batch(module: Module, eager: ModernBERT, batch: Batch, name: str, width: int) -> tuple[float, float]:
    original = {key: value.clone() for key, value in batch.items()}
    reference = eager(**batch)
    output = module(**batch)
    if any(not torch.equal(value, original[key]) for key, value in batch.items()):
        raise RuntimeError(f"{name} at length {width} modified input tensors")
    if reference.shape != output.shape:
        raise RuntimeError(f"{name} at length {width} returned shape {output.shape}, expected {reference.shape}")

    # Fixed FiQA batches have no padding. Compare every token without duplicating full logits.
    minimum, maximum = reference.new_tensor(float("inf")), reference.new_tensor(0.0)
    for expected, actual in zip(reference.split(4), output.split(4), strict=True):
        minimum = torch.minimum(minimum, cosine_similarity(expected, actual, dim=-1).amin())
        maximum = torch.maximum(maximum, (expected - actual).abs().amax())
    cosine, error = float(minimum), float(maximum)
    if not cosine >= MIN_COSINE:
        raise RuntimeError(f"{name} at length {width}: min cosine {cosine:.6f} is below {MIN_COSINE:.2f}")
    if not isfinite(error):
        raise RuntimeError(f"{name} at length {width}: non-finite logit error")
    return cosine, error


if __name__ == "__main__":
    main()
