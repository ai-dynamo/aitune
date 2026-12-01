# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Find the first length with CUDA allocation pressure in the ModernBERT ORT benchmark."""

import argparse
from collections.abc import Callable
from pathlib import Path

import torch
from benchmark import BASELINE, BATCH_SIZE, Batch, _benchmark
from generator import TOKEN_LENGTHS, FiQABatchGenerator
from onnxruntime.capi.onnxruntime_pybind11_state import Fail, RuntimeException
from tune import configure_precision, get_backend, gpu_batch

from aitune.torch import LocalTorchStorage, Module, load
from aitune.torch.backend import ONNXRuntimeBackend
from aitune.torch.module import onnx_checkpoint_placeholder
from aitune.torch.module_registry import MODULE_REGISTRY


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True, help=f"Directory containing {BASELINE}.ait.")
    parser.add_argument("--max-length", type=int, default=TOKEN_LENGTHS.stop - 1)
    parser.add_argument("--repeats", type=int, default=10, help="Timed calls per length (default: 10).")
    args = parser.parse_args()
    if args.max_length not in TOKEN_LENGTHS:
        parser.error(f"--max-length must be between {TOKEN_LENGTHS.start} and {TOKEN_LENGTHS.stop - 1}")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    checkpoint = f"{BASELINE}.ait"
    if not (args.checkpoints / checkpoint).is_file():
        parser.error(f"missing {checkpoint} in {args.checkpoints}")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    print(f"{BASELINE} on {torch.cuda.get_device_name()}, batch {BATCH_SIZE}, {args.repeats} timed calls per length")
    configure_precision()
    generator = FiQABatchGenerator(seed=0)
    batches = {
        width: gpu_batch(generator.fixed_batch(BATCH_SIZE, width))
        for width in range(TOKEN_LENGTHS.start, args.max_length + 1)
    }
    module = load(onnx_checkpoint_placeholder(), checkpoint, storage=LocalTorchStorage(base_folder=args.checkpoints))
    if not isinstance(module, Module):
        raise RuntimeError(f"{checkpoint} did not load a tuned module")
    try:
        if not isinstance(get_backend(module), ONNXRuntimeBackend):
            raise RuntimeError(f"{checkpoint} did not load an ONNX Runtime backend")
        _scan("Inference", batches, lambda width, batch: _benchmark(BASELINE, module, batch, width, args.repeats))
    finally:
        module.deactivate()
        MODULE_REGISTRY.unregister(module.name)


def _scan(phase: str, batches: dict[int, Batch], run: Callable[[int, Batch], object]) -> int | None:
    print(f"{phase}: checking {next(iter(batches))}-{next(reversed(batches))} tokens", flush=True)
    last_clean = None
    for width, batch in batches.items():
        before = torch.cuda.memory_stats()
        try:
            run(width, batch)
            torch.cuda.synchronize()
        except torch.OutOfMemoryError as exc:
            print(f"{phase}: CUDA OOM at {width} tokens: {exc}")
            break
        except (Fail, RuntimeException) as exc:
            error = str(exc).lower()
            if not any(
                text in error for text in ("out of memory", "failed to allocate memory", "cudaerrormemoryallocation")
            ):
                raise
            print(f"{phase}: ONNX Runtime allocation failure at {width} tokens: {exc}")
            break
        after = torch.cuda.memory_stats()
        retries = after["num_alloc_retries"] - before["num_alloc_retries"]
        ooms = after["num_ooms"] - before["num_ooms"]
        if retries or ooms:
            print(f"{phase}: memory pressure at {width} tokens ({retries} allocator retries, {ooms} OOMs)")
            break
        last_clean = width
        if width % 32 == 0:
            print(f"{phase}: passed length {width}", flush=True)
    if last_clean is None:
        print(f"{phase}: no length completed without memory pressure", flush=True)
    else:
        print(f"{phase}: last clean length {last_clean}", flush=True)
    return last_clean


if __name__ == "__main__":
    main()
