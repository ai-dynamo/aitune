# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run one DistilBERT inference with an existing TensorRT checkpoint."""

import argparse
from pathlib import Path

import torch
from generator import TRT_DEFAULT, pad_trt_default

from aitune.torch import LocalTorchStorage, Module, load
from aitune.torch.module import onnx_checkpoint_placeholder


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-s", "--seq_len", type=int, required=True)
    parser.add_argument("-b", "--batch_size", type=int, required=True)
    parser.add_argument("-B", "--backend", choices=("trt-default", "trt-linear-4", "trt-log-4"), default="trt-default")
    parser.add_argument("-w", "--warmup", type=int, default=5, help="Warmup calls (default: 5; 0 skips warmup).")
    parser.add_argument("-c", "--checkpoint", type=str, required=True, help="Path to the checkpoint file")
    args = parser.parse_args()
    if args.seq_len < 1 or args.batch_size < 1 or args.warmup < 0:
        parser.error("--seq_len and --batch_size must be positive, and --warmup must be non-negative")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    checkpoint = Path(args.checkpoint)
    backend = checkpoint / f"{args.backend}.ait"
    if not checkpoint.exists() or not backend.exists():
        parser.error(f"checkpoint file {checkpoint} or backend {backend} does not exist")
    print(f"Loading {backend}", flush=True)
    model = load(onnx_checkpoint_placeholder(), path=backend.name, storage=LocalTorchStorage(checkpoint))
    if not isinstance(model, Module):
        raise RuntimeError(f"{checkpoint} did not load a tuned module")

    input_ids = torch.full((args.batch_size, args.seq_len), 4, device="cuda", dtype=torch.long)
    batch = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids)}
    if args.backend == TRT_DEFAULT:
        batch = pad_trt_default(batch)
    for _ in range(args.warmup):
        model(**batch)
    logits = model(**batch)[:, : args.seq_len]
    torch.cuda.synchronize()
    print(f"Logits shape: {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
