# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build fixed-length DistilBERT batches from the FiQA corpus."""

import json
from bisect import bisect_left
from pathlib import Path

import torch
from tokenizers import Tokenizer

DATA_PATH = Path(__file__).resolve().parent / "data" / "fiqa_5_256.jsonl"
MODEL_ID = "distilbert/distilbert-base-cased"
REVISION = "6ea81172465e8b0ad3fddeed32b986cdcdcffcf0"
TOKEN_LENGTHS = range(1, 256)
TRT_DEFAULT = "trt-default"
TRT_DEFAULT_LENGTHS = (32, 64, 256)


def pad_trt_default(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return pad_batch(batch, TRT_DEFAULT_LENGTHS[0])


def pad_batch(batch: dict[str, torch.Tensor], width: int) -> dict[str, torch.Tensor]:
    """Pad token IDs and the attention mask with zeros to reach the requested width."""
    padding = width - batch["input_ids"].shape[1]
    if padding <= 0:
        return batch
    return {name: torch.nn.functional.pad(tensor, (0, padding)) for name, tensor in batch.items()}


class FiQABatches:
    def __init__(self) -> None:
        passages = [json.loads(line)["text"] for line in DATA_PATH.read_text(encoding="utf-8").splitlines()]
        tokenizer = load_tokenizer()
        self._passages = sorted((encoding.ids for encoding in tokenizer.encode_batch(passages)), key=len)
        if len(self._passages[-1]) < TOKEN_LENGTHS[-1]:
            raise ValueError("The FiQA corpus does not cover the longest DistilBERT sequence length.")

    def fixed_batch(self, batch_size: int, width: int) -> dict[str, torch.Tensor]:
        tokens = self._passages[bisect_left(self._passages, width, key=len)]
        # Keep the end-of-sequence token when truncating.
        ids = torch.tensor(tokens[: width - 1] + tokens[-1:], device="cuda").repeat(batch_size, 1)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def load_tokenizer() -> Tokenizer:
    """Load the pinned tokenizer without truncation or padding."""
    tokenizer = Tokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer
