---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "ModernBERT"
---

# ModernBERT

The committed FiQA data contains one passage per token length from 32 through 256, including
`[CLS]` and `[SEP]`. `FiQABatchGenerator(seed=…)` samples from the weighted Bloomberg request length
bins. Use different seeds for tuning and measurement. Each batch includes input IDs and an
attention mask, with rows right-padded to the longest passage in that batch.

Install `tokenizers` and `huggingface-hub`, then run `python generator.py --check` from this directory.
To regenerate the data, install `huggingface-hub[hf-xet]` and `pyarrow`, then run
`python prepare_dataset.py`.

The passages are a length-filtered selection from [FiQA-2018](https://sites.google.com/view/fiqa/),
distributed in [BEIR's FiQA dataset](https://huggingface.co/datasets/BeIR/fiqa) under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This subset keeps the original
passage text and joins titles and bodies with a newline when both are present. See
[`fiqa_32_256.meta.json`](data/fiqa_32_256.meta.json) for source and tokenizer revisions.

## Compare eager, Inductor, and TensorRT

Use a CUDA GPU with AITune, TensorRT, and `transformers>=4.57.6,<5` installed. From this directory, run:

```sh
python tune.py --batches 100
```

The example tunes the pinned ModernBERT-base encoder in FP32 with TF32 disabled. It uses FiQA
inputs at 32 and 256 tokens to build separate TensorRT engines:

| Strategy | Inclusive sequence-length ranges |
|---|---|
| linear | 32–88, 89–144, 145–200, 201–256 |
| log | 32–64, 65–128, 129–256 |

Eager, `torch.compile` with Inductor, and both engines replay the same independently seeded FiQA
batches at sizes 1, 8, and 32. Inductor uses dynamic shapes and warms every batch before timing.
Latency includes CUDA synchronization, but excludes data loading and host-to-device transfers.
Speedup is relative to eager and to Inductor at the same batch size. Inductor build time covers
compilation and warmup; TensorRT build time covers AITune recording, compilation, and activation.
The comparison checks cosine similarity against eager and reports maximum absolute error on
non-padding tokens only. It prints the active TensorRT profile index for each batch and checks that
every bucket is used across the replay.
