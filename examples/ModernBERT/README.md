---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "ModernBERT"
---

# ModernBERT

The committed FiQA data contains one passage per token length from 32 through 256, including
`[CLS]` and `[SEP]`. `FiQABatchGenerator(seed=…)` picks a request-length bin using `COUNTS`, then
picks a length uniformly from that half-open bin (`EDGES`). Each batch includes input IDs and an
attention mask, with rows right-padded to the longest passage in the batch.

```python
EDGES = (32, 61, 85, 110, 134, 159, 183, 208, 232, 257)
COUNTS = (100_000, 880_000, 600_000, 385_000, 205_000, 125_000, 80_000, 55_000, 135_000)
```

Install `tokenizers` and `huggingface-hub`, then run `python generator.py --check` from this directory.
To regenerate the data, install `huggingface-hub[hf-xet]` and `pyarrow`, then run
`python prepare_dataset.py`.

The passages are a length-filtered selection from [FiQA-2018](https://sites.google.com/view/fiqa/),
distributed in [BEIR's FiQA dataset](https://huggingface.co/datasets/BeIR/fiqa) under
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). This subset keeps the original
passage text and joins titles and bodies with a newline when both are present. See
[`fiqa_32_256.meta.json`](data/fiqa_32_256.meta.json) for source and tokenizer revisions.

## Compare eager, Inductor, and TensorRT

Clone the AITune branch. Keep `start.sh`, `tune.py`, `generator.py`, `benchmark.py` and
`data/fiqa_32_256.jsonl` in this directory. `prepare_dataset.py` is only needed to regenerate the data.
Use an NVIDIA GPU and driver supported by TensorRT 11 and CUDA 13, `uv`, and a C/C++ compiler for
Inductor. From the repository root, run:

```sh
bash examples/ModernBERT/start.sh
```

The launcher installs the example dependencies and editable AITune in `examples/ModernBERT/.venv`.
It selects CUDA 13.0 PyTorch by default; set `TORCH_BACKEND=auto` to let `uv` pick a wheel.
The first run needs access to the package indexes and Hugging Face for the pinned model and
tokenizer. Pass a run directory as the first argument, or use the default timestamped
`examples/ModernBERT/checkpoints/` subdirectory.

To run the steps separately in an environment with the same dependencies:

```sh
python examples/ModernBERT/tune.py --output /path/to/run
python examples/ModernBERT/benchmark.py --checkpoints /path/to/run --output /path/to/run/results.json
```

The tuning step uses the pinned ModernBERT-base encoder in FP32 with TF32 disabled. It records FiQA
inputs spanning 32–256 tokens and saves four `.ait` checkpoints. Rebuild the checkpoints on the
GPU where you will benchmark them.

| Checkpoint | Inclusive sequence-length buckets |
|---|---|
| `trt-linear-4.ait` | 32–88, 89–144, 145–200, 201–256 |
| `trt-linear-8.ait` | 32–60, 61–88, 89–116, 117–144, 145–172, 173–200, 201–228, 229–256 |
| `trt-log-4.ait` | 32–54, 55–91, 92–153, 154–256 |
| `trt-log-8.ait` | 32–42, 43–54, 55–70, 71–91, 92–118, 119–153, 154–198, 199–256 |

The benchmark loads these checkpoints and replays the same 128 FiQA batches per size (1, 8, 32)
through eager, dynamic `torch.compile` with Inductor, and TensorRT. The replay seed differs from
tuning. Latencies include CUDA synchronization but exclude warmup, validation, and transfers.
`tune.py` prints the TensorRT build times. The JSON records TensorRT checkpoint load times and
Inductor compilation and warmup time.
The benchmark reports throughput and speedup against both baselines. It requires a minimum cosine
of 0.99 against eager on non-padding tokens and reports the maximum absolute error.
The JSON includes each batch's active profile and reports unused profiles. Longer passages
determine the padded width of a batch, so larger batches can rarely use the shortest profiles.

The launcher defaults to one Inductor compile thread to avoid a closed worker pool error.
Set `TORCHINDUCTOR_COMPILE_THREADS` before launching to override it. If running the benchmark
directly and the worker pool fails, retry with `TORCHINDUCTOR_COMPILE_THREADS=1`.
