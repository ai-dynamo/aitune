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

## Compare ONNX Runtime CUDA and TensorRT

Clone the AITune branch. Keep `start.sh`, `tune.py`, `generator.py`, `benchmark.py` and
`data/fiqa_32_256.jsonl` in this directory. `prepare_dataset.py` is only needed to regenerate the data.
Use an NVIDIA GPU and driver supported by TensorRT 11 and CUDA 13, and install `uv`.
From the repository root, run:

```sh
bash examples/ModernBERT/start.sh
```

The launcher installs the example dependencies and editable AITune in `examples/ModernBERT/.venv`.
It selects CUDA 13.0 PyTorch by default; set `TORCH_BACKEND=auto` to let `uv` pick a wheel.
The launcher installs CUDA 13 ONNX Runtime and downloads the official FP32 `onnx/model.onnx` at the
pinned revision. Set `MODERNBERT_ONNX` to use a local copy. The first run also needs Hugging Face
access for the weights and tokenizer. Pass a run directory as the first argument, or use the timestamped
`examples/ModernBERT/checkpoints/` subdirectory.

To run the steps separately in an environment with the same dependencies:

```sh
python examples/ModernBERT/tune.py --output /path/to/run
python examples/ModernBERT/benchmark.py --onnx /path/to/model.onnx \
    --checkpoints /path/to/run --output /path/to/run/results.json
```

AITune builds ONNX Runtime CUDA and TensorRT checkpoints from the same pinned PyTorch model. The
official ONNX baseline and the TensorRT cases disable TF32. The AITune ONNX Runtime checkpoint uses
that backend's default CUDA settings, which allow TF32. All cases return FP32 logits without
quantization. The tuning dataset has exactly two FiQA passages: one of 32 tokens and one of 256
tokens. AITune repeats each sample at batch sizes 1, 8, and 32. For TensorRT, it prints every
min/opt/max shape and checks full coverage of batch 1–32 and length 32–256 before saving.
Rebuild the TensorRT checkpoints on the GPU where you benchmark them.

| Checkpoint | Inclusive sequence-length buckets |
|---|---|
| `ait-ort-cuda.ait` | Not applicable (ONNX Runtime CUDA) |
| `trt-default.ait` | 32–256 (default single dynamic profile, no buckets) |
| `trt-linear-4.ait` | 32–88, 89–144, 145–200, 201–256 |
| `trt-log-4.ait` | 32–54, 55–91, 92–153, 154–256 |

The benchmark runs two workloads at batch sizes 1, 8, and 32:

1. **Whole distribution:** Replay the same 128 seeded FiQA batches per batch size on every runtime.
2. **Bucket edges:** Repeat one fixed FiQA batch 64 times at each bucket start and end:
   32, 54, 55, 88, 89, 91, 92, 144, 145, 153, 154, 200, 201, and 256.

The baseline must load ONNX Runtime's CUDA Execution Provider. CUDA I/O binding keeps inputs and
logits on-device, although ONNX Runtime may schedule some shape operations on the CPU. The AITune
ONNX Runtime checkpoint instead copies logits into Torch-owned CUDA buffers, so its measured
latency includes that copy overhead. Latencies include CUDA synchronization but exclude warmup,
validation, and input transfers. The benchmark
reports throughput and speedups against ONNX Runtime. It requires a minimum cosine of 0.99 on
non-padding tokens and reports maximum absolute logit error. JSON includes individual latencies,
loaded profile shapes, and profile usage.

## Plot Bucket Throughput

Install Matplotlib separately (`uv pip install matplotlib`), then run from the repository root:

```sh
python examples/ModernBERT/plot_benchmark.py /path/to/run/results.json
python examples/ModernBERT/plot_benchmark.py /path/to/run/results.json --log-y --output throughput-log.png
```

The chart shows sequences per second at every measured bucket edge, with one color per backend
and one line style per batch size. Edge labels are equally spaced so adjacent lengths stay readable.
The script skips mixed-length results. By default it saves `bucket-throughput.png` (or
`bucket-throughput-log.png` with `--log-y`) next to the JSON. No GPU is needed.
