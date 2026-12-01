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
Use an NVIDIA GPU and a driver compatible with your CUDA and TensorRT versions. The launcher uses
the repository's `.venv`, which must already provide CUDA PyTorch, TensorRT, CUDA ONNX Runtime,
Transformers, tokenizers, huggingface-hub, tabulate, Matplotlib, and editable AITune.
From the repository root, run:

```sh
bash examples/ModernBERT/start.sh /path/to/run --repeats 10 --note "CUDA graphs disabled"
```

The optional `--note` adds a subtitle to both plots and appends the checkout's short Git SHA when
available. Other options are passed to `benchmark.py`. The first run needs Hugging Face
access for the weights and tokenizer. Omit the run directory to use a timestamped
`examples/ModernBERT/checkpoints/` subdirectory.

To run the steps separately in the same environment:

```sh
python examples/ModernBERT/tune.py --output /path/to/run
python examples/ModernBERT/benchmark.py --checkpoints /path/to/run \
    --output /path/to/run/results.json --repeats 10
```

AITune builds ONNX Runtime CUDA and TensorRT checkpoints from the same pinned PyTorch model. The
AITune ONNX Runtime checkpoint is the timing baseline; it uses that backend's default CUDA
settings, which allow TF32. TensorRT and the eager validation model disable TF32. All cases
return FP32 logits without quantization. The tuning dataset has exactly two FiQA passages: one of
32 tokens and one of 256 tokens. AITune repeats each sample at batch sizes 1, 8, and 32. For TensorRT,
it prints every min/opt/max shape and checks full coverage of batch 1–32 and length 32–256 before saving.
Rebuild the TensorRT checkpoints on the GPU where you benchmark them.

| Checkpoint | Inclusive sequence-length buckets |
|---|---|
| `ait-ort-cuda.ait` | Not applicable (ONNX Runtime CUDA) |
| `trt-default.ait` | 32–256 (default single dynamic profile, no buckets) |
| `trt-linear-4.ait` | 32–88, 89–144, 145–200, 201–256 |
| `trt-log-4.ait` | 32–54, 55–91, 92–153, 154–256 |

The benchmark replays batch size 32 at every inclusive sequence length 32–256, using the same
fixed FiQA batch per length for all four backends: four untimed warmup calls followed by
`--repeats` timed calls (default 10). The AITune ONNX Runtime checkpoint copies logits into Torch-owned CUDA
buffers, so its measured latency includes that copy overhead. Latencies are raw per-call
measurements including CUDA synchronization. The benchmark does not load an eager PyTorch model or
check correctness. JSON includes
individual latencies, loaded TensorRT profile shapes, the observed profile per length, and
speedups versus the AITune ONNX Runtime baseline over the same length interval. Bucket throughput
divides the number of sequences by total timed seconds across the entire inclusive range. The
summary labels bucketed profiles at their loaded opt length and the single-profile control at the
midpoint of its range.

## Optional Correctness Validation

Run this separately to check the saved checkpoints against eager PyTorch. Validation checks
all tokens in the fixed FiQA batches, requires a minimum cosine of 0.90, and reports maximum
absolute logit error. Use `--backend` to check just one checkpoint and `--max-length` to cap the
range (default 256).

```sh
python examples/ModernBERT/validate.py --checkpoints /path/to/run
```

To find the last sequence length completed by the ORT timing workload before a CUDA OOM or
allocator retry, run the ORT-only probe. It does not load the eager reference or any TensorRT
checkpoints.

```sh
python examples/ModernBERT/probe_ort_memory.py --checkpoints /path/to/run
```

## Plot Bucket Throughput

Install Matplotlib separately (`uv pip install matplotlib`), then run from the repository root:

```sh
python examples/ModernBERT/plot_benchmark.py /path/to/run/results.json
python examples/ModernBERT/plot_benchmark.py /path/to/run/results.json --log-y --output throughput-log.png
```

The chart shows sequences per second at every measured sequence length, with one color per backend
and one line style per batch size. Current reports sweep the full 32–256 length range; for older
reports that recorded only TensorRT bucket edges, edge labels are equally spaced so adjacent
lengths stay readable. The script skips mixed-length results. By default it saves
`bucket-throughput.png` (or `bucket-throughput-log.png` with `--log-y`) next to the JSON.
No GPU is needed.
