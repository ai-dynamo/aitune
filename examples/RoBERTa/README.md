---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "RoBERTa"
---

# RoBERTa

Benchmark the MIT-licensed [FacebookAI/roberta-base](https://huggingface.co/FacebookAI/roberta-base)
masked language model at revision `e2da8e2f`. All four benchmarked backends use FP16 weights
and return FP16 logits.

| Backend | Execution path |
|---|---|
| `ait-ort-cuda` | PyTorch → ONNX → ONNX Runtime CUDA |
| `trt-default` | PyTorch → ONNX → TensorRT with one dynamic profile |
| `trt-linear-4` | PyTorch → ONNX → TensorRT with four linear buckets |
| `trt-log-4` | PyTorch → ONNX → TensorRT with four logarithmic buckets |

Use an NVIDIA GPU and an active environment with editable AITune, CUDA PyTorch, TensorRT,
CUDA ONNX Runtime, Transformers 4.57.6, and Matplotlib. If no environment is active, the
launcher uses the repository's `.venv`. The first run needs access to Hugging Face.

Commit your changes before starting the benchmark so the plot label identifies the code you run.
From this directory, run:

```sh
python start.py "baseline"
```

The benchmark repeats one [FiQA](../ModernBERT/README.md) passage per batch at batch size 32.
The bundled dataset contains one passage for every RoBERTa sequence length from 32 through 512,
including special tokens, so the sweep needs no padding or truncation.
By default, it measures 12 calls after four warmup calls at each length. Pass `--repeats N`
to `benchmark.py` to change the count. TensorRT timings use CUDA events around engine execution
or CUDA graph replay and exclude input and output preparation. ONNX Runtime timings use wall-clock
time for the full call. Speedups against ONNX Runtime therefore compare different timing scopes.

To rebuild the dataset from the pinned FiQA corpus, install `pyarrow` and run `python prepare_dataset.py`.

The launcher benchmarks each backend sequentially in a fresh process and saves the combined
results in `results.json` next to the individual `<backend>-results.json` files. It also saves
SVG plots for linear and log sequences per second, tokens per second (`bucket-token-throughput.svg`),
speedup relative to `trt-default` (`bucket-speedup.svg`), and median batch latency by sequence
length (`bucket-latency.svg`). It saves the four AITune checkpoints under
`checkpoints/<UTC timestamp>/`. The summary reports the median latency over the full sweep and
the total sequences divided by the total measured time.

To benchmark a single backend without rerunning the full sweep, run for example:

```sh
python benchmark.py --backend trt-default --checkpoints "checkpoints/<UTC timestamp>" \
    --output trt-default-results.json --name trt-default --git-sha "$(git rev-parse HEAD)"
```

A standalone TensorRT run does not need the ONNX Runtime checkpoint and does not report relative speedup.

To plot median batch latency or tokens per second from saved results without rerunning the benchmark:

```sh
python plot_benchmark.py "checkpoints/<UTC timestamp>/results.json" --latency
python plot_benchmark.py "checkpoints/<UTC timestamp>/results.json" --tokens-per-second
```

Plots are saved next to `results.json` by default. To write a PNG instead, pass `--output plot.png`.

To plot throughput against latency for all four backends across batch sizes 2, 4, 8, 16, and 32:

```sh
python plot_throughput_latency.py --profiles 4 --seq-len 100
```

The script saves both an SVG and a PNG next to the checkpoints. Pass `--profiles 8` or `--profiles 16`
for the other sweeps, and `--output-dir` to write into an existing alternative directory. The script
never overwrites existing files, so use an empty output folder if plots with the same name already
exist.

To generate a standalone 3D HTML report from the saved benchmark matrix, run:

```sh
python generate_3d_report.py --output checkpoints/roberta-3d-report-new.html
```

The report reads all five batch sizes for each of the 4-, 8-, and 16-profile sweeps. It embeds
latency and throughput measurements from the saved results and loads Plotly from a public CDN.
Pass `--checkpoints` to read a different results directory. If `--output` is omitted, the script
writes `roberta-3d-report.html` in the results directory. Existing files are not overwritten.
Measurements are rounded to two decimal places in the HTML by default. Pass `--full-precision` to keep
the saved precision.
