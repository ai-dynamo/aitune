---
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
title: "DistilBERT"
---

# DistilBERT

Benchmark the Apache-2.0-licensed [distilbert/distilbert-base-cased](https://huggingface.co/distilbert/distilbert-base-cased)
masked language model at revision `6ea81172465e8b0ad3fddeed32b986cdcdcffcf0`. All four backends
use FP16 weights and return FP16 logits. The model accepts `input_ids` and `attention_mask`,
without `token_type_ids`, and supports up to 512 positions.

| Backend | Execution path |
|---|---|
| `ait-ort-cuda` | PyTorch → ONNX → ONNX Runtime CUDA |
| `trt-default` | PyTorch → ONNX → TensorRT with one explicit min/opt/max profile: BS×32, BS×64, BS×256 |
| `trt-linear-4` | PyTorch → ONNX → TensorRT with four linear buckets |
| `trt-log-4` | PyTorch → ONNX → TensorRT with four logarithmic buckets |

Use an NVIDIA GPU and an active environment with editable AITune, CUDA PyTorch, TensorRT,
CUDA ONNX Runtime, Transformers 4.57.6, and Matplotlib. If no environment is active, the
launcher uses the repository's `.venv`. The first run needs access to Hugging Face.

Commit your changes before starting the benchmark so the plot label identifies the code you run.
From this directory, run:

```sh
python start.py --name baseline --backend-cfg-name 4_buckets --batch-size 32
```

The benchmark repeats one [FiQA](../ModernBERT/README.md) passage per batch at batch size 32.
The benchmark covers 1 through 256 tokens, including special tokens. The bundled corpus keeps one
passage for every length from 5 through 256. For lengths 1–4 the generator truncates the shortest
passage and keeps its final `[SEP]`; length 1 is `[SEP]` alone. Only `trt-default` pads shorter
inputs to 32 tokens with zero token IDs and a zero attention mask. Padding is prepared before timing;
reported sequence lengths and token throughput count only unpadded tokens.
By default, it measures 12 calls after four warmup calls at each length. Pass `--repeats N`
to `benchmark.py` to change the count. The launcher measures wall-clock time for all backends.
For standalone TensorRT measurements, `--trt-timings` measures engine execution or CUDA graph
replay only, excluding preparation of inputs and outputs.

The bundled passages come from [BEIR's FiQA dataset](https://huggingface.co/datasets/BeIR/fiqa)
under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the
[metadata](data/fiqa_5_256.meta.json) for source and tokenizer revisions.
To rebuild the dataset, install `pyarrow` and run `python prepare_dataset.py`.

The launcher benchmarks each backend sequentially in a fresh process and saves the combined
results in `results.json` next to the individual `<backend>-results.json` files. It also saves
SVG plots for linear and log sequences per second, tokens per second (`bucket-token-throughput.svg`),
speedup relative to `trt-default` (`bucket-speedup.svg`), and median batch latency by sequence
length (`bucket-latency.svg`). It saves the four AITune checkpoints under
`checkpoints/bench_<name>_<configuration>_<batch size>/`. The summary reports the median latency over the full sweep and
the total sequences divided by the total measured time.

To benchmark a single backend without rerunning the full sweep, run for example:

```sh
python benchmark.py --backend trt-default --checkpoints checkpoints/bench_baseline_4_buckets_32 \
    --backend-cfg-name 4_buckets --batch-size 32 \
    --output trt-default-results.json --name trt-default --git-sha "$(git rev-parse HEAD)"
```

A standalone TensorRT run does not need the ONNX Runtime checkpoint and does not report relative speedup.

To replay the existing v2 TensorRT checkpoints for eight buckets and batch size two, run:

```sh
bash bench_percentiles.sh checkpoints/bench_bench_8_buckets_2
```

The script runs 10 warm-up batches and measures 200 batches per sequence length and backend.
It does not tune or run ONNX Runtime. It writes raw timings and separate P90, P95, and P50
speedup plots to the new `p-percentiles-200/` subdirectory. Each plot divides the latency
of `trt-default` (opt=64) by the backend latency at the same percentile and sequence length.
The saved v2 linear and log checkpoints start at width 5. When replaying those engines, the
benchmark leaves unsupported widths blank and lists the excluded lengths in the results.

Pass `2` or `4` after the checkpoint path to round each input width up to that multiple and
plot P90 speedup only. Padding uses zero token IDs and a zero attention mask; `trt-default`
still pads to at least 32 tokens. Results record the padded width and exclude unsupported
lengths from the combined summaries. The plots keep the original 1–255 token axis and leave
unsupported points blank. Output goes to `p-percentiles-200-pad2/` or `p-percentiles-200-pad4/`.

To tune single-shape TensorRT engines and overlay their P90 speedup on the unpadded curves, run:

```sh
bash bench_static_profiles.sh checkpoints/bench_bench_8_buckets_2
```

The script fixes the batch size at two and tunes one engine each for 32, 64, 128, and 192 tokens.
It measures each engine and `trt-default` at the matching lengths with 10 warm-ups and 200 timed
batches. The new `static-profiles/` directory contains the checkpoints, results JSON, and
`bucket-speedup-p90-static.svg`. The markers use the fresh default baseline; the curves keep
the default baseline from `p-percentiles-200/results.json`.

To tune new engines and compare P90 at batch size two for every length from 1 through 256, run:

```sh
bash bench_aligned_profiles.sh checkpoints/bench_aligned_8_buckets_2 \
  checkpoints/bench_bench_8_buckets_2/p-percentiles-200/results.json
```

The new default uses one min/opt/max profile of `1/64/256` and does not pad short inputs.
The other engines use nine manual buckets, eight linear buckets, or eight log buckets.
Each bucket finds the closest optimum to its midpoint divisible by 8, then 4, then 2.
If no alignment fits, it uses the floor midpoint. Ties go to the lower optimum.
Each length uses 10 warm-up calls and 200 timed calls. The output directory must not exist.
The optional v2 results file adds the historical linear P90 curve over 5–255 against the new default.

To plot median batch latency or tokens per second from saved results without rerunning the benchmark:

```sh
python plot_benchmark.py checkpoints/bench_baseline_4_buckets_32/results.json --latency --output latency.png
python plot_benchmark.py checkpoints/bench_baseline_4_buckets_32/results.json --tokens-per-second --output tokens.png
```

Plots are saved next to `results.json` by default. To write a PNG instead, pass `--output plot.png`.

To run the full matrix (4, 8, and 16 profiles; batch sizes 2, 4, 8, 16, and 32) and
plot throughput against latency for each profile count:

```sh
bash bench.sh
for profiles in 4 8 16; do
    python plot_throughput_latency.py --profiles "$profiles" --seq-len 100
done
```

The script saves both an SVG and a PNG next to the checkpoints. Pass `--profiles 8` or `--profiles 16`
for the other sweeps, and `--output-dir` to write into an existing alternative directory. The script
never overwrites existing files, so use an empty output folder if plots with the same name already
exist.

To generate a standalone 3D HTML report from the saved benchmark matrix, run:

```sh
python generate_3d_report.py --output checkpoints/distilbert-3d-report-new.html
```

The report reads all five batch sizes for each of the 4-, 8-, and 16-profile sweeps. It embeds
latency and throughput measurements from the saved results and loads Plotly from a public CDN.
Pass `--checkpoints` to read a different results directory. If `--output` is omitted, the script
writes `distilbert-3d-report.html` in the results directory. Existing files are not overwritten.
Measurements are rounded to two decimal places in the HTML by default. Pass `--full-precision` to keep
the saved precision.

To create a ZIP of the results, plots, and logs without GPU-specific engines and cache:

```sh
python -m zipfile -c distilbert-results.zip checkpoints/*.html checkpoints/*.png checkpoints/*.svg \
    checkpoints/bench_bench_*/*results.json checkpoints/bench_bench_*/*.svg \
    checkpoints/bench_bench_*/*.log checkpoints/bench_bench_*/note.txt checkpoints/bench_bench_*/log.tgz
```
