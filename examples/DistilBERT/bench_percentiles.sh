#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# -ne 1 || ! -d "$1" ]]; then
    echo "Usage: $0 V2_CHECKPOINT_DIRECTORY" >&2
    exit 1
fi

example_dir="$(dirname "${BASH_SOURCE[0]}")"
git_sha="$(git -C "$example_dir" rev-parse HEAD)"
output="$1/p-percentiles-200"
mkdir -- "$output"

reports=()
for backend in trt-default trt-linear-8 trt-log-8; do
    report="$output/$backend-results.json"
    python "$example_dir/benchmark.py" --checkpoints "$1" --backend "$backend" \
        --backend-cfg-name 8_buckets --batch-size 2 --warmup 10 --repeats 200 \
        --name trt-percentiles --git-sha "$git_sha" --output "$report"
    reports+=("$report")
done

python "$example_dir/benchmark.py" --merge "${reports[@]}" \
    --backend-cfg-name 8_buckets --batch-size 2 --output "$output/results.json"
for percentile in 90 95 50; do
    python "$example_dir/plot_benchmark.py" "$output/results.json" --baseline trt-default \
        --percentile "$percentile" --note "8 buckets | batch size 2 | 200 timed batches per length | default opt=64"
done
