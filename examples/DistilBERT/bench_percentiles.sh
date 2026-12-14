#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

pad_multiple="${2:-1}"
if [[ $# -lt 1 || $# -gt 2 || ! -d "$1" || ! "$pad_multiple" =~ ^[124]$ ]]; then
    echo "Usage: $0 V2_CHECKPOINT_DIRECTORY [1|2|4]" >&2
    exit 1
fi

example_dir="$(dirname "${BASH_SOURCE[0]}")"
git_sha="$(git -C "$example_dir" rev-parse HEAD)"
output="$1/p-percentiles-200"
percentiles=(90 95 50)
note="8 buckets | batch size 2 | 200 timed batches per length | default opt=64"
if [[ "$pad_multiple" != 1 ]]; then
    output+="-pad$pad_multiple"
    percentiles=(90)
    note+=" | padded to a multiple of $pad_multiple"
fi
mkdir -- "$output"

reports=()
for backend in trt-default trt-linear-8 trt-log-8; do
    report="$output/$backend-results.json"
    python "$example_dir/benchmark.py" --checkpoints "$1" --backend "$backend" \
        --backend-cfg-name 8_buckets --batch-size 2 --warmup 10 --repeats 200 --pad-multiple "$pad_multiple" \
        --sequence-lengths {1..255} \
        --name trt-percentiles --git-sha "$git_sha" --output "$report"
    reports+=("$report")
done

python "$example_dir/benchmark.py" --merge "${reports[@]}" \
    --backend-cfg-name 8_buckets --batch-size 2 --output "$output/results.json"
for percentile in "${percentiles[@]}"; do
    python "$example_dir/plot_benchmark.py" "$output/results.json" --baseline trt-default \
        --percentile "$percentile" --note "$note"
done
