#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# -ne 1 || ! -f "$1/trt-default.ait" || ! -f "$1/p-percentiles-200/results.json" ]]; then
    echo "Usage: $0 V2_CHECKPOINT_DIRECTORY" >&2
    exit 1
fi

example_dir="$(dirname "${BASH_SOURCE[0]}")"
git_sha="$(git -C "$example_dir" rev-parse HEAD)"
output="$1/static-profiles"
mkdir -- "$output"

widths=(32 64 128 192)
config=(--backend-cfg-name 8_buckets --batch-size 2)
replay=("${config[@]}" --warmup 10 --repeats 200 --name trt-static --git-sha "$git_sha")
for width in "${widths[@]}"; do
    python "$example_dir/tune.py" "${config[@]}" --backend "trt-$width" --output "$output"
done

reports=("$output/trt-default-results.json")
python "$example_dir/benchmark.py" "${replay[@]}" --backend trt-default --checkpoints "$1" \
    --output "${reports[0]}" --sequence-lengths "${widths[@]}"
for width in "${widths[@]}"; do
    report="$output/trt-$width-results.json"
    python "$example_dir/benchmark.py" "${replay[@]}" --backend "trt-$width" --checkpoints "$output" --output "$report"
    reports+=("$report")
done

python "$example_dir/benchmark.py" "${config[@]}" --merge "${reports[@]}" --output "$output/results.json"
python "$example_dir/plot_benchmark.py" "$1/p-percentiles-200/results.json" --baseline trt-default \
    --percentile 90 --marker-results "$output/results.json" --output "$output/bucket-speedup-p90-static.svg" \
    --note "Batch size 2 | curves use the original default; static points use the fresh default"
