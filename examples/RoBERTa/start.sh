#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euox pipefail

name="RoBERTa ${1:-baseline}"
example_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
run_dir="${2:-$example_dir/checkpoints/$(date -u +%Y%m%dT%H%M%SZ)}"
repo_dir="$(cd -- "$example_dir/../.." && pwd)"
venv="${VIRTUAL_ENV:-$repo_dir/.venv}"
sha="$(git -C "$repo_dir" rev-parse HEAD)"
gpu=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader)
note="$name (${sha:0:7}) - $gpu"
if (( $# > 0 )); then
    shift
fi

mkdir -p "$run_dir"
printf '%s\n' "$note" > "$run_dir/note.txt"

"$venv/bin/python" "$example_dir/tune.py" --backend ait-ort-cuda --output "$run_dir" > "$run_dir/tune.log" 2>&1
"$venv/bin/python" "$example_dir/tune.py" --backend trt-default --output "$run_dir" >> "$run_dir/tune.log" 2>&1
# "$venv/bin/python" "$example_dir/tune.py" --backend trt-linear-4 --output "$run_dir" >> "$run_dir/tune.log" 2>&1
"$venv/bin/python" "$example_dir/tune.py" --backend trt-log-4 --output "$run_dir" >> "$run_dir/tune.log" 2>&1


export PYTORCH_ALLOC_CONF=expandable_segments:True

"$venv/bin/python" "$example_dir/benchmark.py" --backend "ait-ort-cuda" --checkpoints "$run_dir" --output "$run_dir/ait-ort-cuda-results.json" --name "$name" --git-sha "$sha" 
"$venv/bin/python" "$example_dir/benchmark.py" --backend "trt-default" --checkpoints "$run_dir" --output "$run_dir/trt-default-results.json" --name "$name" --git-sha "$sha"
# "$venv/bin/python" "$example_dir/benchmark.py" --backend "trt-linear-4" --checkpoints "$run_dir" --output "$run_dir/trt-linear-4-results.json" --name "$name" --git-sha "$sha"
"$venv/bin/python" "$example_dir/benchmark.py" --backend "trt-log-4" --checkpoints "$run_dir" --output "$run_dir/trt-log-4-results.json" --name "$name" --git-sha "$sha"
# "$venv/bin/python" "$example_dir/benchmark.py" --backend "trt-manual-3" --checkpoints "$run_dir" --output "$run_dir/trt-manual-3-results.json" --name "$name" --git-sha "$sha"

"$venv/bin/python" "$example_dir/benchmark.py" --output "$run_dir/results.json" --merge \
     "$run_dir/ait-ort-cuda-results.json" \
     "$run_dir/trt-default-results.json" \
     "$run_dir/trt-linear-4-results.json" \
     "$run_dir/trt-log-4-results.json" \
     "$run_dir/trt-manual-3-results.json"

"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note"
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note" --log-y
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note" --baseline trt-default
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note" --tokens-per-second

(cd $run_dir && tar -czf log.tgz tune.log aitune-cache/*/*/TensorRTBackend_*/build.log *results.json *.png)
