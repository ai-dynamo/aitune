#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euox pipefail

example_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$example_dir/../.." && pwd)"
run_dir="$example_dir/checkpoints/$(date -u +%Y%m%dT%H%M%SZ)"
venv="${VIRTUAL_ENV:-$repo_dir/.venv}"
sha="$(git -C "$repo_dir" rev-parse HEAD)"
name="RoBERTa ${1:-baseline}"
gpu=$(nvidia-smi --query-gpu=name,compute_cap --format=csv,noheader)
note="$name (${sha:0:7}) - $gpu"
if (( $# > 0 )); then
    shift
fi

mkdir -p "$run_dir"
printf '%s\n' "$note" > "$run_dir/note.txt"

"$venv/bin/python" "$example_dir/tune.py" --backend ait-ort-cuda --output "$run_dir" > "$run_dir/tune.log" 2>&1
"$venv/bin/python" "$example_dir/tune.py" --backend trt-default --output "$run_dir" >> "$run_dir/tune.log" 2>&1
"$venv/bin/python" "$example_dir/tune.py" --backend trt-linear-4 --output "$run_dir" >> "$run_dir/tune.log" 2>&1
"$venv/bin/python" "$example_dir/tune.py" --backend trt-log-4 --output "$run_dir" >> "$run_dir/tune.log" 2>&1

benchmark() {
    local checkpoint="$1" backend report
    shift
    backend="${checkpoint##*/}"
    backend="${backend%.ait}"
    report="$run_dir/$backend-results.json"
    PYTORCH_ALLOC_CONF=expandable_segments:True "$venv/bin/python" "$example_dir/benchmark.py" \
        --backend "$backend" --checkpoints "$run_dir" --output "$report" --name "$name" --git-sha "$sha" "$@"
    reports+=("$report")
}

reports=()
benchmark "$run_dir/ait-ort-cuda.ait" "$@"
benchmark "$run_dir/trt-default.ait" "$@"
benchmark "$run_dir"/trt-linear-*.ait "$@"
benchmark "$run_dir"/trt-log-*.ait "$@"
"$venv/bin/python" "$example_dir/benchmark.py" --merge "${reports[@]}" --output "$run_dir/results.json"
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note"
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note" --log-y
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note" --baseline trt-default
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note" --tokens-per-second

tar -czf "$run_dir/log.tgz" -C "$run_dir" "tune.log" aitune-cache/*/*/TensorRTBackend_*/build.log *results.json *.png
