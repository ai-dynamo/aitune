#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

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

"$venv/bin/python" "$example_dir/tune.py" --output "$run_dir" > "$run_dir/tune.log" 2>&1
PYTORCH_ALLOC_CONF=expandable_segments:True "$venv/bin/python" "$example_dir/benchmark.py" \
    --checkpoints "$run_dir" --output "$run_dir/results.json" --name "$name" --git-sha "$sha" "$@"
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note"
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note" --log-y
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note" --baseline trt-default
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note" --tokens-per-second

