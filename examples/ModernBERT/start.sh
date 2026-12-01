#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euox pipefail

example_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$example_dir/../.." && pwd)"
run_dir="$example_dir/checkpoints/$(date -u +%Y%m%dT%H%M%SZ)"
venv="$repo_dir/.venv"
sha="$(git -C "$repo_dir" rev-parse --short HEAD 2>/dev/null)"
note="${2:-}(${sha})"

mkdir -p "$run_dir"
echo "$note" > "$run_dir/note.txt"

"$venv/bin/python" "$example_dir/tune.py" --output "$run_dir"

TORCHINDUCTOR_COMPILE_THREADS=1 \
PYTORCH_ALLOC_CONF=expandable_segments:True \
    "$venv/bin/python" "$example_dir/benchmark.py" --checkpoints "$run_dir" --output "$run_dir/results.json" "${@:2}"

"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note"
"$venv/bin/python" "$example_dir/plot_benchmark.py" "$run_dir/results.json" --note "$note" --log-y
