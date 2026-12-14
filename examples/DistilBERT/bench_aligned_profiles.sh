#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 || ( $# -eq 2 && ! -f "$2" ) ]]; then
    echo "Usage: bash $0 NEW_RUN_DIRECTORY [V2_RESULTS_JSON]" >&2
    exit 1
fi

output="$1"
example_dir="$(dirname "${BASH_SOURCE[0]}")"
git_sha="$(git -C "$example_dir" rev-parse HEAD)"
mkdir -- "$output"

reports=()
for backend in trt-default trt-fixed-manual-profile trt-linear-8 trt-log-8; do
    python "$example_dir/tune.py" --backend "$backend" --backend-cfg-name aligned_buckets +        --batch-size 2 --output "$output"
    report="$output/$backend-results.json"
    python "$example_dir/benchmark.py" --checkpoints "$output" --backend "$backend" +        --backend-cfg-name aligned_buckets --batch-size 2 --warmup 10 --repeats 200 +        --name trt-aligned-profiles --git-sha "$git_sha" --output "$report"
    reports+=("$report")
done

python "$example_dir/benchmark.py" --merge "${reports[@]}" --backend-cfg-name aligned_buckets +    --batch-size 2 --output "$output/results.json"

plot_input="$output/results.json"
if [[ $# -eq 2 ]]; then
    plot_input="$output/comparison-p90.json"
    python - "$output/results.json" "$2" "$plot_input" <<'PY'
import json
import sys
from pathlib import Path

fresh_path, old_path, output = map(Path, sys.argv[1:])
fresh = json.loads(fresh_path.read_text(encoding="utf-8"))
old = json.loads(old_path.read_text(encoding="utf-8"))
label = "trt-linear-8 (v2, 5–255)"
cases = [
    {
        "backend": label,
        "batch_size": case["batch_size"],
        "sequence_length": case["sequence_length"],
        "p90_ms": case["p90_ms"],
    }
    for case in old["cases"]
    if case["backend"] == "trt-linear-8" and case["batch_size"] == 2 and 5 <= case["sequence_length"] <= 255
]
if sorted(case["sequence_length"] for case in cases) != list(range(5, 256)):
    raise ValueError("Expected one v2 linear result for each length from 5 through 255 at batch size 2")

comparison = {
    "sequence_lengths": fresh["sequence_lengths"],
    "backends": fresh["backends"],
    "cases": [
        {key: case[key] for key in ("backend", "batch_size", "sequence_length", "p90_ms")}
        for case in fresh["cases"]
    ] + cases,
    "comparison_source": {"report": str(old_path), "git_sha": old["git_sha"], "backend": "trt-linear-8"},
}
with output.open("x", encoding="utf-8") as stream:
    json.dump(comparison, stream, indent=2)
PY
fi

python "$example_dir/plot_benchmark.py" "$plot_input" --baseline trt-default --percentile 90 \
    --note "1–256 tokens | batch size 2 | 200 timed batches per length | default opt=64"
