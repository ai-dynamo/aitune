#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

example_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$example_dir/../.." && pwd)"
run_dir="${1:-$example_dir/checkpoints/$(date -u +%Y%m%dT%H%M%SZ)}"
venv="$example_dir/.venv"

if [[ ! -x "$venv/bin/python" ]]; then
    uv venv --python 3.12 "$venv"
fi
uv pip install --python "$venv/bin/python" --torch-backend "${TORCH_BACKEND:-cu130}" \
    --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match \
    torch 'tensorrt>=11,<12' 'tensorrt-cu13>=11,<12' 'transformers>=4.57.6,<5' \
    tokenizers huggingface-hub tabulate --editable "$repo_dir"
uv pip install --python "$venv/bin/python" --index-url \
    https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-13/pypi/simple/ \
    --no-deps --upgrade-package onnxruntime-gpu onnxruntime-gpu

onnx_path="${MODERNBERT_ONNX:-$(HF_HUB_DISABLE_XET=1 "$venv/bin/python" -c '
from huggingface_hub import hf_hub_download
print(hf_hub_download("answerdotai/ModernBERT-base", "onnx/model.onnx",
                      revision="8949b909ec900327062f0ebf497f51aef5e6f0c8"))
')}"
"$venv/bin/python" "$example_dir/tune.py" --output "$run_dir"
"$venv/bin/python" "$example_dir/benchmark.py" --onnx "$onnx_path" \
    --checkpoints "$run_dir" --output "$run_dir/results.json"
