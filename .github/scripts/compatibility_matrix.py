# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generate the CUDA Python and NVCR container compatibility matrices."""

import argparse
import json
import sys

NVCR_TAGS = ("25.08", "25.10", "26.01", "26.03", "26.05", "26.06", "26.08", "26.10")
CUDA_CONFIG = {
    "cu128": {
        "cuda_image": "12.9.2-devel-ubuntu24.04",
        "cuda_major": 12,
        "uv_extra_args": (
            "nvidia-cuda-runtime-cu13==0.0.0a0 cupy-cuda12x tensorrt-cu12 --excludes ./cu12-excludes.txt "
            "--reinstall-package tensorrt-cu12 --reinstall-package tensorrt-cu12-bindings "
            "--reinstall-package tensorrt-cu12-libs"
        ),
    },
    "cu130": {"cuda_image": "13.0.3-devel-ubuntu24.04", "cuda_major": 13, "uv_extra_args": ""},
    "cu132": {"cuda_image": "13.0.3-devel-ubuntu24.04", "cuda_major": 13, "uv_extra_args": ""},
}
CUDA_TORCH_VERSIONS = (
    # PyPI lacks Torch-TensorRT 2.10 and PyPI/PyTorch lack Torch 2.13 for CUDA 12.
    ("cu128", "3.12", ("2.8", "2.9", "2.11")),
    ("cu130", "3.12", ("2.9", "2.10", "2.11", "2.12", "2.13")),
    ("cu130", "3.14", ("2.14",)),
    ("cu132", "3.14", ("2.15",)),
)


def main() -> None:
    """Print both filtered matrices as GitHub Actions output lines."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cuda")
    parser.add_argument("torch")
    parser.add_argument("nvcr")
    args = parser.parse_args()

    cuda_jobs = [
        {
            "python_version": python,
            "torch": "torch" + torch.replace(".", ""),
            "cuda": {"uv_torch_backend": cuda, **CUDA_CONFIG[cuda]},
        }
        for cuda, python, torch_versions in CUDA_TORCH_VERSIONS
        for torch in torch_versions
        if args.cuda in ("None", cuda) and args.torch in ("None", torch)
    ]
    nvcr_jobs = [{"nvcr": tag} for tag in NVCR_TAGS if args.nvcr in ("None", tag)]
    for job in nvcr_jobs:
        if job["nvcr"] == "25.08":
            job["extra_packages"] = "numpy<2.0 pyarrow<26"

    sys.stdout.write(f"cuda={json.dumps(cuda_jobs)}\nnvcr={json.dumps(nvcr_jobs)}\n")


if __name__ == "__main__":
    main()
