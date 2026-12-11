# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[3] / ".github/scripts/compatibility_matrix.py"
CUDA_JOBS = {
    ("cu128", "torch28", "3.12"),
    ("cu128", "torch29", "3.12"),
    ("cu128", "torch211", "3.12"),
    ("cu130", "torch29", "3.12"),
    ("cu130", "torch210", "3.12"),
    ("cu130", "torch211", "3.12"),
    ("cu130", "torch212", "3.12"),
    ("cu130", "torch213", "3.12"),
    ("cu130", "torch214", "3.14"),
    ("cu132", "torch215", "3.14"),
}
NVCR_TAGS = {"25.08", "25.10", "26.01", "26.03", "26.05", "26.06", "26.08", "26.10"}


@pytest.mark.parametrize(
    ("selectors", "cuda_jobs", "nvcr_tags"),
    [
        (("None", "None", "None"), CUDA_JOBS, NVCR_TAGS),
        (("cu130", "None", "None"), {job for job in CUDA_JOBS if job[0] == "cu130"}, NVCR_TAGS),
        (("None", "2.12", "None"), {("cu130", "torch212", "3.12")}, NVCR_TAGS),
        (("None", "None", "26.10"), CUDA_JOBS, {"26.10"}),
        (("cu130", "2.12", "26.10"), {("cu130", "torch212", "3.12")}, {"26.10"}),
        (("cu128", "2.12", "None"), set(), NVCR_TAGS),
    ],
)
def test_filter_matrix(
    selectors: tuple[str, str, str], cuda_jobs: set[tuple[str, str, str]], nvcr_tags: set[str]
) -> None:
    result = subprocess.run([sys.executable, str(SCRIPT), *selectors], check=True, capture_output=True, text=True)
    matrices = {key: json.loads(value) for key, value in (line.split("=", 1) for line in result.stdout.splitlines())}
    assert len(matrices["cuda"]) == len(cuda_jobs)
    assert {
        (job["cuda"]["uv_torch_backend"], job["torch"], job["python_version"]) for job in matrices["cuda"]
    } == cuda_jobs
    assert len(matrices["nvcr"]) == len(nvcr_tags)
    assert {job["nvcr"] for job in matrices["nvcr"]} == nvcr_tags
    for job in matrices["nvcr"]:
        assert job.get("extra_packages") == ("numpy<2.0 pyarrow<26" if job["nvcr"] == "25.08" else None)
