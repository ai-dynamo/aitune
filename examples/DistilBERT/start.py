# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import os
import subprocess
import tarfile
from functools import partial
from pathlib import Path

from tune import BACKENDS_CONFIG


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune and benchmark DistilBERT.")
    parser.add_argument("-n", "--name", type=str, default="baseline", help="Label for the benchmark run.")
    parser.add_argument(
        "-r",
        "--run-dir",
        type=Path,
        help="Output directory (default: checkpoints/bench_<name>_<configuration>_<batch size>).",
    )
    parser.add_argument("-c", "--backend-cfg-name", type=str, required=True, help="Profile configuration name.")
    parser.add_argument("-b", "--batch-size", type=int, default=1, help="Batch size for tuning.")
    args = parser.parse_args()

    benchmark_configs = ["--backend-cfg-name", args.backend_cfg_name, "--batch-size", str(args.batch_size)]

    example_dir = Path(__file__).resolve().parent
    repo_dir = example_dir.parents[1]
    run_dir = (
        args.run_dir or example_dir / "checkpoints" / f"bench_{args.name}_{args.backend_cfg_name}_{args.batch_size}"
    )
    python = Path(os.environ.get("VIRTUAL_ENV") or repo_dir / ".venv") / "bin" / "python"
    name = f"DistilBERT {args.name}, cfg={args.backend_cfg_name}, bs={args.batch_size}"
    sha = subprocess.check_output(["git", "-C", repo_dir, "rev-parse", "HEAD"], text=True).strip()
    gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"], text=True
    ).strip()
    note = f"{name} ({sha[:7]}) - {gpu}"
    run = partial(subprocess.run, check=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "note.txt").write_text(f"{note}\n", encoding="utf-8")

    tune_log = run_dir / "tune.log"
    print(f"Tuning DistilBERT. Logs: {tune_log}", flush=True)
    with tune_log.open("w", encoding="utf-8") as log:
        for backend in BACKENDS_CONFIG[args.backend_cfg_name]:
            run(
                [python, example_dir / "tune.py", "--backend", backend, "--output", run_dir, *benchmark_configs],
                stdout=log,
                stderr=subprocess.STDOUT,
            )

    bench_log = run_dir / "bench.log"
    benchmark = [python, example_dir / "benchmark.py"]
    with bench_log.open("w", encoding="utf-8") as log:
        for backend in BACKENDS_CONFIG[args.backend_cfg_name]:
            run(
                [
                    *benchmark,
                    "--backend",
                    backend,
                    "--checkpoints",
                    run_dir,
                    "--output",
                    run_dir / f"{backend}-results.json",
                    "--name",
                    name,
                    "--git-sha",
                    sha,
                    *benchmark_configs,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
    results = run_dir / "results.json"
    reports = [run_dir / f"{backend}-results.json" for backend in BACKENDS_CONFIG[args.backend_cfg_name].keys()]
    run([*benchmark, "--output", results, "--merge", *reports, *benchmark_configs])

    plot = [python, example_dir / "plot_benchmark.py", results, "--note", note]
    for options in ((), ("--log-y",), ("--baseline", "trt-default"), ("--tokens-per-second",), ("--latency",)):
        run([*plot, *options])

    with tarfile.open(run_dir / "log.tgz", "w:gz") as archive:
        archive.add(tune_log, arcname=tune_log.name)
        for pattern in ("aitune-cache/*/*/TensorRTBackend_*/build.log", "*results.json", "*.svg"):
            for path in run_dir.glob(pattern):
                archive.add(path, arcname=path.relative_to(run_dir))


if __name__ == "__main__":
    main()
