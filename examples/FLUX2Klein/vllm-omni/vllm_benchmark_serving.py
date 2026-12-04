# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare eager, compiled, and AITune vLLM-Omni image serving with AIPerf."""

import argparse
import json
import os
import subprocess
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from vllm_common import CHECKPOINT_PATH_ENV, add_common_arguments, get_checkpoint_path

MODES = ("baseline", "compile", "aitune")
# `vllm serve` cannot receive an engine class object, so the AITune runner is selected by its import path.
# vLLM-Omni gives this override precedence over the engine and platform runners.
AITUNE_STAGE_OVERRIDES = {"0": {"diffusion_model_runner_cls": "vllm_common.Flux2KleinAITuneModelRunner"}}
REQUEST_INPUTS = {
    "size": "1024x1024",
    "num_inference_steps": 4,
    "guidance_scale": 1.0,
    "seed": 0,
    "generator_device": "cpu",
}
SERVER_STARTUP_TIMEOUT_S = 1800
SERVER_SHUTDOWN_TIMEOUT_S = 120


def parse_args():
    parser = argparse.ArgumentParser()
    add_common_arguments(parser)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--request-count", type=int, default=50)
    parser.add_argument("--warmup-request-count", type=int, default=5)
    return parser.parse_args()


@contextmanager
def serve(args, mode):
    log_path = args.output_dir / f"vllm-serve-{mode}.log"
    print(f"Starting the {mode} server; log: {log_path}", flush=True)
    with log_path.open("w") as log:
        server = subprocess.Popen(
            _get_serve_command(args, mode), env=_get_serve_env(args), stdout=log, stderr=subprocess.STDOUT
        )
        try:
            _wait_until_ready(server, args.port, log_path)
            yield
        finally:
            _stop_server(server)


def run_aiperf(args, prompts_path, concurrency, artifact_dir):
    subprocess.run(
        [
            "aiperf",
            "profile",
            f"--model={args.model}",
            "--tokenizer=builtin",
            f"--url=http://127.0.0.1:{args.port}",
            "--endpoint-type=image_generation",
            f"--input-file={prompts_path}",
            "--custom-dataset-type=single_turn",
            f"--extra-inputs={json.dumps(REQUEST_INPUTS)}",
            f"--concurrency={concurrency}",
            f"--request-count={args.request_count}",
            f"--warmup-request-count={args.warmup_request_count}",
            f"--artifact-dir={artifact_dir}",
            "--ui-type=none",
        ],
        check=True,
    )
    # AIPerf writes its summary into a run-specific subdirectory of the artifact directory.
    (summary_path,) = artifact_dir.rglob("profile_export_aiperf.json")
    metrics = json.loads(summary_path.read_text())
    latency = metrics["request_latency"]
    return {
        "mean_latency_ms": latency["avg"],
        "p50_latency_ms": latency["p50"],
        "p99_latency_ms": latency["p99"],
        "images_per_second": metrics["request_throughput"]["avg"],
    }


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompts_path = args.output_dir / "vllm-serve-prompts.jsonl"
    prompts_path.write_text(json.dumps({"text": args.prompt}) + "\n")

    results = {}
    for mode in MODES:
        results[mode] = {}
        with serve(args, mode):
            for concurrency in args.concurrency:
                artifact_dir = args.output_dir / "aiperf" / mode / f"concurrency{concurrency}"
                results[mode][str(concurrency)] = run_aiperf(args, prompts_path, concurrency, artifact_dir)

    speedups = {}
    for concurrency in map(str, args.concurrency):
        aitune_throughput = results["aitune"][concurrency]["images_per_second"]
        speedups[concurrency] = {
            mode: aitune_throughput / results[mode][concurrency]["images_per_second"]
            for mode in ("baseline", "compile")
        }
    summary = {
        "model": args.model,
        "tensor_parallel_size": args.tensor_parallel_size,
        "prompt": args.prompt,
        "request_inputs": REQUEST_INPUTS,
        "request_count": args.request_count,
        "warmup_request_count": args.warmup_request_count,
        "results": results,
        "aitune_throughput_speedup": speedups,
    }
    path = args.output_dir / "vllm-serve-benchmark.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Results: {path}")


def _get_serve_command(args, mode):
    command = [
        "vllm",
        "serve",
        args.model,
        "--omni",
        f"--port={args.port}",
        "--dtype=bfloat16",
        "--diffusion-load-format=default",  # Native implementation, not the Diffusers adapter.
        f"--num-gpus={args.tensor_parallel_size}",
        f"--tensor-parallel-size={args.tensor_parallel_size}",
    ]
    if mode != "compile":
        command.append("--enforce-eager")
    if mode == "aitune":
        command.append(f"--stage-overrides={json.dumps(AITUNE_STAGE_OVERRIDES)}")
    return command


def _get_serve_env(args):
    # vLLM-Omni imports the AITune runner by module name inside its worker processes.
    example_dir = str(Path(__file__).resolve().parent)
    python_path = os.pathsep.join(filter(None, [example_dir, os.environ.get("PYTHONPATH")]))
    return {**os.environ, "PYTHONPATH": python_path, CHECKPOINT_PATH_ENV: str(get_checkpoint_path(args.output_dir))}


def _wait_until_ready(server, port, log_path):
    deadline = time.monotonic() + SERVER_STARTUP_TIMEOUT_S
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise RuntimeError(f"The vLLM-Omni server exited with code {server.returncode}. See {log_path}.")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5):
                return
        except OSError:
            time.sleep(5)
    raise TimeoutError(f"The vLLM-Omni server was not ready after {SERVER_STARTUP_TIMEOUT_S} s. See {log_path}.")


def _stop_server(server):
    server.terminate()
    try:
        server.wait(timeout=SERVER_SHUTDOWN_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()


if __name__ == "__main__":
    main()
