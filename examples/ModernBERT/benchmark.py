# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare the official ONNX baseline and AITune checkpoints on FiQA and bucket edges."""

import argparse
import hashlib
import importlib.metadata
import json
from collections import Counter
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch
from generator import COUNTS, DATA_PATH, EDGES, TOKENIZER_REPO, TOKENIZER_REVISION, FiQABatchGenerator
from tabulate import tabulate
from tune import BACKENDS, BATCH_SIZES, get_backend, gpu_batch, validate

from aitune.torch import LocalTorchStorage, Module, load
from aitune.torch.backend import DynamicTensorRTProfiles, ONNXRuntimeBackend, TensorRTBackend, TensorRTProfile
from aitune.torch.backend.tensorrt.tensorrt_profile import compute_bucket_boundaries
from aitune.torch.module import onnx_checkpoint_placeholder
from aitune.torch.module_registry import MODULE_REGISTRY

BASELINE = "ort-cuda"
Batch = dict[str, torch.Tensor]
Workloads = dict[tuple[int, int | None], list[Batch]]


class OnnxRunner:
    def __init__(self, path: Path) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        provider_options = {"use_tf32": "0", "device_id": torch.cuda.current_device()}
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=[("CUDAExecutionProvider", provider_options)]
        )
        if self.session.get_providers()[0] != "CUDAExecutionProvider":
            raise RuntimeError("ONNX Runtime CUDA Execution Provider did not load; refusing CPU baseline")
        self.session.disable_fallback()
        (output,) = self.session.get_outputs()
        if output.name != "logits" or output.type != "tensor(float)" or output.shape[-1] != 50368:
            raise ValueError("Expected the official FP32 ModernBERT MaskedLM ONNX export")

    def __call__(self, **batch: torch.Tensor) -> torch.Tensor:
        binding = self.session.io_binding()
        device = torch.cuda.current_device()
        for name, tensor in batch.items():
            binding.bind_input(name, "cuda", device, np.int64, tuple(tensor.shape), tensor.data_ptr())
        logits = torch.empty((*batch["input_ids"].shape, 50368), dtype=torch.float32, device="cuda")
        binding.bind_output("logits", "cuda", device, np.float32, tuple(logits.shape), logits.data_ptr())
        self.session.run_with_iobinding(binding)
        return logits


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True, help="Official FP32 ModernBERT ONNX checkpoint.")
    parser.add_argument("--output", type=Path, required=True, help="Path for the benchmark results JSON.")
    parser.add_argument("--batches", type=int, default=128, help="Number of measured batches per batch size.")
    parser.add_argument("--edge-repeats", type=int, default=64, help="Measurements per fixed shape.")
    parser.add_argument("--seed", type=int, default=701, help="Replay seed; must differ from tuning seed 0.")
    args = parser.parse_args()
    if min(args.batches, args.edge_repeats) < 1:
        parser.error("--batches and --edge-repeats must be positive")
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}; choose a new --output")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")
    for name in BACKENDS:
        if not (args.checkpoints / f"{name}.ait").is_file():
            parser.error(f"missing {name}.ait in {args.checkpoints}; run tune.py first")

    start = perf_counter()
    reference = OnnxRunner(args.onnx)
    ort_load_seconds = perf_counter() - start
    edges = _bucket_edges()
    batches = _workloads(FiQABatchGenerator(args.seed), edges, args.batches, args.edge_repeats)
    storage = LocalTorchStorage(base_folder=args.checkpoints)
    report = {
        "created_at": datetime.now(UTC).isoformat(),
        "gpu": torch.cuda.get_device_name(),
        "compute_capability": torch.cuda.get_device_capability(),
        "packages": {
            name: importlib.metadata.version(name) for name in ("torch", "transformers", "tensorrt", "aitune")
        },
        "cuda": torch.version.cuda,
        "onnxruntime": ort.__version__,
        "ort_providers": reference.session.get_providers(),
        "model": TOKENIZER_REPO,
        "revision": TOKENIZER_REVISION,
        "precision": "FP32; no quantization; TF32 off except for the AITune ONNX Runtime CUDA default",
        "seed": args.seed,
        "measured_batches": args.batches,
        "edge_repeats": args.edge_repeats,
        "bucket_edges": edges,
        "length_edges": EDGES,
        "length_counts": COUNTS,
        "corpus_sha256": hashlib.sha256(DATA_PATH.read_bytes()).hexdigest(),
        "backends": {},
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for name in (BASELINE, *BACKENDS):
        print(f"START {name}", flush=True)
        cases, backend_report = _replay(name, reference, batches, storage)
        report["cases"].extend(cases)
        report["backends"][name] = backend_report
    report["backends"][BASELINE]["load_seconds"] = ort_load_seconds

    cases = report["cases"]
    rates = {
        (case["batch_size"], case["sequence_length"]): case["samples_per_second"]
        for case in cases
        if case["backend"] == BASELINE
    }
    for case in cases:
        case["speedup_vs_ort"] = case["samples_per_second"] / rates[case["batch_size"], case["sequence_length"]]
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for title, edge_case in (("Whole distribution", False), ("Bucket edges", True)):
        print(title)
        _print_table([case for case in cases if (case["sequence_length"] is not None) == edge_case])
    print(f"Results: {args.output}")


def _workloads(generator: FiQABatchGenerator, edges: list[int], count: int, repeats: int) -> Workloads:
    batches: Workloads = {
        (size, None): [gpu_batch(generator.batch(size)) for _ in range(count)] for size in BATCH_SIZES
    }
    for size in BATCH_SIZES:
        for edge in edges:
            batches[size, edge] = [gpu_batch(generator.fixed_batch(size, edge))] * repeats
    return batches


def _bucket_edges() -> list[int]:
    return sorted({
        endpoint
        for profile in BACKENDS.values()
        if isinstance(profile, DynamicTensorRTProfiles)
        for bucket in compute_bucket_boundaries(EDGES[0], EDGES[-1] - 1, profile.num_buckets, profile.strategy)
        for endpoint in bucket
    })


def _replay(
    name: str, reference: OnnxRunner, batches: Workloads, storage: LocalTorchStorage
) -> tuple[list[dict], dict]:
    start = perf_counter()
    module = None
    backend = None
    run: Callable[..., torch.Tensor] = reference
    try:
        if name in BACKENDS:
            loaded = load(onnx_checkpoint_placeholder(), f"{name}.ait", storage=storage)
            if not isinstance(loaded, Module):
                raise RuntimeError(f"{name}.ait did not load a tuned module")
            module = loaded
            run = module
            selected = get_backend(module)
            expected = ONNXRuntimeBackend if BACKENDS[name] is None else TensorRTBackend
            if not isinstance(selected, expected):
                raise RuntimeError(f"{name}.ait did not load {expected.__name__}")
            if isinstance(selected, TensorRTBackend):
                backend = selected
        load_seconds = perf_counter() - start
        report = {}
        cases = [
            _benchmark(name, run, reference, requests, size, width, backend)
            for (size, width), requests in batches.items()
        ]
        if module is not None:
            report["load_seconds"] = load_seconds
        if backend is not None:
            _report_profiles(name, backend, cases, report)
        return cases, report
    finally:
        if module is not None:
            module.deactivate()
            MODULE_REGISTRY.unregister(module.name)


def _benchmark(name, run, reference, batches, size, width, backend: TensorRTBackend | None) -> dict:
    for batch in batches[:8]:
        run(**batch)
    if name == BASELINE:
        minimum, maximum, profiles = None, None, []
    else:
        minimum, maximum, profiles = validate(run, reference, batches if width is None else batches[:1], backend)
    latencies = []
    torch.cuda.synchronize()
    for batch in batches:
        start = perf_counter()
        run(**batch)
        torch.cuda.synchronize()
        latencies.append(perf_counter() - start)
    seconds = sum(latencies)
    milliseconds = torch.tensor(latencies, dtype=torch.float64).mul(1000)
    p50, p90, p99 = milliseconds.quantile(torch.tensor([0.5, 0.9, 0.99], dtype=torch.float64)).tolist()
    tokens = int(torch.stack([batch["attention_mask"].sum() for batch in batches]).sum())
    return {
        "backend": name,
        "batch_size": size,
        "sequence_length": width,
        "p50_ms": p50,
        "p90_ms": p90,
        "p99_ms": p99,
        "samples_per_second": size * len(batches) / seconds,
        "tokens_per_second": tokens / seconds,
        "min_valid_token_cosine": minimum,
        "max_abs_error": maximum,
        "latencies_ms": milliseconds.tolist(),
        "profile_indices": profiles,
    }


def _report_profiles(name: str, backend: TensorRTBackend, cases: list[dict], report: dict) -> None:
    profiles = backend._trt_optimization_profiles
    report["actual_profiles"] = [TensorRTProfile.profile_to_dict(profile) for profile in profiles]
    seen: set[int] = set()
    for case in cases:
        counts = Counter(case["profile_indices"])
        seen.update(counts)
        case["profile_counts"] = [counts[index] for index in range(len(profiles))]
        if case["sequence_length"] is None:
            print(f"{name}, batch={case['batch_size']}: profile counts {case['profile_counts']}")
            case["profile_usage"] = case["profile_counts"]
        else:
            case["profile_usage"] = case["profile_indices"][0]
    unused = sorted(set(range(len(profiles))) - seen)
    report["unused_profiles"] = unused
    if unused:
        print(f"{name}: unused profiles {unused}; no replay batch had a matching padded width")


def _print_table(cases: list[dict]) -> None:
    keys = (
        "backend",
        "batch_size",
        "sequence_length",
        "p50_ms",
        "p90_ms",
        "p99_ms",
        "samples_per_second",
        "tokens_per_second",
        "speedup_vs_ort",
        "min_valid_token_cosine",
        "max_abs_error",
        "profile_usage",
    )
    print(
        tabulate(
            [[case.get(key) for key in keys] for case in cases],
            headers="backend|batch|length|p50 ms|p90 ms|p99 ms|seq/s|valid tok/s|vs ORT|min cosine|max abs error|profiles".split(
                "|"
            ),
            floatfmt=("", "d", "d", ".3f", ".3f", ".3f", ".1f", ".1f", ".2f", ".6f", ".3g", ""),
        )
    )


if __name__ == "__main__":
    main()
