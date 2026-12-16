# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend table for cross-backend cases: factory, tolerance, and the features each backend is tested on."""

import importlib.metadata
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Literal

import pytest
from packaging.version import Version
from torch._dynamo.exc import BackendCompilerFailed

from aitune.torch.backend import (
    Backend,
    ONNXExecutionProvider,
    ONNXRuntimeBackend,
    ONNXRuntimeBackendConfig,
    TensorRTBackend,
    TensorRTBackendConfig,
    TorchAOBackend,
    TorchAOBackendConfig,
    TorchEagerBackend,
    TorchInductorAotBackend,
    TorchInductorJitBackend,
    TorchTensorRTAotBackend,
    TorchTensorRTJitBackend,
)
from tests.functional_ci.lifecycle import TENSORRT_FP32, Tolerance

Tag = Literal[
    "base",
    "export",
    "onnx_input",
]
Capability = Tag


@dataclass(frozen=True)
class BackendCase:
    """One backend in the table; `artifact_format` is the deployable artifact format of `export` backends."""

    factory: Callable[[], Backend]
    tolerance: Tolerance
    tags: frozenset[Tag]
    artifact_format: str | None = None

    def __post_init__(self):
        """Keep the `export` tags and `artifact_format` in step."""
        assert ("export" in self.tags) == (self.artifact_format is not None), "set both or neither"


def package_version(distribution: str) -> Version | None:
    """Return the installed version of `distribution`, or None if it is not installed."""
    try:
        return Version(importlib.metadata.version(distribution))
    except importlib.metadata.PackageNotFoundError:
        return None


TORCH_TENSORRT_VERSION = package_version("torch-tensorrt")
TORCH_TENSORRT_2_11 = TORCH_TENSORRT_VERSION is not None and TORCH_TENSORRT_VERSION.release[:2] == (2, 11)
TORCH_TENSORRT_SYMINT_REASON = "Torch-TensorRT 2.11 assumes SymInt sources have local_name (pytorch/TensorRT#4183)"
TORCH_TENSORRT_SYMINT_ERROR = r"AttributeError: '(?:Dict)?GetItemSource' object has no attribute 'local_name'"
TORCH_TENSORRT_SYMINT_COMPILER_ERROR = pytest.RaisesExc(BackendCompilerFailed, match=TORCH_TENSORRT_SYMINT_ERROR)
TORCH_TENSORRT_SYMINT_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_11,
    reason=TORCH_TENSORRT_SYMINT_REASON,
    raises=TORCH_TENSORRT_SYMINT_COMPILER_ERROR,
    strict=True,
)


def tensorrt_backend(**overrides) -> Backend:
    """Build a standalone TensorRT backend with defaults unless explicitly overridden.

    Args:
        **overrides: TensorRT configuration fields to replace for a specific test case.

    Returns:
        A TensorRT backend configured for the test case.
    """
    return TensorRTBackend(TensorRTBackendConfig(**overrides))


def _onnx_runtime(provider: ONNXExecutionProvider) -> Callable[[], Backend]:
    """Return a factory for an ONNX Runtime backend on one execution provider."""
    return lambda: ONNXRuntimeBackend(ONNXRuntimeBackendConfig(execution_provider=provider))


def _torchao_int8_weight_only() -> Backend:
    """Build a TorchAO int8 weight-only backend compiled without autotuning."""
    return TorchAOBackend(TorchAOBackendConfig(quantization="int8wo", mode="default"))


def _tags(*tags: Tag) -> frozenset[Tag]:
    """Build a tags set; the `Tag` parameter lets linters reject a misspelled name."""
    return frozenset(tags)


BACKENDS: dict[str, BackendCase] = {
    "torch-eager": BackendCase(
        TorchEagerBackend,
        Tolerance(),
        _tags(
            "base",
        ),
    ),
    "inductor-aot": BackendCase(
        TorchInductorAotBackend,
        Tolerance(),
        _tags(
            "base",
            "export",
        ),
        artifact_format="pt2",
    ),
    "torch-tensorrt-aot": BackendCase(
        TorchTensorRTAotBackend,
        TENSORRT_FP32,
        _tags(
            "base",
        ),
    ),
    "tensorrt": BackendCase(
        tensorrt_backend,
        TENSORRT_FP32,
        _tags(
            "base",
            "export",
            "onnx_input",
        ),
        artifact_format="tensorrt_plan",
    ),
    "tensorrt-trace": BackendCase(
        partial(tensorrt_backend, use_dynamo=False),
        TENSORRT_FP32,
        _tags("base"),
    ),
    "onnxruntime-cuda": BackendCase(
        _onnx_runtime(ONNXExecutionProvider.CUDA),
        TENSORRT_FP32,
        _tags(
            "base",
            "export",
            "onnx_input",
        ),
        artifact_format="onnx",
    ),
    "torchao-int8wo": BackendCase(
        _torchao_int8_weight_only,
        Tolerance(rtol=5e-2, atol=5e-2),
        _tags(
            "base",
        ),
    ),
    "inductor-jit": BackendCase(
        TorchInductorJitBackend,
        Tolerance(),
        _tags(
            "base",
        ),
    ),
    "torch-tensorrt-jit": BackendCase(
        TorchTensorRTJitBackend,
        TENSORRT_FP32,
        _tags(
            "base",
        ),
    ),
}


def with_backends(
    *tags: Tag, marks: Mapping[str, pytest.MarkDecorator | tuple[pytest.MarkDecorator, ...]] | None = None
) -> pytest.MarkDecorator:
    """Parametrize `case` over backends with all `tags`; raise if none match.

    `marks` maps a backend id to marks for that case only, e.g. a strict `pytest.mark.xfail` for a known failure.
    """
    marks = marks or {}
    selected = {backend_id: case for backend_id, case in BACKENDS.items() if case.tags.issuperset(tags)}
    if not selected:
        raise ValueError(f"no backend in BACKENDS has all tags {tags}")
    if unknown := marks.keys() - selected.keys():
        raise ValueError(f"marks for backends without tags {tags}: {sorted(unknown)}")
    return pytest.mark.parametrize(
        "case",
        [pytest.param(case, marks=marks.get(backend_id, ()), id=backend_id) for backend_id, case in selected.items()],
    )
