# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cross-backend input dtypes and TensorRT precision and CUDA-graph lifecycles."""

from functools import partial

import pytest
import torch
from packaging.version import Version

from aitune.torch.backend import ONNXAutoCastConfig, ONNXQuantizationConfig, TorchQuantizationConfig
from tests.functional_ci.backends import BackendCase, package_version, tensorrt_backend, with_backends
from tests.functional_ci.lifecycle import TENSORRT_FP32, Tolerance, assert_matches_eager, run_lifecycle
from tests.functional_ci.models import make_input, make_mlp, seeded

FP16 = Tolerance(rtol=1e-2, atol=1e-2)
NVFP4 = Tolerance(rtol=1e-1, atol=0.2)
QUANTIZED = Tolerance(rtol=1e-1, atol=1e-1)

# id: (`tensorrt_backend` overrides, tolerance, minimum compute capability)
PRECISION_CASES = {
    "autocast-fp16": ({"quantization_config": ONNXAutoCastConfig(precision="fp16")}, FP16, (7, 0)),
    "onnx-int8": ({"quantization_config": ONNXQuantizationConfig(precision="int8")}, QUANTIZED, (7, 5)),
    "modelopt-int8": ({"quantization_config": TorchQuantizationConfig("INT8_DEFAULT_CFG")}, QUANTIZED, (7, 5)),
    "modelopt-fp8": ({"quantization_config": TorchQuantizationConfig("FP8_DEFAULT_CFG")}, QUANTIZED, (8, 9)),
    "modelopt-nvfp4": ({"quantization_config": TorchQuantizationConfig("NVFP4_DEFAULT_CFG")}, NVFP4, (10, 0)),
    "cuda-graphs-fp32": ({"use_cuda_graphs": True}, TENSORRT_FP32, (7, 0)),
}


MODELOPT_VERSION = package_version("nvidia-modelopt")
MODELOPT_DYNAMO_ONNX_XFAIL = pytest.mark.xfail(
    Version(torch.__version__).release[:2] >= (2, 14)
    and MODELOPT_VERSION is not None
    and MODELOPT_VERSION.release[:2] == (0, 47),
    reason="ModelOpt 0.47 lacks Dynamo ONNX translations for TensorRT quantization ops on PyTorch 2.14+",
    raises=pytest.RaisesExc(AssertionError, match="expected one selected backend, found 0"),
    strict=True,
)
PRECISION_MARKS = {
    "modelopt-int8": MODELOPT_DYNAMO_ONNX_XFAIL,
    "modelopt-fp8": MODELOPT_DYNAMO_ONNX_XFAIL,
    "modelopt-nvfp4": MODELOPT_DYNAMO_ONNX_XFAIL,
}


@pytest.mark.matrix("other.input-{precision}")
@with_backends("base")
@pytest.mark.parametrize("precision", ["float16", "bfloat16"])
def test_reduced_precision_inputs(case: BackendCase, precision: str, device: torch.device, tmp_path):
    """Keep the MLP weights and inputs in the requested dtype through tuning and checkpoint reload."""
    dtype = getattr(torch, precision)

    def model_factory(seed=0):
        return make_mlp(device, seed=seed).to(dtype)

    value = make_input(device).to(dtype)
    epsilon = torch.finfo(dtype).eps
    tolerance = Tolerance(rtol=max(case.tolerance.rtol, epsilon), atol=max(case.tolerance.atol, epsilon))
    run_lifecycle(case.factory(), model_factory, value, tmp_path / "model.ait", tolerance)


@pytest.mark.matrix("other.input-{precision}")
@with_backends("base")
@pytest.mark.parametrize("precision", ["int32", "int64"])
def test_token_id_inputs(case: BackendCase, precision: str, device: torch.device, tmp_path):
    """Exercise integer inputs as embedding indices, not as floating-point MLP activations."""

    def model_factory(seed=0):
        with seeded(device, seed):
            return torch.nn.Sequential(torch.nn.Embedding(32, 128), torch.nn.Linear(128, 64)).to(device).eval()

    token_ids = torch.arange(8, device=device, dtype=getattr(torch, precision)).reshape(2, 4)
    run_lifecycle(case.factory(), model_factory, token_ids, tmp_path / "model.ait", case.tolerance)


@pytest.mark.matrix("other.{case_id}/functional-ci")
@pytest.mark.parametrize(
    "case_id",
    [pytest.param(case_id, marks=PRECISION_MARKS.get(case_id, ())) for case_id in PRECISION_CASES],
)
def test_tensorrt_precision_lifecycle(case_id: str, device: torch.device, tmp_path):
    """Tune, save, and reload a TensorRT engine with the requested precision or runtime option, then replay it."""
    config_kwargs, tolerance, min_capability = PRECISION_CASES[case_id]
    capability = torch.cuda.get_device_capability(device)
    if capability < min_capability:
        pytest.skip(f"{case_id} needs compute capability {min_capability}, GPU has {capability}")

    backend = tensorrt_backend(**config_kwargs)
    restored = run_lifecycle(backend, partial(make_mlp, device), make_input(device), tmp_path / "model.ait", tolerance)
    # Two new inputs check that a replayed engine (for example a CUDA graph) does not reuse stale input buffers.
    assert_matches_eager(restored, make_mlp(device), device, tolerance, seeds=(11, 12))
    if case_id == "modelopt-nvfp4" and MODELOPT_VERSION is not None and MODELOPT_VERSION >= Version("0.48"):
        # NVFP4 rounding alone can differ from FP32 by 0.16. Check export against quantized eager more tightly.
        import modelopt.torch.quantization as mtq

        reference = mtq.quantize(make_mlp(device), mtq.NVFP4_DEFAULT_CFG, lambda m: m(make_input(device)))
        assert_matches_eager(restored, reference, device, FP16, seeds=(11, 12))


@pytest.mark.matrix("other.modelopt-nvfp4/functional-ci")
@pytest.mark.skipif(MODELOPT_VERSION is None or MODELOPT_VERSION < Version("0.48"), reason="Requires ModelOpt 0.48+")
@pytest.mark.parametrize("case", ["large-bias", "reused-large-input", "odd-width-fp16"])
def test_modelopt_nvfp4_linear(case, device: torch.device, tmp_path):
    """Preserve odd output widths and FP32 biases and activations outside FP16 range."""
    if torch.cuda.get_device_capability(device) < (10, 0):
        pytest.skip("NVFP4 requires compute capability 10.0+")

    reuse = case == "reused-large-input"
    odd = case == "odd-width-fp16"
    dtype = torch.float16 if odd else torch.float32

    def model_factory(seed=0):
        with torch.no_grad():
            layer = torch.nn.Linear(128, 65 if odd else 128, bias=not odd, device=device, dtype=dtype)
            torch.nn.init.eye_(layer.weight)
            if layer.bias is not None:
                layer.bias.fill_(1.0 if reuse else 100_000.0)
        return torch.nn.Sequential(layer, layer).eval() if reuse else torch.nn.Sequential(layer).eval()

    backend = tensorrt_backend(quantization_config=TorchQuantizationConfig("NVFP4_DEFAULT_CFG"))
    value = torch.full((2, 128), 100_000.0 if reuse else 1.0, device=device, dtype=dtype)
    tolerance = Tolerance(rtol=0, atol=0.01) if case == "large-bias" else FP16
    run_lifecycle(backend, model_factory, value, tmp_path / "model.ait", tolerance)
