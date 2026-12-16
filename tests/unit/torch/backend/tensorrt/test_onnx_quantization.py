# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for ONNXQuantizer."""

import shutil
from pathlib import Path

import pytest

from aitune.exceptions import AITuneUserInputError
from aitune.torch.backend.tensorrt.onnx_quantization import ONNXQuantizationConfig, ONNXQuantizer
from aitune.torch.backend.tensorrt.tensorrt_backend import TensorRTBackendConfig
from tests.toy_models.onnx_models import ToyOnnxModel


def test_apply_model_opt_post_processing(tmp_path):
    """Test the application of ModelOpt post-processing optimizations to an ONNX model."""
    model = ToyOnnxModel()
    onnx_copy_path = Path(tmp_path) / model.path.name
    shutil.copy(model.path, onnx_copy_path)
    quantizer = ONNXQuantizer()

    quantizer.apply_model_opt_post_processing(onnx_copy_path)

    assert onnx_copy_path.exists()
    assert onnx_copy_path.is_file()
    assert onnx_copy_path.stat().st_size > 0


def test_modelopt_kwargs_round_trip(tmp_path, mocker):
    kwargs = {"nodes_to_exclude": [".*time_embedder.*"], "op_types_to_exclude": ["Conv"]}
    config = ONNXQuantizationConfig(precision="int8", modelopt_kwargs=kwargs)
    backend = TensorRTBackendConfig(quantization_config=config)
    restored = TensorRTBackendConfig.from_dict(backend.to_dict()).quantization_config
    assert isinstance(restored, ONNXQuantizationConfig)

    quantize = mocker.patch("modelopt.onnx.quantization.quantize")
    output = tmp_path / "quantized.onnx"
    output.touch()
    ONNXQuantizer().quantize("model.onnx", output, restored)
    quantize.assert_called_once_with(
        onnx_path="model.onnx", output_path=output.as_posix(), quantize_mode="int8", calibration_method=None, **kwargs
    )

    # ModelOpt appends graph-specific exclusions to the list it receives.
    quantize.call_args.kwargs["nodes_to_exclude"].append("/proj/MatMul")
    assert restored.modelopt_kwargs == kwargs


@pytest.mark.parametrize("key", ["output_path", "quantize_mode", "calibration_method", "calibration_data"])
def test_modelopt_kwargs_reject_managed_arguments(key):
    with pytest.raises(AITuneUserInputError, match=key):
        ONNXQuantizationConfig(precision="int8", modelopt_kwargs={key: "override"})


def test_modelopt_kwargs_reject_mutated_calibration_reader(tmp_path, mocker):
    config = ONNXQuantizationConfig(precision="int8")
    config.modelopt_kwargs["calibration_data_reader"] = object()
    quantize = mocker.patch("modelopt.onnx.quantization.quantize")

    with pytest.raises(AITuneUserInputError, match="calibration_data_reader"):
        ONNXQuantizer().quantize("model.onnx", tmp_path / "quantized.onnx", config)
    quantize.assert_not_called()
