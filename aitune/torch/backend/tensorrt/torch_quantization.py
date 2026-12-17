# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA ModelOpt PyTorch quantization module for TensorRT backend."""

import logging
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal, get_args

import modelopt
import torch
import torch.nn as nn
from packaging.version import Version

from aitune.torch.module.sample_store import Sample
from aitune.torch.utils.memory import gc_collect
from aitune.torch.utils.module import offload
from aitune.utils.monitoring import annotate

# Setup logger
logger = logging.getLogger(__name__)

QuantizationConfig = Literal[
    "NVFP4_DEFAULT_CFG",
    "NVFP4_FP8_MHA_CONFIG",
    "FP8_DEFAULT_CFG",
    "INT8_DEFAULT_CFG",
    "INT8_SMOOTHQUANT_CFG",
    "INT4_AWQ_CFG",
]

HAS_NVFP4_FP8_MHA_CONFIG = Version(modelopt.__version__) >= Version("0.35.0")


def _validate_torch_quantization_config(config_name: str) -> None:
    """Validate that quantization_config is a supported value."""
    if config_name not in get_args(QuantizationConfig):
        raise ValueError(
            f"Unsupported quantization_config: {config_name!r}. Supported values: {get_args(QuantizationConfig)}"
        )
    if not HAS_NVFP4_FP8_MHA_CONFIG and config_name == "NVFP4_FP8_MHA_CONFIG":
        raise ValueError("NVFP4_FP8_MHA_CONFIG is not supported with ModelOpt < 0.35.0")


@dataclass
class TorchQuantizationConfig:
    """Configuration for Torch quantization.

    Args:
        quantization_config: ModelOpt preset name or custom configuration dictionary.
        device: Target device for quantization (default: "cuda")
    """

    quantization_config: QuantizationConfig | dict[str, Any] = "FP8_DEFAULT_CFG"
    device: str = "cuda"

    def __post_init__(self):
        """Validate quantization_config after initialization."""
        if not isinstance(self.quantization_config, dict):
            _validate_torch_quantization_config(self.quantization_config)

    @property
    def supports_dynamo_translation(self) -> bool:
        """Whether the installed ModelOpt provides the INT8/FP8 translation for this config."""
        if Version(modelopt.__version__) < Version("0.48"):
            return False
        config = self.quantization_config
        if isinstance(config, str):
            return config.startswith(("INT8_", "FP8_"))

        from modelopt.torch.quantization.config import normalize_quant_cfg_list

        # Custom configs can mix formats. This translation handles only INT8 (8) and FP8 (4, 3).
        # Block quantizers and sequential quantizers (lists) need different export handling.
        entries = normalize_quant_cfg_list(config.get("quant_cfg", []))
        formats = [entry.cfg for entry in entries if entry.enable and entry.cfg is not None]
        return bool(formats) and all(
            not isinstance(cfg, list) and not cfg.block_sizes and cfg.num_bits in (8, (4, 3)) for cfg in formats
        )

    @classmethod
    def from_dict(cls, state_dict: dict):
        """Convert dict to TorchQuantizationConfig."""
        return cls(**state_dict)


class TorchQuantizer:
    """NVIDIA ModelOpt PyTorch quantizer for TensorRT backend.

    This class provides functionality to quantize PyTorch models using NVIDIA ModelOpt
    for deployment with TensorRT. It supports various quantization modes including
    INT8, FP8, and INT4 quantization with different calibration methods.
    """

    def __init__(self, *, use_dynamo: bool = False):
        """Select quantizer settings for the requested ONNX exporter."""
        self.use_dynamo = use_dynamo

    @staticmethod
    def dynamo_translations(model: nn.Module) -> dict[Callable, Callable]:
        """Provide the ModelOpt INT8 and FP8 translation for AITune's ONNX exporter."""
        # get_onnx_bytes_and_metadata cannot merge AITune's custom translations.
        # https://nvidia.github.io/Model-Optimizer/guides/_pytorch_quantization.html#apply-post-training-quantization-ptq
        import modelopt.torch.quantization._dynamo_onnx as _dynamo_onnx
        from modelopt.torch.quantization.nn import TensorQuantizer

        # Keep the fallback because requiring ModelOpt 0.49 would drop PyTorch 2.8 and 2.9 support.
        check_underflow = getattr(_dynamo_onnx, "_check_int8_scale_underflow", _check_int8_scale_underflow)
        for name, quantizer in model.named_modules():
            if not isinstance(quantizer, TensorQuantizer) or not quantizer.is_enabled:
                continue
            if quantizer.num_bits != 8 or getattr(quantizer, "_amax", None) is None:
                continue
            parent, _, slot = name.rpartition(".")
            weight = None
            if slot == "weight_quantizer":
                weight = dict(model.get_submodule(parent).named_parameters(recurse=False)).get("weight")
            check_underflow(quantizer, name, weight)
        return {torch.ops.tensorrt.quantize_op.default: _translate_quantize_op}

    def quantize(
        self,
        module: nn.Module,
        samples: Sequence[Sample],
        config: TorchQuantizationConfig,
    ) -> nn.Module:
        """Quantize the module using NVIDIA ModelOpt.

        This method performs quantization of a PyTorch model using NVIDIA ModelOpt.
        It supports various quantization algorithms including FP8, INT8, and INT4.

        Args:
            module: PyTorch module to export
            samples: Calibration inputs for the model. ModelOpt sets the static quantization scales from all of them.
            config: TorchQuantizationConfig

        Returns:
            Quantized model

        Raises:
            ImportError: If ModelOpt is not installed
            RuntimeError: If quantization or export fails
        """
        logger.info("Quantizing PyTorch module")

        # Note: Create copy because ModelOpt quantizer modifies the model during quantization
        # https://nvidia.github.io/TensorRT-Model-Optimizer/guides/6_save_load.html
        logger.info("Creating a deep copy of the model for quantization")
        with annotate("build: Model deep copy"):
            model_copy = deepcopy(module)

            # Offload model to CPU
            offload(module, device="cpu")
            self._clean_memory()

            # Move model to target device
            model_copy = model_copy.to(config.device)

        # Get quantization configuration
        quant_config = self._get_quantization_config(config.quantization_config)

        # Create forward loop for calibration
        forward_loop = self._create_forward_loop(samples=samples, device=config.device)

        # Quantize the model
        logger.info("Starting model quantization with config: %s", config.quantization_config)
        import modelopt.torch.quantization as mtq

        with annotate("build: Model quantization"):
            quantized_model = mtq.quantize(model_copy, quant_config, forward_loop)

        logger.info("Model quantization completed successfully")

        # Configure quantizers for ONNX export
        self._configure_quantizers_for_onnx_export(quantized_model)

        # Clean up GPU memory and references
        del model_copy
        self._clean_memory()

        return quantized_model

    def _create_forward_loop(self, samples: Sequence[Sample], device: str):
        """Create forward loop function for model calibration.

        Args:
            samples: Calibration samples for the model
            device: Target device for calibration

        Returns:
            Forward loop function for calibration
        """

        def run_sample(model, cal_sample):
            with torch.no_grad():
                if isinstance(cal_sample, tuple) and len(cal_sample) == 2:
                    # Handle Sample tuple format (args, kwargs)
                    args, kwargs = cal_sample
                    model(*args, **kwargs)
                elif isinstance(cal_sample, list | tuple):
                    model(*cal_sample)
                elif isinstance(cal_sample, dict):
                    model(**cal_sample)
                else:
                    model(cal_sample)

        def forward_loop(model):
            """Forward loop for model calibration."""
            # Prepare each sample when the loop reaches it and release it before the
            # next one loads, so only one prepared sample sits on the device at a time.
            # Re-iterating on every pass keeps multi-pass algorithms such as AWQ and
            # SmoothQuant working.
            for sample in samples:
                run_sample(model, self._prepare_calibration_sample(sample=sample, device=device))
                del sample

        return forward_loop

    def _prepare_calibration_sample(
        self,
        sample: Sample,
        device: str,
    ) -> Sample:
        """Move sample to target device and return as Sample tuple.

        Args:
            sample: Example input sample
            device: Target device for calibration

        Returns:
            List containing the sample converted to target device
        """
        args, kwargs = sample

        # Convert args to target device
        device_args = ()
        if args:
            device_args = tuple(arg.to(device) if isinstance(arg, torch.Tensor) else arg for arg in args)

        # Convert kwargs to target device
        device_kwargs = {}
        if kwargs:
            device_kwargs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in kwargs.items()}

        # Return as Sample tuple
        return (device_args, device_kwargs)

    def _get_quantization_config(self, config_name: str | dict[str, Any]) -> dict[str, Any]:
        """Resolve a preset name or pass a custom configuration through to ModelOpt.

        Args:
            config_name: ModelOpt preset name or custom configuration dictionary.

        Returns:
            Quantization configuration dictionary

        Raises:
            ImportError: If ModelOpt is not available
            ValueError: If configuration name is not supported
        """
        if isinstance(config_name, dict):
            return config_name

        import modelopt.torch.quantization as mtq

        config_mapping = {
            "NVFP4_DEFAULT_CFG": mtq.NVFP4_DEFAULT_CFG,
            "FP8_DEFAULT_CFG": mtq.FP8_DEFAULT_CFG,
            "INT8_DEFAULT_CFG": mtq.INT8_DEFAULT_CFG,
            "INT8_SMOOTHQUANT_CFG": mtq.INT8_SMOOTHQUANT_CFG,
            "INT4_AWQ_CFG": mtq.INT4_AWQ_CFG,
        }
        if HAS_NVFP4_FP8_MHA_CONFIG:
            config_mapping["NVFP4_FP8_MHA_CONFIG"] = mtq.NVFP4_FP8_MHA_CONFIG

        if config_name not in config_mapping:
            available_configs = list(config_mapping.keys())
            raise ValueError(
                "Unsupported quantization config: %s] Available options: %s", config_name, available_configs
            )

        return config_mapping[config_name]

    def _configure_quantizers_for_onnx_export(self, model: nn.Module):
        """Configure quantizers in the model for ONNX export.

        Sets appropriate attributes on input and weight quantizers to ensure proper ONNX export.
        For input quantizers, sets dynamic quantization mode.
        For weight quantizers, sets static quantization mode.

        Args:
            model: The quantized PyTorch model with quantizers to configure
        """
        logger.info("Configuring quantizers for ONNX export")

        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Linear | torch.nn.Conv2d):
                input_quantizer = getattr(module, "input_quantizer", None)
                if input_quantizer is not None:
                    logger.info("Setting quantizer attributes for %s.input_quantizer", name)
                    input_quantizer._onnx_quantizer_type = "dynamic"
                    # Dynamo infers the input dtype. Forcing Half breaks FP32 INT8 graphs.
                    if not self.use_dynamo:
                        input_quantizer._trt_high_precision_dtype = "Half"

                if hasattr(module, "weight_quantizer") and module.weight_quantizer is not None:
                    logger.info("Setting quantizer attributes for %s.weight_quantizer", name)
                    module.weight_quantizer._onnx_quantizer_type = "static"

    def _clean_memory(self):
        """Clean up memory."""
        torch.cuda.empty_cache()
        gc_collect()


def _check_int8_scale_underflow(quantizer, name: str, weight: torch.Tensor | None) -> None:
    """Reject INT8 scales that underflow during Dynamo export below ModelOpt 0.49.

    Requiring ModelOpt 0.49 for its built-in check would drop support for PyTorch 2.8 and 2.9.
    """
    amax = quantizer._amax.float()
    underflow = amax <= 2**-24
    if quantizer.trt_high_precision_dtype == "Half":
        scale = (amax / quantizer.maxbound).half()
        underflow |= scale < torch.finfo(torch.float16).smallest_normal
    if not underflow.any():
        return
    # Zero weights stay zero even when ONNX replaces an underflowing scale with one.
    if weight is None or weight.detach()[underflow.expand_as(weight)].any():
        raise ValueError(f"{name} has a zero or underflowing INT8 calibration range.")


def _translate_quantize_op(
    inputs,
    amax,
    num_bits: int,
    exponent_bits: int,
    unsigned: bool,
    narrow_range: bool,
    high_precision_dtype: str | None = None,
    block_size: int | None = None,
    axis: int | None = None,
):
    """Adapt ModelOpt's Dynamo translation for symbolic INT8 inputs and FP8 scale precision."""
    import modelopt.torch.quantization._dynamo_onnx as dyn
    import onnx_ir as ir
    import onnxscript

    op: Any = onnxscript.opset23
    args = (num_bits, exponent_bits, unsigned, narrow_range, high_precision_dtype, block_size, axis)
    if num_bits == 8 and exponent_bits == 0 and not all(isinstance(d, int) for d in inputs.shape):
        # ModelOpt 0.48/0.49 reads only the rank, but calls int() on every dimension.
        # Keep the temporary rank information local to an identity node.
        proxy = op.Identity(inputs)
        proxy.shape = ir.Shape([d if isinstance(d, int) else -1 for d in inputs.shape])
        proxy.dtype = inputs.dtype
        output = dyn._translate_quantize_op(proxy, amax, *args)
        proxy.shape = inputs.shape
        return output

    if exponent_bits == 4 and amax is not None and Version(modelopt.__version__) < Version("0.49"):
        # Match eager and ModelOpt 0.49: use a safe range for zero and divide by 448 in FP32.
        shape = amax.shape
        amax = op.Cast(amax, to=ir.DataType.FLOAT)
        amax = op.Where(op.LessOrEqual(amax, 448.0 / torch.finfo(torch.float32).max), 1.0, amax)
        amax.shape = shape
        if inputs.dtype in (ir.DataType.FLOAT16, ir.DataType.BFLOAT16):
            output = dyn._translate_quantize_op(op.Cast(inputs, to=ir.DataType.FLOAT), amax, *args)
            return op.Cast(output, to=inputs.dtype)
    return dyn._translate_quantize_op(inputs, amax, *args)
