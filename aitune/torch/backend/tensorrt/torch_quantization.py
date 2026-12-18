# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NVIDIA ModelOpt PyTorch quantization module for TensorRT backend."""

import logging
from collections.abc import Callable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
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
        """Whether the installed ModelOpt provides Dynamo translations for this config."""
        if Version(modelopt.__version__) < Version("0.48"):
            return False
        config = self.quantization_config
        if isinstance(config, str):
            return config.startswith(("INT8_", "FP8_", "NVFP4_"))

        from modelopt.torch.quantization.config import normalize_quant_cfg_list

        # Every enabled quantizer needs a translation, including those in mixed configs.
        entries = normalize_quant_cfg_list(config.get("quant_cfg", []))
        formats = [entry.cfg for entry in entries if entry.enable and entry.cfg is not None]
        for cfg in formats:
            if isinstance(cfg, list):
                return False
            if not cfg.block_sizes and cfg.num_bits in (8, (4, 3)):
                continue
            if cfg.num_bits != (2, 1) or cfg.block_sizes != {-1: 16, "type": "dynamic", "scale_bits": (4, 3)}:
                return False
        return bool(formats)

    @classmethod
    def from_dict(cls, state_dict: dict):
        """Convert dict to TorchQuantizationConfig."""
        return cls(**state_dict)


class TorchQuantizer:
    """NVIDIA ModelOpt PyTorch quantizer for TensorRT backend.

    This class provides functionality to quantize PyTorch models using NVIDIA ModelOpt
    for deployment with TensorRT. It supports various quantization modes including
    INT8, FP8, NVFP4, and INT4 quantization with different calibration methods.
    """

    def __init__(self, *, use_dynamo: bool = False):
        """Select quantizer settings for the requested ONNX exporter."""
        self.use_dynamo = use_dynamo

    @staticmethod
    def dynamo_translations(model: nn.Module) -> dict[Callable, Callable]:
        """Provide the ModelOpt quantization translations for AITune's ONNX exporter."""
        # get_onnx_bytes_and_metadata cannot merge AITune's custom translations.
        # https://nvidia.github.io/Model-Optimizer/guides/_pytorch_quantization.html#apply-post-training-quantization-ptq
        import modelopt.torch.quantization._dynamo_onnx as _dynamo_onnx
        from modelopt.torch.quantization.nn import TensorQuantizer

        # Keep the fallback because requiring ModelOpt 0.49 would drop PyTorch 2.8 and 2.9 support.
        check_underflow = getattr(_dynamo_onnx, "_check_int8_scale_underflow", _check_int8_scale_underflow)
        check_nvfp4 = getattr(_dynamo_onnx, "_check_nvfp4_amax", _check_nvfp4_amax)
        translations: dict[Callable, Callable] = {torch.ops.tensorrt.quantize_op.default: _translate_quantize_op}
        for name, quantizer in model.named_modules():
            if not isinstance(quantizer, TensorQuantizer) or not quantizer.is_enabled:
                continue
            if quantizer.num_bits == (2, 1):
                op = torch.ops.tensorrt.dynamic_block_quantize_op
                translations[op.default] = translations[op.overload] = _translate_block_quantize
            if quantizer.num_bits not in (8, (2, 1)) or getattr(quantizer, "_amax", None) is None:
                continue
            parent, _, slot = name.rpartition(".")
            weight = None
            if slot == "weight_quantizer":
                weight = dict(model.get_submodule(parent).named_parameters(recurse=False)).get("weight")
            if quantizer.num_bits == 8:
                check_underflow(quantizer, name, weight)
            else:
                check_nvfp4(quantizer, name, weight)
        return translations

    @staticmethod
    def pack_nvfp4_weights(path: Path) -> None:
        """Pack NVFP4 weights and preserve the original precision outside quantized projections."""
        import onnx
        import onnx_graphsurgeon as gs
        from onnx_graphsurgeon.exporters.onnx_exporter import dtype_to_onnx

        model = onnx.load(path)
        weights = {node.output[0] for node in model.graph.node if node.op_type == "TRT_FP4QDQ"}
        if not weights:
            return
        weights.update(n.output[0] for n in model.graph.node if n.op_type == "Transpose" and n.input[0] in weights)
        targets = {n.output[0] for n in model.graph.node if n.op_type in ("Gemm", "MatMul") and n.input[1] in weights}
        graph = gs.import_onnx(_pack_nvfp4_model(model))
        for node in list(graph.nodes):
            if node.op not in ("Gemm", "MatMul") or node.outputs[0].name not in targets:
                continue
            output = node.outputs[0]
            original_dtype = dtype_to_onnx(output.dtype)
            # ModelOpt casts only the first consumer and can overflow FP32 inputs in FP16.
            dtype = onnx.TensorProto.BFLOAT16 if original_dtype == onnx.TensorProto.FLOAT else original_dtype
            has_casts = node.i(1).op == "Cast"
            for i, tensor in enumerate(node.inputs[:2]):
                if has_casts:
                    if node.i(i).attrs["to"] == dtype:
                        continue
                    tensor = node.i(i).inputs[0]
                node.inputs[i] = graph.layer(op="Cast", inputs=[tensor], outputs=["nvfp4"], attrs={"to": dtype})[0]
            if original_dtype == dtype:
                continue
            # Add the linear bias in the original dtype.
            bias = node.inputs.pop() if len(node.inputs) == 3 else None
            projected = gs.Variable(output.name + "_nvfp4", dtype=dtype, shape=output.shape)
            node.outputs = [projected]
            result = graph.layer(
                op="Cast",
                inputs=[projected],
                outputs=[output if bias is None else "unbiased"],
                attrs={"to": original_dtype},
            )
            if bias is not None:
                graph.layer(op="Add", inputs=[result[0], bias], outputs=[output])
        packed = gs.export_onnx(graph.cleanup().toposort())
        path.with_name(path.name + ".data").unlink(missing_ok=True)
        onnx.save(packed, path, save_as_external_data=True, location=path.name + ".data")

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

        Mark inputs and NVFP4 Dynamo outputs as dynamic activations and weights as static.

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

                output_quantizer = getattr(module, "output_quantizer", None)
                if self.use_dynamo and getattr(output_quantizer, "num_bits", None) == (2, 1):
                    output_quantizer._onnx_quantizer_type = "dynamic"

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


def _check_nvfp4_amax(quantizer, name: str, weight: torch.Tensor | None) -> None:
    """Check that ModelOpt 0.48 can reproduce the calibrated NVFP4 range during packing."""
    if weight is None:
        if not quantizer._amax.any():
            raise ValueError(f"{name} has a zero NVFP4 calibration range.")
        return
    # ModelOpt recomputes scales from the weights, discarding any custom clipping.
    maximum = torch.stack(weight.detach().aminmax()).abs().amax()
    if not torch.equal(quantizer._amax.reshape(-1), maximum.reshape(1)):
        raise ValueError(f"{name} requires max calibration for NVFP4 weight packing.")


def _pack_nvfp4_model(model):
    """Pack odd and even output widths with ModelOpt's NVFP4 exporter."""
    from modelopt.onnx.export import NVFP4QuantExporter

    # ModelOpt 0.49 flattens the weights before packing pairs of FP4 values.
    if Version(modelopt.__version__) >= Version("0.49"):
        return NVFP4QuantExporter.process_model(model)

    # ModelOpt 0.48 requires an even first dimension. Repeat the last row so odd
    # output widths pack without changing the calibration range or block scales.
    names = {node.input[0] for node in model.graph.node if node.op_type == "TRT_FP4QDQ"}
    padded = set()
    for weight in model.graph.initializer:
        if weight.name in names and weight.dims[0] % 2:
            row_bytes = len(weight.raw_data) // weight.dims[0]
            weight.raw_data += weight.raw_data[-row_bytes:]
            weight.dims[0] += 1
            padded.update(weight.name + suffix for suffix in ("_f4", "_f8_scale", "_f32_scale"))
    model = NVFP4QuantExporter.process_model(model)
    if padded:
        for tensor in model.graph.initializer:
            if tensor.name in padded:
                row_bytes = len(tensor.raw_data) // tensor.dims[0]
                tensor.raw_data = tensor.raw_data[:-row_bytes]
                tensor.dims[0] -= 1
        for info in (*model.graph.input, *model.graph.value_info):
            if info.name in padded:
                info.type.tensor_type.shape.dim[0].dim_value -= 1
    return model


def _translate_block_quantize(
    inputs,
    block_size: int,
    amax,
    num_bits: int,
    exponent_bits: int,
    scale_num_bits: int,
    scale_exponent_bits: int,
    high_precision_dtype: str | None = None,
    quantizer_type: str | None = None,
):
    """Allow symbolic batch and sequence dimensions in ModelOpt's NVFP4 activation translation."""
    import modelopt.torch.quantization._dynamo_onnx as dyn
    import onnxscript

    if quantizer_type != "dynamic" or all(isinstance(d, int) for d in inputs.shape):
        return dyn._translate_dynamic_block_quantize_op(
            inputs,
            block_size,
            amax,
            num_bits,
            exponent_bits,
            scale_num_bits,
            scale_exponent_bits,
            high_precision_dtype,
            quantizer_type,
        )

    shape = inputs.shape
    if len(shape) not in (2, 3) or not isinstance(shape[-1], int) or shape[-1] % block_size:
        raise NotImplementedError(
            "NVFP4 requires rank 2 or 3 and a fixed feature dimension divisible by the block size."
        )
    # Only the last dimension changes for block scales. ModelOpt requires all dimensions to be static.
    op: Any = dyn._OPSET
    values = dyn._cast(inputs, dyn._resolve_dtype(inputs, high_precision_dtype))
    scale = (
        op.Constant(value_float=1.0)
        if amax is None
        else op.Div(op.Cast(amax, to=onnxscript.ir.DataType.FLOAT), 448.0 * 6.0)
    )
    # The Dynamo tracer returns mutable IR values despite ONNX Script's tensor annotations.
    dynamic_quantize: Any = dyn._fp4_dynamic_quantize
    quantized, scales = dynamic_quantize(values, scale, block_size)
    quantized.dtype = onnxscript.ir.DataType.FLOAT4E2M1
    quantized.shape = shape
    scales.dtype = onnxscript.ir.DataType.FLOAT8E4M3FN
    scales.shape = onnxscript.ir.Shape([*shape[:-1], shape[-1] // block_size])
    output = op.DequantizeLinear(quantized, op.DequantizeLinear(scales, scale), axis=-1, block_size=block_size)
    return op.Cast(output, to=int(inputs.dtype))
