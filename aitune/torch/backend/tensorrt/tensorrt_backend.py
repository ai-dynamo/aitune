# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT backend."""

import contextlib
import json
import logging
from collections import OrderedDict
from collections.abc import Generator, Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Self, cast

import torch
import torch.nn as nn
from polygraphy.backend.trt import Profile
from polygraphy.logger import G_LOGGER

from aitune.exceptions import AITuneUserInputError
from aitune.global_context import MODULE_CONTEXT_KEY, global_context
from aitune.records import BoundedTensorSpec, DeploymentArtifact, ModelFiles, RuntimeConfig, TensorSample
from aitune.torch.artifact import artifact_input_sample, bounded_tensor_specs
from aitune.torch.backend.backend import (
    Backend,
    BackendBuildStep,
    BackendConfig,
    BackendState,
    BuildMode,
    ExecutionMode,
    ModuleFormat,
)
from aitune.torch.backend.tensorrt.cuda_graphs import CudaGraphCachePolicy, TensorRTCudaGraphCache
from aitune.torch.backend.tensorrt.onnx_autocast import ONNXAutoCast, ONNXAutoCastConfig
from aitune.torch.backend.tensorrt.onnx_quantization import ONNXQuantizationConfig, ONNXQuantizer
from aitune.torch.backend.tensorrt.tensorrt_builder import TensorRTBuilder
from aitune.torch.backend.tensorrt.tensorrt_profile import TensorRTProfile
from aitune.torch.backend.tensorrt.tensorrt_runtime import SharedActivationMemory, TensorRTRuntime, execute_engine
from aitune.torch.backend.tensorrt.torch_output_allocator import TorchOutputAllocator
from aitune.torch.backend.tensorrt.torch_quantization import TorchQuantizationConfig, TorchQuantizer
from aitune.torch.checkpoint.artifact import ArtifactPath
from aitune.torch.config import config as global_config
from aitune.torch.distributed import distributed_output_path
from aitune.torch.libs.exporting import ONNXExporter
from aitune.torch.module.forward_effects_spec import TensorMutationPolicy
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.onnx_module import OnnxModule
from aitune.torch.module.sample_store import Sample, SampleStore
from aitune.torch.utils.cuda_utils import set_device as cuda_set_device
from aitune.torch.utils.module import move_module_to_device, offload
from aitune.torch.utils.tensor import format_tensor_name
from aitune.utils.monitoring import annotate

G_LOGGER.use_python_logging_system = True

# File extension constants
TRT_ENGINE_FILE_EXTENSION = ".plan"
ONNX_FILE_EXTENSION = ".onnx"


# Setup logger
logger = logging.getLogger(__name__)


class TensorRTBuildStep(BackendBuildStep):
    """Identifiers for discrete sub-steps of a TensorRT backend build."""

    ONNX_EXPORT = "ONNX export"
    TENSORRT_ENGINE_BUILD = "TensorRT engine build"
    MODELOPT_TORCH_QUANTIZATION = "ModelOpt Torch quantization"
    MODELOPT_ONNX_QUANTIZATION = "ModelOpt ONNX quantization"
    ONNX_AUTOCAST = "ONNX autocast"


class TensorRTProfileMode(Enum):
    """Mode how TRT optimization profiles will be generated for TensorRT engine.

    Attributes:
        SINGLE: auto-generate single profile from graph spec, default mode.
        SAMPLES_USED: exact profiles for recorded samples plus a wide fallback for their shape range.
    """

    SINGLE = "single"
    SAMPLES_USED = "samples_used"


@dataclass
class TensorRTBackendConfig(BackendConfig):
    """Configuration for TensorRT backend.

    Attributes:
        use_dynamo: Whether to use torch.dynamo for export.
        workspace_size: The workspace size for the TensorRT engine.
        opset_version: The ONNX opset version to use for export.
        optimization_level: The optimization level for the TensorRT engine.
        compatibility_level: The compatibility level for the TensorRT engine.
        timing_cache: The path to the timing cache for the TensorRT engine.
        profiles: How TensorRT optimization profiles are generated.
            - SINGLE: auto-generate a single profile from the graph spec (default).
            - SAMPLES_USED: use exact sample profiles and a wide fallback for unrecorded shapes.
            - list[TensorRTProfile]: use user-provided profiles directly.
        device: The device to use for the TensorRT engine.
        quantization_config: The quantization configuration for the TensorRT engine.
        enable_tf32: Whether to enable TF32 hardware acceleration.
        use_cuda_graphs: Cache CUDA graphs for static profiles. Use ordinary execution if the extra context
            cannot be created or capture fails. Enabled by default.
        max_cuda_graphs: Maximum cached CUDA graphs per backend.
        cuda_graph_cache_policy: Aged LFU admission and eviction by default, or unconditional LRU admission.
    """

    use_dynamo: bool = True
    workspace_size: int | None = None
    opset_version: int | None = None
    optimization_level: int | None = None
    compatibility_level: int | None = None
    timing_cache: Path | None = None
    profiles: TensorRTProfileMode | list[TensorRTProfile] = TensorRTProfileMode.SINGLE
    device: str = "cuda"
    quantization_config: ONNXAutoCastConfig | ONNXQuantizationConfig | TorchQuantizationConfig | None = None
    enable_tf32: bool = True
    use_cuda_graphs: bool = True
    max_cuda_graphs: int = 8
    cuda_graph_cache_policy: CudaGraphCachePolicy = "lfu"

    def __post_init__(self):
        """Validate the export opset and graph cache settings."""
        if self.use_modelopt_translation:
            if self.opset_version is None:
                self.opset_version = 23
            elif self.opset_version < 23:
                raise ValueError("ModelOpt Dynamo export requires ONNX opset 23 or higher.")
        if (
            isinstance(self.max_cuda_graphs, bool)
            or not isinstance(self.max_cuda_graphs, int)
            or self.max_cuda_graphs < 1
        ):
            raise ValueError("max_cuda_graphs must be a positive integer")
        if self.cuda_graph_cache_policy not in ("lru", "lfu"):
            raise ValueError("cuda_graph_cache_policy must be 'lru' or 'lfu'")

    @property
    def use_modelopt_translation(self) -> bool:
        """Whether to translate ModelOpt quantization operators during Dynamo export."""
        return (
            self.use_dynamo
            and isinstance(self.quantization_config, TorchQuantizationConfig)
            and self.quantization_config.supports_dynamo_translation
        )

    @classmethod
    def from_dict(cls, data: dict) -> "TensorRTBackendConfig":
        """Initialise config from a plain dict (e.g. parsed from YAML).

        ``profiles`` may be passed as a string (``TensorRTProfileMode`` value) or a
        list of profile dicts and will be reconstructed automatically.
        ``quantization_config`` may be passed as a dict with a ``_type`` key
        (produced by ``to_dict()``) and will be reconstructed automatically.
        """
        data = dict(data)
        if "profiles" in data:
            data["profiles"] = cls.profiles_from_dict(data["profiles"])
        if isinstance(data.get("quantization_config"), dict):
            data["quantization_config"] = cls.quantization_config_from_dict(data["quantization_config"])
        return cls(**data)

    @classmethod
    def profiles_from_dict(cls, data: str | list[dict]) -> TensorRTProfileMode | list[TensorRTProfile]:
        """Convert dict to list of TensorRTProfile."""
        if isinstance(data, list):
            return [TensorRTProfile.from_dict(profile) for profile in data]
        return TensorRTProfileMode(data)

    @classmethod
    def quantization_config_from_dict(
        cls, data: dict
    ) -> ONNXAutoCastConfig | ONNXQuantizationConfig | TorchQuantizationConfig:
        """Reconstruct a quantization config from a dict produced by ``to_dict()``.

        The dict must contain a ``_type`` key with the class name.
        """
        _type_map = {
            "ONNXAutoCastConfig": ONNXAutoCastConfig,
            "ONNXQuantizationConfig": ONNXQuantizationConfig,
            "TorchQuantizationConfig": TorchQuantizationConfig,
        }
        data = dict(data)
        type_name = data.pop("_type", None)
        if type_name not in _type_map:
            raise ValueError(f"Unknown quantization_config type: {type_name!r}. Expected one of {list(_type_map)}")
        return _type_map[type_name].from_dict(data)

    def to_dict(self) -> dict:
        """Convert TensorRTBackendConfig to dictionary."""
        state_dict = asdict(self)
        if isinstance(self.profiles, list):
            state_dict["profiles"] = [
                TensorRTProfile.profile_to_dict(profile.profile) for profile in state_dict["profiles"]
            ]
        else:
            state_dict["profiles"] = self.profiles.value
        if self.quantization_config is not None:
            state_dict["quantization_config"] = {
                "_type": type(self.quantization_config).__name__,
                **asdict(self.quantization_config),
            }
        return state_dict


class TensorRTBackend(Backend[TensorRTBackendConfig]):
    """TensorRT backend for model acceleration.

    This class builds and runs TensorRT engines from PyTorch models or existing OnnxModule graphs.
    Torch models are exported to ONNX; OnnxModule uses its source path directly.
    """

    _build_mode = BuildMode.AHEAD_OF_TIME
    _supported_modules = frozenset({ModuleFormat.TORCH, ModuleFormat.ONNX})
    _execution_modes = frozenset({ExecutionMode.SINGLE_GPU})

    # State dictionary keys
    STATE_TYPE = "type"
    STATE_ENGINE_PATH = "engine_path"
    STATE_TRT_OPTIMIZATION_PROFILES_PATH = "trt_optimization_profiles_path"
    STATE_GRAPH_SPEC = "graph_spec"
    STATE_DEVICE = "device"
    STATE_QUANTIZATION_CONFIG = "quantization_config"
    STATE_CONFIG = "config"
    STATE_USE_CUDA_GRAPHS = "use_cuda_graphs"
    STATE_SAMPLES = "samples"

    # Supported devices
    _devices: ClassVar[list[str]] = ["cuda"]

    def __init__(
        self,
        config: TensorRTBackendConfig | None = None,
    ):
        """Initialize the TensorRT backend.

        Args:
            config: Configuration for TensorRT backend
        """
        super().__init__(config or TensorRTBackendConfig())

        if self._config.profiles == TensorRTProfileMode.SAMPLES_USED and global_config.max_num_samples_stored <= 1:
            raise ValueError(
                """aitune.torch.config.max_num_samples_stored is set to 1, change it to number of samples to use for profile generation.
                Example:
                from aitune.torch.config import config as global_config
                global_config.max_num_samples_stored = <number of samples>
                """
            )

        # Artifact generation still needs the engine interface and profiles after deactivation.
        self._output_names = None
        self._input_names = None
        self._trt_optimization_profiles: list[Profile] = []
        self._engine_artifact: ArtifactPath | None = None
        self._trt_optimization_profiles_artifact: ArtifactPath | None = None
        self._graph_spec = None
        self._samples: Sequence[Sample] | None = None

        self._cuda_graphs = TensorRTCudaGraphCache()
        self._reset_runtime_state()

    def key(self) -> str:
        """Returns the key of the backend."""
        return f"{self.__class__.__name__}_{self._config.key()}"

    def describe(self) -> str:
        """Returns the description of the backend."""
        return f"{self.__class__.__name__}({self._config.describe()})"

    def calibrates(self) -> bool:
        """Return whether this backend calibrates on recorded samples."""
        config = self._config.quantization_config
        if isinstance(config, ONNXQuantizationConfig) and config.calibration_method == "rtn_dq":
            # rtn_dq sets weight scales from the weights alone; it never reads the samples.
            return False
        if isinstance(config, ONNXAutoCastConfig):
            # ModelOpt reads autocast calibration data as one batch that must match the ONNX input shape,
            # so autocast keeps using the stored samples.
            return False
        return config is not None

    def artifact(self) -> DeploymentArtifact:
        """Create the deployment record on request, including after deactivation."""
        try:
            return self._create_artifact()
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(f"TensorRT artifact is not available: {error}") from error

    def _timing_cache_path(self) -> Path | None:
        """Return a timing cache path that is safe for this process."""
        if self._config.timing_cache is None:
            return None

        timing_cache = Path(self._config.timing_cache)
        resolved_path = distributed_output_path(timing_cache)
        if resolved_path != timing_cache:
            logger.info("Using rank-isolated TensorRT timing cache: %s", resolved_path)
        return resolved_path

    def _prepare_onnx_model_path(self, cache_dir: Path, suffix: str = "") -> Path:
        """Prepare the ONNX model path.

        Args:
            cache_dir (Path): The cache directory to store the ONNX model.
            suffix (str): The suffix of the ONNX model.

        Returns:
            Path: The ONNX model path
        """
        if suffix:
            suffix = f"_{suffix}"

        onnx_dir = cache_dir / f"onnx{suffix}"

        onnx_dir.mkdir(parents=True, exist_ok=True)
        return onnx_dir / f"model{ONNX_FILE_EXTENSION}"

    def _prepare_trt_engine_path(self, cache_dir: Path) -> Path:
        """Prepare the TensorRT engine path.

        Args:
            cache_dir (Path): The cache directory to store the TensorRT model.
        """
        engine_dir = cache_dir / "tensorrt"
        engine_dir.mkdir(parents=True, exist_ok=True)
        return engine_dir / f"model{TRT_ENGINE_FILE_EXTENSION}"

    def _prepare_trt_optimization_profiles_path(self, cache_dir: Path) -> Path:
        """Prepare the TensorRT optimization profiles path.

        Args:
            cache_dir (Path): The cache directory to store the TensorRT optimization profiles.
        """
        optimization_profiles_dir = cache_dir / "tensorrt"
        optimization_profiles_dir.mkdir(parents=True, exist_ok=True)
        return optimization_profiles_dir / "model_optimization_profiles.json"

    def _build(self, module: nn.Module, graph_spec: GraphSpec, samples: SampleStore, cache_dir: Path) -> Self:
        """Build the TensorRT model.

        This method will export the module to ONNX and build a TensorRT engine from it using Polygraphy.

        Args:
            module (nn.Module): The module to build the TensorRT model for.
            name (str): The name of the model.
            graph_spec (GraphSpec): The graph spec of the model.
            samples: Recorded samples for the model.
            cache_dir (Path): The cache directory to store the TensorRT model.

        Returns:
            Backend: The backend with built TensorRT model.
        """
        logger.info("Starting TensorRT backend building")
        self._graph_spec = graph_spec
        self._samples = samples

        cuda_set_device(self.device)
        if isinstance(module, OnnxModule):
            module.deactivate()
            if isinstance(self._config.quantization_config, TorchQuantizationConfig):
                raise AITuneUserInputError(
                    "Torch quantization requires a Torch module; use ONNX quantization for OnnxModule."
                )
        else:
            # A previous graph or backend candidate may have offloaded this shared module to CPU.
            move_module_to_device(module, self.device)

        calibration_samples = self._select_calibration_samples(samples)
        quantization_config = self._config.quantization_config
        if isinstance(quantization_config, TorchQuantizationConfig):
            engine_path = self._build_modelopt_torch(
                module, graph_spec, samples, cache_dir, quantization_config, calibration_samples=calibration_samples
            )
        elif isinstance(quantization_config, ONNXQuantizationConfig):
            engine_path = self._build_modelopt_onnx(
                module, graph_spec, samples, cache_dir, quantization_config, calibration_samples=calibration_samples
            )
        elif isinstance(quantization_config, ONNXAutoCastConfig):
            engine_path = self._build_modelopt_onnx_autocast(
                module, graph_spec, samples, cache_dir, quantization_config
            )
        else:
            engine_path = self._build_standard(module, graph_spec, samples, cache_dir)
        self._engine_artifact = ArtifactPath.from_existing(engine_path, root=cache_dir)

        # Save optimization profiles after building the engine
        profiles_path = self._save_trt_optimization_profiles(self._trt_optimization_profiles, cache_dir)
        self._trt_optimization_profiles_artifact = ArtifactPath.from_existing(
            profiles_path,
            root=cache_dir,
        )

        logger.info("TensorRT backend building finished successfully with engine path %s", self._engine_artifact)
        self._activate()

        return self

    def _select_calibration_samples(self, samples: SampleStore) -> SampleStore:
        """Use the calibration store when available for a calibrating backend."""
        if not self.calibrates():
            return samples

        if samples.calibration is None:
            logger.warning(
                "No separate calibration samples were recorded. Calibrating on %d stored sample(s). "
                "For a separate calibration set, pass the quantizing strategy to `ait.Module` or `ait.wrap` "
                "before recording in AOT mode.",
                len(samples),
            )
            return samples

        if len(samples.calibration) == 1:
            logger.warning(
                "Calibrating on 1 sample, so the static quantization scales may not fit other inputs. "
                "Set `max_num_calibration_samples` above 1 before recording and record more than one call, for example "
                "with `module.enable_recording(force=True)` and `ait.tune`."
            )
        return samples.calibration

    def _build_modelopt_torch(
        self,
        module: nn.Module,
        graph_spec: GraphSpec,
        samples: Sequence[Sample],
        cache_dir: Path,
        quantization_config: TorchQuantizationConfig,
        *,
        calibration_samples: Sequence[Sample],
    ) -> Path:
        """Build the TensorRT model  ModelOpt torch quantization.

        This method will quantize module using ModelOpt torch quantization, export the quantized model to ONNX and build a TensorRT engine from it using Polygraphy.

        Args:
            module (nn.Module): The module to build the TensorRT model for.
            name (str): The name of the model.
            graph_spec (GraphSpec): The graph spec of the model.
            samples: Recorded samples for the model.
            cache_dir (Path): The cache directory to store the TensorRT model.
            quantization_config (TorchQuantizationConfig): The quantization configuration.
            calibration_samples: Samples used only for ModelOpt calibration.

        """
        try:
            step = TensorRTBuildStep.MODELOPT_TORCH_QUANTIZATION
            with annotate(step.annotation), self._track_build_step(step):
                torch_quantizer = TorchQuantizer(use_dynamo=self._config.use_modelopt_translation)
                module = torch_quantizer.quantize(
                    module=module,
                    samples=calibration_samples,
                    config=quantization_config,
                )

            onnx_path_quantized = self._export_onnx(module, graph_spec, samples[0], cache_dir, suffix="ptq")

            step = TensorRTBuildStep.TENSORRT_ENGINE_BUILD
            with annotate(step.annotation), self._track_build_step(step) as result:
                # Initialize TensorRT builder
                logger.info("Initializing TensorRT builder")
                engine_path = self._prepare_trt_engine_path(cache_dir)
                self._trt_optimization_profiles = self.get_profiles(graph_spec=graph_spec, samples=samples)

                trt_builder = TensorRTBuilder(
                    input_onnx_path=onnx_path_quantized,
                    output_path=engine_path,
                    workspace_size=self._config.workspace_size,
                    optimization_level=self._config.optimization_level,
                    compatibility_level=self._config.compatibility_level,
                    timing_cache=self._timing_cache_path(),
                    profiles=self._trt_optimization_profiles,
                    enable_tf32=self._config.enable_tf32,
                )

                trt_builder.build()
                result["engine_size_bytes"] = engine_path.stat().st_size
                result["num_optimization_profiles"] = len(self._trt_optimization_profiles)

            return engine_path
        except Exception as e:
            # Use this except block to clean up any partial resources
            self._deactivate()
            raise e

    def _build_modelopt_onnx(
        self,
        module: nn.Module,
        graph_spec: GraphSpec,
        samples: Sequence[Sample],
        cache_dir: Path,
        quantization_config: ONNXQuantizationConfig,
        *,
        calibration_samples: Sequence[Sample],
    ) -> Path:
        """Build the TensorRT model ModelOpt ONNX quantization.

        This method will export the module to ONNX, quantize the exported model using ModelOpt ONNX quantization and build a TensorRT engine from it using Polygraphy.

        Args:
            module (nn.Module): The module to build the TensorRT model for.
            name (str): The name of the model.
            graph_spec (GraphSpec): The graph spec of the model.
            samples: Recorded samples for the model.
            cache_dir (Path): The cache directory to store the TensorRT model.
            quantization_config (ONNXQuantizationConfig): The quantization configuration.
            calibration_samples: Samples used only for ModelOpt calibration.
        """
        try:
            onnx_path = self._export_onnx(module, graph_spec, samples[0], cache_dir)

            step = TensorRTBuildStep.MODELOPT_ONNX_QUANTIZATION
            with annotate(step.annotation), self._track_build_step(step) as result:
                logger.info("Initializing ONNX quantizer")
                onnx_quantizer = ONNXQuantizer()

                onnx_path_quantized = self._prepare_onnx_model_path(cache_dir, suffix="ptq")

                # Quantize the ONNX model
                onnx_path_quantized = onnx_quantizer.quantize(
                    input_onnx_path=onnx_path,
                    output_path=onnx_path_quantized,
                    config=quantization_config,
                    samples=calibration_samples,
                    graph_spec=graph_spec,
                )
                result["onnx_size_bytes"] = onnx_path_quantized.stat().st_size

            step = TensorRTBuildStep.TENSORRT_ENGINE_BUILD
            with annotate(step.annotation), self._track_build_step(step) as result:
                # Initialize TensorRT builder
                logger.info("Initializing TensorRT builder")
                engine_path = self._prepare_trt_engine_path(cache_dir)
                self._trt_optimization_profiles = self.get_profiles(graph_spec=graph_spec, samples=samples)

                trt_builder = TensorRTBuilder(
                    input_onnx_path=onnx_path_quantized,
                    output_path=engine_path,
                    workspace_size=self._config.workspace_size,
                    optimization_level=self._config.optimization_level,
                    compatibility_level=self._config.compatibility_level,
                    timing_cache=self._timing_cache_path(),
                    profiles=self._trt_optimization_profiles,
                    enable_tf32=self._config.enable_tf32,
                )

                trt_builder.build()
                result["engine_size_bytes"] = engine_path.stat().st_size
                result["num_optimization_profiles"] = len(self._trt_optimization_profiles)

            return engine_path
        except Exception as e:
            # Use this except block to clean up any partial resources
            self._deactivate()
            raise e

    def _build_modelopt_onnx_autocast(
        self,
        module: nn.Module,
        graph_spec: GraphSpec,
        samples: Sequence[Sample],
        cache_dir: Path,
        quantization_config: ONNXAutoCastConfig,
    ) -> Path:
        """Build the TensorRT model.

        This method will export the module to ONNX and build a TensorRT engine from it using Polygraphy.

        Args:
            module (nn.Module): The module to build the TensorRT model for.
            name (str): The name of the model.
            graph_spec (GraphSpec): The graph spec of the model.
            samples: Recorded samples for the model.
            cache_dir (Path): The cache directory to store the TensorRT model.
            quantization_config (ONNXAutoCastConfig): The quantization configuration.
        """
        try:
            onnx_path = self._export_onnx(module, graph_spec, samples[0], cache_dir)

            step = TensorRTBuildStep.ONNX_AUTOCAST
            with annotate(step.annotation), self._track_build_step(step) as result:
                logger.info("Initializing ONNX autocast")
                onnx_autocast = ONNXAutoCast()

                onnx_path_autocasted = self._prepare_onnx_model_path(cache_dir, suffix="autocast")

                onnx_path_autocasted = onnx_autocast.autocast(
                    input_onnx_path=onnx_path,
                    output_path=onnx_path_autocasted,
                    config=quantization_config,
                    samples=samples,
                    graph_spec=graph_spec,
                )
                result["onnx_size_bytes"] = onnx_path_autocasted.stat().st_size

            step = TensorRTBuildStep.TENSORRT_ENGINE_BUILD
            with annotate(step.annotation), self._track_build_step(step) as result:
                # Initialize TensorRT builder
                logger.info("Initializing TensorRT builder")
                engine_path = self._prepare_trt_engine_path(cache_dir)
                self._trt_optimization_profiles = self.get_profiles(graph_spec=graph_spec, samples=samples)

                trt_builder = TensorRTBuilder(
                    input_onnx_path=onnx_path_autocasted,
                    output_path=engine_path,
                    workspace_size=self._config.workspace_size,
                    optimization_level=self._config.optimization_level,
                    compatibility_level=self._config.compatibility_level,
                    timing_cache=self._timing_cache_path(),
                    profiles=self._trt_optimization_profiles,
                    enable_tf32=self._config.enable_tf32,
                )

                trt_builder.build()
                result["engine_size_bytes"] = engine_path.stat().st_size
                result["num_optimization_profiles"] = len(self._trt_optimization_profiles)

            return engine_path
        except Exception as e:
            # Use this except block to clean up any partial resources
            self._deactivate()
            raise e

    def _export_onnx(
        self, module: nn.Module, graph_spec: GraphSpec, sample: Sample, cache_dir: Path, suffix: str = ""
    ) -> Path:
        """Export Torch or copy an ONNX graph and its external weights into the backend cache."""
        step = TensorRTBuildStep.ONNX_EXPORT
        with annotate(step.annotation), self._track_build_step(step) as result:
            path = self._prepare_onnx_model_path(cache_dir, suffix)
            if isinstance(module, OnnxModule):
                path, size = (Path(module.path), module.path.stat().st_size)
            else:
                translations = (
                    TorchQuantizer.dynamo_translations(module) if self._config.use_modelopt_translation else None
                )
                exporter = ONNXExporter(
                    use_dynamo=self._config.use_dynamo,
                    opset_version=self._config.opset_version,
                    output_path=path,
                    custom_translation_table=translations,
                )
                exporter.export(module=module, sample=sample, graph_spec=graph_spec, device=self._device)
                if translations and torch.ops.tensorrt.dynamic_block_quantize_op.default in translations:
                    TorchQuantizer.pack_nvfp4_weights(path)
                size = path.stat().st_size

            result["onnx_size_bytes"] = size

        # Dynamo already offloaded the module before ONNX optimization.
        if isinstance(module, OnnxModule) or not self._config.use_dynamo:
            with annotate("build: Offloading model to cpu device"):
                offload(module, device="cpu")

        return path

    def _build_standard(
        self, module: nn.Module, graph_spec: GraphSpec, samples: Sequence[Sample], cache_dir: Path
    ) -> Path:
        """Build the TensorRT model.

        This method will export the module to ONNX and build a TensorRT engine from it using Polygraphy.

        Args:
            module (nn.Module): The module to build the TensorRT model for.
            name (str): The name of the model.
            graph_spec (GraphSpec): The graph spec of the model.
            samples: Recorded samples for the model.
            cache_dir (Path): The cache directory to store the TensorRT model.
        """
        try:
            onnx_path = self._export_onnx(module, graph_spec, samples[0], cache_dir)

            step = TensorRTBuildStep.TENSORRT_ENGINE_BUILD
            with annotate(step.annotation), self._track_build_step(step) as result:
                # Initialize TensorRT builder
                logger.info("Initializing TensorRT builder")
                engine_path = self._prepare_trt_engine_path(cache_dir)
                self._trt_optimization_profiles = self.get_profiles(graph_spec=graph_spec, samples=samples)

                trt_builder = TensorRTBuilder(
                    input_onnx_path=onnx_path,
                    output_path=engine_path,
                    workspace_size=self._config.workspace_size,
                    optimization_level=self._config.optimization_level,
                    compatibility_level=self._config.compatibility_level,
                    timing_cache=self._timing_cache_path(),
                    profiles=self._trt_optimization_profiles,
                    enable_tf32=self._config.enable_tf32,
                )

                trt_builder.build()
                result["engine_size_bytes"] = engine_path.stat().st_size
                result["num_optimization_profiles"] = len(self._trt_optimization_profiles)

            return engine_path
        except Exception as e:
            # Use this except block to clean up any partial resources
            self._deactivate()
            raise e

    def _infer(self, *args: Any, **kwargs: Any) -> Any:
        """Infer using the TensorRT engine.

        Args:
            *args: Input tensors
            **kwargs: Named input tensors

        Returns:
            Model outputs
        """
        # Each runner has its own stream. Hold the module buffer until that stream finishes,
        # including CUDA graph capture, replay and error cleanup.
        guard = self._activation_memory.lock if self._activation_memory is not None else contextlib.nullcontext()
        with guard, torch.no_grad():
            try:
                if self._context is None or self._cuda_stream is None:
                    raise RuntimeError("Engine not loaded. Call build() first.")
                graph_spec = self._graph_spec
                if graph_spec is None:
                    raise RuntimeError("Graph specification is not loaded. Call build() first.")

                # Prepare inputs
                arguments = graph_spec.forward_signature.normalize(args, kwargs).arguments
                inputs = self._prepare_inputs(arguments)
                if not inputs:
                    raise ValueError("No input tensors provided for inference")

                self._set_optimization_profiles(inputs)

                # Set input tensor shapes and addresses
                logger.debug("Setting input tensor shapes and addresses")
                self._set_input_tensors(inputs)

                debug_timing = logger.isEnabledFor(logging.DEBUG)
                logger.debug("Executing TensorRT inference")
                # The inference stream must not read inputs before the caller's stream has written them.
                self._cuda_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self._cuda_stream):
                    if debug_timing:
                        self._start_time.record(stream=self._cuda_stream)
                    if self._use_cuda_graphs:
                        self._cuda_graphs.execute(self._cuda_stream)
                    else:
                        execute_engine(self._context, self._cuda_stream.cuda_stream, self._output_allocator)
                    if debug_timing:
                        self._end_time.record(stream=self._cuda_stream)

                # Wait for inference to complete
                self._cuda_stream.synchronize()
                if self._cuda_graphs.capture_failed and self._cuda_graphs.active is not None:
                    self._cuda_graphs.clear()

                if debug_timing:
                    elapsed_time = self._start_time.elapsed_time(self._end_time)
                    logger.debug("Inference completed in %s ms", elapsed_time)

                # Restore the outputs and observable input state.
                return self._prepare_outputs_for_return(arguments)

            except Exception as error:
                self._handle_inference_failure(error)
                raise

    def _handle_inference_failure(self, error: Exception) -> None:
        """Report memory before cleanup and preserve the original error when profiling silences logs.

        Args:
            error: Inference error that will be propagated to the caller.
        """
        module = global_context.get(MODULE_CONTEXT_KEY, "unknown")
        graph = self._graph_spec.name if self._graph_spec is not None else "unknown"
        error.add_note(f"TensorRT inference failed for module {module!r}, graph {graph!r}.")
        if self._device is not None:
            try:
                free, total = torch.cuda.mem_get_info(self._device)
            except Exception as query_error:
                error.add_note(f"Could not query free memory on {self._device}: {query_error}")
            else:
                error.add_note(f"GPU memory on {self._device} before cleanup: {free} bytes free of {total} bytes.")

        try:
            torch.cuda.synchronize(self._device)
            torch.cuda.empty_cache()
        except Exception as cleanup_error:
            error.add_note(f"CUDA cleanup also failed: {cleanup_error}")

    def _activate(self):
        """Activate the TensorRT engine."""
        logger.debug("Activating TensorRT backend")
        engine_artifact = cast(ArtifactPath, self._engine_artifact)
        optimization_profiles_artifact = cast(ArtifactPath, self._trt_optimization_profiles_artifact)

        cuda_set_device(self.device)

        self._trt_runtime = TensorRTRuntime()
        engine_bytes = self._trt_runtime.load_engine(engine_path=engine_artifact.path)

        self._context, self._io_tensors, self._input_names, self._output_names, self._engine_info = (
            self._trt_runtime.create_execution_context(
                engine_bytes=engine_bytes, activation_memory=self._activation_memory
            )
        )
        self._base_context = self._context

        # Initialize CUDA stream for inference
        logger.debug("Creating dedicated CUDA stream for inference")
        self._cuda_stream = torch.cuda.Stream()

        # Initialize timing events
        logger.debug("Creating CUDA events for timing")
        self._start_time = torch.cuda.Event(enable_timing=True)
        self._end_time = torch.cuda.Event(enable_timing=True)

        # Initialize output allocator with engine info for proper dtype handling
        logger.debug("Setting up output allocator")
        self._output_allocator = self._create_output_allocator(self._context)
        self._base_output_allocator = self._output_allocator

        # Load optimization profiles and classify graph eligibility from all inputs.
        self._trt_optimization_profiles = self._load_trt_optimization_profiles(optimization_profiles_artifact.path)
        self._configure_cuda_graphs(self._base_context.engine)

    def _configure_cuda_graphs(self, engine: Any) -> None:
        self._cuda_graphs.configure(
            engine,
            self._io_tensors,
            self._input_names,
            self._trt_optimization_profiles,
            max_graphs=self._config.max_cuda_graphs,
            policy=self._config.cuda_graph_cache_policy,
        )

    def _prepare_shared_memory(self, memory: SharedActivationMemory) -> None:
        """Release private contexts left over from profiling while retaining the loaded engine."""
        self._activation_memory = memory
        if not self.is_active:
            return

        # The last graph from tuning still owns its base context and possibly captures.
        if self._cuda_stream is None or self._base_context is None:
            raise RuntimeError("Cannot share activation memory without an active TensorRT stream and context")
        cuda_set_device(self.device)
        self._cuda_stream.synchronize()
        engine = self._base_context.engine
        self._cuda_graphs.clear()
        self._context = self._base_context = memory.create_context(engine)
        if self._context is None:
            raise RuntimeError("Failed to create a TensorRT execution context for shared activation memory")
        self._output_allocator = self._base_output_allocator = self._create_output_allocator(self._context)
        self._configure_cuda_graphs(engine)

    def _create_output_allocator(self, context):
        """Attach an independent output allocator to an execution context."""
        allocator = TorchOutputAllocator(engine_info=self._engine_info)
        self._configure_output_bindings(context, allocator)
        return allocator

    def _configure_output_bindings(self, context, allocator: TorchOutputAllocator) -> None:
        """Register allocators for independent outputs and record input-aliased outputs."""
        engine_aliases = getattr(self._engine_info, "output_input_aliases", {})
        self._output_input_aliases = engine_aliases if isinstance(engine_aliases, dict) else {}
        self._aliased_outputs = {}

        for output_name in self._output_names:
            if output_name in self._output_input_aliases:
                logger.debug(
                    "Output tensor '%s' aliases input tensor '%s'",
                    output_name,
                    self._output_input_aliases[output_name],
                )
                continue
            success = context.set_output_allocator(output_name, allocator)
            if not success:
                logger.error("Failed to set output allocator for tensor '%s'", output_name)
                raise RuntimeError(f"Failed to set output allocator for tensor '{output_name}'")
            logger.debug("Set output allocator for tensor '%s'", output_name)

    def _create_artifact(self) -> DeploymentArtifact:
        """Create an artifact from the saved engine interface and recorded bounds."""
        if (
            self._engine_artifact is None
            or self._graph_spec is None
            or self._input_names is None
            or self._output_names is None
        ):
            raise RuntimeError("TensorRT artifact requires a built or deployed backend with a recorded interface")

        profiles = self._artifact_profiles()
        inputs = bounded_tensor_specs(self._graph_spec, "input", recorded_names=self._input_names)
        self._validate_artifact_profile_input_bounds(inputs, profiles)
        inputs = tuple(
            replace(
                input_spec,
                min_shape=tuple(
                    min(profile[input_spec.name]["min_shape"][axis] for profile in profiles)
                    for axis in range(len(input_spec.min_shape))
                ),
                max_shape=tuple(
                    max(profile[input_spec.name]["max_shape"][axis] for profile in profiles)
                    for axis in range(len(input_spec.max_shape))
                ),
            )
            for input_spec in inputs
        )
        engine_path = self._engine_artifact.path
        return DeploymentArtifact(
            model=ModelFiles(
                format="tensorrt_plan",
                path=engine_path,
                metadata={"optimization_profiles": profiles, "optimization_profile_count": len(profiles)},
            ),
            inputs=inputs,
            outputs=bounded_tensor_specs(self._graph_spec, "output", recorded_names=self._output_names),
            runtime=RuntimeConfig(
                name="tensorrt",
                options={
                    "use_cuda_graphs": self._config.use_cuda_graphs,
                    "max_cuda_graphs": self._config.max_cuda_graphs,
                    "cuda_graph_cache_policy": self._config.cuda_graph_cache_policy,
                },
            ),
            sample_inputs=self._artifact_sample_inputs(),
        )

    def _artifact_sample_inputs(self) -> tuple[TensorSample, ...]:
        """Derive portable values from the first recorded sample."""
        if self._samples is None:
            return ()
        try:
            return artifact_input_sample(
                cast(GraphSpec, self._graph_spec),
                self._samples[0],
                recorded_names=cast(list[str], self._input_names),
            )
        except Exception as error:
            logger.info("Perf Analyzer will use synthetic inputs: %s", error)
            return ()

    @staticmethod
    def _validate_artifact_profile_input_bounds(
        inputs: tuple[BoundedTensorSpec, ...],
        profiles: tuple[dict[str, dict[str, tuple[int, ...]]], ...],
    ) -> None:
        """Require TensorRT input profiles to stay within recorded input bounds."""
        for profile_index, profile in enumerate(profiles):
            for input_spec in inputs:
                minimum = profile[input_spec.name]["min_shape"]
                maximum = profile[input_spec.name]["max_shape"]
                if len(minimum) != len(input_spec.min_shape):
                    raise ValueError(f"TensorRT profile rank does not match artifact input {input_spec.name!r}")
                for axis, (profile_min, profile_max, graph_min, graph_max) in enumerate(
                    zip(minimum, maximum, input_spec.min_shape, input_spec.max_shape, strict=True)
                ):
                    if profile_min < graph_min or profile_max > graph_max:
                        raise ValueError(
                            f"TensorRT profile {profile_index} input {input_spec.name!r} axis {axis} range "
                            f"[{profile_min}, {profile_max}] exceeds the recorded graph range "
                            f"[{graph_min}, {graph_max}]; output bounds cannot be established"
                        )

    def _artifact_profiles(self) -> tuple[dict[str, dict[str, tuple[int, ...]]], ...]:
        """Describe exact profile ranges as plain data in engine input order."""
        if not self._trt_optimization_profiles or not self._input_names:
            raise RuntimeError("TensorRT artifact requires its optimization profiles")

        result = []
        for profile in self._trt_optimization_profiles:
            unknown_names = set(profile) - set(self._input_names)
            missing_names = set(self._input_names) - set(profile)
            if unknown_names or missing_names:
                raise ValueError(
                    f"TensorRT profile inputs do not match the engine (missing: {sorted(missing_names)}, "
                    f"unknown: {sorted(unknown_names)})"
                )
            result.append({name: self._artifact_profile_shapes(name, profile[name]) for name in self._input_names})
        return tuple(result)

    @staticmethod
    def _artifact_profile_shapes(name: str, shape_range: Any) -> dict[str, tuple[int, ...]]:
        """Validate and copy a Polygraphy shape range into portable metadata."""
        minimum, optimum, maximum = tuple(shape_range.min), tuple(shape_range.opt), tuple(shape_range.max)
        if len({len(minimum), len(optimum), len(maximum)}) != 1:
            raise ValueError(f"TensorRT profile shapes for {name!r} must have the same rank")
        if any(
            not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0
            for shape in (minimum, optimum, maximum)
            for dimension in shape
        ):
            raise ValueError(f"TensorRT profile shapes for {name!r} must contain positive integers")
        if any(not low <= opt <= high for low, opt, high in zip(minimum, optimum, maximum, strict=True)):
            raise ValueError(f"TensorRT profile shapes for {name!r} must satisfy min <= opt <= max")
        return {"min_shape": minimum, "opt_shape": optimum, "max_shape": maximum}

    def _reset_runtime_state(self) -> None:
        """Restore the inactive state even when activation initialized only some resources."""
        self._context = None
        self._base_context = None
        self._io_tensors = None
        self._engine_info = None
        self._cuda_stream = None
        self._start_time = None
        self._end_time = None
        self._outputs = None
        self._output_allocator = None
        self._base_output_allocator = None
        self._output_input_aliases: dict[str, str] = {}
        self._aliased_outputs: dict[str, torch.Tensor] = {}
        self._empty_input_buffers: dict[str, torch.Tensor] = {}
        self._trt_runtime = None
        self._activation_memory: SharedActivationMemory | None = None

    def _deactivate(self):
        """Deactivate the TensorRT engine."""
        logger.debug("Deactivating TensorRT backend")
        try:
            try:
                if self._cuda_stream is not None:
                    self._cuda_stream.synchronize()
            finally:
                self._cuda_graphs.clear()
            with contextlib.ExitStack() as stack:
                if self._context is not None:
                    stack.enter_context(self._context)

            if self._output_allocator is not None:
                self._output_allocator.clear()
            if self._base_output_allocator is not None and self._base_output_allocator is not self._output_allocator:
                self._base_output_allocator.clear()
        except Exception:
            logger.exception("Failed to release TensorRT resources")
        finally:
            self._reset_runtime_state()

    def _deploy(self):
        """Deploys the backend.

        After deploying, the backend is ready to do inference. Backend cannot be deactivated anymore.
        """
        self._activate()

    def _save_trt_optimization_profiles(self, optimization_profiles: list[Profile], cache_dir: Path) -> Path:
        """Save the TensorRT optimization profiles to a file."""
        optimization_profiles_path = self._prepare_trt_optimization_profiles_path(cache_dir)
        with open(optimization_profiles_path, "w") as f:
            json.dump([TensorRTProfile.profile_to_dict(profile) for profile in optimization_profiles], f)
        logger.info("TensorRT optimization profiles saved to %s", optimization_profiles_path)
        return optimization_profiles_path

    def _load_trt_optimization_profiles(self, trt_optimization_profiles_path: Path) -> list[Profile]:
        """Load the TensorRT optimization profiles from a file."""
        try:
            with Path(trt_optimization_profiles_path).open("r") as f:
                profiles_json = json.load(f)
                profiles = [Profile() for _ in profiles_json]
                for profile, profile_json in zip(profiles, profiles_json, strict=True):
                    for name, (min_, opt_, max_) in profile_json.items():
                        profile.add(name, tuple(min_), tuple(opt_), tuple(max_))
                return profiles
        except Exception as e:
            logger.debug("Failed to load TensorRT optimization profiles: %s", e)
            # profile 0 is used by default
            return []

    def _prepare_outputs_for_return(self, arguments: dict[str, Any]) -> Any:
        """Collect TensorRT outputs, restore input changes, and rebuild the module result.

        Results include allocator outputs and outputs bound directly to input buffers. REPLACE_INPUT
        requests adoption as current state where a caller-owned mutable container permits assignment,
        avoiding copy-back into old leaves. Direct arguments and paths containing only tuples still use
        copy-back for COPY_TENSOR changes so the caller observes the update. Aliased results use the same
        restoration path. Container identity is preserved; references to replaced leaves may stay unchanged.

        CUDA graph results are cloned before adoption because replay reuses their output storage.
        This protects restored state from later replay. When a leaf is replaced, its old identity is not preserved.
        """
        graph_spec = self._graph_spec
        if graph_spec is None:
            raise RuntimeError("Graph specification is not loaded. Call build() first.")
        # Get outputs from the allocator (already properly shaped by TensorRT)
        outputs = self._output_allocator.outputs
        outputs.update(self._aliased_outputs)
        # Cached graphs reuse output storage, including outputs that replace input state.
        user_output_names = tuple(
            GraphSpec.tensor_name(locator, spec, "output") for locator, spec in graph_spec.output_spec.tensor_data
        )
        state_output_names = graph_spec.output_names()[len(user_output_names) :]
        flat_outputs = tuple(
            outputs.pop(name) if not self._use_cuda_graphs else cast(torch.Tensor, outputs.pop(name)).clone()
            for name in user_output_names + state_output_names
        )
        mutation_policies = {
            mutation.output_index: TensorMutationPolicy.REPLACE_INPUT
            for mutation in graph_spec.forward_effects_spec.input_mutations
            if mutation.output_index is not None
        }
        result = graph_spec.restore_outputs(
            flat_outputs,
            arguments,
            tensor_mutation_policies=mutation_policies,
        )

        if outputs:
            logger.warning("Outputs not found in graph spec.")
            for name, tensor in outputs.items():
                logger.debug(" - %s not found in graph spec: %s", name, tensor.shape)

        return result

    def _prepare_inputs(self, arguments: dict[str, Any]):
        """Prepare input tensors from normalized arguments.

        Args:
            arguments: Inputs keyed by normalized forward parameter name.

        Returns:
            dict: Dictionary mapping input names to tensors

        Raises:
            ValueError: If inputs are missing or incorrect
        """
        # Use input_names property directly from engine_info
        engine_input_names = set(self._engine_info.input_names)
        inputs = {}
        for locator, tensor_spec in self._graph_spec.input_spec.tensor_data:
            name = GraphSpec.tensor_name(locator, tensor_spec, "input")
            if name in engine_input_names:
                inputs[name] = locator.get_value(arguments)
            else:
                logger.debug("Input: %s not found in inputs", name)

        logger.debug("Prepared %s inputs for inference", len(inputs))
        logger.debug("Inputs names: %s", engine_input_names)
        return inputs

    def _set_input_tensors(self, inputs):
        """Set shapes and memory addresses for input tensors.

        Args:
            inputs: Dictionary mapping input names to tensors
        """
        bound_inputs = {}
        for name, tensor in inputs.items():
            # Ensure tensor is contiguous and on CUDA
            if not tensor.is_contiguous():
                logger.debug("Input tensor %s is not contiguous, making it contiguous", name)
                tensor = tensor.contiguous()

            # Ensure tensor is on CUDA
            if not tensor.is_cuda:
                logger.debug("Input tensor %s is not on CUDA, moving it to CUDA", name)
                tensor = tensor.cuda()

            # Store the modified tensor back in inputs
            inputs[name] = tensor

            # Convert tensor shape to tuple for logging and TensorRT
            shape = tuple(tensor.shape)
            dtype = tensor.dtype
            logger.debug("Setting shape for input tensor %s: %s, dtype=%s", name, shape, dtype)

            # CUDA graphs always use the same memory address for the same input tensors
            if self._use_cuda_graphs:
                tensor = self._cuda_graphs.copy_input(name, tensor, self._cuda_stream)
                if self._cuda_graphs.active.graph is not None:
                    # Replaying must not modify the context captured by this graph.
                    continue

            success = self._context.set_input_shape(name, shape)
            if not success:
                engine_shape = tuple(self._io_tensors[name]["shape"])
                profile_index = self._context.active_optimization_profile
                raise RuntimeError(
                    f"TensorRT rejected shape {shape} for input {name!r} with optimization profile {profile_index}; "
                    f"engine shape is {engine_shape}"
                )
            logger.debug("Set input shape for %s successfully", name)

            success = self._context.set_tensor_address(name, self._input_address(name, tensor))
            if not success:
                raise RuntimeError(f"TensorRT rejected the address for input {name!r}")
            logger.debug("Set tensor address for %s successfully", name)
            bound_inputs[name] = tensor

        self._bind_aliased_outputs(bound_inputs)

    def _input_address(self, name: str, tensor: torch.Tensor) -> int:
        """Return the TensorRT binding address for an input and any output that aliases it.

        Args:
            name: Engine input name.
            tensor: Input tensor on the execution device.

        Returns:
            A non-null device address valid through CUDA graph replay.
        """
        address = tensor.data_ptr()
        if address:
            return address

        # TensorRT treats a null address as an unbound input even for empty tensors.
        # Keep a distinct address per input until all captured graphs are released.
        if name not in self._empty_input_buffers:
            self._empty_input_buffers[name] = tensor.new_empty((1,))
        return self._empty_input_buffers[name].data_ptr()

    def _bind_aliased_outputs(self, bound_inputs: dict[str, torch.Tensor]) -> None:
        """Bind aliased outputs to the addresses of their corresponding inputs."""
        self._aliased_outputs = {}
        for output_name, input_name in self._output_input_aliases.items():
            tensor = bound_inputs.get(input_name)
            if tensor is None:
                raise RuntimeError(f"Aliased TensorRT output {output_name!r} refers to missing input {input_name!r}")
            success = self._context.set_tensor_address(output_name, self._input_address(input_name, tensor))
            if not success:
                raise RuntimeError(
                    f"TensorRT rejected aliased address for output {output_name!r} and input {input_name!r}"
                )
            self._aliased_outputs[output_name] = tensor

    def _set_optimization_profiles(self, inputs: dict[str, torch.Tensor]) -> None:
        """Select an ordinary context or the static profile's cached graph context."""
        index = self._find_optimization_profile(inputs)
        self._cuda_graphs.active = None
        # Drop references to the previous graph context before the cache can evict it.
        if self._base_context is not None:
            self._context = self._base_context
            self._output_allocator = self._base_output_allocator
        # Capture warmup and replay would apply in-place state updates more than once.
        if self._config.use_cuda_graphs and not self._output_input_aliases and self._cuda_graphs.is_eligible(index):
            profile = self._cuda_graphs.select(
                index,
                self._base_context.engine,
                self._cuda_stream,
                self._create_output_allocator,
                self._activation_memory,
            )
            if profile is not None:
                self._context = profile.context
                self._output_allocator = profile.output_allocator
                return

        if (
            self._trt_optimization_profiles
            and self._context.active_optimization_profile != index
            and not self._context.set_optimization_profile_async(index, self._cuda_stream.cuda_stream)
        ):
            raise RuntimeError(f"TensorRT rejected optimization profile {index}")

    def _find_optimization_profile(self, inputs: dict[str, torch.Tensor]) -> int:
        """Find the first matching profile, including validation for a single profile.

        Args:
            inputs: Dictionary mapping input names to tensors
        """
        if not self._trt_optimization_profiles:
            return 0

        for idx, profile in enumerate(self._trt_optimization_profiles):
            if profile.keys() != inputs.keys():
                continue

            for name, (min_shape, _, max_shape) in profile.items():
                tensor = inputs[name]
                if len(tensor.shape) != len(min_shape):
                    break
                if not all(
                    min_ <= actual <= max_
                    for (actual, min_, max_) in zip(tensor.shape, min_shape, max_shape, strict=True)
                ):
                    break

            else:
                logger.debug("Selected TensorRT optimization profile %d", idx)
                return idx

        raise RuntimeError("No TensorRT optimization profile matches the input shapes")

    def get_profiles(self, graph_spec: GraphSpec, samples: Sequence[Sample]) -> list[Profile]:
        """Create profiles from samples or from graph_spec.

        If self._config.profiles is a list, return the user provided profiles.
        If self._config.profiles is TensorRTProfileMode.SINGLE, create a single profile from the graph spec.
        If self._config.profiles is TensorRTProfileMode.SAMPLES_USED, create exact profiles from samples and a wide fallback
        for the graph's shape range, including the discovered maximum batch size.
        Explicit module shape definitions always produce a single authoritative profile and cannot be combined with
        user-provided TensorRT profiles.

        Args:
            graph_spec: Input graph spec
            samples: Recorded samples for the model.

        Returns:
            List of The Polygraphy Profile objects
        """
        if graph_spec.dynamic_shapes:
            if isinstance(self._config.profiles, list):
                raise AITuneUserInputError(
                    "TensorRT profiles cannot be provided together with module dynamic shape definitions."
                )
            return self._get_profiles_from_shapes(graph_spec)

        # if user provided profiles, return them
        if isinstance(self._config.profiles, list):
            return self._get_user_profiles(graph_spec, self._config.profiles)

        if self._config.profiles == TensorRTProfileMode.SINGLE:
            # this will create a single profile from the graph spec
            return self._get_profiles_from_shapes(graph_spec)

        profiles = OrderedDict()
        logger.info("Creating profiles from samples used for tuning")

        # Create a profile
        for idx, sample in enumerate(samples):
            profile = TensorRTProfile()
            args, kwargs = sample
            forward_inputs = graph_spec.forward_signature.normalize(args, kwargs)
            for locator, tensor_spec in graph_spec.input_spec.tensor_data:
                shape = locator.get_value(forward_inputs.arguments).shape
                profile.profile.add(GraphSpec.tensor_name(locator, tensor_spec, "input"), shape, shape, shape)

            logger.debug("Created profile %d: %s", idx, profile)
            profiles[profile] = True

        result = [profile.profile for profile in profiles.keys()]
        if graph_spec.input_spec.detected_dynamic_axis():
            # Exact profiles win for recorded shapes; the final profile covers gaps between them.
            result.extend(self._get_profiles_from_shapes(graph_spec))
        return result

    def _get_user_profiles(self, graph_spec: GraphSpec, user_profiles: list[TensorRTProfile]) -> list[Profile]:
        """Resolve public profile paths to graph tensor names and validate the bindings."""
        bindings = {
            format_tensor_name(locator.path, "input"): GraphSpec.tensor_name(locator, spec, "input")
            for locator, spec in graph_spec.input_spec.tensor_data
        }
        input_names = set(bindings)
        for profile in user_profiles:
            profile_names = cast(set[str], set(profile.profile))
            missing_names = input_names - profile_names
            unknown_names = profile_names - input_names
            if missing_names or unknown_names:
                raise AITuneUserInputError(
                    f"TensorRT profile inputs {sorted(profile_names)} do not match recorded tensor inputs "
                    f"{sorted(input_names)} (missing: {sorted(missing_names)}, unknown: {sorted(unknown_names)})."
                )
        profiles = []
        for user_config in user_profiles:
            resolved = Profile()
            for name, (minimum, optimal, maximum) in user_config.profile.items():
                resolved.add(bindings[name], minimum, optimal, maximum)
            profiles.append(resolved)
        return profiles

    def _get_profiles_from_shapes(self, graph_spec: GraphSpec) -> list[Profile]:
        """Create TensorRT optimization profiles.

        Returns:
            List of Polygraphy Profile objects
        """
        profiles = []

        min_shapes, opt_shapes, max_shapes = self._get_shapes(graph_spec)

        if any([min_shapes, opt_shapes, max_shapes]):
            profile = Profile()
            for name, min_shape in (min_shapes or {}).items():
                opt_shape = opt_shapes.get(name) if opt_shapes else min_shape
                max_shape = max_shapes.get(name) if max_shapes else opt_shape
                logger.info("Adding profile for '%s': min=%s, opt=%s, max=%s", name, min_shape, opt_shape, max_shape)
                profile.add(name=name, min=min_shape, opt=opt_shape, max=max_shape)
            profiles = [profile]

            logger.info("Single profile created from graph spec shapes")

        return profiles

    def _get_shapes(
        self, graph_spec: GraphSpec
    ) -> tuple[dict[str, tuple[int, ...]], dict[str, tuple[int, ...]], dict[str, tuple[int, ...]]]:
        """Get the shapes for the input tensors.

        Args:
            graph_spec: Input graph spec

        Returns:
            Tuple of dictionaries of minimum, optimal, and maximum input shapes
        """
        min_shapes = {}
        opt_shapes = {}
        max_shapes = {}
        for locator, tensor_spec in graph_spec.input_spec.tensor_data:
            input_name = GraphSpec.tensor_name(locator, tensor_spec, "input")
            min_shape, opt_shape, max_shape = graph_spec.get_effective_input_shapes(locator, tensor_spec)
            min_shapes[input_name] = tuple(min_shape)
            opt_shapes[input_name] = tuple(opt_shape)
            max_shapes[input_name] = tuple(max_shape)

        return min_shapes, opt_shapes, max_shapes

    @property
    def _use_cuda_graphs(self) -> bool:
        """Use graphs only for fixed-shape profiles, until capture fails for this instance."""
        return (
            self._config.use_cuda_graphs
            and not self._cuda_graphs.capture_failed
            and self._cuda_graphs.active is not None
        )

    def to_dict(self):
        """Returns the state_dict of the backend."""
        return {
            self.STATE_TYPE: self.__class__.__name__,
            self.STATE_ENGINE_PATH: self._engine_artifact,
            self.STATE_GRAPH_SPEC: self._graph_spec.to_dict(),
            self.STATE_DEVICE: self._device,
            self.STATE_QUANTIZATION_CONFIG: self._config.quantization_config,
            self.STATE_CONFIG: self._config.to_dict(),
            self.STATE_USE_CUDA_GRAPHS: self._config.use_cuda_graphs,
            self.STATE_TRT_OPTIMIZATION_PROFILES_PATH: self._trt_optimization_profiles_artifact,
            self.STATE_SAMPLES: (self._samples.to_dict() if isinstance(self._samples, SampleStore) else self._samples),
        }

    @classmethod
    def from_dict(cls, module: torch.nn.Module | None, state_dict: dict):
        """Creates a backend from a state_dict."""
        backend = cls()
        backend._engine_artifact = state_dict[cls.STATE_ENGINE_PATH]
        backend._trt_optimization_profiles_artifact = state_dict[cls.STATE_TRT_OPTIMIZATION_PROFILES_PATH]
        backend._graph_spec = GraphSpec.from_dict(state_dict[cls.STATE_GRAPH_SPEC])
        backend._device = state_dict[cls.STATE_DEVICE]
        samples_state = state_dict.get(cls.STATE_SAMPLES)
        backend._samples = SampleStore.from_dict(samples_state) if isinstance(samples_state, dict) else samples_state
        backend.state = BackendState.CHECKPOINT_LOADED

        # Reconstruct config with quantization settings
        backend._config = TensorRTBackendConfig.from_dict(state_dict[cls.STATE_CONFIG])

        # Ensure CUDA graphs are disabled when loading from checkpoint
        # CUDA graphs cannot be serialized and must be re-captured
        if backend._config.use_cuda_graphs:
            logger.info("CUDA graphs were enabled in saved state, but will be re-captured on first inference")
            # CUDA graph state will be None initially, triggering re-capture

        return backend


def _activation_groups(
    backends: Iterable[Backend], device: torch.device | None
) -> dict[torch.device, list[TensorRTBackend]]:
    groups: dict[torch.device, list[TensorRTBackend]] = {}
    for backend in backends:
        if isinstance(backend, TensorRTBackend) and backend.state in (
            BackendState.INACTIVE,
            BackendState.ACTIVE,
            BackendState.CHECKPOINT_LOADED,
        ):
            target = device or backend.device
            # Match cuda_set_device(), which resolves an unspecified CUDA index to zero.
            if target == torch.device("cuda"):
                target = torch.device("cuda:0")
            groups.setdefault(target, []).append(backend)
    return {
        target: runners
        for target, runners in groups.items()
        if len(runners) > 1 and not all(runner.is_active for runner in runners)
    }


@contextlib.contextmanager
def share_activation_memory(backends: Iterable[Backend], device: torch.device | None) -> Generator[None, None, None]:
    """Share TensorRT enqueue memory within one module, independently on each device.

    Args:
        backends: Selected runners for this module's recorded graphs.
        device: Checkpoint deployment override, or None to use each runner's device.

    Yields:
        Load the engines before allocating the largest required buffer.
    """
    groups = _activation_groups(backends, device)
    if not groups or not SharedActivationMemory.supported():
        yield
        return
    pending = []
    try:
        for target, runners in groups.items():
            memory = SharedActivationMemory()
            pending.append((target, runners, memory))
            for runner in runners:
                runner._prepare_shared_memory(memory)
        yield
        for target, runners, memory in pending:
            with torch.cuda.device(target):
                memory.allocate([runner._base_context for runner in runners], target)
                # The caching allocator can return storage still in use on the allocating stream.
                for runner in runners:
                    runner._cuda_stream.wait_stream(torch.cuda.current_stream())
    finally:
        # Activation can fail before the caller reaches the remaining runners.
        for _, runners, _ in pending:
            for runner in runners:
                if runner.state in (BackendState.INACTIVE, BackendState.CHECKPOINT_LOADED):
                    runner._activation_memory = None
