# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch Inductor AOT backend."""

from collections.abc import Callable, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from logging import getLogger
from pathlib import Path
from typing import Any, Self, cast

import nvtx
import torch
import torch.nn as nn
from torch.nn.utils.stateless import _reparametrize_module
from torchao.utils import TorchAOBaseTensor

from aitune.exceptions import AITuneUserInputError
from aitune.records import DeploymentArtifact, ModelFiles, RuntimeConfig, TensorSample
from aitune.torch.artifact import artifact_input_sample, bounded_tensor_specs
from aitune.torch.backend.backend import (
    Backend,
    BackendBuildStep,
    BackendConfig,
    BackendState,
    BuildMode,
    ExecutionMode,
)
from aitune.torch.checkpoint.artifact import ArtifactPath
from aitune.torch.libs.exporting import TorchExporter
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_store import Sample, SampleStore
from aitune.torch.utils.aot_input_shapes import (
    StaticInputShapes,
    check_static_input_shapes,
)
from aitune.torch.utils.module import move_module_to_device, offload
from aitune.torch.utils.pt2_artifact import PT2CallContract, PT2CallContractState

logger = getLogger(__name__)


class TorchInductorAotBuildStep(BackendBuildStep):
    """Identifiers for discrete sub-steps of a TorchInductorAot backend build."""

    TORCH_EXPORT = "Torch export"
    AOT_COMPILE = "AOT compile"


@dataclass
class TorchInductorAotBackendConfig(BackendConfig):
    """Configuration for TorchInductorAotBackend.

    Args:
        inductor_configs (dict): Mapping of ``torch._inductor.config`` attribute names to values,
            passed to ``torch._inductor.aoti_compile_and_package()``.
            Call ``torch._inductor.list_options()`` to see all available keys.
            Example: ``{"max_autotune": True, "coordinate_descent_tuning": True}``
    """

    inductor_configs: dict[str, Any] | None = None


class TorchInductorAotBackend(Backend[TorchInductorAotBackendConfig]):
    """Backend that compiles models using AOT Inductor (``torch._inductor.aoti_compile_and_package``).

    Requires PyTorch >= 2.6.

    Performs Ahead-of-Time compilation to a portable ``.pt2`` artifact saved to disk.
    Dynamic batch shapes are inferred automatically from ``graph_spec`` when a batch axis is
    detected. At inference time the artifact is loaded via ``torch._inductor.aoti_load_package``;
    Python-side static input shape checks precede the compiled runner.

    Workflow::

        backend = TorchInductorAotBackend()
        # build / tune as usual through ait.tune()
        ait.save(model, "model.ait")
        # later
        ait.load(model, "model.ait")
    """

    _build_mode = BuildMode.AHEAD_OF_TIME
    _execution_modes = frozenset({ExecutionMode.SINGLE_GPU, ExecutionMode.MULTI_GPU})

    # State dictionary keys
    STATE_TYPE = "type"
    STATE_COMPILED_MODEL_PATH = "compiled_model_path"
    STATE_DEVICE = "device"
    STATE_GRAPH_SPEC = "graph_spec"
    STATE_PT2_CALL_CONTRACT = "pt2_call_contract"
    STATE_SAMPLES = "samples"
    STATE_STATIC_INPUT_SHAPES = "static_input_shapes"

    def __init__(self, config: TorchInductorAotBackendConfig | None = None):
        """Initialize TorchInductorAotBackend.

        Args:
            config: Configuration for AOT Inductor compilation.
        """
        super().__init__(config or TorchInductorAotBackendConfig())
        self._compiled_model_artifact: ArtifactPath | None = None
        self._runner: Callable[..., Any] | None = None
        self._graph_spec: GraphSpec | None = None
        self._pt2_call_contract: PT2CallContract | None = None
        self._pt2_call_contract_error: str | None = None
        self._samples: Sequence[Sample] | None = None
        self._static_input_shapes: StaticInputShapes | None = None

    def key(self) -> str:
        """Returns the key of the backend."""
        return f"{self.__class__.__name__}_{self._config.key()}"

    def describe(self) -> str:
        """Returns the description of the backend."""
        return f"{self.__class__.__name__}({self._config.describe()})"

    def artifact(self) -> DeploymentArtifact:
        """Create the deployment record on request, including after deactivation."""
        try:
            return self._create_artifact()
        except (OSError, RuntimeError, ValueError) as error:
            raise RuntimeError(f"PT2 artifact is not available for deployment: {error}") from error

    def _build(self, module: nn.Module, graph_spec: GraphSpec, samples: SampleStore, cache_dir: Path) -> Self:
        """Export and compile the model with AOT Inductor, then load the runner."""
        self._graph_spec = graph_spec
        self._samples = samples
        module = module.eval()
        move_module_to_device(module, self.device)

        with self._track_build_step(TorchInductorAotBuildStep.TORCH_EXPORT):
            # Export leaves weakrefs that prevent swap_tensors from offloading TorchAO weights.
            # Give export temporary parameters that share storage with the originals.
            weights: dict[str, torch.Tensor] = {}
            for name, param in module.named_parameters():
                if isinstance(param, TorchAOBaseTensor):
                    weights[name] = nn.Parameter(param, requires_grad=param.requires_grad)
            with (
                _reparametrize_module(module, weights, tie_weights=True, stack_weights=True)
                if weights
                else nullcontext()
            ):
                export_result = TorchExporter().export(module, samples[0], graph_spec, device=self.device)
            self._static_input_shapes = export_result.static_input_shapes

        # FIXME: This extra forward pass can mutate model state. Replace it with the shared export contract once the
        # exporter exposes the recorded output structure and tensor ordering.
        self._capture_call_contract(module, samples[0])

        with self._track_build_step(TorchInductorAotBuildStep.AOT_COMPILE) as result:
            self._compiled_model_artifact = ArtifactPath(cache_dir, "model.pt2")
            logger.info("Compiling model with AOT Inductor to %s.", self._compiled_model_artifact)
            torch._inductor.aoti_compile_and_package(
                export_result.exported_program,
                package_path=str(self._compiled_model_artifact.path),
                inductor_configs=self._config.inductor_configs or {},
            )
            result["compiled_model_size_bytes"] = self._compiled_model_artifact.path.stat().st_size
        logger.info("AOT Inductor compilation complete with package path %s.", self._compiled_model_artifact)

        # The compiled artifact is self-contained; offload the original module
        # before loading the runner to reduce peak GPU memory.
        del export_result, weights
        offload(module, device="cpu")

        self._activate()
        return self

    def _capture_call_contract(self, module: nn.Module, sample: Sample) -> None:
        """Capture PT2 tensor ordering without changing backend build success."""
        self._pt2_call_contract = None
        self._pt2_call_contract_error = None
        try:
            args, kwargs = sample
            with torch.no_grad():
                output = module(*args, **kwargs)
            graph_spec = cast(GraphSpec, self._graph_spec)
            contract = PT2CallContract.capture(graph_spec, sample, output)
            self._pt2_call_contract = contract
        except Exception as error:
            self._pt2_call_contract_error = str(error)
            logger.info("PT2 package will not be available for deployment: %s", error)

    def _activate(self):
        """Load the compiled model from disk."""
        compiled_model_artifact = cast(ArtifactPath, self._compiled_model_artifact)
        logger.debug("Loading compiled AOT Inductor runner from %s.", compiled_model_artifact)
        # The CPU runner rejects explicit indices; keep -1 (the loader default) for CPU devices.
        device_index = -1 if self.device.type == "cpu" else (self.device.index or 0)
        self._runner = torch._inductor.aoti_load_package(str(compiled_model_artifact.path), device_index=device_index)

    def _create_artifact(self) -> DeploymentArtifact:
        """Describe the compiled package using its captured tensor ordering."""
        if self._compiled_model_artifact is None or self._graph_spec is None:
            raise RuntimeError("PT2 artifact requires a compiled package and graph specification")
        if self._pt2_call_contract is None:
            detail = f": {self._pt2_call_contract_error}" if self._pt2_call_contract_error else ""
            raise RuntimeError(f"PT2 artifact requires a captured call contract{detail}")

        contract = self._pt2_call_contract
        input_names = tuple(f"INPUT__{index}" for index in range(len(contract.input_order)))
        output_names = tuple(f"OUTPUT__{index}" for index in range(len(contract.output_order)))
        return DeploymentArtifact(
            model=ModelFiles(
                format="pt2",
                path=self._compiled_model_artifact.path,
                metadata={"structured_call": contract.structured},
            ),
            inputs=bounded_tensor_specs(
                self._graph_spec,
                "input",
                metadata_indices=contract.input_order,
                artifact_names=input_names,
            ),
            outputs=bounded_tensor_specs(
                self._graph_spec,
                "output",
                metadata_indices=contract.output_order,
                artifact_names=output_names,
            ),
            runtime=RuntimeConfig(name="aotinductor"),
            sample_inputs=self._artifact_sample_inputs(contract, input_names),
        )

    def _artifact_sample_inputs(
        self, contract: PT2CallContract, input_names: tuple[str, ...]
    ) -> tuple[TensorSample, ...]:
        """Derive portable values from the checkpointed sample and PT2 input order."""
        if self._samples is None:
            return ()
        try:
            return artifact_input_sample(
                cast(GraphSpec, self._graph_spec),
                self._samples[0],
                metadata_indices=contract.input_order,
                artifact_names=input_names,
            )
        except Exception as error:
            logger.info("Perf Analyzer will use synthetic inputs: %s", error)
            return ()

    @nvtx.annotate(message="TorchInductorAotBackend.infer", domain="AITune", color="orange")
    def _infer(self, *args: Any, **kwargs: Any) -> Any:
        """Run inference with the compiled AOT Inductor runner.

        Flatten current arguments in the recorded input order. The forward effects specification consumes extra
        state results, applies mutations, and restores structured outputs. Keep the default PRESERVE_INPUT
        policy so a recorded in-place update reaches the original tensor, including references held
        outside its container. Copy-back is skipped if the runner already returned that same object.
        Recorded REPLACE_TENSOR changes still install a new tensor, matching assignment in forward.

        For ``module(x, state={"bias": bias, "scale": 2})``, ``flat_inputs`` contains ``(x, bias)``
        in recorded tensor-path order. The export adapter rebuilds the structured call and retains
        the non-tensor value ``scale=2`` from the recorded sample. Inference extracts current tensor
        references in that same order, so equivalent positional and keyword calls reach the same runner inputs.

        Args:
            *args: Inference arguments.
            **kwargs: Inference keyword arguments.

        Returns:
            Any: The result of the inference.
        """
        if self._static_input_shapes is None or self._graph_spec is None:
            raise RuntimeError("Compiled AOT input shape metadata is missing. Rebuild or re-tune this backend.")
        graph_spec = self._graph_spec
        with torch.no_grad():
            # Internal lifecycle invariant: activation loads the runner before inference.
            assert self._runner is not None, "Active AOT Inductor backend must have a loaded runner."  # noqa: S101
            forward_inputs = graph_spec.forward_signature.normalize(args, kwargs)
            try:
                flat_inputs = graph_spec.input_spec.flatten_tensors(forward_inputs.arguments)
            except (AttributeError, IndexError, KeyError, TypeError) as error:
                raise AITuneUserInputError(f"Cannot read the compiled AOT tensor inputs: {error}") from error
            check_static_input_shapes(self._static_input_shapes, graph_spec, flat_inputs)
            flat_outputs = self._runner(*flat_inputs)
            return graph_spec.restore_outputs(flat_outputs, forward_inputs.arguments)

    def _deactivate(self):
        """Deactivate backend."""
        self._runner = None

    def _deploy(self):
        """Deploy backend."""
        self._activate()

    def to_dict(self) -> dict:
        """Returns the state_dict of the backend."""
        if self._compiled_model_artifact is None or self._graph_spec is None:
            raise RuntimeError("Backend has not been built yet. Please call build() first.")
        return {
            self.STATE_TYPE: self.__class__.__name__,
            self.STATE_COMPILED_MODEL_PATH: self._compiled_model_artifact,
            self.STATE_DEVICE: self._device,
            self.STATE_GRAPH_SPEC: self._graph_spec.to_dict(),
            self.STATE_PT2_CALL_CONTRACT: (
                self._pt2_call_contract.to_dict() if self._pt2_call_contract is not None else None
            ),
            self.STATE_SAMPLES: (self._samples.to_dict() if isinstance(self._samples, SampleStore) else self._samples),
            self.STATE_STATIC_INPUT_SHAPES: self._static_input_shapes,
        }

    @classmethod
    def from_dict(cls, module: nn.Module | None, state_dict: dict) -> "TorchInductorAotBackend":
        """Creates a backend from a state_dict."""
        if state_dict.get(cls.STATE_TYPE) != cls.__name__:
            raise ValueError(f"Invalid state_dict type: {state_dict.get(cls.STATE_TYPE)}")

        backend = cls()
        backend._compiled_model_artifact = state_dict[cls.STATE_COMPILED_MODEL_PATH]
        backend._device = state_dict[cls.STATE_DEVICE]
        backend._graph_spec = GraphSpec.from_dict(state_dict[cls.STATE_GRAPH_SPEC])
        contract: PT2CallContractState | None = state_dict.get(cls.STATE_PT2_CALL_CONTRACT)
        backend._pt2_call_contract = PT2CallContract.from_dict(contract) if contract is not None else None
        samples_state = state_dict.get(cls.STATE_SAMPLES)
        backend._samples = SampleStore.from_dict(samples_state) if isinstance(samples_state, dict) else samples_state
        shapes = state_dict.get(cls.STATE_STATIC_INPUT_SHAPES)
        backend._static_input_shapes = tuple(tuple(shape) for shape in shapes) if shapes is not None else None
        backend.state = BackendState.CHECKPOINT_LOADED
        return backend
