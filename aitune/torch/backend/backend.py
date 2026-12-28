# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend interface."""

import contextlib
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Generator
from dataclasses import asdict, dataclass, fields
from enum import Enum
from pathlib import Path
from typing import Any, ClassVar, Generic, Self, TypeVar

import torch
import torch.nn as nn

from aitune.records import DeploymentArtifact
from aitune.torch.backend.activation import ActivationContext
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.onnx_module import OnnxModule
from aitune.torch.module.sample_store import SampleStore
from aitune.torch.utils.memory import release_transient_memory
from aitune.utils.hashing import hash_string
from aitune.utils.monitoring import annotate, with_backend_context
from aitune.utils.serialization import json_serialize


class BackendBuildStep(str, Enum):
    """Base class for backend build step enums."""

    @property
    def annotation(self) -> str:
        """Label used for NVTX annotation."""
        return f"build: {self.value}"


class BackendState(Enum):
    """Enum representing the state of a backend.

    Attributes:
        INIT: The backend is initialized, there was no tuning done yet.
        INACTIVE: The model was tuned but the backend is deactivated, you can't do inference
        ACTIVE: The model was tuned and the backend is activated, you can do inference
        CHECKPOINT_LOADED: The backend was loaded from a checkpoint, it is ready to be deployed
        DEPLOYED: The model was tuned and is ready to use, you can do inference. All data required to jit building has
        been freed; deactivation releases the backend permanently.
        RELEASED: A deployed backend was deactivated and cannot be activated again.

    State transitions:
    ```mermaid
    stateDiagram
        [*] --> init
        init --> active: When backend is built successfully
        active --> inactive: When backend is deactivated
        inactive --> active: When backend is activated again
        checkpoint_loaded --> deployed: When backend is deployed from checkpoint
        checkpoint_loaded --> active: When backend is activated from checkpoint
        active --> deployed: When backend is deployed after being active
        deployed --> released: When backend is deactivated
        released --> [*]
    ```

    Note:
    - Changing state to deployed should be done in `ModuleWrapper` as it does a proxy of `forward` method and reverses
    that in order to deploy/recompile jit backends.
    - After loading a checkpoint you can still do activation when grokking with the code but bare in mind that jit
    backends do recompilation.

    This abstract class has public interface methods which manage state of the backend:
        build(): Builds backend, changes state to ACTIVE
        activate(): Activates backend, changes state to ACTIVE
        deactivate(): Deactivates backend, changes state to INACTIVE or RELEASED
        deploy(): Deploys backend, changes state to DEPLOYED

    Each method calls corresponding private method which should not change state differently - with one exception:
      _build should set state to ACTIVE after building the backend. This is to ensure that rest of the system
      can use the backend in ACTIVE state and prevents unnecessary recompilation of jit backends.

    Each backend implementation should implement public methods:
        to_dict(): Returns the state_dict of the backend
        from_dict(): Creates a backend from a state_dict

    and private ones:
        _build(): Builds backend, changes state to ACTIVE
        _activate(): Activates backend, changes state to ACTIVE
        _deactivate(): Deactivates backend, changes state to INACTIVE
        _deploy(): Deploys backend, changes state to DEPLOYED
        _infer(): Runs inference with the given arguments

    Every backend must explicitly declare its supported execution modes and build mode.
    """

    INIT = "init"
    INACTIVE = "inactive"
    ACTIVE = "active"
    CHECKPOINT_LOADED = "checkpoint_loaded"
    DEPLOYED = "deployed"
    RELEASED = "released"


class ExecutionMode(str, Enum):
    """Execution topologies supported by a backend."""

    SINGLE_GPU = "single_gpu"
    MULTI_GPU = "multi_gpu"


class ModuleFormat(str, Enum):
    """Source module formats supported by a backend."""

    TORCH = "torch"
    ONNX = "onnx"


class BuildMode(str, Enum):
    """Timing used by a backend to build the tuned module."""

    AHEAD_OF_TIME = "ahead_of_time"
    JUST_IN_TIME = "just_in_time"


@dataclass
class BackendConfig:
    """Configuration for a backend."""

    def key(self) -> str:
        """Returns the keys of the backend configuration."""
        config_dict = json_serialize(self.to_dict())
        config_dict_str = json.dumps(config_dict)
        key = hash_string(config_dict_str)
        return key

    def describe(self) -> str:
        """Describe the backend configuration. Display only changed fields."""
        default = self.__class__()
        changed_fields = self._get_changed_fields(self, default)
        return ",".join(changed_fields)

    @classmethod
    def from_dict(cls, data: dict) -> "BackendConfig":
        """Initialise config from a plain dict (e.g. parsed from YAML).

        The default implementation passes all keys as keyword arguments.
        Override in subclasses that need type conversion (e.g. nested dicts,
        enum values, or pickle-serialised objects).
        """
        return cls(**data)

    def to_dict(self):
        """Returns the state_dict of the backend."""
        return asdict(self)

    def to_json(self, path: Path):
        """Saves the backend configuration to a file."""
        config_dict = json_serialize(self.to_dict())
        with open(path, "w") as f:
            json.dump(config_dict, f, indent=2)

    def _default_describe_fields(self) -> list[str]:
        """Returns the default fields to describe."""
        return []

    def _get_changed_fields(
        self,
        current,
        other,
        exclude: list[str] | None = None,
        include: list[str] | None = None,
    ) -> list[str]:
        """Returns the changed fields of the backend configuration."""
        if exclude is None:
            exclude = []
        if include is None:
            include = self._default_describe_fields()

        changed_fields = []
        for f in fields(current):
            if f.name in exclude and f.name not in include:
                continue
            if f.name in include or getattr(current, f.name) != getattr(other, f.name):
                changed_fields.append(f"{f.name}={getattr(current, f.name)}")
        return changed_fields


ConfigType = TypeVar("ConfigType", bound=BackendConfig | None)


@with_backend_context
class Backend(ABC, Generic[ConfigType]):
    """Backend interface for tuning a module."""

    # Supported devices types
    _devices: ClassVar[list[str]] = ["cpu", "cuda"]
    _execution_modes: ClassVar[frozenset[ExecutionMode]]
    _build_mode: ClassVar[BuildMode]
    # Native weights use the original module's parameter storage without a copy per graph.
    _uses_native_weights: ClassVar[bool] = False
    _supported_modules: ClassVar[frozenset[ModuleFormat]] = frozenset({ModuleFormat.TORCH})

    def __init_subclass__(cls, **kwargs) -> None:
        """Require each backend subclass to declare its execution and build modes."""
        super().__init_subclass__(**kwargs)
        required_modes = ("_execution_modes", "_build_mode")
        missing_modes = [name for name in required_modes if name not in cls.__dict__]
        if missing_modes:
            missing = ", ".join(missing_modes)
            raise TypeError(f"{cls.__name__} must explicitly define {missing}")

        execution_modes = cls.__dict__["_execution_modes"]
        if (
            not isinstance(execution_modes, frozenset)
            or not execution_modes
            or not all(isinstance(mode, ExecutionMode) for mode in execution_modes)
        ):
            raise TypeError(f"{cls.__name__}._execution_modes must be a non-empty frozenset of ExecutionMode values")

        if not isinstance(cls.__dict__["_build_mode"], BuildMode):
            raise TypeError(f"{cls.__name__}._build_mode must be a BuildMode value")

    def __init__(self, config: ConfigType = None):
        """Initialize the backend."""
        self.state = BackendState.INIT
        self._device: torch.device | None = None
        self._activation_context: ActivationContext | None = None
        self._config: ConfigType = config
        self._build_results = []

    @contextlib.contextmanager
    def _track_build_step(self, step: BackendBuildStep) -> Generator[dict[str, Any], None, None]:
        """Record a build step result."""
        result: dict[str, Any] = {"step": step}
        try:
            yield result
            result["success"] = True
        except Exception:
            result["success"] = False
            raise
        finally:
            self._build_results.append(result)

    @annotate(color="orange")
    def build(
        self,
        module: nn.Module,
        graph_spec: GraphSpec,
        samples: SampleStore,
        device: torch.device,
        cache_dir: Path,
        log_file: Path | None = None,
    ) -> Self:
        """Build the model with the given arguments.

        After building, the backend should be activated.
        """
        if self.state != BackendState.INIT:
            raise RuntimeError(f"Backend {self.name} build should be called only once")

        from aitune.torch.tune_data.reporting import report_backend_build

        with report_backend_build(self, log_file=log_file):
            try:
                self._assert_supported_modules(module)
                self._assert_device(device)
                self._assert_execution_mode(module)
                self._set_device(device)
                self._save_config(cache_dir)
                with self._initialize_runner(BackendState.ACTIVE):
                    return self._build(module, graph_spec, samples, cache_dir)
            except Exception as e:
                self._logger.error(
                    "Failed to build backend(%s): %s",
                    self.__class__.__name__,
                    e,
                    exc_info=True,
                )
                raise

    def _assert_supported_modules(self, module: nn.Module) -> None:
        """Reject source module formats that the backend does not support."""
        module_format = ModuleFormat.ONNX if isinstance(module, OnnxModule) else ModuleFormat.TORCH
        if module_format not in self._supported_modules:
            raise RuntimeError(f"Backend {self.name} does not support {module_format.value} modules")

    def _assert_execution_mode(self, module: nn.Module) -> None:
        """Reject the module execution mode when the backend does not support it."""
        from aitune.torch.distributed import is_distributed_module

        execution_mode = ExecutionMode.MULTI_GPU if is_distributed_module(module) else ExecutionMode.SINGLE_GPU
        if execution_mode not in self.execution_modes:
            raise RuntimeError(f"Backend {self.name} does not support {execution_mode.value} execution")

    @annotate(color="cyan")
    def activate(self, *, context: ActivationContext | None = None):
        """Activate this runner or keep its existing resources when already active.

        Args:
            context: Resources shared within the module. The caller finalizes the context
                after loading all runners. Standalone activation needs no context.
        """
        if self.state == BackendState.INIT:
            raise RuntimeError(f"Cannot activate backend {self.name}, backend should be built first")
        if self.state == BackendState.DEPLOYED:
            raise RuntimeError(f"Cannot activate backend {self.name}, backend is already deployed")
        if self.state == BackendState.RELEASED:
            raise RuntimeError(f"Cannot activate backend {self.name}, deployed backend has been released")

        if self.state == BackendState.INACTIVE or self.state == BackendState.CHECKPOINT_LOADED:
            with self._initialize_runner(BackendState.ACTIVE, context):
                self._activate()

    @annotate(color="red")
    def deactivate(self):
        """Deactivates backend.

        After deactivating, the backend cannot be used to do inference.
        Deployed backends are permanently released; load a new instance to use them again.
        """
        if self.state == BackendState.INIT:
            raise RuntimeError(f"Cannot deactivate backend {self.name}, backend should be built first")
        if self.state == BackendState.CHECKPOINT_LOADED:
            raise RuntimeError(f"Cannot deactivate backend {self.name}, backend has not been deployed")

        if self.state in (BackendState.ACTIVE, BackendState.DEPLOYED):
            next_state = BackendState.RELEASED if self.state == BackendState.DEPLOYED else BackendState.INACTIVE
            self._deactivate()
            self.state = next_state
            self._clean_memory()

    @annotate(color="cyan")
    def deploy(self, device: torch.device | None, *, context: ActivationContext | None = None):
        """Deploys the backend.

        After deploying, the backend is ready to do inference. Deactivation permanently releases it.

        Args:
            device: The device to deploy the backend on.
            context: Resources shared by the module's runners on their deployment devices.
        """
        if self.state != BackendState.CHECKPOINT_LOADED:
            raise RuntimeError(f"Cannot deploy backend {self.name}, backend should be loaded from a checkpoint")

        self._set_device(device)
        with self._initialize_runner(BackendState.DEPLOYED, context):
            self._deploy()

    @annotate(color="green")
    def infer(self, *args: Any, **kwargs: Any) -> Any:
        """Run inference with the given arguments.

        Args:
            args: Variable length argument list.
            kwargs: Arbitrary keyword arguments.

        Returns:
            Any: The result of the inference.
        """
        if self.state != BackendState.ACTIVE and self.state != BackendState.DEPLOYED:
            raise RuntimeError(f"Cannot run inference, backend {self.name} should be activated first")

        return self._infer(*args, **kwargs)

    def artifact(self) -> DeploymentArtifact:
        """Return the deployable artifact produced by this backend.

        Returns:
            The backend's finalized artifact.

        Raises:
            RuntimeError: If this backend does not produce an independently deployable artifact.
        """
        raise RuntimeError(f"Backend {self.name} does not produce a deployable artifact")

    @abstractmethod
    def key(self) -> str:
        """Returns the key of the backend."""
        ...

    @abstractmethod
    def describe(self) -> str:
        """Returns the description of the backend."""
        ...

    def calibrates(self) -> bool:
        """Return whether this backend calibrates on recorded samples during its build."""
        return False

    @abstractmethod
    def to_dict(self) -> dict[str, Any]:
        """Returns the state_dict of the backend.

        Files or directories required to restore the backend must be represented by
        :class:`aitune.torch.backend.ArtifactPath`. A checkpoint copies only values
        explicitly marked with ``ArtifactPath``; ordinary :class:`pathlib.Path`
        values are serialized without copying their targets.
        """
        ...

    @classmethod
    @abstractmethod
    def from_dict(cls, module: torch.nn.Module | None, state_dict: dict) -> Self:
        """Creates a backend from a module and state_dict.

        Artifact values have already been relocated by the checkpoint loader and
        are provided as ready-to-use :class:`aitune.torch.backend.ArtifactPath`
        objects. Implementations should use them directly without reconstructing
        or rebasing their paths.
        """
        ...

    @property
    def name(self) -> str:
        """Name of a backend."""
        return self.__class__.__name__

    @property
    def device(self) -> torch.device:
        """Get the device of the backend.

        Returns:
            The device the module is using.

        Raises:
            RuntimeError: If the device is not set yet by build() or deploy().
        """
        if self._device is None:
            raise RuntimeError(f"Device of backend {self.name} is not set. Call build() or deploy() first.")
        return self._device

    @property
    def build_mode(self) -> BuildMode:
        """Return when the backend builds the tuned module."""
        return self._build_mode

    @property
    def execution_modes(self) -> frozenset[ExecutionMode]:
        """Return the execution modes supported by this backend."""
        return self._execution_modes

    @property
    def uses_native_weights(self) -> bool:
        """Return whether graph runners use the original module's parameter storage directly."""
        return self._uses_native_weights

    @property
    def is_active(self) -> bool:
        """Returns True if the backend is active."""
        return self.state == BackendState.ACTIVE

    @abstractmethod
    def _build(self, module: nn.Module, graph_spec: GraphSpec, samples: SampleStore, cache_dir: Path) -> Self:
        """Build the model with the given arguments.

        After building, the backend should be activated.

        Args:
            module: The module to build the backend on.
            name: The name of the backend.
            graph_spec: The graph specification of the backend.
            samples: Recorded samples used to build the backend.
            cache_dir: The cache directory to store the backend artifacts.
        """
        ...

    @abstractmethod
    def _activate(self):
        """Activates backend.

        After activating, the backend should be ready to do inference.
        """
        ...

    @abstractmethod
    def _deactivate(self):
        """Deactivates backend.

        Also called for partial resources after a failed build, activation or deployment.
        Release only initialized resources. After deactivation the backend cannot run inference.
        """
        ...

    @abstractmethod
    def _deploy(self):
        """Deploys the backend.

        After deploying, the backend is ready to do inference. Deactivation permanently releases it.
        """
        ...

    @abstractmethod
    def _infer(self, *args, **kwargs):
        """Run inference with the given arguments.

        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            Any: The result of the inference.
        """
        ...

    def _assert_device(self, device: torch.device):
        """Assert the device of the backend.

        Args:
            device: The device to assert.
        """
        if device.type not in self._devices:
            raise ValueError(f"Device {device.type} is not supported by the backend {self.name}")

    def _set_device(self, device: torch.device | None):
        """Set the device of the backend.

        Args:
            device: The device to set the backend on.
        """
        if device is not None:
            self._device = device

        if self._device is None:
            raise ValueError("Device is not set. Please set the device before deploying.")

    def _save_config(self, cache_dir: Path) -> None:
        """Store backend configuration metadata when configuration is available."""
        if self._config is None:
            return
        if not isinstance(self._config, BackendConfig):
            raise TypeError(f"Backend config must be a BackendConfig, got {type(self._config).__name__}")

        config_path = cache_dir / "config.json"
        self._config.to_json(config_path)
        self._logger.info("Config saved to %s", config_path)

    @property
    def _logger(self) -> logging.Logger:
        """Get a logger specific to this backend implementation."""
        return logging.getLogger(f"{self.__class__.__module__}")

    @contextlib.contextmanager
    def _initialize_runner(
        self, target_state: BackendState, context: ActivationContext | None = None
    ) -> Generator[None, None, None]:
        """Release partial runners if startup or memory cleanup fails.

        Public deactivate() cannot release a runner in its initial state.

        Args:
            target_state: State to publish only after startup and cleanup succeed.
            context: Expose module resources only during setup, keeping existing hook signatures.
        """
        self._activation_context = context
        try:
            with release_transient_memory():
                yield
        except Exception:
            try:
                self._deactivate()
            except Exception:
                self._logger.warning("Failed to clean up partial %s", type(self).__name__, exc_info=True)
            raise
        finally:
            self._activation_context = None
        self.state = target_state

    def _clean_memory(self):
        """Clean up memory."""
        with release_transient_memory():
            torch._dynamo.reset()
            torch.compiler.reset()


class DummyBackend(Backend):
    """Dummy backend for testing purposes."""

    _devices = ["cpu", "cuda"]
    _execution_modes = frozenset({ExecutionMode.SINGLE_GPU})
    _build_mode = BuildMode.AHEAD_OF_TIME

    def key(self) -> str:
        """Returns the key of the backend."""
        return f"{self.__class__.__name__}"

    def describe(self) -> str:
        """Returns the description of the backend."""
        return "Dummy backend"

    def _build(self, module: nn.Module, graph_spec: GraphSpec, samples: SampleStore, cache_dir: Path) -> Self:
        """Build the model with the given arguments."""
        return self

    def _activate(self):
        """Activate the backend."""
        print("Activating backend")  # noqa: T201

    def infer(self, *args, **kwargs):
        """Run inference with the given arguments."""
        print("Running inference")  # noqa: T201

    def _deactivate(self):
        """Deactivate the backend."""
        print("Deactivating backend")  # noqa: T201

    def _deploy(self):
        """Deploy the backend."""
        print("Deploying backend")  # noqa: T201

    def _infer(self, *args, **kwargs):
        """Run inference with the given arguments."""
        print("Running inference with args: ", args, "and kwargs: ", kwargs)  # noqa: T201

    def to_dict(self):
        """Returns the state_dict of the backend."""
        return {}

    @classmethod
    def from_dict(cls, module: torch.nn.Module | None, state_dict: dict):
        """Creates a backend from a module and state_dict."""
        return cls()
