# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""AITune wrapper module."""

from collections import OrderedDict
from collections.abc import Callable
from contextlib import ExitStack
from enum import Enum
from logging import getLogger
from pathlib import Path
from typing import Any, cast

import torch
import wrapt

from aitune.records import DeploymentArtifact
from aitune.torch.backend.backend import Backend
from aitune.torch.config import config as global_config
from aitune.torch.distributed import coordinator, distributed_cache_dir, resolve_tuning_device
from aitune.torch.dynamic_shapes import DynamicShapes, validate_dynamic_shape_definitions
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.passthrough_module import PassthroughModule
from aitune.torch.module.recording_module import RecordingModule
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module_registry import MODULE_REGISTRY
from aitune.torch.tune_data.reporting import report_graph_tune, report_module_tune
from aitune.torch.tune_strategy.resolver import (
    StrategyOption,
    materialize_strategy,
    requires_native_weights,
    resolve_strategy,
)
from aitune.torch.tune_strategy.tune_strategy import (
    DummyTuneStrategy,
    TuneStrategy,
)
from aitune.torch.utils.device import get_module_device
from aitune.torch.utils.memory import gc_collect
from aitune.torch.utils.module import (
    count_parameters,
    is_kept_on_device,
    keep_on_device,
    offload_after_tuning,
    release_kept_on_device,
)

logger = getLogger(__name__)


class ModuleState(Enum):
    """Possible states of the Module class."""

    INIT = "init"
    PASSTHROUGH = "passthrough"
    RECORDING = "recording"
    TUNED = "tuned"


StrategyList = list[StrategyOption]
StrategyMap = dict[SampleMetadata, StrategyOption]


class Module(wrapt.CallableObjectProxy):
    """AITune module wrapper.

    This class wraps a torch module and provides tuning functionality.
    The module can be in 3 different states:
    - `passthrough`: the module is not tuned, and will behave identically to the original module.
    - `recording`: the module records samples and detects multi-graphs, this is a necessary step before tuning.
    - `tuned`: the module is tuned and uses underlying tuned module.

    You can go from passthrough and recording with `enablePassthrough` and `enableRecording` methods.

    You can go from tuned to passthrough/recording only if the force flag is True - then the module will be reset.

    This wrapper can be used in place of a torch module, and will behave identically to the original module.

    Example:
        >>> model = torch.nn.Linear(10, 10)
        >>> model = Module(model, "name")
    """

    TYPE_KEY = "type"
    NAME_KEY = "name"
    KEPT_ON_DEVICE_KEY = "kept_on_device"
    DYNAMIC_SHAPES_KEY = "dynamic_shapes"
    TUNED_MODULE_KEY = "tuned_module"

    def __init__(
        self,
        module: torch.nn.Module,
        name: str | None = None,
        strategy: StrategyOption | None = None,
        strategies: StrategyList | StrategyMap | None = None,
        dynamic_shapes: DynamicShapes | None = None,
    ):
        """Initializes module.

        Args:
            module: torch module to wrap.
            name: module name which differences from other tuned modules.
            strategy: optional strategy, which will be used for all encountered graphs
            strategies: list or dict of strategies, each for a graph
            dynamic_shapes: Optional input shape definitions keyed by forward parameter paths. Dimensions
                are fixed integers, `DynamicDim`, or `BatchDim` instances. Dynamic dimensions with the same name are
                shared, even when they are separate objects.
        """
        if dynamic_shapes is not None:
            validate_dynamic_shape_definitions(dynamic_shapes)
            # Keep module configuration isolated from mutations to the caller's dictionary.
            dynamic_shapes = dict(dynamic_shapes)

        super().__init__(module)
        self._self_name = sanitize_model_name(name) or get_object_name(module)
        self._self_orig_forward = module.forward
        self._current_forward_pre_hooks = module._forward_pre_hooks
        self._current_forward_hooks = module._forward_hooks
        self._self_proxy_forward: Callable = wrapt.decorator(self._forward)(module.forward)
        module.forward = self._self_proxy_forward
        self._setup_strategies(strategy, strategies)

        self._self_device = get_module_device(module) or torch.device("cpu")
        self._self_state = ModuleState.INIT
        self._self_wrapper = None
        self._self_prev_recording = None
        self._self_dynamic_shapes = dynamic_shapes

        MODULE_REGISTRY.register(self._self_name, self)

    def __getitem__(self, key: Any) -> Any:
        """Delegate __getitem__ calls to the wrapped module.

        This allows the proxy to handle indexing operations on the wrapped module,
        which is particularly useful for Sequential modules and other indexable modules.

        Args:
            key: The index or key to use for accessing the wrapped module.

        Returns:
            The result of accessing the wrapped module with the given key.
        """
        return self.__wrapped__[key]

    @property
    def name(self) -> str:
        """Get the name of the module."""
        return self._self_name

    @property
    def cache_dir(self) -> Path:
        """Get the module cache directory."""
        return self._module_cache_dir()

    @property
    def device(self) -> torch.device | None:
        """Get the device of the module.

        Returns:
            The device the module is using, or None if the module is not tuned and has no parameters.
        """
        # Note: collect device from tuned module (_wrapper) to indicate correct device when loading HF pipeline.
        if self._self_state == ModuleState.TUNED:
            return self._self_wrapper.device

        # When module is not tuned, return the device of the original module (__wrapped__)
        return get_module_device(self.__wrapped__)

    @property
    def graph_specs(self) -> list[GraphSpec]:
        """Multi-graphs of the module."""
        if self._self_state == ModuleState.RECORDING:
            wrapper = cast(RecordingModule, self._self_wrapper)
            return wrapper.graph_specs
        if self._self_state == ModuleState.PASSTHROUGH and self._self_prev_recording:
            return self._self_prev_recording.graph_specs
        if self._self_state == ModuleState.TUNED and self._self_prev_recording:
            return self._self_prev_recording.graph_specs
        raise ValueError("Module has not recorded any samples. Cannot collect graph specs.")

    @property
    def state(self) -> ModuleState:
        """Get the state of the module."""
        return self._self_state

    @property
    def module(self):
        """Get the backends of the module."""
        return self._self_wrapper

    def enable_passthrough(self, force: bool = False):
        """Enables passthrough mode.

        Args:
            force: if True, force the module to be in the passthrough mode.
        """
        if self._self_state == ModuleState.TUNED:
            if force:
                self._reset()
                self.enable_passthrough()
            else:
                raise RuntimeError("Module is already tuned. Use force=True to reset tuned module.")
        elif self._self_state == ModuleState.RECORDING:
            self._self_prev_recording = self._self_wrapper

        self._deactivate_wrapper()
        self._self_state = ModuleState.PASSTHROUGH
        self._self_wrapper = PassthroughModule(
            self.__wrapped__,
            self._self_device,
        )

    def enable_recording(self, force: bool = False):
        """Enables recording mode.

        Args:
            force: if True, force the module to be in the recording mode.
        """
        if self._self_state == ModuleState.TUNED:
            if force:
                self._reset()
                self.enable_recording()
            else:
                raise RuntimeError("Module is already tuned. Use force=True to reset tuned module.")
        elif self._self_state in [ModuleState.PASSTHROUGH, ModuleState.INIT]:
            self._deactivate_wrapper()
            self._self_state = ModuleState.RECORDING
            if self._self_prev_recording is None:
                self._self_wrapper = RecordingModule(
                    self.__wrapped__,
                    self._self_name,
                    dynamic_shapes=self._self_dynamic_shapes,
                    cache_dir_resolver=self._module_cache_dir,
                    record_calibration_samples=self._calibrates(),
                )
            else:
                # continue with previous recording
                self._self_wrapper = self._self_prev_recording
                self._self_prev_recording = None

    def activate(self):
        """Activates the module backends."""
        if self._self_state == ModuleState.TUNED:
            self._activate_wrapper(cast(TunedModule, self._self_wrapper))
        elif self._self_state == ModuleState.PASSTHROUGH:
            return
        else:
            raise RuntimeError("Module is not tuned. Cannot activate backends.")

    def deactivate(self):
        """Deactivates the module backends."""
        if self._self_state == ModuleState.TUNED:
            wrapper = cast(TunedModule, self._self_wrapper)
            wrapper.deactivate()

    def artifact(self) -> DeploymentArtifact:
        """Return the artifact produced by this tuned module.

        Returns:
            The module's deployable artifact.

        Raises:
            RuntimeError: If the module has not been tuned or cannot map to one artifact.
        """
        if self._self_state != ModuleState.TUNED:
            raise RuntimeError(f"Module {self._self_name!r} is not tuned; a deployable artifact is not available")
        wrapper = cast(TunedModule, self._self_wrapper)
        return wrapper.artifact()

    @staticmethod
    def is_state_dict_valid(state_dict: dict):
        """Check if the state dictionary has a wrapper module."""
        return state_dict and Module.__name__ in state_dict[Module.TYPE_KEY]

    @staticmethod
    def from_dict(module: torch.nn.Module, state_dict: dict, device: torch.device | None = None):
        """Create a wrapper module from a state dictionary."""
        if not Module.is_state_dict_valid(state_dict):
            raise ValueError(f"Invalid dictionary format for {Module.__class__.__name__}")

        self = Module(
            module,
            state_dict[Module.NAME_KEY],
            dynamic_shapes=state_dict[Module.DYNAMIC_SHAPES_KEY],
        )
        if Module.KEPT_ON_DEVICE_KEY in state_dict:
            release_kept_on_device(module)
        kept = state_dict.get(Module.KEPT_ON_DEVICE_KEY, [])
        if kept:
            named = dict(module.named_parameters(remove_duplicate=False)) | dict(
                module.named_buffers(remove_duplicate=False)
            )
            missing = [n for n in kept if n not in named]
            if missing:
                logger.warning("Skipping kept-on-device names missing from the module: %s", missing)
            keep_on_device((named[n] for n in kept if n in named), owner=module)
        self._self_state = ModuleState.TUNED
        self._self_wrapper = TunedModule.from_dict(module, state_dict[Module.TUNED_MODULE_KEY])
        self._deploy_wrapper(device)
        return self

    def to_dict(self, *args, destination=None, prefix="", keep_vars=False):
        """Convert the wrapper module to a state dictionary.

        The method follows torch.state_dict format so that it could be called recursively from torch.nn.Module.state_dict.
        The name of the function follows aitune convention of from/to dict. Special alias is created to match torch
        convention i.e. state_dict.
        """
        if self._self_state in (ModuleState.INIT, ModuleState.RECORDING):
            raise RuntimeError("Module is not tuned. Cannot save state_dict.")
        if self._self_state == ModuleState.PASSTHROUGH:
            return self.__wrapped__.state_dict(*args, destination=destination, prefix=prefix, keep_vars=keep_vars)

        destination = OrderedDict() if destination is None else destination

        kept = sorted(
            name
            for name, t in (
                *self.__wrapped__.named_parameters(remove_duplicate=False),
                *self.__wrapped__.named_buffers(remove_duplicate=False),
            )
            if is_kept_on_device(t, owner=self.__wrapped__)
        )
        destination[prefix] = {
            self.TYPE_KEY: Module.__name__,  # self.__class__ returns wrapped class, use direct class object instead
            self.NAME_KEY: self._self_name,
            self.DYNAMIC_SHAPES_KEY: self._self_dynamic_shapes,
            self.TUNED_MODULE_KEY: self._self_wrapper.to_dict(),
            self.KEPT_ON_DEVICE_KEY: kept,
        }
        return destination

    state_dict = to_dict  # alias required by torch module.state_dict recursive call

    def tune(
        self,
        device: str | torch.device | None = None,
        strategy: StrategyOption | None = None,
        dry_run: bool = False,
    ):
        """Tunes the module.

        Args:
            device: the device to use for tuning
            strategy: the tuning strategy to use
            dry_run: if True, only dry run the tuning

        Note:
            if module has already defined strategy/strategies those will take precedence over the provided one.
        """
        with ExitStack() as stack:
            with coordinator.raise_if_any_rank_fails("Validating module tuning inputs"):
                if self._self_state == ModuleState.TUNED:
                    raise ValueError(f"Module: '{self._self_name}' has already been tuned. Reset it to do it again.")
                if self._self_state in (ModuleState.INIT, ModuleState.PASSTHROUGH):
                    raise ValueError(f"Module: '{self._self_name}' has not recorded any samples. Cannot tune it.")

                stack.enter_context(
                    report_module_tune(
                        module_name=self._self_name,
                        num_parameters=count_parameters(self.__wrapped__),
                    )
                )
                device = resolve_tuning_device(device, self.__wrapped__)
                recording = cast(RecordingModule, self._self_wrapper)
                recording.validate_dynamic_shape_paths_recorded()
                graph_specs = recording.graph_specs
            backends: OrderedDict[SampleMetadata, Backend] = OrderedDict()
            strategies = self._get_strategies_for_graph_specs(strategy, graph_specs, dry_run, device=device)

            for index, (strategy, graph_spec) in enumerate(zip(strategies, graph_specs, strict=True), start=1):
                with coordinator.raise_if_any_rank_fails(f"Tuning graph {index}"), ExitStack() as graph_stack:
                    # No rank may enter the strategy's collectives if a peer failed local setup.
                    with coordinator.raise_if_any_rank_fails(f"Preparing graph {index}"):
                        cache_dir = self._create_graph_cache_dir(graph_spec)
                        samples = recording.samples_for_graph_spec(graph_spec)
                        graph_stack.callback(samples.evict_page_cache)
                        strategy._configure_for_module(self.__wrapped__)
                        graph_result = (
                            {} if dry_run else graph_stack.enter_context(report_graph_tune(graph_spec, strategy))
                        )
                    if dry_run:
                        strategy.tune_dry_run(self.__wrapped__, self._self_name, graph_spec, samples, device, cache_dir)
                        continue

                    try:
                        self._restore_original_forward()
                        backend = strategy.tune(
                            self.__wrapped__, self._self_name, graph_spec, samples, device, cache_dir
                        )
                        self._handle_backend_added_hooks()
                        backends[graph_spec.input_spec] = backend
                        graph_result["selected_backend"] = backend.describe()
                    finally:
                        self._proxy_forward()
                        graph_result["strategy_results"] = strategy.backend_results
                    if index < len(graph_specs):
                        backend.deactivate()

            if not dry_run:
                tuned = TunedModule(
                    backends,
                    module_name=self._self_name,
                    forward_signature=recording.forward_signature,
                )
                # Keep the original weights available for fallback until all runners fit together.
                if len(backends) > 1:
                    self._activate_wrapper(tuned)
                self._self_prev_recording = recording
                self._self_wrapper = tuned
                self._self_state = ModuleState.TUNED
                offload_after_tuning(self.__wrapped__, backends.values(), device=global_config.device_after_tuning)

    def _create_graph_cache_dir(self, graph_spec: GraphSpec) -> Path:
        """Create a cache directory for the graph."""
        cache_dir = self.cache_dir / graph_spec.name
        cache_dir.mkdir(parents=True, exist_ok=True)
        return cache_dir

    def _module_cache_dir(self) -> Path:
        """Return the cache directory identified by the configured module name."""
        return distributed_cache_dir(global_config.cache_dir) / self._self_name

    def _activate_wrapper(self, wrapper: TunedModule) -> None:
        try:
            # revert original forward for activation which may result in jit compilation
            self._restore_original_forward()
            wrapper.activate()
        finally:
            self._proxy_forward()

    def _deactivate_wrapper(self):
        if self._self_wrapper is not None:
            if self._self_state == ModuleState.TUNED:
                wrapper = cast(TunedModule, self._self_wrapper)
                wrapper.deactivate()
            self._self_wrapper = None
            gc_collect()

    def _deploy_wrapper(self, device: torch.device | None):
        try:
            # revert original forward for deployment which may result in jit compilation
            self._restore_original_forward()
            wrapper = cast(TunedModule, self._self_wrapper)
            with coordinator.raise_if_any_rank_fails(f"Deploying module {self._self_name}"):
                wrapper.deploy(device=device)
        finally:
            self._proxy_forward()

    def _forward(self, wrapped, instance, args, kwargs) -> Any:
        """Calls one of the wrappers depending on the module state.

        Before calling a particular wrapper, the forward method is restored so that we
        avoid infinite recursion. After the implementation handles the call forward is
        restored back to point to this _forward to intercept subsequent calls.

        Args:
            wrapped: The wrapped module.
            instance: The instance of the module.
            args: The arguments to pass to the module.
            kwargs: The keyword arguments to pass to the module.

        Returns:
            The result of the call.

        Note:
            Method signature contains wrapped, instance - this is required by wrapt.decorator.
        """
        if self._self_state == ModuleState.INIT:
            self.enable_recording()
        try:
            self._restore_original_forward()
            result = self._self_wrapper(*args, **kwargs)
        finally:
            self._proxy_forward()

        return result

    def set_proxy_forward(self, forward: Callable) -> None:
        """Install ``forward`` as the wrapped module's ``forward``; the wrapper reinstalls it after every call.

        Args:
            forward: The forward to proxy calls through between calls to the wrapper.
        """
        self._self_proxy_forward = forward
        self.__wrapped__.forward = forward

    def _proxy_forward(self):
        """Proxy the forward calls.

        We need to re-enable hooks, so that they will be called before and after proxied forward.
        """
        self.__wrapped__._forward_pre_hooks = self._current_forward_pre_hooks
        self.__wrapped__.forward = self._self_proxy_forward
        self.__wrapped__._forward_hooks = self._current_forward_hooks

    def _restore_original_forward(self):
        """Restore the original forward and hooks.

        We need to disable hooks, otherwise they will be called twice.
        """
        self._current_forward_pre_hooks = OrderedDict(self.__wrapped__._forward_pre_hooks)
        self._current_forward_hooks = OrderedDict(self.__wrapped__._forward_hooks)
        self.__wrapped__._forward_pre_hooks = OrderedDict()
        self.__wrapped__.forward = self._self_orig_forward
        self.__wrapped__._forward_hooks = OrderedDict()

    def _handle_backend_added_hooks(self):
        """Handle new hooks if added by a backend.

        Before tuning hooks are cleared (empty OrderedDict). If there are new hooks added by a backend,
        they should be added to the existing ones but before the original hooks so that application layer hooks
        (like HF post processing hooks) are called after the backend hooks.
        """
        if self.__wrapped__._forward_pre_hooks:
            self._current_forward_pre_hooks = self.__wrapped__._forward_pre_hooks | self._current_forward_pre_hooks
        if self.__wrapped__._forward_hooks:
            self._current_forward_hooks = self.__wrapped__._forward_hooks | self._current_forward_hooks

    def _reset(self):
        """Resets the module to initial state."""
        self._deactivate_wrapper()
        self._self_prev_recording = None
        self._self_state = ModuleState.INIT

    def _setup_strategies(
        self,
        strategy: StrategyOption | None,
        strategies: StrategyList | StrategyMap | None,
    ):
        """Sets up strategy or strategy_map or strategy_list depending on input args."""
        if strategy is None and strategies is None:
            strategy = resolve_strategy()

        if strategy is not None and strategies is not None:
            raise ValueError("Only one of strategy or strategies should be provided")
        self._self_strategy = strategy
        if strategies is None:
            self._self_strategy_map = self._self_strategy_list = None
        elif isinstance(strategies, list):
            self._self_strategy_list = strategies
            self._self_strategy_map = None
        elif isinstance(strategies, dict):
            self._self_strategy_map = strategies
            self._self_strategy_list = None
        else:
            raise ValueError("strategies should be a list or a dict")

    def _calibrates(self) -> bool:
        """Return whether any configured tune strategy calibrates."""
        if self._self_strategy is not None:
            strategies = [self._self_strategy]
        elif self._self_strategy_list is not None:
            strategies = self._self_strategy_list
        elif self._self_strategy_map is not None:
            strategies = list(self._self_strategy_map.values())
        else:
            return False

        return any(strategy.calibrates() for strategy in strategies if isinstance(strategy, TuneStrategy))

    def _get_strategies_for_graph_specs(
        self,
        strategy: StrategyOption | None,
        graph_specs: list[GraphSpec],
        dry_run: bool,
        *,
        device: torch.device | None = None,
    ) -> list[TuneStrategy]:
        """Returns strategies for given graph specs.

        Module level strategies (list/dict) take precedence over provided strategy.
        The function checks if there is sufficient strategies (list/dict).
        """
        with coordinator.raise_if_any_rank_fails("Validating graph strategies"):
            options = self._get_strategy_options(strategy, graph_specs, dry_run)

        native_weights_only = requires_native_weights(
            self.__wrapped__, options, len(graph_specs), device, synchronize=True
        )
        with coordinator.raise_if_any_rank_fails("Resolving graph strategies"):
            strategies = [
                materialize_strategy(option, self.__wrapped__, native_weights_only=native_weights_only)
                for option in options
            ]
        return strategies

    def _get_strategy_options(
        self, strategy: StrategyOption | None, graph_specs: list[GraphSpec], dry_run: bool
    ) -> StrategyList:
        """Validate local overrides before any rank enters the weight capacity check."""
        if strategy is not None:
            options: StrategyList = [strategy] * len(graph_specs)
        elif self._self_strategy_list:
            if len(self._self_strategy_list) < len(graph_specs):
                graph_specs_description = "\n\n".join(
                    f"Graph spec {index}:\n{graph_spec}" for index, graph_spec in enumerate(graph_specs)
                )
                raise RuntimeError(
                    "Not enough strategies for multi-graph. "
                    f"Expected at least {len(graph_specs)}, got {len(self._self_strategy_list)}.\n"
                    f"Captured graph specs:\n{graph_specs_description}"
                )
            # Strategies beyond the recorded graphs have no graph to tune.
            options = self._self_strategy_list[: len(graph_specs)]
        elif self._self_strategy_map:
            errors = []
            for graph_spec in graph_specs:
                if graph_spec.input_spec not in self._self_strategy_map:
                    errors.append(f"missing strategy for graph:{graph_spec.input_spec}")
            if errors:
                raise RuntimeError("The are following errors:\n" + "\n- ".join(errors))
            # Follow graph order, not dict order, and ignore keys for graphs that were not recorded.
            options = [self._self_strategy_map[graph_spec.input_spec] for graph_spec in graph_specs]
        elif self._self_strategy is not None:
            options = [self._self_strategy] * len(graph_specs)
        elif dry_run:
            return [DummyTuneStrategy()] * len(graph_specs)
        else:
            raise RuntimeError("No strategy provided. Cannot tune module.")

        return options


def get_object_name(obj: Any) -> str:
    """Get the name of an object from its module and class."""
    return f"{obj.__class__.__module__}.{obj.__class__.__qualname__}"


def sanitize_model_name(model_name: str | None) -> str | None:
    """Sanitize model name to be used as a module name."""
    return model_name.replace("/", "_") if model_name else None
