# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Torch checkpoint module."""

from collections import OrderedDict
from logging import getLogger
from pathlib import Path
from typing import Any, TypeVar, cast

import torch
from torch.nn import Module as TorchModule

from aitune.torch.checkpoint.checkpoint import Checkpoint
from aitune.torch.checkpoint.storage import Storage
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module.wrapper_module import Module as WrapperModule
from aitune.torch.module.wrapper_module import ModuleState
from aitune.torch.utils.device import get_device
from aitune.torch.utils.module import load_state_dict, non_persistent_buffers, state_dict_with_buffers

logger = getLogger(__name__)

T = TypeVar("T")
M = TypeVar("M", bound=TorchModule | WrapperModule)


class TorchCheckpoint(Checkpoint):
    """Class for storing tuned module using torch module's state serialization.

    It uses torch `state_dict` and `load_state_dict` to save and load the module state.
    """

    def __init__(self, storage: Storage):
        """Initialize the TorchCheckpoint.

        Args:
            storage: The storage to use for saving and loading the state dictionary.
        """
        self._storage = storage

    def save(
        self,
        module_or_pipeline: TorchModule | Any,
        path: str | Path,
    ) -> None:
        """Save the module or pipeline state to the specified path.

        This method handles both individual torch modules and pipelines containing modules.
        For individual modules, it directly uses the module's state_dict() method.
        For pipelines, it extracts state dictionaries from tuned modules and weights in plain modules.

        The pipeline is expected to be an object with module attributes. Plain-module weights are included so
        pipelines constructed on the meta device can be fully loaded.

        If no tuned modules are found in the pipeline, a ValueError is raised.

        Args:
            module_or_pipeline: The module or pipeline to save. This can be either a torch.nn.Module
                or a pipeline object with module attributes.
            path: The path where the module state should be saved.
        """
        if isinstance(module_or_pipeline, TorchModule):
            state_dict = TorchCheckpoint.state_dict_from_module(module_or_pipeline)
            module_states = {"": state_dict}
        else:
            state_dict = TorchCheckpoint.state_dict_from_pipeline(module_or_pipeline)
            module_states = state_dict
        self._storage.save(path, state_dict)
        for module_path, module_state in module_states.items():
            for prefix, stored_object in module_state.items():
                if not isinstance(stored_object, dict) or WrapperModule.TUNED_MODULE_KEY not in stored_object:
                    continue
                stored_path = ".".join(part for part in (module_path, prefix.rstrip(".")) if part)
                stored_path = stored_path or stored_object[WrapperModule.NAME_KEY]
                logger.info("📦 Saved module %s:", stored_path)
                tuned_state = stored_object[WrapperModule.TUNED_MODULE_KEY]
                for graph_index, (_, backend_state) in enumerate(tuned_state[TunedModule.BACKENDS_KEY]):
                    logger.info("  ✅ graph %s stored with %s", graph_index, backend_state[TunedModule.TYPE_KEY])

    def load(
        self,
        module_or_pipeline: T,
        path: str | Path,
        device_map: dict[str, str | torch.device] | None = None,
    ) -> T | WrapperModule:
        """Load a module or pipeline from a saved state dictionary.

        This method handles both individual torch modules and pipelines containing modules.
        For individual modules, it uses the module's load_state_dict() method and handles
        any tuned modules appropriately.

        For pipelines, it loads state dictionaries into the corresponding modules in the pipeline.
        The pipeline is expected to be an object with attributes that are torch modules or
        tuned modules (WrapperModule instances).

        Args:
            module_or_pipeline: The module or pipeline to load the state into. This can be
                either a torch.nn.Module or a pipeline object with module attributes.
            path: The path from where the module state should be loaded.
            device_map: The device map to load module to.

        Returns:
            The loaded module, which may be either the original module type or a wrapped module
            if the saved state contains tuning information.

        Raises:
            ValueError: If a module in the state_dict is not found in the pipeline, including keys that point to an
                attribute that is not a torch.nn.Module or WrapperModule.

        """
        # Convert device_map to torch.device
        devices = {k: get_device(v) for k, v in (device_map or {}).items()}

        state_dict = self._storage.load(path)
        loaded: T | WrapperModule
        if isinstance(module_or_pipeline, TorchModule):
            loaded = TorchCheckpoint.load_state_dict_for_module(module_or_pipeline, state_dict, devices)
        else:
            loaded = TorchCheckpoint.load_state_dict_for_pipeline(module_or_pipeline, state_dict, devices)

        if devices:
            raise ValueError(f"Some modules in the device_map were not found: {list(devices.keys())}")

        return loaded

    @staticmethod
    def _walk_modules(
        module: torch.nn.Module | WrapperModule, root_path: str = ""
    ) -> dict[str, torch.nn.Module | WrapperModule]:
        modules: dict[str, torch.nn.Module | WrapperModule] = {}

        def add_module(path: str, child: torch.nn.Module | WrapperModule) -> None:
            modules[path] = child
            if isinstance(child, WrapperModule):
                return
            for child_name, nested in child._modules.items():
                if nested is not None:
                    add_module(f"{path}.{child_name}" if path else child_name, nested)

        add_module(root_path, module)
        return modules

    @staticmethod
    def get_pipeline_modules(pipeline: Any) -> dict[str, torch.nn.Module | WrapperModule]:
        """Get the modules from the pipeline.

        Args:
            pipeline: The pipeline object to extract modules from.

        Returns:
            dict: A dictionary mapping dotted module paths to modules. The walk does not descend into
                WrapperModule instances.
        """
        modules: dict[str, torch.nn.Module | WrapperModule] = {}
        for name, attr in vars(pipeline).items():
            if isinstance(attr, (torch.nn.Module, WrapperModule)):
                modules.update(TorchCheckpoint._walk_modules(attr, name))

        return modules

    @staticmethod
    def state_dict_from_module(module: TorchModule | WrapperModule) -> dict[str, Any]:
        """`module.state_dict()` plus non-persistent buffers outside tuned wrappers, so a module built on meta can be fully loaded."""
        if isinstance(module, WrapperModule) and module.state == ModuleState.PASSTHROUGH:
            return state_dict_with_buffers(module.__wrapped__)

        state_dict: dict[str, Any] = module.state_dict()
        for path, child in TorchCheckpoint._walk_modules(module).items():
            prefix = f"{path}." if path else ""
            if isinstance(child, WrapperModule):
                if child.state == ModuleState.PASSTHROUGH:
                    for nested_path, nested in child.__wrapped__.named_modules():
                        nested_prefix = f"{prefix}{nested_path}." if nested_path else prefix
                        state_dict.update(non_persistent_buffers(nested, nested_prefix))
                continue
            state_dict.update(non_persistent_buffers(child, prefix))
        return state_dict

    @staticmethod
    def state_dict_from_pipeline(pipeline: Any) -> dict[str, Any]:
        """Extract tuned-module state and nonempty plain-module weights from a pipeline.

        Args:
            pipeline: The pipeline to extract the state_dict from.

        Returns:
            dict: The state_dict from the pipeline.
        """
        state_dict = OrderedDict()
        pipeline_modules = TorchCheckpoint.get_pipeline_modules(pipeline)
        saved_module_ids = set()

        for name, module in pipeline_modules.items():
            if isinstance(module, WrapperModule) and id(module) not in saved_module_ids:
                state_dict[name] = TorchCheckpoint.state_dict_from_module(module)
                saved_module_ids.add(id(module))
        if not state_dict:
            raise ValueError("No tuned modules found in the pipeline")

        # Meta-device pipelines need weights beyond the tuned wrappers.
        for name, module in vars(pipeline).items():
            if (
                not isinstance(module, TorchModule)
                or isinstance(module, WrapperModule)
                or id(module) in saved_module_ids
            ):
                continue

            weights = OrderedDict()
            for path, child in pipeline_modules.items():
                if (path == name or path.startswith(f"{name}.")) and not isinstance(child, WrapperModule):
                    relative_path = path[len(name) :].lstrip(".")
                    prefix = f"{relative_path}." if relative_path else ""
                    child._save_to_state_dict(weights, prefix, keep_vars=False)
                    weights.update(non_persistent_buffers(child, prefix))
            if weights:
                state_dict[name] = weights
                saved_module_ids.add(id(module))
        return state_dict

    @staticmethod
    def load_state_dict_for_module(
        module: M,
        state_dict: dict,
        device_map: dict[str, torch.device],
        module_name: str = "",
    ) -> M | WrapperModule:
        """Load a state dictionary into a module.

        This method loads a state dictionary into a module, replacing regular torch modules
        with tuned modules where applicable. It handles both top-level modules and nested
        child modules.

        The methods has two phases:
        1. Traverse the module hierarchy and identify which parts of the state dictionary
        correspond to tuned modules. When a match is found, it replaces the original module
        with a wrapper module initialized from the state dictionary. Corresponding keys are
        removed from the state_dict. The tuned module is compiled is necessary (JIT type).
        2. Handle original torch modules not tuned with `load_state_dict(state_dict, strict=False)`,
        strict=False because wrapped module keys were removed and those modules have been already loaded.

        Args:
            module (torch.nn.Module): The module to load the state dictionary into.
                This can be a regular torch module or a module that contains tuned submodules.
            state_dict (dict): The state dictionary containing the tuned module states.
                The dictionary should have keys that correspond to the module structure,
                with tuned module states stored in a format recognized by WrapperModule.
            device_map (dict): The device map to load module to.
            module_name (str): The name of the module for device map matching.

        Returns:
            torch.nn.Module: The module with tuned components loaded from the state dictionary.
                If the top-level module was tuned, returns the new wrapper module.
                Otherwise, returns the original module with tuned submodules replaced.

        Note:
            This method modifies the module in-place by replacing submodules with their
            tuned versions. Original torch modules that were not tuned are preserved.
        """
        top_module = None
        checkpoint_module_path = module_name

        def replace_tuned_module(
            module: TorchModule,
            local_state_dict: dict,
            device_map: dict[str, torch.device],
            parent_module: TorchModule | None = None,
            prefix: str = "",
            module_name: str = "",
        ) -> None:
            """Traverses the module and replaces torch modules with tuned modules.

            Original torch modules which were not tuned are handled later.

            Args:
                module: The module to traverse.
                local_state_dict: The state dictionary to traverse.
                device_map: The device map to load modules to.
                parent_module: The parent module.
                prefix: The prefix of the module.
                module_name: The name of the module.
            """
            stored_object = local_state_dict.get(prefix, {})
            if WrapperModule.is_state_dict_valid(stored_object):
                # This is a tuned module, replace with wrapper module
                device = device_map.pop(module_name, None)

                module_path = ".".join(part for part in (checkpoint_module_path, prefix.rstrip(".")) if part)
                module_path = module_path or stored_object[WrapperModule.NAME_KEY]
                logger.info("📦 Loading module %s:", module_path)
                wrapper_module = WrapperModule.from_dict(module, stored_object, device)
                if parent_module is None:
                    # We replace top module
                    nonlocal top_module
                    top_module = wrapper_module
                else:
                    # We replace a child module with wrapper module
                    setattr(parent_module, module_name, wrapper_module)
                # from_dict() installs a TunedModule before returning the restored wrapper.
                tuned_module = cast(TunedModule, wrapper_module.module)
                for graph_index, backend in enumerate(tuned_module.backends.values()):
                    logger.info("  ✅ graph %s restored with %s", graph_index, backend.name)
                # Remove state_dict key - we already handled it
                del local_state_dict[prefix]
            else:
                # This is an original torch module
                for child_name, child_module in module.named_children():
                    if child_module is not None:
                        child_prefix = prefix + child_name + "."
                        child_state_dict = {k: v for k, v in local_state_dict.items() if k.startswith(child_prefix)}
                        replace_tuned_module(
                            module=child_module,
                            local_state_dict=child_state_dict,
                            parent_module=module,
                            prefix=child_prefix,
                            module_name=child_name,
                            device_map=device_map,
                        )

        replace_tuned_module(
            module=module,
            local_state_dict=state_dict,
            device_map=device_map,
            module_name=module_name,
        )

        # Handle original torch modules not tuned, strict=False because wrapped module keys removed
        final_module = module if top_module is None else top_module
        load_state_dict(cast(TorchModule, final_module), state_dict)
        return final_module

    @staticmethod
    def load_state_dict_for_pipeline(pipeline: T, state_dict: dict, device_map: dict[str, torch.device]) -> T:
        """Load a state dictionary into a pipeline.

        This method loads the state dictionary into the pipeline by matching module names
        in the state dictionary with attributes in the pipeline. Each matched module is
        replaced with the tuned module.

        Args:
            pipeline: The pipeline to load the state dictionary into.
            state_dict: The state dictionary containing the module states.
            device_map: The device map to load module to.

        Returns:
            The pipeline with loaded modules.

        Raises:
            ValueError: If a module in the state_dict is not found in the pipeline, including keys that point to an
                attribute that is not a torch.nn.Module or WrapperModule.
        """
        modules = TorchCheckpoint.get_pipeline_modules(pipeline)
        matched_modules = set()
        restored_modules = {}
        for name, module_state_dict in state_dict.items():
            module = modules.get(name)
            if module is None:
                # reported below as not found
                continue
            matched_modules.add(name)
            if id(module) in restored_modules:
                # Checkpoints can store one key for each alias of a module. Restore the module only once.
                device_map.pop(name, None)
                continue
            restored_modules[id(module)] = TorchCheckpoint.load_state_dict_for_module(
                module, module_state_dict, device_map, name
            )

        # Replace the module on all its paths, so that aliases stay the same object.
        for path, module in modules.items():
            if id(module) in restored_modules:
                owner_path, _, attribute = path.rpartition(".")
                owner = modules[owner_path] if owner_path else pipeline
                setattr(owner, attribute, restored_modules[id(module)])

        unmatched_keys = set(state_dict.keys()).difference(matched_modules)
        if unmatched_keys:
            raise ValueError(f"Some modules in the state_dict were not found in the pipeline: {unmatched_keys}")

        return pipeline
