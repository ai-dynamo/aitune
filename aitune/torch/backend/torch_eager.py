# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Torch eager backend."""

from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self, cast

import torch
import torch.nn as nn

from aitune.torch.backend.backend import Backend, BackendConfig, BackendState, BuildMode, ExecutionMode
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import Locator
from aitune.torch.module.sample_store import Sample, SampleStore
from aitune.torch.utils.module import move_module_to_device


@dataclass
class TorchEagerBackendConfig(BackendConfig):
    """Configuration for torch eager backend.

    Args:
        autocast_enabled (bool): If True, enable autocast.
        autocast_dtype (torch.dtype): The dtype to use for autocast.
    """

    autocast_enabled: bool = False
    autocast_dtype: torch.dtype | None = None


class TorchEagerBackend(Backend[TorchEagerBackendConfig]):
    """Backend that runs the model in eager mode with/without autocast.

    Note: inference is done with torch.no_grad() context. The torch.inference_mode() context must not be used
    as it would require outputs from a model to be used with same inference mode - this would be confusing to a user
    and required code changes from the user.
    """

    _execution_modes = frozenset({ExecutionMode.SINGLE_GPU, ExecutionMode.MULTI_GPU})
    _build_mode = BuildMode.JUST_IN_TIME

    # State dictionary keys
    STATE_TYPE = "type"
    STATE_CONFIG = "config"
    STATE_ORIG_MODULE = "orig_module"
    STATE_DEVICE = "device"
    STATE_OUTPUT_DTYPE = "output_dtype"
    STATE_OUTPUT_CAST_LOCATORS = "output_cast_locators"

    def __init__(self, config: TorchEagerBackendConfig | None = None):
        """Initializes backend."""
        super().__init__(config or TorchEagerBackendConfig())
        self._orig_module = None
        self._graph_spec = None
        self._required_casting_dtype = None
        # Output locations whose dtype autocast changes; None when unknown (single tensor output,
        # or a checkpoint saved before locations were recorded).
        self._cast_locators: list[Locator] | None = None

    def key(self) -> str:
        """Returns the key of the backend."""
        return f"{self.__class__.__name__}_{self._config.key()}"

    def describe(self) -> str:
        """Returns the description of the backend."""
        return f"{self.__class__.__name__}({self._config.describe()})"

    def _get_required_casting_dtype(
        self, module: nn.Module, samples: Sequence[Sample]
    ) -> tuple[torch.dtype | None, list[Locator] | None]:
        """Get the required casting dtype of the module by running a sample inference with and without autocast.

        Tensors are compared at matching output locations, so structured outputs such as tuples and dicts are
        covered as well as a single tensor. If autocast changes the dtype of any output tensor and every changed
        tensor had the same dtype without autocast, return that dtype and, for a structured output, the locations
        of the changed tensors. Otherwise, return None and None.

        Args:
            module (nn.Module): The module to get the dtype from.
            samples: Recorded samples for the model.

        Returns:
            tuple[torch.dtype | None, list[Locator] | None]: The required casting dtype, None if no casting is
            required, and the output locations to cast, None for a single tensor output or no casting.
        """
        with torch.no_grad():
            with torch.autocast(
                device_type=self.device.type,
                dtype=self._config.autocast_dtype,
                enabled=True,
            ):
                args, kwargs = deepcopy(samples[0])
                autocast_result = self._orig_module(*args, **kwargs)

            autocast_tensors = dict(Locator.find_leaves(autocast_result, only_tensors=True, is_output=True))
            if not autocast_tensors:
                return None, None
            args, kwargs = deepcopy(samples[0])
            orig_result = self._orig_module(*args, **kwargs)

        changed_dtypes = set()
        changed_locators = []
        for locator, orig_tensor in Locator.find_leaves(orig_result, only_tensors=True, is_output=True):
            autocast_tensor = autocast_tensors.get(locator)
            if (
                isinstance(orig_tensor, torch.Tensor)
                and isinstance(autocast_tensor, torch.Tensor)
                and orig_tensor.dtype != autocast_tensor.dtype
            ):
                changed_dtypes.add(orig_tensor.dtype)
                changed_locators.append(locator)
        if len(changed_dtypes) != 1:
            return None, None
        return changed_dtypes.pop(), (None if isinstance(orig_result, torch.Tensor) else changed_locators)

    def _restore_output_dtype(self, output: Any) -> Any:
        """Cast autocast output tensors back to the dtype the module returns without autocast.

        A single tensor output is cast as a whole. In structured outputs, only the tensors at the locations
        autocast was found to change are cast, so integer and boolean outputs such as indices or masks, and
        tensors already in the autocast dtype without autocast, keep their dtype. A checkpoint saved without
        those locations falls back to casting the tensors in the autocast dtype.

        Args:
            output: The module output produced under autocast.

        Returns:
            The output with autocast tensors cast to the required dtype.
        """
        required_dtype = cast(torch.dtype, self._required_casting_dtype)
        if isinstance(output, torch.Tensor):
            return output.to(required_dtype)
        leaves = Locator.find_leaves(output, only_tensors=True, is_output=True)
        if self._cast_locators is not None:
            cast_locators = set(self._cast_locators)
            replacements = [
                (locator, tensor.to(required_dtype))
                for locator, tensor in leaves
                if locator in cast_locators and isinstance(tensor, torch.Tensor)
            ]
        else:
            autocast_dtype = self._config.autocast_dtype or torch.get_autocast_dtype(self.device.type)
            replacements = [
                (locator, tensor.to(required_dtype))
                for locator, tensor in leaves
                if isinstance(tensor, torch.Tensor) and tensor.dtype == autocast_dtype
            ]
        return Locator.set_values(output, replacements) if replacements else output

    def _build(self, module: nn.Module, graph_spec: GraphSpec, samples: SampleStore, cache_dir: Path) -> Self:
        """Builds the model."""
        move_module_to_device(module, self.device)

        self._orig_module = module
        self._graph_spec = graph_spec
        if self._config.autocast_enabled:
            self._required_casting_dtype, self._cast_locators = self._get_required_casting_dtype(module, samples)

        # must be activated before returning the backend
        self._activate()

        return self

    def _activate(self):
        """Activates runner."""
        move_module_to_device(self._orig_module, self.device)

        if self._config.autocast_enabled:
            self._infer = self._infer_with_autocast

    def _infer_with_autocast(self, *args: Any, **kwargs: Any) -> Any:
        """Runs inference with the given arguments.

        Args:
            *args: inference arguments
            **kwargs: inference keyword arguments

        Returns:
            Any: The result of the inference.
        """
        with torch.no_grad():
            with torch.autocast(
                device_type=self.device.type,
                dtype=self._config.autocast_dtype,
                enabled=True,
            ):
                res = self._orig_module(*args, **kwargs)
                if self._required_casting_dtype is not None:
                    # autocast changed the dtype of the output, converting back to the original dtype
                    return self._restore_output_dtype(res)
        return res

    def _infer(self, *args: Any, **kwargs: Any) -> Any:
        """Runs inference with the given arguments. Does not use autocast.

        It can be replaced at runtime by _infer_with_autocast.

        Args:
            *args: inference arguments
            **kwargs: inference keyword arguments

        Returns:
            Any: The result of the inference.
        """
        with torch.no_grad():
            return self._orig_module(*args, **kwargs)

    def _deactivate(self):
        """Deactivates runner."""

    def _deploy(self):
        """Deploys the backend."""
        move_module_to_device(self._orig_module, self.device)
        if self._config.autocast_enabled:
            self._infer = self._infer_with_autocast

    def to_dict(self):
        """Returns the state_dict of the backend."""
        if self._orig_module is None:
            raise RuntimeError("Backend has not been properly initialized. Please call build() first.")
        return {
            self.STATE_TYPE: self.__class__.__name__,
            self.STATE_CONFIG: self._config.to_dict(),
            self.STATE_ORIG_MODULE: self._orig_module.state_dict(),
            self.STATE_OUTPUT_DTYPE: self._required_casting_dtype,
            self.STATE_OUTPUT_CAST_LOCATORS: self._cast_locators,
            self.STATE_DEVICE: self.device,
        }

    @classmethod
    def from_dict(cls, module: torch.nn.Module | None, state_dict: dict):
        """Creates a backend from a state_dict."""
        if state_dict.get(cls.STATE_TYPE) != cls.__name__:
            raise ValueError(f"Invalid state_dict type: {state_dict.get(cls.STATE_TYPE)}")

        if module is None:
            raise ValueError("Module is required to create a backend from a state_dict.")

        config = TorchEagerBackendConfig.from_dict(state_dict[cls.STATE_CONFIG])

        backend = cls(config=config)
        backend._required_casting_dtype = state_dict[cls.STATE_OUTPUT_DTYPE]
        backend._cast_locators = state_dict.get(cls.STATE_OUTPUT_CAST_LOCATORS)
        backend._set_device(state_dict[cls.STATE_DEVICE])
        backend._orig_module = module
        module.load_state_dict(state_dict[cls.STATE_ORIG_MODULE], strict=False)
        backend.state = BackendState.CHECKPOINT_LOADED
        return backend
