# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resources shared by runners during one module activation."""

from typing import Protocol, TypeVar, cast

import torch


class ActivationResource(Protocol):
    """Collect requirements during runner setup and allocate before the first inference."""

    def __init__(self, device: torch.device) -> None:
        """Create a resource for one device."""
        ...

    def finalize(self) -> None:
        """Finish setup once all runners have loaded."""
        ...


Resource = TypeVar("Resource", bound=ActivationResource)


class ActivationContext:
    """Own resources for one module until deactivation. Standalone backends run without a context."""

    def __init__(self) -> None:
        """Start a fresh resource registry for one module."""
        self._resources: dict[tuple[type, torch.device, type], ActivationResource] = {}

    def resource(self, backend_type: type, device: torch.device, resource_type: type[Resource]) -> Resource:
        """Return the resource shared by this backend implementation on the target device."""
        key = (backend_type, device, resource_type)
        if key not in self._resources:
            self._resources[key] = resource_type(device)
        return cast(Resource, self._resources[key])

    def finalize(self) -> None:
        """Complete allocations while the module can still roll back every runner."""
        for resource in self._resources.values():
            resource.finalize()
