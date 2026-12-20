# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inspect plain Transformers dynamic caches without importing the optional dependency."""

from functools import lru_cache
from typing import Any

from aitune.torch.module.locator import InputAdapter, Locator, ObjectType, StructureData, TensorInputRule


def register_dynamic_cache(cache_type: type, layer_type: type) -> None:
    """Register plain Transformers dynamic cache inputs.

    Args:
        cache_type: DynamicCache class to register.
        layer_type: DynamicLayer class allowed in the cache.
    """

    def is_unsupported(cache: Any) -> bool:
        """Check whether this cache needs a different runtime contract.

        Args:
            cache: Cache instance being inspected.

        Returns:
            True for offloaded caches or caches that use a different layer type.
        """
        factory = cache.layer_class_to_replicate
        return (
            cache.offloading
            or (factory is not None and factory is not layer_type)
            or any(type(layer) is not layer_type for layer in cache.layers)
        )

    Locator.register_user_type(
        cache_type,
        only_tensors=True,
        ignore_if=is_unsupported,
        input_adapter=InputAdapter(
            "transformers.dynamic_cache.v1",
            describe=_describe,
            snapshot=lambda cache: len(cache.layers),
            effect=_capture_appends,
            replay=_append_layers,
        ),
    )
    Locator.register_user_type(layer_type, only_tensors=True, mutation_fields=("device", "dtype", "is_initialized"))


def _describe(locator: Locator, cache: Any) -> tuple[StructureData, tuple[TensorInputRule, ...]]:
    """Record cache structure and identify key and value axes that grow together.

    Args:
        locator: Absolute path to the cache input.
        cache: Cache whose layers are being recorded.

    Returns:
        The cache structure key and tensor layout rules for initialized layers.
    """
    group_by_length: dict[int, int] = {}
    layers: list[str | int] = []
    for layer in cache.layers:
        length = layer.get_seq_length()
        group = group_by_length.setdefault(length, len(group_by_length)) if length else None
        layers.append(group if group is not None else ("empty" if layer.is_initialized else "lazy"))
    layout = tuple(layers)
    return (cache.layer_class_to_replicate is not None, layout), _tensor_rules(locator, layout)


@lru_cache(maxsize=128)
def _tensor_rules(locator: Locator, layout: tuple[str | int, ...]) -> tuple[TensorInputRule, ...]:
    """Reuse immutable rules while the layer layout stays the same across decode steps.

    Args:
        locator: Absolute cache path, including any enclosing containers.
        layout: Per-layer length group, or the empty or lazy state. The key excludes
            actual lengths and holds no reference to the cache or its tensors.

    Returns:
        Key and value rules in layer order.
    """
    parent = (*locator.path_iter(), ("layers", ObjectType.USER_TYPE))
    rules = []
    for index, group in enumerate(layout):
        if group == "lazy":
            continue
        for field in ("keys", "values"):
            path = Locator((*parent, (index, ObjectType.SEQUENCE), (field, ObjectType.USER_TYPE)))
            if isinstance(group, int):
                rules.append(TensorInputRule(path, axis=-2, group=group, contiguous=True))
            else:
                rules.append(TensorInputRule(path, infer_shape_only=True))
    return tuple(rules)


def _capture_appends(cache: Any, before: StructureData) -> int | None:
    """Measure how many layers were created by forward.

    Args:
        cache: Cache after forward.
        before: Layer count before forward.

    Returns:
        The number of appended layers, or None if none were appended.
    """
    if isinstance(before, int) and len(cache.layers) > before:
        return len(cache.layers) - before
    return None


def _append_layers(cache: Any, count: StructureData) -> None:
    """Create missing layers before restoring their tensors.

    Args:
        cache: Caller-owned cache to update.
        count: Number of layers to append.

    Raises:
        ValueError: The recorded payload is not a layer count.
    """
    if not isinstance(count, int):
        raise ValueError("Expected a layer count.")
    cache.layers.extend(cache.layer_class_to_replicate() for _ in range(count))
