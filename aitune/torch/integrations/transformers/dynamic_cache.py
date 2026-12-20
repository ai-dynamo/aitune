# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inspect Transformers dynamic caches without importing the optional dependency."""

from functools import lru_cache
from typing import Any

import torch

from aitune.torch.module.locator import (
    AdapterDispatch,
    InputAdapter,
    Locator,
    ObjectType,
    StructureData,
    TensorInputRule,
)

_CACHE_FIELDS = {"layers", "layer_class_to_replicate", "offloading"}
_LAYER_FIELDS = {"keys", "values", "device", "dtype", "is_initialized"}


def register_dynamic_cache(cache_type: type, layer_type: type, sliding_layer_type: type | None = None) -> None:
    """Register Transformers dynamic cache inputs.

    Args:
        cache_type: DynamicCache class to register.
        layer_type: DynamicLayer class allowed in the cache.
        sliding_layer_type: Concrete DynamicSlidingWindowLayer class when available.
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
            or any(
                type(layer) is not layer_type
                and (type(layer) is not sliding_layer_type or getattr(layer, "record_past", False))
                for layer in cache.layers
            )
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
            dispatch=_decode_dispatch,
        ),
    )
    initialization_fields = ("device", "dtype", "is_initialized")
    Locator.register_user_type(layer_type, only_tensors=True, mutation_fields=initialization_fields)
    if sliding_layer_type is not None:
        Locator.register_user_type(
            sliding_layer_type,
            only_tensors=True,
            mutation_fields=initialization_fields,
            input_adapter=InputAdapter(
                "transformers.dynamic_sliding_window.v1",
                describe=_describe_window,
                private_tensor_fields=("_sliding_window_tensor",),
                snapshot=lambda layer: layer.cumulative_length,
                effect=_window_advance,
                replay=_advance_window,
                refresh=_refresh_window,
            ),
        )


def _describe_window(locator: Locator, layer: Any) -> tuple[StructureData, tuple[TensorInputRule, ...]]:
    """Distinguish window settings and absolute positions after eviction.

    Args:
        locator: Layer path. The parent cache owns the key and value rules.
        layer: A sliding layer whose Python position can affect attention masks.

    Returns:
        Window size and any position that cannot be inferred from live keys.
    """
    window = layer.sliding_window
    # At capacity the next update evicts tokens. Keep that branch separate
    # from growing histories, even when both calls append a single token.
    position = layer.cumulative_length if layer.cumulative_length >= window - 1 else None
    return (window, position), ()


def _window_advance(layer: Any, before: StructureData) -> str | int | None:
    """Capture a relative position update for a sliding layer.

    Args:
        layer: Updated layer.
        before: Number of tokens processed before the call.

    Returns:
        A request to use live keys, a fixed increment after eviction, or None for an unchanged layer.

    Raises:
        ValueError: The saved position is invalid.
    """
    if not isinstance(before, int):
        raise ValueError("Expected the previous sliding-window position.")
    if layer.cumulative_length == before:
        return None
    if layer.cumulative_length < layer.sliding_window:
        return "from_keys"
    return layer.cumulative_length - before


def _advance_window(layer: Any, advance: StructureData) -> None:
    """Advance the caller's position even after the retained history stops growing.

    Args:
        layer: Caller-owned sliding layer.
        advance: Recorded increment or a request to derive the position from the new keys.

    Raises:
        ValueError: The recorded effect is invalid.
    """
    if advance == "from_keys":
        return
    if not isinstance(advance, int):
        raise ValueError("Expected the sliding-window position increment.")
    layer.cumulative_length += advance


def _refresh_window(layer: Any) -> None:
    """Derive the logical position from live keys while they hold the full history.

    Args:
        layer: Reconstructed or restored layer. After eviction the retained size
            no longer represents the position, so keep the absolute counter.
    """
    if layer.keys is None or layer.keys.ndim < 2:
        return
    if layer.cumulative_length < layer.sliding_window:
        layer.cumulative_length = layer.keys.shape[-2]
    # Lazy initialization moves the CPU window scalar to the keys' device.
    # An exporter can fold that move away when its sample already lives there.
    window = getattr(layer, "_sliding_window_tensor", None)
    if window is not None and window.device != layer.keys.device:
        layer._sliding_window_tensor = window.to(layer.keys.device)


def _decode_dispatch(locator: Locator, cache: Any) -> AdapterDispatch | None:
    """Check plain initialized layers and read their live layout and ranks in one pass.

    The registration predicate has already checked layer types and offloading.
    Defer to ordinary traversal for lazy layers, extra fields or custom containers
    so graph selection sees every additional tensor and nested adapter.

    Args:
        locator: Absolute path to the cache input.
        cache: A plain Transformers dynamic cache.

    Returns:
        The complete graph identity for this cache, or None to request full traversal.
    """
    if type(cache.layers) is not list or vars(cache).keys() != _CACHE_FIELDS or cache.offloading is not False:
        return None
    if Locator.is_ignored(cache.layers) or Locator.get_input_adapter(cache.layers) is not None:
        return None
    # Sliding layers have their own adapter. A mixed cache also falls back
    # below because a sliding layer has additional instance fields.
    if cache.layers and not Locator.is_plain_tensor_container(type(cache.layers[0])):
        return None

    groups: dict[int, int] = {}
    layout = []
    ranks = []
    for layer in cache.layers:
        if layer.is_initialized is not True or not _LAYER_FIELDS.issuperset(vars(layer)):
            return None
        keys, values = layer.keys, layer.values
        if type(keys) is not torch.Tensor or type(values) is not torch.Tensor:
            return None
        if not isinstance(getattr(layer, "device", None), torch.device):
            return None
        dtype = getattr(layer, "dtype", None)
        if dtype is not None and not isinstance(dtype, torch.dtype):
            return None
        layout.append(_layer_group(layer, groups))
        ranks.extend((keys.ndim, values.ndim))
    return _dispatch_key(locator, cache.layer_class_to_replicate is not None, tuple(layout), tuple(ranks))


@lru_cache(maxsize=128)
def _dispatch_key(
    locator: Locator, has_factory: bool, layout: tuple[str | int, ...], ranks: tuple[int, ...]
) -> AdapterDispatch:
    """Reuse the unordered rules and ranked paths across compatible decode steps.

    Args:
        locator: Absolute path to the cache input.
        has_factory: Whether the cache can create more layers.
        layout: Layer states and shared length groups, independent of concrete lengths.
        ranks: Live key and value ranks in layer order.

    Returns:
        Immutable matching data without references to live tensors or cache objects.
    """
    rules = _tensor_rules(locator, layout)
    paths = frozenset((rule.locator, rank) for rule, rank in zip(rules, ranks, strict=True))
    return AdapterDispatch((has_factory, layout), frozenset(rules), paths)


def _layer_group(layer: Any, groups: dict[int, int]) -> str | int:
    """Classify a layer identically for recording and dispatch.

    Args:
        layer: Dynamic cache layer to inspect.
        groups: Length groups in order of first appearance.

    Returns:
        A shared sequence group or the layer's initialization state.
    """
    length = layer.keys.shape[-2] if layer.is_initialized and layer.keys.numel() else 0
    if length:
        return groups.setdefault(length, len(groups))
    return "empty" if layer.is_initialized else "lazy"


def _describe(locator: Locator, cache: Any) -> tuple[StructureData, tuple[TensorInputRule, ...]]:
    """Record cache structure and identify key and value axes that grow together.

    Args:
        locator: Absolute path to the cache input.
        cache: Cache whose layers are being recorded.

    Returns:
        The cache structure key and tensor layout rules for initialized layers.
    """
    group_by_length: dict[int, int] = {}
    # Logical lengths can keep growing after eviction. Group only physical
    # KV extents so a sliding layer never constrains a longer full-attention layer.
    layout = tuple(_layer_group(layer, group_by_length) for layer in cache.layers)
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
