# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Inspect plain Transformers dynamic caches without importing the optional dependency."""

from functools import lru_cache
from typing import Any

import torch

from aitune.torch.config import config
from aitune.torch.libs.exporting.onnx_exporter import register_legacy_onnx_input_factory
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import InputAdapter, Locator, ObjectType, StructureData, TensorInputRule
from aitune.torch.module.sample_store import Sample

_CACHE_FIELDS = {"layers", "layer_class_to_replicate", "offloading"}
_LAYER_FIELDS = {"keys", "values", "device", "dtype", "is_initialized"}
_CACHE_NAMES = ("past_key_values", "cache")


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
            tensor_values=_decode_tensors,
        ),
    )
    Locator.register_user_type(layer_type, only_tensors=True, mutation_fields=("device", "dtype", "is_initialized"))
    register_legacy_onnx_input_factory(cache_type, _explicit_cache_sample)


def _explicit_cache_sample(graph: GraphSpec, sample: Sample, key: str) -> Sample | None:
    """Recreate a plain cache that the encoder only constructs outside TorchScript tracing.

    Recording replaces caller-owned outputs with alias placeholders. A cache retained in
    the tensor-free output template therefore describes the encoder-created layer layout.
    Input and output names can differ across Transformers versions.

    Args:
        graph: Recorded encoder call and output template.
        sample: Original input arguments, which must remain unchanged.
        key: Recorded cache field omitted by the legacy tracer.

    Returns:
        A trace sample with an empty cache, or None for an unsupported call.
    """
    if not config.enable_transformers_integration or key not in _CACHE_NAMES:
        return None
    recorded = graph.forward_effects_spec.output_template[key]
    if Locator.is_ignored(recorded) or vars(recorded).keys() != _CACHE_FIELDS or type(recorded.layers) is not list:
        return None
    if any(not _LAYER_FIELDS.issuperset(vars(layer)) for layer in recorded.layers):
        return None

    signature = graph.forward_signature
    arguments = signature.normalize(*sample).arguments
    args, kwargs = sample
    # A wrapper may collect use_cache or a compatibility alias in **kwargs.
    if arguments.get("use_cache") is False or kwargs.get("use_cache") is False:
        return None
    if any(arguments.get(name) is not None or kwargs.get(name) is not None for name in _CACHE_NAMES):
        return None
    parameters = [parameter for parameter in signature.parameters if parameter.name in _CACHE_NAMES]
    if len(parameters) != 1:
        return None
    (parameter,) = parameters
    if parameter.kind not in ("POSITIONAL_OR_KEYWORD", "KEYWORD_ONLY"):
        return None

    # Configured caches start with lazy layers. Unconfigured caches append layers on update.
    cache = type(recorded)()
    if recorded.layer_class_to_replicate is None:
        cache.layer_class_to_replicate = None
        cache.layers = [type(layer)() for layer in recorded.layers]

    if parameter.name in arguments:
        arguments[parameter.name] = cache
        return signature.capture_call_layout(*sample).restore(arguments)
    return args, {**kwargs, parameter.name: cache}


def _decode_tensors(cache: Any) -> tuple[torch.Tensor, ...] | None:
    """Read plain initialized layers in the order of the adapter's key/value rules.

    The registration predicate has already checked layer types and offloading.
    Defer to ordinary traversal for lazy layers, extra fields or custom containers
    so graph selection sees every additional tensor and nested adapter.

    Args:
        cache: A plain Transformers dynamic cache.

    Returns:
        Keys and values in layer order, or None to request the full traversal.
    """
    if type(cache.layers) is not list or vars(cache).keys() != _CACHE_FIELDS or cache.offloading is not False:
        return None
    if Locator.is_ignored(cache.layers) or Locator.get_input_adapter(cache.layers) is not None:
        return None

    tensors = []
    for layer in cache.layers:
        if Locator.is_ignored(layer) or Locator.get_input_adapter(layer) is not None:
            return None
        if layer.is_initialized is not True or not _LAYER_FIELDS.issuperset(vars(layer)):
            return None
        if type(layer.keys) is not torch.Tensor or type(layer.values) is not torch.Tensor:
            return None
        if not isinstance(getattr(layer, "device", None), torch.device):
            return None
        dtype = getattr(layer, "dtype", None)
        if dtype is not None and not isinstance(dtype, torch.dtype):
            return None
        tensors.extend((layer.keys, layer.values))
    return tuple(tensors)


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
