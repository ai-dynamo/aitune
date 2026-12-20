# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wrap structured module calls for exporters that accept flat tensors."""

from __future__ import annotations

import dataclasses
from collections import OrderedDict, UserDict
from enum import Enum
from typing import Any, cast

import torch
import torch.nn as nn
from torch.utils import _pytree

from aitune.exceptions import AITuneUserInputError
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import Locator, ObjectType, get_slot_names
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.module.sample_store import Sample


class TensorExportAdapter(nn.Module):
    """Adapt a structured module call to flat tensor inputs and outputs in recorded order.

    Flattening is the explicit interface shared by export and backend execution. It separates
    tensor computation from Python containers, whose structure and identity must be restored outside
    the compiled runner. User tensor outputs come first, followed by changed input tensors that the
    forward effects specification needs for state restoration and that are absent from the user outputs.

    Non-tensor arguments come from the recorded sample. Compatible inputs use a prepared PyTree
    recipe to keep reconstruction simple for strict Torch Export. Other supported objects use a
    prepared container and attribute recipe. Neither path deep-copies tensors during tracing;
    export still depends on the module and exporter.

    Example:
        For a module whose forward returns ``{"result": (x + state["bias"]) * state["scale"]}``,
        preparation from ``module(x=x, state={"bias": bias, "scale": 2})`` records this interface::

            Flat inputs:   (x, bias)
            Rebuilt call:  module(x=x, state={"bias": bias, "scale": 2})
            Flat outputs:  (result,)

        Each invocation supplies current tensors in the recorded order. The scale stays 2 because it
        comes from the sample, and the call stays keyword-based. This example has no input mutations.
        Backend restoration rebuilds the caller's Python output structure from the user tensor results.

    Mutation outputs:
        For ``cache[0] = x + 1; return x * 2`` with ``cache=[None]`` in the sample, flat inputs are
        ``(x,)`` and flat outputs are ``(x * 2, x + 1)``. Appending the updated cache tensor keeps an
        otherwise unreturned assignment visible outside the compiled graph. The backend applies it to
        the caller's cache before returning the user result. A changed tensor already returned by the
        module uses its existing output slot, so no extra result is needed for that mutation.

    Reconstruction rules:
        PyTree is used only when tensor identity and order agree with SampleMetadata and replacing
        tensors with None preserves the tree structure and non-tensor leaf identity. Matching only
        tensor counts could silently associate a flat input with the wrong argument. On mismatch,
        a prepared recipe reconstructs containers and object attributes instead. Rebuilt containers
        isolate ordinary list and dict changes between calls; input tensors are references, so tensor
        writes can still affect supplied tensors. Custom-object reconstruction does not guarantee traceability.
    """

    def __init__(
        self,
        module: nn.Module,
        sample: Sample,
        graph_spec: GraphSpec,
    ):
        """Build reconstruction rules from one recorded module call.

        Args:
            module: Module whose recorded call will be rebuilt.
            sample: Recorded positional and keyword arguments.
            graph_spec: Recorded input, output, and mutation metadata.

        Raises:
            AITuneUserInputError: A recorded input cannot be reconstructed for export.
        """
        super().__init__()
        self.module = module
        self.training = module.training
        forward_inputs = graph_spec.forward_signature.normalize(*sample)
        arguments = forward_inputs.arguments
        _validate_container_reads(arguments, graph_spec.input_spec)
        arguments_template = graph_spec.input_spec.without_tensors(arguments)
        reconstruction = _prepare_argument_reconstruction(arguments, arguments_template, graph_spec.input_spec)
        self._argument_recipe, self._argument_leaf_template, self._tensor_leaf_indices = reconstruction
        # Resolve callbacks once, outside tracing. Recompute shape-dependent
        # metadata on the reconstructed objects, never on the caller's cache.
        self._refresh_inputs = tuple(
            (locator, adapter.refresh)
            for locator, _, _, _ in graph_spec.input_spec.input_structures
            if (adapter := Locator.get_input_adapter(locator.get_value(arguments))) is not None
            and adapter.refresh is not None
        )
        self._num_tensor_inputs = len(graph_spec.input_spec.tensor_data)
        self._call_layout = graph_spec.forward_signature.capture_call_layout(*sample)
        self._output_spec = graph_spec.output_spec
        self._state_output_locators = tuple(mutation.locator for mutation in graph_spec.extra_tensor_mutations())

    def forward(self, *flat_inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return user tensor outputs followed by the contract's extra mutation tensors.

        Extra results are read from reconstructed arguments after forward. They carry state changes
        to backend restoration even when the original module's return value omits that state.

        Args:
            *flat_inputs: Tensor inputs in recorded order.

        Returns:
            Recorded output tensors followed by any additional state tensors.

        Raises:
            AITuneUserInputError: Legacy ONNX tracing omitted a recorded mapping output.
        """
        arguments = self._reconstruct_arguments(flat_inputs)
        for locator, refresh in self._refresh_inputs:
            refresh(locator.get_value(arguments))
        args, kwargs = self._call_layout.restore(arguments)
        output = self.module(*args, **kwargs)
        try:
            user_outputs = self._output_spec.flatten_tensors(output)
        except KeyError as error:
            # Only diagnose absent top-level outputs. Preserve errors from nested lookups.
            if not (torch.jit.is_tracing() and torch.onnx.is_in_onnx_export() and isinstance(output, (dict, UserDict))):
                raise
            if len(error.args) != 1 or not isinstance(error.args[0], str):
                raise
            key = error.args[0]
            if key in output or not any(locator.root_name == key for locator, _ in self._output_spec.tensor_data):
                raise
            message = (
                f"Legacy ONNX tracing omitted recorded output {key!r}. "
                "Use Dynamo export (use_dynamo=True) or make the module return the recorded outputs during tracing."
            )
            if key in ("past_key_values", "cache"):
                message += (
                    " If the model skips implicit cache creation during tracing, consider supplying a cache "
                    "explicitly during recording and inference. Verify that this preserves eager behavior."
                )
            raise AITuneUserInputError(message) from error
        # These locators are recorded exclusively for tensor mutations.
        state_outputs: tuple[Any, ...] = tuple(locator.get_value(arguments) for locator in self._state_output_locators)
        return user_outputs + state_outputs

    def _reconstruct_arguments(self, flat_inputs: tuple[torch.Tensor, ...]) -> dict[str, Any]:
        """Rebuild normalized arguments with fresh containers for each call.

        Preparation handles object inspection and template copying outside tracing. The fallback
        rebuilds containers and attributes without invoking deepcopy or global PyTree registration.
        All recorded tensor slots take their values from the current flat inputs.

        Args:
            flat_inputs: Current tensors in recorded input order.

        Returns:
            Normalized forward arguments containing the current tensors.

        Raises:
            ValueError: The number of flat tensors does not match the recorded inputs.
        """
        if isinstance(self._argument_recipe, _ArgumentCopy):
            if len(flat_inputs) != self._num_tensor_inputs:
                raise ValueError(f"Expected {self._num_tensor_inputs} tensors, got {len(flat_inputs)}.")
            return self._argument_recipe.rebuild(flat_inputs, {})

        argument_leaves = list(self._argument_leaf_template)
        for index, tensor in zip(self._tensor_leaf_indices, flat_inputs, strict=True):
            argument_leaves[index] = tensor
        return _pytree.tree_unflatten(argument_leaves, self._argument_recipe)


def _validate_container_reads(arguments: dict[str, Any], input_spec: SampleMetadata) -> None:
    """Check container reads on recorded tensor paths before replacing tensors with placeholders.

    Flattening uses Python indexing and attribute access. Reconstruction writes directly to
    storage, so a getter that transforms a value would apply that transformation again in forward.

    Args:
        arguments: Normalized inputs from the export sample.
        input_spec: Recorded tensor paths used for flattening.

    Raises:
        AITuneUserInputError: A container read returns a different object from the stored value.
    """
    for locator, _ in input_spec.tensor_data:
        parent: Any = arguments
        for key, kind in locator.path_iter():
            if kind in (ObjectType.DATACLASS, ObjectType.USER_TYPE):
                name = cast(str, key)
                child = getattr(parent, name)
                if isinstance(parent, (dict, list, tuple, UserDict)):
                    attributes = getattr(parent, "__dict__", {})
                    stored = attributes[name] if name in attributes else object.__getattribute__(parent, name)
                    if child is not stored:
                        raise AITuneUserInputError(
                            f"Cannot export {type(parent).__name__} on tensor path {locator}: "
                            "attribute reads must return the stored object unchanged. Move the transformation into forward."
                        )
                parent = child
                continue
            child = parent[key]
            if kind == ObjectType.DICT:
                storage = parent.data if isinstance(parent, UserDict) else parent
                stored = dict.__getitem__(storage, key)
            elif isinstance(parent, list):
                stored = list.__getitem__(parent, cast(int, key))
            else:
                stored = tuple.__getitem__(parent, cast(int, key))
            if child is not stored:
                raise AITuneUserInputError(
                    f"Cannot export {type(parent).__name__} on tensor path {locator}: "
                    "__getitem__ must return the stored object unchanged. Move the transformation into forward."
                )
            parent = child


@dataclasses.dataclass(eq=False)
class _ArgumentCopy:
    """Prepared reconstruction of containers, attributes, constants, or a tensor input slot.

    Object allocation bypasses constructors, as deepcopy does, but does not invoke copy hooks.
    The per-call memo preserves shared mutable containers and object cycles. Tuple cycles are
    rejected during preparation because immutable tuples cannot be allocated before their children.
    """

    kind: str
    value: Any
    children: tuple[tuple[Any, _ArgumentCopy], ...] = ()
    # Container entries and instance attributes have separate namespaces, including on named tuples.
    attributes: tuple[tuple[str, _ArgumentCopy], ...] = ()
    # UserDict entries and aliases of its data attribute must rebuild through the same recipe.
    backing: _ArgumentCopy | None = None
    # Distinguish an empty completed tuple from a tuple encountered recursively during preparation.
    ready: bool = False

    def rebuild(self, tensors: tuple[torch.Tensor, ...], memo: dict[int, Any]) -> Any:
        """Restore the recorded structure with current tensor values.

        Args:
            tensors: Current tensors in recorded input order.
            memo: Objects already rebuilt during the current call, keyed by recipe identity.

        Returns:
            A rebuilt object containing the current tensor values.
        """
        if self.kind == "tensor":
            return tensors[self.value]
        if self.kind == "constant":
            return self.value
        if id(self) in memo:
            return memo[id(self)]
        if self.kind == "tuple":
            items = [child.rebuild(tensors, memo) for _, child in self.children]
            result = self.value(*items) if hasattr(self.value, "_fields") else tuple(items)
            memo[id(self)] = result
        else:
            result = self._allocate()
            memo[id(self)] = result
            self._populate(result, tensors, memo)
        for name, child in self.attributes:
            object.__setattr__(result, name, child.rebuild(tensors, memo))
        return result

    def _allocate(self) -> Any:
        """Allocate an empty object without running its constructor.

        Returns:
            An empty instance that can be populated without its constructor.
        """
        if self.kind == "dict":
            return {} if self.value is dict else dict.__new__(self.value)
        if self.kind == "ordered_dict":
            return OrderedDict.__new__(self.value)
        if self.kind == "list":
            return [] if self.value is list else list.__new__(self.value)
        return object.__new__(self.value)

    def _populate(self, result: Any, tensors: tuple[torch.Tensor, ...], memo: dict[int, Any]) -> None:
        """Restore container entries and backing aliases.

        Args:
            result: New container or object to populate.
            tensors: Current tensors in recorded input order.
            memo: Objects already rebuilt during the current call, keyed by recipe identity.
        """
        if self.backing is not None:
            result.data = self.backing.rebuild(tensors, memo)
            return
        for key, child in self.children:
            value = child.rebuild(tensors, memo)
            if self.kind == "list":
                if self.value is list:
                    result.append(value)
                else:
                    list.append(result, value)
            elif self.kind == "ordered_dict":
                OrderedDict.__setitem__(result, key, value)
            elif self.value is not dict:
                dict.__setitem__(result, key, value)
            else:
                result[key] = value


def _prepare_argument_copy_from_spec(template: dict[str, Any], input_spec: SampleMetadata) -> _ArgumentCopy:
    """Prepare fallback reconstruction using the recorded tensor input order.

    Args:
        template: Recorded structure used to build the reconstruction recipe.
        input_spec: Recorded input metadata and tensor order.

    Returns:
        The recipe for rebuilding normalized arguments.

    Raises:
        AITuneUserInputError: The recorded input contains unsupported state.
    """
    tensor_indices = {tuple(locator.path_iter()): index for index, (locator, _) in enumerate(input_spec.tensor_data)}
    result = _prepare_argument_copy(template, tensor_indices, (), {})
    # A shared container may first be reached through an unrecorded alias. Install every recorded
    # replacement after preparation so all aliases see the current tensor, regardless of visit order.
    for path, index in tensor_indices.items():
        parent = result
        for depth, (accessor, access_kind) in enumerate(path):
            if parent.backing is not None and access_kind == ObjectType.DICT:
                parent = parent.backing
            field_name = "attributes" if access_kind in (ObjectType.DATACLASS, ObjectType.USER_TYPE) else "children"
            entries = dict(getattr(parent, field_name))
            if depth == len(path) - 1:
                entries[accessor] = _ArgumentCopy("tensor", index)
                setattr(parent, field_name, tuple(entries.items()))
            else:
                parent = entries[accessor]
    return result


def _prepare_argument_copy(
    value: Any,
    tensor_indices: dict[tuple[tuple[int | str, ObjectType], ...], int],
    path: tuple[tuple[int | str, ObjectType], ...],
    prepared: dict[int, _ArgumentCopy],
) -> _ArgumentCopy:
    """Inspect a copied template once, keeping storage operations out of exported forward.

    Unrecorded tensors cannot safely become constants: a later call could supply different state.
    Reject them before tracing instead of deep-copying their storage or freezing their contents.

    Args:
        value: Recorded value to inspect before tracing.
        tensor_indices: Flat tensor indices keyed by their recorded access paths.
        path: Access path to the current object.
        prepared: Recipes already prepared, keyed by original object identity.

    Returns:
        The recipe for rebuilding this input object.

    Raises:
        AITuneUserInputError: The value has unsupported state or an unrecorded tensor.
    """
    if path in tensor_indices:
        return _ArgumentCopy("tensor", tensor_indices[path])
    if isinstance(value, torch.Tensor):
        raise AITuneUserInputError(
            f"Export input at {tuple(accessor for accessor, _ in path)!r} contains a tensor absent "
            "from the graph input specification. "
            "Expose it as a recorded tensor input or use a supported input state representation."
        )
    if type(value) in (type(None), bool, int, float, complex, str, bytes, torch.dtype, torch.device) or isinstance(
        value, (Enum, type)
    ):
        return _ArgumentCopy("constant", value)
    # A scalar subclass such as numpy.float64 can be reused only if forward cannot
    # attach mutable instance state that would leak into the next call.
    if (
        isinstance(value, (int, float, complex, str, bytes))
        and not hasattr(value, "__dict__")
        and not _has_slot_fields(type(value))
    ):
        return _ArgumentCopy("constant", value)
    if id(value) in prepared:
        result = prepared[id(value)]
        if result.kind == "tuple" and not result.ready:
            raise AITuneUserInputError(f"Export input at {path!r} contains an unsupported tuple cycle")
        return result

    result, items = _argument_copy_items(value, path)
    prepared[id(value)] = result
    if result.kind == "user_dict":
        # Locator exposes mapping keys directly, but data owns the dictionary identity used by aliases.
        result.backing = _prepare_argument_copy(value.data, tensor_indices, path, prepared)
    else:
        access_kind = ObjectType.SEQUENCE if result.kind in ("list", "tuple") else ObjectType.DICT
        result.children = tuple(
            (key, _prepare_argument_copy(child, tensor_indices, (*path, (key, access_kind)), prepared))
            for key, child in items
        )
    attributes = _argument_copy_attributes(value, path, tensor_indices)
    attribute_kind = ObjectType.DATACLASS if dataclasses.is_dataclass(value) else ObjectType.USER_TYPE
    result.attributes = tuple(
        (name, _prepare_argument_copy(child, tensor_indices, (*path, (name, attribute_kind)), prepared))
        for name, child in attributes.items()
    )
    result.ready = True
    return result


def _has_slot_fields(cls: type) -> bool:
    """Check all bases because an empty slot declaration can hide inherited storage.

    Args:
        cls: Input type to inspect.

    Returns:
        Whether any class in the hierarchy declares nonempty slots.
    """
    return any(base.__dict__.get("__slots__", ()) for base in cls.__mro__)


def _argument_copy_items(value: Any, path: tuple[tuple[int | str, ObjectType], ...]) -> tuple[_ArgumentCopy, Any]:
    """Return the state needed to rebuild ordinary containers and Python input objects.

    Args:
        value: Recorded container or object to classify.
        path: Access path to the current object.

    Returns:
        A reconstruction recipe and its container entries.

    Raises:
        AITuneUserInputError: The object cannot be allocated for reconstruction.
    """
    if isinstance(value, OrderedDict):
        return _ArgumentCopy("ordered_dict", type(value)), OrderedDict.items(value)
    if isinstance(value, dict):
        return _ArgumentCopy("dict", type(value)), dict.items(value)
    if isinstance(value, UserDict):
        return _ArgumentCopy("user_dict", type(value)), ()
    if isinstance(value, list):
        return _ArgumentCopy("list", type(value)), enumerate(list.__iter__(value))
    if type(value) is tuple or isinstance(value, tuple) and hasattr(value, "_fields"):
        return _ArgumentCopy("tuple", type(value)), enumerate(value)
    # ABC declares empty slots, which its dictionary-backed subclasses inherit.
    if dataclasses.is_dataclass(value) or hasattr(value, "__dict__") and not _has_slot_fields(type(value)):
        try:
            object.__new__(type(value))
        except TypeError as error:
            raise AITuneUserInputError(
                f"Cannot reconstruct export input at {path!r} with type {type(value).__name__}. "
                "Use tensors, ordinary containers, or a dataclass with ordinary Python storage."
            ) from error
        return _ArgumentCopy("object", type(value)), ()
    raise AITuneUserInputError(
        f"Cannot reconstruct export input at {path!r} with type {type(value).__name__}. "
        "Use tensors, ordinary containers, or a dataclass for this input."
    )


def _argument_copy_attributes(
    value: Any,
    path: tuple[tuple[int | str, ObjectType], ...],
    tensor_indices: dict[tuple[tuple[int | str, ObjectType], ...], int],
) -> dict[str, Any]:
    """Include instance state, supported slots, and recorded inherited attributes.

    Args:
        value: Recorded object whose attributes must be restored.
        path: Access path to the current object.
        tensor_indices: Flat tensor indices keyed by their recorded access paths.

    Returns:
        Instance attributes and any recorded inherited values.
    """
    attributes = dict(getattr(value, "__dict__", {}))
    if isinstance(value, UserDict):
        # The backing recipe owns data; other attributes can refer to that same recipe through the memo.
        attributes.pop("data", None)
    if dataclasses.is_dataclass(value):
        attributes.update((field.name, getattr(value, field.name)) for field in dataclasses.fields(value))
    for name in get_slot_names(type(value)):
        if hasattr(value, name):
            attributes[name] = getattr(value, name)
    if not isinstance(value, (dict, list, tuple, UserDict)):
        for tensor_path in tensor_indices:
            if tensor_path[: len(path)] == path and len(tensor_path) > len(path):
                name, access_kind = tensor_path[len(path)]
                if (
                    access_kind in (ObjectType.DATACLASS, ObjectType.USER_TYPE)
                    and isinstance(name, str)
                    and name not in attributes
                ):
                    attributes[name] = getattr(value, name)
    return attributes


def _prepare_argument_reconstruction(
    arguments: dict[str, Any],
    template: dict[str, Any],
    input_spec: SampleMetadata,
) -> tuple[_pytree.TreeSpec | _ArgumentCopy, tuple[Any, ...], tuple[int, ...]]:
    """Prepare a PyTree recipe when it agrees with the recorded tensor paths.

    Tensor order and identity must match, and the template must have the same tree structure,
    with tensors replaced by None and non-tensor leaves retaining their identity. This lets forward
    rebuild arguments without discovering their structure or deep-copying the template while tracing.

    A mismatch requires object reconstruction. For example, Locator may traverse a custom
    object that PyTree treats as an opaque leaf.

    Args:
        arguments: Normalized arguments from the recorded call.
        template: Recorded structure used to build the reconstruction recipe.
        input_spec: Recorded input metadata and tensor order.

    Returns:
        The PyTree specification, leaf template and tensor indices, or an object recipe and empty tuples.

    Raises:
        AITuneUserInputError: The recorded input contains unsupported state.
    """
    leaves, tree_spec = _pytree.tree_flatten(arguments)
    template_leaves, template_tree_spec = _pytree.tree_flatten(template)
    flat_tensors = input_spec.flatten_tensors(arguments)
    tree_tensors = tuple(leaf for leaf in leaves if isinstance(leaf, torch.Tensor))

    tensors_match = len(tree_tensors) == len(flat_tensors) and all(
        tree_tensor is flat_tensor for tree_tensor, flat_tensor in zip(tree_tensors, flat_tensors, strict=True)
    )
    template_matches = (
        tree_spec == template_tree_spec
        and len(leaves) == len(template_leaves)
        and all(
            template_leaf is None if isinstance(leaf, torch.Tensor) else template_leaf is leaf
            for leaf, template_leaf in zip(leaves, template_leaves, strict=True)
        )
    )
    if not tensors_match or not template_matches:
        # Fall back to object reconstruction when PyTree cannot reproduce the recorded inputs.
        return _prepare_argument_copy_from_spec(template, input_spec), (), ()

    tensor_leaf_indices = tuple(index for index, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor))
    return tree_spec, tuple(template_leaves), tensor_leaf_indices
