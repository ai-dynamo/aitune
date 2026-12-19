# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wrap structured module calls for exporters that accept flat tensors."""

from __future__ import annotations

import dataclasses
from enum import Enum
from types import MemberDescriptorType
from typing import Any

import torch
import torch.nn as nn
from torch.utils import _pytree

from aitune.exceptions import AITuneUserInputError
from aitune.torch.module.graph_spec import GraphSpec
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
        arguments_template = graph_spec.input_spec.without_tensors(arguments)
        reconstruction = _prepare_argument_reconstruction(arguments, arguments_template, graph_spec.input_spec)
        self._argument_tree_spec, self._argument_leaf_template, self._tensor_leaf_indices = reconstruction

        self._argument_copy = None
        self._num_tensor_inputs = len(graph_spec.input_spec.tensor_data)
        # Fall back to object reconstruction when PyTree cannot reproduce the recorded inputs.
        if self._argument_tree_spec is None:
            self._argument_copy = _prepare_argument_copy_from_spec(arguments_template, graph_spec.input_spec)
        self._call_layout = graph_spec.forward_signature.capture_call_layout(*sample)
        self._output_spec = graph_spec.output_spec
        self._state_output_locators = tuple(mutation.locator for mutation in graph_spec.extra_tensor_mutations())

    def forward(self, *flat_inputs: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Return user tensor outputs followed by the contract's extra mutation tensors.

        Extra results are read from reconstructed arguments after forward. They carry state changes
        to backend restoration even when the original module's return value omits that state.
        """
        arguments = self._reconstruct_arguments(flat_inputs)
        args, kwargs = self._call_layout.restore(arguments)
        output = self.module(*args, **kwargs)
        user_outputs = self._output_spec.flatten_tensors(output)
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
            RuntimeError: The fallback reconstruction was not prepared.
            ValueError: The number of flat tensors does not match the recorded inputs.
        """
        if self._argument_tree_spec is None:
            if self._argument_copy is None:
                raise RuntimeError("Export argument reconstruction was not prepared")
            if len(flat_inputs) != self._num_tensor_inputs:
                raise ValueError(f"Expected {self._num_tensor_inputs} tensors, got {len(flat_inputs)}.")
            return self._argument_copy.rebuild(flat_inputs, {})

        argument_leaves = list(self._argument_leaf_template)
        for index, tensor in zip(self._tensor_leaf_indices, flat_inputs, strict=True):
            argument_leaves[index] = tensor
        return _pytree.tree_unflatten(argument_leaves, self._argument_tree_spec)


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
            return result

        result = self._allocate()
        memo[id(self)] = result
        for key, child in self.children:
            value = child.rebuild(tensors, memo)
            if self.kind == "object":
                object.__setattr__(result, key, value)
            elif self.kind == "list":
                result.append(value)
            else:
                result[key] = value
        return result

    def _allocate(self) -> Any:
        """Allocate an empty object without running its constructor.

        Returns:
            An empty instance that can be populated without its constructor.
        """
        if self.kind == "dict":
            return {}
        if self.kind == "list":
            return []
        return object.__new__(self.value)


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
    tensor_indices = {
        tuple(accessor for accessor, _ in locator.path_iter()): index
        for index, (locator, _) in enumerate(input_spec.tensor_data)
    }
    return _prepare_argument_copy(template, tensor_indices, (), {})


def _prepare_argument_copy(
    value: Any,
    tensor_indices: dict[tuple[int | str, ...], int],
    path: tuple[int | str, ...],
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
            f"Export input at {path!r} contains a tensor absent from the graph input specification. "
            "Expose it as a recorded tensor input or use a supported input state representation."
        )
    if isinstance(value, (type(None), bool, int, float, complex, str, bytes, Enum, torch.dtype, torch.device, type)):
        return _ArgumentCopy("constant", value)
    if id(value) in prepared:
        result = prepared[id(value)]
        if result.kind == "tuple" and not result.ready:
            raise AITuneUserInputError(f"Export input at {path!r} contains an unsupported tuple cycle")
        return result

    result, items = _argument_copy_items(value, path)
    prepared[id(value)] = result
    result.children = tuple(
        (key, _prepare_argument_copy(child, tensor_indices, (*path, key), prepared)) for key, child in items
    )
    result.ready = True
    return result


def _argument_copy_items(value: Any, path: tuple[int | str, ...]) -> tuple[_ArgumentCopy, Any]:
    """Return the state needed to rebuild ordinary containers and Python input objects.

    Args:
        value: Recorded container or object to classify.
        path: Access path to the current object.

    Returns:
        A reconstruction recipe and its container entries.

    Raises:
        AITuneUserInputError: The object cannot be allocated for reconstruction.
    """
    if type(value) is dict:
        return _ArgumentCopy("dict", None), value.items()
    if type(value) is list:
        return _ArgumentCopy("list", None), enumerate(value)
    if type(value) is tuple or isinstance(value, tuple) and hasattr(value, "_fields"):
        return _ArgumentCopy("tuple", type(value)), enumerate(value)
    if dataclasses.is_dataclass(value):
        attributes = {field.name: getattr(value, field.name) for field in dataclasses.fields(value)}
        attributes.update(getattr(value, "__dict__", {}))
        # Non-dataclass bases can own initialized slots that dataclass fields do not describe.
        for base in type(value).__mro__:
            for name, descriptor in vars(base).items():
                if isinstance(descriptor, MemberDescriptorType) and hasattr(value, name):
                    attributes[name] = getattr(value, name)
        return _ArgumentCopy("object", type(value)), attributes.items()
    # ABC declares empty slots, which its dictionary-backed subclasses inherit.
    # Only nonempty declarations need slot restoration; inspect every base so an
    # empty declaration on a subclass cannot hide actual inherited slot state.
    has_slot_fields = any(base.__dict__.get("__slots__", ()) for base in type(value).__mro__)
    if hasattr(value, "__dict__") and not has_slot_fields:
        return _ArgumentCopy("object", type(value)), vars(value).items()
    raise AITuneUserInputError(
        f"Cannot reconstruct export input at {path!r} with type {type(value).__name__}. "
        "Use tensors, ordinary containers, or a dataclass for this input."
    )


def _prepare_argument_reconstruction(
    arguments: dict[str, Any],
    template: dict[str, Any],
    input_spec: SampleMetadata,
) -> tuple[_pytree.TreeSpec | None, tuple[Any, ...], tuple[int, ...]]:
    """Prepare a PyTree recipe when it agrees with the recorded tensor paths.

    Tensor order and identity must match, and the template must have the same tree structure,
    with tensors replaced by None and non-tensor leaves retaining their identity. This lets forward
    rebuild arguments without discovering their structure or deep-copying the template while tracing.

    Return a None TreeSpec on mismatch so the adapter prepares object reconstruction instead.
    For example, Locator may traverse a custom object that PyTree treats as an opaque leaf.

    Args:
        arguments: Normalized arguments from the recorded call.
        template: Recorded structure used to build the reconstruction recipe.
        input_spec: Recorded input metadata and tensor order.

    Returns:
        The PyTree recipe, or a None tree and empty tuples if it cannot be used.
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
        return None, (), ()

    tensor_leaf_indices = tuple(index for index, leaf in enumerate(leaves) if isinstance(leaf, torch.Tensor))
    return tree_spec, tuple(template_leaves), tensor_leaf_indices
