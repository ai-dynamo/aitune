# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contains SampleMetadata which represents metadata of a function inputs (args and kwargs) or outputs."""

import copy
import pickle
from collections import OrderedDict, UserDict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property
from operator import itemgetter
from typing import Any, ClassVar, Literal, cast

import torch
from tabulate import tabulate

from aitune.exceptions import AITuneUserInputError
from aitune.global_context import BATCH_SIZE_KEY, global_context
from aitune.torch.module.locator import AdapterDispatch, Locator, ObjectType, StructureData, TensorInputRule
from aitune.torch.module.tensor_spec import InfoLevel, TensorSpec
from aitune.utils.serialization import json_serialize

InputStructure = tuple[Locator, str, StructureData, tuple[TensorInputRule, ...]]
InputStructures = tuple[InputStructure, ...]
InputPhase = Literal["prefill", "decode"]


@dataclass(frozen=True)
class OrderedMappingMetadata:
    """Recorded key order and tensor attribute aliases for one ordered mapping.

    Capture both before removing tensors from a template. None means alias information was
    unavailable in an older checkpoint; an empty tuple means no tensor attribute aliases existed.
    """

    keys: tuple[Any, ...]
    tensor_alias_attributes: tuple[str, ...] | None = None


def _hash_value(value: Any) -> int:
    """Hash nested values, falling back safely for unsupported unhashable objects."""
    if isinstance(value, Mapping):
        return hash(frozenset((_hash_value(key), _hash_value(item)) for key, item in value.items()))
    if isinstance(value, (set, frozenset)):
        return hash(frozenset(_hash_value(item) for item in value))
    if isinstance(value, (list, tuple)):
        return hash(tuple(_hash_value(item) for item in value))

    try:
        return hash(value)
    except TypeError:
        # Equal metadata must always have equal hashes. A constant fallback preserves that
        # contract for arbitrary unhashable leaf objects; __eq__ resolves collisions.
        return 0


@dataclass(frozen=True, slots=True)
class GraphKey:
    """Graph identity shared by recording and dispatch, independent of concrete sizes.

    Only recording needs shape bounds, batch axes and reconstruction metadata.
    Legacy phase matching ignores tensor paths until an adapter supplies a layout.
    """

    phase: InputPhase | None
    container_types: frozenset[tuple[Locator, type]]
    structures: frozenset[tuple[Locator, str, StructureData, frozenset[TensorInputRule]]]
    tensor_ranks: frozenset[tuple[Locator, int]]
    other_data: dict[Locator, Any]

    def __hash__(self) -> int:
        """Hash strict values separately because they may be unhashable.

        Returns:
            An order-independent hash of the fields used for dispatch.
        """
        structure = (self.phase, self.container_types, self.structures, self.tensor_ranks)
        return hash(structure) ^ _hash_value(self.other_data) if self.other_data else hash(structure)

    @classmethod
    def from_inputs(cls, inputs: dict[str, Any], strict: bool = False) -> "GraphKey":
        """Read only the fields needed to select a backend.

        Args:
            inputs: Live arguments bound to the forward signature.
            strict: Include visible non-tensor leaves in the key.

        Returns:
            The same key as full recording, without creating shape specifications.
        """
        adapter_keys: dict[Locator, tuple[str, AdapterDispatch]] = {}
        containers: list[tuple[Locator, object]] = []
        leaves = Locator.find_leaves(inputs, containers=containers, adapter_keys=adapter_keys)
        ranks = []
        other = {}
        for locator, value in leaves:
            if isinstance(value, torch.Tensor):
                ranks.append((locator, value.ndim))
            elif strict:
                other[locator] = value
        descriptions, container_types = _input_structure(containers, adapter_keys)
        structures = _input_structure_key(descriptions)
        phase = SampleMetadata.detect_phase(inputs)
        tensor_ranks = frozenset(ranks) if phase is None or structures or adapter_keys else frozenset()
        if adapter_keys:
            structures = structures.union(
                (locator, name, key.structure, key.rules) for locator, (name, key) in adapter_keys.items()
            )
            tensor_ranks = tensor_ranks.union(*(key.ranks for _, key in adapter_keys.values()))
        return cls(phase, frozenset(container_types), structures, tensor_ranks, other)


def _input_structure(
    containers: list[tuple[Locator, object]],
    adapter_keys: dict[Locator, tuple[str, AdapterDispatch]] | None = None,
) -> tuple[InputStructures, tuple[tuple[Locator, type], ...]]:
    """Identify adapter layouts and container subclasses in traversal order.

    Args:
        containers: Container paths and live values visited by the leaf walk.
        adapter_keys: Skip adapters that already supplied their complete dispatch keys.

    Returns:
        Adapter descriptions and concrete container types for graph selection.
    """
    structures = []
    container_types = []
    for locator, value in containers:
        if isinstance(value, (list, dict, UserDict)) and type(value) not in (list, dict, UserDict):
            container_types.append((locator, type(value)))
        adapter = Locator.get_input_adapter(value)
        if adapter is not None and (not adapter_keys or locator not in adapter_keys):
            structure, rules = adapter.describe(locator, value)
            structures.append((locator, adapter.name, structure, rules))
    return tuple(structures), tuple(container_types)


class SampleMetadata:
    """Metadata description of inputs (args and kwargs) or outputs of a function.

    SampleMetadata captures and tracks metadata about function inputs (args and kwargs) and outputs. It serves
    several important purposes:

    - Tensor Tracking: Automatically discovers and tracks all tensors in nested structures
      (tuples, lists, dicts, dataclasses, custom objects).
    - Shape Inference: Learns about dynamic dimensions and batch axes by observing multiple samples
      with different shapes via `update_shapes_seen()`.
    - Dynamic Batching: Supports scaling tensors to different batch sizes based on learned patterns
      using `make_batch()`.
    - Ordered Containers: Records ordered-mapping paths and key sequences from the original sample.
      This schema survives checkpoints separately from the template's contents, whose copy or load
      constructors may reorder fields. Reconstruction uses the recorded order for positional access.

    Operating Modes:
        The metadata can be created in two modes based on the `strict` flag:

        - Non-strict mode (`strict=False`, default): Only tensors are tracked. Primitives and
          other non-tensor data are ignored.
        - Strict mode (`strict=True`): All data types are tracked, including primitives.

    Equality Rules:
        For non-tensor data, metadata equality is strict - two samples are equal only if all parts
        are equal:
            sample(1) == sample(1)
            sample(1) != sample(2)
            sample(1, 1) != sample(1)

        For PyTorch tensors, equality is determined by rank (number of dimensions):
            # Same rank (equal metadata)
            sample(tensor(1)) == sample(tensor(1))
            sample(tensor(1)) == sample(tensor(2))
            sample(tensor(1, 1)) == sample(tensor(1, 7))
            sample(tensor(1, 4, 2)) == sample(tensor(2, 2, 4))

            # Different rank (different metadata)
            sample(tensor(1)) != sample(tensor(1, 1))
            sample(tensor(1, 1)) != sample(tensor(1, 1, 1))

        These rules ensure that samples differing in structure or tensor rank are treated as having
        different metadata, supporting the creation of distinct multi-graph representations.

    Key Concepts:
        - Dynamic Dimensions: Dimensions that vary across samples (e.g., sequence length in NLP).
          Marked as 'dim0', 'dim1', etc.
        - Batch Axes: Dimensions that scale proportionally with batch size. Marked as 'batch0',
          'batch1', etc. with associated multipliers.

    Example - Basic Usage:
        >>> inputs = {
        ...     "t": torch.randn(2, 3),
        ...     "values": (1, 2, 3, torch.randn(2, 2)),
        ...     "other": "abc",
        ... }
        >>> # Non-strict mode: only tensors tracked
        >>> SampleMetadata.from_inputs(inputs, strict=False)
        Tensors:
        ╒═══════════════╤═════════════════╤═════════╤═════════════╤═════════════╤═══════════════╕
        │ Access Path   │ Semantic Path   │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
        ╞═══════════════╪═════════════════╪═════════╪═════════════╪═════════════╪═══════════════╡
        │ t             │ t               │ [2, 3]  │ [2, 3]      │ [2, 3]      │ torch.float32 │
        ├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
        │ values[3]     │ ('values', 3)   │ [2, 2]  │ [2, 2]      │ [2, 2]      │ torch.float32 │
        ╘═══════════════╧═════════════════╧═════════╧═════════════╧═════════════╧═══════════════╛
        <BLANKLINE>
        >>> # Strict mode: all data tracked
        >>> SampleMetadata.from_inputs(inputs, strict=True)
        Tensors:
        ╒═══════════════╤═════════════════╤═════════╤═════════════╤═════════════╤═══════════════╕
        │ Access Path   │ Semantic Path   │ Shape   │ Min Shape   │ Max Shape   │ Dtype         │
        ╞═══════════════╪═════════════════╪═════════╪═════════════╪═════════════╪═══════════════╡
        │ t             │ t               │ [2, 3]  │ [2, 3]      │ [2, 3]      │ torch.float32 │
        ├───────────────┼─────────────────┼─────────┼─────────────┼─────────────┼───────────────┤
        │ values[3]     │ ('values', 3)   │ [2, 2]  │ [2, 2]      │ [2, 2]      │ torch.float32 │
        ╘═══════════════╧═════════════════╧═════════╧═════════════╧═════════════╧═══════════════╛
        Other:
        ╒═══════════════╤═════════════════╤═════════╕
        │ Access Path   │ Semantic Path   │ Value   │
        ╞═══════════════╪═════════════════╪═════════╡
        │ values[0]     │ ('values', 0)   │ 1       │
        ├───────────────┼─────────────────┼─────────┤
        │ values[1]     │ ('values', 1)   │ 2       │
        ├───────────────┼─────────────────┼─────────┤
        │ values[2]     │ ('values', 2)   │ 3       │
        ├───────────────┼─────────────────┼─────────┤
        │ other         │ other           │ abc     │
        ╘═══════════════╧═════════════════╧═════════╛
        <BLANKLINE>

    Example - Tensor Rank Equality:
        >>> s1 = SampleMetadata.from_inputs({"x": torch.randn(1, 2, 3)})
        >>> s2 = SampleMetadata.from_inputs({"x": torch.randn(2, 2, 3)})
        >>> s1 == s2  # Same rank, different shape
        True

    Note:
    1. The __init__ method should not be used directly. instead:
        - for inputs - use SampleMetadata.from_inputs(bound_arguments)
        - for outputs - use SampleMetadata.from_outputs(output)

    2. When a registered phase detector returns a phase, equality and hashing use that phase and
       strict non-tensor values instead of tensor metadata. Inputs with an adapter also match its
       structure and tensor layout.


    See Also:
        - TensorSpec: Underlying representation of individual tensors
        - Locator: Navigation mechanism for nested structures
        - sample_metadata_walkthrough.ipynb: Comprehensive tutorial on using SampleMetadata
    """

    _phase_detector: ClassVar[Callable[[dict[str, Any]], InputPhase | None] | None] = None
    # Defaults also apply to metadata loaded from older pickles. Paths contain no live tensors.
    _cached_graph_key: GraphKey | None = None
    _cached_output_paths: tuple[tuple[Locator, ...], tuple[tuple[int, Locator], ...]] | None = None

    def __init__(
        self,
        tensor_data: tuple[tuple[Locator, TensorSpec], ...],
        other_data: tuple[tuple[Locator, Any], ...],
        strict: bool = False,
        llm_phase: InputPhase | None = None,
        ordered_mappings: tuple[tuple[Locator, OrderedMappingMetadata], ...] = (),
        input_structures: InputStructures = (),
        container_types: tuple[tuple[Locator, type], ...] = (),
    ) -> None:
        """Create SampleMetadata from provided tensor data and other data.

        If strict is False, other data is empty i.e. everything except tensors is ignored.

        Args:
            tensor_data: Recorded tensor paths and specifications, in flat backend order.
            other_data: Recorded non-tensor leaves used for strict matching.
            strict: Whether non-tensor leaves participate in matching.
            llm_phase: Optional phase for legacy graph matching.
            container_types: Concrete input container subclasses used for graph selection.
            input_structures: Structure keys and tensor rules supplied by registered adapters.
            ordered_mappings: Key order and tensor attribute aliases captured before template creation.
                Used for reconstruction without changing existing graph equality or hashing rules.
        """
        self._input_structures = input_structures
        self._container_types = container_types
        self._tensor_data = tensor_data
        self._other_data = other_data
        self._strict = strict
        self._llm_phase = llm_phase
        self._ordered_mappings = ordered_mappings

    @classmethod
    def register_phase_detector(cls, detector: Callable[[dict[str, Any]], InputPhase | None]) -> None:
        """Register the optional integration's phase detection policy.

        Args:
            detector: Function mapping normalized inputs to a phase or None.
        """
        cls._phase_detector = detector

    def __str__(self) -> str:
        """Convert sample metadata to string."""
        return self.describe(InfoLevel.SHORT)

    def __repr__(self):
        """Return representation of metadata."""
        return self.describe(InfoLevel.FULL)

    def __eq__(self, __value: object) -> bool:
        """Equality operator.

        Args:
            __value: Other object to compare with this metadata.

        Returns:
            True when the other metadata selects the same recorded input graph.
        """
        if not isinstance(__value, type(self)):
            return False

        return self.graph_key == __value.graph_key

    def __hash__(self) -> int:
        """Compute hash of sample metadata.

        Returns:
            Hash based on graph selection metadata.
        """
        return hash(self.graph_key)

    @property
    def graph_key(self) -> GraphKey:
        """Reuse the recorded paths and ranks while shape bounds grow across calls.

        Returns:
            The lookup key for this graph, including any strict values.
        """
        if self._cached_graph_key is not None:
            return self._cached_graph_key
        structures = _input_structure_key(self.input_structures)
        ranks = ((locator, len(spec.shape)) for locator, spec in self._tensor_data)
        key = GraphKey(
            self._llm_phase,
            self.container_types,
            structures,
            frozenset(ranks) if self._llm_phase is None or structures else frozenset(),
            dict(self._other_data),
        )
        # Dynamo cannot replay an attribute write containing frozensets across a graph break.
        if not torch.compiler.is_compiling():
            self._cached_graph_key = key
        return key

    @staticmethod
    def detect_phase(inputs: dict[str, Any]) -> InputPhase | None:
        """Apply the registered generation phase detector during recording and dispatch.

        Args:
            inputs: Normalized forward arguments.

        Returns:
            The detected phase or None when phase matching is inactive.
        """
        detector = SampleMetadata._phase_detector
        return detector(inputs) if detector is not None else None

    def detected_dynamic_axis(self) -> bool:
        """Check if dynamic axes are detected in the metadata."""
        return any(ts.has_dynamic_axis() or ts.has_batch_axis() for ts in self.tensor_specs)

    @property
    def llm_phase(self) -> Literal["prefill", "decode", ""]:
        """Get LLM graph type."""
        if self._llm_phase is None:
            return ""
        return self._llm_phase

    @property
    def other_data(self) -> tuple[tuple[Locator, Any], ...]:
        """Get list of other data."""
        return self._other_data

    @property
    def ordered_mappings(self) -> tuple[tuple[Locator, OrderedMappingMetadata], ...]:
        """Return ordered mapping metadata, upgrading older pickled fields when necessary.

        Returns:
            Recorded mapping paths with their key order and tensor attribute relationships.
        """
        recorded = getattr(self, "_ordered_mappings", None)
        if recorded is not None:
            return recorded
        return _ordered_mappings_from_legacy(
            getattr(self, "_ordered_mapping_keys", ()),
            getattr(self, "_ordered_mapping_tensor_aliases", ()),
        )

    @property
    def container_types(self) -> frozenset[tuple[Locator, type]]:
        """Return concrete container subclasses independently of traversal order.

        Returns:
            Input container paths and types, or an empty set for older metadata.
        """
        return frozenset(getattr(self, "_container_types", ()))

    @property
    def input_structures(self) -> InputStructures:
        """Return the recorded adapter metadata.

        Returns:
            Adapter metadata, or an empty tuple for older checkpoints.
        """
        return getattr(self, "_input_structures", ())

    @cached_property
    def input_tensor_rules(self) -> dict[Locator, tuple[TensorInputRule, int]]:
        """Index tensor rules and scope group identifiers to each input object.

        Returns:
            The rule and graph-wide group identifier for each adapted tensor path.
        """
        return _index_input_tensor_rules(self.input_structures)

    @property
    def strict(self) -> bool:
        """Return whether non-tensor leaves are included in this metadata."""
        return self._strict

    @property
    def tensor_data(self) -> tuple[tuple[Locator, TensorSpec], ...]:
        """Get list of tensor data."""
        return self._tensor_data

    @property
    def tensor_specs(self) -> list[TensorSpec]:
        """Get list of tensor specs."""
        return [ts for _, ts in self._tensor_data]

    def flatten_tensors(self, value: Any) -> tuple[torch.Tensor, ...]:
        """Read tensor references in the stable order recorded by this metadata.

        Export and inference must use the same recorded paths, rather than rediscovering leaves from
        each runtime value. Otherwise a tensor can be passed to the wrong compiled input or shape rule.

        Top-level indexed paths use a prepared itemgetter; nested and attribute paths retain locator
        traversal. Neither path copies tensor data, so cost depends on path count and depth, not tensor size.
        """
        getter = self._top_level_tensor_itemgetter
        if getter is None:
            tensors = tuple(locator.get_value(value) for locator, _ in self._tensor_data)
        elif len(self._tensor_data) == 1:
            tensors = (getter(value),)
        else:
            tensors = getter(value)
        for (locator, _), tensor in zip(self._tensor_data, tensors, strict=True):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"Recorded tensor path {locator} resolved to {type(tensor).__name__}, not a tensor.")
        return cast(tuple[torch.Tensor, ...], tensors)

    def unflatten_tensors(
        self,
        tensors: Any,
        template: Any,
        preserved_values: tuple[tuple[Locator, Any], ...] = (),
    ) -> Any:
        """Rebuild the structure, preserving explicitly supplied values by identity.

        Flat backend results do not describe Python containers or input/output object identity.
        The template supplies container types and contents; recorded mapping schema supplies key order,
        even if copying or checkpoint loading reordered the template. Preserved values let mutation handling return a
        caller-owned cache object instead of a copy; the caller must apply its state changes first.
        Preserved paths take precedence over tensor replacements beneath them.
        Containers and non-tensor data are deep-copied to isolate calls; tensor data is not copied.
        This adds Python work on each output restoration, including ordinary tensor outputs.
        The cost depends on the template structure and the number of replacements and preserved paths.

        Args:
            tensors: Tensor values ordered as recorded in this metadata.
            template: Structure to rebuild with the supplied tensor values.
            preserved_values: Objects whose identities should be retained in the copy.

        Returns:
            The reconstructed value with supplied tensors installed at the recorded paths.
        """
        if len(self._tensor_data) == 1 and isinstance(tensors, torch.Tensor):
            tensors = (tensors,)
        else:
            tensors = tuple(tensors)
        if len(tensors) != len(self._tensor_data):
            raise ValueError(f"Expected {len(self._tensor_data)} tensors, got {len(tensors)}.")

        for (locator, _), tensor in zip(self._tensor_data, tensors, strict=True):
            if not isinstance(tensor, torch.Tensor):
                raise TypeError(f"Recorded tensor path {locator} received {type(tensor).__name__}, not a tensor.")

        # Every slot is replaced, so a plain tensor tuple needs neither a copied template nor
        # grouped locator replacements. Check the recorded order once; matching counts alone
        # would lose constants or put tensors in the wrong slots. Tuple subclasses keep their
        # existing reconstruction, including named-tuple fields and custom instance state.
        if (
            type(template) is tuple
            and not preserved_values
            and len(template) == len(tensors)
            and self._is_flat_tensor_sequence
        ):
            return tensors

        output_paths = self._output_paths(tuple(locator for locator, _ in preserved_values))
        tensor_memo = {}
        for _, locator in output_paths:
            current_value = locator.get_value(template)
            if isinstance(current_value, torch.Tensor):
                tensor_memo[id(current_value)] = current_value
        result = _copy_preserving_mapping_order(template, tensor_memo, self.ordered_mappings)

        tensor_replacements = ((locator, tensors[index]) for index, locator in output_paths)
        return Locator.set_values(result, (*preserved_values, *tensor_replacements))

    def without_tensors(self, value: Any, preserved_values: tuple[Any, ...] = ()) -> Any:
        """Copy a structure while replacing tensors and explicitly preserved values with ``None``.

        The template retains Python structure without keeping sample tensor storage alive or invoking
        tensor-subclass copy behavior. Preserved objects are supplied from the current call at restoration.
        Ordered-container key sequences come from this metadata rather than from copied template contents.

        Args:
            value: Recorded structure to copy without tensors.
            preserved_values: Objects whose identities should be retained in the copy.

        Returns:
            A copy with recorded tensors replaced by None.
        """
        memo = {id(tensor): None for tensor in self.flatten_tensors(value)}
        memo.update({id(preserved): None for preserved in preserved_values})
        return _copy_preserving_mapping_order(value, memo, self.ordered_mappings)

    @staticmethod
    def from_inputs(inputs: dict[str, Any], strict: bool = False, batch_size: int | None = None) -> "SampleMetadata":
        """Create SampleMetadata from inputs keyed by forward parameter name.

        If strict is True, then other data is also included.

        Args:
            inputs: Normalized forward arguments used to record the input structure.
            strict: Whether to include non-tensor values in graph matching.
            batch_size: Logical batch size associated with the sample.

        Returns:
            Metadata describing the recorded input call.

        Raises:
            AITuneUserInputError: Input adapters declare conflicting rules for one tensor path.
        """
        effective_batch_size = cast(int | float, batch_size or global_context.get(BATCH_SIZE_KEY, float("nan")))
        # Capture containers during the leaf walk. Resolve all adapter rules before inferring
        # batch axes, including rules on empty containers and on aliased sibling paths.
        containers: list[tuple[Locator, object]] = []
        leaves = list(Locator.find_leaves(inputs, containers=containers))
        structures, container_types = _input_structure(containers)
        tensor_rules = _index_input_tensor_rules(structures)
        tensor_data, other_data = [], []
        for locator, value in leaves:
            if torch.is_tensor(value):
                entry = tensor_rules.get(locator)
                non_batch_axis = entry[0].axis if entry is not None else None
                tensor_data.append((
                    locator,
                    TensorSpec.from_tensor(value, effective_batch_size, non_batch_axis=non_batch_axis),
                ))
            elif strict:
                other_data.append((locator, value))

        return SampleMetadata(
            tuple(tensor_data),
            tuple(other_data),
            strict,
            SampleMetadata.detect_phase(inputs),
            input_structures=structures,
            container_types=container_types,
            ordered_mappings=_capture_ordered_mappings(containers),
        )

    @staticmethod
    def from_outputs(output: Any, strict: bool = False, batch_size: int | None = None) -> "SampleMetadata":
        """Create SampleMetadata from outputs.

        If strict is True, then other data is also included.
        """
        effective_batch_size = cast(int | float, batch_size or global_context.get(BATCH_SIZE_KEY, float("nan")))
        tensor_data, other_data = [], []
        for locator, value in Locator.find_leaves(output, is_output=True):
            if torch.is_tensor(value):
                tensor_data.append((locator, TensorSpec.from_tensor(value, effective_batch_size)))
            elif strict:
                other_data.append((locator, value))
        return SampleMetadata(
            tuple(tensor_data),
            tuple(other_data),
            strict,
            llm_phase=None,
            ordered_mappings=_capture_ordered_mappings(Locator.find_nodes(output, is_output=True)),
        )

    @staticmethod
    def from_dict(data: dict) -> "SampleMetadata":
        """Create SampleMetadata from dictionary.

        Args:
            data: Dictionary containing serialized metadata

        Returns:
            A SampleMetadata instance
        """
        return SampleMetadata(
            pickle.loads(data["tensor_data"]),
            pickle.loads(data["other_data"]),
            data["strict"],
            data["llm_phase"],
            input_structures=pickle.loads(data["input_structures"]) if "input_structures" in data else (),
            container_types=pickle.loads(data["container_types"]) if "container_types" in data else (),
            ordered_mappings=pickle.loads(data["ordered_mappings"])
            if "ordered_mappings" in data
            else _ordered_mappings_from_legacy(
                pickle.loads(data["ordered_mapping_keys"]) if "ordered_mapping_keys" in data else (),
                pickle.loads(data["ordered_mapping_tensor_aliases"])
                if "ordered_mapping_tensor_aliases" in data
                else (),
            ),
        )

    def to_dict(self) -> dict:
        """Convert sample metadata to a serializable dictionary.

        Returns:
            A dictionary representation of the metadata that can be serialized.
        """
        return {
            "tensor_data": pickle.dumps(self._tensor_data),
            "other_data": pickle.dumps(self._other_data),
            "strict": self._strict,
            "llm_phase": self._llm_phase,
            "input_structures": pickle.dumps(self.input_structures),
            "container_types": pickle.dumps(tuple(self.container_types)),
            "ordered_mappings": pickle.dumps(self.ordered_mappings),
        }

    def to_json_dict(self) -> dict:
        """Convert sample metadata to a JSON-serializable dictionary.

        Returns:
            A dictionary representation safe for ``json.dumps``.
        """
        tensor_data = []
        for locator, ts in self._tensor_data:
            tensor_data.append({
                "access_path": locator.display_path,
                "semantic_path": locator.path,
                "shape": ts.shape,
                "min_shape": ts.min_shape,
                "max_shape": ts.max_shape,
                "dtype": ts.dtype,
            })
        other_data = [
            {
                "access_path": locator.display_path,
                "semantic_path": locator.path,
                "value": value,
            }
            for locator, value in self._other_data
        ]
        return json_serialize({
            "tensor_data": tensor_data,
            "other_data": other_data,
            "strict": self._strict,
            "llm_phase": self._llm_phase,
            "ordered_mappings": [
                {
                    "access_path": locator.display_path,
                    "semantic_path": locator.path,
                    "keys": metadata.keys,
                    "tensor_alias_attributes": metadata.tensor_alias_attributes,
                }
                for locator, metadata in self.ordered_mappings
            ],
        })

    def describe(self, info_level: InfoLevel = InfoLevel.FULL) -> str:
        """Get information describing sample metadata."""
        tensors, tensor_header = [], []
        for locator, ts in self._tensor_data:
            access_path = locator.display_path
            if info_level == InfoLevel.SHORT:
                tensors.append(access_path)
            elif info_level == InfoLevel.MEDIUM:
                tensor_header = ["Access Path", "Semantic Path", "Shape"]
                tensors.append((access_path, str(locator.path), ts.shape))
            elif info_level == InfoLevel.FULL:
                tensor_header = ["Access Path", "Semantic Path", "Shape", "Min Shape", "Max Shape", "Dtype"]
                tensors.append((access_path, str(locator.path), ts.shape, ts.min_shape, ts.max_shape, ts.dtype))

        others, other_header = [], []
        for locator, value in self._other_data:
            access_path = locator.display_path
            if info_level == InfoLevel.SHORT:
                others.append(f"{access_path}={value}")
            else:
                other_header = ["Access Path", "Semantic Path", "Value"]
                others.append((access_path, str(locator.path), str(value)))

        if info_level == InfoLevel.SHORT:
            result = "Tensors: " + ", ".join(tensors)
            if others:
                result += " Others: " + ", ".join(others)
        else:
            tbl_fmt = "simple" if info_level == InfoLevel.MEDIUM else "fancy_grid"
            result = "Tensors:\n" + tabulate(tensors, headers=tensor_header, tablefmt=tbl_fmt) + "\n"
            if others:
                result += "Other:\n" + tabulate(others, headers=other_header, tablefmt=tbl_fmt) + "\n"

        return result

    def make_batch(self, inputs: dict[str, Any], batch_size: int) -> dict[str, Any]:
        """Extrapolate all tensors in forward inputs to the specified batch size.

        Args:
            inputs: Inputs keyed by forward parameter name
            batch_size: Batch size

        Returns:
            Bound inputs with all tensors having the specified batch size
        """
        inputs = copy.deepcopy(inputs)
        for locator, tensor_spec in self._tensor_data:
            tensor = cast(torch.Tensor, locator.get_value(inputs))
            inputs = cast(dict[str, Any], locator.set_value(inputs, batch_tensor(tensor, tensor_spec, batch_size)))

        return inputs

    def update_shapes_seen(self, other: "SampleMetadata"):
        """Update shapes seen from other SampleMetadata."""
        tensor_data = dict(self._tensor_data)
        other_tensor_data = dict(other._tensor_data)
        if tensor_data != other_tensor_data:
            raise ValueError(
                f"Cannot update shapes seen, because tensor data is different, {self.describe(InfoLevel.FULL)} != {other.describe(InfoLevel.FULL)}"
            )
        for locator, tensor_spec in tensor_data.items():
            tensor_spec.update_shapes_seen(other_tensor_data[locator])

    def update_max_batch_size(self, max_batch_size: int) -> None:
        """Extend known batch-axis bounds without creating tensors.

        Batch-axis multipliers determine each dimension's maximum size. Existing
        bounds are preserved, and dimensions without a known batch relationship
        remain unchanged.
        """
        for _, tensor_spec in self._tensor_data:
            for axis, multiplier in tensor_spec.get_batch_axis_multipliers().items():
                tensor_spec.max_shape[axis] = max(tensor_spec.max_shape[axis], max_batch_size * multiplier)

    def has_batch_axis(self) -> bool:
        """Check if metadata has batch axis."""
        return all(tensor_spec.has_batch_axis() for tensor_spec in self.tensor_specs)

    def _hash_other_data(self) -> int:
        """Compute an order-independent hash for non-tensor data."""
        return hash(frozenset((locator, _hash_value(value)) for locator, value in self._other_data))

    def _output_paths(self, preserved: tuple[Locator, ...]) -> tuple[tuple[int, Locator], ...]:
        """Skip tensor slots already restored through caller-owned aliases.

        A graph usually returns the same cache paths every time. Keep one layout
        per output spec, replacing it if another caller preserves different paths.

        Args:
            preserved: Paths restored directly from caller-owned objects.

        Returns:
            Flat tensor indices and paths that still need to be populated.
        """
        cached = self._cached_output_paths
        if cached is not None and cached[0] == preserved:
            return cached[1]
        paths = tuple(
            (index, locator)
            for index, (locator, _) in enumerate(self._tensor_data)
            if not any(alias.is_prefix_of(locator) for alias in preserved)
        )
        self._cached_output_paths = preserved, paths
        return paths

    @cached_property
    def _top_level_tensor_itemgetter(self) -> itemgetter | None:
        """Cache an itemgetter when all recorded tensors are at top-level indices or keys.

        The getter reads tensors in recorded order and holds no sample values. Checkpoints store
        the locators, which are used to rebuild the getter on first use after loading.
        """
        # itemgetter requires at least one index or key and reads directly from the root object
        # using value[index_or_key]. A root tensor has an empty path. Nested paths and attribute
        # access also require the general locator path, so one such tensor rules out the shortcut.
        if not self._tensor_data or any(
            locator.depth != 1 or next(locator.path_iter())[1] not in (ObjectType.SEQUENCE, ObjectType.DICT)
            for locator, _ in self._tensor_data
        ):
            return None
        # Each locator has exactly one step, so accessor_at(0) is the index or key on the root.
        return itemgetter(*(locator.accessor_at(0) for locator, _ in self._tensor_data))

    @cached_property
    def _is_flat_tensor_sequence(self) -> bool:
        """Whether tensor paths cover consecutive top-level sequence slots in recorded order.

        Paths remain fixed when shape observations change. Lazy preparation also supports metadata
        restored from older checkpoints without adding a required serialized field or retaining tensors.
        """
        return bool(self._tensor_data) and all(
            tuple(locator.path_iter()) == ((index, ObjectType.SEQUENCE),)
            for index, (locator, _) in enumerate(self._tensor_data)
        )


def batch_tensor(tensor: torch.Tensor, tensor_spec: TensorSpec, batch_size: int) -> torch.Tensor:
    """Batch tensor so that instead of its own batch size it uses specified batch size.

    Args:
        tensor: Tensor to batch
        tensor_spec: Metadata to batch tensor according to
        batch_size: Batch size

    Returns:
        Tensor of specified batch size
    """
    if not tensor_spec.get_batch_axis_multipliers():
        return tensor  # no batch axes, return tensors unchanged

    for axis, multiplier in tensor_spec.get_batch_axis_multipliers().items():
        effective_batch_size = multiplier * batch_size
        if tensor.shape[axis] > effective_batch_size:
            # Slice the tensor along this axis to match the effective batch size e.g. [:, :bs, :]
            slice_indices = [slice(None)] * len(tensor.shape)
            slice_indices[axis] = slice(effective_batch_size)
            tensor = tensor[tuple(slice_indices)]
        elif tensor.shape[axis] < effective_batch_size:
            # Slice the tensor along this axis to have only 1 element e.g. [:, :1, :]
            slice_indices = [slice(None)] * len(tensor.shape)
            slice_indices[axis] = slice(1)
            tensor = tensor[tuple(slice_indices)]
            # Repeat the tensor along this axis to match the effective batch size
            repeat_indices = [1] * len(tensor.shape)
            repeat_indices[axis] = effective_batch_size
            tensor = tensor.repeat(repeat_indices)
    return tensor


def _input_structure_key(
    structures: InputStructures,
) -> frozenset[tuple[Locator, str, StructureData, frozenset[TensorInputRule]]]:
    """Compare adapter rules by path and content while preserving their recorded order for replay.

    Args:
        structures: Adapter descriptions in traversal order.

    Returns:
        An order-independent key that preserves each adapter's structure and complete rules.
    """
    if not structures:
        return frozenset()
    return frozenset((locator, name, structure, frozenset(rules)) for locator, name, structure, rules in structures)


def _index_input_tensor_rules(structures: InputStructures) -> dict[Locator, tuple[TensorInputRule, int]]:
    """Resolve adapter-local groups before comparing rules for the same tensor path.

    Args:
        structures: Adapter descriptions from recording or a checkpoint.

    Returns:
        Each tensor path's rule and graph-wide group identifier.

    Raises:
        AITuneUserInputError: A path has conflicting rules or belongs to multiple groups.
    """
    groups: dict[tuple[int, int], int] = {}
    tensor_rules = {}
    for index, (_, name, _, rules) in enumerate(structures):
        for rule in rules:
            group = groups.setdefault((index, rule.group), len(groups))
            entry = (rule, group)
            previous = tensor_rules.setdefault(rule.locator, entry)
            if previous != entry:
                raise AITuneUserInputError(
                    f"Input adapter {name!r} declares a conflicting rule for {rule.locator}. "
                    "Define the tensor path in one adapter with a single axis and group."
                )
    return tensor_rules


def _copy_preserving_mapping_order(
    value: Any,
    memo: dict[int, Any],
    ordered_mappings: tuple[tuple[Locator, OrderedMappingMetadata], ...],
) -> Any:
    """Deep-copy a structure while retaining the order of its traversable ordered mappings.

    Transformers ModelOutput is an OrderedDict whose copy protocol calls its constructor. When
    tensor fields become None, that constructor omits them but retains nested tuples such as
    hidden_states. Deepcopy subsequently reinserts the omitted keys after those tuples, changing
    positional access even though named access still works. Copying that template can reorder it again.

    Restore recorded key order after each copy, including mappings nested in Locator-supported
    containers and objects. Metadata captured before removing tensors remains authoritative even if
    checkpoint loading has reordered the template. The deepcopy memo identifies the copied mappings
    without reconstructing their classes or attributes again, retaining existing alias and tensor behavior.
    Objects replaced by None or returned unchanged by a custom copy hook need no repair.

    Args:
        value: Source structure to copy; the recorded schema controls ordered-mapping key order.
        memo: Deepcopy memo containing tensor or preserved-object replacements. Deepcopy adds
            copied objects to this dictionary; order repair uses those entries from the same call.
        ordered_mappings: Original mapping metadata. Mappings absent from this schema retain their
            source order, including for older metadata.

    Returns:
        The copied structure with recorded key order restored in its traversable OrderedDict objects.
        Memo replacements and objects returned unchanged by copy hooks retain their supplied identity.
    """
    result = copy.deepcopy(value, memo)
    recorded_mappings = dict(ordered_mappings)
    repaired = set()
    for locator, original in Locator.find_nodes(value):
        if not isinstance(original, OrderedDict) or id(original) in repaired:
            continue
        repaired.add(id(original))
        copied = memo.get(id(original))
        if isinstance(copied, OrderedDict) and copied is not original:
            metadata = recorded_mappings.get(locator)
            keys = metadata.keys if metadata is not None else tuple(original.keys())
            for key in keys:
                OrderedDict.move_to_end(copied, key)
    return result


def _capture_ordered_mappings(
    nodes: Iterable[tuple[Locator, object]],
) -> tuple[tuple[Locator, OrderedMappingMetadata], ...]:
    """Capture order and tensor attribute relationships together before template creation.

    Args:
        nodes: Paths and values from traversal of the original inputs or outputs.

    Returns:
        Each mapping path with its original key order and known tensor attribute aliases.
    """
    mappings = []
    for locator, node in nodes:
        if isinstance(node, OrderedDict):
            aliases = tuple(
                name
                for name, attribute in vars(node).items()
                if isinstance(attribute, torch.Tensor) and name in node and attribute is node[name]
            )
            mappings.append((locator, OrderedMappingMetadata(tuple(node.keys()), aliases)))
    return tuple(mappings)


def _ordered_mappings_from_legacy(
    keys: tuple[tuple[Locator, tuple[Any, ...]], ...],
    aliases: tuple[tuple[Locator, tuple[str, ...]], ...],
) -> tuple[tuple[Locator, OrderedMappingMetadata], ...]:
    """Combine older parallel checkpoint fields without inventing unknown alias relationships.

    Args:
        keys: Recorded mapping paths and key orders.
        aliases: Recorded tensor attribute aliases, absent from the oldest checkpoints.

    Returns:
        Unified metadata with None for mappings whose alias information was not recorded.
    """
    alias_by_path = dict(aliases)
    return tuple((locator, OrderedMappingMetadata(order, alias_by_path.get(locator))) for locator, order in keys)
