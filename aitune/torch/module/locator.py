# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Locator for an object in a nested structure."""

import dataclasses
import inspect
import itertools
from collections import OrderedDict, UserDict
from collections.abc import Callable, Generator, Iterable, Iterator
from enum import IntEnum
from functools import cache, cached_property
from types import MemberDescriptorType
from typing import Any, ClassVar, cast

import torch

StructureData = bool | int | float | str | None | tuple["StructureData", ...]


@dataclasses.dataclass(frozen=True)
class TensorInputRule:
    """Describe a tensor at its absolute input locator.

    An axis and group identify a shared non-batch dimension within this object.
    Set infer_shape_only for leaves that do not yet have their initialized rank.
    An explicit shape for that path requires a recorded input with the flag cleared.
    """

    locator: "Locator"
    axis: int | None = None
    group: int = 0
    contiguous: bool = False
    infer_shape_only: bool = False


@dataclasses.dataclass(frozen=True, slots=True)
class AdapterDispatch:
    """Tensor-free graph identity for a fully described input subtree."""

    structure: StructureData
    rules: frozenset[TensorInputRule]
    ranks: frozenset[tuple["Locator", int]]


@dataclasses.dataclass(frozen=True)
class InputAdapter:
    """Describe changing input structure and replay structural changes in place.

    Use a stable name for checkpoint replay. Return immutable, tensor-free data
    from the metadata and effect callbacks. Supply all three effect callbacks,
    or none if forward never creates new paths.

    Give each tensor path one rule. A nested adapter must leave paths already
    described by its parent to that parent. Group numbers are local to each
    adapted input, so matching numbers across adapters identify separate groups.

    For dispatch only, tensor_values may return every visible tensor in rule order
    when the adapter describes the entire subtree. An adapter that can collect
    structure and ranks together may instead supply dispatch. Both shortcuts
    must match full recording and return None for extra state,
    nested adapters or container subclasses that require ordinary traversal.

    private_tensor_fields opts specific tensor attributes into traversal for
    this concrete type. refresh derives Python metadata from current tensors
    after export reconstruction and after replaying a recorded effect.
    """

    name: str
    describe: Callable[["Locator", Any], tuple[StructureData, tuple[TensorInputRule, ...]]]
    snapshot: Callable[[Any], StructureData] | None = None
    effect: Callable[[Any, StructureData], StructureData] | None = None
    replay: Callable[[Any, StructureData], None] | None = None
    tensor_values: Callable[[Any], tuple[torch.Tensor, ...] | None] | None = None
    dispatch: Callable[["Locator", Any], AdapterDispatch | None] | None = None
    private_tensor_fields: tuple[str, ...] = ()
    refresh: Callable[[Any], None] | None = None

    def __post_init__(self) -> None:
        """Require a complete effect contract.

        Raises:
            ValueError: Only some of the structure effect callbacks were provided.
        """
        callbacks = (self.snapshot, self.effect, self.replay)
        if any(callbacks) and not all(callbacks):
            raise ValueError("An input adapter must supply snapshot, effect, and replay together.")


class ObjectType(IntEnum):
    """Object type."""

    SEQUENCE = 0
    DICT = 1
    DATACLASS = 2
    USER_TYPE = 3


_ATTRIBUTE_ACCESS = (ObjectType.DATACLASS, ObjectType.USER_TYPE)


class Locator:
    """A path-based locator for navigating and manipulating nested data structures.

    The Locator class provides mechanisms to identify and access elements (such as Python primitives,
    torch tensors, etc.) within nested structures—including sequences, dictionaries, dataclasses,
    and custom user types. It maintains a path that traverses the structure, allowing retrieval
    and mutation of values at those paths, as well as traversing nested contents and supporting
    custom types.

    The access path is stored as a sequence of (accessor, ObjectType) tuples. The accessor is either
    an integer index (for sequences) or a string key/attribute name (for dicts, dataclasses,
    or user types).

    The primary entry point for this class is the `find_leaves` method, which yields all leaves
    found within a nested structure.

    Registered types can keep ordinary traversal tensor-only while exposing selected non-tensor fields
    to mutation capture. For example, a cache's is_initialized flag must be restored after lazy
    initialization, but does not belong in its ordinary tensor metadata. Call find_leaves with
    include_mutation_fields=True to include those registered fields.

    Attributes:
        _user_types: Class-level dict of registered user-defined types that should be traversed like dataclasses.
        If the value is True, only tensors are returned, otherwise all objects are returned.
        _mutation_fields: Non-tensor leaf names per concrete registered type, included only when requested.
        _ignored_types: Class-level set of types that should not be traversed nor returned by find_leaves.

    """

    _user_types: ClassVar[dict[type, bool]] = dict[type, bool]()
    _mutation_fields: ClassVar[dict[type, frozenset[str]]] = {}
    _ignored_types: ClassVar[set[type]] = set()
    _ignore_conditions: ClassVar[dict[type, Callable[[Any], bool]]] = {}
    _input_adapters: ClassVar[dict[type, InputAdapter]] = {}

    def __init__(self, access_path: tuple[tuple[int | str, ObjectType], ...], is_output: bool = False):
        """Initialize the locator.

        Args:
            access_path: Tuple of (accessor, ObjectType) tuples defining the path
                through a nested structure. The accessor is an int for sequences
                or a str for dicts/dataclasses/user types.
            is_output: Whether the locator points into forward outputs.
        """
        self._access_path = access_path  # make it immutable
        self._is_output = is_output

    @property
    def depth(self) -> int:
        """Get the depth of the locator."""
        return len(self._access_path)

    @property
    def leaf_name(self) -> int | str:
        """Get the leaf of the locator."""
        return self._access_path[-1][0]

    @property
    def root_name(self) -> int | str:
        """Get the root of the locator."""
        return self._access_path[0][0] if self._access_path else ""

    @property
    def path(self) -> int | str | tuple[int | str, ...]:
        """Get the semantic path, without the container types in the access path. Example ``("inputs", "tokens", 0)``."""
        accessors = tuple(accessor for accessor, _ in self._access_path)
        return accessors[0] if len(accessors) == 1 else accessors

    def accessor_at(self, index: int) -> int | str:
        """Get the accessor at the given index."""
        return self._access_path[index][0]

    def path_iter(self):
        """Yield (accessor, ObjectType) tuples for each step in the path."""
        return iter(self._access_path)

    def is_prefix_of(self, other: "Locator") -> bool:
        """Return whether this path contains ``other``."""
        return self._access_path == other._access_path[: self.depth]

    @cached_property
    def display_path(self) -> str:
        """Format the locator as a Python-like access path."""
        result = "output" if self._is_output else ""
        for index, (accessor, obj_type) in enumerate(self._access_path):
            is_forward_parameter = (
                not self._is_output and index == 0 and isinstance(accessor, str) and accessor.isidentifier()
            )
            if obj_type == ObjectType.DATACLASS or obj_type == ObjectType.USER_TYPE:
                result += f".{accessor}"
            elif is_forward_parameter:
                result = str(accessor)
            elif obj_type == ObjectType.SEQUENCE:
                result += f"[{accessor}]"
            elif obj_type == ObjectType.DICT:
                result += f'["{accessor}"]' if isinstance(accessor, str) else f"[{accessor}]"
        return result

    def __eq__(self, value: object, /) -> bool:
        """Equality operator."""
        if not isinstance(value, Locator):
            return False
        return self._access_path == value._access_path

    def __hash__(self) -> int:
        """Hash of the locator."""
        return hash(self._access_path)

    def __repr__(self):
        """Representation of the locator."""
        return self.__str__()

    def __str__(self):
        """String representation of the locator."""
        return self.display_path

    def get_value(self, obj: object) -> object:
        """Get the value of the locator."""
        current = cast(Any, obj)
        for accessor, obj_type in self._access_path:
            if obj_type in _ATTRIBUTE_ACCESS:
                current = getattr(current, cast(str, accessor))
            else:
                current = current[accessor]

        return current

    def set_value(self, obj: object, value: object) -> object:
        """Set the value of the locator."""
        if not self._access_path:
            return value
        parent = self._parent
        container = cast(Any, parent.get_value(obj))
        accessor, obj_type = self._access_path[-1]
        if obj_type in _ATTRIBUTE_ACCESS:
            setattr(container, cast(str, accessor), value)
        elif isinstance(container, tuple):
            items = list(container)
            items[cast(int, accessor)] = value
            updated = type(container)(*items) if hasattr(container, "_fields") else type(container)(items)
            return parent.set_value(obj, updated)
        elif not self._is_output and isinstance(container, (dict, list, UserDict)):
            self._store_input_item(container, accessor, value)
        else:
            container[accessor] = value
        return obj

    @cached_property
    def _parent(self) -> "Locator":
        """Resolve the current caller's container on each assignment.

        Returns:
            The path to the parent, without retaining its value.
        """
        return Locator(self._access_path[:-1], self._is_output)

    @staticmethod
    def set_values(obj: object, replacements: Iterable[tuple["Locator", object]]) -> object:
        """Replace values in mutable containers and rebuild each affected tuple once.

        Replacing a parent takes precedence over replacements beneath it. Grouping shared paths avoids
        repeatedly rebuilding large or nested tuples, but adds Python overhead for small mutable containers.
        """
        return Locator._set_values_at_depth(obj, tuple(replacements), 0)

    @staticmethod
    def _store_input_item(container: dict | list | UserDict, key: int | str, value: object) -> None:
        """Restore the stored value without running the module's assignment transformation twice.

        Args:
            container: Caller-owned input container.
            key: Recorded item key or storage index.
            value: Value after the original assignment.
        """
        storage = container.data if isinstance(container, UserDict) else container
        if isinstance(storage, list):
            list.__setitem__(storage, cast(int, key), value)
        elif isinstance(storage, OrderedDict):
            # OrderedDict also maintains a linked list of keys when forward adds an entry.
            OrderedDict.__setitem__(storage, key, value)
        else:
            dict.__setitem__(storage, key, value)

    @staticmethod
    def _set_values_at_depth(
        current: object,
        replacements: tuple[tuple["Locator", object], ...],
        depth: int,
    ) -> object:
        """Apply replacements below one container."""
        for locator, value in replacements:
            if locator.depth == depth:
                return value

        children: dict[tuple[int | str, ObjectType], list[tuple[Locator, object]]] = {}
        for locator, value in replacements:
            step = locator._access_path[depth]
            children.setdefault(step, []).append((locator, value))

        tuple_items = list(current) if isinstance(current, tuple) else None
        target = current if tuple_items is None else tuple_items
        for (accessor, obj_type), child_replacements in children.items():
            child = Locator._get_child(target, accessor, obj_type)
            child = Locator._set_values_at_depth(child, tuple(child_replacements), depth + 1)
            Locator._set_child(target, accessor, obj_type, child)

        if tuple_items is None:
            return current
        tuple_type = type(cast(tuple, current))
        return tuple_type(*tuple_items) if hasattr(current, "_fields") else tuple_type(tuple_items)

    @staticmethod
    def _get_child(container: object, accessor: int | str, obj_type: ObjectType) -> object:
        """Read a child using its recorded access kind."""
        if obj_type == ObjectType.DATACLASS or obj_type == ObjectType.USER_TYPE:
            return getattr(container, cast(str, accessor))
        return container[accessor]  # type: ignore[index]

    @staticmethod
    def _set_child(container: object, accessor: int | str, obj_type: ObjectType, value: object) -> None:
        """Update a child using its recorded access kind."""
        if obj_type == ObjectType.DATACLASS or obj_type == ObjectType.USER_TYPE:
            setattr(container, cast(str, accessor), value)
        else:
            container[accessor] = value  # type: ignore[index]

    @staticmethod
    def _iter_sequence(current: list | tuple):
        """Iterate over a sequence.

        Args:
            current: The sequence to iterate.

        Yields:
            Tuple of (accessor, value, object_type).
        """
        for idx, value in enumerate(current):
            yield idx, value, ObjectType.SEQUENCE

    @staticmethod
    def _iter_dict(current: dict | UserDict):
        """Iterate over a dictionary.

        Args:
            current: The dictionary to iterate.

        Yields:
            Tuple of (accessor, value, object_type).
        """
        for key, value in current.items():
            yield key, value, ObjectType.DICT

    @staticmethod
    def _iter_dataclass(current: object):
        """Iterate over a dataclass.

        Args:
            current: The dataclass to iterate.

        Yields:
            Tuple of (accessor, value, object_type).
        """
        for field in dataclasses.fields(current):  # type: ignore
            value = getattr(current, field.name)
            yield field.name, value, ObjectType.DATACLASS

    @staticmethod
    def _iter_user_type(current: object):
        """Iterate over a user type.

        Args:
            current: The user type object to iterate.

        Yields:
            Tuple of (accessor, value, object_type).
        """
        for field in get_object_fields(current):
            value = getattr(current, field)
            yield field, value, ObjectType.USER_TYPE
        adapter = Locator.get_input_adapter(current)
        if adapter is not None:
            for field in adapter.private_tensor_fields:
                value = getattr(current, field, None)
                if isinstance(value, torch.Tensor):
                    yield field, value, ObjectType.USER_TYPE

    @staticmethod
    def _iter_input_sequence(current: list | tuple):
        """Visit input sequence entries and independently named instance attributes.

        Args:
            current: Input sequence.

        Yields:
            Entry and attribute access paths.
        """
        # Flattening reads by index. A list subclass may iterate in a different order.
        items = list.__iter__(current) if isinstance(current, list) else current
        for index, value in enumerate(items):
            yield index, value, ObjectType.SEQUENCE
        yield from Locator._iter_container_attributes(current)

    @staticmethod
    def _iter_input_mapping(current: dict | UserDict):
        """Visit input mapping entries and independently named instance attributes.

        Args:
            current: Input mapping.

        Yields:
            Entry and attribute access paths.
        """
        yield from Locator._iter_dict(current)
        yield from Locator._iter_container_attributes(current)

    @staticmethod
    def _iter_container_attributes(current: object):
        """Visit public container state while retaining UserDict backing ownership.

        Args:
            current: Input container whose instance fields may affect forward.

        Yields:
            Public instance attributes using attribute access paths.
        """
        attributes = getattr(current, "__dict__", {})
        slot_names = get_slot_names(type(current))
        if slot_names:
            attributes = dict(attributes)
            for name in slot_names:
                if not name.startswith("_") and hasattr(current, name):
                    attributes[name] = getattr(current, name)
        for name, value in attributes.items():
            if name.startswith("_"):
                continue
            # Entries already expose the backing dictionary; aliases must not duplicate tensor inputs.
            if isinstance(current, UserDict) and (name == "data" or value is current.data):
                continue
            yield name, value, ObjectType.USER_TYPE

    @staticmethod
    @cache
    def _get_iter_handler(obj_type, is_output: bool = False):
        """Get the iter handler for the given object type.

        The purpose of this is to cache lookups and speed up the find leaves operation.

        Args:
            obj_type: The object type to get the iter handler for.
            is_output: Whether to retain output container traversal without input attributes.

        Returns:
            The iter handler for the given object type.
        """
        if issubclass(obj_type, list | tuple):
            return Locator._iter_sequence if is_output else Locator._iter_input_sequence
        if issubclass(obj_type, dict | UserDict):
            return Locator._iter_dict if is_output else Locator._iter_input_mapping
        if dataclasses.is_dataclass(obj_type):
            return Locator._iter_dataclass
        if obj_type in Locator._user_types:
            return Locator._iter_user_type

        return None

    @staticmethod
    @cache
    def _resolve_only_tensors(obj_type: type, parent_only_tensors: bool) -> bool:
        """Resolve the only_tensors flag for the current object."""
        if obj_type in Locator._user_types:
            return Locator._user_types[obj_type]
        return parent_only_tensors

    @staticmethod
    @cache
    def _resolve_mutation_fields(obj_type: type) -> frozenset[str]:
        """Return mutation fields registered for this concrete type, without inheriting registrations."""
        return Locator._mutation_fields.get(obj_type, frozenset())

    @staticmethod
    def is_ignored(value: object) -> bool:
        """Check whether traversal should skip this input.

        Args:
            value: Input object to check against type exclusions and instance predicates.

        Returns:
            True if traversal should skip the value.
        """
        value_type = type(value)
        condition = Locator._ignore_conditions.get(value_type)
        return value_type in Locator._ignored_types or (condition is not None and condition(value))

    @staticmethod
    def is_plain_tensor_container(cls: type) -> bool:
        """Check whether a homogeneous group can skip per-instance traversal checks.

        Args:
            cls: Concrete type shared by all group members.

        Returns:
            True for tensor-only registrations without filters or nested adapters.
        """
        return (
            Locator._user_types.get(cls) is True
            and cls not in Locator._ignore_conditions
            and cls not in Locator._input_adapters
        )

    @staticmethod
    def is_traversable(value: object) -> bool:
        """Return whether this locator can visit children of ``value``."""
        return Locator._get_iter_handler(type(value)) is not None

    @staticmethod
    def find_leaves(
        obj: object,
        only_tensors: bool = False,
        is_output: bool = False,
        include_mutation_fields: bool = False,
        *,
        containers: list[tuple["Locator", object]] | None = None,
        adapter_keys: dict["Locator", tuple[str, AdapterDispatch]] | None = None,
    ) -> Generator[tuple["Locator", object], None, None]:
        """Walks the object and yields locators and their leaf values.

        Containers are traversed until a value has no traversal handler. only_tensors supplies the initial
        filtering mode; registered user types override it for their contents. Mutation capture can also
        request selected non-tensor leaves without changing ordinary metadata traversal.

        Args:
            obj: The object to walk.
            only_tensors: Whether to only return tensors.
            is_output: Whether the locators point into forward outputs.
            include_mutation_fields: Include registered field names when encountered as leaves, even
                under tensor-only filtering. Missing attributes are not synthesized, and registering
                a container field does not automatically include every non-tensor leaf below it.
            containers: Optional destination for container paths and objects in traversal order.
                Metadata collection needs these even when a container has no leaves.
            adapter_keys: Collect complete dispatch keys for adapters that can skip ordinary traversal.

        Yields:
            A tuple of (locator, value) where locator is the path to the leaf and value is the leaf value.

        Note:
        - if a user type is marked as ignore, it will not be traversed nor returned.
        - registered user types are traversed through public data fields. Their only_tensors setting
              controls filtering, with selected mutation fields included only when explicitly requested.

        Example:
            A cache has a tensor, an initialization flag, and an unrelated label. Ordinary traversal
            yields only the tensor. Mutation capture also includes the registered flag, while the label
            stays excluded. The returned locators identify these fields on the original cache object.

            >>> import torch
            >>> class Cache:
            ...     def __init__(self):
            ...         self.keys = torch.ones(1)
            ...         self.is_initialized = False
            ...         self.label = "decoder"
            >>> cache = Cache()
            >>> Locator.register_user_type(Cache, only_tensors=True, mutation_fields=("is_initialized",))
            >>> try:
            ...     print(sorted(locator.path for locator, value in Locator.find_leaves(cache)))
            ...     print(sorted(
            ...         locator.path
            ...         for locator, value in Locator.find_leaves(cache, include_mutation_fields=True)
            ...     ))
            ... finally:
            ...     Locator.unregister_user_type(Cache)
            ['keys']
            ['is_initialized', 'keys']
        """
        if Locator.is_ignored(obj):
            return

        iter_handler = Locator._get_iter_handler(type(obj), is_output)
        if not iter_handler:
            # there is only a simple type that is not a container
            if not only_tensors or isinstance(obj, torch.Tensor):
                yield Locator((), is_output), obj  # type: ignore[arg-type]
            return

        yield from Locator._container_leaves(
            obj, iter_handler(obj), only_tensors, is_output, include_mutation_fields, containers, adapter_keys
        )

    @staticmethod
    def _container_leaves(
        obj: object,
        children: Iterator[tuple[int | str, object, ObjectType]],
        only_tensors: bool,
        is_output: bool,
        include_mutation_fields: bool,
        containers: list[tuple["Locator", object]] | None,
        adapter_keys: dict["Locator", tuple[str, AdapterDispatch]] | None,
    ) -> Generator[tuple["Locator", object], None, None]:
        """Walk a container depth first, excluding only cycles on the active path.

        Args:
            obj: Traversable root.
            children: Iterator over its immediate children.
            only_tensors: Initial leaf filter.
            is_output: Whether to use output access paths.
            include_mutation_fields: Include registered mutation fields under tensor-only filters.
            containers: Optional container paths and objects collected during this walk.
            adapter_keys: Optional dispatch keys indexed by the adapter's path.

        Yields:
            The locator and value of each visible leaf.
        """
        if containers is not None:
            containers.append((Locator((), is_output), obj))
        child_only_tensors = Locator._resolve_only_tensors(type(obj), only_tensors)
        mutation_fields = Locator._resolve_mutation_fields(type(obj)) if include_mutation_fields else frozenset()
        # Track only the active path. A sibling may legitimately reference the same container.
        ancestors = {id(obj)}
        stack = [(children, child_only_tensors, mutation_fields, id(obj))]
        path = []

        while stack:
            parent_iter, current_only_tensors, current_mutation_fields, parent_id = stack[-1]
            child = next(parent_iter, None)
            if child is None:
                stack.pop()
                ancestors.remove(parent_id)
                if stack:
                    path.pop()
                continue

            accessor, value, obj_type = child
            if Locator.is_ignored(value) or id(value) in ancestors:
                continue
            path.append((accessor, obj_type))
            child_iter_handler = Locator._get_iter_handler(type(value), is_output)
            if child_iter_handler:
                if containers is not None:
                    locator = Locator(tuple(path), is_output)
                    containers.append((locator, value))
                    if adapter_keys is not None and Locator._collect_adapter_key(locator, value, adapter_keys):
                        path.pop()
                        continue
                next_only_tensors = Locator._resolve_only_tensors(type(value), current_only_tensors)
                next_mutation_fields = (
                    Locator._resolve_mutation_fields(type(value)) if include_mutation_fields else frozenset()
                )
                ancestors.add(id(value))
                stack.append((child_iter_handler(value), next_only_tensors, next_mutation_fields, id(value)))
                continue

            if not current_only_tensors or isinstance(value, torch.Tensor) or accessor in current_mutation_fields:
                yield Locator(tuple(path), is_output), value
            path.pop()

    @staticmethod
    def _collect_adapter_key(
        locator: "Locator", value: object, adapter_keys: dict["Locator", tuple[str, AdapterDispatch]]
    ) -> bool:
        """Skip the subtree only when the adapter accounts for every visible tensor.

        Args:
            locator: Absolute input path.
            value: Live container at that path.
            adapter_keys: Destination for adapter names and graph identities.

        Returns:
            True when the traversal can skip the children.
        """
        adapter = Locator.get_input_adapter(value)
        if adapter is None:
            return False
        if adapter.dispatch is not None:
            key = adapter.dispatch(locator, value)
            if key is None:
                return False
        elif adapter.tensor_values is not None:
            tensors = adapter.tensor_values(value)
            if tensors is None:
                return False
            structure, rules = adapter.describe(locator, value)
            ranks = frozenset((rule.locator, tensor.ndim) for rule, tensor in zip(rules, tensors, strict=True))
            key = AdapterDispatch(structure, frozenset(rules), ranks)
        else:
            return False
        adapter_keys[locator] = (adapter.name, key)
        return True

    @staticmethod
    def find_nodes(
        obj: object, is_output: bool = False, *, include_ignored: bool = False
    ) -> Generator[tuple["Locator", object], None, None]:
        """Yield the root and every traversable descendant.

        Ignored objects are normally excluded. include_ignored yields their paths so mutation capture
        can record validation exclusions, but never traverses their contents.
        """
        ancestors: set[int] = set()
        stack: list[tuple[Locator | None, object]] = [(Locator((), is_output), obj)]
        while stack:
            locator, value = stack.pop()
            if locator is None:
                ancestors.remove(id(value))
                continue
            if id(value) in ancestors:
                continue
            if Locator.is_ignored(value):
                if include_ignored:
                    yield locator, value
                continue
            yield locator, value

            iter_handler = Locator._get_iter_handler(type(value), is_output)
            if iter_handler is None:
                continue
            # Exit this container after its children, before visiting any sibling aliases.
            ancestors.add(id(value))
            stack.append((None, value))
            for accessor, child, obj_type in reversed(list(iter_handler(value))):
                stack.append((Locator((*locator._access_path, (accessor, obj_type)), is_output), child))

    @staticmethod
    def get_input_adapter(value: object) -> InputAdapter | None:
        """Look up the adapter for the concrete input type.

        Args:
            value: Input object to look up.

        Returns:
            The registered adapter, or None if the type has no adapter.
        """
        return Locator._input_adapters.get(type(value))

    @staticmethod
    def find_input_adapters(inputs: dict[str, Any]) -> Iterator[tuple["Locator", object, InputAdapter]]:
        """Find registered input adapters without visiting ignored objects.

        Args:
            inputs: Normalized forward arguments to inspect.

        Yields:
            Each adapted input's path, object, and registered adapter.
        """
        if not Locator._input_adapters:
            return
        for locator, value in Locator.find_nodes(inputs):
            if (adapter := Locator.get_input_adapter(value)) is not None:
                yield locator, value, adapter

    @staticmethod
    def register_user_type(
        cls: type,
        only_tensors: bool = False,
        mutation_fields: tuple[str, ...] = (),
        *,
        ignore_if: Callable[[Any], bool] | None = None,
        input_adapter: InputAdapter | None = None,
    ):
        """Register traversal rules for a concrete user type.

        Use mutation fields when ``nn.Module.forward`` changes Python state that an exported backend
        must restore during inference. For example, lazy cache initialization changes ``is_initialized``
        from False to True as well as allocating tensors. Mutation capture records the flag's new value,
        and inference restores it alongside the tensor state so the next call can use the cache.

        Args:
            cls: Type whose public data fields should be traversed. Subclasses require their own registration.
            only_tensors: Override filtering for this type's contents, subject to nested registrations.
            mutation_fields: Field names included as leaves when find_leaves requests mutation fields,
                even under tensor-only filtering. Their recorded values are restored during inference;
                input-dependent Python updates, such as incrementing a counter, are not recomputed.
            ignore_if: Optional predicate that excludes unsupported instances of the registered type.
            input_adapter: Optional graph metadata and structural effect callbacks.

        Re-registering replaces both settings and clears cached lookups. Registration also removes
        the type from the ignored set. Unrelated non-tensor fields remain excluded under tensor-only filtering.
        """
        Locator._user_types[cls] = only_tensors
        Locator._mutation_fields[cls] = frozenset(mutation_fields)
        Locator.unignore_type(cls)
        Locator._ignore_conditions.pop(cls, None)
        if ignore_if is not None:
            Locator._ignore_conditions[cls] = ignore_if
        Locator._input_adapters.pop(cls, None)
        if input_adapter is not None:
            Locator._input_adapters[cls] = input_adapter
        Locator._get_iter_handler.cache_clear()
        Locator._resolve_only_tensors.cache_clear()
        Locator._resolve_mutation_fields.cache_clear()

    @staticmethod
    def unregister_user_type(cls: type):
        """Remove a type's traversal and mutation-field settings and invalidate cached lookups.

        A later registration starts with its newly supplied settings, not the previous mutation fields.
        """
        Locator._user_types.pop(cls, None)
        Locator._mutation_fields.pop(cls, None)
        Locator._ignore_conditions.pop(cls, None)
        Locator._input_adapters.pop(cls, None)
        Locator._get_iter_handler.cache_clear()
        Locator._resolve_only_tensors.cache_clear()
        Locator._resolve_mutation_fields.cache_clear()

    @staticmethod
    def ignore_type(cls: type):
        """Ignore a type."""
        Locator._ignored_types.add(cls)
        Locator.unregister_user_type(cls)
        Locator._get_iter_handler.cache_clear()

    @staticmethod
    def unignore_type(cls: type):
        """Unignore a type."""
        Locator._ignored_types.discard(cls)
        Locator._get_iter_handler.cache_clear()


@cache
def get_slot_names(cls: type) -> tuple[str, ...]:
    """Find slots shared by input traversal and export reconstruction.

    Inspect descriptors without invoking properties that shadow inherited slots.
    Only names are cached because each instance can initialize different slots.

    Args:
        cls: Concrete input type.

    Returns:
        Visible slot names, including those inherited from base classes.
    """
    return tuple(
        name
        for base in cls.__mro__
        for name, descriptor in vars(base).items()
        if isinstance(descriptor, MemberDescriptorType) and inspect.getattr_static(cls, name) is descriptor
    )


@cache
def get_class_data_fields_cached(cls):
    """Inspects class ONCE. Returns a PRE-SORTED tuple."""
    class_fields = []
    for attr in dir(cls):
        if attr.startswith("_"):
            continue

        # This lookup is the expensive part we want to avoid repeating
        value = getattr(cls, attr, None)

        if isinstance(value, property) or callable(value):
            continue
        class_fields.append(attr)

    # Sort once here, so we don't have to sort later for simple objects
    return tuple(class_fields)


@cache
def get_class_fields_set_cached(cls):
    """Returns a set of class fields for fast lookup."""
    return set(get_class_data_fields_cached(cls))


def get_object_fields(obj):
    """Returns SORTED public data fields."""
    # 1. Get pre-calculated, pre-sorted fields for this Class
    # We create a new list from the cached one to avoid modifying the cache
    cls_fields = get_class_data_fields_cached(type(obj))

    # 2. Check for dynamic instance variables (rare in strict schemas, common in loose ones)
    obj_dict = getattr(obj, "__dict__", None)
    if obj_dict:
        cls_fields_set = get_class_fields_set_cached(type(obj))

        new_fields = [attr for attr in obj_dict if not attr.startswith("_") and attr not in cls_fields_set]

        if new_fields:
            return sorted(itertools.chain(cls_fields, new_fields))

    return cls_fields
