# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record input changes, input/output aliases, and output contents around a flat compiled call.

For example, a module can update a cache without returning it::

    def forward(x, state):
        state["cache"] = state["cache"] + 1
        return {"value": x + state["cache"]}

Recording observes that forward changed state["cache"], and the export adapter appends its post-call value as an extra
graph output. The compiled interface returns (value, updated_cache). ForwardEffectsSpec tells the backend to assign
updated_cache to the caller's state and return {"value": value}. If forward also returns state,
restoration reuses the caller's original container.

Recording captures the specification once per graph and saves it with the graph for checkpoint reload.
It describes observed leaf changes, not arbitrary Python code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from typing import Any

import torch

from aitune.exceptions import AITuneUserInputError
from aitune.torch.module.locator import InputAdapter, Locator, StructureData
from aitune.torch.module.output_reconstruction import OutputReconstruction
from aitune.torch.module.sample_metadata import SampleMetadata


class InputMutationKind(str, Enum):
    """How a recorded input leaf changed during forward.

    COPY_TENSOR means the same tensor was written to in place with unchanged metadata. The name refers
    to default restoration: copy the compiled result back into the existing input tensor. It does not
    mean the recorded forward call copied the tensor; a backend policy can also select replacement.
    REPLACE_TENSOR means a new tensor appeared or tensor metadata changed, requiring assignment rather
    than value copying.
    REPLACE_CONSTANT stores an observed non-tensor value; it does not evaluate an update on future inputs.
    """

    COPY_TENSOR = "copy_tensor"
    REPLACE_TENSOR = "replace_tensor"
    REPLACE_CONSTANT = "replace_constant"


class TensorMutationPolicy(str, Enum):
    """How a backend result should update a changed input tensor.

    PRESERVE_INPUT copies COPY_TENSOR results into the existing tensor. REPLACE_INPUT requests assignment
    of the backend's result when the path reaches a caller-owned mutable container; retained references
    to the old tensor may stay unchanged. For direct arguments or paths containing only tuples,
    COPY_TENSOR falls back to copying values because rebinding would not update the caller's state.
    REPLACE_TENSOR mutations always assign the result, regardless of this policy.

    Mutation kind describes the recorded model behavior; this policy selects backend restoration.
    AOT Inductor and Torch-TensorRT AOT keep the default PRESERVE_INPUT so references to an in-place
    mutation target remain valid. ONNX Runtime and standalone TensorRT request REPLACE_INPUT to use
    returned buffers as the current state where a mutable container permits assignment. That choice
    preserves the containing object, but provides weaker tensor identity guarantees. Output-buffer
    ownership alone does not require replacement.

    For ``old_cache = state["cache"]``, preservation leaves ``state["cache"] is old_cache`` true
    and updates its values. Replacement installs the result at ``state["cache"]``; old_cache may
    still refer to the previous tensor. Backends must document this choice at their restoration entry point.
    """

    PRESERVE_INPUT = "preserve_input"
    REPLACE_INPUT = "replace_input"


@dataclass(frozen=True)
class InputMutation:
    """One observable input leaf change made by a module call.

    ``output_index`` selects a tensor from the flat backend outputs, including
    appended state outputs when the tensor is not a user output. ``value`` holds
    the recorded replacement for a non-tensor leaf; it is replayed as a constant,
    not recomputed from runtime inputs.

    Attributes:
        locator: Path into normalized arguments where restoration applies the change.
        kind: Whether to copy tensor values, replace a tensor, or assign a recorded non-tensor value.
        output_index: Index in user tensor outputs followed by extra mutation outputs; None for constants.
        value: Recorded replacement for a non-tensor leaf, copied on restoration; unused for tensor changes.
    """

    locator: Locator
    kind: InputMutationKind
    output_index: int | None = None
    value: Any = None

    def can_replace_input(self, arguments: dict[str, Any]) -> bool:
        """Return whether replacement reaches a mutable container owned by the caller.

        Check the containers between the argument binding and the changed leaf. Exclude the
        normalized arguments dictionary, which is internal to AITune, and the leaf itself.
        Replacement reaches the caller if at least one of those containers is mutable.

        For example, state={"cache": tensor}, state={"cache": (tensor,)}, and
        state=({"cache": tensor},) all permit replacement through the caller's dictionary.
        A tuple containing the tensor can be rebuilt and assigned into that dictionary.

        For direct arguments or paths containing only tuples, such as state=tensor,
        state=(tensor,), or state=((tensor,),), replacement would change only the internal
        argument binding. COPY_TENSOR therefore falls back to copying values into the original tensor.
        """
        steps = tuple(self.locator.path_iter())
        return any(not isinstance(Locator(steps[:depth]).get_value(arguments), tuple) for depth in range(1, len(steps)))


@dataclass(frozen=True)
class OutputInputAlias:
    """An output path that returns the same object as an input path.

    Restoration reads input_locator from the current arguments and inserts that object at output_locator.
    This records Python identity, not storage sharing between distinct tensor views. A container alias
    covers its descendants, so a returned cache is restored as one object rather than rebuilt leaf by leaf.
    """

    output_locator: Locator
    input_locator: Locator


@dataclass(frozen=True)
class ForwardEffectsSpec:
    """Recorded output contents, input changes, and aliases for one graph.

    SampleMetadata owns tensor paths, flat tensor order, and ordered-container schema. This
    specification supplies template contents and observable effects; output reconstruction uses
    the metadata passed to restore_outputs rather than deriving schema from those contents.

    Recording creates this contract on the first call for an input graph. Later
    calls must agree on which inputs change, how they change, and which outputs
    are the same objects as inputs. Updating observed shapes does not record a
    new contract.

    Tensor changes are restored by copying into existing inputs or replacing
    tensor leaves. Backends may request replacement for copy mutations when the
    leaf belongs to a caller-owned mutable container. Non-tensor replacements
    reuse recorded constants. Output aliases return the same input tensors or
    containers. They do not rebuild arbitrary tensor views that share storage.

    The contract covers values reached by Locator, including explicitly
    registered mutation fields. It does not describe leaf deletion, arbitrary
    Python side effects, or hidden module attributes and buffers; module state
    remains the responsibility of the exporter and backend.

    Example:
        If forward assigns ``cache[0] = x + 1`` and returns ``x * 2``, compiled execution returns
        ``(x * 2, x + 1)``. The mutation points to output index 1. Restoration writes that tensor
        into the current cache and returns only index 0. If forward already returns the changed tensor,
        its user output index is reused. If it returns the cache container, an alias preserves that identity.

    Assumptions:
        The recorded mutation paths and alias relationships must apply to later calls using this graph.
        Capture does not describe deleted leaves or arbitrary side effects on opaque objects. Non-tensor
        replacements are recorded values: capturing ``step[0] += 1`` from 0 stores 1, not an increment
        operation. Strict matching can reject different starting values but cannot make that update dynamic.

    Attributes:
        output_template: Copied output contents with tensor and aliased-object placeholders.
            SampleMetadata owns the recorded ordered-container schema used during reconstruction.
        input_mutations: Input leaf changes and the compiled output indices or constants that restore them.
        output_input_aliases: Outputs that must reuse current input objects after their state is restored.
        ignored_input_paths: Post-call ignored objects whose paths and descendants are excluded from
            mutation validation. Compiled execution does not replay their Python replacements, so the
            caller may retain the original values at these paths. Other input state remains validated.
        structure_effects: Input paths, adapter names and payloads replayed before leaf updates.
    """

    output_template: Any
    input_mutations: tuple[InputMutation, ...] = ()
    output_input_aliases: tuple[OutputInputAlias, ...] = ()
    ignored_input_paths: tuple[Locator, ...] = ()
    structure_effects: tuple[tuple[Locator, str, StructureData], ...] = ()

    def extra_tensor_mutations(self, user_output_count: int) -> tuple[InputMutation, ...]:
        """Return tensor changes represented by additional graph outputs.

        User tensor outputs occupy indices below user_output_count. Changes absent from those outputs
        occupy the remaining indices, in capture order, so an unreturned cache update reaches the caller.
        """
        return tuple(
            mutation
            for mutation in self.input_mutations
            if mutation.output_index is not None and mutation.output_index >= user_output_count
        )

    def validate_structure_effects(self, before: dict[str, Any], after: dict[str, Any]) -> None:
        """Check that the same replay instructions work for subsequent samples.

        Args:
            before: Independent copy of the arguments taken before the call.
            after: Live arguments after the call.

        Raises:
            AITuneUserInputError: A later call needs a different structural update.
        """
        for locator, name, expected in self.structure_effects:
            value = locator.get_value(after)
            adapter = Locator.get_input_adapter(value)
            if adapter is None or adapter.name != name or adapter.snapshot is None or adapter.effect is None:
                raise AITuneUserInputError(f"Cannot validate recorded adapter {name!r} at {locator}.")
            actual = adapter.effect(value, adapter.snapshot(locator.get_value(before)))
            if actual != expected:
                raise AITuneUserInputError(
                    f"Calls matching one graph have different structural effects for {name!r} at {locator}: "
                    f"{expected!r} and {actual!r}. Record calls with consistent updates to this input."
                )

    def restore_outputs(
        self,
        flat_outputs: Any,
        arguments: dict[str, Any],
        output_spec: SampleMetadata,
        tensor_mutation_policies: Mapping[int, TensorMutationPolicy] | None = None,
        *,
        output_reconstruction: OutputReconstruction | None = None,
    ) -> Any:
        """Apply input changes and rebuild the structured module output.

        Restore mutations first so outputs that alias inputs see the current state. Only user outputs
        are reconstructed; extra mutation tensors remain internal. Fresh output containers come from
        the template, while aliased outputs reuse input objects.

        Args:
            flat_outputs: User tensor results followed by extra mutation results in recorded order.
                A single tensor is also accepted for a one-result interface.
            arguments: Live normalized arguments from this inference call. Recorded paths update their
                tensors and nested containers. COPY_TENSOR changes to direct arguments or paths with only
                tuple ancestors use copy-back, since assigning a binding would only change this dictionary.
            output_spec: Metadata defining user tensor output paths and order, excluding extra results.
            tensor_mutation_policies: Optional policies keyed by flat output index. Defaults to copying
                COPY_TENSOR results into existing tensors. Backends can request buffer replacement when
                the path reaches a caller-owned mutable container; other COPY_TENSOR paths use copy-back.
            output_reconstruction: Optional recipe prepared by GraphSpec for its fixed output template.
                Outputs with preserved input aliases retain the general reconstruction path.

        Returns:
            The structured user output with recorded input/output identities preserved.
        """
        flat_outputs = (flat_outputs,) if isinstance(flat_outputs, torch.Tensor) else tuple(flat_outputs)
        user_output_count = len(output_spec.tensor_data)
        expected_output_count = user_output_count + len(self.extra_tensor_mutations(user_output_count))
        if len(flat_outputs) != expected_output_count:
            raise ValueError(f"Expected {expected_output_count} flat outputs, got {len(flat_outputs)}.")

        refresh_inputs = self._restore_structure(arguments) if self.structure_effects else ()
        self._restore_mutations(flat_outputs, arguments, tensor_mutation_policies)
        for value, refresh in refresh_inputs:
            refresh(value)

        if output_reconstruction is not None and not self.output_input_aliases:
            return output_reconstruction.unflatten_tensors(flat_outputs[:user_output_count])

        return output_spec.unflatten_tensors(
            flat_outputs[:user_output_count],
            self.output_template,
            tuple(
                (alias.output_locator, alias.input_locator.get_value(arguments)) for alias in self.output_input_aliases
            ),
        )

    def _restore_mutations(
        self,
        flat_outputs: tuple[Any, ...],
        arguments: dict[str, Any],
        tensor_mutation_policies: Mapping[int, TensorMutationPolicy] | None,
    ) -> None:
        """Install recorded leaf updates before adapters refresh derived metadata.

        Args:
            flat_outputs: Results returned by the compiled runner.
            arguments: Live caller inputs with any missing structure already created.
            tensor_mutation_policies: Backend ownership rules for in-place writes.
        """
        for mutation in self.input_mutations:
            # Mutation paths are below the normalized argument dictionary, whose identity stays unchanged.
            if mutation.kind == InputMutationKind.REPLACE_CONSTANT:
                mutation.locator.set_value(arguments, deepcopy(mutation.value))
                continue

            if mutation.output_index is None:
                raise RuntimeError(f"Tensor mutation at {mutation.locator} has no corresponding flat output.")
            value = flat_outputs[mutation.output_index]
            # Growing caches replace each key and value. Only in-place copies need a backend policy.
            if mutation.kind == InputMutationKind.REPLACE_TENSOR:
                mutation.locator.set_value(arguments, value)
                continue
            policy = (tensor_mutation_policies or {}).get(
                mutation.output_index,
                TensorMutationPolicy.PRESERVE_INPUT,
            )
            replace_input = policy == TensorMutationPolicy.REPLACE_INPUT and mutation.can_replace_input(arguments)
            if not replace_input:
                target = mutation.locator.get_value(arguments)
                if not isinstance(target, torch.Tensor):
                    raise TypeError(
                        f"Tensor mutation target {mutation.locator} resolved to {type(target).__name__}, not a tensor."
                    )
                if target is not value:
                    target.copy_(value)
            else:
                mutation.locator.set_value(arguments, value)

    def _restore_structure(self, arguments: dict[str, Any]) -> list[tuple[Any, Callable[[Any], None]]]:
        """Create recorded input paths before restoring their leaf values.

        Args:
            arguments: Normalized forward arguments to update in place.

        Returns:
            Objects whose derived metadata needs refreshing once their live tensors are installed.

        Raises:
            ValueError: A recorded adapter is unavailable for replay.
        """
        refresh_inputs = []
        for locator, name, effect in self.structure_effects:
            value = locator.get_value(arguments)
            adapter = Locator.get_input_adapter(value)
            if adapter is None or adapter.name != name or adapter.replay is None:
                raise ValueError(f"Register input adapter {name!r} to restore structure at {locator}.")
            adapter.replay(value, effect)
            if adapter.refresh is not None:
                refresh_inputs.append((value, adapter.refresh))
        return refresh_inputs


@dataclass(frozen=True)
class _TensorMetadata:
    """Tensor properties that cannot be reproduced by copying values."""

    shape: tuple[int, ...]
    stride: tuple[int, ...] | None
    storage_offset: int | torch.SymInt | None
    layout: torch.layout
    dtype: torch.dtype
    device: torch.device


@dataclass(frozen=True)
class _InputLeafSnapshot:
    """Pre-call evidence for one leaf, retaining the live value for identity comparison.

    Tensor metadata and a version number detect changes without saving tensor values. If no version
    counter is readable, tensor_value holds an independent pre-call tensor for exact value comparison.
    Non-tensor leaves retain their original reference; mutations inside opaque leaf objects are not copied.
    """

    value: Any
    tensor_version: int | None
    tensor_metadata: _TensorMetadata | None = None
    tensor_value: torch.Tensor | None = None


@dataclass(frozen=True)
class ForwardEffectsCapture:
    """Compare normalized inputs before and after one module call.

    RecordingModule calls before_call for a new graph, executes the original module, and passes the
    same live arguments to after_call. Capture observes that execution rather than running another call.

    Capture includes registered non-tensor mutation fields, such as a static cache's is_initialized
    flag and dimensions, without adding them to ordinary input metadata. Initialization can create
    new fields; existing tensors can also become non-tensors hidden by tensor-only filtering. Capture
    therefore checks paths observed on either side against the live post-call objects. Paths that no
    longer resolve are skipped; attribute and container-entry deletion are not replayed.

    Tensor identity and metadata distinguish replacement from value changes. Version counters detect
    writes to ordinary tensors. Tensors created inside torch.inference_mode() have no version counter,
    even when later inspected outside the context, so those tensors require saved values instead.
    Entering inference_mode alone does not remove counters from tensors created outside it.
    Snapshot allocation and value comparison add recording cost; restoration does not repeat capture.
    """

    _before: dict[Locator, _InputLeafSnapshot]
    _structures: tuple[tuple[tuple[Locator, ...], Any, InputAdapter, StructureData], ...] = ()

    @classmethod
    def before_call(
        cls,
        arguments: dict[str, Any],
        snapshot_arguments: dict[str, Any] | None = None,
    ) -> ForwardEffectsCapture:
        """Capture input leaves immediately before forward executes.

        Include registered mutation fields so initialization metadata is observed alongside tensors.
        Attributes created during forward are discovered by after_call instead.

        Args:
            arguments: Live normalized inputs that forward will receive. Keep the original references
                so after_call can distinguish assignment from changes to an existing tensor.
            snapshot_arguments: Optional independent pre-call copy with the same recorded paths.
                RecordingModule already copies samples; reusing that copy avoids another tensor clone
                when a version counter is unavailable. It must remain unchanged until after_call.
                Without a usable snapshot tensor, capture clones the live tensor as needed.

        Returns:
            Pre-call evidence to compare against the live arguments after forward.
        """
        structures: dict[int, tuple[list[Locator], Any, InputAdapter, StructureData]] = {}
        for locator, value, adapter in Locator.find_input_adapters(arguments):
            if adapter.snapshot is None:
                continue
            if id(value) in structures:
                structures[id(value)][0].append(locator)
            else:
                structures[id(value)] = ([locator], value, adapter, adapter.snapshot(value))
        return cls(
            {
                locator: _snapshot_leaf(locator, value, snapshot_arguments)
                for locator, value in Locator.find_leaves(arguments, include_mutation_fields=True)
            },
            tuple((tuple(paths), value, adapter, snapshot) for paths, value, adapter, snapshot in structures.values()),
        )

    def after_call(
        self,
        arguments: dict[str, Any],
        output: Any,
        output_spec: SampleMetadata,
    ) -> ForwardEffectsSpec:
        """Capture output structure, input changes, and input/output aliases after forward.

        Output structure and aliases are captured even when no input leaf changed. Compiled execution
        still needs them to rebuild the Python output and reuse input objects returned by forward.

        Traverse post-call leaves, including registered mutation fields, then revisit pre-call paths.
        For example, keys changing from a tensor to None disappears from tensor-only traversal, but
        its old path still resolves to None and must be restored. Conversely, a newly created dtype
        or device field has no pre-call entry and is recorded as a constant replacement.
        Revisited paths exclude ignored objects and their descendants, just like post-call traversal.

        Args:
            arguments: The same normalized argument dictionary captured before the call, now containing
                forward's changes. Paths observed before or after the call are considered if they still
                resolve on these objects; deletions are not recorded.
            output: Actual structured result from that call, used to find tensor results and input aliases.
            output_spec: Metadata for output, defining the user tensor order before mutation results are added.

        Returns:
            A specification containing the output template, input mutations, and input/output aliases.
            Tensor mutations reuse user tensor output indices where possible; changed tensors absent
            from those outputs receive subsequent indices so compiled execution can return their values
            solely to restore input state.
        """
        output_tensors = output_spec.flatten_tensors(output)
        output_input_aliases = _find_output_input_aliases(arguments, output)
        aliased_output_values = tuple(alias.output_locator.get_value(output) for alias in output_input_aliases)
        output_indices_by_identity = {id(tensor): index for index, tensor in enumerate(output_tensors)}
        next_output_index = len(output_tensors)
        mutations = []

        after = dict(Locator.find_leaves(arguments, include_mutation_fields=True))
        # Node traversal retains tensor-to-None changes while excluding ignored replacements and
        # their descendants. Reading old paths directly would bypass those ignored-type rules.
        nodes = tuple(Locator.find_nodes(arguments, include_ignored=True))
        ignored_input_paths = tuple(locator for locator, value in nodes if Locator.is_ignored(value))
        post_call_nodes = {locator: value for locator, value in nodes if not Locator.is_ignored(value)}
        structure_effects, replayed_paths = self._capture_structure_effects(post_call_nodes)
        for locator in self._before:
            if locator in after or locator not in post_call_nodes:
                continue
            value = post_call_nodes[locator]
            # A leaf such as streams=None can become a list created by adapter replay.
            # Restoring that list as a constant would overwrite its live tensors with the sample.
            if Locator.is_traversable(value) and any(path.is_prefix_of(locator) for path in replayed_paths):
                continue
            after[locator] = value

        for locator, value in after.items():
            kind = _mutation_kind(self._before.get(locator), value)
            if kind is None:
                continue
            if kind == InputMutationKind.REPLACE_CONSTANT:
                mutations.append(InputMutation(locator, kind, value=deepcopy(value)))
                continue

            output_index = output_indices_by_identity.get(id(value))
            if output_index is None:
                output_index = next_output_index
                next_output_index += 1
            mutations.append(InputMutation(locator, kind, output_index=output_index))

        return ForwardEffectsSpec(
            output_template=output_spec.without_tensors(output, aliased_output_values),
            input_mutations=tuple(mutations),
            output_input_aliases=output_input_aliases,
            ignored_input_paths=ignored_input_paths,
            structure_effects=structure_effects,
        )

    def _capture_structure_effects(
        self, post_call_nodes: dict[Locator, Any]
    ) -> tuple[tuple[tuple[Locator, str, StructureData], ...], list[Locator]]:
        """Capture replay data for adapted inputs that kept their identity.

        Args:
            post_call_nodes: Input objects indexed by path after forward.

        Returns:
            One effect per changed object and all surviving input paths covered by replay.
        """
        effects = []
        replayed_paths = []
        for paths, value, adapter, snapshot in self._structures:
            # Replay once, but exclude container replacements through every surviving alias.
            surviving = [path for path in paths if post_call_nodes.get(path) is value]
            if surviving and adapter.effect is not None:
                effect = adapter.effect(value, snapshot)
                if effect is not None:
                    effects.append((surviving[0], adapter.name, effect))
                    replayed_paths.extend(surviving)
        return tuple(effects), replayed_paths


def identity_mismatch_hint(expected: SampleMetadata, actual: SampleMetadata, *, allow_unrecorded: bool = False) -> str:
    """Explain input differences caused solely by object identity.

    Args:
        expected: Recorded inputs.
        actual: Inputs that failed validation or dispatch.
        allow_unrecorded: Include inputs that may have been ignored during tuning.

    Returns:
        A hint for each affected type, or an empty string for other mismatches.
    """
    if expected.llm_phase != actual.llm_phase:
        return ""
    if not actual.llm_phase and dict(expected.tensor_data) != dict(actual.tensor_data):
        return ""

    recorded = dict(expected.other_data)
    hints = {}
    for path, value in actual.other_data:
        cls = type(value)
        if path in recorded:
            previous = recorded.pop(path)
            if _values_equal(previous, value):
                continue
            if type(previous) is not cls:
                return ""
            reason = "compares by identity"
        elif allow_unrecorded:
            reason = "compares by identity and may have been ignored during tuning"
        else:
            return ""
        if callable(value) or cls.__eq__ is not object.__eq__ or value is None or isinstance(value, Enum):
            return ""
        name = cls.__name__
        hints[cls] = (
            f"\n{path} {reason}. Use Locator.register_user_type({name}) to track its fields "
            f"or Locator.ignore_type({name}) if its state can safely be ignored."
        )
    if recorded or not hints:
        return ""
    return "".join(hints.values()) + "\nImport Locator with `from aitune.torch.module.locator import Locator`."


def _find_output_input_aliases(arguments: dict[str, Any], output: Any) -> tuple[OutputInputAlias, ...]:
    """Find output tensors and containers that are also input objects.

    Record an aliased output container once and skip its descendants: reusing that input container
    also preserves the identity of its contents. This is what selecting the largest aliased values
    means. Distinct tensor views that share storage are not treated as the same object.
    """
    input_nodes = {
        id(value): locator
        for locator, value in Locator.find_nodes(arguments)
        if isinstance(value, torch.Tensor) or Locator.is_traversable(value)
    }
    aliases = []
    for output_locator, value in Locator.find_nodes(output, is_output=True):
        if any(alias.output_locator.is_prefix_of(output_locator) for alias in aliases):
            continue
        input_locator = input_nodes.get(id(value))
        if input_locator is not None:
            aliases.append(OutputInputAlias(output_locator, input_locator))
    return tuple(aliases)


def _tensor_version(tensor: torch.Tensor) -> int | None:
    """Read a version counter, or return None when unavailable.

    In particular, tensors created inside torch.inference_mode() do not expose a counter. The caller
    then uses saved tensor values; the active execution context alone does not determine availability.
    """
    try:
        return tensor._version
    except Exception:
        return None


def _tensor_metadata(tensor: torch.Tensor) -> _TensorMetadata:
    """Read metadata used to distinguish copying from replacement.

    Some tensor layouts do not support stride or storage offset queries. If either query raises
    RuntimeError, store None for both fields so snapshots can still compare the remaining metadata.
    None marks unavailable metadata, not a zero stride or offset.
    """
    try:
        stride = tuple(tensor.stride())
        storage_offset = tensor.storage_offset()
    except RuntimeError:
        stride = None
        storage_offset = None
    return _TensorMetadata(
        shape=tuple(tensor.shape),
        stride=stride,
        storage_offset=storage_offset,
        layout=tensor.layout,
        dtype=tensor.dtype,
        device=tensor.device,
    )


def _snapshot_leaf(
    locator: Locator,
    value: Any,
    snapshot_arguments: dict[str, Any] | None,
) -> _InputLeafSnapshot:
    """Save the identity and mutation evidence for one input leaf.

    Use a version counter when available. Otherwise reuse an independent tensor from snapshot_arguments,
    or clone the live tensor, because retaining its reference alone would also observe later writes.
    """
    if not isinstance(value, torch.Tensor):
        return _InputLeafSnapshot(value, None)

    version = _tensor_version(value)
    tensor_value = None
    if version is None:
        if snapshot_arguments is not None:
            candidate = locator.get_value(snapshot_arguments)
            tensor_value = candidate if isinstance(candidate, torch.Tensor) else None
        if tensor_value is None or tensor_value is value:
            with torch.no_grad():
                tensor_value = value.detach().clone()
    return _InputLeafSnapshot(
        value=value,
        tensor_version=version,
        tensor_metadata=_tensor_metadata(value),
        tensor_value=tensor_value,
    )


def _tensor_values_equal(left: torch.Tensor, right: torch.Tensor) -> bool:
    """Compare tensors exactly when a version counter is unavailable.

    Floating-point and complex comparisons use zero tolerance and treat matching NaNs as equal.
    Return False if comparison raises: equality could not be established, so mutation capture
    conservatively records a tensor write.
    """
    try:
        if left.dtype.is_floating_point or left.dtype.is_complex:
            return bool(torch.allclose(left, right, rtol=0, atol=0, equal_nan=True))
        return torch.equal(left, right)
    except Exception:
        return False


def _values_equal(left: Any, right: Any) -> bool:
    """Compare non-tensor leaves by identity, then by equality.

    Identical objects are accepted without inspecting their internal state. Otherwise, equality must
    return a Python bool. Exceptions and other result types, such as elementwise comparison arrays,
    return False so mutation capture conservatively records a replacement.
    """
    if left is right:
        return True
    try:
        result = left == right
    except Exception:
        # Leaf types may reject comparison, for example NumPy arrays with incompatible shapes.
        # Record a replacement when equality cannot be established.
        return False
    return result if isinstance(result, bool) else False


def _mutation_kind(previous: _InputLeafSnapshot | None, value: Any) -> InputMutationKind | None:
    """Return the restoration kind for a detected input leaf change.

    Args:
        previous: Pre-call snapshot for this input path, or None if the path is new.
        value: Post-call value at the same input path.

    Returns:
        COPY_TENSOR when the same tensor retains its metadata but a version change or value
        comparison indicates a write. Also returned when unchanged values cannot be established
        because no saved tensor value is available or comparison fails.
        REPLACE_TENSOR for a new tensor object or changed tensor metadata.
        REPLACE_CONSTANT for a new or changed non-tensor value; restoration assigns the recorded
        value rather than replaying the operation that produced it.
        None when no change is detected and no mutation record is needed. This does not describe
        output structure or input/output aliases, which are captured separately.

    COPY_TENSOR describes the default restoration action, not an operation performed by forward.
    A backend's tensor mutation policy may select replacement instead of copying values back.
    """
    if isinstance(value, torch.Tensor):
        if previous is None or not isinstance(previous.value, torch.Tensor) or previous.value is not value:
            return InputMutationKind.REPLACE_TENSOR
        if previous.tensor_metadata != _tensor_metadata(value):
            return InputMutationKind.REPLACE_TENSOR
        current_version = _tensor_version(value)
        if previous.tensor_version is not None and current_version is not None:
            return InputMutationKind.COPY_TENSOR if previous.tensor_version != current_version else None
        if previous.tensor_value is None or not _tensor_values_equal(previous.tensor_value, value):
            return InputMutationKind.COPY_TENSOR
        return None
    if previous is None or not _values_equal(previous.value, value):
        return InputMutationKind.REPLACE_CONSTANT
    return None
