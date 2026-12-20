# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Correctness checking utilities."""

import copy
import logging
import math
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import torch

from aitune.torch.distributed import coordinator
from aitune.torch.module.forward_effects_spec import identity_mismatch_hint
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import Locator
from aitune.torch.module.output_values import numeric_outputs
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.utils.shape_samples import resize_sample_to_shape

logger = logging.getLogger(__name__)


class CorrectnessValueError(ValueError):
    """Error raised when value is not finite i.e. NaN or infinity."""


class CorrectnessTensorShapeError(ValueError):
    """Error raised when tensor shapes do not match."""


class CorrectnessInputMutationError(ValueError):
    """Error raised when a backend does not reproduce eager input mutations."""


class CorrectnessDynamicShapeError(ValueError):
    """Error raised when dynamic-shape boundary inference fails."""


def check_dynamic_shape_boundary_inference(
    sample: tuple[tuple, dict],
    graph_spec: GraphSpec,
    infer: Callable[..., Any],
    name: str,
):
    """Check dynamic-shape boundary inference.

    Each boundary call receives an independent copy of its positional and keyword arguments together.
    Copying the pair preserves shared objects across the two: if infer(state, mask=state) depends on
    identity, separate copies would validate a different call. Copies also prevent one boundary's
    temporary mutations from advancing the next boundary's state. These checks validate output shapes,
    not the full sequence of state changes across repeated calls.

    Args:
        sample: Sample inputs used as a template for min and max shape checks.
        graph_spec: Recorded graph metadata used to construct and validate boundary inputs.
        infer: Inference callable to validate.
        name: Name of the module or backend being checked.

    Returns:
        None.

    Raises:
        CorrectnessDynamicShapeError: If inference fails on min or max shape inputs.
        CorrectnessTensorShapeError: If inferred output tensor shapes do not match the expected metadata.
    """
    for boundary_name, (args, kwargs) in zip(
        ("min", "max"), _dynamic_shape_boundary_samples(sample, graph_spec), strict=False
    ):
        with coordinator.raise_if_any_rank_fails(f"Dynamic shape correctness check ({boundary_name})"):
            try:
                with torch.no_grad():
                    call_args, call_kwargs = copy.deepcopy((args, kwargs))
                    outputs = infer(*call_args, **call_kwargs)
            except Exception as exc:
                raise CorrectnessDynamicShapeError(
                    f"Dynamic shape correctness check failed with {boundary_name} input shapes for {name}: "
                    f"{exc.__class__.__name__}: {exc}"
                ) from exc
            outputs_metadata = SampleMetadata.from_outputs(outputs)
            _check_output_tensor_shapes(graph_spec.output_spec, outputs_metadata)


def check_inference_output_correctness(
    data: Iterable[tuple[tuple, dict]],
    graph_spec: GraphSpec,
    infer: Callable[..., Any],
    name: str,
    *,
    nonfinite_eager_outputs: Mapping[int, frozenset[str]] | None = None,
):
    """Check recorded-sample output and post-call input correctness.

    Args:
        data: Recorded samples to run through inference.
        graph_spec: Recorded output metadata and pre/post-call input contract.
        infer: Inference callable to validate.
        name: Name of the module or backend being checked.
        nonfinite_eager_outputs: Output paths that were nonfinite at the automatically retained maximum,
            keyed by recorded sample index. All other paths require finite values.

    Raises:
        CorrectnessValueError: If a required finite output contains NaN or infinity.
        CorrectnessTensorShapeError: If inferred output tensor shapes do not match the expected metadata.
        CorrectnessInputMutationError: If post-call inputs do not match eager execution.
    """
    eager_exclusions = nonfinite_eager_outputs or {}
    for sample_index, (args, kwargs) in enumerate(data):
        with coordinator.raise_if_any_rank_fails(f"Inference correctness check (sample {sample_index})"):
            call_args, call_kwargs = copy.deepcopy((args, kwargs))
            with torch.no_grad():
                outputs = infer(*call_args, **call_kwargs)
            excluded = eager_exclusions.get(sample_index, frozenset())
            if excluded:
                logger.warning(
                    "Eager execution produced nonfinite values for %s at the recorded maximum (sample %d). "
                    "Skipping finiteness checks for %s. Verify the original module inputs and outputs.",
                    name,
                    sample_index,
                    sorted(excluded),
                )
            _check_output_correctness(outputs, name=f"{name} (sample {sample_index})", excluded=excluded)
            outputs_metadata = SampleMetadata.from_outputs(outputs)
            _check_output_tensor_shapes(graph_spec.output_spec, outputs_metadata)

            expected_post_inputs = graph_spec.post_input_spec
            if expected_post_inputs is None:
                continue
            post_forward_inputs = graph_spec.forward_signature.normalize(call_args, call_kwargs)
            post_inputs_metadata = SampleMetadata.from_inputs(
                post_forward_inputs.arguments,
                strict=expected_post_inputs.strict,
            )
            _check_post_input_metadata(
                expected_post_inputs,
                post_inputs_metadata,
                name,
                ignored_input_paths=graph_spec.forward_effects_spec.ignored_input_paths,
            )


def _dynamic_shape_boundary_samples(sample: tuple[tuple, dict], graph_spec: GraphSpec) -> list[tuple[tuple, dict]]:
    """Create min/max input samples for dynamic-shape correctness checks.

    Note: These samples are intended only for validating min and max shapes. Their tensor values may be
    numerically invalid and can produce NaN or Inf outputs.
    """
    if not graph_spec.input_spec.detected_dynamic_axis():
        return []

    return [
        resize_sample_to_shape(sample, graph_spec, shape_attr="min_shape"),
        resize_sample_to_shape(sample, graph_spec, shape_attr="max_shape"),
    ]


def _check_output_correctness(output: Any, name: str = "", *, excluded: frozenset[str] = frozenset()) -> None:
    """Check numerical values independently for each output path.

    Args:
        output: Candidate output.
        name: Module and sample identifier for diagnostics.
        excluded: Paths where the recorded eager call already produced nonfinite values.

    Raises:
        CorrectnessValueError: If a checked value is NaN or infinite.
    """
    for path, value in numeric_outputs(output):
        if path in excluded:
            continue
        label = f"{name}.{path}" if name else path
        if isinstance(value, torch.Tensor):
            if torch.isinf(value).any():
                raise CorrectnessValueError(f"Output tensor {label} contains infinity values")
            if torch.isnan(value).any():
                raise CorrectnessValueError(f"Output tensor {label} contains NaN values")
        elif not math.isfinite(value):
            raise CorrectnessValueError(f"Output(int, float) {label} is not finite")


def _check_output_tensor_shapes(expected: SampleMetadata, actual: SampleMetadata):
    """Check if the output tensor shapes are the same as the original output tensor shapes."""
    errors = []
    expected_tensors = dict(expected.tensor_data)
    actual_tensors = dict(actual.tensor_data)
    if len(expected_tensors) != len(actual_tensors):
        errors.append(f"Expected {len(expected_tensors)} output tensor(s) but got {len(actual_tensors)}")

    for locator, expected_tensor in expected_tensors.items():
        actual_tensor = actual_tensors.get(locator)
        if actual_tensor is None:
            errors.append(f"Expected output tensor {locator.display_path} was not returned")
        elif not expected_tensor.matches(actual_tensor):
            errors.append(
                f"Expected tensor {locator.display_path} to have shape {expected_tensor.shape} but got {actual_tensor.shape}"
            )

    if errors:
        raise CorrectnessTensorShapeError(
            f"{len(errors)} error(s) related to output tensor shapes:\n- " + "\n- ".join(errors)
        )


def _check_post_input_metadata(
    expected: SampleMetadata,
    actual: SampleMetadata,
    name: str,
    *,
    ignored_input_paths: tuple[Locator, ...] = (),
) -> None:
    """Check that a backend reproduces the eager module's observable input mutations.

    Stateful modules may populate caches or advance indices through their inputs. A backend can
    return a valid output while missing these mutations, causing later calls to fail. This check
    compares tensor locations and shapes, plus non-tensor values as order-independent mappings.
    Tensor contents are not compared when their location and shape remain unchanged.
    Paths explicitly ignored after the recorded eager call are excluded from actual metadata,
    including descendants. Compiled execution may retain their pre-call values because ignored
    replacements are not replayed. Unexpected paths outside these exclusions still fail validation.

    Args:
        expected: Input metadata recorded after eager execution.
        actual: Input metadata captured after backend execution.
        name: Qualified backend name included in correctness errors.
        ignored_input_paths: Ignored object paths recorded in the forward effects specification, never inferred
            from missing expected metadata or from the backend's result.

    Raises:
        CorrectnessInputMutationError: If post-call tensor metadata or non-tensor values differ.
    """
    if ignored_input_paths:
        actual = SampleMetadata(
            tensor_data=tuple(
                (locator, spec)
                for locator, spec in actual.tensor_data
                if not any(ignored.is_prefix_of(locator) for ignored in ignored_input_paths)
            ),
            other_data=tuple(
                (locator, value)
                for locator, value in actual.other_data
                if not any(ignored.is_prefix_of(locator) for ignored in ignored_input_paths)
            ),
            strict=actual.strict,
        )

    try:
        _check_output_tensor_shapes(expected, actual)
    except CorrectnessTensorShapeError as exc:
        raise CorrectnessInputMutationError(
            f"Input mutations after executing {name} do not match eager execution: {exc}"
        ) from exc

    expected_other = dict(expected.other_data)
    actual_other = dict(actual.other_data)
    if expected_other != actual_other:
        raise CorrectnessInputMutationError(
            f"Input mutations after executing {name} do not match eager execution. "
            f"Expected post-call values {expected_other!r}, got {actual_other!r}."
            f"{identity_mismatch_hint(expected, actual)}"
        )
