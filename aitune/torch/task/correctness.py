# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Correctness checking utilities."""

import copy
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, cast

import numpy as np
import torch

from aitune.torch.distributed import coordinator
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import Locator
from aitune.torch.module.sample_metadata import SampleMetadata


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

    Compare with exact output shapes when recording observed a single result for the same input shapes.
    For an unobserved or ambiguous boundary, check the recorded output structure and fixed dimensions.
    Per-axis output bounds do not tell us which output shape belongs to a given input shape.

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
            recorded_shapes = graph_spec.get_recorded_output_shapes(args, kwargs)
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
            try:
                _check_output_tensor_shapes(
                    graph_spec.output_spec,
                    outputs_metadata,
                    recorded_shapes=recorded_shapes,
                )
            except CorrectnessTensorShapeError as exc:
                raise CorrectnessTensorShapeError(
                    f"Output shapes for {name} with {boundary_name} input shapes do not match: {exc}"
                ) from exc


def check_inference_output_correctness(
    data: Iterable[tuple[tuple, dict]],
    graph_spec: GraphSpec,
    infer: Callable[..., Any],
    name: str,
):
    """Check recorded-sample output and post-call input correctness.

    Args:
        data: Recorded samples to run through inference.
        graph_spec: Recorded output metadata and pre/post-call input contract.
        infer: Inference callable to validate.
        name: Name of the module or backend being checked.

    Returns:
        None.

    Raises:
        CorrectnessValueError: If any output value is NaN or infinite.
        CorrectnessTensorShapeError: If inferred output tensor shapes do not match the expected metadata.
        CorrectnessInputMutationError: If post-call inputs do not match eager execution.
    """
    for sample_index, (args, kwargs) in enumerate(data):
        with coordinator.raise_if_any_rank_fails(f"Inference correctness check (sample {sample_index})"):
            call_args, call_kwargs = copy.deepcopy((args, kwargs))
            with torch.no_grad():
                outputs = infer(*call_args, **call_kwargs)
            _check_output_correctness(outputs, name=f"{name}.output")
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
        _resize_sample_to_shape(sample, graph_spec, shape_attr="min_shape"),
        _resize_sample_to_shape(sample, graph_spec, shape_attr="max_shape"),
    ]


def _check_output_correctness(output: Any, name: str = "output", depth: int = 0):  # noqa: C901
    """Check if model outputs contain any NaN or infinity values.

    Args:
        output: Model outputs. Dict, list, tensors or scalars. Strings are ignored.
        name: Name of the output. If not provided, the name will be inferred from the output type.
        depth: Depth of the output. Auxiliary variable for recursive calls.

    Note:
        Numpy arrays are converted to torch tensors.
        Objects raise an error.

    Raises:
        CorrectnessCheckError: If any output contains NaN or infinity values
        ValueError: If output does not contain tensors or scalars
    """
    if output is None:
        return

    if isinstance(output, int | float):
        if not math.isfinite(output):
            raise CorrectnessValueError(f"Output(int, float) {name} is not finite")
        return

    if isinstance(output, str):
        return

    if isinstance(output, Sequence):
        for i, value in enumerate(output):
            _check_output_correctness(value, f"{name}[{i}]", depth + 1)
        return

    if isinstance(output, dict):
        for key, value in output.items():
            _check_output_correctness(value, f"{name}['{key}']", depth + 1)
        return

    if isinstance(output, np.ndarray):
        output = torch.from_numpy(output)

    if isinstance(output, torch.Tensor):
        if torch.isinf(output).any():
            raise CorrectnessValueError(f"Output tensor {name} contains infinity values")

        if torch.isnan(output).any():
            raise CorrectnessValueError(f"Output tensor {name} contains NaN values")


def _check_output_tensor_shapes(
    expected: SampleMetadata,
    actual: SampleMetadata,
    *,
    recorded_shapes: Mapping[Locator, tuple[int, ...]] | None = None,
):
    """Compare output shapes, using a concrete observation when available."""
    errors = []
    expected_tensors = dict(expected.tensor_data)
    actual_tensors = dict(actual.tensor_data)
    if len(expected_tensors) != len(actual_tensors):
        errors.append(f"Expected {len(expected_tensors)} output tensor(s) but got {len(actual_tensors)}")

    for locator, expected_tensor in expected_tensors.items():
        actual_tensor = actual_tensors.get(locator)
        if actual_tensor is None:
            errors.append(f"Expected output tensor {locator.display_path} was not returned")
            continue
        recorded_shape = None if recorded_shapes is None else recorded_shapes.get(locator)
        expected_shape = expected_tensor.shape if recorded_shape is None else list(recorded_shape)
        shapes_match = (
            expected_tensor.matches(actual_tensor) if recorded_shape is None else expected_shape == actual_tensor.shape
        )
        if not shapes_match:
            errors.append(
                f"Expected tensor {locator.display_path} to have shape {expected_shape} but got {actual_tensor.shape}"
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
        )


def _resize_sample_to_shape(
    sample: tuple[tuple, dict],
    graph_spec: GraphSpec,
    *,
    shape_attr: str,
) -> tuple[tuple, dict]:
    """Resize each tensor input in a sample to the requested TensorSpec shape attribute.

    Note: These samples are intended only for validating min and max shapes. Their tensor values may be
    numerically invalid and can produce NaN or Inf outputs.
    """
    args, kwargs = copy.deepcopy(sample)
    call_layout = graph_spec.forward_signature.capture_call_layout(args, kwargs)
    forward_inputs = graph_spec.forward_signature.normalize(args, kwargs)
    for locator, tensor_spec in graph_spec.input_spec.tensor_data:
        target_shape = getattr(tensor_spec, shape_attr)
        forward_inputs.arguments = cast(
            dict[str, Any],
            locator.set_value(
                forward_inputs.arguments,
                _resize_tensor(cast(torch.Tensor, locator.get_value(forward_inputs.arguments)), target_shape),
            ),
        )
    return call_layout.restore(forward_inputs.arguments)


def _resize_tensor(tensor: torch.Tensor, target_shape: list[int]) -> torch.Tensor:
    """Resize a tensor by slicing or repeating each axis to match a target shape.

    Note: These samples are intended only for validating min and max shapes. Their tensor values may be
    numerically invalid and can produce NaN or Inf outputs.
    """
    for axis, target_size in enumerate(target_shape):
        current_size = tensor.shape[axis]
        if current_size == target_size:
            continue
        slice_indices = [slice(None)] * tensor.ndim
        if current_size > target_size:
            slice_indices[axis] = slice(target_size)
            tensor = tensor[tuple(slice_indices)]
            continue

        slice_indices[axis] = slice(1)
        tensor = tensor[tuple(slice_indices)]
        repeat_indices = [1] * tensor.ndim
        repeat_indices[axis] = target_size
        tensor = tensor.repeat(repeat_indices)
    return tensor
