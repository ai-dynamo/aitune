# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Export-derived static shape checks, without native compilation or a GPU."""

from collections import OrderedDict
from pathlib import Path
from unittest.mock import Mock, patch

import pytest
import torch
from torch import nn

from aitune.exceptions import AITuneUserInputError
from aitune.torch.backend.torch_inductor_aot_backend import TorchInductorAotBackend
from aitune.torch.checkpoint.storage_tasks import torch_load_with_custom_types
from aitune.torch.libs.exporting.torch_exporter import TorchExporter
from aitune.torch.module.sample_metadata import SampleMetadata
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.utils.aot_input_shapes import capture_static_input_shapes, check_static_input_shapes
from tests.toy_models.export_models import CodesModel
from tests.utilities.helpers import make_recorded_graph_spec, make_sample_store


def _graph_spec(model, sample):
    """Record the toy model with a batch size of one.

    Args:
        model: Module to record.
        sample: Positional and keyword inputs for one recorded call.

    Returns:
        The graph specification for the recorded call.
    """
    return make_recorded_graph_spec(model, sample, name="codes", batch_size=1)


def _capture(model, sample, **export_kwargs):
    """Export a recorded call with the requested shape hints.

    Args:
        model: Module to record.
        sample: Positional and keyword inputs for one recorded call.
        **export_kwargs: Optional dynamic_shapes declaration for the flat export inputs.

    Returns:
        The exported static input shapes and the graph specification used to interpret them.
    """
    graph_spec = _graph_spec(model, sample)
    with patch(
        "aitune.torch.libs.exporting.torch_exporter.build_dynamic_shapes",
        return_value=export_kwargs.get("dynamic_shapes"),
    ):
        result = TorchExporter().export(model, sample, graph_spec)
    return result.static_input_shapes, graph_spec


def _check_call(shapes, graph_spec, args, kwargs):
    """Apply the compiled input checks to a Python call.

    Args:
        shapes: Static dimensions and symbolic placeholders from export.
        graph_spec: Recorded signature and tensor paths for the call.
        args: Positional inputs to the model.
        kwargs: Keyword inputs to the model.

    Raises:
        AITuneUserInputError: An input rank or static dimension differs from the export.
    """
    arguments = graph_spec.forward_signature.normalize(args, kwargs).arguments
    flat_inputs = graph_spec.input_spec.flatten_tensors(arguments)
    check_static_input_shapes(shapes, graph_spec, flat_inputs)


@pytest.mark.parametrize("shape", [(1, 16, 49), (1, 16, 151), (1, 15, 55), (16, 55), (1, 16, 55, 1)])
def test_rejects_static_shape_or_rank_changes(shape):
    """Reject a change to any fixed dimension or to the input rank.

    Args:
        shape: Incompatible dimensions for the inference input.
    """
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    shapes, graph_spec = _capture(CodesModel(), sample)

    assert shapes == ((1, 16, 55),)
    with pytest.raises(AITuneUserInputError, match="incompatible compiled runner was not called"):
        _check_call(shapes, graph_spec, (torch.ones(shape, dtype=torch.int64),), {})


def test_accepts_same_shape_and_normalizes_keyword_call():
    """Accept a keyword input when the recorded call passed the tensor by position."""
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    shapes, graph_spec = _capture(CodesModel(), sample)

    _check_call(shapes, graph_spec, (), {"codes": sample[0][0]})


def test_preserves_symbolic_axes_and_checks_other_axes():
    """Vary the symbolic frame count while enforcing the fixed codebook count."""
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    shapes, graph_spec = _capture(
        CodesModel(), sample, dynamic_shapes={"flat_inputs": ({2: torch.export.Dim("frames", min=2, max=325)},)}
    )

    assert shapes == ((1, 16, None),)
    for frames in (2, 49, 151, 325):
        _check_call(shapes, graph_spec, (torch.ones(1, 16, frames, dtype=torch.int64),), {})
    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        _check_call(shapes, graph_spec, (torch.ones(1, 15, 49, dtype=torch.int64),), {})


def test_uses_exported_specialization_not_requested_dynamic_axis():
    """Retain a dimension that export fixes while tracing a shape-dependent branch."""

    class SpecializedModel(nn.Module):
        """Select an arithmetic operation using the frame count."""

        def forward(self, codes):
            """Branch on the final axis.

            Args:
                codes: Integer tensor with batch, codebook, and frame axes.

            Returns:
                The codes plus one for 55 frames, or minus one otherwise.
            """
            if codes.shape[-1] == 55:
                return codes + 1
            return codes - 1

    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    shapes, graph_spec = _capture(
        SpecializedModel(), sample, dynamic_shapes={"flat_inputs": ({2: torch.export.Dim.AUTO},)}
    )

    assert shapes == ((1, 16, 55),)
    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        _check_call(shapes, graph_spec, (torch.ones(1, 16, 49, dtype=torch.int64),), {})


def test_maps_nested_inputs_in_export_keyword_order():
    """Match each flattened tensor to its recorded path when keyword arguments change order."""

    class NestedModel(nn.Module):
        """Read tensors from separate positional and keyword containers."""

        def forward(self, left, *, right, scale=2):
            """Read one tensor from each container.

            Args:
                left: Mapping containing the codes tensor.
                right: Sequence containing the second tensor.
                scale: Multiplier for the codes.

            Returns:
                The scaled codes and the incremented second tensor.
            """
            return left["codes"] * scale, right[0] + 1

    left = {"codes": torch.ones(1, 16, 55, dtype=torch.int64)}
    right = [torch.ones(1, 7)]
    sample = ((), {"right": right, "scale": 2, "left": left})
    shapes, graph_spec = _capture(NestedModel(), sample)

    _check_call(shapes, graph_spec, (left,), {"scale": 2, "right": right})
    with pytest.raises(AITuneUserInputError, match="right"):
        _check_call(shapes, graph_spec, (left,), {"right": [torch.ones(1, 8)]})


def test_maps_repeated_tensor_objects_to_both_input_paths():
    """Check both paths even when they share a tensor during export."""

    class AliasedModel(nn.Module):
        """Accept the same tensor at two argument paths."""

        def forward(self, left, right):
            """Add the two arguments.

            Args:
                left: First input tensor.
                right: Second input tensor.

            Returns:
                Their elementwise sum.
            """
            return left + right

    shared = torch.ones(1, 16, 55, dtype=torch.int64)
    shapes, graph_spec = _capture(AliasedModel(), ((shared, shared), {}))

    assert shapes == ((1, 16, 55), (1, 16, 55))
    with pytest.raises(AITuneUserInputError, match="right"):
        _check_call(shapes, graph_spec, (shared, torch.ones(1, 16, 49, dtype=torch.int64)), {})


def test_rejects_exported_input_count_mismatch():
    """Reject a two-input export paired with a single-input recording."""
    model = CodesModel()
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    graph_spec = _graph_spec(model, sample)

    class TwoInputs(nn.Module):
        """Export an extra tensor input absent from the recorded specification."""

        def forward(self, left, right):
            """Consume both exported inputs.

            Args:
                left: First input tensor.
                right: Second input tensor.

            Returns:
                Their elementwise sum.
            """
            return left + right

    exported = torch.export.export(TwoInputs(), (sample[0][0], sample[0][0]))
    with pytest.raises(RuntimeError, match="flat tensor input count"):
        capture_static_input_shapes(exported, graph_spec)


def test_rejects_non_tensor_exported_user_input():
    """Reject a scalar placeholder for a recorded tensor input."""
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    graph_spec = _graph_spec(CodesModel(), sample)

    class ScalarInput(nn.Module):
        """Export a scalar user input in place of a recorded tensor."""

        def forward(self, scale):
            """Expand a scalar into a tensor.

            Args:
                scale: Value for each output element.

            Returns:
                A two-element tensor filled with the scale.
            """
            return torch.ones(2) * scale

    exported = torch.export.export(ScalarInput(), (2,))
    with pytest.raises(RuntimeError, match="is not a tensor"):
        capture_static_input_shapes(exported, graph_spec)


def test_guard_preserves_flat_runner_and_mutable_input_restoration(mocker, tmp_path):
    """Restore cache updates after a valid call and reject invalid calls before mutation.

    Args:
        mocker: Pytest fixture that replaces native compilation and loading.
        tmp_path: Temporary directory for this test's files.
    """

    class StatefulDecoder(nn.Module):
        """Update caller-owned cache state and return a separate output."""

        def forward(self, codes, *, state):
            """Replace the cache with the biased codes.

            Args:
                codes: Integer tensor with batch, codebook, and frame axes.
                state: Caller-owned mapping that holds the bias and cache.

            Returns:
                An audio mapping containing the doubled codes.
            """
            state["cache"] = codes + state["bias"]
            return {"audio": codes * 2}

    model = StatefulDecoder()
    codes = torch.ones(1, 16, 55, dtype=torch.int64)
    bias = torch.ones(1, 16, 55, dtype=torch.int64)
    sample = ((), {"state": {"cache": None, "bias": bias}, "codes": codes})
    graph_spec = _graph_spec(model, sample)

    def compile_package(*args, **kwargs):
        """Write a placeholder package for the mocked loader.

        Args:
            *args: Positional arguments from the compiler call.
            **kwargs: Compiler options, including the destination package_path.
        """
        Path(kwargs["package_path"]).write_bytes(b"mock compiled package")

    mocker.patch.object(torch._inductor, "aoti_compile_and_package", side_effect=compile_package)
    runner = Mock(return_value=(codes * 2, codes + bias))
    mocker.patch.object(torch._inductor, "aoti_load_package", return_value=runner)
    backend = TorchInductorAotBackend().build(
        model, graph_spec, make_sample_store([sample], tmp_path), device=torch.device("cpu"), cache_dir=tmp_path
    )
    state = {"bias": bias, "cache": None}

    output = backend.infer(codes, state=state)

    runner.assert_called_once_with(codes, bias)
    torch.testing.assert_close(output, {"audio": codes * 2})
    torch.testing.assert_close(state["cache"], codes + bias)
    runner.reset_mock()
    state["cache"] = None
    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        backend.infer(torch.ones(1, 16, 49, dtype=torch.int64), state=state)
    runner.assert_not_called()
    assert state["cache"] is None
    for bad_state in ({"cache": None}, {"bias": None, "cache": None}):
        with pytest.raises(AITuneUserInputError, match="Cannot read the compiled AOT tensor inputs"):
            backend.infer(codes, state=bad_state)
        runner.assert_not_called()


@pytest.fixture
def compiled_backend(mocker, tmp_path):
    """Build a fixed-shape backend with a mock native runner.

    Args:
        mocker: Pytest fixture that replaces native compilation and loading.
        tmp_path: Temporary directory for this test's files.

    Returns:
        The built backend, mock runner, and sample used to compile it.
    """
    model = CodesModel()
    sample = ((torch.ones(1, 16, 55, dtype=torch.int64),), {})
    graph_spec = _graph_spec(model, sample)

    def compile_package(*args, **kwargs):
        """Write a placeholder package for the mocked loader.

        Args:
            *args: Positional arguments from the compiler call.
            **kwargs: Compiler options, including the destination package_path.
        """
        Path(kwargs["package_path"]).write_bytes(b"mock compiled package")

    mocker.patch.object(torch._inductor, "aoti_compile_and_package", side_effect=compile_package)
    runner = mocker.patch.object(
        torch._inductor, "aoti_load_package", return_value=Mock(return_value=(model(*sample[0]),))
    ).return_value
    backend = TorchInductorAotBackend().build(
        model, graph_spec, make_sample_store([sample], tmp_path), device=torch.device("cpu"), cache_dir=tmp_path
    )
    return backend, runner, sample


@pytest.mark.parametrize("check_graph", [True, False])
def test_guard_precedes_runner_through_tuned_module(compiled_backend, check_graph):
    """Check inputs during both tuned-module dispatch paths.

    Args:
        compiled_backend: Fixture containing the backend, its mock runner, and its recorded sample.
        check_graph: Select graph-matching dispatch or direct dispatch to the only backend.
    """
    backend, runner, sample = compiled_backend
    graph_spec = backend._graph_spec
    metadata = SampleMetadata.from_inputs(graph_spec.forward_signature.normalize(*sample).arguments)
    tuned = TunedModule(OrderedDict([(metadata, backend)]), "decoder", graph_spec.forward_signature, check_graph)

    output = tuned(sample[0][0])
    torch.testing.assert_close(output, sample[0][0] + 1)
    runner.assert_called_once_with(sample[0][0])
    runner.reset_mock()
    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        tuned(torch.ones(1, 16, 49, dtype=torch.int64))
    runner.assert_not_called()


def test_checkpoint_round_trip_preserves_guard(compiled_backend, tmp_path):
    """Check valid and invalid inputs after restoring a serialized backend.

    Args:
        compiled_backend: Fixture containing the backend, its mock runner, and its recorded sample.
        tmp_path: Temporary directory for this test's files.
    """
    backend, runner, sample = compiled_backend
    path = tmp_path / "backend.pth"
    torch.save(backend.to_dict(), path)
    restored = TorchInductorAotBackend.from_dict(None, torch_load_with_custom_types(path))
    restored.activate()

    assert restored._static_input_shapes == ((1, 16, 55),)
    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        restored.infer(torch.ones(1, 16, 49, dtype=torch.int64))
    runner.assert_not_called()
    codes = sample[0][0]
    torch.testing.assert_close(restored.infer(codes=codes), codes + 1)
    runner.assert_called_once_with(codes)


def test_legacy_checkpoint_cannot_bypass_guard(compiled_backend):
    """Require a rebuild when a checkpoint lacks exported input shapes.

    Args:
        compiled_backend: Fixture containing the backend, its mock runner, and its recorded sample.
    """
    backend, runner, sample = compiled_backend
    state = backend.to_dict()
    del state[TorchInductorAotBackend.STATE_STATIC_INPUT_SHAPES]
    restored = TorchInductorAotBackend.from_dict(None, state)
    restored.activate()

    with pytest.raises(RuntimeError, match="Rebuild or re-tune"):
        restored.infer(*sample[0], **sample[1])
    runner.assert_not_called()


def test_optional_deployment_metadata_cannot_disable_guard(compiled_backend):
    """Enforce static shapes even when the optional deployment call contract is unavailable.

    Args:
        compiled_backend: Fixture containing the backend, its mock runner, and its recorded sample.
    """
    backend, runner, _ = compiled_backend
    backend._pt2_call_contract = None
    backend._pt2_call_contract_error = "optional deployment metadata unavailable"

    with pytest.raises(AITuneUserInputError, match="exported graph requires"):
        backend.infer(torch.ones(1, 16, 49, dtype=torch.int64))
    runner.assert_not_called()
