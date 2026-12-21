# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Torch Export through the flat tensor boundary."""

import inspect
import socket
import weakref

import pytest
import torch
import torch.distributed as dist
from torch._dynamo.exc import UserError
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor._dtensor_spec import DTensorSpec
from torch.distributed.tensor.parallel import ColwiseParallel, parallelize_module
from torch.fx.experimental.symbolic_shapes import ConstraintViolationError
from torch.utils import _pytree

from aitune.torch.dynamic_shapes import DynamicDim
from aitune.torch.libs.exporting import TorchExporter
from tests.toy_models import ToyNestedInputModel
from tests.utilities.helpers import make_graph_spec, requires_cuda, update_input_spec

# PyTorch 2.8 lacks check_guards; inspect the API because CI also uses prerelease builds.
_MODULE_GUARD_KWARGS = (
    {"check_guards": False}
    if "check_guards" in inspect.signature(torch.export.ExportedProgram.module).parameters
    else {}
)


class BatchMultiplierModel(torch.nn.Module):
    def forward(self, x, doubled):
        return x + 1, doubled + 1


class ShapeBranchModel(torch.nn.Module):
    def __init__(self, axis):
        super().__init__()
        self.axis = axis

    def forward(self, x):
        if x.shape[self.axis] == 4:
            return x + 1
        return x - 1


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "non-strict"])
@pytest.mark.parametrize("axis", [0, 1], ids=["batch", "sequence"])
def test_export_rejects_specialization_of_observed_varying_axes(strict, axis):
    model = ShapeBranchModel(axis).eval()
    first_shape = (4, 3) if axis == 0 else (1, 4)
    second_shape = (8, 3) if axis == 0 else (1, 8)
    sample = ((torch.ones(first_shape),), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]), batch_size=first_shape[0])
    update_input_spec(graph_spec, ((torch.ones(second_shape),), {}), batch_size=second_shape[0])

    with pytest.raises((UserError, ConstraintViolationError)):
        TorchExporter(strict=strict).export(model, sample, graph_spec)


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "non-strict"])
def test_export_preserves_dynamic_spatial_axes_with_divisibility_guards(strict):
    model = torch.nn.PixelUnshuffle(2).eval()
    sample = ((torch.randn(1, 3, 8, 8),), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]), batch_size=1)
    update_input_spec(graph_spec, ((torch.randn(1, 3, 16, 16),), {}), batch_size=1)

    result = TorchExporter(strict=strict).export(model, sample, graph_spec)
    exported_module = result.exported_program.module(**_MODULE_GUARD_KWARGS)

    # Include intermediate and rectangular inputs: valid shapes need not be powers of two or square.
    for height, width in ((8, 8), (12, 16), (16, 8)):
        x = torch.randn(1, 3, height, width)
        torch.testing.assert_close(exported_module(x), (model(x),))


@pytest.mark.parametrize("strict", [None, False, True])
def test_export_uses_non_strict_by_default_and_respects_explicit_mode(mocker, strict):
    """Successful capture needs only the requested mode and no fallback check.

    Args:
        mocker: Observe the real export.
        strict: Automatic mode or the explicit tracing request.
    """
    model = torch.nn.Linear(8, 8).eval()
    x = torch.randn(2, 8)
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))
    capture = mocker.spy(torch.export, "export")

    result = TorchExporter(strict=strict).export(model, sample, graph_spec, device=x.device)

    assert [call.kwargs["strict"] for call in capture.call_args_list] == [strict is True]
    torch.testing.assert_close(result.exported_program.module()(x), (model(x),))


@requires_cuda
@pytest.mark.parametrize(
    "free,retry", [(1, False), (1024, True), (None, False)], ids=["limited", "sufficient", "unknown"]
)
def test_cuda_strict_retry_requires_available_memory(mocker, free, retry):
    """Only retry a failed non-strict capture when a second weight copy fits.

    Args:
        mocker: Inject the capture failure and simulate available memory.
        free: Free GPU bytes, or None if the CUDA query fails.
        retry: Whether a strict attempt should follow the failed non-strict capture.
    """
    model = torch.nn.Linear(8, 8, device="cuda").eval()
    x = torch.randn(2, 8, device="cuda")
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))
    error = RuntimeError("non-strict capture failed")
    export = torch.export.export
    memory = mocker.patch("torch.cuda.mem_get_info", return_value=(free, 4096))
    if free is None:
        memory.side_effect = RuntimeError("query unavailable")

    def capture(*args, **kwargs):
        if not kwargs["strict"]:
            memory.assert_not_called()
            raise error
        return export(*args, **kwargs)

    calls = mocker.patch("torch.export.export", side_effect=capture)
    if retry:
        result = TorchExporter().export(model, sample, graph_spec, device=x.device)
        torch.testing.assert_close(result.exported_program.module()(x), (model(x),))
        assert [call.kwargs["strict"] for call in calls.call_args_list] == [False, True]
    else:
        with pytest.raises(RuntimeError) as failure:
            TorchExporter().export(model, sample, graph_spec, device=x.device)
        assert failure.value is error
        assert [call.kwargs["strict"] for call in calls.call_args_list] == [False]


@pytest.mark.parametrize("strict", [False, True])
def test_explicit_tracing_failure_does_not_change_modes(mocker, strict):
    """Explicit export requests never retry with the other mode.

    Args:
        mocker: Fail the requested capture.
        strict: Requested tracing mode.
    """
    model = torch.nn.Identity()
    sample = ((torch.ones(2),), {})
    spec = make_graph_spec(model.forward, sample, model(*sample[0]))
    capture = mocker.patch("torch.export.export", side_effect=RuntimeError("capture failed"))
    with pytest.raises(RuntimeError, match="capture failed"):
        TorchExporter(strict=strict).export(model, sample, spec)
    assert [call.kwargs["strict"] for call in capture.call_args_list] == [strict]


def test_export_releases_failed_trace_before_retry(monkeypatch):
    """A retained exception must not pin the failed trace's temporary weight copy.

    Args:
        monkeypatch: Inject a failure into non-strict tracing.
    """
    model = torch.nn.Linear(4, 4)
    sample = ((torch.ones(2, 4),), {})
    spec = make_graph_spec(model.forward, sample, model(*sample[0]))
    export = torch.export.export
    references = []

    def fail_non_strict(*args, **kwargs):
        if not kwargs["strict"]:
            clone = model.weight.detach().clone()
            references.append(weakref.ref(clone))
            raise RuntimeError("trace failed")
        assert references[0]() is None
        return export(*args, **kwargs)

    monkeypatch.setattr(torch.export, "export", fail_non_strict)
    result = TorchExporter().export(model, sample, spec)
    torch.testing.assert_close(result.exported_program.module()(*sample[0]), (model(*sample[0]),))


@pytest.mark.parametrize("wrapped", [False, True])
@pytest.mark.parametrize("error_type", [torch.OutOfMemoryError, MemoryError])
def test_export_propagates_out_of_memory_without_retry(mocker, error_type, wrapped):
    """Let backend recovery handle the original OOM after a single non-strict attempt.

    Args:
        mocker: Inject an allocation failure without exhausting device memory.
        error_type: CUDA or host allocation failure.
        wrapped: Whether the exporter wrapped the allocation error in a tracing error.
    """
    model = torch.nn.Identity().eval()
    x = torch.ones(2)
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))
    error = error_type("out of memory")
    if wrapped:
        wrapper = RuntimeError("trace failed")
        wrapper.__cause__ = error
        error = wrapper
    export = mocker.patch("torch.export.export", side_effect=error)

    with pytest.raises(type(error)) as failure:
        TorchExporter().export(model, sample, graph_spec)

    assert failure.value is error
    assert [call.kwargs["strict"] for call in export.call_args_list] == [False]


def test_export_preserves_both_capture_errors(mocker):
    """Keep the original non-strict failure available when strict tracing also fails.

    Args:
        mocker: Supply distinct errors from each mode.
    """
    model = torch.nn.Identity()
    sample = ((torch.ones(2),), {})
    spec = make_graph_spec(model.forward, sample, model(*sample[0]))
    first = RuntimeError("non-strict failure")
    second = ValueError("strict failure")
    capture = mocker.patch("torch.export.export", side_effect=[first, second])
    with pytest.raises(ValueError) as failure:
        TorchExporter().export(model, sample, spec)
    assert failure.value is second and failure.value.__cause__ is first
    assert [call.kwargs["strict"] for call in capture.call_args_list] == [False, True]


def test_export_retries_rejected_constraints_with_bounded_dynamic_hints(mocker):
    class StridedSpatialModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = torch.nn.Conv2d(3, 4, kernel_size=7, stride=2, padding=3)
            self.pool = torch.nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        def forward(self, x):
            return self.pool(self.conv(x))

    model = StridedSpatialModel().eval()
    sample = ((torch.randn(1, 3, 128, 128),), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]), batch_size=1)
    update_input_spec(graph_spec, ((torch.randn(1, 3, 192, 192),), {}), batch_size=1)
    real_export = torch.export.export
    first_attempt = True

    def reject_explicit_constraints(*args, **kwargs):
        nonlocal first_attempt
        if first_attempt:
            first_attempt = False
            raise ConstraintViolationError("constraint violation")
        return real_export(*args, **kwargs)

    export = mocker.patch("torch.export.export", side_effect=reject_explicit_constraints)

    result = TorchExporter(
        use_dynamic=False,
        strict=False,
        fallback_to_dynamic_hints=True,
    ).export(model, sample, graph_spec)

    assert export.call_count == 2
    assert result.dynamic_shapes is not None
    height = result.dynamic_shapes["flat_inputs"][0][2]
    width = result.dynamic_shapes["flat_inputs"][0][3]
    assert isinstance(height, torch.export.dynamic_shapes._DimHint)
    assert (height.min, height.max) == (128, 192)
    assert height is width
    # The bounded hints are asserted above; Torch 2.9's generated guards can reference an undefined `L`.
    output = result.exported_program.module(**_MODULE_GUARD_KWARGS)(torch.randn(1, 3, 192, 192))
    assert output[0].shape == (1, 4, 48, 48)


@pytest.mark.parametrize("use_dynamic", [True, False], ids=["dynamic-hints", "bounded"])
def test_export_supports_nested_dynamic_inputs(use_dynamic):
    model = ToyNestedInputModel().eval()
    samples = model.samples(batch_sizes=[2, 4])
    graph_spec = model.graph_spec(batch_sizes=[2, 4])

    export_result = TorchExporter(use_dynamic=use_dynamic).export(model, samples[0], graph_spec)
    exported_module = export_result.exported_program.module(**_MODULE_GUARD_KWARGS)

    assert export_result.dynamic_shapes is not None
    for args, kwargs in samples:
        with torch.no_grad():
            expected = model(*args, **kwargs)
        arguments = graph_spec.forward_signature.normalize(args, kwargs).arguments
        flat_inputs = graph_spec.input_spec.flatten_tensors(arguments)
        actual = exported_module(*flat_inputs)
        torch.testing.assert_close(actual, (expected,))


@pytest.mark.skipif(
    tuple(int(component) for component in torch.__version__.split(".")[:2]) < (2, 9),
    reason="Requires PyTorch 2.9 or newer",
)
def test_export_supports_different_batch_axis_multipliers():
    model = BatchMultiplierModel().eval()
    samples = [
        ((torch.ones(1, 4), torch.ones(2, 4)), {}),
        ((torch.ones(2, 4), torch.ones(4, 4)), {}),
    ]
    graph_spec = make_graph_spec(model.forward, samples[0], model(*samples[0][0]), batch_size=1)
    update_input_spec(graph_spec, samples[1], batch_size=2)

    export_result = TorchExporter().export(model, samples[0], graph_spec)
    exported_module = export_result.exported_program.module()

    for args, _ in samples:
        expected = model(*args)
        actual = exported_module(*args)
        torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(
    tuple(int(component) for component in torch.__version__.split(".")[:2]) != (2, 9),
    reason="Regression in PyTorch 2.9 guard generation",
)
@pytest.mark.parametrize("strict", [True, False], ids=["strict", "non-strict"])
def test_export_preserves_shared_spatial_dimension_guard(strict):
    model = torch.nn.ReLU()
    x = torch.randn(4, 4)
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))
    spatial = DynamicDim("spatial", min=2, opt=4, max=8)
    graph_spec.dynamic_shapes = {"input": (spatial, spatial)}

    program = TorchExporter(use_dynamic=False, strict=strict).export(model, sample, graph_spec).exported_program
    exported_module = program.run_decompositions().module()
    value = torch.randn(6, 6)
    torch.testing.assert_close(exported_module(value), (model(value),))
    with pytest.raises((AssertionError, RuntimeError), match=r"Guard failed|shape"):
        exported_module(torch.ones(6, 7))


@pytest.mark.parametrize("strict", [False, True])
def test_export_accepts_doubled_batch_recorded_above_one(strict):
    model = torch.nn.Linear(4, 4).eval()
    sample = ((torch.ones(4, 4),), {})
    graph_spec = make_graph_spec(model.forward, sample, model(*sample[0]), batch_size=2)
    update_input_spec(graph_spec, ((torch.ones(6, 4),), {}), batch_size=3)

    result = TorchExporter(use_dynamic=False, strict=strict, fallback_to_dynamic_hints=False).export(
        model, sample, graph_spec
    )
    exported = result.exported_program.module()

    for rows in (4, 6):
        x = torch.randn(rows, 4)
        torch.testing.assert_close(exported(x), (model(x),))


@pytest.fixture
def dtensor_spec_registry():
    """Remove the process-wide DTensorSpec registration added by an export."""
    registered = DTensorSpec in _pytree.SUPPORTED_NODES
    yield
    if not registered and DTensorSpec in _pytree.SUPPORTED_NODES:
        _pytree._deregister_pytree_node(DTensorSpec)


@pytest.fixture
def single_rank_mesh(tmp_path, monkeypatch):
    interfaces = {name for _, name in socket.if_nameindex()}
    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo" if "lo" in interfaces else "lo0")
    dist.init_process_group("gloo", init_method=f"file://{tmp_path / 'rendezvous'}", rank=0, world_size=1)
    try:
        yield init_device_mesh("cpu", (1,))
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "non-strict"])
def test_export_supports_tensor_parallel_modules(strict, single_rank_mesh, dtensor_spec_registry):
    model = parallelize_module(torch.nn.Linear(3, 4), single_rank_mesh, ColwiseParallel()).eval()
    x = torch.randn(2, 3)
    sample = ((x,), {})
    expected = model(x)
    graph_spec = make_graph_spec(model.forward, sample, expected)

    export_result = TorchExporter(strict=strict).export(model, sample, graph_spec)
    output = export_result.exported_program.module()(x)

    torch.testing.assert_close(output, (expected,))


def test_export_does_not_register_dtensor_spec_for_dynamic_shapes(mocker, single_rank_mesh, dtensor_spec_registry):
    if DTensorSpec in _pytree.SUPPORTED_NODES:
        pytest.skip("DTensorSpec is already registered in this process")
    model = parallelize_module(torch.nn.Linear(3, 4), single_rank_mesh, ColwiseParallel()).eval()
    samples = [((torch.randn(2, 3),), {}), ((torch.randn(4, 3),), {})]
    graph_spec = make_graph_spec(model.forward, samples[0], model(*samples[0][0]), batch_size=2)
    update_input_spec(graph_spec, samples[1], batch_size=4)
    mocker.patch("torch.export.export")

    TorchExporter().export(model, samples[0], graph_spec)

    assert DTensorSpec not in _pytree.SUPPORTED_NODES


def test_export_does_not_register_dtensor_spec_for_local_modules(dtensor_spec_registry):
    if DTensorSpec in _pytree.SUPPORTED_NODES:
        pytest.skip("DTensorSpec is already registered in this process")
    model = torch.nn.Identity().eval()
    x = torch.ones(2)
    sample = ((x,), {})
    graph_spec = make_graph_spec(model.forward, sample, model(x))

    TorchExporter().export(model, sample, graph_spec)

    assert DTensorSpec not in _pytree.SUPPORTED_NODES
