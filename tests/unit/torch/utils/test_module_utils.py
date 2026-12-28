# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PyTorch module utilities."""

import gc
import logging
import weakref
from collections import UserDict

import pytest
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel

from aitune.global_context import MODULE_CONTEXT_KEY, global_context
from aitune.torch.backend.backend import BuildMode
from aitune.torch.distributed import has_distributed_placement, is_distributed_module
from aitune.torch.module.locator import Locator
from aitune.torch.utils.memory import cpu_cleanup, release_failed_tuning_memory, release_transient_memory
from aitune.torch.utils.module import (
    count_parameters,
    format_num_parameters,
    keep_on_device,
    move_module_to_device,
    move_tensors_to_device,
    offload,
    offload_after_tuning,
    offload_before_activation,
    release_kept_on_device,
)
from tests.utilities.helpers import requires_cuda


def test_gc_collect_skips_collection_during_pytest(mocker, monkeypatch):
    from aitune.torch.utils.memory import gc_collect

    collect = mocker.patch("aitune.torch.utils.memory.gc.collect")

    gc_collect()

    collect.assert_not_called()
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    gc_collect()
    collect.assert_called_once()


@pytest.mark.parametrize("host_cache", ["missing", "uninitialized", "available", "failed"])
def test_cpu_cleanup_always_attempts_heap_trim(host_cache, monkeypatch, mocker):
    """Heap trimming remains available independently of pinned allocator support.

    Args:
        host_cache: Simulated PyTorch host allocator capability.
        monkeypatch: Expose the selected allocator API.
        mocker: Observe allocator and heap cleanup without touching real CUDA state.
    """
    trim = mocker.patch("aitune.torch.utils.memory.cpu_cleanup_low_level")
    release = mocker.Mock()
    if host_cache == "missing":
        monkeypatch.delattr(torch.accelerator, "empty_host_cache", raising=False)
    else:
        monkeypatch.setattr(torch.accelerator, "empty_host_cache", release, raising=False)
    if host_cache == "failed":
        release.side_effect = RuntimeError("pinned allocator unavailable")
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: host_cache != "uninitialized")

    cpu_cleanup()

    trim.assert_called_once_with()
    if host_cache in {"available", "failed"}:
        release.assert_called_once_with()
    else:
        release.assert_not_called()


@pytest.mark.parametrize(
    "num_params,expected",
    [(100, 100), (1_000, 1000), (100_000, 100000), (1_000_000, 1000000), (1_000_000_000, 1000000000)],
)
def test_count_parameters(num_params, expected):
    """Test count_parameters with deeply nested modules."""
    module = nn.Sequential(
        nn.Linear(num_params, 1, bias=False, device="meta"),
    )
    result = count_parameters(module)

    assert result == expected


@pytest.mark.parametrize(
    "num_params,expected",
    [(100, "100"), (1_000, "1.0K"), (100_000, "100.0K"), (1_000_000, "1.0M"), (1_000_000_000, "1.0B")],
)
def test_format_num_parameters(num_params, expected):
    """Test count_parameters with deeply nested modules."""
    result = format_num_parameters(num_params)

    assert result == expected


@requires_cuda
@pytest.mark.parametrize("buffer_only", [False, True], ids=["parameter", "buffer"])
def test_restore_to_cuda_releases_cyclic_host_references(monkeypatch, device, buffer_only):
    """A completed CPU transfer should not leave unreachable weight aliases in memory."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST")
    module = nn.Module()
    if buffer_only:
        module.register_buffer("weight", torch.ones(8, 8))
    else:
        module.register_parameter("weight", nn.Parameter(torch.ones(8, 8)))
    alias = module.get_buffer("weight").detach() if buffer_only else module.get_parameter("weight").detach()
    reference = weakref.ref(alias)
    cycle: list[object] = [alias]
    cycle.append(cycle)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del alias, cycle
        move_module_to_device(module, device)
        assert module.weight.is_cuda
        assert reference() is None
        torch.testing.assert_close(module.weight.cpu(), torch.ones(8, 8))
    finally:
        if was_enabled:
            gc.enable()


@requires_cuda
def test_restore_to_cuda_survives_metrics_failure(device, mocker, caplog):
    """A failed diagnostic must leave the transferred module ready for inference."""
    module = nn.Linear(4, 4)
    value = torch.ones(1, 4)
    expected = module(value).detach()
    mocker.patch("aitune.torch.utils.memory.get_default_collector", side_effect=RuntimeError("collector offline"))

    move_module_to_device(module, device)

    torch.testing.assert_close(module(value.to(device)).cpu(), expected)
    assert "Could not sample memory" in caplog.text


def test_ordinary_module_is_not_distributed():
    assert not is_distributed_module(nn.Linear(2, 2))


def test_distributed_module_uses_enabled_integration_detector(mocker):
    detector = mocker.patch("aitune.torch.distributed.is_integration_distributed_module", return_value=True)
    module = nn.Linear(2, 2)

    assert is_distributed_module(module)
    detector.assert_called_once_with(module)


def test_distributed_module_detects_dtensor_parameters(mocker):
    module = nn.Linear(2, 2)
    mocker.patch("aitune.torch.distributed.DTensor", nn.Parameter)

    assert is_distributed_module(module)


def test_distributed_module_detects_distributed_children():
    distributed_identity = type("DistributedIdentity", (nn.Identity,), {"__module__": "torch.distributed.test"})
    module = nn.Sequential(distributed_identity())

    assert is_distributed_module(module)


def test_distributed_module_detects_distributed_data_parallel():
    module = object.__new__(DistributedDataParallel)

    assert is_distributed_module(module)


@pytest.fixture(params=[0, 1, 2], ids=["root-ddp", "child-ddp", "nested-ddp"])
def ddp_module_tree(request):
    # Only wrapper identity and registered state matter here; no process group or DDP execution is needed.
    wrapper = object.__new__(DistributedDataParallel)
    nn.Module.__init__(wrapper)
    wrapper.module = nn.Linear(2, 2)
    wrapper.register_buffer("placement_buffer", torch.ones(2))
    module = wrapper
    for _ in range(request.param):
        module = nn.Sequential(nn.Linear(2, 2), module)
    return module


def test_ddp_module_tree_has_distributed_placement(ddp_module_tree):
    assert has_distributed_placement(ddp_module_tree)
    assert is_distributed_module(ddp_module_tree)


@pytest.mark.parametrize("move", [move_module_to_device, offload], ids=["restore", "offload"])
def test_ddp_module_tree_preserves_placement(ddp_module_tree, move, mocker):
    parameters = tuple(ddp_module_tree.parameters())
    buffers = tuple(ddp_module_tree.buffers())
    apply = mocker.spy(ddp_module_tree, "_apply")
    cleanup = mocker.patch("aitune.torch.utils.module.cleanup_memory")

    move(ddp_module_tree, device="meta")

    apply.assert_not_called()
    cleanup.assert_not_called()
    assert all(actual is expected for actual, expected in zip(ddp_module_tree.parameters(), parameters, strict=True))
    assert all(actual is expected for actual, expected in zip(ddp_module_tree.buffers(), buffers, strict=True))
    assert all(tensor.device.type == "cpu" for tensor in (*parameters, *buffers))


def test_integration_distributed_module_has_no_distributed_placement(mocker):
    mocker.patch("aitune.torch.distributed.is_integration_distributed_module", return_value=True)
    module = nn.Linear(2, 2)

    assert is_distributed_module(module)
    assert not has_distributed_placement(module)


def test_dtensor_module_has_distributed_placement(mocker):
    module = nn.Linear(2, 2)
    mocker.patch("aitune.torch.distributed.DTensor", nn.Parameter)

    assert has_distributed_placement(module)


def test_move_module_moves_ordinary_module():
    module = nn.Linear(2, 2)

    move_module_to_device(module, torch.device("meta"))

    assert next(module.parameters()).device.type == "meta"


def test_move_module_moves_integration_distributed_module(mocker):
    """Context-parallel modules replicate ordinary weights and can be restored after an offload."""
    mocker.patch("aitune.torch.distributed.is_integration_distributed_module", return_value=True)
    module = nn.Linear(2, 2)

    move_module_to_device(module, torch.device("meta"))

    assert next(module.parameters()).device.type == "meta"


def test_offload_releases_integration_distributed_module(mocker):
    """AOT backends must release replicated context-parallel weights before loading a compiled artifact."""
    mocker.patch("aitune.torch.distributed.is_integration_distributed_module", return_value=True)
    cleanup = mocker.patch("aitune.torch.utils.module.cleanup_memory")
    module = nn.Linear(2, 2)

    offload(module, device="meta")

    assert next(module.parameters()).device.type == "meta"
    cleanup.assert_called_once()


def test_move_module_preserves_distributed_module_placement(mocker):
    module = nn.Linear(2, 2)
    mocker.patch("aitune.torch.utils.module.has_distributed_placement", return_value=True)

    move_module_to_device(module, torch.device("meta"))

    assert next(module.parameters()).device.type == "cpu"


def test_move_tensors_preserves_dtensor_placement(mocker):
    tensor = torch.ones(2)
    mocker.patch("aitune.torch.utils.module.DTensor", torch.Tensor)

    result = move_tensors_to_device(({"tensor": tensor},), torch.device("meta"))

    assert result[0]["tensor"] is tensor


def test_move_tensors_moves_nested_ordinary_tensors():
    result = move_tensors_to_device(({"tensor": torch.ones(2)},), torch.device("meta"))

    assert result[0]["tensor"].device.type == "meta"


def test_move_tensors_moves_tensors_in_user_dict():
    value = UserDict({"tensor": torch.ones(2)})

    result = move_tensors_to_device(value, torch.device("meta"))

    assert result is value
    assert result["tensor"].device.type == "meta"


@pytest.mark.parametrize(
    "metadata",
    ["pending", {"child": "pending"}, {"child": {"step": 0, "ready": False, "optional": None}}],
    ids=["primitive", "nested", "deeply_nested"],
)
def test_move_tensors_preserves_metadata_in_registered_cache(metadata):
    class CacheState:
        values: dict
        metadata: object

    cache = CacheState()
    cache.values = {"keys": torch.ones(2), "dtype": torch.float32, "device": torch.device("cpu")}
    cache.metadata = metadata
    try:
        Locator.register_user_type(CacheState, only_tensors=False)

        result = move_tensors_to_device(({"cache": cache},), torch.device("meta"))

        assert result[0]["cache"] is cache
        assert cache.values["keys"].device.type == "meta"
        assert cache.values["dtype"] is torch.float32
        assert cache.values["device"] == torch.device("cpu")
        assert cache.metadata is metadata
    finally:
        Locator.unregister_user_type(CacheState)


@pytest.fixture
def simple_model():
    """Create a simple model for testing."""
    return nn.Sequential(
        nn.Linear(100, 50),
        nn.ReLU(),
        nn.Linear(50, 10),
    )


@pytest.fixture
def device():
    """Return CUDA device."""
    return torch.device("cuda:0")


@requires_cuda
def test_offload_moves_to_cpu_device(simple_model, device):
    """Test that offload replaces all parameters with CPU tensors.

    This frees GPU memory by replacing GPU tensors with CPU tensors,
    preserving the actual data.
    """
    # Move model to GPU
    simple_model.to(device)

    # Verify model is on GPU
    for param in simple_model.parameters():
        assert param.device.type == "cuda"

    # Offload weights to CPU (replaces parameter tensors)
    offload(simple_model, device="cpu")

    # Verify all parameters are now CPU tensors
    for param in simple_model.parameters():
        assert param.device.type == "cpu"


@requires_cuda
@pytest.mark.parametrize(
    "build_mode, expected_device",
    [(BuildMode.AHEAD_OF_TIME, "cpu"), (BuildMode.JUST_IN_TIME, "cuda")],
)
def test_offload_before_activation_preserves_original_weights(mocker, device, build_mode, expected_device):
    """Keep weights recoverable for fallback and on CUDA for a JIT winner.

    Args:
        mocker: Fixture for the selected backend's build mode.
        device: CUDA device used during profiling.
        build_mode: How the selected backend builds the module.
        expected_device: Expected location of the original weights before activation.
    """
    model = nn.Linear(8, 8, device=device)
    original = model.weight.detach().cpu()

    offload_before_activation(model, mocker.Mock(build_mode=build_mode))

    assert model.weight.device.type == expected_device
    torch.testing.assert_close(model.weight.cpu(), original)


@requires_cuda
def test_offload_logs_retained_cuda_weights_before_activation(device, mocker, caplog):
    """Report retained parameters separately from allocator and device memory.

    Args:
        device: CUDA device used during profiling.
        mocker: Supply deterministic memory counters and an AOT winner.
        caplog: Capture the offload diagnostics.
    """
    retained = nn.Linear(512, 512, bias=False, device=device, dtype=torch.float32)
    model = nn.Sequential(retained, nn.Linear(512, 512, bias=False, device=device, dtype=torch.float32))
    gib = 1024**3
    mocker.patch("torch.cuda.memory_allocated", side_effect=[3 * gib, gib])
    mocker.patch("torch.cuda.memory_reserved", side_effect=[4 * gib, 2 * gib])
    mocker.patch("torch.cuda.mem_get_info", side_effect=[(5 * gib, 10 * gib), (7 * gib, 10 * gib)])
    keep_on_device([retained.weight], owner=model)
    try:
        with global_context, caplog.at_level(logging.INFO, logger="aitune.torch.utils.module"):
            global_context.set(MODULE_CONTEXT_KEY, "text_encoder")
            offload_before_activation(model, mocker.Mock(build_mode=BuildMode.AHEAD_OF_TIME))
    finally:
        release_kept_on_device(model)

    assert model[0].weight.is_cuda and model[1].weight.device.type == "cpu"
    before, after = (message for message in caplog.messages if "offloading text_encoder to cpu" in message)
    assert "Before offloading" in before and "After offloading" in after
    assert "cuda:0" in before and "cuda:0" in after
    assert "CUDA parameters 0.002 GiB" in before and "CUDA parameters 0.001 GiB" in after
    assert "PyTorch allocated 3.000 GiB" in before and "PyTorch allocated 1.000 GiB" in after
    assert "PyTorch reserved 4.000 GiB" in before and "PyTorch reserved 2.000 GiB" in after
    assert "GPU free 5.000 GiB" in before and "GPU free 7.000 GiB" in after


@requires_cuda
def test_offload_continues_when_memory_query_fails(device, mocker, caplog):
    """A failed diagnostic must not block a weight transfer.

    Args:
        device: CUDA device holding the original weights.
        mocker: Simulate an unavailable device memory counter.
        caplog: Capture the diagnostic warning.
    """
    model = nn.Linear(2, 2, device=device)
    mocker.patch("torch.cuda.mem_get_info", side_effect=RuntimeError("memory query failed"))

    with caplog.at_level(logging.INFO, logger="aitune.torch.utils.module"):
        offload(model, device="cpu")

    assert model.weight.device.type == "cpu"
    assert "memory query failed" in caplog.text


@requires_cuda
def test_offload_before_activation_releases_only_movable_cuda_state(device, mocker, caplog):
    """Report buffers on the source GPU even when the module has no parameters."""
    model = nn.Module()
    model.register_buffer("movable", torch.ones(256 * 1024, device=device))
    model.register_buffer("shared", torch.ones(256 * 1024, device=device))
    keep_on_device([model.get_buffer("shared")], owner=model)
    expected = model.get_buffer("movable").cpu()
    before = torch.cuda.memory_allocated(device)
    try:
        with caplog.at_level(logging.INFO, logger="aitune.torch.utils.module"):
            offload_before_activation(model, mocker.Mock(build_mode=BuildMode.AHEAD_OF_TIME))

        before_log, after_log = (message for message in caplog.messages if "offloading Module to cpu" in message)
        assert "CUDA buffers 0.002 GiB" in before_log and "CUDA buffers 0.001 GiB" in after_log
        assert model.get_buffer("movable").device.type == "cpu"
        assert model.get_buffer("shared").device == device
        assert before - torch.cuda.memory_allocated(device) == expected.untyped_storage().nbytes()
        torch.testing.assert_close(model.movable, expected)
    finally:
        release_kept_on_device(model)


def test_offload_before_activation_skips_module_without_cuda_state(mocker):
    offload_mock = mocker.patch("aitune.torch.utils.module.offload")

    offload_before_activation(nn.Linear(2, 2), mocker.Mock(build_mode=BuildMode.AHEAD_OF_TIME))

    offload_mock.assert_not_called()


def test_transient_cleanup_failure_preserves_primary_error(mocker, caplog):
    original_error = ValueError("export failed")
    mocker.patch("aitune.torch.utils.memory.cpu_cleanup", side_effect=RuntimeError("host cleanup"))
    mocker.patch("aitune.torch.utils.memory._empty_cuda_cache", side_effect=RuntimeError("CUDA cleanup"))
    sample = mocker.patch("aitune.torch.utils.memory.get_default_collector").return_value.sample_now
    sample.side_effect = RuntimeError("metrics")
    mocker.patch("aitune.torch.utils.memory._clear_traceback_frames", side_effect=RuntimeError("frames"))

    with pytest.raises(ValueError) as caught:
        with release_transient_memory(release_host=True):
            raise original_error

    assert caught.value is original_error
    assert any("CUDA cleanup" in note for note in caught.value.__notes__)
    sample.assert_called_once()
    assert caplog.text.count("Could not complete a memory cleanup step") == 3
    assert "Could not sample memory" in caplog.text


def test_transient_cleanup_surfaces_cuda_error_after_success(mocker):
    cuda_error = RuntimeError("CUDA cleanup")
    mocker.patch("aitune.torch.utils.memory._empty_cuda_cache", side_effect=cuda_error)
    sample = mocker.patch("aitune.torch.utils.memory.get_default_collector").return_value.sample_now
    with pytest.raises(RuntimeError) as caught, release_transient_memory():
        pass

    assert caught.value is cuda_error
    sample.assert_called_once()


@pytest.mark.parametrize("local_failure", [False, True])
def test_failed_tuning_recovery_does_not_raise(mocker, caplog, local_failure):
    error = ValueError("tuning failed") if local_failure else None
    frames = mocker.patch("aitune.torch.utils.memory._clear_traceback_frames", side_effect=RuntimeError("frames"))
    mocker.patch("aitune.torch.utils.memory.cpu_cleanup")
    mocker.patch("aitune.torch.utils.memory._empty_cuda_cache", side_effect=RuntimeError("CUDA cleanup"))

    release_failed_tuning_memory(error)

    if error is not None:
        frames.assert_called_once_with(error)
        assert any("frames" in note for note in error.__notes__)
    else:
        frames.assert_not_called()
    assert "Could not complete a memory cleanup step" in caplog.text


def test_offload_after_tuning_offloads_aot_module(mocker):
    model = mocker.Mock(spec=nn.Module)
    backend = mocker.Mock(build_mode=BuildMode.AHEAD_OF_TIME)
    offload_mock = mocker.patch("aitune.torch.utils.module.offload")

    offload_after_tuning(model, [backend], device="cpu")

    offload_mock.assert_called_once_with(model, device="cpu")


def test_offload_after_tuning_skips_jit_module(mocker):
    model = mocker.Mock(spec=nn.Module)
    backend = mocker.Mock(build_mode=BuildMode.JUST_IN_TIME)
    offload_mock = mocker.patch("aitune.torch.utils.module.offload")

    offload_after_tuning(model, [backend], device="meta")

    offload_mock.assert_not_called()


def test_offload_preserves_distributed_module_placement(mocker):
    """Leave the application's placement unchanged.

    Args:
        mocker: Simulate distributed placement and track cleanup.
    """
    model = mocker.Mock(spec=nn.Module)
    mocker.patch("aitune.torch.utils.module.has_distributed_placement", return_value=True)
    cleanup = mocker.patch("aitune.torch.utils.module.cleanup_memory")

    offload(model, device="meta")

    model.to.assert_not_called()
    cleanup.assert_not_called()


@requires_cuda
def test_offload_to_meta_frees_gpu_memory(device):
    """Test that offload_to_meta frees GPU memory by replacing tensors with meta.

    Replacing parameter tensors with meta tensors (which have no data) should
    free the GPU memory that was used by the original parameter tensors.
    """
    # Clear CUDA cache first to get accurate measurements
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    gpu_memory_baseline = torch.cuda.memory_allocated(device)

    # Create a larger model for more reliable memory measurements
    model = nn.Sequential(
        nn.Linear(1000, 1000),
        nn.ReLU(),
        nn.Linear(1000, 1000),
        nn.ReLU(),
        nn.Linear(1000, 500),
    ).to(device)

    # Force memory allocation
    torch.cuda.synchronize()

    # Measure memory after model creation
    memory_allocated_before = torch.cuda.memory_allocated(device)
    assert memory_allocated_before > gpu_memory_baseline, "Model should allocate some GPU memory"

    # Offload weights to meta (replace tensors)
    offload(model, device="meta")

    # Force memory deallocation
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # Verify memory is freed (should be much less)
    memory_allocated_after = torch.cuda.memory_allocated(device)
    memory_freed = memory_allocated_before - memory_allocated_after

    # At least 50% of memory should be freed (conservative threshold)
    # Using 50% instead of 80% to account for:
    # - Small models where overhead is proportionally larger
    # - CUDA context and other allocations
    # - Potential fragmentation
    threshold = (memory_allocated_before - gpu_memory_baseline) * 0.5
    assert memory_freed > threshold, (
        f"Expected at least {threshold / 1e6:.2f} MB freed, "
        f"but only {memory_freed / 1e6:.2f} MB was freed. "
        f"Before: {memory_allocated_before / 1e6:.2f} MB, "
        f"After: {memory_allocated_after / 1e6:.2f} MB "
        f"Baseline: {gpu_memory_baseline / 1e6:.2f} MB"
    )


@requires_cuda
def test_offload_gpu_to_cpu_to_meta(device):
    """Test complete offload sequence: GPU -> CPU -> meta.

    This test verifies that:
    1. Loading to GPU allocates GPU memory
    2. Offloading to CPU frees GPU memory
    3. Offloading to meta frees CPU memory
    """
    # Clear CUDA cache first
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    gpu_memory_baseline = torch.cuda.memory_allocated(device)

    # Create a larger model for reliable memory measurements
    model = nn.Sequential(
        nn.Linear(1000, 1000),
        nn.ReLU(),
        nn.Linear(1000, 1000),
        nn.ReLU(),
        nn.Linear(1000, 500),
    )

    # Step 1: Load model to GPU
    model.to(device)
    torch.cuda.synchronize()

    gpu_memory_after_load = torch.cuda.memory_allocated(device)
    assert gpu_memory_after_load > gpu_memory_baseline, "Model should allocate GPU memory"

    # Step 2: Offload to CPU (should free GPU memory)
    offload(model, device="cpu")
    torch.cuda.synchronize()

    gpu_memory_after_cpu_offload = torch.cuda.memory_allocated(device)

    # GPU memory should be significantly reduced (at least 40%)
    gpu_memory_freed = gpu_memory_after_load - gpu_memory_after_cpu_offload
    assert gpu_memory_freed > (gpu_memory_after_load - gpu_memory_baseline) * 0.5, (
        f"Expected at least 50% of GPU memory freed after CPU offload. "
        f"Before: {gpu_memory_after_load / 1e6:.2f} MB, "
        f"After: {gpu_memory_after_cpu_offload / 1e6:.2f} MB, "
        f"Freed: {gpu_memory_freed / 1e6:.2f} MB "
        f"Baseline: {gpu_memory_baseline / 1e6:.2f} MB"
    )

    # Verify model is on CPU
    assert next(model.parameters()).device.type == "cpu"

    # Step 3: Offload to meta (should free CPU memory and move to meta)
    offload(model, device="meta")

    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    # Verify model is on CPU (as per current implementation)
    # Note: The function is called offload_to_meta but currently moves to CPU
    assert next(model.parameters()).device.type == "meta"

    # GPU memory should remain low
    gpu_memory_final = torch.cuda.memory_allocated(device)
    assert gpu_memory_final <= gpu_memory_after_cpu_offload, (
        f"GPU memory should not increase after meta offload. "
        f"After CPU: {gpu_memory_after_cpu_offload / 1e6:.2f} MB, "
        f"After meta: {gpu_memory_final / 1e6:.2f} MB"
    )


def test_offload_leaves_kept_weights_on_their_device():
    from aitune.torch.utils.module import clear_kept_on_device, keep_on_device, offload

    head = nn.Linear(4, 4, bias=False)
    embed = nn.Embedding(4, 4)
    head.weight = embed.weight
    model = nn.Sequential(head, nn.Linear(4, 4))
    kept = embed.weight
    keep_on_device([kept])
    try:
        offload(model, device="meta")
    finally:
        clear_kept_on_device()

    assert head.weight is kept and embed.weight is kept
    assert kept.device.type == "cpu"
    assert model[1].weight.device.type == "meta" and model[1].bias.device.type == "meta"


def test_offload_without_kept_weights_moves_everything():
    from aitune.torch.utils.module import offload

    model = nn.Sequential(nn.Linear(4, 4))
    offload(model, device="meta")

    assert all(p.device.type == "meta" for p in model.parameters())


def test_a_kept_tensor_stays_kept_while_any_owner_keeps_it():
    from aitune.torch.utils.module import is_kept_on_device, keep_on_device, release_kept_on_device

    tensor, first, second = torch.ones(2), nn.Linear(1, 1), nn.Linear(1, 1)
    keep_on_device([tensor], owner=first)
    keep_on_device([tensor], owner=second)

    release_kept_on_device(second)
    assert is_kept_on_device(tensor) and is_kept_on_device(tensor, owner=first)
    assert not is_kept_on_device(tensor, owner=second)

    release_kept_on_device(first)
    assert not is_kept_on_device(tensor)
