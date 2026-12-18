# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for PyTorch module utilities."""

import gc
from collections import UserDict
from copy import deepcopy

import pytest
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel

from aitune.torch.backend.backend import BuildMode
from aitune.torch.distributed import has_distributed_placement, is_distributed_module
from aitune.torch.module.locator import Locator
from aitune.torch.module.onnx_module import OnnxModule
from aitune.torch.utils.module import (
    count_parameters,
    format_num_parameters,
    is_externally_managed_module,
    move_module_to_device,
    move_tensors_to_device,
    offload,
    offload_after_tuning,
    register_externally_managed_module,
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


@pytest.fixture
def parent_with_external_child():
    parent = nn.Module()
    parent.register_parameter("weight", nn.Parameter(torch.ones(2, 2)))
    child = nn.Module()
    child.layer = nn.Linear(2, 2)
    parent.child = child
    parent.sibling = nn.Linear(2, 2)
    register_externally_managed_module(child)
    return parent


@pytest.mark.parametrize("operation", [move_module_to_device, offload])
def test_parent_bulk_placement_rejects_external_subtree_before_any_mutation(parent_with_external_child, operation):
    parent = parent_with_external_child
    original_parameters = tuple(parent.parameters())
    original_values = [parameter.detach().clone() for parameter in original_parameters]
    assert not is_externally_managed_module(parent)

    with pytest.raises(RuntimeError, match="contains an externally managed subtree.*independent ordinary submodules"):
        operation(parent, "meta")

    for current, original, values in zip(parent.parameters(), original_parameters, original_values, strict=True):
        assert current is original
        assert current.device.type == "cpu"
        torch.testing.assert_close(current, values)


@pytest.mark.parametrize("operation", [move_module_to_device, offload])
@pytest.mark.parametrize("descendant", [False, True])
def test_external_root_and_descendant_keep_existing_noop(parent_with_external_child, operation, descendant):
    target = parent_with_external_child.child
    if descendant:
        target = target.layer
    assert is_externally_managed_module(target)

    operation(target, "meta")

    assert all(parameter.device.type == "cpu" for parameter in parent_with_external_child.parameters())


@pytest.mark.parametrize("operation", [move_module_to_device, offload])
def test_independent_sibling_and_parent_copy_remain_movable(parent_with_external_child, operation):
    parent = parent_with_external_child
    copied_parent = deepcopy(parent)

    operation(parent.sibling, "meta")
    operation(copied_parent, "meta")

    assert all(parameter.device.type == "meta" for parameter in parent.sibling.parameters())
    assert all(parameter.device.type == "meta" for parameter in copied_parent.parameters())
    assert all(parameter.device.type == "cpu" for parameter in parent.child.parameters())
    assert parent.weight.device.type == "cpu"
    assert not is_externally_managed_module(copied_parent.child)


def test_parent_offload_rejection_preserves_onnx_sessions_and_skips_cleanup(
    parent_with_external_child, tmp_path, mocker
):
    parent = parent_with_external_child
    parent.onnx = OnnxModule(tmp_path / "unused.onnx")
    offload_onnx = mocker.patch.object(parent.onnx, "offload")
    cleanup = mocker.patch("aitune.torch.utils.module.cleanup_memory")

    with pytest.raises(RuntimeError, match="Cannot offload"):
        offload(parent, "meta")

    offload_onnx.assert_not_called()
    cleanup.assert_not_called()
    assert all(parameter.device.type == "cpu" for parameter in parent.parameters())


@pytest.mark.parametrize("operation", [move_module_to_device, offload])
def test_distributed_parent_preserves_existing_noop_with_external_child(parent_with_external_child, operation):
    parent = parent_with_external_child
    distributed_identity = type("DistributedIdentity", (nn.Identity,), {"__module__": "torch.distributed.test"})
    parent.distributed = distributed_identity()

    operation(parent, "meta")

    assert all(parameter.device.type == "cpu" for parameter in parent.parameters())


@pytest.mark.parametrize("operation", [move_module_to_device, offload])
def test_parent_rejection_preserves_shared_parameter_identity(parent_with_external_child, operation):
    parent = parent_with_external_child
    parent.sibling.weight = parent.child.layer.weight
    shared_weight = parent.sibling.weight

    with pytest.raises(RuntimeError, match="externally managed subtree"):
        operation(parent, "meta")

    assert parent.sibling.weight is shared_weight
    assert parent.child.layer.weight is shared_weight
    assert shared_weight.device.type == "cpu"


@pytest.mark.parametrize("operation", [move_module_to_device, offload])
def test_dynamically_shared_external_descendant_prevents_parent_movement(operation):
    external_root = nn.Module()
    layer = nn.Linear(2, 2)
    external_root.layer = layer
    parent = nn.Module()
    ordinary = nn.Linear(2, 2)
    parent.ordinary = ordinary
    register_externally_managed_module(external_root)
    parent.shared = layer
    assert not is_externally_managed_module(parent)

    with pytest.raises(RuntimeError, match="externally managed subtree"):
        operation(parent, "meta")

    assert layer.weight.device.type == "cpu"
    assert ordinary.weight.device.type == "cpu"


def test_live_descendant_stays_protected_after_external_root_is_collected():
    from weakref import ref

    external_root = nn.Module()
    descendant = nn.Linear(2, 2)
    external_root.layer = descendant
    root_ref, child_ref = ref(external_root), ref(descendant)
    register_externally_managed_module(external_root)
    del external_root
    gc.collect()

    assert root_ref() is None
    assert is_externally_managed_module(descendant)
    move_module_to_device(descendant, "meta")
    assert descendant.weight.device.type == "cpu"
    del descendant
    gc.collect()
    assert child_ref() is None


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
