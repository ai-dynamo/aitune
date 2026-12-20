# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU costs of matching, preparing, and restoring caller-owned caches."""

from copy import deepcopy

import pytest
import torch

from aitune.torch.config import config
from aitune.torch.module.forward_effects_spec import ForwardEffectsCapture, TensorMutationPolicy
from aitune.torch.module.forward_signature import ForwardSignature
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import Locator
from aitune.torch.module.sample_metadata import GraphKey, SampleMetadata
from tests.benchmarks.micro.reporting import record_timings


def _record_update(forward, arguments):
    """Capture one eager update on a separate cache before timing.

    Args:
        forward: Cache update returning a tensor and the caller's cache.
        arguments: Normalized inputs that must remain unchanged for input timings.

    Returns:
        The graph, flat results to replay, and the eager cache for comparison.
    """
    recorded = deepcopy(arguments)
    inputs = SampleMetadata.from_inputs(recorded, strict=True)
    capture = ForwardEffectsCapture.before_call(recorded)
    output = forward(**recorded)
    outputs = SampleMetadata.from_outputs(output, strict=True)
    effects = capture.after_call(recorded, output, outputs)
    graph = GraphSpec("cache", inputs, outputs, ForwardSignature.from_callable(forward), effects)
    # Both workloads return the updated cache, including every changed tensor.
    assert not graph.extra_tensor_mutations()
    return graph, outputs.flatten_tensors(output), output[1]


def _input_operations(graph, arguments):
    """Separate metadata discovery, lookup, and layout costs for a fixed input.

    Args:
        graph: Recorded graph for this cache state.
        arguments: Live inputs before the cache update.

    Returns:
        Operations for the shared CPU timing harness.
    """
    graphs = {graph.input_spec.graph_key: graph}
    # Keep the warm lookup separate from the first hash and comparison on a fresh call.
    key = GraphKey.from_inputs(arguments, strict=True)
    assert graphs[key] is graph
    flat = {"tensors": graph.input_spec.flatten_tensors(arguments)}
    return {
        "flat_metadata": lambda: SampleMetadata.from_inputs(flat, strict=True),
        "cache_metadata": lambda: SampleMetadata.from_inputs(arguments, strict=True),
        "graph_lookup": lambda: graphs[key],
        "graph_match": lambda: graphs[GraphKey.from_inputs(arguments, strict=True)],
        "flatten_tensors": lambda: graph.input_spec.flatten_tensors(arguments),
        "prepare_inputs": lambda: graph.prepare_inputs(arguments),
    }


def _populate_history(cache, layer_count, phase):
    """Prepare a fixed decode history outside the timed operations.

    Args:
        cache: Empty Transformers cache.
        layer_count: Number of layers to populate.
        phase: Decode layout to prepare, including shared key/value views for the alias case.
    """
    for index in range(layer_count):
        history = torch.full((1, 2, 32, 16), float(index))
        cache.update(history, history + 1, index)
        if phase != "decode":
            layer = cache.layers[index]
            layer.keys = layer.keys.transpose(1, 2).contiguous().transpose(1, 2)
            if phase == "decode-aliased":
                layer.values = layer.keys
            else:
                layer.values = layer.values.transpose(1, 2).contiguous().transpose(1, 2)


def _check_prepared_inputs(flat, prepared, layer_count, phase):
    """Check values, layout and repeated references outside the measured calls.

    Args:
        flat: Current token and recorded cache tensors.
        prepared: Inputs after applying the graph's layout rules.
        layer_count: Number of layers in the benchmark.
        phase: Prefill or the requested decode layout.
    """
    assert len(prepared) == (1 if phase == "prefill" else 1 + 2 * layer_count)
    for original, converted in zip(flat[1:], prepared[1:], strict=True):
        assert original.is_contiguous() == (phase == "decode")
        assert converted.is_contiguous()
        torch.testing.assert_close(converted, original)
    if phase == "decode-aliased":
        for index in range(1, len(prepared), 2):
            assert prepared[index] is prepared[index + 1]


@pytest.mark.parametrize("gc_enabled", [False, True], ids=["gc-off", "gc-on"])
@pytest.mark.parametrize("layer_count", [1, 32], ids=["1-layer", "32-layers"])
@pytest.mark.parametrize("phase", ["prefill", "decode", "decode-strided", "decode-aliased"])
def test_dynamic_cache_overhead(phase, layer_count, gc_enabled, record_property):
    """Measure layer creation, populated cache traversal, and contiguous conversion.

    Args:
        phase: Bare prefill or decode with contiguous, strided, or shared strided tensors.
        layer_count: Number of layers updated by the recorded call.
        gc_enabled: Whether cyclic garbage collection runs during timing.
        record_property: Pytest timing report callback.
    """
    transformers = pytest.importorskip("transformers")
    if not transformers.__version__.startswith("5.") or not config.enable_transformers_integration:
        pytest.skip("Requires the Transformers 5 cache integration.")
    record_property("transformers_version", transformers.__version__)
    cache = transformers.DynamicCache()
    assert Locator.get_input_adapter(cache) is not None
    prefill = phase == "prefill"
    token = torch.ones(1, 2, 32 if prefill else 1, 16)
    if not prefill:
        _populate_history(cache, layer_count, phase)

    def append(token, cache):
        """Append one key/value block to each layer.

        Args:
            token: Features for prefill or a single decode step.
            cache: Caller-owned dynamic cache.

        Returns:
            A tensor result and the updated cache.
        """
        for index in range(layer_count):
            cache.update(token + index, token - index, index)
        return token + 1, cache

    arguments = {"token": token, "cache": cache}
    graph, results, expected = _record_update(append, arguments)
    operations = _input_operations(graph, arguments)
    flat = graph.input_spec.flatten_tensors(arguments)
    prepared = graph.prepare_inputs(arguments)
    _check_prepared_inputs(flat, prepared, layer_count, phase)

    # Replaying prefill appends layers, so each call needs a fresh target. Report the
    # constructor separately. Decode replaces tensors with fixed results and cannot grow.
    target = deepcopy(arguments)

    if prefill:
        cache_type = type(cache)

        def new_cache_and_restore():
            """Replay layer creation on each prefill.

            Returns:
                The restored output and its fresh cache.
            """
            target["cache"] = cache_type()
            return graph.restore_outputs(results, target)

        operations["new_cache"] = cache_type
        operations["new_cache_and_restore"] = new_cache_and_restore
        restore = new_cache_and_restore
    else:
        operations["apply_input_layout"] = lambda: graph._apply_input_layout(flat)
        operations["make_contiguous"] = lambda: tuple(tensor.contiguous() for tensor in flat)
        operations["restore_outputs"] = lambda: graph.restore_outputs(results, target)
        restore = operations["restore_outputs"]
    record_timings(operations, gc_enabled, record_property)
    value, restored = restore()
    assert restored is target["cache"]
    assert value is results[0]
    assert len(restored.layers) == layer_count
    for actual, reference in zip(restored.layers, expected.layers, strict=True):
        torch.testing.assert_close(actual.keys, reference.keys)
        torch.testing.assert_close(actual.values, reference.values)


class RingBuffer:
    """Fixed-size frame storage owned by one caller."""

    def __init__(self, capacity: int):
        """Allocate a four-channel stream.

        Args:
            capacity: Number of frames in the buffer.
        """
        self.frames = torch.zeros(1, 4, capacity)


@pytest.fixture
def registered_ring_buffer():
    """Expose the frame tensor only for the ring-buffer cases.

    Yields:
        Control while the ring buffer is registered.
    """
    Locator.register_user_type(RingBuffer, only_tensors=True)
    try:
        yield
    finally:
        Locator.unregister_user_type(RingBuffer)


@pytest.mark.usefixtures("registered_ring_buffer")
@pytest.mark.parametrize("gc_enabled", [False, True], ids=["gc-off", "gc-on"])
@pytest.mark.parametrize("capacity", [5, 4096], ids=["5-frames", "4096-frames"])
def test_ring_buffer_overhead(capacity, gc_enabled, record_property):
    """Compare restoration with the cost of copying the same buffer directly.

    Args:
        capacity: Number of frames in the fixed-size cache.
        gc_enabled: Whether cyclic garbage collection runs during timing.
        record_property: Pytest timing report callback.
    """

    def write(chunk, offset, cache):
        """Write two frames across the end of the buffer.

        Args:
            chunk: Incoming frames.
            offset: Index of the first frame to overwrite.
            cache: Caller-owned frame buffer.

        Returns:
            A tensor result and the updated buffer.
        """
        slots = (offset + torch.arange(2)) % capacity
        cache.frames.index_copy_(2, slots, chunk)
        return chunk + 1, cache

    chunk = torch.arange(1, 9, dtype=torch.float32).reshape(1, 4, 2)
    arguments = {"chunk": chunk, "offset": torch.tensor([capacity - 1]), "cache": RingBuffer(capacity)}
    graph, results, expected = _record_update(write, arguments)
    operations = _input_operations(graph, arguments)
    assert len(graph.prepare_inputs(arguments)) == 3
    target = deepcopy(arguments)
    frames = target["cache"].frames
    baseline = torch.empty_like(frames)
    replacement_target = deepcopy(arguments)
    (mutation,) = graph.forward_effects_spec.input_mutations
    assert mutation.output_index is not None
    policies = {mutation.output_index: TensorMutationPolicy.REPLACE_INPUT}
    operations["copy_frames"] = lambda: baseline.copy_(expected.frames)
    operations["restore_outputs"] = lambda: graph.restore_outputs(results, target)
    operations["replace_frames"] = lambda: graph.restore_outputs(results, replacement_target, policies)
    record_timings(operations, gc_enabled, record_property)
    value, restored = graph.restore_outputs(results, target)
    assert restored is target["cache"]
    assert restored.frames is frames
    assert value is results[0]
    assert replacement_target["cache"].frames is expected.frames
    torch.testing.assert_close(frames, expected.frames)
    torch.testing.assert_close(frames[:, :, -1], chunk[:, :, 0])
    torch.testing.assert_close(frames[:, :, 0], chunk[:, :, 1])
