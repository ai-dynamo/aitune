# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for Transformers cache integration and device reporting."""

from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
from unittest.mock import Mock

import onnxruntime as ort
import pytest
import torch
import torch.nn as nn

import aitune.torch as ait
from aitune.exceptions import AITuneUserInputError
from aitune.torch.backend import TorchEagerBackend
from aitune.torch.backend.backend import Backend
from aitune.torch.config import AITuneConfig, config
from aitune.torch.dynamic_shapes import DynamicDim
from aitune.torch.libs.exporting import ONNXExporter, TorchExporter
from aitune.torch.libs.exporting.dynamic_shapes import build_dynamic_shapes
from aitune.torch.module.forward_effects_spec import InputMutationKind
from aitune.torch.module.forward_signature import ForwardSignature
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.locator import Locator
from aitune.torch.module.recording_module import RecordingModule
from aitune.torch.module.sample_metadata import GraphKey, SampleMetadata
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.task.profiling import (
    ModelExecutionTimeMeasuringStrategy,
    NumStepsMeasuringStopStrategy,
    ProfilingConfig,
)
from tests.toy_models.device_reporting import EXECUTION_DEVICE, DeviceReportingModel, wrap_child
from tests.utilities.helpers import make_graph_spec, make_recorded_graph_spec, update_input_spec

transformers = pytest.importorskip("transformers")
from transformers import DynamicCache, DynamicLayer, EncoderDecoderCache, StaticCache, StaticLayer  # noqa: E402
from transformers.models.llama import LlamaConfig  # noqa: E402
from transformers.models.mistral import MistralConfig  # noqa: E402
from transformers.models.whisper import WhisperConfig  # noqa: E402

from tests.toy_models.cache_encoder import CacheEncoder  # noqa: E402


@pytest.mark.skipif(not config.enable_transformers_integration, reason="Transformers integration is disabled")
def test_transformers_module_utils_mixin_device_is_patched():
    """Report the tuned encoder's device through the Transformers mixin."""
    modeling_utils = pytest.importorskip("transformers.modeling_utils")
    parent = DeviceReportingModel()
    wrap_child(parent, "encoder").to("meta")

    assert modeling_utils.ModuleUtilsMixin.device.fget(parent) == EXECUTION_DEVICE


class _AppendDynamicCache(nn.Module):
    def forward(self, value, cache, cache_position=None):
        """Append keys and values to the first cache layer.

        Args:
            value: Token features to append.
            cache: Caller-owned cache to update.
            cache_position: Optional position used by graph phase detection.

        Returns:
            Updated keys, updated values, and the cache object.
        """
        keys, values = cache.update(value, value * 2, 0)
        return keys, values, cache


@pytest.fixture
def dynamic_cache_5():
    """Require the Transformers 5 cache integration for these tests."""
    if not transformers.__version__.startswith("5.") or not config.enable_transformers_integration:
        pytest.skip("Requires the Transformers 5 dynamic cache integration")


@pytest.mark.usefixtures("dynamic_cache_5")
@pytest.mark.parametrize("explicit_none", [False, True], ids=["omitted", "explicit-none"])
def test_legacy_onnx_rejects_missing_implicit_cache(tmp_path: Path, explicit_none: bool):
    """Report the missing cache without changing how the application calls the encoder.

    Args:
        tmp_path: Destination for the attempted legacy export.
        explicit_none: Pass None positionally instead of omitting the cache argument.
    """
    model = CacheEncoder().eval()
    value = torch.ones(1, 3, 4)
    args = (value, None) if explicit_none else (value,)
    sample = (args, {})
    graph = make_recorded_graph_spec(model, sample)
    path = tmp_path / "encoder.onnx"

    with pytest.raises(AITuneUserInputError, match="omitted recorded output '(past_key_values|cache)'") as error:
        ONNXExporter(path, use_dynamo=False, opset_version=17).export(model, sample, graph)
    assert "use_dynamo=True" in str(error.value)
    assert "explicit" in str(error.value)
    assert not path.exists()


@pytest.mark.usefixtures("dynamic_cache_5")
@pytest.mark.parametrize(
    ("cache_mode", "use_dynamo"),
    [
        pytest.param("implicit", True, id="implicit-dynamo"),
        pytest.param("supplied", False, id="supplied"),
        pytest.param("disabled", False, id="disabled"),
    ],
)
def test_onnx_cache_outputs(tmp_path: Path, cache_mode: str, use_dynamo: bool):
    """Run the exported encoder on fresh tokens and consume its reconstructed cache.

    Args:
        tmp_path: Destination for the ONNX model.
        cache_mode: Omit the cache, supply one explicitly, or disable caching.
        use_dynamo: Select Dynamo or legacy ONNX tracing.
    """
    model = CacheEncoder().eval()
    value = torch.ones(1, 3, 4)
    kwargs: dict[str, DynamicCache | bool] = {}
    if cache_mode == "supplied":
        kwargs["past_key_values"] = DynamicCache()
    elif cache_mode == "disabled":
        kwargs["use_cache"] = False
    recorder = RecordingModule(model, "encoder", cache_dir_resolver=lambda: tmp_path)
    recorder(value, **deepcopy(kwargs))
    (recorded,) = recorder.graph_specs
    (sample,) = recorder.samples_for_graph_spec(recorded)
    graph = GraphSpec.from_dict(recorded.to_dict())
    exporter = ONNXExporter(tmp_path / "encoder.onnx", use_dynamo=use_dynamo, opset_version=None if use_dynamo else 17)
    path = exporter.export(model, sample, graph)

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    tokens = torch.arange(value.numel(), dtype=value.dtype).reshape_as(value)
    (input_name,) = graph.export_input_names.values()
    outputs = session.run(list(graph.output_names()), {input_name: tokens.numpy()})
    arguments = graph.forward_signature.normalize((tokens,), deepcopy(kwargs)).arguments
    actual = graph.restore_outputs(tuple(torch.from_numpy(output) for output in outputs), arguments)
    expected = model(tokens, **deepcopy(kwargs))
    assert tuple(actual.keys()) == tuple(expected.keys())
    torch.testing.assert_close(actual.last_hidden_state, expected.last_hidden_state)
    if cache_mode == "disabled":
        assert actual.past_key_values is None
        return

    cache = actual.past_key_values
    assert isinstance(cache, DynamicCache)
    if cache_mode == "supplied":
        assert cache is arguments["past_key_values"]
    reference = expected.past_key_values
    assert isinstance(reference, DynamicCache)
    next_token = torch.full((1, 1, 4), 5.0)
    model(next_token, cache)
    model(next_token, reference)
    assert cache.get_seq_length() == 4
    layer, eager_layer = cache.layers[0], reference.layers[0]
    assert isinstance(layer, DynamicLayer) and isinstance(eager_layer, DynamicLayer)
    torch.testing.assert_close(layer.keys, eager_layer.keys)
    torch.testing.assert_close(layer.values, eager_layer.values)


class _DecodeMeasurements(ModelExecutionTimeMeasuringStrategy):
    """Observe the token position and history supplied to each timed decode call."""

    def __init__(self):
        """Collect the distinct inputs used for warmup and measurement."""
        super().__init__()
        self.inputs = set()

    def do_measurement(self, batch_size, model, sample, **kwargs):
        """Capture the inputs before the model updates its cache.

        Args:
            batch_size: Number of sequences in the call.
            model: Backend inference callable.
            sample: Recorded or resized inputs.
            **kwargs: Measurement labels.

        Returns:
            Timing events from the normal measuring strategy.
        """
        args, _ = sample
        token, cache, position = args
        self.inputs.add((cache.get_seq_length(), int(position[0]), float(token.flatten()[0])))
        return super().do_measurement(batch_size, model, sample, **kwargs)


@pytest.mark.usefixtures("dynamic_cache_5")
@pytest.mark.parametrize("tokens", [(7.0,), (7.0, 8.0, 9.0, 10.0)], ids=["repeat-same-history", "growing-history"])
def test_decode_profiling_keeps_recorded_token_and_position_with_cache(tokens):
    """Check that timed calls start with the recorded token, position and matching cache length.

    Args:
        tokens: One decode input or a growing sequence longer than the default storage budget.
    """
    measurements = _DecodeMeasurements()
    strategy = ait.MaxThroughputStrategy(
        [TorchEagerBackend()],
        profiling_config=ProfilingConfig(
            batch_sizes=[1],
            measuring_strategy=measurements,
            measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=1, warmup_samples=1),
        ),
    )
    strategy.enable_find_max_batch_size(False)
    strategy.enable_performance_validation(False)
    decoder = ait.Module(_AppendDynamicCache(), "decoder", strategy=strategy)

    def decode(prompt):
        """Record consecutive tokens after a two-token prompt.

        Args:
            prompt: Initial keys and values for one sequence.
        """
        cache = DynamicCache()
        cache.update(prompt, prompt * 2, 0)
        for value in tokens:
            position = torch.tensor([cache.get_seq_length()])
            decoder(torch.full((1, 1, 1, 4), value), cache, position)

    try:
        ait.tune(decode, [torch.ones(1, 2, 4)], batch_sizes=[1], device="cpu", ignore_failing_modules=False)
        final_position = 2 + len(tokens) - 1
        assert measurements.inputs == {(2, 2, tokens[0]), (final_position, final_position, tokens[-1])}
    finally:
        decoder.deactivate()


@pytest.mark.usefixtures("dynamic_cache_5")
def test_dynamic_cache_exports_layer_append_and_preserves_identity():
    """Verify export replays a new layer on the original cache object."""
    model = _AppendDynamicCache()
    value = torch.ones(1, 2, 2, 4)
    sample = ((value, DynamicCache()), {})
    graph = make_recorded_graph_spec(model, sample)
    exported = TorchExporter().export(model, sample, graph).exported_program.module()
    graph = GraphSpec.from_dict(graph.to_dict())

    assert [(locator.path, name, count) for locator, name, count in graph.forward_effects_spec.structure_effects] == [
        ("cache", "transformers.dynamic_cache.v1", 1)
    ]
    assert {
        mutation.locator.leaf_name
        for mutation in graph.forward_effects_spec.input_mutations
        if mutation.kind is InputMutationKind.REPLACE_TENSOR
    } == {"keys", "values"}
    cache = DynamicCache()
    keys, values, returned_cache = graph.restore_outputs(exported(value), {"value": value, "cache": cache})
    assert returned_cache is cache
    layer = cache.layers[0]
    assert isinstance(layer, DynamicLayer)
    assert layer.keys is keys
    assert layer.values is values
    torch.testing.assert_close(keys, value)
    torch.testing.assert_close(values, value * 2)


@pytest.mark.usefixtures("dynamic_cache_5")
@pytest.mark.parametrize("history", [0, 2, 5], ids=["lazy", "growing", "saturated"])
def test_sliding_window_cache_export_restores_live_history(history: int):
    """Compare visible attention states and retained history after a sliding-window update.

    Args:
        history: Number of tokens processed before recording the call.
    """
    model = _AppendDynamicCache().eval()
    window = 4
    cache = DynamicCache(config=MistralConfig(num_hidden_layers=1, sliding_window=window))
    if history:
        prefix = torch.arange(history * 4, dtype=torch.float32).reshape(1, 1, history, 4)
        model(prefix, cache)

    value = torch.ones(1, 1, 1, 4)
    sample = ((value, deepcopy(cache)), {})
    graph = make_recorded_graph_spec(model, sample)
    exported = TorchExporter().export(model, sample, graph).exported_program.module()
    graph = GraphSpec.from_dict(graph.to_dict())

    # Dispatch distinguishes absolute positions after eviction. This update-only
    # model can also exercise relative replay directly at a later position.
    if history >= window:
        model(value * 3, cache)
        assert GraphKey.from_inputs({"value": value, "cache": cache}) != graph.input_spec.graph_key
    reference = deepcopy(cache)
    token = value * 7
    expected_keys, expected_values, _ = model(token, reference)
    arguments = {"value": token, "cache": cache}
    outputs = exported(*graph.prepare_inputs(arguments))
    keys, values, returned = graph.restore_outputs(outputs, arguments)

    assert returned is cache
    assert cache.get_seq_length() == reference.get_seq_length()
    torch.testing.assert_close(keys, expected_keys)
    torch.testing.assert_close(values, expected_values)
    layer, expected = cache.layers[0], reference.layers[0]
    assert isinstance(layer, DynamicLayer) and isinstance(expected, DynamicLayer)
    assert layer.keys is not None
    assert layer.keys.shape[-2] == min(reference.get_seq_length(), window - 1)
    torch.testing.assert_close(layer.keys, expected.keys)
    torch.testing.assert_close(layer.values, expected.values)


class _PositionedWindow(nn.Module):
    """Use the logical position in the attention computation as well as in cache state."""

    def forward(self, token: torch.Tensor, cache: DynamicCache) -> torch.Tensor:
        """Append position-dependent features and expose the attention context.

        Args:
            token: New token features.
            cache: Caller-owned attention state.

        Returns:
            All keys visible during the current update.
        """
        keys, _ = cache.update(token + cache.get_seq_length(), token, 0)
        return keys


@pytest.mark.usefixtures("dynamic_cache_5")
def test_sliding_window_uses_live_position_during_export_and_replay():
    """Use one growing graph for multiple positions and separate incompatible windows."""
    model = _PositionedWindow().eval()
    config = MistralConfig(num_hidden_layers=1, sliding_window=8)
    token = torch.ones(1, 1, 1, 4)
    cache = DynamicCache(config=config)
    model(token.expand(1, 1, 2, 4), cache)
    sample = ((token, deepcopy(cache)), {})
    graph = make_recorded_graph_spec(model, sample)
    model(token.expand(1, 1, 2, 4), cache)
    arguments = {"token": token, "cache": cache}
    assert GraphKey.from_inputs(arguments) == graph.input_spec.graph_key
    update_input_spec(graph, ((token, cache), {}))
    exported = TorchExporter(use_dynamic=False).export(model, sample, graph).exported_program.module()
    reference = deepcopy(cache)
    expected = model(token, reference)
    actual = graph.restore_outputs(exported(*graph.prepare_inputs(arguments)), arguments)
    torch.testing.assert_close(actual, expected)
    assert cache.get_seq_length() == reference.get_seq_length() == 5

    other = DynamicCache(config=MistralConfig(num_hidden_layers=1, sliding_window=10))
    model(token.expand(1, 1, 5, 4), other)
    assert GraphKey.from_inputs({"token": token, "cache": other}) != graph.input_spec.graph_key


@pytest.mark.usefixtures("dynamic_cache_5")
def test_sliding_window_rejects_different_eviction_increments(tmp_path: Path):
    """Reject variable chunk sizes when keys alone cannot recover the new logical position.

    Args:
        tmp_path: Storage for recorded calls.
    """
    recorder = RecordingModule(_AppendDynamicCache(), "window", cache_dir_resolver=lambda: tmp_path)
    config = MistralConfig(num_hidden_layers=1, sliding_window=4)
    recorder(torch.ones(1, 1, 5, 4), DynamicCache(config=config))
    with pytest.raises(AITuneUserInputError, match="different structural effects"):
        recorder(torch.ones(1, 1, 6, 4), DynamicCache(config=config))


@pytest.mark.usefixtures("dynamic_cache_5")
def test_dynamic_cache_layout_handles_same_phase_and_shared_sequence():
    """Verify that phase matching retains cache layout and ties the key and value axes."""
    llama = LlamaConfig(num_hidden_layers=1)
    lazy = DynamicCache(config=llama)
    empty = DynamicCache(config=llama)
    empty.early_initialization(1, 2, 4, torch.float32, torch.device("cpu"))
    first, second = DynamicCache(), DynamicCache()
    for cache, batch, length in ((first, 1, 2), (second, 2, 4)):
        value = torch.ones(batch, 2, length, 4)
        cache.update(value, value, 0)

    def arguments(cache):
        """Build forward inputs for a decode call.

        Args:
            cache: Cache presented to the model.

        Returns:
            Normalized arguments with a decode position.
        """
        return {"cache": cache, "cache_position": torch.tensor([1])}

    metadata = [
        SampleMetadata.from_inputs(arguments(cache), batch_size=batch)
        for cache, batch in ((DynamicCache(), 1), (lazy, 1), (empty, 1), (first, 1), (second, 2))
    ]
    assert {item.llm_phase for item in metadata} == {"decode"}
    assert len(set(metadata)) == 4
    assert metadata[-2] == SampleMetadata.from_dict(metadata[-1].to_dict())

    graph = make_graph_spec(_AppendDynamicCache().forward, ((torch.ones(1), first), {}), batch_size=1)
    layer = first.layers[0]
    assert isinstance(layer, DynamicLayer)
    layer.keys = torch.randn(1, 2, 4, 2).transpose(2, 3)
    _, flattened_keys, _ = graph.prepare_inputs({"value": torch.ones(1), "cache": first})
    assert flattened_keys.is_contiguous()
    torch.testing.assert_close(flattened_keys, layer.keys)
    update_input_spec(graph, ((torch.ones(1), second), {}), batch_size=2)
    for use_dynamic in (True, False):
        assert (shapes := build_dynamic_shapes(graph, use_dynamic=use_dynamic)) is not None
        _, key_axes, value_axes = shapes["flat_inputs"]
        assert key_axes[2] is value_axes[2]
        assert (key_axes[2].min, key_axes[2].max) == (2, 4)
        assert key_axes[0] is not key_axes[2]


@pytest.mark.usefixtures("dynamic_cache_5")
def test_prepare_decode_inputs_tracks_live_strides_and_aliases():
    """Convert only marked views and preserve aliases when the same graph serves different callers."""
    cache = DynamicCache()
    value = torch.arange(24, dtype=torch.float32).reshape(1, 2, 3, 4)
    for index in range(2):
        cache.update(value, value + 1, index)
    graph = make_graph_spec(_AppendDynamicCache().forward, ((value, cache), {}))
    graph = GraphSpec.from_dict(graph.to_dict())
    first, second = cache.layers
    assert isinstance(first, DynamicLayer) and isinstance(second, DynamicLayer)
    # Distinct views can share storage without representing the same tensor.
    storage = torch.arange(48, dtype=torch.float32).reshape(1, 2, 3, 8)
    token = storage[..., ::2]
    first.values = storage[..., 1::2]
    second.keys = storage[..., 2:6]
    arguments = {"value": token, "cache": cache}
    flat = graph.prepare_inputs(arguments)
    assert flat[0] is token
    assert flat[1] is first.keys and flat[4] is second.values
    assert flat[2].is_contiguous() and flat[3].is_contiguous()
    torch.testing.assert_close(flat[2], first.values)
    torch.testing.assert_close(flat[3], second.keys)

    # A later call can introduce aliases across layers and an unmarked argument.
    first.values = second.keys = token
    aliased = graph.prepare_inputs(arguments)
    assert aliased[0] is aliased[2] is aliased[3]
    assert aliased[0].is_contiguous()
    token.add_(1)
    fresh = graph.prepare_inputs(arguments)
    assert fresh[0] is fresh[2] is fresh[3]
    torch.testing.assert_close(fresh[0], token)
    torch.testing.assert_close(aliased[0], token - 1)


@pytest.mark.usefixtures("dynamic_cache_5")
def test_dispatch_respects_instance_filters_on_later_layers():
    """Keep live dispatch consistent with recording when a layer filter changes."""
    # Import only after the fixture checks whether the integration is enabled.
    from aitune.torch.integrations.transformers.dynamic_cache import register_dynamic_cache

    cache = DynamicCache()
    value = torch.ones(1, 2, 3, 4)
    for index in range(2):
        cache.update(value, value, index)
    inputs = {"cache": cache}
    original = SampleMetadata.from_inputs(inputs, strict=True)
    assert GraphKey.from_inputs(inputs, strict=True) == original.graph_key
    Locator.register_user_type(DynamicLayer, only_tensors=True, ignore_if=lambda layer: layer is cache.layers[1])
    try:
        filtered = SampleMetadata.from_inputs(inputs, strict=True)
        assert filtered != original
        assert GraphKey.from_inputs(inputs, strict=True) == filtered.graph_key
    finally:
        register_dynamic_cache(DynamicCache, DynamicLayer, transformers.cache_utils.DynamicSlidingWindowLayer)
    assert GraphKey.from_inputs(inputs, strict=True) == original.graph_key


@pytest.mark.usefixtures("dynamic_cache_5")
def test_dispatch_tracks_layer_groups_as_the_same_cache_grows():
    """Reuse a graph across lengths but change graphs when layer lengths diverge."""
    cache = DynamicCache()
    value = torch.ones(1, 2, 1, 4)
    position = torch.tensor([1])
    arguments = {"cache": cache, "cache_position": position}
    for index in range(2):
        cache.update(value, value, index)
    aligned = SampleMetadata.from_inputs(arguments, strict=True)
    cache.update(value, value, 0)
    split = SampleMetadata.from_inputs(arguments, strict=True)
    backends: OrderedDict[SampleMetadata, Backend] = OrderedDict()
    for metadata, label in ((aligned, "aligned"), (split, "split")):
        backend = Mock(spec=Backend)
        backend.infer.return_value = label
        backends[SampleMetadata.from_dict(metadata.to_dict())] = backend
    signature = ForwardSignature.from_callable(lambda cache, cache_position: None)
    tuned = TunedModule(backends, "decoder", signature)

    assert tuned(cache, position) == "split"
    cache.update(value, value, 1)
    assert tuned(cache_position=position, cache=cache) == "aligned"
    cache.update(value, value, 0)
    assert tuned(cache, position) == "split"
    cache.update(value, value, 2)
    with pytest.raises(RuntimeError, match="No backend found"):
        tuned(cache, position)


@pytest.mark.usefixtures("dynamic_cache_5")
def test_dispatch_checks_live_cache_ranks_and_unexpected_tensor_fields():
    """Match nested aliases after reload and reject changes outside the recorded cache layout."""
    cache = DynamicCache()
    value = torch.ones(1, 2, 3, 4)
    cache.update(value, value, 0)
    payload = {"left": cache, "right": cache}
    arguments = {"payload": payload, "mode": "decode"}
    metadata = SampleMetadata.from_inputs(arguments, strict=True)
    backend = Mock(spec=Backend)
    backend.infer.return_value = "matched"
    signature = ForwardSignature.from_callable(lambda payload, mode: None)
    settings = AITuneConfig()
    settings.strict_mode = True
    tuned = TunedModule(
        OrderedDict([(SampleMetadata.from_dict(metadata.to_dict()), backend)]), "decoder", signature, config=settings
    )

    assert tuned({"right": cache, "left": cache}, "decode") == "matched"
    with pytest.raises(RuntimeError, match="No backend found"):
        tuned(payload, "prefill")
    layer = cache.layers[0]
    assert isinstance(layer, DynamicLayer)
    layer.values = value.unsqueeze(0)
    with pytest.raises(RuntimeError, match="No backend found"):
        tuned(payload, "decode")
    layer.values = value
    vars(layer)["extra_state"] = value
    with pytest.raises(RuntimeError, match="No backend found"):
        tuned(payload, "decode")
    del vars(layer)["extra_state"]
    assert tuned(payload, "decode") == "matched"


@pytest.mark.usefixtures("dynamic_cache_5")
def test_dispatch_distinguishes_rank_changes_at_the_same_cache_length():
    """Select the recorded graph for each key and value rank after checkpoint reload."""
    cache = DynamicCache()
    value = torch.ones(1, 2, 3, 4)
    for index in range(2):
        cache.update(value, value, index)
    layer = cache.layers[1]
    assert isinstance(layer, DynamicLayer)
    backends: OrderedDict[SampleMetadata, Backend] = OrderedDict()
    for field in ("keys", "values"):
        setattr(layer, field, value.unsqueeze(0))
        metadata = SampleMetadata.from_inputs({"cache": cache}, strict=True)
        backend = Mock(spec=Backend)
        backend.infer.return_value = field
        backends[SampleMetadata.from_dict(metadata.to_dict())] = backend
        setattr(layer, field, value)

    tuned = TunedModule(backends, "decoder", ForwardSignature.from_callable(lambda cache: None))
    for field in ("keys", "values", "keys"):
        setattr(layer, field, value.unsqueeze(0))
        assert tuned(cache) == field
        setattr(layer, field, value)
    with pytest.raises(RuntimeError, match="No backend found"):
        tuned(cache)


@pytest.mark.usefixtures("dynamic_cache_5")
def test_dynamic_cache_recording_applies_explicit_bounds_to_both_kv_inputs(tmp_path: Path):
    """Verify explicit sequence bounds apply to both key and value tensors.

    Args:
        tmp_path: Directory for recorded samples.
    """
    sequence = DynamicDim("cache_length", min=1, opt=3, max=6)
    model = _AppendDynamicCache()
    recorder = RecordingModule(
        model,
        "dynamic-cache",
        dynamic_shapes={("cache", "layers", 0, "keys"): (1, 2, sequence, 4)},
        cache_dir_resolver=lambda: tmp_path,
    )
    cache = DynamicCache()
    value = torch.ones(1, 2, 2, 4)
    recorder(value, cache)
    recorder(value, cache)
    prefill, decode = recorder.graph_specs
    assert prefill.dynamic_shapes == {}
    for locator, spec in decode.input_spec.tensor_data[1:]:
        assert decode.get_effective_input_shapes(locator, spec) == ([1, 2, 1, 4], [1, 2, 3, 4], [1, 2, 6, 4])
    recorder.validate_dynamic_shape_paths_recorded()


def _make_cache() -> StaticCache:
    """Build a cache in the state required by the test case.

    Returns:
        A new cache in the requested state.
    """
    config = LlamaConfig(
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        hidden_size=8,
        head_dim=4,
        max_position_embeddings=8,
    )
    return StaticCache(config=config, max_cache_len=8)


def _make_initialized_cache() -> StaticCache:
    cache = _make_cache()
    cache.early_initialization(
        batch_size=1,
        num_heads=2,
        head_dim=4,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    return cache


class _UpdateCache(nn.Module):
    def forward(self, value, cache):
        cache.layers[0].keys.add_(value)
        return {"value": cache.layers[0].keys[..., :1, :], "cache": cache}


class _InitializeCache(nn.Module):
    def forward(self, key, cache, cache_position):
        keys, _ = cache.update(key, key, 0, {"cache_position": cache_position})
        return keys


class _ReadCache(nn.Module):
    def forward(self, value, cache):
        layer = cache.layers[0]
        return value + layer.keys.sum() + layer.values.sum()


def test_initialized_static_cache_preserves_caller_owned_output_identity():
    module = _UpdateCache().eval()
    recorded_cache = _make_initialized_cache()
    recorded_layer = recorded_cache.layers[0]
    assert isinstance(recorded_layer, StaticLayer)
    recorded_keys = recorded_layer.keys
    assert recorded_keys is not None
    value = torch.ones_like(recorded_keys)
    sample = ((value, recorded_cache), {})
    graph_spec = make_recorded_graph_spec(module, sample)
    exported = TorchExporter().export(module, sample, graph_spec).exported_program.module()

    runtime_cache = _make_initialized_cache()
    arguments = graph_spec.forward_signature.normalize((value, runtime_cache), {}).arguments
    flat_inputs = graph_spec.input_spec.flatten_tensors(arguments)
    output = graph_spec.restore_outputs(exported(*flat_inputs), arguments)

    assert output["cache"] is runtime_cache
    torch.testing.assert_close(output["value"], value[..., :1, :])
    runtime_layer = runtime_cache.layers[0]
    assert isinstance(runtime_layer, StaticLayer)
    torch.testing.assert_close(runtime_layer.keys, value)


def test_lazy_static_cache_initialization_survives_the_tensor_export_boundary():
    module = _InitializeCache().eval()
    key = torch.ones(1, 2, 1, 4)
    sample = ((key, _make_cache(), torch.tensor([0])), {})
    graph_spec = make_recorded_graph_spec(module, sample)
    exported = TorchExporter().export(module, sample, graph_spec).exported_program.module()

    runtime_cache = _make_cache()
    arguments = graph_spec.forward_signature.normalize((key, runtime_cache, torch.tensor([0])), {}).arguments
    flat_inputs = graph_spec.input_spec.flatten_tensors(arguments)
    output = graph_spec.restore_outputs(exported(*flat_inputs), arguments)

    runtime_layer = runtime_cache.layers[0]
    assert isinstance(runtime_layer, StaticLayer)
    assert runtime_layer.keys is not None
    torch.testing.assert_close(output[..., :1, :], key)
    torch.testing.assert_close(runtime_layer.keys[..., :1, :], key)
    assert runtime_layer.is_initialized
    assert runtime_layer.device == key.device
    assert runtime_layer.keys.dtype == key.dtype

    reference_cache = _make_cache()
    reference_cache.update(key, key, 0, {"cache_position": torch.tensor([0])})
    reference_layer = reference_cache.layers[0]
    assert isinstance(reference_layer, StaticLayer)
    # Compare the fields supplied by this Transformers version, requiring each on the restored layer.
    # 4.x uses head_dim; 5.x splits key/value dimensions and newer releases rename max_batch_size.
    # Recent 5.x releases keep dtype on the tensors instead of the layer.
    for field in ("dtype", "max_batch_size", "batch_size", "num_heads", "head_dim", "k_head_dim", "v_head_dim"):
        if hasattr(reference_layer, field):
            assert getattr(runtime_layer, field) == getattr(reference_layer, field), field
    assert runtime_layer.values is not None
    torch.testing.assert_close(runtime_layer.values, reference_layer.values)

    # A second eager update checks that restored initialization state is usable by the installed API.
    next_key = key * 3
    position = torch.tensor([1])
    actual_keys, actual_values = runtime_cache.update(next_key, next_key, 0, {"cache_position": position})
    expected_keys, expected_values = reference_cache.update(next_key, next_key, 0, {"cache_position": position})
    torch.testing.assert_close(actual_keys, expected_keys)
    torch.testing.assert_close(actual_values, expected_values)


@pytest.mark.parametrize(
    "exporter",
    (
        pytest.param(TorchExporter(), id="inductor"),
        pytest.param(
            TorchExporter(use_dynamic=False, strict=False, fallback_to_dynamic_hints=True),
            id="torch-tensorrt",
        ),
    ),
)
def test_static_cache_export_accepts_a_dynamic_tensor_input(exporter):
    module = _ReadCache().eval()
    cache = _make_initialized_cache()
    sample = ((torch.ones(2, 4), cache), {})
    graph_spec = make_graph_spec(module.forward, sample, module(*sample[0]))
    update_input_spec(graph_spec, ((torch.ones(3, 4), cache), {}))

    exported = exporter.export(module, sample, graph_spec).exported_program.module()

    runtime_value = torch.ones(3, 4)
    arguments = graph_spec.forward_signature.normalize((runtime_value, _make_initialized_cache()), {}).arguments
    flat_inputs = graph_spec.input_spec.flatten_tensors(arguments)
    output = graph_spec.restore_outputs(exported(*flat_inputs), arguments)

    torch.testing.assert_close(output, runtime_value)


def _make_encoder_decoder_cache(*, initialized=True):
    config = WhisperConfig(
        d_model=8,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=16,
        decoder_ffn_dim=16,
        max_source_positions=4,
        max_target_positions=8,
    )
    caches = [StaticCache(config=config, max_cache_len=length) for length in (8, 4)]
    if initialized:
        for cache in caches:
            cache.early_initialization(
                batch_size=1, num_heads=2, head_dim=4, dtype=torch.float32, device=torch.device("cpu")
            )
    return EncoderDecoderCache(*caches)


class _WhisperCacheUpdate(nn.Module):
    """Follow Whisper's self-attention writes and one-time cross-attention initialization."""

    def forward(self, key, encoder_key, cache, cache_position):
        keys, _ = cache.self_attention_cache.update(key, key * 2, 0, {"cache_position": cache_position})
        if not cache.is_updated.get(0, False):
            cache.cross_attention_cache.update(
                encoder_key, encoder_key * 3, 0, {"cache_position": torch.arange(encoder_key.shape[-2])}
            )
            cache.is_updated[0] = True
        return {"keys": keys, "encoder_keys": cache.cross_attention_cache.layers[0].keys, "cache": cache}


def _assert_cache_matches(actual, expected):
    assert actual.is_updated == expected.is_updated
    for name in ("self_attention_cache", "cross_attention_cache"):
        actual_layer = getattr(actual, name).layers[0]
        expected_layer = getattr(expected, name).layers[0]
        assert actual_layer.is_initialized == expected_layer.is_initialized
        torch.testing.assert_close(actual_layer.keys, expected_layer.keys)
        torch.testing.assert_close(actual_layer.values, expected_layer.values)


def test_static_encoder_decoder_cache_metadata_includes_both_caches_and_readiness():
    cache = _make_encoder_decoder_cache()
    before = SampleMetadata.from_inputs({"cache": cache}, strict=True)

    expected_paths = set()
    for name in ("self_attention_cache", "cross_attention_cache"):
        layer = getattr(cache, name).layers[0]
        prefix = ("cache", name, "layers", 0)
        expected_paths.update({(*prefix, "keys"), (*prefix, "values")})
        # Some Transformers versions track the cache length as a tensor.
        if isinstance(getattr(layer, "cumulative_length", None), torch.Tensor):
            expected_paths.add((*prefix, "cumulative_length"))
    assert {locator.path for locator, _ in before.tensor_data} == expected_paths
    assert {locator.path: value for locator, value in before.other_data}[("cache", "is_updated", 0)] is False

    cache.is_updated[0] = True
    after = SampleMetadata.from_inputs({"cache": cache}, strict=True)

    # These phases take different Python branches even when all tensor shapes are identical.
    assert before != after


def test_static_encoder_decoder_cache_decode_graph_identity_distinguishes_readiness(monkeypatch):
    """Validate whether readiness can select separate graphs within the decode phase."""
    monkeypatch.setattr(config, "enable_transformers_integration", True)
    cache = _make_encoder_decoder_cache()
    inputs = {"cache": cache, "cache_position": torch.tensor([1])}
    initializing = SampleMetadata.from_inputs(inputs, strict=True)

    cache.is_updated[0] = True
    ready = SampleMetadata.from_inputs(inputs, strict=True)

    assert initializing.llm_phase == ready.llm_phase == "decode"
    assert len({initializing: "initialize-cross-attention", ready: "reuse-cross-attention"}) == 2
    restored = SampleMetadata.from_dict(ready.to_dict())
    assert restored == ready
    assert hash(restored) == hash(ready)
    assert restored != initializing


@pytest.mark.parametrize("strict", [False, True])
def test_static_encoder_decoder_cache_decode_reuses_graph_across_positions(monkeypatch, strict):
    monkeypatch.setattr(config, "enable_transformers_integration", True)
    cache = _make_encoder_decoder_cache()
    cache.is_updated[0] = True
    first = SampleMetadata.from_inputs({"cache": cache, "cache_position": torch.tensor([1])}, strict=strict)
    later = SampleMetadata.from_inputs({"cache": cache, "cache_position": torch.tensor([2, 3])}, strict=strict)
    prefill = SampleMetadata.from_inputs({"cache": cache, "cache_position": torch.tensor([0])}, strict=strict)

    assert first == later
    assert hash(first) == hash(later)
    assert first != prefill
    assert prefill != first
    assert len({first, later, prefill}) == 2


def test_static_encoder_decoder_cache_non_strict_matching_ignores_readiness(monkeypatch):
    monkeypatch.setattr(config, "enable_transformers_integration", True)
    cache = _make_encoder_decoder_cache()
    inputs = {"cache": cache, "cache_position": torch.tensor([1])}
    initializing = SampleMetadata.from_inputs(inputs, strict=False)
    cache.is_updated[0] = True
    ready = SampleMetadata.from_inputs(inputs, strict=False)

    assert initializing == ready
    assert hash(initializing) == hash(ready)


@pytest.mark.parametrize("check_graph", [False, True])
def test_static_encoder_decoder_cache_dispatch_distinguishes_decode_readiness(monkeypatch, check_graph):
    monkeypatch.setattr(config, "enable_transformers_integration", True)
    signature = ForwardSignature.from_callable(_WhisperCacheUpdate().forward)
    cache = _make_encoder_decoder_cache()
    key = torch.ones(1, 2, 1, 4)
    encoder_key = torch.ones(1, 2, 4, 4)
    args = (key, encoder_key, cache, torch.tensor([1]))
    inputs = signature.normalize(args, {}).arguments
    initializing = SampleMetadata.from_inputs(inputs, strict=True)
    cache.is_updated[0] = True
    ready = SampleMetadata.from_inputs(inputs, strict=True)
    initialize_backend = Mock(spec=Backend)
    initialize_backend.infer.return_value = "initialize-cross-attention"
    reuse_backend = Mock(spec=Backend)
    reuse_backend.infer.return_value = "reuse-cross-attention"
    module_config = AITuneConfig()
    module_config.strict_mode = True
    backends: OrderedDict[SampleMetadata, Backend] = OrderedDict([
        (SampleMetadata.from_dict(initializing.to_dict()), initialize_backend),
        (SampleMetadata.from_dict(ready.to_dict()), reuse_backend),
    ])
    tuned = TunedModule(backends, "whisper-cache", signature, check_graph=check_graph, config=module_config)

    for readiness, expected in ((False, "initialize-cross-attention"), (True, "reuse-cross-attention")):
        cache.is_updated[0] = readiness
        assert tuned(*args) == expected
        assert tuned(key, encoder_key, cache, cache_position=torch.tensor([2])) == expected

    assert initialize_backend.infer.call_count == reuse_backend.infer.call_count == 2


@pytest.mark.parametrize("positions", [(0, 1, 2), (1, 2, 3)], ids=["prefill-then-decode", "decode-only"])
def test_static_encoder_decoder_cache_recording_separates_cross_attention_initialization(
    tmp_path, monkeypatch, positions
):
    monkeypatch.setattr(config, "enable_transformers_integration", True)
    module_config = AITuneConfig()
    module_config.strict_mode = True
    recording = RecordingModule(
        _WhisperCacheUpdate().eval(), "whisper-cache", cache_dir_resolver=lambda: tmp_path, config=module_config
    )
    cache = _make_encoder_decoder_cache()
    key = torch.ones(1, 2, 1, 4)
    encoder_key = torch.full((1, 2, 4, 4), 7.0)

    for position in positions:
        recording(key, encoder_key, cache, torch.tensor([position]))

    assert len(recording.graph_specs) == 2
    phase_flags = [
        {locator.path: value for locator, value in graph.input_spec.other_data}[("cache", "is_updated", 0)]
        for graph in recording.graph_specs
    ]
    assert phase_flags == [False, True]
    assert [graph.input_spec.llm_phase for graph in recording.graph_specs] == [
        "prefill" if positions[0] == 0 else "decode",
        "decode",
    ]
    assert cache.is_updated[0] is True
    cross_layer = cache.cross_attention_cache.layers[0]
    assert isinstance(cross_layer, StaticLayer)
    torch.testing.assert_close(cross_layer.keys, encoder_key)


@pytest.mark.parametrize("initialized", [False, True], ids=["lazy", "preallocated"])
def test_static_encoder_decoder_cache_prefill_restores_nested_state_and_aliases(initialized):
    module = _WhisperCacheUpdate().eval()
    key = torch.ones(1, 2, 1, 4)
    encoder_key = torch.full((1, 2, 4, 4), 7.0)
    sample = ((key, encoder_key, _make_encoder_decoder_cache(initialized=initialized), torch.tensor([0])), {})
    graph_spec = make_recorded_graph_spec(module, sample, strict=True)
    exported = TorchExporter().export(module, sample, graph_spec).exported_program.module()
    runtime_cache = _make_encoder_decoder_cache(initialized=initialized)
    expected_cache = _make_encoder_decoder_cache(initialized=initialized)
    arguments = graph_spec.forward_signature.normalize(
        (key, encoder_key, runtime_cache, torch.tensor([0])), {}
    ).arguments

    expected = module(key, encoder_key, expected_cache, torch.tensor([0]))
    actual = graph_spec.restore_outputs(exported(*graph_spec.input_spec.flatten_tensors(arguments)), arguments)

    assert actual["cache"] is runtime_cache
    self_layer = runtime_cache.self_attention_cache.layers[0]
    cross_layer = runtime_cache.cross_attention_cache.layers[0]
    assert isinstance(self_layer, StaticLayer)
    assert isinstance(cross_layer, StaticLayer)
    assert actual["keys"] is self_layer.keys
    assert actual["encoder_keys"] is cross_layer.keys
    torch.testing.assert_close(actual["keys"], expected["keys"])
    _assert_cache_matches(runtime_cache, expected_cache)
    # Export and recording must leave the supplied reference cache unchanged.
    assert sample[0][2].is_updated[0] is False


def test_static_encoder_decoder_cache_decode_round_trip_preserves_independent_callers(tmp_path):
    module = _WhisperCacheUpdate().eval()
    key = torch.ones(1, 2, 1, 4)
    encoder_key = torch.full((1, 2, 4, 4), 7.0)
    initial_cache = _make_encoder_decoder_cache()
    module(key, encoder_key, initial_cache, torch.tensor([0]))
    sample = ((key, encoder_key, initial_cache, torch.tensor([1])), {})
    graph_spec = make_recorded_graph_spec(module, sample, strict=True)
    program = TorchExporter().export(module, sample, graph_spec).exported_program
    path = tmp_path / "static-encoder-decoder.pt2"
    torch.export.save(program, path)
    exported = torch.export.load(path).module()
    graph_spec = GraphSpec.from_dict(graph_spec.to_dict())
    actual_caches = [deepcopy(initial_cache), deepcopy(initial_cache)]
    expected_caches = [deepcopy(initial_cache), deepcopy(initial_cache)]

    for cache_index, position, scale in ((0, 1, 2.0), (1, 1, 9.0), (0, 2, 3.0)):
        runtime_key = key * scale
        # Cross-attention must reuse its original state despite different encoder inputs during decode.
        changed_encoder_key = encoder_key * scale
        actual_cache = actual_caches[cache_index]
        args = (runtime_key, changed_encoder_key, actual_cache, torch.tensor([position]))
        arguments = graph_spec.forward_signature.normalize(args, {}).arguments
        expected = module(runtime_key, changed_encoder_key, expected_caches[cache_index], torch.tensor([position]))
        actual = graph_spec.restore_outputs(exported(*graph_spec.input_spec.flatten_tensors(arguments)), arguments)

        assert actual["cache"] is actual_cache
        torch.testing.assert_close(actual["keys"], expected["keys"])
        torch.testing.assert_close(actual["encoder_keys"], encoder_key)
        for actual_cache, expected_cache in zip(actual_caches, expected_caches, strict=True):
            _assert_cache_matches(actual_cache, expected_cache)
