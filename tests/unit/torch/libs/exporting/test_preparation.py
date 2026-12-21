# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for exporter-neutral tensor preparation."""

import torch

from aitune.torch.libs.exporting import prepare_tensor_export
from aitune.torch.libs.exporting.preparation import has_room_for_weight_copy
from aitune.torch.module.recording_module import RecordingModule
from tests.toy_models import TOY_EXPORT_MODELS


class CountingModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.call_count = 0

    def forward(self, x):
        self.call_count += 1
        return x + 1


def test_export_memory_decision_uses_target_device_and_counts_tied_weights_once(mocker):
    """A second copy fits when free space exceeds the unique parameter size.

    Args:
        mocker: Supply GPU memory readings without allocating on CUDA.
    """
    projection = torch.nn.Linear(8, 8, bias=False, dtype=torch.float32)
    model = torch.nn.Sequential(projection, projection)
    target = torch.device("cuda:1")
    memory = mocker.patch("torch.cuda.mem_get_info", side_effect=[(257, 1024), (256, 1024)])

    assert has_room_for_weight_copy(model, target) is True
    assert has_room_for_weight_copy(model, target) is False
    assert memory.call_args_list == [mocker.call(target), mocker.call(target)]


def test_export_memory_preserves_distributed_tracing_and_handles_unavailable_counters(mocker, caplog):
    """Report unknown capacity for collectives and unavailable memory counters.

    Args:
        mocker: Simulate distributed execution and a failed CUDA query.
        caplog: Capture the diagnostic for the unavailable reading.
    """
    model = torch.nn.Linear(8, 8)
    memory = mocker.patch("torch.cuda.mem_get_info", side_effect=RuntimeError("query unavailable"))
    distributed = mocker.patch("aitune.torch.libs.exporting.preparation.is_distributed_module", return_value=True)
    assert has_room_for_weight_copy(model, "cuda") is None
    memory.assert_not_called()
    distributed.return_value = False
    assert has_room_for_weight_copy(model, "cuda") is None
    assert "query unavailable" in caplog.text


def test_prepare_moves_nested_tensor_leaves_to_device(mocker):
    model = dict(TOY_EXPORT_MODELS)["complex"]().eval()
    sample = model.samples(batch_sizes=[2])[0]
    graph_spec = model.graph_spec(batch_sizes=[2])
    model.to("meta")

    preparation = prepare_tensor_export(model, sample, graph_spec, device="meta")

    assert preparation.flat_inputs
    assert preparation.adapter.training is model.training
    assert all(tensor.device.type == "meta" for tensor in preparation.flat_inputs)

    forward = mocker.spy(model, "forward")
    preparation.adapter(*preparation.flat_inputs)

    forward.assert_called_once()
    args, kwargs = forward.call_args
    assert len(args) == len(sample[0]) == 2
    assert kwargs.keys() == sample[1].keys()
    assert args[0].device.type == "meta"
    assert args[1][0].device.type == "meta"
    assert kwargs["options"]["residuals"][0].device.type == "meta"
    assert kwargs["scale"].device.type == "meta"
    assert args[1][1] is None
    assert kwargs["options"]["residuals"][1] is None
    assert kwargs["options"]["metadata"] == {"mode": "add"}


def test_prepare_preserves_distributed_tensor_placement(mocker):
    model = dict(TOY_EXPORT_MODELS)["simple"]().eval()
    sample = model.samples(batch_sizes=[2])[0]
    graph_spec = model.graph_spec(batch_sizes=[2])
    tensor = sample[0][0]
    mocker.patch("aitune.torch.utils.module.DTensor", torch.Tensor)

    preparation = prepare_tensor_export(model, sample, graph_spec, device="meta")

    prepared_tensor = preparation.flat_inputs[0]
    assert prepared_tensor.device == tensor.device
    assert prepared_tensor is not tensor


def test_prepare_uses_recorded_graph_spec_without_calling_module(tmp_path):
    model = CountingModule()
    recording = RecordingModule(model, "counting", cache_dir_resolver=lambda: tmp_path)
    x = torch.ones(2)
    recording(x)

    graph_spec = recording.graph_specs[0]
    sample = recording.samples_for_graph_spec(graph_spec)[0]
    preparation = prepare_tensor_export(model, sample, graph_spec)

    assert model.call_count == 1
    torch.testing.assert_close(preparation.flat_inputs, (x,))
