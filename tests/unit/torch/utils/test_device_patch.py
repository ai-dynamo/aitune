# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test device reporting for modules containing tuned submodules."""

import pytest
import torch

from aitune.torch.jit.config import JITMode, config
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.tune_strategy.tune_strategy import DummyTuneStrategy
from aitune.torch.utils.device_patch import get_tuned_execution_device, patch_device_property
from tests.toy_models.device_reporting import EXECUTION_DEVICE, DeviceReportingModel, wrap_child


def test_get_tuned_execution_device_returns_device_of_tuned_owner():
    parent = DeviceReportingModel()
    wrap_child(parent, "encoder").to("meta")

    assert get_tuned_execution_device(parent) == EXECUTION_DEVICE


def test_get_tuned_execution_device_ignores_untuned_owner():
    parent = DeviceReportingModel()
    wrap_child(parent, "encoder", tuned=False)

    assert get_tuned_execution_device(parent) is None


def test_get_tuned_execution_device_ignores_tuned_module_not_owning_first_parameter():
    parent = DeviceReportingModel()
    wrap_child(parent, "decoder").to("meta")

    assert get_tuned_execution_device(parent) is None


def test_get_tuned_execution_device_returns_none_without_registered_tensors():
    module = torch.nn.Module()
    module.offset = torch.zeros(1, device="meta")

    assert get_tuned_execution_device(module) is None


def test_get_tuned_execution_device_uses_buffers_without_parameters():
    parent = torch.nn.Module()
    parent.norm = torch.nn.BatchNorm1d(2, affine=False)
    wrap_child(parent, "norm").to("meta")

    assert get_tuned_execution_device(parent) == EXECUTION_DEVICE


class Autoencoder(torch.nn.Module):
    """Calls its submodules from methods other than forward, like Diffusers autoencoders."""

    def __init__(self):
        super().__init__()
        self.encoder = torch.nn.Linear(2, 2)
        self.decoder = torch.nn.Linear(2, 2)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def encode(self, x):
        return self.encoder(x)

    def decode(self, x):
        return self.decoder(x)


patch_device_property(Autoencoder)


@pytest.fixture
def jit_tuned_autoencoder(mocker, tmp_path) -> Autoencoder:
    config.mode = JITMode.TUNE_EAGER
    config.device = torch.device("cpu")
    config.detect_graph_breaks = False
    config.cache_dir = tmp_path / "jit-cache"
    mocker.patch.object(config, "resolve_strategy", return_value=DummyTuneStrategy())

    with prepare_for_jit_tuning():
        return Autoencoder()


def test_jit_tuned_owner_called_outside_parent_forward_reports_execution_device(jit_tuned_autoencoder):
    jit_tuned_autoencoder.encode(torch.randn(1, 2))

    assert jit_tuned_autoencoder.encoder.weight.device == torch.device("meta")
    assert jit_tuned_autoencoder.device == torch.device("cpu")


def test_jit_tuned_module_not_owning_first_parameter_is_ignored(jit_tuned_autoencoder):
    jit_tuned_autoencoder.decode(torch.randn(1, 2))
    jit_tuned_autoencoder.encoder.to("meta")

    assert jit_tuned_autoencoder.decoder.weight.device == torch.device("meta")
    assert jit_tuned_autoencoder.device == torch.device("meta")


def _patched_model_class() -> type[DeviceReportingModel]:
    class Model(DeviceReportingModel):
        @property
        def device(self) -> torch.device:
            return next(self.parameters()).device

    patch_device_property(Model)
    return Model


def test_patch_device_property_reports_execution_device_of_offloaded_tuned_module():
    parent = _patched_model_class()()
    wrapper = wrap_child(parent, "encoder")

    assert parent.device == torch.device("cpu")

    wrapper.to("meta")
    assert parent.device == EXECUTION_DEVICE


def test_patch_device_property_skips_class_without_device_property():
    class Model(DeviceReportingModel):
        device = torch.device("cpu")

    patch_device_property(Model)
    patch_device_property(DeviceReportingModel)

    assert Model.__dict__["device"] == torch.device("cpu")
    assert "device" not in DeviceReportingModel.__dict__


def test_patch_device_property_keeps_meta_without_tuned_owner():
    parent = _patched_model_class()().to("meta")

    assert parent.device == torch.device("meta")
