# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for TorchQuantizer."""

import weakref
from collections.abc import Sequence

import modelopt
import modelopt.torch.quantization as mtq
import pytest
import torch
from packaging.version import Version

from aitune.torch.backend.tensorrt.tensorrt_backend import TensorRTBackendConfig
from aitune.torch.backend.tensorrt.torch_quantization import TorchQuantizationConfig, TorchQuantizer
from tests.toy_models.torch_models import ToyTorchModel
from tests.utilities.helpers import requires_cuda


def test_create_forward_loop():
    """Test the creation of a forward loop function."""
    quantizer = TorchQuantizer()
    samples = [((torch.randn(1, 3, 224, 224),), {}), ((torch.randn(1, 3, 224, 224),), {})]
    forward_loop = quantizer._create_forward_loop(samples=samples, device="cpu")
    assert callable(forward_loop)
    assert forward_loop(torch.nn.Identity()) is None


@requires_cuda
def test_prepare_calibration_sample():
    """Test the preparation of calibration sample."""
    quantizer = TorchQuantizer()
    cpu_sample = (
        (torch.randn(1, 3, 224, 224, device="cpu"),),  # args
        {},  # kwargs
    )

    calibration_sample = quantizer._prepare_calibration_sample(
        sample=cpu_sample,
        device="cuda",
    )

    # validate returned calibration sample
    assert len(calibration_sample) == len(cpu_sample) == 2

    # validate args
    assert len(calibration_sample[0]) == len(cpu_sample[0]) == 1
    assert calibration_sample[0][0].shape == cpu_sample[0][0].shape == (1, 3, 224, 224)
    assert calibration_sample[0][0].device.type == "cuda" != cpu_sample[0][0].device.type

    # validate kwargs
    assert calibration_sample[1] == cpu_sample[1] == {}


def test_get_quantization_config():
    """Test the retrieval of quantization configuration."""
    quantizer = TorchQuantizer()
    assert quantizer._get_quantization_config("NVFP4_DEFAULT_CFG") == mtq.NVFP4_DEFAULT_CFG
    assert quantizer._get_quantization_config("FP8_DEFAULT_CFG") == mtq.FP8_DEFAULT_CFG
    assert quantizer._get_quantization_config("INT8_DEFAULT_CFG") == mtq.INT8_DEFAULT_CFG
    assert quantizer._get_quantization_config("INT8_SMOOTHQUANT_CFG") == mtq.INT8_SMOOTHQUANT_CFG
    assert quantizer._get_quantization_config("INT4_AWQ_CFG") == mtq.INT4_AWQ_CFG

    if Version(modelopt.__version__) >= Version("0.35.0"):
        assert quantizer._get_quantization_config("NVFP4_FP8_MHA_CONFIG") == mtq.NVFP4_FP8_MHA_CONFIG


def test_custom_quantization_config_round_trip():
    custom = {"quant_cfg": [{"quantizer_name": "*time_embedder*", "enable": False}], "algorithm": "mse"}
    config = TensorRTBackendConfig(quantization_config=TorchQuantizationConfig(quantization_config=custom))

    restored = TensorRTBackendConfig.from_dict(config.to_dict()).quantization_config
    assert isinstance(restored, TorchQuantizationConfig)
    assert TorchQuantizer()._get_quantization_config(restored.quantization_config) == custom


def test_get_quantization_config_invalid_config():
    """Test the retrieval of quantization configuration with invalid config."""
    quantizer = TorchQuantizer()
    with pytest.raises(ValueError):
        quantizer._get_quantization_config("INVALID_CFG")


@requires_cuda
def test_quantize():
    """Test the quantization of a model."""
    quantizer = TorchQuantizer()
    model = ToyTorchModel()
    sample = ((model.sample(),), {})
    config = TorchQuantizationConfig()
    quantized_model = quantizer.quantize(model, [sample], config)
    assert quantized_model is not None
    assert isinstance(quantized_model, torch.nn.Module)


@requires_cuda
def test_quantize_leaves_kept_weights_on_the_device():
    """Offloading the original during quantization skips weights that code outside the module still uses."""
    from aitune.torch.utils.module import clear_kept_on_device, keep_on_device

    embed = torch.nn.Embedding(16, 8).cuda()
    head = torch.nn.Linear(8, 16).cuda()
    head.weight = embed.weight  # tied: the embedding lookup outside ``head`` reads the same parameter
    keep_on_device([head.weight], owner=head)
    try:
        sample = ((torch.randn(2, 8, device="cuda"),), {})
        TorchQuantizer().quantize(head, [sample], TorchQuantizationConfig(quantization_config="INT8_DEFAULT_CFG"))

        assert embed.weight.device.type == "cuda"
        assert head.bias.device.type == "cpu"  # not kept: still offloaded to free GPU memory
        embed(torch.randint(0, 16, (2, 4), device="cuda"))  # the outside reader still works
    finally:
        clear_kept_on_device()


def test_quantize_calibrates_on_all_samples(monkeypatch):
    """The calibration forward loop runs the model once per stored sample."""
    seen = []

    class CountingModel(ToyTorchModel):
        def forward(self, x):
            seen.append(x)
            return super().forward(x)

    def fake_quantize(model, quant_config, forward_loop):
        forward_loop(model)
        return model

    monkeypatch.setattr(mtq, "quantize", fake_quantize)

    inputs = [torch.full(CountingModel().sample().shape, float(i)) for i in range(3)]
    samples = [((t,), {}) for t in inputs]

    quantized_model = TorchQuantizer().quantize(CountingModel(), samples, TorchQuantizationConfig(device="cpu"))

    assert quantized_model is not None
    assert len(seen) == len(samples)
    for got, expected in zip(seen, inputs, strict=True):
        assert torch.equal(got, expected)


def test_forward_loop_runs_every_sample_on_each_pass():
    """Multi-pass algorithms such as AWQ re-run the loop; every pass must see all samples."""
    seen = []
    samples = [((t,), {}) for t in (torch.zeros(2), torch.ones(2))]

    forward_loop = TorchQuantizer()._create_forward_loop(samples=samples, device="cpu")
    forward_loop(lambda x: seen.append(x))
    forward_loop(lambda x: seen.append(x))

    assert len(seen) == 2 * len(samples)
    for pass_idx in range(2):
        for sample_idx, ((tensor,), _) in enumerate(samples):
            assert torch.equal(seen[pass_idx * len(samples) + sample_idx], tensor)


def test_forward_loop_releases_each_sample_before_loading_the_next():
    """The loop must not keep sample i alive while the store loads sample i+1."""
    refs = []

    class StoreLike(Sequence):
        def __len__(self):
            return 3

        def __getitem__(self, index):
            raise NotImplementedError("iteration only")

        def __iter__(self):
            for _ in range(3):
                assert not refs or refs[-1]() is None
                tensor = torch.zeros(2)
                refs.append(weakref.ref(tensor))
                sample = ((tensor,), {})
                yield sample
                del tensor, sample

    forward_loop = TorchQuantizer()._create_forward_loop(samples=StoreLike(), device="cpu")
    forward_loop(lambda x: None)
