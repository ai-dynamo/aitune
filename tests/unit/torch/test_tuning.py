# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test for tune function."""

import logging
from collections import Counter
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import Dataset

from aitune.exceptions import AITuneUserInputError
from aitune.torch import tuning
from aitune.torch.backend.backend import DummyBackend
from aitune.torch.config import config as global_config
from aitune.torch.dataloader import DataLoaderFactory
from aitune.torch.distributed import DistributedOutcome, coordinator
from aitune.torch.jit.config import config as jit_config
from aitune.torch.jit.patched_module import ModuleState as JITModuleState
from aitune.torch.jit.patched_module import PatchedModule
from aitune.torch.jit.patcher import prepare_for_jit_tuning
from aitune.torch.module.tuned_module import TunedModule
from aitune.torch.module.wrapper_module import Module, ModuleState
from aitune.torch.module_registry import MODULE_REGISTRY
from aitune.torch.tune_strategy import OneBackendStrategy
from aitune.torch.tuning import tune


class DummyDataset(Dataset):
    def __init__(self, size=10):
        self.size = size

    def __len__(self):
        return self.size

    def __getitem__(self, index):
        return torch.randn(3, 32, 32)


def test_tune_rejects_already_tuned_module_before_recording_or_deactivation(mocker):
    loaded_module = Mock()
    loaded_module.state = ModuleState.TUNED
    vanilla_module = Mock()
    vanilla_module.state = ModuleState.RECORDING
    pipeline = Mock()
    clear_cache = mocker.patch("aitune.torch.tuning._clear_cache")
    mocker.patch.dict(MODULE_REGISTRY.modules, {"loaded": loaded_module, "vanilla": vanilla_module}, clear=True)

    with pytest.raises(AITuneUserInputError, match="loaded"):
        tune(pipeline, DummyDataset(size=1), batch_sizes=[1], clear_cache=True)

    clear_cache.assert_not_called()
    pipeline.assert_not_called()
    loaded_module.deactivate.assert_not_called()
    vanilla_module.deactivate.assert_not_called()


@pytest.mark.parametrize("dry_run", [True, False])
def test_tune(mocker, dry_run):
    # given
    mock_module = Mock()
    mock_module.backends = {}
    dataset = DummyDataset()
    batch_sizes = [1, 2, 4]
    max_batches = 2
    device = "cpu"

    mocker.patch.dict(MODULE_REGISTRY.modules, {"test_module": mock_module}, clear=True)
    mocker.patch("aitune.torch.tuning._describe_module")

    # when
    tune(
        mock_module,
        dataset,
        batch_sizes=batch_sizes,
        max_num_batches_per_batch_size=max_batches,
        device=device,
        dry_run=dry_run,
        disable_external_logging=False,
    )

    # then
    assert mock_module.call_count > 0
    mock_module.tune.assert_called_once_with(dry_run=dry_run, device=device)

    batch_size_counter = Counter()
    for args, _ in mock_module.call_args_list:
        bs = args[0].size(0)
        batch_size_counter[bs] += 1

    assert batch_size_counter == Counter({1: max_batches, 2: max_batches, 4: max_batches})


@pytest.mark.parametrize("clear_cache", [True, False])
def test_tune_with_cache_clear(mocker, clear_cache):
    # given
    mock_module = Mock()
    mock_module.backends = {}
    dataset = DummyDataset()
    batch_sizes = [1, 2, 4]
    max_batches = 2

    mocker.patch.dict(MODULE_REGISTRY.modules, {"test_module": mock_module}, clear=True)
    mocker.patch("aitune.torch.tuning._describe_module")
    spy_clear_cache = mocker.spy(tuning, "_clear_cache")

    # when
    tune(
        mock_module,
        dataset,
        batch_sizes=batch_sizes,
        max_num_batches_per_batch_size=max_batches,
        disable_external_logging=False,
        clear_cache=clear_cache,
    )

    # then
    assert mock_module.call_count > 0
    mock_module.tune.assert_called_once_with(dry_run=False, device=None)

    assert spy_clear_cache.call_count == (1 if clear_cache else 0)

    batch_size_counter = Counter()
    for args, _ in mock_module.call_args_list:
        bs = args[0].size(0)
        batch_size_counter[bs] += 1

    assert batch_size_counter == Counter({1: max_batches, 2: max_batches, 4: max_batches})


def test_tune_rejects_busy_cache_before_clearing_or_recording(aitune_cache_dir):
    sample = aitune_cache_dir / "sample.pt"
    contender = Mock()

    def record(value):
        sample.touch()
        with pytest.raises(AITuneUserInputError, match="AITUNE_CACHE_DIR"):
            tune(contender, DummyDataset(size=1), batch_sizes=[1], clear_cache=True)
        contender.assert_not_called()
        assert sample.exists()

    tune(record, DummyDataset(size=1), batch_sizes=[1], clear_cache=True)
    tune(contender, DummyDataset(size=1), batch_sizes=[1], clear_cache=True)
    contender.assert_called_once()
    assert not sample.exists()


def test_tune_clear_cache_clears_configured_cache_dir(mocker, tmp_path, aitune_cache_dir):
    # given
    mock_module = Mock()
    mock_module.backends = {}
    configured_cache_dir = tmp_path / "configured_cache"
    (configured_cache_dir / "test_module").mkdir(parents=True)
    (aitune_cache_dir / "test_module").mkdir(parents=True)
    global_config.cache_dir = configured_cache_dir

    mocker.patch.dict(MODULE_REGISTRY.modules, {"test_module": mock_module}, clear=True)
    mocker.patch("aitune.torch.tuning._describe_module")

    # when
    tune(mock_module, DummyDataset(size=1), batch_sizes=[1], clear_cache=True)

    # then
    assert list(configured_cache_dir.iterdir()) == [configured_cache_dir / ".aitune.lock"]
    assert (aitune_cache_dir / "test_module").is_dir()


def test_tune_with_dataloader_factory(mocker):
    # given
    mock_module = Mock()
    mock_module.backends = {}
    dataset = DummyDataset()
    factory = DataLoaderFactory(dataset)

    mocker.patch.dict(MODULE_REGISTRY.modules, {"test_module": mock_module}, clear=True)
    mocker.patch("aitune.torch.tuning._describe_module")

    # when
    tune(mock_module, factory, batch_sizes=[2], disable_external_logging=False)

    # then
    assert mock_module.call_count > 0


@pytest.mark.parametrize("batch_size", [1, 2, 4])
def test_tune_preserves_tensor_batches_from_custom_collator(batch_size):
    dataset = [torch.tensor([index, index + 1, index + 2], dtype=torch.float32) for index in range(4)]
    factory = DataLoaderFactory(dataset, collate_fn=torch.utils.data.default_collate)
    model = torch.nn.Linear(3, 1)
    received = []

    def record_input(_module, args, _output):
        received.append(args[0].clone())

    handle = model.register_forward_hook(record_input)
    try:
        tune(model, factory, batch_sizes=[batch_size], device="cpu")
    finally:
        handle.remove()

    assert len(received) == len(dataset) // batch_size
    assert all(batch.shape == (batch_size, 3) for batch in received)
    torch.testing.assert_close(torch.cat(received), torch.stack(dataset))


def test_tune_disable_external_logging(mocker):
    """Test that the tune function correctly responds to disable_external_logging parameter."""
    # given
    mock_func = Mock()
    dataset = DummyDataset(size=1)  # Small dataset for quick test

    spy_libraries_logging = mocker.spy(tuning, "libraries_logging")

    mocker.patch.dict(MODULE_REGISTRY.modules, {}, clear=True)

    # when
    tune(mock_func, dataset, batch_sizes=[1], disable_external_logging=False)

    # then
    spy_libraries_logging.assert_called_once_with(False)

    # Reset spy for next test
    spy_libraries_logging.reset_mock()

    # when
    tune(mock_func, dataset, batch_sizes=[1], disable_external_logging=True)

    # then
    spy_libraries_logging.assert_called_once_with(True)


def test_tune_releases_first_graph_before_tuning_next_graph(mocker):
    """A completed graph should leave its runner inactive while the next graph needs memory."""
    first = OneBackendStrategy(DummyBackend())
    first.enable_performance_validation(False)
    first.enable_correctness_check(False)
    first_tune = mocker.spy(first, "tune")
    second = OneBackendStrategy(DummyBackend())
    active_during_second = []

    def fail_second_graph(*args, **kwargs):
        active_during_second.append(first_tune.spy_return.is_active)
        raise torch.OutOfMemoryError("second graph cannot load its runner")

    mocker.patch.object(second, "tune", side_effect=fail_second_graph)
    module = Module(torch.nn.Linear(4, 4), "projection", strategies=[first, second])

    def pipeline(x):
        return module(x), module(x.unsqueeze(1))

    tune(pipeline, [torch.ones(4)], batch_sizes=[1], device="cpu", ignore_failing_modules=True)

    assert module.state == ModuleState.PASSTHROUGH
    assert active_during_second == [False]
    assert not first_tune.spy_return.is_active


def test_tune_releases_last_runner_and_preserves_weights_when_reactivation_fails(mocker):
    """The last graph is still active when the first graph fails to reload."""
    first = OneBackendStrategy(DummyBackend())
    last = OneBackendStrategy(DummyBackend())
    for strategy in (first, last):
        strategy.enable_performance_validation(False)
        strategy.enable_correctness_check(False)
    first_tune = mocker.spy(first, "tune")
    last_tune = mocker.spy(last, "tune")
    mocker.patch.object(DummyBackend, "_activate", side_effect=torch.OutOfMemoryError("runners cannot coexist"))
    projection = torch.nn.Linear(4, 4)
    value = torch.ones(1, 4)
    expected = projection(value).detach()
    module = Module(projection, "projection", strategies=[first, last])

    def pipeline(x):
        return module(x), module(x.unsqueeze(1))

    tune(pipeline, list(value), batch_sizes=[1], device="cpu", ignore_failing_modules=True)

    assert module.state == ModuleState.PASSTHROUGH
    assert not first_tune.spy_return.is_active
    assert not last_tune.spy_return.is_active
    torch.testing.assert_close(pipeline(value), (expected, expected.unsqueeze(1)))


@pytest.mark.parametrize("workflow", ["aot", "jit"])
@pytest.mark.parametrize(
    "offload_device",
    [
        "cpu",
        pytest.param(
            "meta",
            marks=pytest.mark.xfail(
                strict=True,
                raises=pytest.RaisesExc(NotImplementedError, match="Cannot copy out of meta tensor"),
                reason="The local rank offloads to meta before learning that another rank failed activation.",
            ),
        ),
    ],
)
@torch.no_grad()
def test_remote_activation_failure_restores_eager_weights(workflow, offload_device, monkeypatch):
    """A rank that activated both runners must still be able to roll back.

    Args:
        workflow: Tuning entry point to exercise.
        offload_device: Placement requested after successful tuning.
        monkeypatch: Simulate the other rank at the first collective after activation.
    """
    monkeypatch.setattr(global_config, "device_after_tuning", offload_device)
    activated = []
    activate = TunedModule.activate
    outcome = coordinator.outcome
    reported = False

    def activate_locally(module):
        activate(module)
        activated.extend(module.backends.values())

    def report_remote_failure(local_error):
        nonlocal reported
        if activated and not reported and local_error is None:
            reported = True
            return DistributedOutcome((None, "rank 1 ran out of memory while reloading a graph"))
        return outcome(local_error)

    monkeypatch.setattr(TunedModule, "activate", activate_locally)
    monkeypatch.setattr(coordinator, "outcome", report_remote_failure)
    strategy = OneBackendStrategy(DummyBackend())
    strategy.enable_performance_validation(False)
    strategy.enable_correctness_check(False)
    strategy.enable_find_max_batch_size(False)
    value = torch.ones(1, 4)
    if workflow == "aot":
        projection = torch.nn.Linear(4, 4)
        expected = projection(value).detach()
        model = Module(projection, "projection", strategy=strategy)

        def pipeline(x):
            return model(x), model(x.unsqueeze(1))

        tune(pipeline, list(value), batch_sizes=[1], device="cpu", ignore_failing_modules=True)
        assert model.state == ModuleState.PASSTHROUGH
    else:
        jit_config.device = torch.device("cpu")
        jit_config.strategy = strategy
        jit_config.min_samples = 2
        jit_config.batch_axis_required = False
        with prepare_for_jit_tuning():
            model = torch.nn.Linear(4, 4)
        expected = model(value).detach()
        model(value.unsqueeze(1))
        (head,) = PatchedModule.heads
        assert head._state == JITModuleState.EAGER

    assert reported
    assert len(activated) == 2
    assert all(not runner.is_active for runner in activated)
    torch.testing.assert_close(model(value), expected)
    torch.testing.assert_close(model(value.unsqueeze(1)), expected.unsqueeze(1))


def test_tune_logs_full_exception_for_ignored_module(mocker, caplog, aitune_cache_dir):
    mock_module = Mock()
    mock_module.name = "transformer"
    mock_module.cache_dir = aitune_cache_dir / "transformer"
    mock_module.state = ModuleState.RECORDING
    mock_module.tune.side_effect = RuntimeError("transformer tuning exploded")

    mocker.patch.dict(MODULE_REGISTRY.modules, {"transformer": mock_module}, clear=True)
    mocker.patch("aitune.torch.tuning.setup_logging")

    with caplog.at_level(logging.ERROR, logger="aitune.torch.tuning"):
        tune(mock_module, DummyDataset(size=1), batch_sizes=[1], disable_external_logging=False)

    error_record = next(record for record in caplog.records if "raised an exception" in record.message)
    assert isinstance(error_record.exc_info[1], RuntimeError)
    assert "Traceback (most recent call last)" in caplog.text
    assert "RuntimeError: transformer tuning exploded" in caplog.text

    error_log = aitune_cache_dir / "transformer" / "error.log"
    assert str(error_log) in error_record.message
    assert "Traceback (most recent call last)" in error_log.read_text()
    assert "RuntimeError: transformer tuning exploded" in error_log.read_text()


def test_tune_logs_and_raises_for_non_ignored_module(mocker, caplog, aitune_cache_dir):
    mock_module = Mock()
    mock_module.name = "transformer"
    mock_module.cache_dir = aitune_cache_dir / "transformer"
    mock_module.state = ModuleState.RECORDING
    tuning_error = RuntimeError("transformer tuning exploded")
    mock_module.tune.side_effect = tuning_error

    mocker.patch.dict(MODULE_REGISTRY.modules, {"transformer": mock_module}, clear=True)
    mocker.patch("aitune.torch.tuning.setup_logging")

    with caplog.at_level(logging.ERROR, logger="aitune.torch.tuning"):
        with pytest.raises(RuntimeError, match="transformer tuning exploded") as raised:
            tune(
                mock_module,
                DummyDataset(size=1),
                batch_sizes=[1],
                disable_external_logging=False,
                ignore_failing_modules=False,
            )

    assert raised.value is tuning_error
    mock_module.enable_passthrough.assert_called_once_with(force=False)
    assert "Traceback (most recent call last)" in caplog.text
    assert "RuntimeError: transformer tuning exploded" in caplog.text

    error_log = aitune_cache_dir / "transformer" / "error.log"
    assert str(error_log) in caplog.text
    assert "Traceback (most recent call last)" in error_log.read_text()
    assert "RuntimeError: transformer tuning exploded" in error_log.read_text()
