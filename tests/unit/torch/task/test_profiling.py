# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import time

import pytest

from aitune.torch import Module
from aitune.torch.backend import TorchEagerBackend
from aitune.torch.task.profiling.config import ProfilingConfig
from aitune.torch.task.profiling.events import ProfilingResultEvent
from aitune.torch.task.profiling.measuring_stop_strategy import (
    NumStepsMeasuringStopStrategy,
    StableWindowMeasuringStopStrategy,
)
from aitune.torch.task.profiling.metrics import get_throughput, is_throughput_saturated
from aitune.torch.task.profiling.profiling import ProfilingStatus, _run_profiling_batch_size, profile, profile_backend
from aitune.torch.task.profiling.profiling_stop_strategy import (
    ThroughputSaturatedProfilingStopStrategy,
)
from tests.toy_models.torch_models import ToyTorchModel
from tests.utilities.helpers import make_sample_store


def new_event(
    batch_size: int,
    execution_time: float,
    phase: str = "inference",
    backend_details: str = "torch",
    measurement_id: int = 0,
) -> ProfilingResultEvent:
    return ProfilingResultEvent(
        measurement_id=measurement_id,
        timestamp=time.monotonic_ns(),
        batch_size=batch_size,
        execution_time=execution_time,
        phase=phase,
        backend_details=backend_details,
        model_name="test_model:module_name",
    )


def test_profiling_config_materializes_batch_size_generator():
    batch_sizes = (2**n for n in range(3))

    profiling_config = ProfilingConfig(batch_sizes=batch_sizes)

    assert profiling_config.batch_sizes == [1, 2, 4]


def test_get_throughput_batch_size_1():
    profiling_result = [
        new_event(1, 100e6),
        new_event(1, 100e6),
    ]
    assert int(get_throughput(profiling_result)) == 10


def test_get_throughput_batch_size_20():
    profiling_result = [
        new_event(20, 201e6),
        new_event(20, 201e6),
    ]
    assert int(get_throughput(profiling_result)) == 99


def test_is_throughput_saturated_new():
    profiling_result = [
        new_event(1, 100e6),
        new_event(1, 100e6),
    ]
    assert not is_throughput_saturated(profiling_result, 0.01, [])


def test_is_throughput_saturated_next():
    prev_profiling_result = [
        new_event(1, 100e6),
        new_event(1, 100e6),
    ]
    profiling_result = [
        new_event(2, 201e6),
        new_event(2, 201e6),
        new_event(2, 700e6, phase="memory_alloc"),  # memory allocation is not included in throughput calculation
    ]
    assert is_throughput_saturated(profiling_result, 0.01, prev_profiling_result)


def events_with_throughput(throughput: int) -> list[ProfilingResultEvent]:
    # Each batch takes one second, so throughput in samples per second equals the batch size.
    return [new_event(throughput, 1e9), new_event(throughput, 1e9)]


@pytest.mark.parametrize(
    "min_throughput_gain_ratio,new_throughput,saturated",
    [
        pytest.param(0.25, 124, True, id="24%_gain_short_of_25%_saturated"),
        pytest.param(0.25, 125, False, id="25%_gain_meets_25%_not_saturated"),
        pytest.param(0.25, 126, False, id="26%_gain_exceeds_25%_not_saturated"),
        pytest.param(0.5, 150, False, id="50%_gain_meets_50%_not_saturated"),
        pytest.param(1.0, 200, False, id="100%_gain_meets_100%_not_saturated"),
    ],
)
def test_is_throughput_saturated_at_gain_boundary(
    min_throughput_gain_ratio: float, new_throughput: int, saturated: bool
):
    prev_profiling_result = events_with_throughput(100)
    profiling_result = events_with_throughput(new_throughput)

    assert is_throughput_saturated(profiling_result, min_throughput_gain_ratio, prev_profiling_result) == saturated


@pytest.mark.parametrize("min_throughput_gain_ratio", [-0.01, 1.01])
def test_is_throughput_saturated_rejects_invalid_min_throughput_gain_ratio(min_throughput_gain_ratio: float):
    profiling_result = [
        new_event(1, 100e6),
        new_event(1, 100e6),
    ]

    with pytest.raises(ValueError, match="value must be between 0 and 1"):
        is_throughput_saturated(profiling_result, min_throughput_gain_ratio, profiling_result)


def test_throughput_saturated_threshold_strategy():
    strategy = ThroughputSaturatedProfilingStopStrategy(
        min_throughput_gain_ratio=0.01,
        throughput_backoff_limit=0,
    )
    profiling_result = [
        new_event(1, 100e6),
        new_event(1, 100e6),
    ]
    assert not strategy.should_stop(profiling_result)

    profiling_result = [
        new_event(2, 201e6),
        new_event(2, 201e6),
    ]
    assert strategy.should_stop(profiling_result)


def test_profiling_config_default_profiling_stop_strategy():
    config = ProfilingConfig(batch_sizes=[1])

    assert isinstance(config.profiling_stop_strategy, ThroughputSaturatedProfilingStopStrategy)
    assert config.profiling_stop_strategy.min_throughput_gain_ratio == 0.05
    assert config.profiling_stop_strategy.throughput_backoff_limit == 2


def test_throughput_saturated_strategy_defaults():
    strategy = ThroughputSaturatedProfilingStopStrategy()

    assert strategy.min_throughput_gain_ratio == 0.05
    assert strategy.throughput_backoff_limit == 2


@pytest.mark.parametrize("min_throughput_gain_ratio", [-0.01, 1.01])
def test_throughput_saturated_strategy_rejects_invalid_min_throughput_gain_ratio(
    min_throughput_gain_ratio: float,
):
    with pytest.raises(ValueError, match="value must be between 0 and 1"):
        ThroughputSaturatedProfilingStopStrategy(min_throughput_gain_ratio=min_throughput_gain_ratio)


def test_throughput_saturated_strategy_rejects_negative_backoff_limit():
    with pytest.raises(ValueError, match=r"value must not be negative, got -1\."):
        ThroughputSaturatedProfilingStopStrategy(throughput_backoff_limit=-1)


@pytest.mark.parametrize(
    "events_stop,min_throughput_gain_ratio,throughput_backoff_limit",
    [
        (
            [
                ([(1, 150), (1, 150)], False),
                ([(2, 201), (2, 201)], False),
                ([(4, 400), (4, 400)], False),
                ([(8, 796), (8, 801)], False),
                ([(16, 1592), (16, 1601)], True),
            ],
            0.05,
            2,
        ),
        (
            [
                ([(1, 150), (1, 150)], False),  # 150ms/s, first event
                ([(2, 201), (2, 201)], False),  # 100ms/s, no saturation
                ([(4, 400), (4, 400)], False),  # 100ms/s, saturation
                ([(8, 696), (8, 701)], False),  # 87ms/s, no saturation, best
                ([(16, 1492), (16, 1501)], False),  # 93ms/s, saturation, slower
                ([(32, 3084), (32, 3101)], True),  # 96ms/s, again saturation, slower, stop profiling
            ],
            0.05,
            1,
        ),
    ],
)
def test_throughput_saturated_threshold_strategy_with_backoff_and_reset(
    events_stop, min_throughput_gain_ratio, throughput_backoff_limit
):
    strategy = ThroughputSaturatedProfilingStopStrategy(
        min_throughput_gain_ratio=min_throughput_gain_ratio, throughput_backoff_limit=throughput_backoff_limit
    )

    for events, should_stop in events_stop:
        # setup events
        events = [new_event(batch_size, execution_time) for batch_size, execution_time in events]

        # check if should stop
        assert strategy.should_stop(events) == should_stop, f"Events: {events}, should_stop: {should_stop}"

    assert should_stop, "All events should be consumed"


def test_measurement_stop_strategy_num_steps():
    strategy = NumStepsMeasuringStopStrategy(num_steps=10, warmup_samples=1)
    assert strategy.warmup_samples == 1
    assert not strategy.should_stop([new_event(1, 100e6)])
    for i in range(9):
        assert not strategy.should_stop([new_event(1, 100e6, measurement_id=i)])
    assert strategy.should_stop([new_event(1, 100e6)])
    assert strategy.should_stop([new_event(1, 100e6)])


def test_measurement_stop_strategy_num_steps_defaults():
    strategy = NumStepsMeasuringStopStrategy()

    assert strategy.num_steps == 20
    assert strategy.warmup_samples == 10


def test_measurement_stop_strategy_num_steps_warmup_samples():
    strategy = NumStepsMeasuringStopStrategy(num_steps=3, warmup_samples=2)
    events = [new_event(1, 100e6, measurement_id=i) for i in range(5)]

    assert not strategy.should_stop([events[0]])
    assert not strategy.should_stop([events[1]])
    assert not strategy.should_stop([events[2]])
    assert not strategy.should_stop([events[3]])
    assert strategy.should_stop([events[4]])
    assert strategy.get_events(events) == events[-3:]


def test_measurement_stop_strategy_num_steps_stops_after_warmup_and_steps():
    strategy = NumStepsMeasuringStopStrategy(num_steps=3, warmup_samples=2)
    events = [new_event(1, 100e6, measurement_id=i) for i in range(5)]

    assert not strategy.should_stop(events[:2])
    assert strategy.should_stop(events[2:])


def test_measurement_stop_strategy_num_steps_get_events_returns_last_steps_after_stop():
    strategy = NumStepsMeasuringStopStrategy(num_steps=2, warmup_samples=2)
    events = [new_event(1, 100e6, measurement_id=i) for i in range(5)]

    assert strategy.should_stop(events)
    assert strategy.get_events(events) == events[-2:]


@pytest.mark.parametrize("warmup_samples", [0, -1])
def test_measurement_stop_strategy_num_steps_rejects_non_positive_warmup_samples(warmup_samples: int):
    with pytest.raises(ValueError, match=rf"value must be positive, got {warmup_samples}\."):
        NumStepsMeasuringStopStrategy(warmup_samples=warmup_samples)


def test_measurement_stop_strategy_stable_window_defaults():
    strategy = StableWindowMeasuringStopStrategy()

    assert strategy.window_size == 20
    assert strategy.max_cv_ratio == 0.10
    assert strategy.warmup_samples == 10
    assert strategy.max_samples == 100


@pytest.mark.parametrize("max_cv_ratio", [-0.01, 1.01])
def test_measurement_stop_strategy_stable_window_rejects_invalid_max_cv_ratio(max_cv_ratio: float):
    with pytest.raises(ValueError, match="value must be between 0 and 1"):
        StableWindowMeasuringStopStrategy(max_cv_ratio=max_cv_ratio)


def test_measurement_stop_strategy_stable_window():
    strategy = StableWindowMeasuringStopStrategy(window_size=10, max_cv_ratio=0.90, warmup_samples=10, max_samples=100)

    for i in range(9):
        assert not strategy.should_stop([new_event(1, 100e6, measurement_id=i)])
    assert len(strategy._window) == 9
    assert not strategy.should_stop([new_event(1, 100e6, measurement_id=9)])

    for i in range(10, 19):
        assert not strategy.should_stop([new_event(1, 100e6, measurement_id=i)])

    assert strategy.should_stop([new_event(1, 100e6, measurement_id=19)])
    assert len(strategy._window) == 10
    assert strategy.should_stop([new_event(1, 100e6, measurement_id=20)])


def test_measurement_stop_strategy_stable_window_unstable():
    strategy = StableWindowMeasuringStopStrategy(window_size=10, max_cv_ratio=0.90, warmup_samples=10, max_samples=100)

    assert not strategy.should_stop([new_event(1, 300e6, measurement_id=0)])

    for i in range(1, 10):
        assert not strategy.should_stop([new_event(1, 100e6, measurement_id=i)])

    for i in range(10, 19):
        assert not strategy.should_stop([new_event(1, 100e6, measurement_id=i)])

    assert strategy.should_stop([new_event(1, 100e6, measurement_id=19)])


def test_measurement_stop_strategy_stable_window_unstable_when_not_enough_data():
    strategy = StableWindowMeasuringStopStrategy()

    for i in range(9):
        assert not strategy.should_stop([new_event(1, 100e6, measurement_id=i)])


def test_measurement_stop_strategy_stable_window_rejects_max_samples_below_window_size():
    with pytest.raises(
        ValueError,
        match="max_samples must be greater than or equal to window_size",
    ):
        StableWindowMeasuringStopStrategy(max_samples=9)


def test_measurement_stop_strategy_stable_window_rejects_default_max_samples_below_larger_window():
    with pytest.raises(
        ValueError,
        match="max_samples must be greater than or equal to window_size",
    ):
        StableWindowMeasuringStopStrategy(window_size=101)


def test_measurement_stop_strategy_stable_window_unstable_when_data_exceeds_max_cv_ratio():
    strategy = StableWindowMeasuringStopStrategy(window_size=10, max_cv_ratio=0.05, warmup_samples=10)

    for i in range(10):
        assert not strategy.should_stop([new_event(1, 1, measurement_id=i)])

    for i in range(10, 19):
        assert not strategy.should_stop([new_event(1, 1, measurement_id=i)])

    assert not strategy.should_stop([new_event(1, 5, measurement_id=19)])


def test_measurement_stop_strategy_stable_window_raises_when_max_samples_exhausted():
    strategy = StableWindowMeasuringStopStrategy(window_size=2, max_cv_ratio=0.01, warmup_samples=10, max_samples=4)

    for i in range(13):
        assert not strategy.should_stop([new_event(1, 1 if i % 2 == 0 else 3, measurement_id=i)])

    with pytest.raises(RuntimeError, match=r"Unable to collect stable results\."):
        strategy.should_stop([new_event(1, 3, measurement_id=13)])


def test_measurement_stop_strategy_stable_window_counts_result_events_as_samples():
    strategy = StableWindowMeasuringStopStrategy(window_size=2, max_cv_ratio=0.01, warmup_samples=10, max_samples=4)

    assert not strategy.should_stop([new_event(1, 1 if i % 2 == 0 else 3, measurement_id=i) for i in range(10)])
    assert not strategy.should_stop([new_event(1, 1 if i % 2 == 0 else 3, measurement_id=i) for i in range(10, 13)])
    with pytest.raises(RuntimeError, match=r"Unable to collect stable results\."):
        strategy.should_stop([new_event(1, 3, measurement_id=13)])


def test_measurement_stop_strategy_stable_window_stops_at_threshold_boundary():
    strategy = StableWindowMeasuringStopStrategy(window_size=2, max_cv_ratio=0.50, warmup_samples=10, max_samples=10)

    for i in range(10):
        assert not strategy.should_stop([new_event(1, i, measurement_id=i)])

    assert not strategy.should_stop([new_event(1, 1, measurement_id=10)])
    assert strategy.should_stop([new_event(1, 3, measurement_id=11)])


def test_measurement_stop_strategy_stable_window_does_not_stop_above_threshold():
    strategy = StableWindowMeasuringStopStrategy(window_size=2, max_cv_ratio=0.50, warmup_samples=10, max_samples=10)

    for i in range(10):
        assert not strategy.should_stop([new_event(1, i, measurement_id=i)])

    assert not strategy.should_stop([new_event(1, 1, measurement_id=10)])
    assert not strategy.should_stop([new_event(1, 3.1, measurement_id=11)])


def test_measurement_stop_strategy_stable_window_get_events_returns_last_window():
    strategy = StableWindowMeasuringStopStrategy(window_size=3, max_samples=10)
    events = [new_event(1, 100e6, measurement_id=i) for i in range(5)]

    assert strategy.get_events(events) == events[-3:]


@pytest.mark.parametrize(
    "window_size,max_cv_ratio",
    [
        (10, 0.05),
        (100, 0.01),
        (1000, 0.001),
    ],
)
def test_measurement_stop_strategy_stable_window_stability(window_size: int, max_cv_ratio: float):
    strategy = StableWindowMeasuringStopStrategy(
        window_size=window_size,
        max_cv_ratio=max_cv_ratio,
        warmup_samples=10,
        max_samples=2 * window_size,
    )

    for i in range(10):
        assert not strategy.should_stop([new_event(1, 300e6, measurement_id=i)])

    for i in range(10, window_size + 9):
        assert not strategy.should_stop([new_event(1, 100e6, measurement_id=i)])

    assert strategy.should_stop([new_event(1, 100e6, measurement_id=window_size + 9)])


def test_profile_toy_model():
    profile_config = ProfilingConfig(
        batch_sizes=[2**n for n in range(1, 5)],
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=1, warmup_samples=1),
    )

    model = Module(ToyTorchModel())
    dataset = model.samples()

    result = profile(model, dataset, profile_config)
    assert result.status == ProfilingStatus.Status.SUCCESS
    assert len(result.results.entries) > 0


def test_profile_toy_model_no_batching():
    profile_config = ProfilingConfig(
        batch_sizes=[2**n for n in range(1, 5)],
        batching=False,
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=1, warmup_samples=1),
    )

    model = Module(ToyTorchModel())
    dataset = model.samples()

    result = profile(model, dataset, profile_config)
    assert result.status == ProfilingStatus.Status.SUCCESS
    assert len(result.results.entries) > 0


def test_profiling_measurement_uses_rank_zero_stop_decision(mocker):
    event = new_event(1, 100e6)
    execution_order = []
    profile_config = ProfilingConfig(
        batch_sizes=[1],
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=10, warmup_samples=1),
    )
    barrier = mocker.patch(
        "aitune.torch.task.profiling.profiling.coordinator.barrier",
        side_effect=lambda: execution_order.append("barrier"),
    )

    def measure(*_args, **_kwargs):
        execution_order.append("measurement")
        return [event]

    measurement = mocker.patch.object(
        profile_config.measuring_strategy,
        "do_measurement",
        side_effect=measure,
    )
    decide = mocker.patch("aitune.torch.task.profiling.profiling.coordinator.decide_by_rank0", return_value=True)

    results = _run_profiling_batch_size(1, lambda: None, ((), {}), profile_config, "model", "backend")

    assert results == [event]
    assert execution_order == ["barrier", "measurement"]
    barrier.assert_called_once_with()
    measurement.assert_called_once()
    decide.assert_called_once_with(False)


@pytest.mark.parametrize("batching", [True, False])
def test_profile_backend(mocker, batching: bool, tmp_path):
    class ModelWithCache(ToyTorchModel):
        def forward(self, x, cache=None):
            return super().forward(x)

    model = ModelWithCache()
    graph_spec = model.graph_spec(batch_sizes=[1])

    class MockBackend(TorchEagerBackend):
        _build_mode = TorchEagerBackend._build_mode
        _execution_modes = TorchEagerBackend._execution_modes

        def __init__(self, model):
            self.model = model

        def infer(self, x, cache=None):
            """The following function imitates adding something to cache each time it is called.

            If the profile is idempotent, the cache argument should always be empty
            i.e. any changes should be discarded.
            """
            assert len(cache) == 0, "Cache should be empty"
            cache.append("not important, should be discarded")
            return self.model(x)

        def describe(self):
            return "mock_backend"

    backend = MockBackend(model)
    profile_config = ProfilingConfig(
        batch_sizes=[1, 2],
        batching=batching,
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=1, warmup_samples=1),
    )

    samples = make_sample_store([((model.inputs(batch_sizes=[1])[0],), {"cache": []})], tmp_path)
    make_batch = mocker.spy(graph_spec, "make_batch")
    result = profile_backend(backend, "test_model", graph_spec, samples, profile_config)

    assert result.status == ProfilingStatus.Status.SUCCESS

    # Verify both calls produced results
    assert len(result.results.entries) > 0
    if batching:
        assert [call.args[2] for call in make_batch.call_args_list] == [1, 2]
    else:
        make_batch.assert_not_called()
    assert samples[0][1]["cache"] == []


def test_profile_backend_excludes_sample_store_load_from_measurements(mocker, tmp_path):
    model = ToyTorchModel()
    graph_spec = model.graph_spec(batch_sizes=[1])
    samples = model.sample_store(tmp_path, batch_sizes=[1])
    call_order = []
    original_load_sample = samples._load_sample

    def load_sample(index):
        call_order.append("load")
        return original_load_sample(index)

    mocker.patch.object(samples, "_load_sample", side_effect=load_sample)
    mocker.patch(
        "aitune.torch.task.profiling.measuring_strategy.time.monotonic_ns",
        side_effect=[100, 200, 300, 400],
    )

    class MockBackend(TorchEagerBackend):
        _build_mode = TorchEagerBackend._build_mode
        _execution_modes = TorchEagerBackend._execution_modes

        def infer(self, x):
            call_order.append("infer")
            return model(x)

        def describe(self):
            return "mock_backend"

    profile_config = ProfilingConfig(
        batch_sizes=[1],
        batching=False,
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=1, warmup_samples=1),
    )

    result = profile_backend(MockBackend(), "test_model", graph_spec, samples, profile_config)

    assert result.status == ProfilingStatus.Status.SUCCESS
    assert call_order == ["load", "infer", "infer"]
    assert [entry.execution_time for entry in result.results.entries] == [100, 100]


@pytest.mark.parametrize(("recorded_batch_size", "expected_batch_size"), [(32, 32), (None, 1)])
def test_profile_backend_uses_recorded_batch_size_when_batching_disabled(
    tmp_path, recorded_batch_size: int | None, expected_batch_size: int
):
    model = ToyTorchModel()
    sample_tensor = model.inputs(batch_sizes=[32])[0]
    graph_spec = model.graph_spec(batch_sizes=[32])
    graph_spec.input_spec._recorded_batch_size = recorded_batch_size
    samples = make_sample_store([((sample_tensor,), {})], tmp_path)

    class MockBackend(TorchEagerBackend):
        _build_mode = TorchEagerBackend._build_mode
        _execution_modes = TorchEagerBackend._execution_modes

        def infer(self, x):
            assert x.shape[0] == 32
            return model(x)

        def describe(self):
            return "mock_backend"

    profile_config = ProfilingConfig(
        batch_sizes=[1],
        batching=False,
        measurement_stop_strategy=NumStepsMeasuringStopStrategy(num_steps=1, warmup_samples=1),
    )

    result = profile_backend(MockBackend(), "test_model", graph_spec, samples, profile_config)

    assert result.status == ProfilingStatus.Status.SUCCESS
    assert result.results is not None
    assert [entry.batch_size for entry in result.results.entries] == [expected_batch_size, expected_batch_size]
