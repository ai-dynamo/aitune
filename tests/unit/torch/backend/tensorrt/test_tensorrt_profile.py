# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for TensorRTProfile."""

from itertools import pairwise

import pytest

from aitune.exceptions import AITuneUserInputError
from aitune.torch.backend.tensorrt.tensorrt_profile import (
    TensorRTBucketStrategy,
    TensorRTProfile,
    compute_bucket_boundaries,
    get_bucket_optimum,
)
from aitune.torch.utils.tensor import format_tensor_name


@pytest.mark.parametrize(
    ("start", "end", "expected"),
    [(1, 1, 1), (2, 3, 2), (4, 7, 4), (7, 11, 8), (8, 16, 8), (11, 22, 16), (9, 16, 16)],
)
def test_get_bucket_optimum_with_alignments(start, end, expected):
    assert get_bucket_optimum(start, end, alignments=(8, 4, 2)) == expected


@pytest.fixture
def mock_polygraphy_profile(mocker):
    """Fixture that mocks Polygraphy Profile."""
    mock_profile = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_profile.Profile")
    mock_profile_instance = mock_profile.return_value
    mock_profile_instance.add.return_value = mock_profile_instance
    return mock_profile_instance


def test_tensorrt_profile_init():
    """Test TensorRTProfile initialization."""
    profile = TensorRTProfile()
    assert profile is not None


def test_tensorrt_profile_add_input_shape(mock_polygraphy_profile):
    """Test add_input_shape method."""
    # Test data
    input_path = ("inputs", 0)
    min_shape = (1, 3, 224, 224)
    opt_shape = (4, 3, 224, 224)
    max_shape = (8, 3, 224, 224)

    # Create profile and add shape
    profile = TensorRTProfile()
    profile._profile = mock_polygraphy_profile  # Replace with mock
    result = profile.add_input_shape(input_path, min_shape, opt_shape, max_shape)

    # Verify interactions
    mock_polygraphy_profile.add.assert_called_once_with(
        name=format_tensor_name(input_path, "input"), min=min_shape, opt=opt_shape, max=max_shape
    )

    # Verify chainable API
    assert result == profile


def test_tensorrt_profile_rejects_invalid_input_path():
    with pytest.raises(AITuneUserInputError, match="Forward input path"):
        TensorRTProfile().add_input_shape(("", 0), (1,), (2,), (4,))


def test_tensorrt_profile_property():
    """Test profile property."""
    profile = TensorRTProfile()
    assert profile.profile is profile._profile


def test_tensorrt_profile_round_trip_preserves_formatted_name():
    profile = TensorRTProfile().add_input_shape(("inputs", 0), (1, 3), (2, 3), (4, 3))

    restored = TensorRTProfile.from_dict(profile.to_dict())

    assert restored == profile


def test_tensorrt_profile_str(mocker):
    """Test string representation."""
    mock_profile = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_profile.Profile")
    mock_profile_instance = mock_profile.return_value
    mock_profile_instance.__str__.return_value = "MockProfileString"

    profile = TensorRTProfile()
    assert str(profile) == "MockProfileString"


def test_tensorrt_profile_repr(mocker):
    """Test repr representation."""
    mock_profile = mocker.patch("aitune.torch.backend.tensorrt.tensorrt_profile.Profile")
    # Create a MagicMock with a custom __repr__ method
    mock_instance = mocker.MagicMock()
    # The self parameter is automatically passed when the method is called
    mock_instance.__repr__ = lambda *args: "MockProfileRepr"
    mock_profile.return_value = mock_instance

    profile = TensorRTProfile()
    assert repr(profile) == "MockProfileRepr"


def test_tensorrt_profile_multiple_inputs(mock_polygraphy_profile):
    """Test adding multiple input shapes to a profile."""
    # Create profile
    profile = TensorRTProfile()
    profile._profile = mock_polygraphy_profile  # Replace with mock

    # Add first input shape
    input1_name = "input1"
    input1_min = (1, 3, 224, 224)
    input1_opt = (4, 3, 224, 224)
    input1_max = (8, 3, 224, 224)

    # Add second input shape
    input2_name = "input2"
    input2_min = (1, 1, 112, 112)
    input2_opt = (4, 1, 112, 112)
    input2_max = (8, 1, 112, 112)

    # Add both shapes to the profile
    profile.add_input_shape(input1_name, input1_min, input1_opt, input1_max)
    profile.add_input_shape(input2_name, input2_min, input2_opt, input2_max)

    # Verify both inputs were added to the profile
    assert mock_polygraphy_profile.add.call_count == 2

    # Check first call arguments
    first_call = mock_polygraphy_profile.add.call_args_list[0]
    assert first_call[1]["name"] == format_tensor_name(input1_name, "input")
    assert first_call[1]["min"] == input1_min
    assert first_call[1]["opt"] == input1_opt
    assert first_call[1]["max"] == input1_max

    # Check second call arguments
    second_call = mock_polygraphy_profile.add.call_args_list[1]
    assert second_call[1]["name"] == format_tensor_name(input2_name, "input")
    assert second_call[1]["min"] == input2_min
    assert second_call[1]["opt"] == input2_opt
    assert second_call[1]["max"] == input2_max


LINEAR = TensorRTBucketStrategy.LINEAR
LOG = TensorRTBucketStrategy.LOG


@pytest.mark.parametrize(
    ("low", "high", "num_buckets", "strategy", "expected"),
    [
        (1, 256, 4, LINEAR, [(1, 64), (65, 128), (129, 192), (193, 256)]),
        (32, 256, 4, LINEAR, [(32, 88), (89, 144), (145, 200), (201, 256)]),
        (1, 256, 3, LOG, [(1, 7), (8, 41), (42, 256)]),
        (32, 256, 3, LOG, [(32, 64), (65, 128), (129, 256)]),
        (
            1,
            1024,
            10,
            LOG,
            [(1, 2), (3, 4), (5, 8), (9, 16), (17, 32), (33, 64), (65, 128), (129, 256), (257, 512), (513, 1024)],
        ),
        (0, 9, 2, LINEAR, [(0, 4), (5, 9)]),
    ],
)
def test_compute_bucket_boundaries(low, high, num_buckets, strategy, expected):
    assert compute_bucket_boundaries(low, high, num_buckets, strategy) == expected


@pytest.mark.parametrize("strategy", [LINEAR, LOG])
def test_compute_bucket_boundaries_single_bucket_covers_range(strategy):
    assert compute_bucket_boundaries(5, 300, 1, strategy) == [(5, 300)]


@pytest.mark.parametrize("strategy", [LINEAR, LOG])
def test_compute_bucket_boundaries_single_value_range(strategy):
    assert compute_bucket_boundaries(7, 7, 4, strategy) == [(7, 7)]


@pytest.mark.parametrize(
    ("low", "high", "num_buckets", "strategy", "expected"),
    [
        (1, 3, 8, LINEAR, [(1, 1), (2, 2), (3, 3)]),
        (1, 4, 3, LOG, [(1, 2), (3, 3), (4, 4)]),
        (2, 3, 5, LOG, [(2, 3)]),
    ],
)
def test_compute_bucket_boundaries_drops_empty_buckets(low, high, num_buckets, strategy, expected):
    assert compute_bucket_boundaries(low, high, num_buckets, strategy) == expected


@pytest.mark.parametrize("strategy", [LINEAR, LOG])
@pytest.mark.parametrize(("low", "high", "num_buckets"), [(1, 1000, 7), (3, 4096, 12), (17, 19, 2), (1, 2**20, 64)])
def test_compute_bucket_boundaries_are_contiguous(low, high, num_buckets, strategy):
    buckets = compute_bucket_boundaries(low, high, num_buckets, strategy)

    assert buckets[0][0] == low
    assert buckets[-1][1] == high
    assert len(buckets) <= num_buckets
    assert all(start <= end for start, end in buckets)
    assert all(next_start == end + 1 for (_, end), (next_start, _) in pairwise(buckets))


@pytest.mark.parametrize(
    ("low", "high", "num_buckets", "strategy"),
    [
        (1, 256, 0, LINEAR),
        (257, 256, 2, LINEAR),
        (-1, 256, 2, LINEAR),
        (0, 256, 2, LOG),
    ],
)
def test_compute_bucket_boundaries_rejects_invalid_input(low, high, num_buckets, strategy):
    with pytest.raises(ValueError):
        compute_bucket_boundaries(low, high, num_buckets, strategy)
