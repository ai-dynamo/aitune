# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TensorRT Profile for specifying optimization profiles."""

import logging
import math
from enum import Enum

from polygraphy.backend.trt import Profile
from pydantic import BaseModel, ConfigDict, Field

from aitune.torch.module.forward_signature import ForwardInputPath, validate_forward_input_path
from aitune.torch.utils.tensor import format_tensor_name

# Setup logger
logger = logging.getLogger(__name__)


class TensorRTProfile:
    """Class for representing a TensorRT optimization profile.

    This class provides an interface for defining optimization profiles
    for TensorRT engines with dynamic shapes.
    """

    def __init__(self):
        """Initialize a TensorRT optimization profile."""
        self._profile = Profile()

    def add_input_shape(
        self,
        path: ForwardInputPath,
        min_shape: tuple[int, ...],
        opt_shape: tuple[int, ...],
        max_shape: tuple[int, ...],
    ) -> "TensorRTProfile":
        """Add a shape binding to the profile.

        Args:
            path: Forward parameter path identifying the input tensor
            min_shape: The minimum shape the profile will support
            opt_shape: The shape for which TensorRT will tune the engine
            max_shape: The maximum shape the profile will support

        Returns:
            The profile object for chaining
        """
        validate_forward_input_path(path)
        name = format_tensor_name(path, "input")
        self._profile.add(name=name, min=min_shape, opt=opt_shape, max=max_shape)
        logger.debug(
            "Added profile for input '%s': min=%s, opt=%s, max=%s",
            name,
            min_shape,
            opt_shape,
            max_shape,
        )
        return self

    def __eq__(self, other: "TensorRTProfile") -> bool:
        """Check if two TensorRTProfiles are equal."""
        return hash(self) == hash(other)

    def __hash__(self) -> int:
        """Hash the TensorRTProfile."""
        return hash(
            tuple(
                sorted(
                    ((name, min_, opt_, max_) for name, (min_, opt_, max_) in self._profile.items()), key=lambda x: x[0]
                )
            )
        )

    @property
    def profile(self) -> Profile:
        """Get the underlying Polygraphy Profile.

        Returns:
            The Polygraphy Profile object
        """
        return self._profile

    def __str__(self) -> str:
        """Return string representation of the profile.

        Returns:
            String representation
        """
        return str(self._profile)

    def __repr__(self) -> str:
        """Return the official string representation of the profile.

        Returns:
            Official string representation
        """
        return repr(self._profile)

    def to_dict(self) -> dict:
        """Convert TensorRTProfile to dictionary."""
        return self.profile_to_dict(self._profile)

    @classmethod
    def from_dict(cls, data: dict) -> "TensorRTProfile":
        """Create TensorRTProfile from dictionary."""
        profile = cls()
        for name, (min_, opt_, max_) in data.items():
            profile._profile.add(name=name, min=tuple(min_), opt=tuple(opt_), max=tuple(max_))
        return profile

    @classmethod
    def profile_to_dict(cls, profile: Profile) -> dict:
        """Convert Polygraphy Profile to dictionary."""
        return {name: [min_, opt_, max_] for name, (min_, opt_, max_) in profile.items()}


class TensorRTBucketStrategy(Enum):
    """Strategy how bucket boundaries split a dimension range.

    Attributes:
        LINEAR: buckets of equal size.
        LOG: bucket ends grow geometrically, so small sizes get narrower buckets.
    """

    LINEAR = "linear"
    LOG = "log"


class DynamicTensorRTProfiles(BaseModel):
    """Bucket the widest recorded non-batch dimension at build time.

    Each profile uses the bucket midpoint, adjusted to an even size when possible.

    Attributes:
        strategy: How to place bucket ends.
        num_buckets: Maximum number of profiles to generate.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    strategy: TensorRTBucketStrategy
    num_buckets: int = Field(ge=1, strict=True)


def compute_bucket_boundaries(
    low: int, high: int, num_buckets: int, strategy: TensorRTBucketStrategy
) -> list[tuple[int, int]]:
    """Split the inclusive range `[low, high]` into contiguous, non-overlapping buckets.

    The first bucket starts at `low`, each next bucket starts one after the previous end, and the last
    bucket ends at `high`. Bucket `k` (1-based) ends at:

    - LINEAR: `ceil(low - 1 + k * (high - low + 1) / num_buckets)`
    - LOG: `ceil(low * (high / low) ** (k / num_buckets))`

    If the range has fewer distinct ends than `num_buckets`, the function drops the empty buckets and
    returns fewer buckets. The buckets still cover the full range.

    Args:
        low: Recorded minimum of the dimension, inclusive.
        high: Recorded maximum of the dimension, inclusive.
        num_buckets: Maximum number of buckets.
        strategy: How to place the bucket ends.

    Returns:
        List of `(min, max)` pairs, sorted by `min`.

    Raises:
        ValueError: If `num_buckets < 1`, `low > high`, `low < 0`, or `low < 1` with the LOG strategy.

    Examples:
        >>> compute_bucket_boundaries(32, 256, 3, TensorRTBucketStrategy.LOG)
        [(32, 64), (65, 128), (129, 256)]
    """
    if num_buckets < 1:
        raise ValueError(f"The number of buckets must be at least 1, got {num_buckets}.")
    if low > high:
        raise ValueError(f"The bucket range minimum {low} is greater than the maximum {high}.")
    if low < 0:
        raise ValueError(f"The bucket range minimum must not be negative, got {low}.")
    if strategy == TensorRTBucketStrategy.LOG and low < 1:
        raise ValueError(f"The LOG bucket strategy needs a range minimum of at least 1, got {low}.")

    buckets = []
    previous_end = low - 1
    for k in range(1, num_buckets + 1):
        end = _bucket_end(low, high, k, num_buckets, strategy)
        if end > previous_end:
            buckets.append((previous_end + 1, end))
            previous_end = end
    return buckets


def get_bucket_optimum(start: int, end: int, *, alignments: tuple[int, ...] = ()) -> int:
    """Choose the closest in-bucket multiple of the first available alignment.

    Ties prefer the lower multiple. With no alignments, keep the legacy even floor-midpoint rule.
    """
    midpoint = (start + end) // 2
    if alignments:
        for alignment in alignments:
            first = -(-start // alignment)
            last = end // alignment
            if first <= last:
                nearest = (start + end + alignment - 1) // (2 * alignment)
                return min(max(nearest, first), last) * alignment
        return midpoint
    if midpoint % 2:
        if midpoint > start:
            return midpoint - 1
        if midpoint < end:
            return midpoint + 1
    return midpoint


def _bucket_end(low: int, high: int, k: int, num_buckets: int, strategy: TensorRTBucketStrategy) -> int:
    if strategy == TensorRTBucketStrategy.LINEAR:
        return low - 1 + -(-k * (high - low + 1) // num_buckets)
    # ceil(low * (high / low) ** (k / n)) is the smallest integer `end` with end ** n >= low ** (n - k) * high ** k.
    # Integer math keeps exact powers such as 64 and 128 for the range [32, 256] from float error.
    target = low ** (num_buckets - k) * high**k
    end = math.ceil(low * (high / low) ** (k / num_buckets))
    while end > low and (end - 1) ** num_buckets >= target:
        end -= 1
    while end**num_buckets < target:
        end += 1
    return end
