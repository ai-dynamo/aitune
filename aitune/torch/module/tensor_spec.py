# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Contains TensorSpec which represents metadata of a tensor."""

import math
from dataclasses import asdict, dataclass
from enum import Enum, auto
from typing import Any

import torch


class InfoLevel(Enum):
    """Enum representing different levels of information detail."""

    SHORT = auto()
    MEDIUM = auto()
    FULL = auto()


@dataclass(slots=True)
class TensorSpec:
    """TensorSpec is used to describe tensor metadata.

    Attributes:
        name - original graph tensor name, independent of its Python access path
        shape (list[Union[str, int]]) - shape of the tensor, int is a real dimension, str is a symbolic dimension
        min_shape (list[int]) - minimum dimensions seen so far
        max_shape (list[int]) - maximum dimensions seen so far
        dtype (torch.dtype) - dtype of the tensor
        _bs_multipliers (list[float]) - batch size multipliers for each axis
    """

    shape: list[str | int]
    min_shape: list[int]
    max_shape: list[int]
    dtype: torch.dtype | None
    _bs_multipliers: list[float]
    name: str | None = None

    def __setstate__(self, state: tuple[None, dict[str, Any]]) -> None:
        """Restore metadata from checkpoints written before tensor names were stored."""
        for name, value in ({"name": None} | state[1]).items():
            setattr(self, name, value)

    @staticmethod
    def from_tensor(tensor: torch.Tensor, batch_size: int | float, *, non_batch_axis: int | None = None):
        """Record tensor shape and dtype, with candidate batch-axis multipliers.

        Initialize minimum and maximum shapes from this tensor. For a known batch size, record each
        axis size divided by the batch size; later observations determine which axes track it.
        Keep an adapter-declared non-batch axis excluded even if its size happens to scale with batch.

        Args:
            tensor: Tensor whose shape and dtype are recorded; no tensor contents are copied.
            batch_size: Application batch size, or float("nan") when unknown.
            non_batch_axis: Axis excluded from batch inference, or None. Negative indices count
                from the end of the tensor shape.

        Returns:
            A tensor specification with the observed shape as its initial minimum and maximum, its dtype, and
            candidate batch-axis multipliers.
        """
        shape = list(tensor.shape)
        if math.isnan(batch_size):
            _bs_multipliers = [float("nan")] * len(shape)
        else:
            _bs_multipliers = [size / batch_size for size in shape]
        if non_batch_axis is not None:
            _bs_multipliers[non_batch_axis] = float("nan")

        return TensorSpec(
            shape=shape,
            min_shape=shape.copy(),
            max_shape=shape.copy(),
            dtype=tensor.dtype,
            _bs_multipliers=_bs_multipliers,
        )

    def __repr__(self) -> str:
        """Get representation of TensorSpec."""
        return self.describe(InfoLevel.MEDIUM)

    def __str__(self) -> str:
        """Get string representation of TensorSpec."""
        return self.describe(InfoLevel.SHORT)

    def __eq__(self, other: object) -> bool:
        """Check if two TensorSpec are equal.

        Tensors of the same rank are considered equal.
        Particular dimensions sizes can be different as there can be dynamic dimensions.
        """
        if not isinstance(other, TensorSpec):
            return False
        return len(self.shape) == len(other.shape)

    def __hash__(self) -> int:
        """Hash of TensorSpec.

        Tensors of the same rank are considered equal.
        Particular dimensions sizes can be different as there can be dynamic dimensions.
        """
        return hash(len(self.shape))

    def describe(self, info_level: InfoLevel = InfoLevel.FULL) -> str:
        """Get information describing TensorSpec."""
        shapes = ", ".join(str(dim) for dim in self.shape)
        description = f"shape=[{shapes}]"
        if info_level == InfoLevel.SHORT:
            return description
        if info_level == InfoLevel.MEDIUM:
            return f"{description} dtype={self.dtype}"
        if info_level == InfoLevel.FULL:
            min_shape = ", ".join(str(dim) for dim in self.min_shape)
            max_shape = ", ".join(str(dim) for dim in self.max_shape)
            return f"{description} min_shape=[{min_shape}] max_shape=[{max_shape}] dtype={self.dtype}"  # type: ignore[bad-return-type]

    def update_shapes_seen(self, other: "TensorSpec"):
        """Update shapes seen from other TensorSpec.

        Tensor have to have same rank in order to update self.

        The algorithm for detecting batch dimension is the following: given two different batch sizes, if batch size
        multiplier is the same for same axis in both tensors and is an integer, then it is a batch dimension otherwise
        it is a dynamic dimension.

        The reason for using multipliers is that some models stack input tensor vertically and the resulting input has
        double of the batch size i.e. local batch size is 2x the global batch size.

        Example of the algorithm - let's assume we observed tensor[1, 2, 3, 4] given bs=1. We calculated multipliers
        to be [1, 2, 3, 4]. Now if we see tensor[2, 8, 6, 4] with bs=2, we calculate multipliers to be
        [1, 4, 3, 2]. We can make some conclusions:
        - 0th axis is batch axis, multiplier is 1
        - 1st axis is dynamic axis, multiplier is 2 and 4 - this could be for example length in LLMs
        - 2nd axis is batch axis, multiplier is 3 - the input tensor is v-stacked thus multiplier is 3
        - 3rd axis is static axis - never changes w.r.t. batch size

        This algorithm is not foolproof and can fail in some cases e.g. sequence length in LLMs is equal to batch size
        which is unlikely to happen in practice. However to mitigate this risk, there is additional check for batch axis
        multiplier which has to be an integer.
        """
        if len(self.shape) != len(other.shape):
            raise ValueError("Tensors must have the same rank")
        for i in range(len(self.shape)):
            if self.shape[i] != other.shape[i]:
                self.min_shape[i] = min(self.min_shape[i], other.min_shape[i])
                self.max_shape[i] = max(self.max_shape[i], other.max_shape[i])
                if self._bs_multipliers[i] == other._bs_multipliers[i] and TensorSpec.is_int(self._bs_multipliers[i]):
                    self.shape[i] = f"batch{i}"
                else:
                    self._bs_multipliers[i] = float("nan")
                    self.shape[i] = f"dim{i}"

    def to_dict(self) -> dict[str, Any]:
        """Convert TensorSpec to a serializable dictionary."""
        return {"type": self.__class__.__name__} | asdict(self)

    def get_batch_axis_multipliers(self) -> dict[int, int]:
        """Return mapping for batch axis and its multiplier."""
        result = {}
        for i, shape in enumerate(self.shape):
            if isinstance(shape, str) and shape.startswith("batch"):
                result[i] = int(self._bs_multipliers[i])
        return result

    def get_max_batch_size(self) -> int:
        """Get max batch size from tensor spec."""
        max_batch_size = 1
        for axis in self.get_batch_axis_multipliers().keys():
            max_batch_size = max(max_batch_size, self.max_shape[axis])
        return max_batch_size

    def get_min_batch_size(self) -> int | None:
        """Get min batch size from tensor spec."""
        min_batch_size = float("inf")
        for axis in self.get_batch_axis_multipliers().keys():
            min_batch_size = min(min_batch_size, self.min_shape[axis])
        if min_batch_size == float("inf"):
            return None
        return int(min_batch_size)

    def has_batch_axis(self) -> bool:
        """Check if tensor has batch axis."""
        return any(isinstance(dim, str) and dim.startswith("batch") for dim in self.shape)

    def has_dynamic_axis(self) -> bool:
        """Check if tensor has dynamic axis."""
        return any(isinstance(dim, str) and dim.startswith("dim") for dim in self.shape)

    def matches(self, other: "TensorSpec") -> bool:
        """Check if tensor spec matches other tensor spec.

        Tensor spec matches other if ranks are same and each ordinal dimension is the same.

        Example:
            tensor[1, 2] matches tensor[1, 2]
            tensor[1, 2] matches tensor[1, "dim1"]
            tensor[1, 2] matches tensor[1, "batch1"]
            tensor[1, 2] does not match tensor[1, 3]
            tensor[1, 2] does not match tensor[1, 2, 3]
        """
        if len(self.shape) != len(other.shape):
            return False
        for i in range(len(self.shape)):
            if isinstance(self.shape[i], int) and isinstance(other.shape[i], int) and self.shape[i] != other.shape[i]:
                return False
        return True

    @staticmethod
    def from_dict(data: dict[str, Any]) -> "TensorSpec":
        """Create TensorSpec from dictionary."""
        if data.get("type") != TensorSpec.__name__:
            raise ValueError(f"Invalid dictionary format for {TensorSpec.__name__}")
        del data["type"]
        return TensorSpec(**data)

    @staticmethod
    def is_int(value: float) -> bool:
        """Check if value is an integer by checking value not the type."""
        return not math.isnan(value) and int(value) == value
