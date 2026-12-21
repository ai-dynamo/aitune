# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""PyTorch-based TensorRT output allocator."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING

import torch
from wrapt import lazy_import

if TYPE_CHECKING:
    from aitune.torch.backend.tensorrt.tensorrt_engine_info import TensorRTEngineInfo

trt = lazy_import("tensorrt")

# Setup logger
logger = logging.getLogger(__name__)

# Element size mapping for each data type (in bytes)
DTYPE_ELEMENT_SIZE = {
    torch.float32: 4,
    torch.float16: 2,
    torch.int32: 4,
    torch.int8: 1,
    torch.bool: 1,
    torch.uint8: 1,
    torch.bfloat16: 2,
    torch.int64: 8,
}


class TorchOutputAllocator(trt.IOutputAllocator):
    """PyTorch-based output allocator for TensorRT.

    This allocator allows TensorRT to control output allocation and reshaping
    while using PyTorch tensors underneath. It provides better integration
    between TensorRT and PyTorch by letting TensorRT handle dynamic shapes
    while maintaining PyTorch tensor semantics.
    """

    def __init__(self, engine_info: TensorRTEngineInfo | None = None):
        """Initialize the PyTorch output allocator.

        Args:
            engine_info: Optional TensorRTEngineInfo object containing output dtype information
        """
        super().__init__()
        self._raw_outputs = {}
        self._output_shapes = {}
        self._engine_info = engine_info
        self._allocation_error: Exception | None = None
        logger.debug("Initialized TorchOutputAllocator")

    def reallocate_output(self, tensor_name: str, memory: int, size: int, alignment: int) -> int | None:
        """Reallocate output tensor memory.

        Called by TensorRT when it needs to allocate or reallocate memory for
        an output tensor. This method creates or resizes PyTorch tensors and
        returns the memory pointer for TensorRT to use.

        Args:
            tensor_name: Name of the output tensor
            memory: Existing memory pointer (0 if new allocation)
            size: Size in bytes needed for the tensor
            alignment: Memory alignment requirement

        Returns:
            Memory pointer to the allocated tensor data
        """
        logger.debug("Reallocating output tensor '%s': size=%s, alignment=%s", tensor_name, size, alignment)
        try:
            dtype = torch.float32
            if self._engine_info is not None:
                dtype = self._engine_info.output_dtypes.get(tensor_name, torch.float32)

            # Calculate number of elements based on size and dtype
            element_size = DTYPE_ELEMENT_SIZE[dtype]
            num_elements = size // element_size

            # Create new PyTorch tensor with proper alignment
            # For dynamic shapes, we create a 1D tensor and let TensorRT handle reshaping
            # Torch empty return contiguous tensor
            tensor = torch.empty(num_elements, dtype=dtype, device="cuda")

            # Store the tensor so it doesn't get garbage collected
            self._raw_outputs[tensor_name] = tensor

            # Get memory pointer
            ptr = tensor.data_ptr()
            logger.debug("Allocated tensor '%s' with %s elements (%s) at ptr=%s", tensor_name, num_elements, dtype, ptr)

            return ptr

        except Exception as error:
            # TensorRT expects a null pointer on failure. Keep the first cause until
            # execution returns to Python, where it is safe to raise it.
            if self._allocation_error is None:
                error.add_note(f"TensorRT output {tensor_name!r} requested {size} bytes.")
                self._allocation_error = error
            return 0

    def raise_if_failed(self) -> None:
        """Propagate a callback failure once without retaining its traceback on the allocator."""
        error = self._allocation_error
        self._allocation_error = None
        if error is not None:
            raise error

    def notify_shape(self, tensor_name: str, shape: trt.Dims) -> None:
        """Notify the allocator of the actual output shape.

        Called by TensorRT to inform the allocator of the actual shape
        of an output tensor after inference. This method only saves the
        shape information; reshaping happens when outputs are accessed.

        Args:
            tensor_name: Name of the output tensor
            shape: Actual shape of the tensor as determined by TensorRT
        """
        logger.debug("Shape notification for '%s': %s", tensor_name, shape)

        # Convert TensorRT Dims to tuple and store
        shape_tuple = tuple(shape)
        self._output_shapes[tensor_name] = shape_tuple

    @property
    def outputs(self) -> dict[str, torch.Tensor]:
        """Get the allocated output tensors with proper shapes.

        This property performs reshaping on access, using the shape information
        provided by notify_shape calls.

        Returns:
            Dictionary mapping tensor names to PyTorch tensors with correct shapes
        """
        reshaped_outputs = {}

        for tensor_name, tensor in self._raw_outputs.items():
            if tensor_name in self._output_shapes:
                shape_tuple = self._output_shapes[tensor_name]
                try:
                    # Calculate total elements in the target shape
                    total_elements = math.prod(shape_tuple)

                    # Only reshape if we have enough elements
                    if tensor.numel() >= total_elements:
                        # Create a view with the correct shape
                        reshaped_tensor = tensor[:total_elements].view(shape_tuple)
                        reshaped_outputs[tensor_name] = reshaped_tensor
                        logger.debug("Reshaped tensor %s to %s", tensor_name, shape_tuple)
                    else:
                        logger.debug("Tensor %s has insufficient elements for shape %s", tensor_name, shape_tuple)
                        reshaped_outputs[tensor_name] = tensor

                except Exception as e:
                    logger.debug("Failed to reshape tensor '%s' to %s: %s", tensor_name, shape_tuple, e)
                    reshaped_outputs[tensor_name] = tensor
            else:
                # No shape information available, return original tensor
                reshaped_outputs[tensor_name] = tensor

        return reshaped_outputs

    def clear(self) -> None:
        """Clear all allocated outputs.

        This should be called after inference to free memory.
        """
        logger.debug("Clearing output allocator")
        self._raw_outputs.clear()
        self._output_shapes.clear()
        self._allocation_error = None

    @property
    def output_shapes(self) -> dict[str, tuple[int, ...]]:
        """Get the shapes of all output tensors.

        Returns:
            Dictionary mapping tensor names to their actual shapes
        """
        return self._output_shapes
