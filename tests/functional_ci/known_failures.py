# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expected failures for known compatibility issues in functional CI."""

import pytest
from torch._dynamo.exc import BackendCompilerFailed

from aitune.torch.task.correctness import CorrectnessDynamicShapeError
from tests.functional_ci.backends import TORCH_TENSORRT_VERSION

TORCH_TENSORRT_2_9_TO_2_10 = TORCH_TENSORRT_VERSION is not None and (2, 9) <= TORCH_TENSORRT_VERSION.release[:2] < (
    2,
    11,
)

# Torch-TensorRT 2.9–2.10 calls int() on the unbounded SymInt upper bound (int_oo).
# 2.11 uses None for that bound instead.
# https://github.com/pytorch/TensorRT/blob/v2.10.0/py/torch_tensorrt/dynamo/utils.py#L409-L436
# https://github.com/pytorch/TensorRT/blob/v2.11.0/py/torch_tensorrt/dynamo/utils.py#L436-L440
_UNBOUNDED_RANGE_REASON = "Torch-TensorRT 2.9–2.10 converts an unbounded SymInt upper bound to int"
TORCH_TENSORRT_UNBOUNDED_RANGE_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_9_TO_2_10,
    reason=_UNBOUNDED_RANGE_REASON,
    raises=pytest.RaisesExc(
        (BackendCompilerFailed, CorrectnessDynamicShapeError),
        match=r"AttributeError: 'Infinity' object has no attribute '_mpf_'",
    ),
    strict=True,
)
# When JIT catches the compiler error, the test sees eager fallback instead.
TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_9_TO_2_10,
    reason=_UNBOUNDED_RANGE_REASON,
    raises=AssertionError,
    strict=True,
)
# The build yields no profiling rows. The underlying error was confirmed only on 2.10 for these cases.
TORCH_TENSORRT_UNBOUNDED_RANGE_PROFILING_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_VERSION is not None and TORCH_TENSORRT_VERSION.release[:2] == (2, 10),
    reason=_UNBOUNDED_RANGE_REASON,
    raises=pytest.RaisesExc(AssertionError, match=r"^assert \[\]"),
    strict=True,
)
