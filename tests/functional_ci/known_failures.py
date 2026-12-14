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

# Torch-TensorRT 2.9–2.10 pops SymInt inputs in ascending index order. Each pop shifts the later indices.
# 2.11 pops in reverse order so earlier indices stay valid.
# https://github.com/pytorch/TensorRT/blob/v2.10.0/py/torch_tensorrt/dynamo/lowering/passes/remove_sym_nodes.py#L19-L32
# https://github.com/pytorch/TensorRT/blob/v2.11.0/py/torch_tensorrt/dynamo/lowering/passes/remove_sym_nodes.py#L32-L34
_SYMINT_REMOVAL_REASON = "Torch-TensorRT 2.9–2.10 removes SymInt input indices in ascending order"
TORCH_TENSORRT_SYMINT_REMOVAL_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_9_TO_2_10,
    reason=_SYMINT_REMOVAL_REASON,
    raises=pytest.RaisesExc(BackendCompilerFailed, match=r"IndexError: pop index out of range"),
    strict=True,
)
# When JIT catches the compiler error, the test sees eager fallback instead.
TORCH_TENSORRT_SYMINT_REMOVAL_FALLBACK_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_9_TO_2_10,
    reason=_SYMINT_REMOVAL_REASON,
    raises=AssertionError,
    strict=True,
)

# Torch-TensorRT 2.9–2.10 calls aot_export_joint_simple in _pretraced_backend. AOT tracing
# passes a SymInt to an operator that requires a Tensor, and AITune falls back to eager.
# RuntimeError: aten::clone() Expected a value of type 'Tensor' for argument 'self' but instead found type 'SymInt'
# https://github.com/pytorch/TensorRT/blob/v2.10.0/py/torch_tensorrt/dynamo/backend/backends.py#L136-L145
TORCH_TENSORRT_SYMINT_CLONE_FALLBACK_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_9_TO_2_10,
    reason="Torch-TensorRT 2.9–2.10 passes a SymInt to aten.clone during AOT tracing",
    raises=AssertionError,
    strict=True,
)
