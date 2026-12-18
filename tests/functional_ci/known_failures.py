# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Expected failures for known compatibility issues in functional CI."""

import pytest
from packaging.version import Version
from torch._dynamo.exc import BackendCompilerFailed

from aitune.torch.task.correctness import CorrectnessDynamicShapeError, CorrectnessTensorShapeError
from tests.functional_ci.backends import TORCH_TENSORRT_VERSION

TORCH_TENSORRT_2_8_TO_2_10 = TORCH_TENSORRT_VERSION is not None and (2, 8) <= TORCH_TENSORRT_VERSION.release[:2] < (
    2,
    11,
)

# Torch-TensorRT 2.8–2.10 calls int() on the unbounded SymInt upper bound (int_oo).
# 2.11 uses None for that bound instead.
# https://github.com/pytorch/TensorRT/blob/v2.8.0/py/torch_tensorrt/dynamo/utils.py#L367-L384
# https://github.com/pytorch/TensorRT/blob/v2.10.0/py/torch_tensorrt/dynamo/utils.py#L409-L436
# https://github.com/pytorch/TensorRT/blob/v2.11.0/py/torch_tensorrt/dynamo/utils.py#L436-L440
_UNBOUNDED_RANGE_REASON = "Torch-TensorRT 2.8–2.10 converts an unbounded SymInt upper bound to int"
TORCH_TENSORRT_UNBOUNDED_RANGE_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_8_TO_2_10,
    reason=_UNBOUNDED_RANGE_REASON,
    raises=pytest.RaisesExc(
        (BackendCompilerFailed, CorrectnessDynamicShapeError),
        match=r"AttributeError: 'Infinity' object has no attribute '_mpf_'",
    ),
    strict=True,
)
# When JIT catches the compiler error, the test sees eager fallback instead.
TORCH_TENSORRT_UNBOUNDED_RANGE_FALLBACK_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_8_TO_2_10,
    reason=_UNBOUNDED_RANGE_REASON,
    raises=AssertionError,
    strict=True,
)
# The build yields no profiling rows on 2.8–2.10. The 2.9 diagnostic run
# also caught the Infinity AttributeError above before eager fallback.
TORCH_TENSORRT_UNBOUNDED_RANGE_PROFILING_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_8_TO_2_10,
    reason=_UNBOUNDED_RANGE_REASON,
    raises=pytest.RaisesExc(AssertionError, match=r"^assert \[\]"),
    strict=True,
)

# Torch-TensorRT 2.8–2.10 pops SymInt inputs in ascending index order. Each pop shifts the later indices.
# 2.11 pops in reverse order so earlier indices stay valid.
# https://github.com/pytorch/TensorRT/blob/v2.8.0/py/torch_tensorrt/dynamo/lowering/passes/remove_sym_nodes.py#L19-L32
# https://github.com/pytorch/TensorRT/blob/v2.10.0/py/torch_tensorrt/dynamo/lowering/passes/remove_sym_nodes.py#L19-L32
# https://github.com/pytorch/TensorRT/blob/v2.11.0/py/torch_tensorrt/dynamo/lowering/passes/remove_sym_nodes.py#L32-L34
_SYMINT_REMOVAL_REASON = "Torch-TensorRT 2.8–2.10 removes SymInt input indices in ascending order"
TORCH_TENSORRT_SYMINT_REMOVAL_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_8_TO_2_10,
    reason=_SYMINT_REMOVAL_REASON,
    raises=pytest.RaisesExc(BackendCompilerFailed, match=r"IndexError: pop index out of range"),
    strict=True,
)
# When JIT catches the compiler error, the test sees eager fallback instead.
TORCH_TENSORRT_SYMINT_REMOVAL_FALLBACK_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_8_TO_2_10,
    reason=_SYMINT_REMOVAL_REASON,
    raises=AssertionError,
    strict=True,
)

# Torch-TensorRT 2.8–2.10 calls aot_export_joint_simple in _pretraced_backend. AOT tracing
# passes a SymInt to an operator that requires a Tensor, and AITune falls back to eager.
# RuntimeError: aten::clone() Expected a value of type 'Tensor' for argument 'self' but instead found type 'SymInt'
# https://github.com/pytorch/TensorRT/blob/v2.8.0/py/torch_tensorrt/dynamo/backend/backends.py#L136-L145
# https://github.com/pytorch/TensorRT/blob/v2.10.0/py/torch_tensorrt/dynamo/backend/backends.py#L136-L145
TORCH_TENSORRT_SYMINT_CLONE_FALLBACK_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_2_8_TO_2_10,
    reason="Torch-TensorRT 2.8–2.10 passes a SymInt to aten.clone during AOT tracing",
    raises=AssertionError,
    strict=True,
)

# Transformers cache updates use index_copy_, which export decomposes to aten.index_put.
# Torch-TensorRT 2.8–2.11 cannot broadcast the value in its index_put converter.
# 2.8 prints the source shape as a list; 2.9–2.11 print a tuple.
# https://github.com/pytorch/TensorRT/issues/4142
_2_8_TO_2_11 = TORCH_TENSORRT_VERSION is not None and (2, 8) <= TORCH_TENSORRT_VERSION.release[:2] < (
    2,
    12,
)
_CACHE_BROADCAST_ERROR = pytest.RaisesExc(
    ValueError, match=r"^Cannot broadcast [(\[]1, 2, 1, 32[)\]] to \(1, 1, 2, 32\)(?:\n|$)"
)
_CACHE_AOT_RAISES = pytest.RaisesExc(
    check=lambda error: (
        isinstance(error, (RuntimeError, IndexError, AssertionError))
        or (_2_8_TO_2_11 and _CACHE_BROADCAST_ERROR.matches(error))
    ),
)
_CACHE_JIT_RAISES = pytest.RaisesExc(
    check=lambda error: (
        isinstance(error, (CorrectnessTensorShapeError, AssertionError))
        or (
            _2_8_TO_2_11
            and isinstance(error, BackendCompilerFailed)
            and _CACHE_BROADCAST_ERROR.matches(error.inner_exception)
        )
    ),
)

TORCH_TENSORRT_STATIC_CACHE_JIT_XFAIL = pytest.mark.xfail(
    reason="Torch-TensorRT JIT loses consecutive StaticCache updates (pytorch/TensorRT#4894) "
    "or fails index_put broadcasting in 2.8–2.11 (pytorch/TensorRT#4142)",
    raises=_CACHE_JIT_RAISES,
    strict=True,
)
TORCH_TENSORRT_STATIC_CACHE_AOT_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_VERSION is not None and TORCH_TENSORRT_VERSION < Version("2.15.0"),
    reason="Torch-TensorRT AOT fails scalar StaticCache cumulative_length execution or serialization (aitune#188) "
    "or index_put broadcasting in 2.8–2.11 (pytorch/TensorRT#4142)",
    raises=_CACHE_AOT_RAISES,
    strict=True,
)
ENCODER_DECODER_BACKEND_MARKS = {
    "torch-tensorrt-aot": pytest.mark.xfail(
        reason="Torch-TensorRT AOT fails scalar cache execution or serialization (aitune#190) "
        "or index_put broadcasting in 2.8–2.11 (pytorch/TensorRT#4142)",
        raises=_CACHE_AOT_RAISES,
        strict=True,
    ),
    "torch-tensorrt-jit": pytest.mark.xfail(
        reason="Torch-TensorRT JIT changes scalar cache output shapes or loses cache updates (aitune#190) "
        "or fails index_put broadcasting in 2.8–2.11 (pytorch/TensorRT#4142)",
        raises=_CACHE_JIT_RAISES,
        strict=True,
    ),
}

# The AOT lifecycle comparison against eager raises AssertionError after scatter_.
# https://github.com/ai-dynamo/aitune/pull/190
TORCH_TENSORRT_SCATTER_AOT_XFAIL = pytest.mark.xfail(
    TORCH_TENSORRT_VERSION is not None and TORCH_TENSORRT_VERSION.release[:2] >= (2, 9),
    reason="Torch-TensorRT 2.9 and later AOT produces incorrect outputs after scatter_ (aitune#190)",
    raises=AssertionError,
    strict=True,
)
