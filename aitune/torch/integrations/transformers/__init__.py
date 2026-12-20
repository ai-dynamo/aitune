# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Register Transformers cache traversal and report devices for tuned modules.

A StaticCache update can initialize key/value tensors and Python metadata in the same call. Restoring
only tensor results would leave the caller's layer marked uninitialized or missing device and shape
information. StaticLayer and StaticSlidingWindowLayer therefore register the initialization fields
that forward-contract capture must observe in addition to tensors.

For example, a fresh layer can change from keys=None and is_initialized=False to an allocated tensor
and is_initialized=True. The compiled graph supplies the tensor; restoration assigns the recorded
initialization fields to the caller's layer. These non-tensor fields stay out of ordinary SampleMetadata
traversal so they do not become tensor inputs or ordinary graph-matching data. They are recorded values,
not dynamic updates to arbitrary Python state. Plain DynamicCache uses the same traversal pattern.

EncoderDecoderCache needs a different registration: its is_updated flags select whether cross-attention
initializes or reuses its cache, so ordinary strict metadata must see those flags as well as both nested
static caches. Registration does not select cache implementations or compile unrecorded phases.
Strict metadata separates readiness states both with ordinary graph matching and when cache_position
activates LLM phase matching. Phase matching ignores tensor metadata but retains strict non-tensor values,
so cross-attention initialization and reuse can select different graphs within the same decode phase.
"""

import torch

from aitune.torch.config import config
from aitune.torch.module.locator import Locator
from aitune.torch.module.sample_metadata import InputPhase, SampleMetadata


def _detect_generation_phase(inputs: dict[str, object]) -> InputPhase | None:
    """Identify the generation phase from the first cache position.

    Args:
        inputs: Normalized forward arguments.

    Returns:
        Prefill or decode, or None when phase matching does not apply.
    """
    if not config.enable_transformers_integration:
        return None
    position = inputs.get("cache_position")
    if not isinstance(position, torch.Tensor) or position.ndim == 0 or position.numel() == 0:
        return None
    # Legacy phase dispatch needs this scalar on the host to choose a Python graph key.
    # Adapter metadata handles dynamic cache structure separately; preserve the legacy policy here.
    first_position = position[0].item()  # pyrefly: ignore[pytorch-efficiency-lint-item-call]
    return "prefill" if first_position == 0 else "decode"


SampleMetadata.register_phase_detector(_detect_generation_phase)

try:
    from transformers import DynamicCache, EncoderDecoderCache, StaticCache, StaticLayer, StaticSlidingWindowLayer

    # Lazy initialization sets device/dtype and tensor dimensions as well as the readiness flag.
    # Capture this explicit set so the next call sees a usable layer without observing unrelated Python fields.
    # Transformers 4.x uses head_dim; 5.x uses k_head_dim/v_head_dim and later replaces max_batch_size
    # with batch_size. Traversal captures only fields present on the installed version's layer.
    _STATIC_LAYER_INITIALIZATION_FIELDS = (
        "batch_size",
        "device",
        "dtype",
        "head_dim",
        "is_initialized",
        "k_head_dim",
        "max_batch_size",
        "num_heads",
        "v_head_dim",
    )

    # enable static cache support
    Locator.register_user_type(StaticCache, only_tensors=True)
    Locator.register_user_type(
        StaticLayer,
        only_tensors=True,
        mutation_fields=_STATIC_LAYER_INITIALIZATION_FIELDS,
    )
    Locator.register_user_type(
        StaticSlidingWindowLayer,
        only_tensors=True,
        mutation_fields=_STATIC_LAYER_INITIALIZATION_FIELDS,
    )
    # Whisper's static cache wraps separate self-attention and cross-attention caches.
    # Keep the wrapper's non-tensor is_updated flags visible: they select whether
    # cross-attention initializes its cache or reuses it. Strict metadata separates these
    # states even within the same LLM phase selected by cache_position. Nested StaticCache
    # objects retain tensor-only inspection.
    # Cache selection remains the caller's responsibility.
    Locator.register_user_type(EncoderDecoderCache)
    Locator.ignore_type(DynamicCache)
except ImportError:
    pass

try:
    from transformers import DynamicCache, DynamicLayer, __version__

    from aitune.torch.integrations.transformers.dynamic_cache import register_dynamic_cache

    if __version__.split(".", 1)[0] == "5":
        from transformers import cache_utils

        register_dynamic_cache(DynamicCache, DynamicLayer, getattr(cache_utils, "DynamicSlidingWindowLayer", None))
except ImportError:
    # Transformers is optional, and older versions may not expose the dynamic layer API.
    pass

try:
    from transformers.models.voxtral_realtime.modeling_voxtral_realtime import (
        VoxtralRealtimeConv1dCacheLayer,
        VoxtralRealtimeConv1dPaddingCache,
    )

    # Voxtral Realtime passes a convolution padding cache between generation steps and updates its tensors in place.
    # The cache does not define equality, so as an opaque input it would be compared by object identity: each
    # generate() call would record a separate graph, and a deep copy of a recorded sample would never match the
    # recorded post-call inputs. Track the cache tensors instead, as for static caches.
    Locator.register_user_type(VoxtralRealtimeConv1dPaddingCache, only_tensors=True)
    Locator.register_user_type(VoxtralRealtimeConv1dCacheLayer, only_tensors=True)
except ImportError:
    # Voxtral Realtime cache support is optional and depends on the Transformers version.
    pass

try:
    from transformers.modeling_utils import ModuleUtilsMixin

    from aitune.torch.utils.device_patch import patch_device_property

    # report the execution device of tuned submodules instead of meta
    patch_device_property(ModuleUtilsMixin)
except ImportError:
    pass
