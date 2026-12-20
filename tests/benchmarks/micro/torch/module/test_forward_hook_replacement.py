# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU cost of replacing the forward method and hook dictionaries around one inference call."""

import pytest
import torch

from aitune.torch import Module
from tests.benchmarks.micro.reporting import record_timings


@pytest.mark.parametrize("gc_enabled", [False, True], ids=["gc-off", "gc-on"])
@pytest.mark.parametrize("hook_pairs", [0, 1, 8], ids=["no-hooks", "one-pair", "eight-pairs"])
def test_forward_hook_replacement(hook_pairs, gc_enabled, record_property):
    """Time one complete switch to the original forward and back to the proxy.

    Args:
        hook_pairs: Number of pre-forward hooks and forward hooks on the module.
        gc_enabled: Whether cyclic garbage collection runs during timing.
        record_property: Pytest callback for timing samples and environment details.
    """
    model = torch.nn.Identity()
    calls = []
    for _ in range(hook_pairs):
        model.register_forward_pre_hook(lambda module, args: calls.append("pre"))
        model.register_forward_hook(lambda module, args, output: calls.append("post"))
    wrapped = Module(model, "forward-hook-replacement")
    wrapped.enable_passthrough()

    def replace_forward_and_hooks():
        """Run the two wrapper operations that surround backend execution."""
        wrapped._restore_original_forward()
        wrapped._proxy_forward()

    record_timings({"replace_forward_and_hooks": replace_forward_and_hooks}, gc_enabled, record_property)

    # Execute hooks only after timing and check that repeated replacement preserved them.
    assert not calls
    value = torch.ones(1, device="cpu")
    torch.testing.assert_close(wrapped(value), value)
    assert calls == ["pre"] * hook_pairs + ["post"] * hook_pairs
