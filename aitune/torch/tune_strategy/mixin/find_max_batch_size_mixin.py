# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Find max batch size mixin for tune strategy.

Looks for best batch size for the module using Torch Eager backend.
"""

import traceback
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn as nn

from aitune.exceptions import AITuneUserInputError
from aitune.torch.backend.backend import Backend
from aitune.torch.backend.torch_eager import TorchEagerBackend
from aitune.torch.distributed import coordinator
from aitune.torch.module.graph_spec import GraphSpec
from aitune.torch.module.sample_store import SampleStore
from aitune.torch.task.find_max_batch_size import find_max_throughput_for_backend
from aitune.torch.tune_strategy.tune_strategy import TuneStrategy
from aitune.torch.utils.module import get_default_backend_for_module
from aitune.utils.logging import control_output

if TYPE_CHECKING:
    from aitune.torch.task.profiling import ProfilingResults


class FindMaxBatchSizeMixin(TuneStrategy):
    """TuneStrategy mixin that finds max batch size.

    Note:
        Find-max-batch-size is enabled by default and uses TorchEagerBackend as the neutral profiling backend.
    """

    def __init__(self, *args, **kwargs):
        """Initialize the mixin defaults."""
        super().__init__(*args, **kwargs)
        self._enable_find_max_batch_size = True
        self._find_max_batch_size_backend_class: type[Backend] = TorchEagerBackend

    def enable_find_max_batch_size(self, enable: bool = True) -> "FindMaxBatchSizeMixin":
        """Enables or disables find max batch size."""
        self._enable_find_max_batch_size = enable
        return self

    def set_find_max_batch_size_default_backend_class(
        self, default_backend_class: type[Backend]
    ) -> "FindMaxBatchSizeMixin":
        """Sets default backend class for find max batch size."""
        self._find_max_batch_size_backend_class = default_backend_class
        return self

    def find_max_batch_size(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        samples: SampleStore,
        device: torch.device,
        cache_dir: Path,
    ):
        """Find the tested batch size with the highest throughput.

        Try the configured profiling batch sizes, skipping sizes below the minimum supported by
        the inputs. The search can extend the batch range recorded during tuning. Explicit input
        bounds still take precedence during subsequent backend compilation.
        """
        if self._enable_find_max_batch_size:
            minimum, _ = graph_spec.batch_size_range() or (1, 1)
            # Discovery can extend the upper bound, but smaller inputs may violate the model's minimum.
            candidates = [batch for batch in self.profiling_config.batch_sizes if batch >= minimum]
            if not candidates:
                raise AITuneUserInputError(
                    f"No discovery candidates reach the minimum logical batch size {minimum} "
                    f"for graph {graph_spec.name!r}. Add an allowed size to profiling_config.batch_sizes "
                    "or disable maximum-batch discovery."
                )
            profiling_config = replace(self.profiling_config, batch_sizes=candidates)
            self._logger.info("🚀 Finding max batch size for %s", name)
            find_max_batch_size_cache_dir = cache_dir / "find_max_batch_size"
            build_log_file = self._log_file(find_max_batch_size_cache_dir, "build.log")
            try:
                with coordinator.raise_if_any_rank_fails("Building find-max-batch-size backend"):
                    backend = self._find_max_batch_size_backend_class()
                    try:
                        backend._assert_supported_modules(module)
                    except Exception:
                        supported_formats = ", ".join(
                            sorted(module_format.value for module_format in backend._supported_modules)
                        )
                        self._logger.warning(
                            "⚠️ Backend %s does not support this module (supported formats: %s)",
                            backend.name,
                            supported_formats,
                        )
                        backend = get_default_backend_for_module(module)
                        self._logger.warning("⚠️ Using default backend %s", backend.name)

                    with control_output(log_file=build_log_file):
                        backend.build(module, graph_spec, samples, device, find_max_batch_size_cache_dir)

                max_batch_size, max_throughput, profiling_results = find_max_throughput_for_backend(
                    backend,
                    name,
                    graph_spec,
                    samples,
                    profiling_config,
                )
            except Exception as e:
                error_log_file = self._log_file(find_max_batch_size_cache_dir, "error.log")
                formatted_traceback = "".join(traceback.format_exception(e))
                error_log_file.write_text(f"Build log file: {build_log_file}\n\nError:\n{formatted_traceback}")
                self._logger.info("⚠️ Finding max batch size for `%s` failed (log file: %s)", name, error_log_file)
                raise

            self._logger.info(
                "✅ Max batch size for %s is %d with throughput %.2f samples/s",
                name,
                max_batch_size,
                max_throughput,
            )
            graph_spec.update_max_batch_size(self._get_discovery_batch_bound(max_batch_size, profiling_results))

    def _pre_tune(
        self,
        module: nn.Module,
        name: str,
        graph_spec: GraphSpec,
        samples: SampleStore,
        device: torch.device,
        cache_dir: Path,
    ):
        """Extends tune method to find max batch size."""
        super()._pre_tune(module, name, graph_spec, samples, device, cache_dir)
        self.find_max_batch_size(module, name, graph_spec, samples, device, cache_dir)

    def _get_discovery_batch_bound(self, selected_batch_size: int, results: "ProfilingResults") -> int:
        """Use the discovery winner as the graph bound unless the strategy needs the wider sweep."""
        return selected_batch_size
