# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Main tune function."""

import fcntl
import shutil
from collections.abc import Callable, Generator
from contextlib import ExitStack, contextmanager
from logging import getLogger
from pathlib import Path
from typing import Any, TypeVar

import torch

from aitune.exceptions import AITuneUserInputError
from aitune.global_context import BATCH_SIZE_KEY, MODULE_CONTEXT_KEY, global_context
from aitune.torch.checkpoint.local_torch_storage import LocalTorchStorage
from aitune.torch.checkpoint.storage import Storage
from aitune.torch.checkpoint.torch_checkpoint import TorchCheckpoint
from aitune.torch.config import AITuneMode
from aitune.torch.config import config as global_config
from aitune.torch.dataloader import DataLoaderFactory, DatasetLike, samples_generator
from aitune.torch.distributed import coordinator, distributed_cache_dir
from aitune.torch.module.tensor_spec import InfoLevel
from aitune.torch.module.wrapper_module import Module, ModuleState
from aitune.torch.module_registry import MODULE_REGISTRY
from aitune.torch.tune_data.reporting import report_tune_run
from aitune.torch.utils.cuda_utils import synchronize as cuda_synchronize
from aitune.torch.utils.memory import release_failed_tuning_memory
from aitune.utils.logging import libraries_logging, setup_logging, write_exception_log
from aitune.utils.monitoring import annotate
from aitune.utils.timer import Timer

logger = getLogger(__name__)

LOG_FORMAT = "%(asctime)s - %(levelname)s - %(message)s"
_CACHE_LOCK_FILE = ".aitune.lock"


@annotate(color="yellow")
def tune(
    func: Callable,
    dataset: DatasetLike | DataLoaderFactory | torch.Tensor,
    batch_sizes: list[int] | None = None,
    max_num_batches_per_batch_size: int | None = None,
    device: str | torch.device | None = None,
    dry_run: bool = False,
    disable_external_logging: bool = False,
    clear_cache: bool = False,
    ignore_failing_modules: bool = True,
) -> None:
    """Tune a callable which runs inference on a pipeline or a model.

    Args:
        func: The function to tune.
        dataset: The dataset to tune on. It can be DataLoaderFactory or any dataset/iterable and even torch.Tensor.
            Tensor will be treated as a single sample dataset.
        batch_sizes: The batch sizes to use for tuning. At least 2 different batch sizes are required for determining
            batch axis.
        max_num_batches_per_batch_size: The maximum number of batches to use for tuning per batch size. ``None``
            uses all batches; zero yields no batches.
        device: The device to use for tuning.
        dry_run: If True, only dry run the tuning.
        disable_external_logging: If True, libraries logging will be suppressed.
        clear_cache: If True, the cache will be cleared before tuning.
        ignore_failing_modules: If True, failing modules will be ignored and tuning will continue.

    Note:
        Max batch size is limited by specified batch_size.
        Registered modules must be untuned. A loaded checkpoint is deployed and cannot be temporarily deactivated
        to free VRAM during tuning.
    """
    with _lock_tuning_cache(), report_tune_run(AITuneMode.DECLARATIVE):
        # Setup logging
        setup_logging(format_string=LOG_FORMAT)

        with coordinator.raise_if_any_rank_fails("Checking registered modules before tuning", AITuneUserInputError):
            _reject_already_tuned_modules()

        with coordinator.raise_if_any_rank_fails("Clearing the tuning cache", AITuneUserInputError):
            if clear_cache:
                _clear_cache()

        with libraries_logging(disable_external_logging):
            # Validate batch sizes
            batch_sizes = _validate_and_normalize_batch_sizes(batch_sizes)

            module_names = list(MODULE_REGISTRY.modules)
            coordinator.verify_equal(
                (module_names, batch_sizes, max_num_batches_per_batch_size, dry_run, ignore_failing_modules),
                "AOT tuning plan",
            )

            for batch_size, args, kwargs in samples_generator(dataset, batch_sizes, max_num_batches_per_batch_size):
                with global_context:
                    global_context.set(BATCH_SIZE_KEY, batch_size)
                    with torch.no_grad():
                        func(*args, **kwargs)

            for module in MODULE_REGISTRY.modules.values():
                # Before tuning, deactivate backends in other modules
                # If any backend is activated by AITune or by the user it will affect available memory during tuning
                for other_module in MODULE_REGISTRY.modules.values():
                    if other_module != module:
                        other_module.deactivate()

                logger.info("════════════════════════════════════════════════════════════════")
                logger.info("🎯 Tuning module: `%s` (all graphs)", module.name)
                local_error: Exception | None = None
                try:
                    with global_context:
                        global_context.set(MODULE_CONTEXT_KEY, module.name)
                        module.tune(device=device, dry_run=dry_run)
                except Exception as e:
                    local_error = e
                    _log_module_tuning_exception(module, e)

                outcome = coordinator.outcome(local_error)
                if outcome.succeeded:
                    logger.info("✅ Tuning module: `%s` (all graphs) completed.", module.name)
                    continue

                release_failed_tuning_memory(local_error)
                module.enable_passthrough(force=module.state == ModuleState.TUNED)
                logger.info("⚠️ Tuning module: `%s` failed", module.name)
                if not ignore_failing_modules:
                    outcome.raise_if_failed(f"Tuning module {module.name}", local_error)

            # Activate the backends after tuning for inference
            if not dry_run:
                _activate_tuned_modules()
            coordinator.barrier()


def save(
    module: torch.nn.Module | Module | Callable[..., Any],
    path: str | Path,
    storage: Storage | None = None,
) -> None:
    """Save the tuned module to a file.

    Args:
        module: The module or pipeline to save.
        path: The path to save the module to.
        storage: The storage to use to save the module. If not provided, a local storage will be used.

    If storage is not provided, a default storage will be used.

    If you would like to save the module to a different folder, you can use the storage parameter.
    For example, if you want to save the module to the `ckpt` folder, you can do the following:

    Example:
        >>> import doctest
        >>> doctest.ELLIPSIS_MARKER = "***" # using *** instead of ... to avoid doctest failure
        >>> import aitune.torch as ait
        >>> from torch.nn import Linear
        >>> strategy = ait.FirstWinsStrategy([ait.backend.TorchEagerBackend()])
        >>> _ = strategy.enable_performance_validation(False)
        >>> model = ait.Module(Linear(10, 10), "model", strategy=strategy)
        >>> dataset = torch.randn(10, 10)
        >>> ait.tune(model, dataset, batch_sizes=[1, 2], device="cpu") # doctest: +ELLIPSIS
        ***🎯 Tuning module: `model` (all graphs)***
        >>> storage = ait.LocalTorchStorage(base_folder="ckpt")
        >>> ait.save(model, "tuned_model.ait", storage=storage)
        ***✅ Checkpoint compressed and saved to***
        >>> loaded_model = ait.load(model, "tuned_model.ait", storage=storage)
        ***

    """
    checkpoint = TorchCheckpoint(storage or LocalTorchStorage())
    checkpoint.save(module, path)


T = TypeVar("T", bound=torch.nn.Module | Module | Callable[..., Any])


def load(
    module: T,
    path: str | Path,
    storage: Storage | None = None,
    device_map: dict[str, torch.device] | None = None,
    disable_external_logging: bool = True,
) -> T | Module:
    """Load the tuned module from a file.

    Args:
        module: The module or pipeline to load the checkpoint into.
        path: The path to load the module from.
        storage: The storage to use to load the module. If not provided, a local storage will be used.
        device_map: The device map to load modules to. Overrides the device of stored in state dict.
        disable_external_logging: If True, libraries logging will be suppressed.

    If storage is not provided, a default storage will be used. Check save function for more details.
    """
    # Setup logging
    setup_logging(format_string=LOG_FORMAT)

    with libraries_logging(disable_external_logging):
        checkpoint = TorchCheckpoint(storage or LocalTorchStorage())

        # Measure loading time
        with Timer("Load checkpoint", silent=True) as timer:
            loaded = checkpoint.load(module, path=path, device_map=device_map)
            cuda_synchronize()

        logger.info("✅ Checkpoint loaded from: %s in %.2f seconds", path, timer.elapsed)

        return loaded


@contextmanager
def _lock_tuning_cache() -> Generator[None, None, None]:
    """Lock the cache from sample gathering through the final report."""
    root = global_config.cache_dir
    cache = distributed_cache_dir(root)
    # Ranks share the root to prevent a standalone run from clearing their directories.
    directories = [root, cache] if cache != root else [root]
    with ExitStack() as locks:
        with coordinator.raise_if_any_rank_fails("Locking the tuning cache", AITuneUserInputError):
            for path in directories:
                path.mkdir(parents=True, exist_ok=True)
                lock = locks.enter_context((path / _CACHE_LOCK_FILE).open("a"))
                mode = fcntl.LOCK_EX if path == cache else fcntl.LOCK_SH
                try:
                    fcntl.flock(lock, mode | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise AITuneUserInputError(
                        f"Another tuning run is using {path}. Wait for it to finish or set a different AITUNE_CACHE_DIR."
                    ) from error
                # Unlock explicitly because forked DataLoader workers can keep the lock
                # alive after the parent closes its file descriptor.
                locks.callback(fcntl.flock, lock, fcntl.LOCK_UN)
        yield


def _reject_already_tuned_modules() -> None:
    """Reject loaded or previously tuned modules before recording samples."""
    already_tuned_names = [
        name for name, module in MODULE_REGISTRY.modules.items() if module.state == ModuleState.TUNED
    ]
    if already_tuned_names:
        raise AITuneUserInputError(
            f"Cannot tune while registered modules are already tuned: {', '.join(already_tuned_names)}. "
            "Start tuning with vanilla models instead of loaded or deployed artifacts."
        )


def _validate_and_normalize_batch_sizes(batch_sizes: list[int] | None) -> list[int]:
    """Validate and normalize batch sizes for tuning."""
    if not batch_sizes:
        logger.info("No batch sizes provided, using default batch sizes [1, 2].")
        return [1, 2]

    if len(set(batch_sizes)) == 1:
        logger.warning("Only 1 batch size provided, static shapes will be assumed.")

    return batch_sizes


def _activate_tuned_modules() -> None:
    """Activate all tuned modules after tuning is complete."""
    logger.info("════════════════════════════════════════════════════════════════")
    logger.info("✅ Completed tuning all modules.")
    logger.info("🎯 Activating tuned modules for inference:")
    for module in MODULE_REGISTRY.modules.values():
        with global_context:
            global_context.set(MODULE_CONTEXT_KEY, module.name)
            module.activate()
        _describe_module(module)
    logger.info("════════════════════════════════════════════════════════════════")


def _describe_module(module: Module):
    logger.info("📦 module: %s", module.name)
    if module.state == ModuleState.TUNED:
        for metadata, backend in module.module.backends.items():
            logger.info(" ➤ graph: %s", metadata.describe(InfoLevel.MEDIUM))
            logger.info("   backend: %s", backend.describe())
    else:
        logger.info(" ➤ tuning failed: using original module")


def _clear_cache():
    """Keep the lock file so competing runs cannot lock a new inode during cleanup."""
    cache_dir = distributed_cache_dir(global_config.cache_dir)
    if cache_dir.is_symlink():
        raise AITuneUserInputError(f"Cannot clear a symlinked cache directory: {cache_dir}")
    for path in cache_dir.iterdir():
        if path.name == _CACHE_LOCK_FILE:
            continue
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            path.unlink()
    logger.info("🧹 Cleared cache directory: %s", cache_dir)


def _write_module_error_log(module: Module, exception: Exception) -> Path | None:
    """Persist a module-level tuning traceback in its rank-specific cache."""
    error_log = module.cache_dir / "error.log"
    try:
        write_exception_log(module.cache_dir, exception)
    except OSError:
        logger.warning("Failed to write module tuning error log: %s", error_log, exc_info=True)
        return None
    return error_log


def _log_module_tuning_exception(module: Module, exception: Exception) -> None:
    """Log a module-level tuning exception to the console and cache."""
    error_log = _write_module_error_log(module, exception)
    if error_log is None:
        logger.exception("Tuning module `%s` raised an exception", module.name)
    else:
        logger.exception("Tuning module `%s` raised an exception (log file: %s)", module.name, error_log)
