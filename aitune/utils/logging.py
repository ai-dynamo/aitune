# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: A005
"""Logging configuration for the AITune package."""

import contextlib
import logging
import os
import sys
import traceback
import warnings
from collections.abc import Callable, Generator, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TextIO

from aitune.global_context import LIBRARY_LOGGING_KEY, global_context
from aitune.utils.env_vars import CONSOLE_OUTPUT_ENABLE


def write_exception_log(cache_dir: Path, exception: BaseException) -> Path:
    """Write an exception traceback to a cache directory."""
    error_log = cache_dir / "error.log"
    cache_dir.mkdir(parents=True, exist_ok=True)
    formatted_traceback = "".join(traceback.format_exception(exception))
    error_log.write_text(formatted_traceback, encoding="utf-8")
    return error_log


def setup_logging(
    level: int | str | None = None,
    format_string: str = "%(asctime)s - %(name)s - %(filename)s:%(lineno)d - %(levelname)s - %(message)s",
    log_file: str | Path | None = None,
    capture_warnings: bool = True,
):
    """Configure logging for the AITune package.

    This function sets up the root logger with appropriate handlers and formatting.
    Call this at the start of your application to ensure all logs are displayed.

    Example usage:
    from aitune import setup_logging, set_module_level
    import logging

    # Configure with a log file and custom format
    setup_logging(
        level=logging.DEBUG,
        format_string="%(asctime)s - %(name)s - %(filename)s:%(lineno)d - %(levelname)s - %(message)s",
        log_file="aitune.log",
    )

    # Set specific modules to different levels
    set_module_level("aitune.torch.backend.tensorrt", logging.DEBUG)  # Verbose TensorRT logs


    Args:
        level: Logging level (default: None, uses current root logger level)
        format_string: Format for log messages
        log_file: Optional file path to write logs to
        capture_warnings: If True, warnings will be captured and displayed
    """
    from aitune.torch.distributed import distributed_context

    context = distributed_context()
    if context.is_multi_process:
        format_string = f"[rank={context.rank},local_rank={context.local_rank}] {format_string}"

    # Configure root logger
    root_logger = logging.getLogger()
    log_file = Path(log_file) if log_file else None

    # Set level if provided
    if level is not None:
        if isinstance(level, str):
            level = getattr(logging, level.upper())
        root_logger.setLevel(level)

    root_level = root_logger.level

    # Create formatter
    formatter = logging.Formatter(format_string)

    # Capture warnings for all loggers
    if capture_warnings:
        logging.captureWarnings(True)
        # Configure the warning logger to use the same level as root
        warning_logger = logging.getLogger("py.warnings")
        warning_logger.setLevel(root_level)

    # Clear existing handlers to avoid duplicate logs
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)

    # Add console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)
    root_logger.addHandler(console_handler)

    # Add file handler if specified
    if log_file:
        # Create directory if it doesn't exist
        log_dir = log_file.parent
        if log_dir and not log_dir.exists():
            log_dir.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(str(log_file))
        file_handler.setFormatter(formatter)
        root_logger.addHandler(file_handler)

    # Log confirmation
    logging.info("Logging configured - level: %s", logging.getLevelName(root_level))
    if log_file:
        logging.info("Logs are being written to: %s", os.path.abspath(log_file))


def set_module_level(module_name: str, level: int | str):
    """Set logging level for a specific module.

    Args:
        module_name: Name of the module (e.g., 'aitune.torch.backend')
        level: Logging level (e.g., 'DEBUG', 'INFO', 'WARNING')
    """
    # Convert string level to numeric value if needed
    if isinstance(level, str):
        level = getattr(logging, level.upper())

    logger = logging.getLogger(module_name)
    logger.setLevel(level)
    logging.info("Set logging level for %s to %s", module_name, logging.getLevelName(level))


@contextmanager
def libraries_logging(disabled: bool, exceptions: list[str] | None = None):
    """Suppress logging for all packages except the specified ones.

    Args:
        disabled: If False, libraries logs will be suppressed.
        exceptions: List of package names to exclude from suppression
    """
    if not disabled:
        yield
        return

    if exceptions is None:
        exceptions = ["aitune"]

    original_levels = {}

    # Get all existing loggers
    all_loggers = list(logging.root.manager.loggerDict.keys())

    level = logging.CRITICAL + 1
    root_level = logging.root.level

    try:
        global_context.set(LIBRARY_LOGGING_KEY, level)
        for logger_name in all_loggers:
            # Skip the specified package
            if any(logger_name.startswith(exception) for exception in exceptions):
                continue

            logger = logging.getLogger(logger_name)
            original_levels[logger_name] = logger.level
            logger.setLevel(level)

        with warnings.catch_warnings():
            # WARNING: colored is not installed, color will not be used
            warnings.filterwarnings("ignore", message=".*'colored' module is not installed.*")
            yield
    finally:
        # Restore original levels
        for logger_name, original_level in original_levels.items():
            logging.getLogger(logger_name).setLevel(original_level)

        global_context.set(LIBRARY_LOGGING_KEY, root_level)


def log(msg: str, *args, sink: Callable = logging.info, depth: int = 0):
    """Log a message with indentation.

    Args:
        depth: Number of levels to indent
        *args: Arguments to pass to the sink function
        msg: Message to log
        sink: Function to use for logging
    """
    sink("  " * depth + msg, *args)


def log_exception_details(
    logger: logging.Logger,
    exception: Exception,
    message: str,
    level: int = logging.ERROR,
    reraise: bool = False,
    reraise_as: Exception | None = None,
):
    """Log detailed exception information in a standardized format.

    This function provides consistent and comprehensive exception logging
    across the AITune codebase, including exception type, message, and
    full traceback information.

    Args:
        logger: Logger instance to use for logging
        exception: The exception that was caught
        message: Custom error message describing the context
        level: Logging level to use (default: ERROR)
        reraise: Whether to re-raise the exception after logging (default: False)
        reraise_as: Optional exception to raise instead of the original (default: None)

    Raises:
        Exception: Re-raises the original exception or the specified reraise_as exception

    Example:
        try:
            # Some operation that might fail
            risky_operation()
        except Exception as e:
            log_exception_details(
                logger=logger,
                exception=e,
                message="Failed to perform risky operation",
                reraise_as=RuntimeError(f"Operation failed: {e}")
            )
    """
    if logger.isEnabledFor(level):
        logger.log(level, "❌ %s", message)
        logger.log(level, "🔍 Exception type: %s", type(exception).__name__)
        logger.log(level, "💬 Exception details: %s", exception)
        logger.log(level, "📋 Full traceback:\n%s", "".join(traceback.format_exception(exception)))

    # Re-raise if requested
    if reraise:
        if reraise_as is not None:
            raise reraise_as from exception
        raise exception


def log_to_file(log_file: str | Path | None, message: str, exception: Exception | None = None) -> None:
    """Append a message and optional exception details to a log file."""
    if log_file is None:
        return

    log_file = Path(log_file)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("a", encoding="utf-8") as f:
        f.write(f"\n{message}\n")
        if exception is None:
            return
        f.write(f"Exception type: {type(exception).__name__}\n")
        f.write(f"Exception details: {exception}\n")
        f.write(f"Full traceback:\n{''.join(traceback.format_exception(exception))}")


def _redirect_low_level_output(target_fd):
    """Redirect low-level file descriptors to target and return cleanup info."""
    save_fds = [os.dup(1), os.dup(2)]
    os.dup2(target_fd, 1)
    os.dup2(target_fd, 2)
    return save_fds


def _restore_low_level_output(save_fds):
    """Restore low-level file descriptors."""
    if save_fds:
        os.dup2(save_fds[0], 1)
        os.dup2(save_fds[1], 2)
        for fd in save_fds:
            os.close(fd)


def _console_stream(stream: TextIO, saved_fds: list[int], stack: contextlib.ExitStack) -> TextIO:
    """Keep warnings visible while native writes to stdout and stderr go to the build log.

    Args:
        stream: Console stream used by the original handler.
        saved_fds: Original stdout and stderr descriptors saved before redirection.
        stack: Capture scope that closes temporary console streams.

    Returns:
        The original Python stream or a stream backed by its saved descriptor.
    """
    try:
        fd = stream.fileno()
    except (AttributeError, OSError):
        return stream
    if fd not in (1, 2):
        return stream
    # The descriptor belongs to the outer capture and is needed to restore stdout/stderr.
    return stack.enter_context(open(saved_fds[fd - 1], "w", encoding=stream.encoding, closefd=False))


def _redirect_logging_handlers(target: TextIO, saved_fds: list[int], stack: contextlib.ExitStack) -> None:
    """Keep backend log records in the file and optionally mirror warnings and errors.

    Args:
        target: Destination for console handlers during capture.
        saved_fds: Original stdout and stderr descriptors.
        stack: Capture scope that restores handlers even when the backend fails.
    """
    root = logging.getLogger()
    root_redirected = False
    for logger, handler in _all_logging_handlers():
        if not isinstance(handler, logging.StreamHandler):
            continue
        stream = handler.stream
        if stream is not sys.stdout and stream is not sys.stderr:
            continue
        try:
            handler.setStream(target)
        except (AttributeError, TypeError):
            continue
        stack.callback(handler.setStream, stream)
        if logger is root:
            root_redirected = True
        if CONSOLE_OUTPUT_ENABLE:
            console = logging.StreamHandler(_console_stream(stream, saved_fds, stack))
            console.setLevel(max(logging.WARNING, handler.level))
            console.setFormatter(handler.formatter)
            for record_filter in handler.filters:
                console.addFilter(record_filter)
            logger.addHandler(console)
            stack.callback(logger.removeHandler, console)

    # Applications can configure file-only logging. Keep a build log even without
    # a root console handler to redirect, without adding console output for them.
    if CONSOLE_OUTPUT_ENABLE and not root_redirected:
        capture = logging.StreamHandler(target)
        root.addHandler(capture)
        stack.callback(root.removeHandler, capture)


def _all_logging_handlers() -> Iterator[tuple[logging.Logger, logging.Handler]]:
    """Enumerate existing handlers without revisiting those added during capture.

    Yields:
        Each logger and one of its handlers.
    """
    loggers = [logging.getLogger(), *logging.root.manager.loggerDict.values()]
    for logger in loggers:
        if isinstance(logger, logging.Logger):
            for handler in list(logger.handlers):
                yield logger, handler


def _rebind_late_handlers(stream_fallbacks: list[tuple[TextIO, TextIO]]) -> None:
    """Move handlers created during capture off the temporary streams before they close.

    Args:
        stream_fallbacks: Pairs of (temporary stream, enclosing stream that replaces it)
    """
    for _, handler in _all_logging_handlers():
        if not isinstance(handler, logging.StreamHandler):
            continue
        # Compare by identity: application streams are not always hashable
        for temporary_stream, fallback_stream in stream_fallbacks:
            if handler.stream is temporary_stream:
                handler.setStream(fallback_stream)
                break


@contextmanager
def control_output(log_file: str | Path | None = None) -> Generator[None, None, None]:
    """Route backend output to a file while tuning reports progress outside this scope.

    With AITUNE_CONSOLE_OUTPUT enabled, console handlers also show warnings and errors
    with their tracebacks. Raw compiler output, including native graph dumps, stays in
    the file. Without a file, enabled output passes through and disabled output is discarded.

    Args:
        log_file: Backend log to append to, or None when no log is requested.

    Yields:
        The backend operation with temporary output routing.
    """
    if CONSOLE_OUTPUT_ENABLE and not log_file:
        yield
        return

    target = Path(log_file) if log_file else Path(os.devnull)
    if log_file:
        target.parent.mkdir(parents=True, exist_ok=True)

    with open(target, "a" if log_file else "w", encoding="utf-8", buffering=1) as output:
        sys.stdout.flush()
        sys.stderr.flush()
        saved_fds = _redirect_low_level_output(output.fileno())
        try:
            with contextlib.ExitStack() as stack:
                # Keep the streams distinct so handlers installed during a build can be
                # rebound to the correct console stream before the temporary files close.
                stderr = stack.enter_context(open(output.fileno(), "w", encoding="utf-8", buffering=1, closefd=False))
                stack.callback(_rebind_late_handlers, [(output, sys.stdout), (stderr, sys.stderr)])
                _redirect_logging_handlers(output, saved_fds, stack)
                with contextlib.redirect_stdout(output), contextlib.redirect_stderr(stderr):
                    yield
        finally:
            _restore_low_level_output(saved_fds)
