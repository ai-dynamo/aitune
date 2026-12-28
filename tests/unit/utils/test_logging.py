# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for logging utilities."""

import logging
import os
import sys
import warnings
from contextlib import nullcontext

import pytest

import aitune.utils.logging as aitune_logging
from aitune.utils.logging import control_output, libraries_logging, log_to_file, write_exception_log


@pytest.mark.parametrize("raise_error", [False, True])
def test_libraries_logging_restores_warning_filters(raise_error):
    """Temporary suppression preserves the caller's warning policy on exit."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        expected_error = pytest.raises(RuntimeError, match="context failed") if raise_error else nullcontext()
        with expected_error:
            with libraries_logging(True):
                warnings.warn("'colored' module is not installed", UserWarning, stacklevel=1)
                if raise_error:
                    raise RuntimeError("context failed")

        with pytest.raises(UserWarning, match="caller warning"):
            warnings.warn("caller warning", UserWarning, stacklevel=1)
        with pytest.raises(UserWarning, match="'colored' module is not installed"):
            warnings.warn("'colored' module is not installed", UserWarning, stacklevel=1)


def test_libraries_logging_preserves_outer_warning_suppression():
    """Leaving a nested context keeps the outer context's suppression active."""
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("error", UserWarning)
        with libraries_logging(True):
            with libraries_logging(True):
                warnings.warn("'colored' module is not installed", UserWarning, stacklevel=1)
            warnings.warn("'colored' module is not installed", UserWarning, stacklevel=1)

        assert not captured
        with pytest.raises(UserWarning, match="caller warning"):
            warnings.warn("caller warning", UserWarning, stacklevel=1)


def test_log_to_file_appends_message_and_exception(tmp_path):
    """Log helper should append messages and exception details without truncating."""
    log_file = tmp_path / "nested" / "build.log"
    log_file.parent.mkdir()
    log_file.write_text("existing log\n", encoding="utf-8")

    try:
        raise RuntimeError("validation failed")
    except RuntimeError as e:
        log_to_file(log_file, "Backend validation failed", exception=e)

    log_text = log_file.read_text(encoding="utf-8")
    assert "existing log" in log_text
    assert "Backend validation failed" in log_text
    assert "Exception type: RuntimeError" in log_text
    assert "Exception details: validation failed" in log_text
    assert "Full traceback:" in log_text


def test_log_to_file_preserves_large_exception_payloads(tmp_path):
    """Exception logs should preserve the complete compiler payload."""
    message = "failure context\n" + "graph node\n" * 10_000 + "root cause"
    log_file = tmp_path / "build.log"

    try:
        raise RuntimeError(message)
    except RuntimeError as exception:
        log_to_file(log_file, "Backend validation failed", exception=exception)

    log_text = log_file.read_text(encoding="utf-8")
    assert message in log_text
    assert "truncated" not in log_text


def test_write_exception_log_uses_cache_directory(tmp_path):
    cache_dir = tmp_path / "module"

    try:
        raise RuntimeError("tuning failed")
    except RuntimeError as exception:
        error_log = write_exception_log(cache_dir, exception)

    assert error_log == cache_dir / "error.log"
    assert "Traceback (most recent call last)" in error_log.read_text()
    assert "RuntimeError: tuning failed" in error_log.read_text()


@pytest.mark.parametrize("enabled", [False, True], ids=["file-only", "console-diagnostics"])
def test_backend_output_keeps_graphs_in_file_and_preserves_tracebacks(tmp_path, monkeypatch, capfd, caplog, enabled):
    """Capture native graph dumps and low-level logs without losing chained exceptions.

    Args:
        tmp_path: Directory for backend logs.
        monkeypatch: Restore the logging configuration after the test.
        capfd: Capture console output including native writes.
        caplog: Enable debug records for the exporter.
        enabled: Whether to show warnings and errors during the build.
    """
    monkeypatch.setattr(aitune_logging, "CONSOLE_OUTPUT_ENABLE", enabled)
    logger = logging.getLogger("onnx_ir.passes.common.initializer_deduplication")
    caplog.set_level(logging.DEBUG, logger=logger.name)
    monkeypatch.setattr(logging.getLogger(), "handlers", [logging.StreamHandler(sys.stdout)])
    build_log = tmp_path / "build.log"
    with control_output(build_log):
        logger.debug("operator details")
        logger.info("Replaced initializer 'val_41'")
        logging.getLogger("aitune.torch.backend").info("low-level profile details")
        print("ONNX graph being constructed during exception:")
        os.write(2, b"Torch IR graph at exception: graph(%input)\n")
        logger.warning("export warning")
        try:
            try:
                raise ValueError("unsupported operator")
            except ValueError as cause:
                raise RuntimeError("export failed") from cause
        except RuntimeError:
            logger.exception("backend build failed")

    console = "".join(capfd.readouterr())
    details = build_log.read_text(encoding="utf-8")
    for text in ("operator details", "Replaced initializer", "low-level profile details", "ONNX graph", "Torch IR"):
        assert text in details
        assert text not in console
    for text in (
        "export warning",
        "backend build failed",
        "ValueError: unsupported operator",
        "RuntimeError: export failed",
    ):
        assert details.count(text) == 1
        assert console.count(text) == int(enabled)
    assert details.count("Traceback (most recent call last):") == 2
    assert console.count("Traceback (most recent call last):") == (2 if enabled else 0)


@pytest.mark.parametrize("stream_name", ["stdout", "stderr"])
@pytest.mark.parametrize("console_output_enabled", [False, True], ids=["file-only", "console-diagnostics"])
def test_control_output_preserves_late_stream_handlers(
    tmp_path, monkeypatch, capsys, console_output_enabled, stream_name
):
    """Keep handlers installed during a build usable across subsequent builds.

    Args:
        tmp_path: Directory for backend logs.
        monkeypatch: Restore the logging configuration after the test.
        capsys: Capture the enclosing Python streams.
        console_output_enabled: Whether to mirror warnings during capture.
        stream_name: Original console stream to restore.
    """
    monkeypatch.setattr(aitune_logging, "CONSOLE_OUTPUT_ENABLE", console_output_enabled)
    logger = logging.getLogger("tests.unit.utils.late_stream_handler")
    monkeypatch.setattr(logger, "propagate", False)
    handler = None
    try:
        with control_output(tmp_path / "first.log"):
            handler = logging.StreamHandler(getattr(sys, stream_name))
            logger.addHandler(handler)

        second_log = tmp_path / "second.log"
        with control_output(second_log):
            logger.warning("late handler warning")

        captured = capsys.readouterr()
        log_text = second_log.read_text(encoding="utf-8")
        assert "late handler warning" in log_text
        console = captured.out if stream_name == "stdout" else captured.err
        assert ("late handler warning" in console) == console_output_enabled
        assert handler.stream is getattr(sys, stream_name)
        output = log_text + captured.out + captured.err
        assert "--- Logging error ---" not in output
    finally:
        if handler is not None:
            logger.removeHandler(handler)


@pytest.mark.parametrize("enabled", [False, True])
def test_control_output_restores_descriptors_when_handler_cleanup_fails(tmp_path, monkeypatch, enabled):
    """A failing handler cleanup does not leave fds 1 and 2 redirected to the capture file."""

    def fail_rebind(stream_fallbacks):
        raise OSError("disk full")

    monkeypatch.setattr(aitune_logging, "CONSOLE_OUTPUT_ENABLE", enabled)
    monkeypatch.setattr(aitune_logging, "_rebind_late_handlers", fail_rebind)
    descriptors_before = [os.fstat(fd) for fd in (1, 2)]

    capture_log = tmp_path / "capture.log"
    with pytest.raises(OSError, match="disk full"), control_output(capture_log):
        captured_inodes = [os.fstat(fd).st_ino for fd in (1, 2)]

    assert captured_inodes == [capture_log.stat().st_ino] * 2

    descriptors_after = [os.fstat(fd) for fd in (1, 2)]
    assert [(s.st_dev, s.st_ino) for s in descriptors_after] == [(s.st_dev, s.st_ino) for s in descriptors_before]


@pytest.mark.parametrize("operation", ["dup", "dup2"])
def test_control_output_rolls_back_partial_descriptor_setup(tmp_path, monkeypatch, operation):
    dup = os.dup
    dup2 = os.dup2
    saved_fds = []
    descriptors = [os.fstat(fd) for fd in (1, 2)]

    def save(fd):
        if operation == "dup" and fd == 2:
            raise OSError("descriptor setup failed")
        result = dup(fd)
        saved_fds.append(result)
        return result

    def redirect(source, target):
        if target == 2:
            raise OSError("descriptor setup failed")
        return dup2(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "dup", save)
        if operation == "dup2":
            patch.setattr(os, "dup2", redirect)
        with pytest.raises(OSError, match="descriptor setup failed"), control_output(tmp_path / "capture.log"):
            pytest.fail("Capture must not start after descriptor setup fails")

    assert [os.fstat(fd) for fd in (1, 2)] == descriptors
    assert saved_fds
    for fd in saved_fds:
        with pytest.raises(OSError):
            os.fstat(fd)
