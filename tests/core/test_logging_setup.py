"""Rotating file logging, JSON lines and idempotent setup."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path

from yap.core.logging_setup import LOGGER_NAME, setup_logging


def teardown_function() -> None:
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)
    logger.setLevel(logging.NOTSET)
    logger.propagate = True


def test_writes_to_a_rotating_file_in_the_log_dir(tmp_path: Path) -> None:
    log = setup_logging(log_dir=tmp_path / "logs", stream=io.StringIO())

    log.info("hello %s", "world")
    for handler in log.handlers:
        handler.flush()

    assert (
        (tmp_path / "logs" / "sync.log")
        .read_text(encoding="utf-8")
        .endswith("hello world\n")
    )


def test_json_logs_emit_one_object_per_line(tmp_path: Path) -> None:
    stream = io.StringIO()
    log = setup_logging(log_dir=tmp_path, json_logs=True, stream=stream)

    log.warning("job %s failed", "fx")

    record = json.loads(stream.getvalue().strip())
    assert record["level"] == "WARNING"
    assert record["msg"] == "job fx failed"
    assert record["logger"] == LOGGER_NAME
    assert "ts" in record


def test_verbose_lowers_the_level_to_debug(tmp_path: Path) -> None:
    stream = io.StringIO()
    log = setup_logging(log_dir=tmp_path, verbose=True, stream=stream)

    log.debug("noisy")

    assert "noisy" in stream.getvalue()
    assert log.level == logging.DEBUG


def test_setup_is_idempotent(tmp_path: Path) -> None:
    first = setup_logging(log_dir=tmp_path, stream=io.StringIO())
    handler_count = len(first.handlers)

    second = setup_logging(log_dir=tmp_path, stream=io.StringIO())

    assert second is first
    assert len(second.handlers) == handler_count


def test_creates_the_log_directory(tmp_path: Path) -> None:
    target = tmp_path / "a" / "b" / "logs"

    setup_logging(log_dir=target, stream=io.StringIO())

    assert target.is_dir()


def test_a_different_log_dir_replaces_the_handlers(tmp_path: Path) -> None:
    first = setup_logging(log_dir=tmp_path / "one", stream=io.StringIO())
    handler_count = len(first.handlers)

    log = setup_logging(log_dir=tmp_path / "two", stream=io.StringIO())
    log.info("second home")
    for handler in log.handlers:
        handler.flush()

    assert len(log.handlers) == handler_count
    assert not (tmp_path / "one" / "sync.log").read_text(encoding="utf-8")
    assert "second home" in (tmp_path / "two" / "sync.log").read_text(encoding="utf-8")


def test_switching_to_json_replaces_the_formatters(tmp_path: Path) -> None:
    setup_logging(log_dir=tmp_path, stream=io.StringIO())

    stream = io.StringIO()
    log = setup_logging(log_dir=tmp_path, json_logs=True, stream=stream)
    log.info("now structured")

    assert json.loads(stream.getvalue().strip())["msg"] == "now structured"
    assert len(log.handlers) == 2


def test_setup_leaves_handlers_it_did_not_install_alone(tmp_path: Path) -> None:
    logger = logging.getLogger(LOGGER_NAME)
    foreign = logging.StreamHandler(io.StringIO())
    logger.addHandler(foreign)

    try:
        setup_logging(log_dir=tmp_path / "one", stream=io.StringIO())
        setup_logging(log_dir=tmp_path / "two", stream=io.StringIO())

        assert foreign in logger.handlers
        assert len(logger.handlers) == 3
    finally:
        logger.removeHandler(foreign)


def test_the_root_logger_is_left_untouched(tmp_path: Path) -> None:
    root = logging.getLogger()
    level, handlers = root.level, list(root.handlers)

    setup_logging(log_dir=tmp_path, verbose=True, stream=io.StringIO())

    assert root.level == level
    assert root.handlers == handlers


def test_json_logs_fold_in_the_traceback(tmp_path: Path) -> None:
    stream = io.StringIO()
    log = setup_logging(log_dir=tmp_path, json_logs=True, stream=stream)

    try:
        raise ValueError("boom")
    except ValueError:
        log.exception("job failed")

    record = json.loads(stream.getvalue().strip())
    assert "ValueError: boom" in record["exc"]
    assert record["msg"] == "job failed"


def test_json_logs_survive_values_json_cannot_serialise(tmp_path: Path) -> None:
    stream = io.StringIO()
    log = setup_logging(log_dir=tmp_path, json_logs=True, stream=stream)

    log.info("odd %s", "payload", extra={"blob": object()})

    record = json.loads(stream.getvalue().strip())
    assert record["msg"] == "odd payload"
    assert "object object" in record["extra"]["blob"]
