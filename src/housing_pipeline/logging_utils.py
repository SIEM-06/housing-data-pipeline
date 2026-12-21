"""Structured logging: one JSON object per line on stderr, or a readable console view."""

from __future__ import annotations

import logging
import os
import sys

import structlog


class _StderrLogger:
    """Write each rendered line to whatever ``sys.stderr`` is *now*.

    structlog's own PrintLogger keeps the stream it was created with, which breaks
    when a test runner or a parent process swaps stderr after configuration.
    """

    def msg(self, message: str) -> None:
        print(message, file=sys.stderr, flush=True)

    log = debug = info = warn = warning = error = critical = exception = fatal = msg


def configure_logging(*, json_logs: bool | None = None, level: str = "INFO") -> None:
    """Configure structlog once for the whole process.

    ``json_logs=None`` picks JSON when stderr is not a terminal (CI, Docker, pipes)
    and a human-friendly renderer otherwise. ``HOUSING_LOG_FORMAT=json|console``
    overrides the choice.
    """
    env_format = os.environ.get("HOUSING_LOG_FORMAT", "").lower()
    if env_format in {"json", "console"}:
        json_logs = env_format == "json"
    if json_logs is None:
        json_logs = not sys.stderr.isatty()

    renderer: structlog.typing.Processor = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer(colors=False)
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            logging.getLevelNamesMapping().get(level.upper(), logging.INFO)
        ),
        logger_factory=lambda *_args: _StderrLogger(),
        cache_logger_on_first_use=False,
    )


def get_logger(name: str) -> structlog.typing.FilteringBoundLogger:
    """Return a logger bound to a component name."""
    return structlog.get_logger(component=name)
