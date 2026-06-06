"""Structured JSON logging with task correlation support."""

from __future__ import annotations

import contextvars
import json
import logging
import sys
from typing import Any

_RESERVED = set(
    logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()
) | {"message", "asctime", "taskName"}

# Correlation id bound per task by the worker. Any log emitted while processing
# inherits it automatically, so nested logs (agents, grounding) are correlated
# without threading ``extra={"task_id": ...}`` through every call.
_task_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("task_id", default=None)


def bind_task_id(task_id: str) -> contextvars.Token:
    """Bind the current task id for log correlation; returns a reset token."""
    return _task_id_var.set(task_id)


def reset_task_id(token: contextvars.Token) -> None:
    """Clear the bound task id using the token from :func:`bind_task_id`."""
    _task_id_var.reset(token)


class _TaskIdFilter(logging.Filter):
    """Inject the context-bound ``task_id`` onto records that lack an explicit one."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not hasattr(record, "task_id"):
            task_id = _task_id_var.get()
            if task_id is not None:
                record.task_id = task_id
        return True


class JsonFormatter(logging.Formatter):
    """Render log records as single-line JSON objects.

    Extra fields passed via ``logger.info(msg, extra={...})`` (for example a
    ``task_id`` correlation id) are merged into the emitted object.
    """

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and not key.startswith("_"):
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO) -> None:
    """Apply the JSON formatter to root logging without clobbering handlers.

    Idempotent and non-destructive: an existing handler (for example uvicorn's)
    keeps its place and simply gets the JSON formatter, rather than being
    replaced wholesale. uvicorn's own loggers are routed through root so access
    and error logs are emitted in the same structured format.
    """
    root = logging.getLogger()
    if not root.handlers:
        root.addHandler(logging.StreamHandler(sys.stdout))
    for handler in root.handlers:
        if not isinstance(handler.formatter, JsonFormatter):
            handler.setFormatter(JsonFormatter())
        if not any(isinstance(f, _TaskIdFilter) for f in handler.filters):
            handler.addFilter(_TaskIdFilter())
    root.setLevel(level)

    for name in ("uvicorn", "uvicorn.access", "uvicorn.error"):
        uvicorn_logger = logging.getLogger(name)
        uvicorn_logger.handlers = []
        uvicorn_logger.propagate = True
