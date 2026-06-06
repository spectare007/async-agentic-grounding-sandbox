"""FastAPI dependency accessors for shared application components."""

from __future__ import annotations

from fastapi import Request

from src.ingestion.queue import IngestionQueue
from src.metrics import MetricsRegistry
from src.store.task_store import TaskStore


def get_queue(request: Request) -> IngestionQueue:
    """Return the process-wide ingestion queue."""
    return request.app.state.queue


def get_store(request: Request) -> TaskStore:
    """Return the process-wide task store."""
    return request.app.state.store


def get_metrics(request: Request) -> MetricsRegistry:
    """Return the process-wide metrics registry."""
    return request.app.state.metrics
