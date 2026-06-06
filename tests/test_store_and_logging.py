"""Tests for bounded store eviction and context-bound log correlation."""

from __future__ import annotations

import logging
from uuid import uuid4

from src.logging_config import _TaskIdFilter, bind_task_id, reset_task_id
from src.models.schemas import TaskResult, TaskStatus
from src.store.task_store import TaskStore


async def test_store_evicts_oldest_terminal_over_capacity() -> None:
    store = TaskStore(max_results=3)
    ids = [uuid4() for _ in range(5)]
    for task_id in ids:
        await store.upsert(TaskResult(task_id=task_id, status=TaskStatus.COMPLETED))
    # Only the 3 most recent terminal entries survive.
    assert await store.get(ids[0]) is None
    assert await store.get(ids[1]) is None
    assert await store.get(ids[-1]) is not None
    counts = await store.count_by_status()
    assert sum(counts.values()) == 3


async def test_store_never_evicts_live_tasks() -> None:
    store = TaskStore(max_results=2)
    live = [uuid4() for _ in range(3)]
    for task_id in live:
        await store.upsert(TaskResult(task_id=task_id, status=TaskStatus.PROCESSING))
    # Live (non-terminal) tasks are retained even past the soft cap.
    for task_id in live:
        assert await store.get(task_id) is not None


def test_contextvar_task_id_is_injected_then_cleared() -> None:
    log_filter = _TaskIdFilter()
    token = bind_task_id("task-abc")
    try:
        record = logging.LogRecord("n", logging.INFO, "p", 1, "msg", (), None)
        assert log_filter.filter(record)
        assert record.task_id == "task-abc"
    finally:
        reset_task_id(token)

    cleared = logging.LogRecord("n", logging.INFO, "p", 1, "msg", (), None)
    log_filter.filter(cleared)
    assert not hasattr(cleared, "task_id")


def test_explicit_task_id_is_not_overwritten() -> None:
    log_filter = _TaskIdFilter()
    token = bind_task_id("context-id")
    try:
        record = logging.LogRecord("n", logging.INFO, "p", 1, "msg", (), None)
        record.task_id = "explicit-id"
        log_filter.filter(record)
        assert record.task_id == "explicit-id"
    finally:
        reset_task_id(token)
