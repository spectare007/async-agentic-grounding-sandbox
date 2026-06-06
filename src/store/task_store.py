"""In-memory, task-safe store of task results.

Workers run concurrently on the same event loop, so writes are serialized with
an :class:`asyncio.Lock`. Stored values are Pydantic models treated as immutable
snapshots: callers always replace a task's entry rather than mutating in place.

The store is bounded: once it exceeds ``max_results`` it evicts the oldest
*terminal* entries (completed / human / failed) first, so live tasks are never
dropped and sustained load cannot grow memory without limit.
"""

from __future__ import annotations

import asyncio
from collections import OrderedDict
from uuid import UUID

from src.config import settings
from src.models.schemas import TaskResult, TaskStatus

_TERMINAL = {TaskStatus.COMPLETED, TaskStatus.HUMAN_INTERVENTION, TaskStatus.FAILED}


class TaskStore:
    """Concurrency-safe, bounded map of ``task_id`` to its latest result."""

    def __init__(self, max_results: int | None = None) -> None:
        self._tasks: OrderedDict[UUID, TaskResult] = OrderedDict()
        self._lock = asyncio.Lock()
        self._max_results = max_results or settings.max_results

    async def upsert(self, result: TaskResult) -> None:
        """Insert or replace the result for a task, evicting if over capacity."""
        async with self._lock:
            self._tasks[result.task_id] = result
            self._tasks.move_to_end(result.task_id)
            self._evict_if_needed()

    async def get(self, task_id: UUID) -> TaskResult | None:
        """Return the current result for a task, if it exists."""
        async with self._lock:
            return self._tasks.get(task_id)

    async def delete(self, task_id: UUID) -> None:
        """Remove a task entry if present (no-op otherwise)."""
        async with self._lock:
            self._tasks.pop(task_id, None)

    async def count_by_status(self) -> dict[str, int]:
        """Return a snapshot count of tasks grouped by status value.

        O(store size) per call. Fine at ``max_results``; if the cap is raised
        substantially, switch to incremental counters maintained on each
        transition (and decremented on eviction) instead of scanning.
        """
        async with self._lock:
            counts: dict[str, int] = {}
            for result in self._tasks.values():
                counts[result.status.value] = counts.get(result.status.value, 0) + 1
            return counts

    def _evict_if_needed(self) -> None:
        """Drop oldest terminal entries until within capacity (lock held).

        Terminal entries are evicted first (in insertion order). Non-terminal
        entries (PENDING / PROCESSING) are never evicted, so an in-flight task is
        always retrievable; if every entry is non-terminal we simply exceed the
        soft cap rather than dropping live work.
        """
        if len(self._tasks) <= self._max_results:
            return
        overflow = len(self._tasks) - self._max_results
        for task_id in list(self._tasks.keys()):
            if overflow <= 0:
                break
            if self._tasks[task_id].status in _TERMINAL:
                del self._tasks[task_id]
                overflow -= 1
