"""Non-blocking ingestion queue with bounded backpressure.

Wraps :class:`asyncio.Queue` so the HTTP layer can enqueue without blocking and
reject overload explicitly (HTTP 503) rather than growing memory unbounded.
"""

from __future__ import annotations

import asyncio

from src.models.schemas import UserQuery


class QueueFullError(Exception):
    """Raised when the ingestion queue is at capacity."""


class IngestionQueue:
    """Bounded async FIFO of pending queries."""

    def __init__(self, max_size: int) -> None:
        self._queue: asyncio.Queue[UserQuery] = asyncio.Queue(maxsize=max_size)

    def enqueue(self, query: UserQuery) -> None:
        """Add a query without blocking; raise if the queue is full."""
        try:
            self._queue.put_nowait(query)
        except asyncio.QueueFull as exc:
            raise QueueFullError("Ingestion queue is at capacity") from exc

    async def dequeue(self) -> UserQuery:
        """Await the next pending query."""
        return await self._queue.get()

    def task_done(self) -> None:
        """Mark the most recently dequeued item as processed."""
        self._queue.task_done()

    async def join(self) -> None:
        """Block until all enqueued items have been processed."""
        await self._queue.join()

    def qsize(self) -> int:
        """Return the approximate number of pending items."""
        return self._queue.qsize()
