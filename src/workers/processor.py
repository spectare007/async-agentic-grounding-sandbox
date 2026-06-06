"""Async worker pool that drains the ingestion queue.

Each worker is a long-lived task that pulls a query, runs the self-healing state
machine with the injected LLM client, persists the terminal result, and records
the outcome into the metrics registry. Workers are cancellation-aware so the pool
shuts down cleanly during application lifespan teardown.
"""

from __future__ import annotations

import asyncio
import logging
import time

from src.agents.llm import LLMClient
from src.ingestion.queue import IngestionQueue
from src.logging_config import bind_task_id, reset_task_id
from src.metrics import MetricsRegistry
from src.models.schemas import TaskResult, TaskStatus
from src.state.machine import process_query
from src.store.task_store import TaskStore

logger = logging.getLogger(__name__)


async def _worker(
    name: str,
    queue: IngestionQueue,
    store: TaskStore,
    llm: LLMClient,
    metrics: MetricsRegistry,
) -> None:
    logger.info("worker_started", extra={"worker": name})
    while True:
        query = await queue.dequeue()
        token = bind_task_id(str(query.task_id))
        start = time.monotonic()
        try:
            # Make the in-flight transition observable to pollers.
            await store.upsert(TaskResult(task_id=query.task_id, status=TaskStatus.PROCESSING))
            result = await process_query(query, llm=llm)
            await store.upsert(result)
            metrics.record(result, (time.monotonic() - start) * 1000)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - isolate one task's failure from the pool
            logger.exception("worker_task_failed")
            # Give the client a definitive terminal state instead of a task
            # silently stranded in PROCESSING forever.
            try:
                failed = TaskResult(task_id=query.task_id, status=TaskStatus.FAILED)
                await store.upsert(failed)
                metrics.record(failed, (time.monotonic() - start) * 1000)
            except Exception:  # noqa: BLE001 - never let store failure kill the worker
                logger.exception("failed_to_persist_failed_status")
        finally:
            reset_task_id(token)
            queue.task_done()


class WorkerPool:
    """Manages the lifecycle of N concurrent consumer tasks."""

    def __init__(
        self,
        queue: IngestionQueue,
        store: TaskStore,
        worker_count: int,
        llm: LLMClient,
        metrics: MetricsRegistry,
    ) -> None:
        self._queue = queue
        self._store = store
        self._worker_count = worker_count
        self._llm = llm
        self._metrics = metrics
        self._tasks: list[asyncio.Task[None]] = []

    def start(self) -> None:
        """Spawn the worker tasks on the running event loop."""
        self._tasks = [
            asyncio.create_task(
                _worker(f"worker-{i}", self._queue, self._store, self._llm, self._metrics)
            )
            for i in range(self._worker_count)
        ]

    async def stop(self, drain_timeout: float = 5.0) -> None:
        """Drain in-flight work (bounded), then cancel and await all workers.

        A bounded ``queue.join`` lets already-accepted queries finish before
        shutdown rather than being dropped mid-flight; the timeout guards
        against a wedged task hanging teardown forever.
        """
        try:
            await asyncio.wait_for(self._queue.join(), timeout=drain_timeout)
        except asyncio.TimeoutError:
            logger.warning("worker_drain_timeout", extra={"drain_timeout": drain_timeout})
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks = []
