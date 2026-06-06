"""HTTP routes for the ingestion API."""

from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, status

from src.api.dependencies import get_metrics, get_queue, get_store
from src.ingestion.queue import IngestionQueue, QueueFullError
from src.metrics import MetricsRegistry
from src.models.schemas import (
    QuerySubmission,
    SubmitResponse,
    TaskResult,
    TaskStatus,
    UserQuery,
)
from src.store.task_store import TaskStore

router = APIRouter()


@router.get("/health", tags=["ops"])
async def health() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@router.get("/metrics", tags=["ops"])
async def metrics(
    store: TaskStore = Depends(get_store),
    queue: IngestionQueue = Depends(get_queue),
    metrics_registry: MetricsRegistry = Depends(get_metrics),
) -> dict[str, object]:
    """Operational counters plus sliding-window grounding evaluation metrics."""
    return {
        "tasks_by_status": await store.count_by_status(),
        "queue_depth": queue.qsize(),
        "eval": metrics_registry.snapshot(),
    }


@router.post("/queries", response_model=SubmitResponse, status_code=status.HTTP_202_ACCEPTED)
async def submit_query(
    submission: QuerySubmission,
    queue: IngestionQueue = Depends(get_queue),
    store: TaskStore = Depends(get_store),
) -> SubmitResponse:
    """Accept a query, record it as PENDING, and enqueue it for processing.

    The task id is minted here (never taken from the client). The PENDING
    record is written before enqueueing so the in-flight transition is
    race-free; if the queue is saturated we roll the record back so a shed
    request never leaves an orphan PENDING entry behind.
    """
    query = UserQuery(text=submission.text)
    pending = TaskResult(task_id=query.task_id, status=TaskStatus.PENDING)
    await store.upsert(pending)
    try:
        queue.enqueue(query)
    except QueueFullError as exc:
        await store.delete(query.task_id)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Ingestion queue is at capacity; retry later.",
        ) from exc
    return SubmitResponse(task_id=query.task_id, status=TaskStatus.PENDING)


@router.get("/queries/{task_id}", response_model=TaskResult)
async def get_query(
    task_id: UUID,
    store: TaskStore = Depends(get_store),
) -> TaskResult:
    """Return the current status and result of a previously submitted query."""
    result = await store.get(task_id)
    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Task {task_id} not found.",
        )
    return result
