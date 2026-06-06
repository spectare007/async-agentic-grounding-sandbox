"""API boundary and failure-path tests.

Covers behaviours that the happy-path E2E tests do not exercise: backpressure
(503) and its orphan-free rollback, the metrics endpoint, the FAILED terminal
state on an unexpected worker error, input validation, and server-side task id
minting.
"""

from __future__ import annotations

import httpx
from httpx import ASGITransport

from src.api.dependencies import get_queue
from src.ingestion.queue import QueueFullError
from src.main import create_app
from src.models.schemas import UserQuery
from tests.conftest import poll_until_terminal


class _SaturatedQueue:
    """Stand-in queue that always reports capacity exhaustion."""

    def enqueue(self, query: UserQuery) -> None:
        raise QueueFullError("at capacity")

    def qsize(self) -> int:
        return 0


async def test_queue_full_returns_503_without_leaking_pending() -> None:
    app = create_app()
    app.dependency_overrides[get_queue] = lambda: _SaturatedQueue()
    transport = ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            resp = await ac.post("/queries", json={"text": "recommend a coat"})
            assert resp.status_code == 503

            # The shed request must not leave an orphan PENDING entry behind.
            metrics = await ac.get("/metrics")
            assert metrics.json()["tasks_by_status"].get("PENDING", 0) == 0


async def test_metrics_counts_by_status(client: httpx.AsyncClient) -> None:
    completed = await client.post("/queries", json={"text": "recommend a coat"})
    human = await client.post("/queries", json={"text": "mode=stubborn recommend a coat"})

    await poll_until_terminal(client, completed.json()["task_id"])
    await poll_until_terminal(client, human.json()["task_id"])

    counts = (await client.get("/metrics")).json()["tasks_by_status"]
    assert counts.get("COMPLETED", 0) >= 1
    assert counts.get("HUMAN_INTERVENTION", 0) >= 1


async def test_worker_failure_routes_to_failed_state(client: httpx.AsyncClient, monkeypatch) -> None:
    import src.workers.processor as processor

    async def boom(query):
        raise RuntimeError("simulated processing failure")

    # Workers resolve `process_query` from the module namespace at call time, so
    # patching it here affects the already-running pool.
    monkeypatch.setattr(processor, "process_query", boom)

    resp = await client.post("/queries", json={"text": "recommend a coat"})
    body = await poll_until_terminal(client, resp.json()["task_id"])
    assert body["status"] == "FAILED"


async def test_empty_text_is_rejected(client: httpx.AsyncClient) -> None:
    resp = await client.post("/queries", json={"text": ""})
    assert resp.status_code == 422


async def test_overlong_text_is_rejected(client: httpx.AsyncClient) -> None:
    resp = await client.post("/queries", json={"text": "x" * 5000})
    assert resp.status_code == 422


async def test_client_supplied_task_id_is_ignored(client: httpx.AsyncClient) -> None:
    spoofed = "11111111-1111-1111-1111-111111111111"
    resp = await client.post("/queries", json={"text": "recommend a coat", "task_id": spoofed})
    assert resp.status_code == 202
    assert resp.json()["task_id"] != spoofed
