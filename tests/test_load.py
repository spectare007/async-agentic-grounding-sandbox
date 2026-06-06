"""Throughput / load test.

Directly exercises the evaluation criterion the happy-path concurrency test does
not: many queries against a worker pool, asserting no spurious backpressure, that
every task reaches a terminal state, and that tail latency stays bounded.
"""

from __future__ import annotations

import asyncio

import httpx
from httpx import ASGITransport

from src.config import settings
from src.main import create_app


async def test_throughput_under_load(monkeypatch) -> None:
    # Size the queue above the burst so no request is shed below capacity.
    monkeypatch.setattr(settings, "queue_max_size", 500)
    monkeypatch.setattr(settings, "worker_count", 8)

    n = 200
    app = create_app()
    async with app.router.lifespan_context(app):
        transport = ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            submissions = await asyncio.gather(
                *(ac.post("/queries", json={"text": "recommend a silk coat"}) for _ in range(n))
            )
            # (a) no 503 below capacity
            assert all(s.status_code == 202 for s in submissions)
            task_ids = [s.json()["task_id"] for s in submissions]

            # (b) every task reaches a terminal (COMPLETED) state
            async def wait(task_id: str) -> dict:
                deadline = 20.0
                interval = 0.02
                waited = 0.0
                while waited < deadline:
                    body = (await ac.get(f"/queries/{task_id}")).json()
                    if body["status"] in {"COMPLETED", "HUMAN_INTERVENTION", "FAILED"}:
                        return body
                    await asyncio.sleep(interval)
                    waited += interval
                raise AssertionError(f"task {task_id} never terminated")

            results = await asyncio.gather(*(wait(tid) for tid in task_ids))
            assert all(r["status"] == "COMPLETED" for r in results)

            # (c) metrics recorded every task and tail latency is bounded
            body = (await ac.get("/metrics")).json()
            assert body["eval"]["completed"] >= n
            assert body["eval"]["latency_p95_ms"] < 5000
