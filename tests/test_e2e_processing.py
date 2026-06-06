"""End-to-end async tests through the FastAPI ingestion layer."""

from __future__ import annotations

import asyncio

import httpx

from tests.conftest import poll_until_terminal


async def test_health(client: httpx.AsyncClient) -> None:
    resp = await client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


async def test_successful_async_processing(client: httpx.AsyncClient) -> None:
    resp = await client.post("/queries", json={"text": "recommend a silk coat"})
    assert resp.status_code == 202
    task_id = resp.json()["task_id"]

    body = await poll_until_terminal(client, task_id)
    assert body["status"] == "COMPLETED"
    assert body["final_response"]["facts"]["product_id"] == "LNX-001"


async def test_hallucination_self_heals_end_to_end(client: httpx.AsyncClient) -> None:
    resp = await client.post("/queries", json={"text": "mode=bad_price recommend a coat"})
    task_id = resp.json()["task_id"]

    body = await poll_until_terminal(client, task_id)
    assert body["status"] == "COMPLETED"
    assert body["attempts"] == 2


async def test_stubborn_routes_to_human_end_to_end(client: httpx.AsyncClient) -> None:
    resp = await client.post("/queries", json={"text": "mode=stubborn recommend a coat"})
    task_id = resp.json()["task_id"]

    body = await poll_until_terminal(client, task_id)
    assert body["status"] == "HUMAN_INTERVENTION"
    assert body["routed_to_human"] is True
    assert body["attempts"] == 3


async def test_unknown_task_returns_404(client: httpx.AsyncClient) -> None:
    resp = await client.get("/queries/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404


async def test_concurrent_queries_no_cross_contamination(client: httpx.AsyncClient) -> None:
    payloads = [
        {"text": "recommend a silk coat"},
        {"text": "mode=bad_price recommend a coat"},
        {"text": "mode=stubborn recommend a coat"},
        {"text": "recommend a leather tote"},
    ]
    submissions = await asyncio.gather(
        *(client.post("/queries", json=p) for p in payloads)
    )
    task_ids = [s.json()["task_id"] for s in submissions]

    results = await asyncio.gather(
        *(poll_until_terminal(client, tid) for tid in task_ids)
    )

    by_id = {tid: body for tid, body in zip(task_ids, results)}
    assert by_id[task_ids[0]]["status"] == "COMPLETED"
    assert by_id[task_ids[0]]["attempts"] == 1
    assert by_id[task_ids[1]]["status"] == "COMPLETED"
    assert by_id[task_ids[1]]["attempts"] == 2
    assert by_id[task_ids[2]]["status"] == "HUMAN_INTERVENTION"
    assert by_id[task_ids[3]]["status"] == "COMPLETED"
