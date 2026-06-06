"""Tests for the sliding-window evaluation metrics and the stochastic backend."""

from __future__ import annotations

import httpx

from src.agents.llm import StochasticMockLLM
from src.metrics import MetricsRegistry
from src.models.schemas import UserQuery
from src.state.machine import process_query
from tests.conftest import poll_until_terminal


async def _run_flaky(compliance_rate: float, n: int = 12) -> dict:
    llm = StochasticMockLLM(compliance_rate=compliance_rate, seed=7)
    registry = MetricsRegistry(window=100)
    for _ in range(n):
        result = await process_query(UserQuery(text="mode=flaky recommend a coat"), llm=llm)
        registry.record(result, latency_ms=1.0)
    return registry.snapshot()


async def test_full_compliance_self_heals_everything() -> None:
    snap = await _run_flaky(compliance_rate=1.0)
    assert snap["window"] == 12
    assert snap["hallucination_rate"] == 1.0  # every flaky task starts wrong
    assert snap["self_heal_yield"] == 1.0
    assert snap["human_intervention_rate"] == 0.0
    assert snap["failure_rate"] == 0.0


async def test_zero_compliance_never_heals() -> None:
    snap = await _run_flaky(compliance_rate=0.0)
    assert snap["hallucination_rate"] == 1.0
    assert snap["self_heal_yield"] == 0.0
    assert snap["human_intervention_rate"] == 1.0


async def test_partial_compliance_yield_between_bounds() -> None:
    snap = await _run_flaky(compliance_rate=0.5)
    assert snap["failed"] == 0
    assert snap["completed"] + snap["human_intervention"] == snap["window"]
    assert 0.0 <= snap["self_heal_yield"] <= 1.0


def test_empty_registry_snapshot() -> None:
    assert MetricsRegistry().snapshot() == {"window": 0}


async def test_metrics_endpoint_exposes_eval_and_queue_depth(client: httpx.AsyncClient) -> None:
    completed = await client.post("/queries", json={"text": "recommend a coat"})
    human = await client.post("/queries", json={"text": "mode=stubborn recommend a coat"})
    await poll_until_terminal(client, completed.json()["task_id"])
    await poll_until_terminal(client, human.json()["task_id"])

    body = (await client.get("/metrics")).json()
    assert "queue_depth" in body
    eval_block = body["eval"]
    assert eval_block["window"] >= 2
    assert eval_block["hallucination_rate"] >= 0.0
    assert "latency_p95_ms" in eval_block
