"""Tests for the LLM seam: injection, the timeout boundary, and backends."""

from __future__ import annotations

import asyncio

import pytest

from src.agents.llm import DeterministicMockLLM, LLMClient, StochasticMockLLM, build_llm
from src.agents.personal_shopper import run_personal_shopper
from src.config import settings
from src.models.schemas import TaskStatus, UserQuery
from src.state.machine import process_query


class _FixedLLM:
    """A minimal custom LLMClient that always returns the same grounded reply."""

    async def generate(self, prompt: str, *, timeout_s: float | None = None) -> str:
        return (
            "Here is a tote.\n```json\n"
            '{"product_id": "LNX-002", "product_name": "Monogram Leather Tote", '
            '"price": "1850.00", "color": "Noir", "in_stock": true}\n```'
        )


class _SlowLLM:
    async def generate(self, prompt: str, *, timeout_s: float | None = None) -> str:
        await asyncio.sleep(0.5)
        return "too slow"


def test_mock_backends_satisfy_protocol() -> None:
    assert isinstance(DeterministicMockLLM(), LLMClient)
    assert isinstance(StochasticMockLLM(), LLMClient)


def test_build_llm_respects_mode(monkeypatch) -> None:
    monkeypatch.setattr(settings, "llm_mode", "deterministic")
    assert isinstance(build_llm(), DeterministicMockLLM)
    monkeypatch.setattr(settings, "llm_mode", "stochastic")
    assert isinstance(build_llm(), StochasticMockLLM)


async def test_injected_custom_llm_is_used() -> None:
    response = await run_personal_shopper(
        "recommend something", attempt_number=1, llm=_FixedLLM()
    )
    assert response.facts.product_id == "LNX-002"
    assert response.facts.color == "Noir"


async def test_process_query_uses_injected_llm() -> None:
    result = await process_query(UserQuery(text="recommend a tote"), llm=_FixedLLM())
    assert result.status is TaskStatus.COMPLETED
    assert result.final_response is not None
    assert result.final_response.facts.product_id == "LNX-002"


async def test_llm_timeout_is_enforced(monkeypatch) -> None:
    # _SlowLLM ignores timeout_s, so the outer wait_for backstop must catch it.
    monkeypatch.setattr(settings, "llm_timeout_seconds", 0.05)
    with pytest.raises(asyncio.TimeoutError):
        await process_query(UserQuery(text="recommend a coat"), llm=_SlowLLM())


async def test_mock_llm_honors_timeout_s() -> None:
    # The mock bounds its own work by timeout_s, so the kwarg is a live contract.
    slow_mock = DeterministicMockLLM(latency_s=0.5)
    with pytest.raises(asyncio.TimeoutError):
        await slow_mock.generate("recommend a coat", timeout_s=0.05)
