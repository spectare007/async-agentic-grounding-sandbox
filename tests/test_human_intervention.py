"""Tests for the self-healing loop and infinite-loop protection."""

from __future__ import annotations

from src.models.schemas import TaskStatus, UserQuery
from src.state.machine import process_query


async def test_self_healing_succeeds_on_retry() -> None:
    result = await process_query(UserQuery(text="mode=bad_price recommend a coat"))
    assert result.status is TaskStatus.COMPLETED
    assert result.attempts == 2
    assert result.final_response is not None
    assert result.evaluation_history[0].status.value == "HALLUCINATION_REGRESSION"
    assert result.evaluation_history[-1].is_valid


async def test_human_intervention_after_three_failures() -> None:
    result = await process_query(UserQuery(text="mode=stubborn recommend a coat"))
    assert result.status is TaskStatus.HUMAN_INTERVENTION
    assert result.routed_to_human is True
    assert result.attempts == 3
    assert len(result.evaluation_history) == 3
    assert all(not e.is_valid for e in result.evaluation_history)


async def test_loop_respects_custom_max_attempts() -> None:
    result = await process_query(UserQuery(text="mode=stubborn recommend"), max_healing_attempts=2)
    assert result.status is TaskStatus.HUMAN_INTERVENTION
    assert result.attempts == 2


async def test_valid_query_completes_first_attempt() -> None:
    result = await process_query(UserQuery(text="recommend a luxury coat"))
    assert result.status is TaskStatus.COMPLETED
    assert result.attempts == 1


async def test_partial_correction_takes_multiple_rounds() -> None:
    # `partial` hallucinates two fields and only fixes the first cited violation
    # per round, so it should heal across rounds and complete just before the cap.
    result = await process_query(UserQuery(text="mode=partial recommend a coat"))
    assert result.status is TaskStatus.COMPLETED
    assert result.attempts == 3
    assert not result.evaluation_history[0].is_valid
    # The violation count should shrink as fields are corrected one per round.
    assert len(result.evaluation_history[0].violations) == 2
    assert len(result.evaluation_history[1].violations) == 1
    assert result.evaluation_history[-1].is_valid
