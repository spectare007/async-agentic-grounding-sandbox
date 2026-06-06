"""The self-healing two-agent state machine.

This orchestrates the Agent A -> Agent B loop for a single query. It tracks
attempts deterministically and enforces the infinite-loop protection: after
``max_attempts`` rejections it routes the task to ``HUMAN_INTERVENTION`` instead
of looping forever.

State transitions::

    PENDING -> PROCESSING -> (COMPLETED | HUMAN_INTERVENTION)

Each attempt is one full Agent A draft + Agent B verdict. A passing verdict ends
the loop with ``COMPLETED``; a failing verdict either feeds a correction back
into Agent A (if attempts remain) or trips human intervention.
"""

from __future__ import annotations

import logging
from uuid import UUID

from src.agents.grounding_judge import build_correction, judge
from src.agents.llm import LLMClient
from src.agents.personal_shopper import run_personal_shopper
from src.config import settings
from src.models.schemas import (
    CorrectionPayload,
    ExtractedFacts,
    TaskResult,
    TaskStatus,
    UserQuery,
)

logger = logging.getLogger(__name__)


async def process_query(
    query: UserQuery,
    llm: LLMClient | None = None,
    max_healing_attempts: int | None = None,
) -> TaskResult:
    """Run the self-healing loop for one query and return its terminal result."""
    attempts_allowed = max_healing_attempts or settings.max_healing_attempts
    task_id: UUID = query.task_id

    result = TaskResult(task_id=task_id, status=TaskStatus.PROCESSING)
    correction: CorrectionPayload | None = None
    previous_facts: ExtractedFacts | None = None

    for attempt in range(1, attempts_allowed + 1):
        result.attempts = attempt
        response = await run_personal_shopper(
            query.text, attempt, correction, previous_facts, llm=llm
        )
        evaluation = judge(response)
        result.evaluation_history.append(evaluation)

        logger.info(
            "agent_cycle_complete",
            extra={
                "task_id": str(task_id),
                "attempt": attempt,
                "agent": "grounding_judge",
                "status": evaluation.status.value,
                "violations": [v.field for v in evaluation.violations],
            },
        )

        if evaluation.is_valid:
            result.status = TaskStatus.COMPLETED
            result.final_response = response
            return result

        correction = build_correction(evaluation)
        previous_facts = response.facts

    result.status = TaskStatus.HUMAN_INTERVENTION
    result.routed_to_human = True
    logger.warning(
        "routed_to_human_intervention",
        extra={"task_id": str(task_id), "attempt": result.attempts},
    )
    return result
