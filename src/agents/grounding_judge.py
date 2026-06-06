"""Agent B: the Grounding Judge.

Agent B intercepts Agent A's draft before it is finalized, extracts the concrete
product claims, and validates them against the authoritative inventory. On
failure it builds a deterministic :class:`CorrectionPayload` instructing Agent A
exactly which claims to fix.
"""

from __future__ import annotations

from src.grounding.extractor import extract_facts
from src.grounding.validator import validate_facts
from src.models.schemas import (
    AgentAResponse,
    CorrectionPayload,
    GroundingEvaluation,
)


def judge(response: AgentAResponse) -> GroundingEvaluation:
    """Evaluate an Agent A response against the inventory.

    Facts are re-extracted from ``raw_text`` rather than trusting the structured
    ``facts`` field, so the judge validates what the model actually said.
    """
    facts = extract_facts(response.raw_text)
    return validate_facts(facts, attempt_number=response.attempt_number)


def build_correction(evaluation: GroundingEvaluation) -> CorrectionPayload:
    """Translate a failed evaluation into self-healing instructions."""
    details = "; ".join(v.message for v in evaluation.violations)
    instructions = (
        "Your previous response contained grounding violations. "
        "Use only facts from the official inventory and correct the following: "
        f"{details}"
    )
    return CorrectionPayload(
        attempt_number=evaluation.attempt_number,
        violations=evaluation.violations,
        instructions=instructions,
    )
