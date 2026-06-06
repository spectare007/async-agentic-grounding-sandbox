"""Agent A: the Personal Shopper (policy layer over an LLM client).

Agent A owns the *policy*, not the generation: it builds a prompt from the user
query and any self-healing correction (including the judge's expected values and
natural-language instructions), calls the injected :class:`LLMClient`, and parses
the reply into typed facts. All generative behavior lives behind the LLM seam
(:mod:`src.agents.llm`), so the grounding judge and state machine are independent
of which model is used.

The LLM call is wrapped in :func:`asyncio.wait_for`, giving the seam a single
place to enforce timeouts (and, later, retries / circuit breaking) for a real
model.
"""

from __future__ import annotations

import asyncio
import json

from src.agents.llm import DeterministicMockLLM, LLMClient
from src.config import settings
from src.grounding.extractor import extract_facts
from src.models.schemas import (
    AgentAResponse,
    CorrectionPayload,
    ExtractedFacts,
)

# Default backend so direct callers/tests need not inject one. The application
# injects the configured client (see src/main.py).
_DEFAULT_LLM: LLMClient = DeterministicMockLLM()


def _facts_payload(facts: ExtractedFacts) -> dict[str, object]:
    return {
        "product_id": facts.product_id,
        "product_name": facts.product_name,
        "price": str(facts.price) if facts.price is not None else None,
        "color": facts.color,
        "in_stock": facts.in_stock,
    }


def build_prompt(
    query: str,
    correction: CorrectionPayload | None = None,
    previous_facts: ExtractedFacts | None = None,
) -> str:
    """Compose the Agent A prompt, including the correction context on a retry."""
    lines = [
        "You are a luxury personal shopper. Recommend a product and include a "
        "machine-readable JSON block of the facts you assert.",
        f"User query: {query}",
    ]
    if correction is not None and previous_facts is not None:
        lines += [
            "",
            "Your previous answer was:",
            "```json",
            json.dumps(_facts_payload(previous_facts), indent=2),
            "```",
            "The grounding judge found these errors that you MUST correct:",
            *(f"- {v.field}: expected {v.expected}" for v in correction.violations),
            correction.instructions,
        ]
    return "\n".join(lines)


async def run_personal_shopper(
    query: str,
    attempt_number: int,
    correction: CorrectionPayload | None = None,
    previous_facts: ExtractedFacts | None = None,
    *,
    llm: LLMClient | None = None,
) -> AgentAResponse:
    """Build a prompt, call the LLM, and parse the reply into typed facts."""
    client = llm or _DEFAULT_LLM
    prompt = build_prompt(query, correction, previous_facts)
    # Layered timeout: the client owns the deadline (`timeout_s`, which a real
    # client passes to its socket for graceful cancellation), and the outer
    # wait_for is a hard backstop for a client that ignores it. A well-behaved
    # client times out first; the backstop only fires for a wedged one.
    raw_text = await asyncio.wait_for(
        client.generate(prompt, timeout_s=settings.llm_timeout_seconds),
        timeout=settings.llm_timeout_seconds,
    )
    facts = extract_facts(raw_text)
    return AgentAResponse(raw_text=raw_text, facts=facts, attempt_number=attempt_number)
