"""The LLM seam: a swappable client Protocol plus reproducible mock backends.

Agent A (the policy) builds a prompt and calls :meth:`LLMClient.generate`. The
generative behavior lives here, behind the Protocol, so swapping the mock for a
real Anthropic/OpenAI client is a one-line change (inject a different
implementation via the app lifespan) and never touches Agent A or the grounding
judge.

Two mock backends:

* :class:`DeterministicMockLLM` reproduces the original mode-driven behavior.
* :class:`StochasticMockLLM` complies with each cited correction probabilistically,
  so self-healing *yield* can be measured rather than assumed.

The correction contract is honest: on a retry the mock reads the judge's
*expected values* out of the prompt (exactly what a real model would be given)
and corrects from those, rather than peeking at the inventory.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
from decimal import Decimal, InvalidOperation
from typing import Protocol, runtime_checkable

from src.config import settings
from src.grounding.extractor import extract_facts
from src.inventory.data import MOCK_INVENTORY, get_by_id
from src.models.schemas import ExtractedFacts, Product

_MODE_RE = re.compile(r"mode=(\w+)", re.IGNORECASE)
_ID_RE = re.compile(r"\bLNX-\d{3}\b")
_EXPECT_RE = re.compile(
    r"-\s*(product_id|product_name|price|color|in_stock):\s*expected\s+(.+)"
)

_DEFAULT_PRODUCT = MOCK_INVENTORY[0]
_OUT_OF_STOCK_PRODUCT = next(p for p in MOCK_INVENTORY if not p.in_stock)
_BAD_MODES = {"bad_price", "bad_stock", "bad_color", "partial", "flaky", "stubborn"}


@runtime_checkable
class LLMClient(Protocol):
    """Minimal async generation contract shared by mock and real backends."""

    async def generate(self, prompt: str, *, timeout_s: float | None = None) -> str: ...


# --- pure helpers -----------------------------------------------------------

def _select_product(prompt: str, mode: str) -> Product:
    match = _ID_RE.search(prompt)
    if match:
        product = get_by_id(match.group(0))
        if product is not None:
            return product
    if mode == "bad_stock":
        return _OUT_OF_STOCK_PRODUCT
    return _DEFAULT_PRODUCT


def _grounded_facts(product: Product) -> ExtractedFacts:
    return ExtractedFacts(
        product_id=product.id,
        product_name=product.name,
        price=product.price,
        color=product.color,
        in_stock=product.in_stock,
    )


def _hallucinated_facts(mode: str, product: Product) -> ExtractedFacts:
    facts = _grounded_facts(product)
    if mode == "bad_price":
        return facts.model_copy(update={"price": product.price + 500})
    if mode == "bad_stock":
        return facts.model_copy(update={"in_stock": not product.in_stock})
    if mode == "bad_color":
        return facts.model_copy(update={"color": "Neon Green"})
    if mode in {"partial", "flaky"}:
        return facts.model_copy(update={"price": product.price + 500, "color": "Neon Green"})
    if mode == "stubborn":
        return facts.model_copy(update={"price": product.price + 999, "color": "Imaginary"})
    return facts


def _render(facts: ExtractedFacts, product: Product) -> str:
    payload = {
        "product_id": facts.product_id,
        "product_name": facts.product_name,
        "price": str(facts.price) if facts.price is not None else None,
        "color": facts.color,
        "in_stock": facts.in_stock,
    }
    availability = "available now" if facts.in_stock else "currently out of stock"
    prose = (
        f"I'd recommend the {facts.product_name} by {product.brand}. "
        f"It is priced at ${facts.price} in {facts.color} and is {availability}."
    )
    return f"{prose}\n```json\n{json.dumps(payload, indent=2)}\n```"


def _parse_expectations(prompt: str) -> dict[str, str]:
    """Recover the judge's `field: expected <value>` lines from a retry prompt.

    Insertion order matches the violation order Agent B emitted, which the
    deterministic ``partial`` mode relies on to comply with the first only.
    """
    return {m.group(1): m.group(2).strip() for m in _EXPECT_RE.finditer(prompt)}


def _coerce(field: str, raw: str) -> object | None:
    if field == "price":
        try:
            return Decimal(raw)
        except InvalidOperation:
            return None
    if field == "in_stock":
        return raw.strip().lower() in {"true", "yes", "in_stock", "available"}
    return raw


def _apply(previous: ExtractedFacts, fields: list[str], expectations: dict[str, str]) -> ExtractedFacts:
    updates: dict[str, object] = {}
    for field in fields:
        if field in expectations:
            value = _coerce(field, expectations[field])
            if field == "price" and value is None:
                continue
            updates[field] = value
    return previous.model_copy(update=updates)


# --- backends ---------------------------------------------------------------

class _MockLLM:
    """Shared mock plumbing: parse the prompt, then generate a rendered reply."""

    def __init__(self, latency_s: float | None = None) -> None:
        self._latency = settings.agent_latency_seconds if latency_s is None else latency_s

    async def generate(self, prompt: str, *, timeout_s: float | None = None) -> str:
        # A real client passes the deadline down to its HTTP layer; the mock
        # honors it by bounding its own simulated work, so ``timeout_s`` is a live
        # part of the contract rather than a dead kwarg. Agent A additionally
        # wraps this call in an outer wait_for as a hard backstop for any client
        # that fails to honor its deadline.
        reply = self._render_reply(prompt)
        if timeout_s is not None:
            return await asyncio.wait_for(reply, timeout=timeout_s)
        return await reply

    async def _render_reply(self, prompt: str) -> str:
        await asyncio.sleep(self._latency)
        mode_match = _MODE_RE.search(prompt)
        mode = mode_match.group(1).lower() if mode_match else "valid"
        product = _select_product(prompt, mode)
        expectations = _parse_expectations(prompt)

        if expectations:  # a self-healing retry
            previous = extract_facts(prompt)
            facts = self._correct(mode, previous, expectations, product)
        elif mode in _BAD_MODES:
            facts = _hallucinated_facts(mode, product)
        else:
            facts = _grounded_facts(product)

        return _render(facts, product)

    def _correct(
        self,
        mode: str,
        previous: ExtractedFacts,
        expectations: dict[str, str],
        product: Product,
    ) -> ExtractedFacts:  # pragma: no cover - overridden behavior tested via subclasses
        raise NotImplementedError


class DeterministicMockLLM(_MockLLM):
    """Reproduces the original mode-driven correction behavior."""

    def _correct(self, mode, previous, expectations, product):
        if mode == "stubborn":  # never complies; exercises the hard cap
            return _hallucinated_facts(mode, product)
        cited = list(expectations.keys())
        if mode == "partial":  # complies with only the first cited field per round
            cited = cited[:1]
        return _apply(previous, cited, expectations)


class StochasticMockLLM(_MockLLM):
    """Complies with each cited correction with probability ``compliance_rate``.

    Seeded for reproducibility. Lets the eval pipeline measure self-heal yield
    instead of assuming it.
    """

    def __init__(
        self,
        compliance_rate: float | None = None,
        seed: int | None = None,
        latency_s: float | None = None,
    ) -> None:
        super().__init__(latency_s)
        self._p = settings.llm_compliance_rate if compliance_rate is None else compliance_rate
        self._rng = random.Random(settings.llm_seed if seed is None else seed)

    def _correct(self, mode, previous, expectations, product):
        if mode == "stubborn":
            return _hallucinated_facts(mode, product)
        cited = [field for field in expectations if self._rng.random() < self._p]
        return _apply(previous, cited, expectations)


def build_llm() -> LLMClient:
    """Construct the configured LLM backend (deterministic by default)."""
    if settings.llm_mode == "stochastic":
        return StochasticMockLLM()
    return DeterministicMockLLM()
