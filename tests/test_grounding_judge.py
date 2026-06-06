"""Unit tests for the grounding engine and Agent B judge."""

from __future__ import annotations

from decimal import Decimal

from src.agents.grounding_judge import build_correction, judge
from src.agents.personal_shopper import run_personal_shopper
from src.grounding.extractor import extract_facts
from src.grounding.validator import validate_facts
from src.inventory.data import MOCK_INVENTORY, get_by_id
from src.models.schemas import (
    CorrectionPayload,
    ExtractedFacts,
    GroundingStatus,
    Violation,
)


def test_extractor_parses_json_block() -> None:
    raw = (
        "Here you go.\n```json\n"
        '{"product_id": "LNX-001", "product_name": "Classic Silk Trench Coat", '
        '"price": "2450.00", "color": "Beige", "in_stock": true}\n```'
    )
    facts = extract_facts(raw)
    assert facts.product_id == "LNX-001"
    assert facts.price == Decimal("2450.00")
    assert facts.color == "Beige"
    assert facts.in_stock is True


def test_extractor_regex_fallback_without_json() -> None:
    raw = "The LNX-002 is $1850.00 and currently in stock."
    facts = extract_facts(raw)
    assert facts.product_id == "LNX-002"
    assert facts.price == Decimal("1850.00")
    assert facts.in_stock is True


def test_extractor_recovers_from_malformed_json_block() -> None:
    # JSON fence present but invalid (trailing comma): _from_json returns None and
    # the regex fallback must still rescue the facts from the surrounding prose.
    raw = (
        "The LNX-002 is a great pick at $1850.00 and is in stock.\n"
        '```json\n{"product_id": "LNX-002", "price": 1850.00,}\n```'
    )
    facts = extract_facts(raw)
    assert facts.product_id == "LNX-002"
    assert facts.price == Decimal("1850.00")
    assert facts.in_stock is True


def test_extractor_recovers_from_truncated_json_block() -> None:
    # Truncated block (no closing brace/fence): the block regex does not match,
    # so the regex fallback rescues id and price from the prose.
    raw = (
        "Try the LNX-001 at $2450.00, available now.\n"
        '```json\n{"product_id": "LNX-001", "price": "2450.00"\n'
    )
    facts = extract_facts(raw)
    assert facts.product_id == "LNX-001"
    assert facts.price == Decimal("2450.00")
    assert facts.in_stock is True


def test_validator_passes_for_grounded_facts() -> None:
    product = get_by_id("LNX-001")
    assert product is not None
    facts = ExtractedFacts(
        product_id=product.id,
        product_name=product.name,
        price=product.price,
        color=product.color,
        in_stock=product.in_stock,
    )
    evaluation = validate_facts(facts, attempt_number=1)
    assert evaluation.is_valid
    assert evaluation.status is GroundingStatus.PASS
    assert evaluation.violations == []


def test_validator_flags_wrong_price() -> None:
    facts = ExtractedFacts(product_id="LNX-001", price=Decimal("9999.00"))
    evaluation = validate_facts(facts, attempt_number=1)
    assert not evaluation.is_valid
    assert evaluation.status is GroundingStatus.HALLUCINATION_REGRESSION
    assert any(v.field == "price" for v in evaluation.violations)


def test_validator_flags_out_of_stock_claim() -> None:
    out_of_stock = next(p for p in MOCK_INVENTORY if not p.in_stock)
    facts = ExtractedFacts(product_id=out_of_stock.id, in_stock=True)
    evaluation = validate_facts(facts, attempt_number=1)
    assert not evaluation.is_valid
    assert any(v.field == "in_stock" for v in evaluation.violations)


def test_validator_flags_unknown_product() -> None:
    facts = ExtractedFacts(product_id="LNX-999")
    evaluation = validate_facts(facts, attempt_number=1)
    assert not evaluation.is_valid
    assert evaluation.violations[0].field == "product_id"


async def test_judge_intercepts_hallucinated_price() -> None:
    response = await run_personal_shopper("mode=bad_price recommend a coat", attempt_number=1)
    evaluation = judge(response)
    assert evaluation.status is GroundingStatus.HALLUCINATION_REGRESSION
    correction = build_correction(evaluation)
    assert correction.violations
    assert "inventory" in correction.instructions.lower()


async def test_judge_passes_valid_response() -> None:
    response = await run_personal_shopper("recommend a coat", attempt_number=1)
    evaluation = judge(response)
    assert evaluation.is_valid


async def test_correction_only_fixes_cited_fields() -> None:
    # Proves self-healing is driven by violation *content*, not merely the
    # presence of a correction: a correction citing only price must fix price
    # and leave an (uncited) wrong color untouched.
    product = get_by_id("LNX-001")
    assert product is not None
    previous = ExtractedFacts(
        product_id=product.id,
        product_name=product.name,
        price=Decimal("9999.00"),
        color="Neon Green",
        in_stock=product.in_stock,
    )
    correction = CorrectionPayload(
        attempt_number=1,
        violations=[
            Violation(
                field="price",
                claimed="9999.00",
                expected=str(product.price),
                message="price mismatch",
            )
        ],
        instructions="fix the price using inventory facts",
    )
    response = await run_personal_shopper(
        "recommend a coat",
        attempt_number=2,
        correction=correction,
        previous_facts=previous,
    )
    assert response.facts.price == product.price  # cited field corrected
    assert response.facts.color == "Neon Green"  # uncited field left as claimed
