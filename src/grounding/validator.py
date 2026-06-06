"""Deterministic grounding of extracted facts against the inventory.

The validator is the heart of the anti-hallucination guardrail. Given the facts
claimed by Agent A, it resolves the referenced product and compares every
claimed attribute against the authoritative inventory record, emitting one
``Violation`` per discrepancy.
"""

from __future__ import annotations

from src.grounding.similarity import color_matches, name_matches
from src.inventory.data import resolve
from src.models.schemas import (
    ExtractedFacts,
    GroundingEvaluation,
    GroundingStatus,
    Violation,
)


def validate_facts(facts: ExtractedFacts, attempt_number: int) -> GroundingEvaluation:
    """Validate claimed facts against inventory and build an evaluation verdict."""
    violations: list[Violation] = []
    product = resolve(facts.product_id, facts.product_name)

    if product is None:
        identifier = facts.product_id or facts.product_name or "<none>"
        violations.append(
            Violation(
                field="product_id" if facts.product_id else "product_name",
                claimed=str(identifier),
                expected="a product present in the inventory",
                message=f"Referenced product '{identifier}' does not exist in the inventory.",
            )
        )
        return _build(violations, attempt_number)

    if facts.product_name is not None and not name_matches(facts.product_name, product.name):
        violations.append(
            Violation(
                field="product_name",
                claimed=facts.product_name,
                expected=product.name,
                message=f"Product name mismatch for {product.id}.",
            )
        )

    if facts.price is not None and facts.price != product.price:
        violations.append(
            Violation(
                field="price",
                claimed=f"{facts.price}",
                expected=f"{product.price}",
                message=f"Price for {product.name} is {product.price}, not {facts.price}.",
            )
        )

    if facts.color is not None and not color_matches(facts.color, product.color):
        violations.append(
            Violation(
                field="color",
                claimed=facts.color,
                expected=product.color,
                message=f"Color for {product.name} is {product.color}, not {facts.color}.",
            )
        )

    if facts.in_stock is not None and facts.in_stock != product.in_stock:
        violations.append(
            Violation(
                field="in_stock",
                claimed=str(facts.in_stock),
                expected=str(product.in_stock),
                message=(
                    f"{product.name} availability is "
                    f"{'in stock' if product.in_stock else 'out of stock'}."
                ),
            )
        )

    return _build(violations, attempt_number)


def _build(violations: list[Violation], attempt_number: int) -> GroundingEvaluation:
    is_valid = not violations
    return GroundingEvaluation(
        is_valid=is_valid,
        status=GroundingStatus.PASS if is_valid else GroundingStatus.HALLUCINATION_REGRESSION,
        violations=violations,
        attempt_number=attempt_number,
    )
