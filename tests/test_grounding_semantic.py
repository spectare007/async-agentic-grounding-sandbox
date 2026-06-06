"""Tests for the semantic (referential) grounding layer.

Factual fields (price, id, stock) stay exact-match; only product-name resolution
(fuzzy) and color (synonyms) get the semantic layer.
"""

from __future__ import annotations

from decimal import Decimal

from src.grounding.similarity import color_matches, name_matches
from src.grounding.validator import validate_facts
from src.models.schemas import ExtractedFacts


def test_name_matches_accepts_paraphrase_rejects_noise() -> None:
    assert name_matches("Silk Trench Coat", "Classic Silk Trench Coat")
    assert name_matches("the cashmere knit", "Cashmere Knit Sweater")
    # Single generic token must not resolve a full product name.
    assert not name_matches("coat", "Classic Silk Trench Coat")
    assert not name_matches("Leather Backpack", "Monogram Leather Tote")


def test_color_matches_synonyms() -> None:
    assert color_matches("Black", "Noir")
    assert color_matches("burgundy", "Bordeaux")
    assert not color_matches("Neon Green", "Beige")


def test_color_synonyms_are_symmetric() -> None:
    # Works regardless of which side the inventory treats as canonical.
    assert color_matches("Black", "Noir")
    assert color_matches("Noir", "Black")


def test_shared_synonym_does_not_merge_distinct_colors() -> None:
    # "tan" is a synonym of both beige and camel, but the two stay distinct:
    # a camel claim must not ground a beige item (or vice versa).
    assert not color_matches("camel", "beige")
    assert not color_matches("beige", "camel")
    # ...while the shared synonym remains acceptable for each canonical.
    assert color_matches("tan", "beige")
    assert color_matches("tan", "camel")


def test_paraphrased_name_resolves_and_grounds() -> None:
    facts = ExtractedFacts(product_name="silk trench coat", price=Decimal("2450.00"))
    evaluation = validate_facts(facts, attempt_number=1)
    assert evaluation.is_valid  # resolved to LNX-001 by referential match


def test_paraphrased_name_with_valid_id_not_flagged() -> None:
    facts = ExtractedFacts(product_id="LNX-001", product_name="silk trench coat")
    evaluation = validate_facts(facts, attempt_number=1)
    assert evaluation.is_valid


def test_color_synonym_passes_validation() -> None:
    # LNX-002 is "Noir"; a model saying "Black" should ground, not be flagged.
    facts = ExtractedFacts(product_id="LNX-002", color="Black")
    evaluation = validate_facts(facts, attempt_number=1)
    assert evaluation.is_valid


def test_wrong_color_still_flagged() -> None:
    facts = ExtractedFacts(product_id="LNX-002", color="Neon Green")
    evaluation = validate_facts(facts, attempt_number=1)
    assert not evaluation.is_valid
    assert any(v.field == "color" for v in evaluation.violations)


def test_unknown_product_name_is_violation() -> None:
    facts = ExtractedFacts(product_name="Diamond Necklace")
    evaluation = validate_facts(facts, attempt_number=1)
    assert not evaluation.is_valid
    assert evaluation.violations[0].field == "product_name"


def test_factual_fields_stay_exact() -> None:
    # A near-miss price must never be fuzzily accepted.
    facts = ExtractedFacts(product_id="LNX-001", price=Decimal("2451.00"))
    evaluation = validate_facts(facts, attempt_number=1)
    assert not evaluation.is_valid
    assert any(v.field == "price" for v in evaluation.violations)
