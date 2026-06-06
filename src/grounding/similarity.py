"""Lightweight, deterministic similarity helpers for *referential* grounding.

Factual fields (price, id, stock) must never blur and are compared exactly
elsewhere. This module covers the two fields where a real model legitimately
paraphrases: which product is being referenced (name) and how a color is named.

No embeddings or ML runtime: name matching uses rapidfuzz token-set ratio with a
strict score threshold plus a canonical-token coverage guard (so a single
generic token like "coat" cannot resolve a full product name), and color
matching uses a small, file-driven synonym map. Both are pure and reproducible.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from rapidfuzz import fuzz

from src.config import settings

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SYNONYMS_PATH = Path(__file__).with_name("color_synonyms.json")


def _normalize(value: str) -> str:
    return " ".join(value.lower().split())


def _tokens(value: str) -> set[str]:
    return set(_TOKEN_RE.findall(value.lower()))


def _build_color_synonyms(raw: dict[str, list[str]]) -> dict[str, frozenset[str]]:
    """Build a symmetric synonym lookup from "canonical: [synonyms]" groups.

    Every member of a group maps to every other member, so matching works no
    matter which side the inventory treats as canonical (fixing the original
    one-directional lookup). Groups are intentionally NOT transitively merged: a
    synonym shared by two groups (for example "tan", listed under both beige and
    camel) stays acceptable for each canonical without collapsing those two
    distinct colors into a single equivalence class.
    """
    lookup: dict[str, set[str]] = {}
    for canonical, synonyms in raw.items():
        members = {_normalize(canonical), *(_normalize(s) for s in synonyms)}
        for member in members:
            lookup.setdefault(member, set()).update(members)
    return {member: frozenset(group) for member, group in lookup.items()}


# Symmetric color synonym lookup, keyed by every color name in every group.
_COLOR_SYNONYMS: dict[str, frozenset[str]] = _build_color_synonyms(
    json.loads(_SYNONYMS_PATH.read_text(encoding="utf-8"))
)


def name_similarity(claimed: str, canonical: str) -> float:
    """rapidfuzz token-set ratio (0..100) between two product names."""
    return fuzz.token_set_ratio(_normalize(claimed), _normalize(canonical))


def name_matches(claimed: str, canonical: str) -> bool:
    """True if ``claimed`` refers to ``canonical`` (exact or strict fuzzy).

    Fuzzy acceptance requires both a high token-set score and that the claim
    covers at least ``name_token_coverage`` of the canonical name's tokens, which
    rejects single-word over-matches while accepting genuine paraphrases.
    """
    if _normalize(claimed) == _normalize(canonical):
        return True
    if name_similarity(claimed, canonical) < settings.name_similarity_threshold:
        return False
    canonical_tokens = _tokens(canonical)
    if not canonical_tokens:
        return False
    coverage = len(_tokens(claimed) & canonical_tokens) / len(canonical_tokens)
    return coverage >= settings.name_token_coverage


def color_matches(claimed: str, canonical: str) -> bool:
    """True if ``claimed`` equals ``canonical`` or shares its synonym group."""
    claimed_norm = _normalize(claimed)
    canonical_norm = _normalize(canonical)
    if claimed_norm == canonical_norm:
        return True
    return claimed_norm in _COLOR_SYNONYMS.get(canonical_norm, frozenset())
