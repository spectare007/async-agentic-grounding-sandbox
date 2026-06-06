"""Deterministic extraction of product claims from Agent A output.

Agent A emits a JSON object inside a fenced code block. We parse that block
first (the precise, reliable path). If it is absent or malformed we fall back to
regex scanning so the grounding judge still receives whatever facts it can,
rather than silently passing an unparseable response.
"""

from __future__ import annotations

import json
import re
from decimal import Decimal, InvalidOperation

from src.models.schemas import ExtractedFacts

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_PRICE_RE = re.compile(r"\$\s*([0-9][0-9,]*(?:\.[0-9]{1,2})?)")
_ID_RE = re.compile(r"\bLNX-\d{3}\b")


def _to_decimal(value: object) -> Decimal | None:
    """Best-effort conversion of a parsed value to a 2dp Decimal."""
    if value is None:
        return None
    try:
        return Decimal(str(value).replace(",", "").replace("$", "").strip())
    except (InvalidOperation, ValueError):
        return None


def _from_json(raw_text: str) -> ExtractedFacts | None:
    match = _JSON_BLOCK.search(raw_text)
    if not match:
        return None
    try:
        data = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    return ExtractedFacts(
        product_id=_clean_str(data.get("product_id")),
        product_name=_clean_str(data.get("product_name")),
        price=_to_decimal(data.get("price")),
        color=_clean_str(data.get("color")),
        in_stock=_to_bool(data.get("in_stock")),
    )


def _from_regex(raw_text: str) -> ExtractedFacts:
    id_match = _ID_RE.search(raw_text)
    price_match = _PRICE_RE.search(raw_text)
    in_stock: bool | None = None
    lowered = raw_text.lower()
    if "out of stock" in lowered or "sold out" in lowered:
        in_stock = False
    elif "in stock" in lowered or "available" in lowered:
        in_stock = True
    return ExtractedFacts(
        product_id=id_match.group(0) if id_match else None,
        price=_to_decimal(price_match.group(1)) if price_match else None,
        in_stock=in_stock,
    )


def _clean_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _to_bool(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in {"true", "yes", "in_stock", "available"}:
        return True
    if text in {"false", "no", "out_of_stock", "sold_out"}:
        return False
    return None


def extract_facts(raw_text: str) -> ExtractedFacts:
    """Extract product claims, preferring the JSON block over regex fallback."""
    return _from_json(raw_text) or _from_regex(raw_text)
