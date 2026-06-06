"""Static mock inventory and O(1) lookup helpers.

The inventory is the authoritative grounding source. Lookup indexes are built
once at import time so the grounding judge can resolve products without scanning
the list on every validation.
"""

from __future__ import annotations

import logging
from decimal import Decimal

from src.grounding.similarity import name_matches, name_similarity
from src.models.schemas import Product

logger = logging.getLogger(__name__)

_RAW_INVENTORY = [
    {"id": "LNX-001", "name": "Classic Silk Trench Coat", "brand": "Beaumont", "price": 2450.00, "color": "Beige", "in_stock": True},
    {"id": "LNX-002", "name": "Monogram Leather Tote", "brand": "Gucci", "price": 1850.00, "color": "Noir", "in_stock": True},
    {"id": "LNX-003", "name": "Cashmere Knit Sweater", "brand": "VersAI Luxury", "price": 950.00, "color": "Camel", "in_stock": False},
    {"id": "LNX-004", "name": "Croco-Embossed Loafers", "brand": "VersAI Luxury", "price": 1200.00, "color": "Bordeaux", "in_stock": True},
]

MOCK_INVENTORY: tuple[Product, ...] = tuple(
    Product(
        id=item["id"],
        name=item["name"],
        brand=item["brand"],
        price=Decimal(str(item["price"])),
        color=item["color"],
        in_stock=item["in_stock"],
    )
    for item in _RAW_INVENTORY
)


def _normalize(value: str) -> str:
    """Lowercase and collapse whitespace for case-insensitive matching."""
    return " ".join(value.lower().split())


_BY_ID: dict[str, Product] = {product.id: product for product in MOCK_INVENTORY}
_BY_NAME: dict[str, Product] = {_normalize(p.name): p for p in MOCK_INVENTORY}


def get_by_id(product_id: str) -> Product | None:
    """Return the product matching ``product_id`` exactly, if any."""
    return _BY_ID.get(product_id)


def get_by_name(name: str) -> Product | None:
    """Return the product whose name matches ``name`` (case-insensitive)."""
    return _BY_NAME.get(_normalize(name))


def resolve(product_id: str | None, name: str | None) -> Product | None:
    """Resolve a product by id, then exact name, then a strict fuzzy name match.

    Referential resolution (fuzzy) only kicks in when id and exact-name lookups
    both miss, so a paraphrased product name ("silk trench coat") still grounds
    while a genuinely unknown product does not. Factual fields are validated
    separately and exactly.
    """
    if product_id:
        product = get_by_id(product_id)
        if product is not None:
            return product
    if name:
        product = get_by_name(name)
        if product is not None:
            return product
        best: Product | None = None
        best_score = -1.0
        for candidate in MOCK_INVENTORY:
            if name_matches(name, candidate.name):
                score = name_similarity(name, candidate.name)
                if score > best_score:
                    best, best_score = candidate, score
        if best is not None:
            logger.info(
                "referential_resolution",
                extra={"claimed_name": name, "resolved": best.id, "score": round(best_score, 1)},
            )
        return best
    return None
