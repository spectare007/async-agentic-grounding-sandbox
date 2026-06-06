"""Pydantic models defining every state boundary and agent handoff schema.

These models are the single source of truth for data shapes crossing module
boundaries: ingestion payloads, agent outputs, grounding evaluations, the
self-healing correction handoff, and the persisted task result.
"""

from __future__ import annotations

from decimal import Decimal
from enum import Enum
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from src.config import settings


class Product(BaseModel):
    """A single immutable inventory record."""

    model_config = ConfigDict(frozen=True)

    id: str
    name: str
    brand: str
    price: Decimal
    color: str
    in_stock: bool


class QuerySubmission(BaseModel):
    """HTTP request body for submitting a query.

    Only ``text`` is client-supplied. The task id is always generated
    server-side (see :class:`UserQuery`) so a client cannot spoof or collide
    with another task's id; unknown fields (including a stray ``task_id``) are
    ignored rather than trusted.
    """

    model_config = ConfigDict(extra="ignore")

    text: str = Field(min_length=1, max_length=settings.max_query_length)


class UserQuery(BaseModel):
    """An incoming conversational query accepted by the ingestion layer."""

    text: str = Field(min_length=1, max_length=settings.max_query_length)
    task_id: UUID = Field(default_factory=uuid4)


class ExtractedFacts(BaseModel):
    """Concrete product claims parsed out of an Agent A response.

    Every field is optional because a response may reference only a subset of
    attributes; ``None`` means the attribute was not claimed and is therefore
    not subject to grounding for that field.
    """

    product_id: str | None = None
    product_name: str | None = None
    price: Decimal | None = None
    color: str | None = None
    in_stock: bool | None = None


class AgentAResponse(BaseModel):
    """Agent A (Personal Shopper) output handed to Agent B for validation."""

    raw_text: str
    facts: ExtractedFacts
    attempt_number: int = Field(ge=1)


ViolationField = Literal["price", "color", "in_stock", "product_name", "product_id"]


class Violation(BaseModel):
    """A single grounding discrepancy between a claim and the inventory."""

    field: ViolationField
    claimed: str
    expected: str
    message: str


class GroundingStatus(str, Enum):
    """Outcome label for a grounding evaluation."""

    PASS = "PASS"
    HALLUCINATION_REGRESSION = "HALLUCINATION_REGRESSION"


class GroundingEvaluation(BaseModel):
    """Agent B verdict for one Agent A response."""

    is_valid: bool
    status: GroundingStatus
    violations: list[Violation] = Field(default_factory=list)
    attempt_number: int = Field(ge=1)


class CorrectionPayload(BaseModel):
    """Self-healing instructions passed from Agent B back to Agent A."""

    attempt_number: int = Field(ge=1)
    violations: list[Violation]
    instructions: str


class TaskStatus(str, Enum):
    """Lifecycle state of a task in the system."""

    PENDING = "PENDING"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    HUMAN_INTERVENTION = "HUMAN_INTERVENTION"
    FAILED = "FAILED"


class TaskResult(BaseModel):
    """Persisted, pollable outcome of processing a single query."""

    task_id: UUID
    status: TaskStatus
    attempts: int = 0
    final_response: AgentAResponse | None = None
    evaluation_history: list[GroundingEvaluation] = Field(default_factory=list)
    routed_to_human: bool = False


class SubmitResponse(BaseModel):
    """HTTP response returned immediately after enqueueing a query."""

    task_id: UUID
    status: TaskStatus
