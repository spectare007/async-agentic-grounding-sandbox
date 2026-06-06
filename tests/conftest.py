"""Shared pytest fixtures for the async test suite."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from uuid import UUID

import httpx
import pytest
from httpx import ASGITransport

from src.main import create_app
from src.models.schemas import TaskStatus


@pytest.fixture
async def client() -> AsyncIterator[httpx.AsyncClient]:
    """An HTTP client wired to the app with a live worker pool via lifespan."""
    app = create_app()
    transport = ASGITransport(app=app)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac


async def poll_until_terminal(
    client: httpx.AsyncClient,
    task_id: UUID | str,
    timeout: float = 5.0,
    interval: float = 0.02,
) -> dict:
    """Poll GET /queries/{id} until the task reaches a terminal state."""
    terminal = {TaskStatus.COMPLETED.value, TaskStatus.HUMAN_INTERVENTION.value, TaskStatus.FAILED.value}
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = await client.get(f"/queries/{task_id}")
        resp.raise_for_status()
        body = resp.json()
        if body["status"] in terminal:
            return body
        await asyncio.sleep(interval)
    raise AssertionError(f"Task {task_id} did not reach a terminal state within {timeout}s")
