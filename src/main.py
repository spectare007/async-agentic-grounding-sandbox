"""FastAPI application factory and async lifespan wiring.

On startup the app constructs the shared ingestion queue, task store, and worker
pool, then starts the workers. On shutdown the workers are cancelled cleanly.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from src.agents.llm import build_llm
from src.api.routes import router
from src.config import settings
from src.ingestion.queue import IngestionQueue
from src.logging_config import configure_logging
from src.metrics import MetricsRegistry
from src.store.task_store import TaskStore
from src.workers.processor import WorkerPool


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    configure_logging()
    app.state.queue = IngestionQueue(max_size=settings.queue_max_size)
    app.state.store = TaskStore()
    app.state.metrics = MetricsRegistry()
    app.state.llm = build_llm()
    app.state.pool = WorkerPool(
        queue=app.state.queue,
        store=app.state.store,
        worker_count=settings.worker_count,
        llm=app.state.llm,
        metrics=app.state.metrics,
    )
    app.state.pool.start()
    try:
        yield
    finally:
        await app.state.pool.stop()


def create_app() -> FastAPI:
    """Build the configured FastAPI application."""
    app = FastAPI(
        title="VersAI Async Agentic Grounding Sandbox",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
