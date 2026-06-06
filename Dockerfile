# Multi-stage build: a lean runtime image (no test deps) plus a dedicated test
# stage. Both share the dependency-install base for cache reuse.
FROM python:3.11-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# README.md is referenced by [project].readme in pyproject.toml, so it must be
# present before the package is installed or the build fails.
COPY pyproject.toml README.md ./
COPY src ./src

RUN pip install --upgrade pip


# --- Runtime image: production dependencies only ----------------------------
FROM base AS runtime

RUN pip install .

COPY . .

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "8000"]


# --- Test image: adds dev dependencies (pytest, httpx) ----------------------
FROM base AS test

RUN pip install ".[dev]"

COPY . .

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

CMD ["pytest"]
