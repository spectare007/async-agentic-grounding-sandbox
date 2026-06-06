# VersAI Async Agentic Streaming & Grounding Sandbox: Architecture

This document describes the architecture of the implemented system: a standalone,
async Python service that ingests conversational shopping queries, routes each
through a self-correcting two-agent loop, and enforces deterministic
anti-hallucination grounding against a static luxury inventory.

It reflects the code as built, not an aspirational plan. Every component named
here exists in the repository and is covered by tests.

- Stack: Python 3.11+, FastAPI, Pydantic v2, raw `asyncio` (no LangChain / LangGraph), rapidfuzz for referential grounding.
- Deployment: Docker (multi-stage), Docker Compose.
- Tests: `pytest` + `pytest-asyncio`, 54 tests, all green (verified locally and in-container).

## Table of contents

1. [Scope and goals](#1-scope-and-goals)
2. [Requirements traceability](#2-requirements-traceability)
3. [Architecture style](#3-architecture-style)
4. [System context](#4-system-context)
5. [Component model](#5-component-model)
6. [Request lifecycle (data flow)](#6-request-lifecycle-data-flow)
7. [Grounding context flow (AI loop)](#7-grounding-context-flow-ai-loop)
8. [State machine](#8-state-machine)
9. [Module reference](#9-module-reference)
10. [Schema reference](#10-schema-reference)
11. [API reference](#11-api-reference)
12. [Grounding engine design](#12-grounding-engine-design)
13. [LLM seam](#13-llm-seam)
14. [Self-healing design](#14-self-healing-design)
15. [Concurrency and task-safety model](#15-concurrency-and-task-safety-model)
16. [Error handling and terminal states](#16-error-handling-and-terminal-states)
17. [Observability](#17-observability)
18. [Security](#18-security)
19. [Configuration](#19-configuration)
20. [Scalability and extension path](#20-scalability-and-extension-path)
21. [Deployment](#21-deployment)
22. [Testing strategy](#22-testing-strategy)
23. [Key design decisions and trade-offs](#23-key-design-decisions-and-trade-offs)
24. [Known limitations and future work](#24-known-limitations-and-future-work)

---

## 1. Scope and goals

The system simulates VersAI's core architectural pattern under a deliberately
small footprint:

- **Non-blocking ingestion** of concurrent queries.
- **Two-agent swarm**: Agent A (Personal Shopper) generates a recommendation;
  Agent B (Grounding Judge) validates it before it is finalized.
- **Deterministic grounding**: any inaccurate price, color, availability, or
  product name is flagged as `HALLUCINATION_REGRESSION`.
- **Self-healing**: failures are fed back to Agent A with the specific
  violations to correct.
- **Infinite-loop protection**: after a hard cap of 3 attempts, the task is
  routed to `HUMAN_INTERVENTION`.

Out of scope by design: real LLM calls (mocked deterministically), persistent
databases, vector search, auth, and cloud infrastructure. The LLM is mocked so
behavior is reproducible and the grounding/self-healing machinery is testable.

## 2. Requirements traceability

| Requirement | Where it lives |
|-------------|----------------|
| Non-blocking ingestion via `asyncio.Queue` | [`src/ingestion/queue.py`](../src/ingestion/queue.py) |
| Concurrent worker pool | [`src/workers/processor.py`](../src/workers/processor.py) |
| Agent A (Personal Shopper), mock LLM | [`src/agents/personal_shopper.py`](../src/agents/personal_shopper.py) |
| Agent B (Grounding Judge) | [`src/agents/grounding_judge.py`](../src/agents/grounding_judge.py) |
| `HALLUCINATION_REGRESSION` on bad price/color/stock/name | [`src/grounding/validator.py`](../src/grounding/validator.py) |
| Self-healing correction handoff | [`src/agents/grounding_judge.py`](../src/agents/grounding_judge.py) + [`src/agents/personal_shopper.py`](../src/agents/personal_shopper.py) |
| 3-attempt cap then `HUMAN_INTERVENTION` | [`src/state/machine.py`](../src/state/machine.py) |
| Pydantic models at every boundary | [`src/models/schemas.py`](../src/models/schemas.py) |
| pytest-asyncio test suite | [`tests/`](../tests/) |
| Runnable via Docker Compose | [`Dockerfile`](../Dockerfile), [`docker-compose.yml`](../docker-compose.yml) |

## 3. Architecture style

**Modular monolith on a single event loop.** One deployable process, strict
module boundaries, communicating in-process through an `asyncio.Queue` and an
in-memory store. This is the right fit because:

- The challenge forbids elaborate infrastructure.
- All work is I/O-bound and cooperative, so a single event loop with a worker
  pool maximizes throughput without threads or locks beyond one `asyncio.Lock`.
- Clean seams (ingestion, workers, state machine, agents, grounding, store) make
  later extraction into separate services straightforward without premature
  distribution.

Principles applied: clear separation of concerns, dependency inversion at the
HTTP edge (FastAPI dependencies), immutable data crossing boundaries (Pydantic
models), and explicit terminal states.

## 4. System context

```mermaid
graph TD
    Client["Client or Test harness"]

    subgraph VersAI Sandbox
        API["FastAPI ingestion API"]
        Queue["asyncio.Queue bounded"]
        Workers["Async worker pool"]
        SM["State machine orchestrator"]
        A1["Agent A Personal Shopper"]
        A2["Agent B Grounding Judge"]
        GE["Grounding engine extractor and validator"]
        Inv["Static MOCK_INVENTORY"]
        Store["In-memory TaskStore"]
    end

    Client -->|POST queries| API
    Client -->|GET status| API
    API -->|enqueue| Queue
    API -->|read and write| Store
    Queue --> Workers
    Workers --> SM
    Workers -->|persist result| Store
    SM --> A1
    SM --> A2
    A2 --> GE
    GE --> Inv
```

## 5. Component model

| Component | Responsibility | Talks to |
|-----------|----------------|----------|
| FastAPI app | HTTP edge: validation, enqueue, status, health, metrics | Queue, Store |
| Ingestion queue | Bounded, non-blocking buffer with explicit backpressure | API (in), Workers (out) |
| Worker pool | N long-lived consumers; persist transitions; record metrics | Queue, State machine, Store, Metrics |
| State machine | Drives the A to B loop; tracks attempts; enforces the cap | Agent A, Agent B |
| Agent A | Policy: build prompt, call LLM behind a timeout, parse reply | LLM seam, Grounding extractor |
| LLM seam | Swappable `LLMClient` Protocol; deterministic/stochastic mocks | (called by) Agent A |
| Agent B | Extracts claims, validates, builds correction payloads | Grounding engine |
| Grounding engine | Extractor + validator (exact factual, semantic referential) | Inventory, Similarity |
| Inventory | Authoritative product facts; exact + fuzzy resolution | (read by) validator, LLM mock |
| Task store | Concurrency-safe, bounded status/result map | API, Workers |
| Metrics registry | Sliding-window eval rates and latency percentiles | Workers, API |

## 6. Request lifecycle (data flow)

A submitted query is accepted immediately (HTTP 202) and processed
asynchronously. The client polls for the terminal result.

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant API as FastAPI
    participant Q as IngestionQueue
    participant W as Worker
    participant SM as StateMachine
    participant S as TaskStore

    C->>API: POST /queries {text}
    API->>API: mint task_id (server-side)
    API->>S: upsert(PENDING)
    API->>Q: enqueue(query)
    alt queue saturated
        Q-->>API: QueueFullError
        API->>S: delete(task_id)  (no orphan)
        API-->>C: 503 Service Unavailable
    else accepted
        API-->>C: 202 {task_id, PENDING}
    end

    W->>Q: dequeue()
    W->>S: upsert(PROCESSING)
    W->>SM: process_query(query)
    SM-->>W: TaskResult (COMPLETED | HUMAN_INTERVENTION)
    W->>S: upsert(terminal result)
    Note over W,S: on unexpected error -> upsert(FAILED)

    C->>API: GET /queries/{task_id}
    API->>S: get(task_id)
    S-->>API: TaskResult
    API-->>C: 200 result (or 404)
```

Key properties:

- The `task_id` is minted server-side, never trusted from the client body.
- `PENDING` is written before the enqueue so the in-flight transition is
  race-free; if the queue is full, the record is rolled back so a shed request
  leaves no orphan entry.
- Every transition (`PENDING` to `PROCESSING` to terminal) is persisted, so the
  status is observable by polling at any point.

## 7. Grounding context flow (AI loop)

Within `process_query`, each attempt is one full Agent A draft plus one Agent B
verdict. The grounding judge is authoritative: Agent A never finalizes a
response that has not passed.

```mermaid
graph TD
    Q["UserQuery text"] --> A["Agent A draft recommendation"]
    A --> EX["Extractor parse claims from raw_text"]
    EX --> V{Valid}
    V -->|valid| DONE["COMPLETED final response"]
    V -->|violations| CORR["build correction"]
    CORR -->|attempts remain| A
    CORR -->|cap reached| HI["HUMAN_INTERVENTION"]
    INV["MOCK_INVENTORY"] --> V
```

Notable design point: Agent B re-extracts facts from Agent A's `raw_text` rather
than trusting the structured `facts` field on the handoff. This validates what
the model actually "said," which is the realistic grounding posture even though
the mock keeps the two in sync.

## 8. State machine

```mermaid
graph TD
    START((start)) -->|accepted by API| PENDING
    PENDING -->|worker dequeues| PROCESSING
    PROCESSING -->|Agent B verdict PASS| COMPLETED
    PROCESSING -->|3 consecutive failures| HUMAN_INTERVENTION
    PROCESSING -->|unexpected error| FAILED
    COMPLETED --> ENDS((end))
    HUMAN_INTERVENTION --> ENDS
    FAILED --> ENDS
```

**Attempt rule.** The loop runs for `attempt in 1..max_healing_attempts`
(default 3). A passing verdict ends the loop as `COMPLETED`. A failing verdict
builds a correction and feeds it (with the prior facts) into the next attempt.
If all attempts fail, the task is routed to `HUMAN_INTERVENTION` with
`routed_to_human = True` and the full `evaluation_history` retained.

`FAILED` is distinct from `HUMAN_INTERVENTION`: the former is an unexpected
processing error caught by the worker (a definitive terminal state instead of a
stranded task); the latter is the designed give-up after exhausting self-healing.

## 9. Module reference

| Module | Purpose |
|--------|---------|
| [`src/main.py`](../src/main.py) | App factory and async lifespan; wires queue, store, worker pool |
| [`src/config.py`](../src/config.py) | `Settings` (env-overridable): workers, queue size, attempt cap, query length, latency |
| [`src/logging_config.py`](../src/logging_config.py) | Non-destructive structured JSON logging; routes uvicorn loggers through root |
| [`src/models/schemas.py`](../src/models/schemas.py) | All Pydantic boundary models |
| [`src/inventory/data.py`](../src/inventory/data.py) | `MOCK_INVENTORY` + O(1) lookup helpers (`get_by_id`, `get_by_name`, `resolve`) |
| [`src/grounding/extractor.py`](../src/grounding/extractor.py) | JSON-first claim extraction with regex fallback |
| [`src/grounding/validator.py`](../src/grounding/validator.py) | Per-field validation: exact factual, semantic referential |
| [`src/grounding/similarity.py`](../src/grounding/similarity.py) | rapidfuzz name matching (threshold + coverage) and color synonyms |
| [`src/grounding/color_synonyms.json`](../src/grounding/color_synonyms.json) | File-driven color synonym map |
| [`src/agents/llm.py`](../src/agents/llm.py) | `LLMClient` Protocol + `DeterministicMockLLM` / `StochasticMockLLM` + `build_llm` |
| [`src/agents/personal_shopper.py`](../src/agents/personal_shopper.py) | Agent A: prompt construction, LLM call (timeout), reply parsing |
| [`src/agents/grounding_judge.py`](../src/agents/grounding_judge.py) | Agent B: `judge()` + `build_correction()` |
| [`src/state/machine.py`](../src/state/machine.py) | `process_query`: the self-healing loop and cap (LLM injected) |
| [`src/metrics.py`](../src/metrics.py) | `MetricsRegistry`: sliding-window eval rates and latency |
| [`src/store/task_store.py`](../src/store/task_store.py) | Lock-guarded, bounded `TaskStore` (cap + terminal eviction) |
| [`src/ingestion/queue.py`](../src/ingestion/queue.py) | `IngestionQueue` wrapper with `QueueFullError` backpressure |
| [`src/workers/processor.py`](../src/workers/processor.py) | `WorkerPool` lifecycle and per-task error isolation |
| [`src/api/routes.py`](../src/api/routes.py) | HTTP routes |
| [`src/api/dependencies.py`](../src/api/dependencies.py) | FastAPI dependency accessors for queue and store |

## 10. Schema reference

All cross-boundary data is a Pydantic v2 model ([`src/models/schemas.py`](../src/models/schemas.py)).

| Model | Role |
|-------|------|
| `Product` | Immutable (`frozen`) inventory record: id, name, brand, price (`Decimal`), color, in_stock |
| `QuerySubmission` | HTTP request body. Only `text` (length-validated). Extra fields ignored, so a client-supplied `task_id` is dropped |
| `UserQuery` | Internal query with server-minted `task_id` (`uuid4`) |
| `ExtractedFacts` | Claims parsed from Agent A output; every field optional (`None` means "not claimed") |
| `AgentAResponse` | Agent A handoff: `raw_text`, `facts`, `attempt_number` |
| `Violation` | One discrepancy: `field`, `claimed`, `expected`, `message` |
| `GroundingStatus` | `PASS` or `HALLUCINATION_REGRESSION` |
| `GroundingEvaluation` | Agent B verdict: `is_valid`, `status`, `violations`, `attempt_number` |
| `CorrectionPayload` | Self-healing handoff back to Agent A: `violations` + `instructions` |
| `TaskStatus` | `PENDING`, `PROCESSING`, `COMPLETED`, `HUMAN_INTERVENTION`, `FAILED` |
| `TaskResult` | Persisted, pollable outcome: status, attempts, final response, evaluation history, `routed_to_human` |
| `SubmitResponse` | Immediate POST response: `task_id`, `status` |

Money is modeled as `Decimal` end to end. Validation uses value-based equality,
so `2450` and `2450.00` compare equal and never produce a false violation.

## 11. API reference

| Method | Path | Request | Success | Errors |
|--------|------|---------|---------|--------|
| GET | `/health` | none | `200 {"status":"ok"}` | none |
| GET | `/metrics` | none | `200 {"tasks_by_status": {...}}` | none |
| POST | `/queries` | `{"text": str}` | `202 {task_id, status:"PENDING"}` | `422` invalid body, `503` queue full |
| GET | `/queries/{task_id}` | path uuid | `200 TaskResult` | `404` unknown task |

Validation: `text` must be 1..`MAX_QUERY_LENGTH` characters. Backpressure
returns `503` and leaves no orphan record.

## 12. Grounding engine design

Two deterministic stages, both pure functions:

**Extractor** ([`src/grounding/extractor.py`](../src/grounding/extractor.py)).
Parses Agent A's reply, preferring a fenced JSON block (the precise path). If
the block is missing or malformed, it falls back to regex scanning (product id,
price, stock keywords) so the judge still receives whatever can be recovered
rather than silently passing an unparseable response. Values are normalized
(`Decimal` for price, tri-state bool for stock).

**Validator** ([`src/grounding/validator.py`](../src/grounding/validator.py)).
Resolves the referenced product, then compares each claimed field to the
authoritative record. The validation deliberately splits into two kinds of
grounding:

- **Factual (exact):** price uses value-based `Decimal` equality; product id and
  in_stock use exact equality. These must never blur, so there is no fuzz here.
- **Referential (semantic):** which product is meant, and how a color is named,
  are where a real model legitimately paraphrases:
  - product name resolves by id, then exact normalized name, then a strict fuzzy
    match (rapidfuzz `token_set_ratio` >= threshold *and* >= 50% canonical-token
    coverage, so "silk trench coat" resolves the trench coat but "coat" alone
    does not). See [`similarity.py`](../src/grounding/similarity.py).
  - color accepts the canonical value or a known synonym from a small,
    file-driven map ("Black" for "Noir"); anything else is a violation.

Each discrepancy becomes one `Violation`. A non-empty list yields
`HALLUCINATION_REGRESSION`; an empty list yields `PASS`. Only claimed fields are
checked, so partial responses are graded only on what they assert. No embeddings
or ML runtime are used, so grounding stays deterministic and cheap.

## 13. LLM seam

Generation lives behind a Protocol so the model is swappable
([`src/agents/llm.py`](../src/agents/llm.py)):

```python
class LLMClient(Protocol):
    async def generate(self, prompt: str, *, timeout_s: float | None = None) -> str: ...
```

- Agent A is the **policy**: build a prompt (query + correction context), call the
  injected client inside `asyncio.wait_for` (the single place to add timeouts,
  retries, or a circuit breaker for a real model), and parse the reply.
- Backends today are local and reproducible: `DeterministicMockLLM` and
  `StochasticMockLLM`. A real `AnthropicClient` / `OpenAIClient` would implement
  the same Protocol and be injected via the lifespan; Agent B and the state
  machine would not change.
- `build_llm()` selects the backend from config; the worker pool receives the one
  instance and passes it into `process_query`. Direct callers and unit tests fall
  back to a default deterministic client.

## 14. Self-healing design

The correction loop is driven by violation **content**, not merely the presence
of a correction, and the correction now flows through the prompt the way a real
model would consume it:

- On failure, Agent B's `build_correction` packages the per-field violations
  (each with its `expected` value) plus a human-readable instruction string.
- Agent A embeds the previous answer, the expected values, and the instructions
  into the retry prompt. The mock LLM reads those *expected values from the
  prompt* (not from the inventory) and applies them. This is the honest
  simulation of "the judge's correction steers the model back to ground."
- The state machine threads `previous_facts` between attempts so corrections
  accumulate across rounds.

Mock modes (selected by a `mode=` hint in the query text) exercise each path:

| Mode | Behavior |
|------|----------|
| none / `valid` | Grounded; completes attempt 1 |
| `bad_price` | Wrong price, then self-corrects; completes attempt 2 |
| `bad_stock` | Claims an out-of-stock item is available, then self-corrects |
| `bad_color` | Wrong color, then self-corrects |
| `partial` | Two wrong fields; deterministic mock fixes one cited fix per round; completes attempt 3 |
| `flaky` | Two wrong fields; stochastic mock complies per cited fix by probability |
| `stubborn` | Always hallucinates; trips `HUMAN_INTERVENTION` after 3 attempts |

`partial` proves multi-round, content-driven correction short of human
intervention; `flaky` + `StochasticMockLLM` make self-heal *yield* measurable;
`stubborn` proves the hard cap.

## 15. Concurrency and task-safety model

- **Single event loop, N cooperative workers.** Workers are `asyncio.Task`s
  started in the app lifespan, each looping on `queue.dequeue()`.
- **No shared mutable state across tasks** except the queue and the store. The
  inventory indexes are read-only and built once at import. Each `process_query`
  call works on its own local `TaskResult`.
- **The store is serialized** with a single `asyncio.Lock`; values are treated as
  immutable snapshots that callers replace rather than mutate in place.
- **Backpressure** is explicit: the queue is bounded, and `put_nowait` raising
  `QueueFull` is surfaced as a `503` instead of growing memory unbounded.
- **Graceful shutdown** does a bounded `queue.join()` to let in-flight work
  finish before cancelling workers, guarded by a timeout so a wedged task cannot
  hang teardown.

The result is "no cross-task contamination" by construction, which the
concurrency test verifies under mixed valid / self-heal / human-intervention
loads.

## 16. Error handling and terminal states

Three classes of failure are handled explicitly:

1. **Validation failure (expected).** Surfaced as `422` at the HTTP edge by
   Pydantic before anything is enqueued.
2. **Backpressure (expected).** `503` with no orphan record left behind.
3. **Unexpected processing error.** Caught per task in the worker. The task is
   recorded as `FAILED` (a definitive terminal state) and the worker continues;
   one task's failure never takes down the pool. `CancelledError` is re-raised so
   shutdown still works.

This closes the gap where an unexpected error would otherwise leave a task
stranded in `PENDING`/`PROCESSING` forever.

## 17. Observability

- **Structured logging** ([`src/logging_config.py`](../src/logging_config.py)):
  single-line JSON with `level`, `logger`, `message`, plus any `extra` fields.
  Configuration is non-destructive and idempotent, and routes uvicorn's own
  loggers through the root handler so access and error logs share the format.
- **Correlation**: the worker binds the `task_id` into a `contextvars.ContextVar`
  for the duration of processing, and a logging filter injects it onto every
  record. Any nested log (agents, grounding) is correlated without threading
  `extra={"task_id": ...}` through every call; explicit values are not overwritten.
- **Metrics**: `GET /metrics` returns live task counts by status, current queue
  depth, and a sliding-window `eval` block ([`src/metrics.py`](../src/metrics.py)):
  `hallucination_rate`, `self_heal_yield`, `human_intervention_rate`,
  `failure_rate`, and latency `p50`/`p95`. Workers record each outcome with its
  processing latency; the window is bounded (`METRICS_WINDOW`).
- **Audit trail**: every `TaskResult` carries the complete `evaluation_history`,
  so each attempt's verdict and violations are inspectable after the fact.

## 18. Security

Prototype-appropriate, secure-by-default at the edges:

- **Input validation**: all request bodies are Pydantic-validated; `text` has a
  length bound.
- **No client-controlled identity**: `task_id` is always minted server-side, so
  a client cannot spoof or collide with another task's id.
- **No secrets**: nothing is hardcoded or logged; configuration is via env only.
- **No code execution**: the mock LLM is pure local generation.
- **Least privilege in the image**: the container runs as a non-root user.

Out of scope (documented): authentication, authorization, rate limiting, and TLS
termination, which would be provided by the surrounding platform.

## 19. Configuration

Environment-overridable settings ([`src/config.py`](../src/config.py)):

| Variable | Default | Meaning |
|----------|---------|---------|
| `WORKER_COUNT` | 4 | Concurrent worker tasks |
| `QUEUE_MAX_SIZE` | 100 | Max pending queries before `503` |
| `MAX_HEALING_ATTEMPTS` | 3 | Self-healing attempts before human routing |
| `MAX_QUERY_LENGTH` | 2000 | Max accepted query length (enforced in the request model) |
| `MAX_RESULTS` | 10000 | Task-store cap; oldest terminal entries evicted past it |
| `LLM_MODE` | deterministic | LLM backend: `deterministic` or `stochastic` |
| `LLM_COMPLIANCE_RATE` | 0.6 | Stochastic: P(comply) per cited fix on retry |
| `LLM_SEED` | 1234 | Stochastic RNG seed (reproducibility) |
| `LLM_TIMEOUT_SECONDS` | 10.0 | Per-call LLM timeout (`asyncio.wait_for`) |
| `AGENT_LATENCY_SECONDS` | 0.02 | Simulated LLM latency per attempt |
| `NAME_SIMILARITY_THRESHOLD` | 85.0 | rapidfuzz token-set score to accept a name paraphrase |
| `NAME_TOKEN_COVERAGE` | 0.5 | Min fraction of canonical name tokens a paraphrase must cover |
| `METRICS_WINDOW` | 1000 | Sliding-window size for eval rates |

## 20. Scalability and extension path

| Concern | Today | Extension |
|---------|-------|-----------|
| Horizontal scale | One worker pool in one process | Replace `asyncio.Queue` with Redis/SQS; run multiple replicas |
| Durability | In-memory store | Postgres/Redis-backed store and result cache |
| Backpressure | Bounded queue + `503` | Autoscale workers on queue depth |
| Human intervention | Terminal state + flag + logs | Dedicated dead-letter queue and operator UI |
| Real LLM | Mock behind the `LLMClient` seam | Inject an Anthropic/OpenAI client implementing the same Protocol |
| Grounding | Exact factual + rapidfuzz referential | Add embedding similarity as a third tier behind the same interface |
| Resilience | `asyncio.wait_for` timeout at the seam | Add retries / circuit breaker / cost telemetry at the same point |

The seams are placed so each of these is a localized change behind an existing
interface rather than a rewrite.

## 21. Deployment

Multi-stage [`Dockerfile`](../Dockerfile):

- `base` installs the project and prepares the source. `README.md` is copied
  before install because the package metadata references it.
- `runtime` is the lean production image (no test dependencies), runs as a
  non-root user, and starts uvicorn.
- `test` adds dev dependencies and runs `pytest`.

[`docker-compose.yml`](../docker-compose.yml) defines two services:

- `app` (target `runtime`) with a container `healthcheck` against `/health`.
- `test` (target `test`) to run the suite.

```bash
# Run the service
docker compose up --build app

# Run the tests in their own image
docker compose run --rm test
```

Dependencies are pinned in [`pyproject.toml`](../pyproject.toml) for reproducible
builds (a lockfile would be the next step to pin transitives as well).

## 22. Testing strategy

54 tests; `asyncio_mode = auto` with a function-scoped fixture loop.

| Area | Tests |
|------|-------|
| End to end (HTTP) | health, success, self-heal, human intervention, 404, concurrency without contamination |
| Grounding | JSON extraction, regex fallback, malformed + truncated JSON recovery, pass/price/stock/unknown-product validation, judge interception, content-driven correction |
| Semantic grounding | paraphrase resolution, symmetric + non-merging color synonyms, single-token rejection, factual fields stay exact |
| State machine | self-heal on retry, human intervention after 3, custom cap, first-attempt success, multi-round `partial` |
| LLM seam | Protocol conformance, `build_llm` mode selection, custom-client injection, layered timeout (mock honors `timeout_s` + outer backstop) |
| Eval metrics | self-heal yield at full / zero / partial stochastic compliance, empty snapshot, `/metrics` eval + queue depth |
| Store & logging | bounded eviction (terminal first, live retained), contextvar correlation injected/cleared/not-overwritten |
| API robustness | `503` with no orphan, `/metrics`, `FAILED` on worker error, `422` empty/over-length, server-side id minting |
| Load | 200 queries across a worker pool: no 503 below capacity, all terminal, bounded p95 latency |

Critical paths (state machine, grounding validator, LLM seam) are exercised both
in isolation and end to end through the FastAPI layer.

## 23. Key design decisions and trade-offs

- **Raw asyncio over an orchestration library.** Required by the brief, and it
  keeps the state machine explicit and auditable.
- **Re-extract from `raw_text` in the judge.** Validates what the model "said"
  rather than a trusted side channel; slightly redundant with the mock but the
  correct posture for a real LLM.
- **Content-driven self-healing.** The correction loop consumes the violation
  list, not just its presence, so the mock demonstrates the actual capability
  under evaluation and enables a genuine multi-round test.
- **`Decimal` with value equality.** Avoids float drift and false price
  violations from differing decimal places.
- **Persist every transition, including `PROCESSING` and `FAILED`.** Makes status
  honestly observable and prevents stranded tasks, at the cost of a couple of
  extra store writes per task.
- **Server-side `task_id` only.** Trades a small bit of client flexibility for a
  meaningful input-boundary guarantee.
- **In-memory store and queue.** Matches the scope; the trade-off is no
  durability across restarts, which is acceptable for a sandbox and called out
  below.

## 24. Known limitations and future work

- **No persistence.** Tasks and results live in memory; a restart drops them. The
  store is bounded (oldest terminal entries evicted) so memory is capped, but it
  is not durable.
- **Single process.** The `asyncio.Queue` does not cross process boundaries;
  multi-replica scale needs an external broker.
- **Mock LLM only.** The `LLMClient` seam is in place and a real client would drop
  in behind it, but no real provider client ships here. Resilience at the seam is
  currently just a timeout; retries / circuit breaker / cost telemetry are future
  work.
- **Referential grounding is lexical.** rapidfuzz handles paraphrases and a curated
  color synonym map handles common cases, but it is not semantic embedding match;
  truly novel phrasings would still miss. Embeddings would slot in as a third tier.
- **No rate limiting or auth.** Assumed to be provided by the platform edge.
- **Package import name.** Modules import under the `src.` namespace, which is
  conventional for this layout but would be renamed to a distinct package for a
  library distribution.

### Future work (when a real client or real scale arrives)

These are deliberately deferred. Each has an obvious home in the existing seams,
and building it now against a mock would be speculative; the trigger for each is
noted so it gets added when it actually pays off.

1. **Retry + circuit breaker around `client.generate`.** Trigger: a real LLM
   client lands. Home: the `asyncio.wait_for` site in Agent A. Add transient
   retry with jitter and an open/half-open/closed breaker so a flaky or degraded
   provider degrades gracefully instead of failing every task.
2. **Token / cost telemetry.** Trigger: a real client that reports token usage.
   Home: `MetricsRegistry`, alongside latency. The eval surface is already shaped
   for per-task counters; add input/output tokens and cost.
3. **Threshold calibration.** Trigger: any labeled traffic. `name_similarity_threshold`
   and `name_token_coverage` are hand-tuned heuristics (flagged in `config.py`);
   derive them from a labeled eval set rather than shipping a guess.
4. **Idempotency key on `POST /queries`.** Trigger: a client that retries on
   transport errors. Accept an idempotency key and dedupe so a retried submit
   maps to the same task instead of creating a duplicate.
5. **Incremental status counters.** Trigger: raising `MAX_RESULTS` substantially.
   `count_by_status` scans the store (O(store size)); maintain counters on each
   transition (and on eviction) instead.
6. **Durable store and cross-process queue.** Trigger: multi-replica scale.
   Replace the in-memory store with Postgres/Redis and the `asyncio.Queue` with a
   broker (Redis/SQS); both sit behind existing interfaces.
7. **Embedding-based referential grounding.** Trigger: paraphrases that lexical
   matching misses. Add embedding similarity as a third tier behind the same
   `similarity` interface, keeping factual fields exact.
</content>
