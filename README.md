# VersAI Async Agentic Streaming & Grounding Sandbox

A minimal, production-grade async Python service that simulates VersAI's core
architecture: concurrent conversational query ingestion routed through a
self-correcting two-agent swarm with deterministic anti-hallucination guardrails
against a static luxury product inventory.

Built with raw `asyncio` (no LangChain / LangGraph), FastAPI, and Pydantic v2.

## Architecture

```
Client --POST /queries--> FastAPI --enqueue--> asyncio.Queue --> Worker Pool
                                                                      |
                                                              State Machine
                                                              /            \
                                          Agent A (Personal Shopper)   Agent B (Grounding Judge)
                                                              \            /
                                                          self-healing loop (max 3)
                                                                      |
                                                  COMPLETED  or  HUMAN_INTERVENTION
                                                                      |
                                          Client <--GET /queries/{id}-- Task Store
```

- **Ingestion layer** ([src/ingestion/queue.py](src/ingestion/queue.py)): non-blocking, bounded `asyncio.Queue` with explicit 503 backpressure.
- **Worker pool** ([src/workers/processor.py](src/workers/processor.py)): N cancellation-aware consumers started during app lifespan; record outcomes and latency to the metrics registry.
- **State machine** ([src/state/machine.py](src/state/machine.py)): runs the Agent A to Agent B loop, tracks attempts, and routes to human intervention after the configured cap.
- **LLM seam** ([src/agents/llm.py](src/agents/llm.py)): an `LLMClient` Protocol with reproducible `DeterministicMockLLM` / `StochasticMockLLM` backends, injected via the app lifespan. Swapping in a real model is a one-line change and never touches the judge.
- **Agent A** ([src/agents/personal_shopper.py](src/agents/personal_shopper.py)): the policy layer. Builds a prompt (including the judge's correction on a retry), calls the LLM behind an `asyncio.wait_for` timeout, and parses the reply.
- **Agent B** ([src/agents/grounding_judge.py](src/agents/grounding_judge.py)): extracts concrete claims and validates them against the inventory, emitting a `HALLUCINATION_REGRESSION` verdict with per-field violations.
- **Grounding engine** ([src/grounding/](src/grounding/)): JSON-first extractor with regex fallback; a validator that is exact on factual fields (price, id, stock) and semantic on referential fields (fuzzy product-name resolution via rapidfuzz, color synonyms).
- **Eval metrics** ([src/metrics.py](src/metrics.py)): sliding-window hallucination / self-heal / human-routing rates and latency percentiles, exposed on `/metrics`.

## State machine

```
PENDING -> PROCESSING -> COMPLETED                (Agent B verdict: PASS)
                      -> HUMAN_INTERVENTION        (3 consecutive failures)
                      -> FAILED                    (unexpected processing error)
```

Each transition is persisted to the task store, so `PROCESSING` is observable
via `GET /queries/{task_id}` while a worker is mid-flight. An unexpected error
during processing is caught per-task and recorded as `FAILED` rather than
leaving the task stranded.

## Mock LLM modes

Embed a hint in the query text to drive Agent A deterministically:

| Mode | Behavior |
|------|----------|
| (none) / `mode=valid` | Grounded response, completes on attempt 1 |
| `mode=bad_price` | Wrong price first; self-corrects on retry (completes attempt 2) |
| `mode=bad_stock` | Claims an out-of-stock item is available; self-corrects |
| `mode=bad_color` | Wrong color; self-corrects |
| `mode=partial` | Two wrong fields, fixes one cited violation per round; completes attempt 3 |
| `mode=flaky` | Two wrong fields; with the stochastic backend, complies per field by probability |
| `mode=stubborn` | Always hallucinates; trips human intervention after 3 attempts |

On a retry, the correction prompt carries the judge's per-field expected values
and instructions; the mock corrects from those (not by peeking at the inventory),
so the self-healing loop is driven by the judge's findings. Set
`LLM_MODE=stochastic` to have the model comply with each cited fix only
probabilistically (`LLM_COMPLIANCE_RATE`), which makes self-heal *yield*
measurable on `/metrics`.

## Grounding: factual vs referential

The validator separates two kinds of grounding:

- **Factual** (price, product id, stock): exact match only. These must never blur.
- **Referential** (which product, color naming): a strict semantic layer. Product
  names resolve via rapidfuzz token-set similarity with a coverage guard (so
  "silk trench coat" grounds to the Classic Silk Trench Coat, but "coat" alone
  does not), and colors accept a small file-driven synonym set ("Black" for
  "Noir"). No embeddings or ML runtime.

## Running with Docker Compose

Start the service:

```bash
docker compose up --build
```

Submit a query:

```bash
curl -X POST http://localhost:8000/queries \
  -H "Content-Type: application/json" \
  -d '{"text": "recommend a silk trench coat"}'
```

Poll the result (use the returned `task_id`):

```bash
curl http://localhost:8000/queries/<task_id>
```

Trigger the self-healing loop and human intervention:

```bash
curl -X POST http://localhost:8000/queries -H "Content-Type: application/json" \
  -d '{"text": "mode=stubborn recommend a coat"}'
```

## Running the tests

The suite uses `pytest` + `pytest-asyncio` and runs in a dedicated image stage
(the runtime image stays lean, with no test dependencies):

```bash
docker compose run --rm test
```

To run locally instead: `pip install -e ".[dev]" && pytest`.

Covered scenarios:

- Successful end-to-end async processing through the FastAPI layer.
- The grounding judge intercepting a hallucinated price and an out-of-stock claim.
- Self-healing correction succeeding on retry, including content-driven and
  multi-round (`partial`) correction.
- Infinite-loop protection tripping to `HUMAN_INTERVENTION` after 3 attempts.
- Concurrent queries processed without cross-task contamination.
- Failure paths: backpressure `503` (with no orphan task left behind), the
  `FAILED` terminal state on an unexpected worker error, input validation
  (`422`), and server-side task id minting.
- Extractor recovery from malformed and truncated JSON blocks.
- LLM seam: custom-client injection and the `asyncio.wait_for` timeout boundary.
- Semantic grounding: paraphrase resolution and color synonyms, with factual
  fields staying exact.
- Eval metrics: self-heal yield at full / zero / partial stochastic compliance.
- Bounded store eviction and context-bound log correlation.
- Throughput: 200 queries across a worker pool reaching terminal under bounded latency.

## API

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness probe |
| GET | `/metrics` | Task counts by status, queue depth, and sliding-window eval metrics |
| POST | `/queries` | Submit a query; returns `task_id` (202) |
| GET | `/queries/{task_id}` | Retrieve task status and result |

`/metrics` returns, for example:

```json
{
  "tasks_by_status": {"COMPLETED": 3, "HUMAN_INTERVENTION": 1},
  "queue_depth": 0,
  "eval": {
    "window": 4,
    "hallucination_rate": 0.5,
    "self_heal_yield": 0.5,
    "human_intervention_rate": 0.25,
    "failure_rate": 0.0,
    "latency_p50_ms": 21.4,
    "latency_p95_ms": 64.0
  }
}
```

## Configuration

Environment variables (see [src/config.py](src/config.py)):

| Variable | Default | Description |
|----------|---------|-------------|
| `WORKER_COUNT` | 4 | Number of concurrent workers |
| `QUEUE_MAX_SIZE` | 100 | Max pending queries before 503 |
| `MAX_HEALING_ATTEMPTS` | 3 | Self-healing attempts before human routing |
| `MAX_QUERY_LENGTH` | 2000 | Max accepted query length |
| `MAX_RESULTS` | 10000 | Task-store cap; oldest terminal entries evicted past it |
| `LLM_MODE` | deterministic | `deterministic` or `stochastic` LLM backend |
| `LLM_COMPLIANCE_RATE` | 0.6 | Stochastic: P(comply) per cited fix on retry |
| `LLM_SEED` | 1234 | Stochastic RNG seed (reproducibility) |
| `LLM_TIMEOUT_SECONDS` | 10.0 | Per-call LLM timeout (`asyncio.wait_for`) |
| `AGENT_LATENCY_SECONDS` | 0.02 | Simulated LLM latency |
| `NAME_SIMILARITY_THRESHOLD` | 85.0 | rapidfuzz token-set score to accept a name paraphrase |
| `NAME_TOKEN_COVERAGE` | 0.5 | Min fraction of canonical name tokens a paraphrase must cover |
| `METRICS_WINDOW` | 1000 | Sliding-window size for eval rates |
```
