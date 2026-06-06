"""Sliding-window evaluation metrics for the grounding pipeline.

This converts the sandbox from "demonstrates the loop" to "evaluates the loop":
it records the outcome of each processed task and exposes the rates a grounding
system is actually judged on (hallucination rate, self-heal yield, human-routing
rate) plus latency percentiles, over a bounded recent window.

Records are appended by workers and read on demand by the ``/metrics`` route.
Both run on the single event loop; ``deque`` append is atomic and ``snapshot``
copies before computing, so no lock is required.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from src.config import settings
from src.models.schemas import GroundingStatus, TaskResult, TaskStatus


@dataclass(frozen=True)
class _Record:
    status: str
    attempts: int
    had_hallucination: bool
    latency_ms: float


class MetricsRegistry:
    """Fixed-size sliding window of task outcomes with derived rates."""

    def __init__(self, window: int | None = None) -> None:
        self._records: deque[_Record] = deque(maxlen=window or settings.metrics_window)

    def record(self, result: TaskResult, latency_ms: float) -> None:
        """Record one terminal task outcome."""
        had_hallucination = any(
            e.status is GroundingStatus.HALLUCINATION_REGRESSION
            for e in result.evaluation_history
        )
        self._records.append(
            _Record(
                status=result.status.value,
                attempts=result.attempts,
                had_hallucination=had_hallucination,
                latency_ms=latency_ms,
            )
        )

    def snapshot(self) -> dict[str, object]:
        """Compute current rates and latency percentiles over the window."""
        records = list(self._records)
        total = len(records)
        if total == 0:
            return {"window": 0}

        completed = sum(r.status == TaskStatus.COMPLETED.value for r in records)
        human = sum(r.status == TaskStatus.HUMAN_INTERVENTION.value for r in records)
        failed = sum(r.status == TaskStatus.FAILED.value for r in records)
        hallucinated = sum(r.had_hallucination for r in records)
        healed = sum(
            r.had_hallucination and r.status == TaskStatus.COMPLETED.value for r in records
        )
        # Among tasks that erred and reached a recoverable verdict, how many healed.
        recoverable = healed + human

        latencies = sorted(r.latency_ms for r in records)

        def percentile(p: float) -> float:
            idx = min(len(latencies) - 1, int(round((p / 100) * (len(latencies) - 1))))
            return round(latencies[idx], 2)

        return {
            "window": total,
            "completed": completed,
            "human_intervention": human,
            "failed": failed,
            "hallucination_rate": round(hallucinated / total, 4),
            "self_heal_yield": round(healed / recoverable, 4) if recoverable else None,
            "human_intervention_rate": round(human / total, 4),
            "failure_rate": round(failed / total, 4),
            "latency_p50_ms": percentile(50),
            "latency_p95_ms": percentile(95),
        }
