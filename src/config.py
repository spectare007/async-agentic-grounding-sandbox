"""Application configuration loaded from the environment."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration with environment overrides.

    All values have sane defaults so the service runs without any setup, while
    deployments can tune concurrency and backpressure via environment variables.
    """

    model_config = SettingsConfigDict(env_prefix="", env_file=".env", extra="ignore")

    # Concurrency / ingestion
    worker_count: int = 4
    queue_max_size: int = 100
    max_healing_attempts: int = 3
    max_query_length: int = 2000

    # Task store retention (bounds memory under sustained load)
    max_results: int = 10_000

    # LLM seam
    llm_mode: str = "deterministic"  # "deterministic" | "stochastic"
    llm_compliance_rate: float = 0.6  # stochastic: P(comply) per cited field on retry
    llm_seed: int = 1234
    llm_timeout_seconds: float = 10.0
    agent_latency_seconds: float = 0.02  # simulated LLM latency

    # Referential grounding (rapidfuzz). Factual fields stay exact-match.
    # NOTE: these two are heuristics hand-tuned against inventory-name
    # paraphrases, not values learned from data. Calibrate them from a labeled
    # eval set before relying on them in production rather than shipping a guess.
    name_similarity_threshold: float = 85.0  # rapidfuzz token_set_ratio, 0..100
    name_token_coverage: float = 0.5  # min fraction of canonical name tokens covered

    # Observability
    metrics_window: int = 1000  # sliding window size for eval rates


settings = Settings()
