"""Settings, read from ``CITEWELL_*`` environment variables or a ``.env`` file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="CITEWELL_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+asyncpg://citewell:citewell@localhost:5432/citewell"
    db_pool_size: int = 10

    # Files
    max_upload_bytes: int = 15 * 1024 * 1024
    max_unpacked_bytes: int = 60 * 1024 * 1024
    max_text_chars: int = 3_000_000
    max_pdf_pages: int = 500
    max_chunks: int = 5_000
    parse_timeout_s: float = 60.0
    parse_memory_bytes: int = 1024 * 1024 * 1024

    # Worker
    worker_poll_s: float = 1.0
    job_lease_s: float = 60.0
    job_max_attempts: int = 4
    job_backoff_s: float = 5.0

    # Embeddings. "e5" is the real model, "hashing" is a word-overlap stand-in.
    embedder: Literal["e5", "hashing"] = "e5"
    model_dir: Path = Path("models/multilingual-e5-small")
    embed_threads: int = 2

    # Retrieval
    candidates: int = 40
    top_k: int = 8

    # Answers. "stub" is an offline stand-in that quotes the best matching sentence.
    answers: Literal["claude", "stub"] = "claude"
    model: str = "claude-opus-5-6"
    effort: Literal["low", "medium", "high", "xhigh", "max"] = "medium"
    max_tokens: int = 16_000
    answer_timeout_s: float = 180.0
    # Let the API retry a declined request on the model it recommends (beta).
    refusal_fallback: bool = True

    # Per person and workspace, per minute
    requests_per_minute: int = Field(default=120, ge=1)
    questions_per_minute: int = Field(default=10, ge=1)

    # When set, GET /metrics needs "Authorization: Bearer <token>".
    metrics_token: SecretStr | None = None
    log_json: bool = True


@lru_cache
def get_settings() -> Settings:
    return Settings()
