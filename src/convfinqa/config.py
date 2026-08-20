"""Runtime settings, loaded from the environment and the repo-root ``.env`` file.

Copy ``.env.example`` to ``.env`` and fill in keys — nothing is hardcoded or
committed. 

Provider credentials: PydanticAI reads ``ANTHROPIC_API_KEY`` / ``OPENAI_API_KEY``
etc. directly from the environment for ``provider:model`` strings; ``API_KEY``
and ``BASE_URL`` are only for custom OpenAI-compatible endpoints (vLLM, Ollama,
DeepSeek).
"""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All runtime configuration."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Model (PydanticAI identifier) ---
    # "anthropic:claude-sonnet-5", "openai:gpt-5.2", "test" (key-free), or a
    # served model name when base_url points at an OpenAI-compatible endpoint.
    model: str = "anthropic:claude-sonnet-5"
    base_url: str | None = None
    api_key: str = ""  # bearer token for base_url endpoints only

    # --- Prompting ---
    prompt_version: str = "v1"  # must exist in src/convfinqa/prompts/system/

    # --- Structured output mechanism ---
    # "auto": tool-based for OpenAI/Anthropic; prompted for DeepSeek (its
    # thinking mode rejects forced tool_choice). Override: tool|native|prompted.
    output_mode: str = "auto"

    # --- Agent limits ---
    output_retries: int = 1  # validation-driven re-asks for the structured answer
    request_limit: int = 12  # cap on LLM round-trips per turn

    # --- Resilience (turn-level retry on 429/5xx/timeouts) ---
    retry_max_attempts: int = 5
    retry_base_delay_s: float = 2.0
    retry_max_delay_s: float = 60.0
    # Per-request timeout: without this, a stalled provider connection hangs
    # indefinitely instead of raising so the retry/backoff above can act.
    request_timeout_s: float = 300.0

    # --- Evaluation ---
    rel_tol: float = 0.005
    abs_tol: float = 1e-4
    sample_seed: int = 42
    # Backoff absorbs bursty 429s; sustained 429s mean the provider's
    # tokens-per-minute ceiling 
    eval_concurrency: int = 3
    results_dir: Path = Path("results")
    # Drawn from train (document-disjoint from dev) so the dev split stays
    # untouched for final reported numbers.
    golden_path: Path = Path("data/golden/golden_train_golden_v1.json")

    # --- Data ---
    dataset_path: Path = Path("data/convfinqa_dataset.json")

    # --- Observability ---
    log_level: str = "INFO"
    tracing_enabled: bool = False  # OTel spans per agent run / model request / tool call
    otel_endpoint: str | None = None  # OTLP/HTTP collector; None -> OTEL_* env defaults
    logfire_enabled: bool = False  # with tracing_enabled: use Logfire as the backend


def get_settings() -> Settings:
    """Build settings from the environment / .env.

    load_dotenv() exports .env values into os.environ first, so libraries
    that read env vars directly (PydanticAI providers) also see them.
    """
    load_dotenv()
    return Settings()
