"""Runtime configuration, from environment variables with CLI overrides.

Switching the model provider or the Ollama host is a one-line change:

- ``MODEL_PROVIDER``: ``fake`` (default, offline) or ``ollama``
- ``OLLAMA_BASE_URL``: e.g. ``http://<host>:11434`` for any Ollama server
  on your own network (a Mac, a GPU PC, or localhost)
- ``MODEL_NAME``: e.g. ``qwen3-vl:8b-instruct``
- ``CHECKPOINT_BACKEND``: ``sqlite`` (default) or ``postgres``
- ``POSTGRES_DSN``: connection string for the Postgres checkpointer
- ``BUDGET_MAX_TOKENS`` / ``BUDGET_MAX_STEPS`` / ``BUDGET_MAX_SECONDS`` /
  ``BUDGET_MAX_REVISIONS``: the Stage 4 per-run budgets (see
  :mod:`multiagent_platform.reliability`)

No secrets live in this repository: every value above comes from the
environment. See ``.env.example`` for placeholder values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from multiagent_platform.models import FakeModelAdapter, ModelAdapter
from multiagent_platform.ollama import OllamaAdapter
from multiagent_platform.reliability import Budgets
from multiagent_platform.state import MAX_REVISIONS

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL_NAME = "qwen3-vl:8b-instruct"


@dataclass(frozen=True)
class Settings:
    """Resolved runtime settings for one run."""

    provider: str = "fake"
    ollama_base_url: str = DEFAULT_OLLAMA_BASE_URL
    model_name: str = DEFAULT_MODEL_NAME
    checkpoint_backend: str = "sqlite"
    postgres_dsn: str = "postgresql://multiagent@localhost:5432/multiagent"
    budget_max_tokens: int = 20_000
    budget_max_steps: int = 50
    budget_max_seconds: float = 600.0
    budget_max_revisions: int = MAX_REVISIONS


def settings_from_env(env: dict[str, str] | None = None) -> Settings:
    """Build :class:`Settings` from ``env`` (defaults to ``os.environ``)."""
    source = os.environ if env is None else env
    defaults = Settings()
    return Settings(
        provider=source.get("MODEL_PROVIDER", defaults.provider),
        ollama_base_url=source.get("OLLAMA_BASE_URL", defaults.ollama_base_url),
        model_name=source.get("MODEL_NAME", defaults.model_name),
        checkpoint_backend=source.get("CHECKPOINT_BACKEND", defaults.checkpoint_backend),
        postgres_dsn=source.get("POSTGRES_DSN", defaults.postgres_dsn),
        budget_max_tokens=int(source.get("BUDGET_MAX_TOKENS", defaults.budget_max_tokens)),
        budget_max_steps=int(source.get("BUDGET_MAX_STEPS", defaults.budget_max_steps)),
        budget_max_seconds=float(source.get("BUDGET_MAX_SECONDS", defaults.budget_max_seconds)),
        budget_max_revisions=int(source.get("BUDGET_MAX_REVISIONS", defaults.budget_max_revisions)),
    )


def budgets_from_settings(settings: Settings) -> Budgets:
    """Build the run budgets described by ``settings``."""
    return Budgets(
        max_tokens=settings.budget_max_tokens,
        max_steps=settings.budget_max_steps,
        max_seconds=settings.budget_max_seconds,
        max_revisions=settings.budget_max_revisions,
    )


def build_adapter(settings: Settings) -> ModelAdapter:
    """Create the model adapter named by ``settings.provider``."""
    if settings.provider == "fake":
        return FakeModelAdapter()
    if settings.provider == "ollama":
        return OllamaAdapter(base_url=settings.ollama_base_url, model=settings.model_name)
    raise ValueError(f"Unknown MODEL_PROVIDER: {settings.provider!r} (use 'fake' or 'ollama')")
