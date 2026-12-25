"""Runtime configuration, from environment variables with CLI overrides.

Switching the model provider or the Ollama host is a one-line change:

- ``MODEL_PROVIDER``: ``fake`` (default, offline) or ``ollama``
- ``OLLAMA_BASE_URL``: e.g. ``http://<host>:11434`` for any Ollama server
  on your own network (a Mac, a GPU PC, or localhost)
- ``MODEL_NAME``: e.g. ``qwen3-vl:8b-instruct``
- ``CHECKPOINT_BACKEND``: ``sqlite`` (default) or ``postgres``
- ``POSTGRES_DSN``: connection string for the Postgres checkpointer

No secrets live in this repository: every value above comes from the
environment. See ``.env.example`` for placeholder values.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from multiagent_platform.models import FakeModelAdapter, ModelAdapter
from multiagent_platform.ollama import OllamaAdapter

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
    )


def build_adapter(settings: Settings) -> ModelAdapter:
    """Create the model adapter named by ``settings.provider``."""
    if settings.provider == "fake":
        return FakeModelAdapter()
    if settings.provider == "ollama":
        return OllamaAdapter(base_url=settings.ollama_base_url, model=settings.model_name)
    raise ValueError(f"Unknown MODEL_PROVIDER: {settings.provider!r} (use 'fake' or 'ollama')")
