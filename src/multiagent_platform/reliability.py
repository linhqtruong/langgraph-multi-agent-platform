"""Reliability primitives: run budgets and the transient-retry policy.

Stage 4 turns the workflow's reliability rules into small, documented,
independently testable units:

- :class:`Budgets` — the per-run limits (tokens, steps, wall-clock seconds,
  critic revision rounds). The supervisor checks them at every visit, so an
  exhausted budget stops the run with an explicit ``budget_exceeded``
  terminal status instead of a hang or a silent truncation.
- :class:`RetryPolicy` + :func:`call_with_retry` — bounded retries with
  exponential backoff for *transient* failures only (timeouts, transport
  errors, HTTP 5xx). Deterministic failures — schema validation, allowlist
  denials, HTTP 4xx — are never retried: retrying them cannot help and only
  hides the real error.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TypeVar

import httpx

from multiagent_platform.state import MAX_REVISIONS
from multiagent_platform.tools import TransientToolError

T = TypeVar("T")


@dataclass(frozen=True)
class Budgets:
    """Per-run limits, checked by the supervisor at every visit."""

    max_tokens: int = 20_000
    max_steps: int = 50
    max_seconds: float = 600.0
    max_revisions: int = MAX_REVISIONS

    def check(self, *, tokens_used: int, steps_used: int, elapsed_seconds: float) -> str | None:
        """Return a description of the first exceeded budget, or ``None``."""
        if tokens_used > self.max_tokens:
            return f"tokens (limit {self.max_tokens}, used {tokens_used})"
        if steps_used > self.max_steps:
            return f"steps (limit {self.max_steps}, used {steps_used})"
        if elapsed_seconds > self.max_seconds:
            return f"wall_clock (limit {self.max_seconds:g}s, elapsed {elapsed_seconds:.2f}s)"
        return None


def is_transient_error(exc: BaseException) -> bool:
    """Return True when retrying after ``exc`` could plausibly succeed."""
    if isinstance(exc, BaseExceptionGroup):
        return any(is_transient_error(item) for item in exc.exceptions)
    if isinstance(exc, TransientToolError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500
    if isinstance(exc, httpx.TransportError):
        # Covers timeouts, connect errors, and other transport failures.
        return True
    return isinstance(exc, (TimeoutError, ConnectionError))


@dataclass(frozen=True)
class RetryPolicy:
    """Bounded retries with exponential backoff for transient failures."""

    max_attempts: int = 3
    base_delay_seconds: float = 0.5
    max_delay_seconds: float = 8.0
    backoff_multiplier: float = 2.0

    def delay_for(self, failures: int) -> float:
        """Backoff delay after ``failures`` consecutive failures (1-based)."""
        return min(
            self.max_delay_seconds,
            self.base_delay_seconds * self.backoff_multiplier ** (failures - 1),
        )


DEFAULT_RETRY_POLICY = RetryPolicy()
"""The policy nodes use when no explicit policy is configured."""


def call_with_retry(
    fn: Callable[[], T],
    policy: RetryPolicy = DEFAULT_RETRY_POLICY,
    *,
    on_retry: Callable[[int, BaseException, float], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call ``fn``, retrying transient failures per ``policy``.

    ``on_retry`` (when given) is called after each failed attempt that will
    be retried, with the failure count, the exception, and the delay — this
    is how retry attempts land in the run trace. Non-transient failures and
    the final attempt's failure are re-raised unchanged.
    """
    failures = 0
    while True:
        try:
            return fn()
        except Exception as exc:
            failures += 1
            if failures >= policy.max_attempts or not is_transient_error(exc):
                raise
            delay = policy.delay_for(failures)
            if on_retry is not None:
                on_retry(failures, exc, delay)
            sleep(delay)
