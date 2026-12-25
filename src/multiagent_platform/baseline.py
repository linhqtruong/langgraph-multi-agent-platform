"""The single-agent baseline the multi-agent workflow is benchmarked against.

Stage 5 (SPEC.md section 9) requires the workflow to *earn* its complexity:
the same questions are run through one agent that does a single
retrieve-and-write pass — the shape of most LLM demos — and the two systems
are scored with identical scorers.

Fairness contract (also stated in ``evals/README.md``):

- **Same model.** The baseline receives the same
  :class:`~multiagent_platform.models.ModelAdapter` instance type as the
  workflow: the deterministic fake, or the same Ollama model on the same
  host.
- **Same corpus, same search tool.** Retrieval goes through the same tool
  gateway and the same ``search_corpus`` function, with the same result
  limit (4 notes). The baseline runs as the agent name ``baseline``, which
  the allowlist grants exactly ``search_corpus`` and ``read_note`` — the
  same tools the workflow's researcher may use.
- **Same output contract.** One ``compose`` call must produce the cited
  synthesis: every claim sentence carries a ``[note-id]`` citation, exactly
  the contract the analyst works under.
- **The asymmetry is the point.** The baseline has no supervisor, no
  critic, no revision loop, and no human approval gate. It also makes
  fewer model calls (search terms + one compose, versus plan + terms +
  compose + possible revisions), so it is expected to be cheaper and
  faster; the eval exists to measure whether the workflow's extra
  machinery buys measurably better output.
- **Budgets.** The baseline is a single pass, so the graph budgets do not
  apply directly; it is bounded by the same retrieval limit and by the
  adapter's own bounded output retries.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from multiagent_platform.models import ModelAdapter, ModelOutputError
from multiagent_platform.state import Evidence
from multiagent_platform.tools import ToolGateway

BASELINE_AGENT = "baseline"
"""Agent name the baseline uses at the tool gateway (see tools.AGENT_TOOLS)."""


@dataclass(frozen=True)
class BaselineResult:
    """The outcome of one baseline pass, shaped for the eval scorers."""

    status: str
    """``completed`` (a draft was produced, possibly empty) or ``error``."""

    final: str
    """The synthesis text; empty when the pass produced nothing."""

    evidence: list[Evidence] = field(default_factory=list)
    """Notes retrieved for the question, in retrieval order."""

    search_terms: list[str] = field(default_factory=list)
    """The retrieval terms the single agent used."""

    error: str = ""
    """Terminal reason when ``status`` is ``error``."""


def run_baseline(
    question: str,
    adapter: ModelAdapter,
    gateway: ToolGateway,
    *,
    search_limit: int = 4,
) -> BaselineResult:
    """Run one single-agent retrieve-and-write pass over ``question``.

    The pass is deliberately unremarkable: derive search terms, search
    once, compose once. A :class:`ModelOutputError` from the adapter (a
    real model that never produced a valid cited draft) ends the pass as
    ``error``; an empty evidence set composes to an empty synthesis,
    which the scorers read as an abstention.
    """
    terms = adapter.search_terms(question)
    evidence = gateway.search_corpus(BASELINE_AGENT, terms, limit=search_limit)
    try:
        draft = adapter.compose(question, evidence)
    except ModelOutputError as exc:
        return BaselineResult(
            status="error",
            final="",
            evidence=evidence,
            search_terms=terms,
            error=f"model_output: {exc}",
        )
    return BaselineResult(
        status="completed",
        final=draft,
        evidence=evidence,
        search_terms=terms,
    )
