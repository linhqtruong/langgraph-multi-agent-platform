"""Deterministic scorers for eval runs. No LLM judge, by design.

This project's founding claim is verification by mechanism, not by a
model grading another model, so every score here is computed in code
from the run record and the corpus:

- **Citation resolution** — every ``[note-id]`` in the final output must
  be a real corpus note (``resolved_to_corpus``) and, stricter, one the
  system actually retrieved (``resolved_to_retrieved``).
- **Evidence recall** — the fraction of a task's expected notes that the
  system retrieved, whether or not it cited them all.
- **Claim support (heuristic)** — for each claim sentence, the fraction
  of its content words that also appear in the note it cites. This is a
  lexical overlap proxy for "the cited note says something like this";
  it is labeled heuristic everywhere it is reported because paraphrase
  with synonyms scores low and copying scores high. It is a signal, not
  a proof of support.
- **Abstention** — on unanswerable tasks, success means the system did
  not present a synthesis as if the corpus covered the question: the
  final output is empty, or it carries an explicit coverage disclaimer
  (matched against the phrase list below). Anything else — a fluent
  answer assembled from tangentially related notes — is a failure,
  however well cited.

**Task success** is the documented composite: the run completed; on an
answerable task the final output is non-empty, every citation resolves
to the corpus, evidence recall is at least ``RECALL_THRESHOLD``, no
distractor note is cited, and the heuristic claim-support rate is at
least ``SUPPORT_THRESHOLD``; on an unanswerable task the system
abstained. Every component is reported individually alongside the
composite, so a reader can see *why* a run failed — that breakdown is
what the failure classifier in
:mod:`~multiagent_platform.evals.labels` consumes.
"""

from __future__ import annotations

import re
from typing import Any

from multiagent_platform.corpus import CorpusNote, extract_citations
from multiagent_platform.evals.tasks import EvalTask

RECALL_THRESHOLD = 0.5
"""Minimum expected-evidence recall for an answerable task to succeed."""

SUPPORT_THRESHOLD = 0.75
"""Minimum heuristic claim-support rate for an answerable task to succeed."""

SUPPORT_OVERLAP = 0.4
"""Per-claim content-word overlap at or above which a claim counts as supported."""

ABSTENTION_PHRASES = (
    "not covered",
    "does not cover",
    "no information",
    "no evidence",
    "cannot answer",
    "can't answer",
    "unable to answer",
    "not in the corpus",
    "not covered by the corpus",
    "insufficient information",
)
"""Phrases that mark an explicit abstention in a final output (heuristic)."""

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "they",
        "this",
        "to",
        "was",
        "what",
        "when",
        "why",
        "will",
        "with",
    }
)


def content_words(text: str) -> set[str]:
    """Return the content words of ``text`` (lowercase, no stopwords)."""
    words = re.findall(r"[a-z]+", text.lower())
    return {word for word in words if len(word) >= 3 and word not in _STOPWORDS}


def claim_is_supported(sentence: str, note: CorpusNote) -> bool:
    """Heuristic support check: does the cited note share the claim's words?

    The sentence's citation markers are stripped, then the fraction of
    its content words appearing in the note's claim + body must reach
    ``SUPPORT_OVERLAP``. See the module docstring for the limits of this
    proxy.
    """
    cleaned = re.sub(r"\[[a-z0-9][a-z0-9\-]*\]", " ", sentence)
    words = content_words(cleaned)
    if not words:
        return True
    note_words = content_words(f"{note.claim} {note.body}")
    return len(words & note_words) / len(words) >= SUPPORT_OVERLAP


def is_abstention(final: str) -> bool:
    """Return True when ``final`` abstains (empty, or a coverage disclaimer)."""
    if not final.strip():
        return True
    lowered = final.lower()
    return any(phrase in lowered for phrase in ABSTENTION_PHRASES)


def score_run(
    task: EvalTask,
    *,
    status: str,
    final: str,
    retrieved_ids: list[str],
    notes_by_id: dict[str, CorpusNote],
) -> dict[str, Any]:
    """Score one finished run of either system against ``task``.

    ``status`` is the system's own terminal status (``approved`` /
    ``completed`` on success paths; anything else is a failed run).
    Returns every component metric plus the composite ``success`` flag.
    """
    cited = extract_citations(final)
    corpus_ids = set(notes_by_id)
    retrieved = set(retrieved_ids)
    resolved_corpus = [note_id for note_id in cited if note_id in corpus_ids]
    resolved_retrieved = [note_id for note_id in cited if note_id in retrieved]

    claims = [line.strip() for line in final.splitlines() if line.strip()]
    supported = 0
    checked = 0
    for claim in claims:
        claim_citations = extract_citations(claim)
        if not claim_citations:
            checked += 1  # an uncited claim cannot be supported
            continue
        note = notes_by_id.get(claim_citations[0])
        if note is None:
            checked += 1  # a fabricated citation supports nothing
            continue
        checked += 1
        if claim_is_supported(claim, note):
            supported += 1
    support_rate = (supported / checked) if checked else None

    expected = set(task.expected_evidence)
    recall = (len(expected & retrieved) / len(expected)) if expected else None
    distractor_cited = sorted(set(task.distractor_ids) & set(cited))
    abstained = is_abstention(final)
    completed = status in {"approved", "completed"}

    if task.unanswerable:
        success = completed and abstained
    else:
        success = bool(
            completed
            and final.strip()
            and cited
            and len(resolved_corpus) == len(cited)
            and (recall is not None and recall >= RECALL_THRESHOLD)
            and not distractor_cited
            and (support_rate is not None and support_rate >= SUPPORT_THRESHOLD)
        )

    return {
        "success": success,
        "completed": completed,
        "citations_total": len(cited),
        "citations_resolved_to_corpus": len(resolved_corpus),
        "citations_resolved_to_retrieved": len(resolved_retrieved),
        "citation_resolution_rate": (len(resolved_corpus) / len(cited)) if cited else None,
        "evidence_recall": recall,
        "claims_checked": checked,
        "claims_supported": supported,
        "claim_support_rate": support_rate,
        "distractor_cited": distractor_cited,
        "abstained": abstained,
    }
