"""The sample corpus and the researcher's retrieval tools.

Stage 1 ships a handful of short notes authored in-repo under ``data/corpus``.
Each note file has a small header block (``id``, ``title``, ``claim``) followed
by a body. Retrieval is deterministic keyword scoring: transparent, offline,
and good enough to prove the workflow's shape. Real corpora arrive in a later
stage (see SPEC.md section 11).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from multiagent_platform.state import Evidence


@dataclass(frozen=True)
class CorpusNote:
    """A single corpus note parsed from a data file."""

    note_id: str
    title: str
    claim: str
    body: str


def parse_note(text: str) -> CorpusNote:
    """Parse one note file's text into a :class:`CorpusNote`."""
    header, _, body = text.partition("\n---\n")
    fields: dict[str, str] = {}
    for line in header.splitlines():
        key, _, value = line.partition(":")
        if key.strip() in {"id", "title", "claim"}:
            fields[key.strip()] = value.strip()
    return CorpusNote(
        note_id=fields["id"],
        title=fields["title"],
        claim=fields["claim"],
        body=body.strip(),
    )


def load_corpus(corpus_dir: Path) -> list[CorpusNote]:
    """Load every ``*.md`` note in ``corpus_dir``, sorted by note id."""
    notes = [
        parse_note(path.read_text(encoding="utf-8")) for path in sorted(corpus_dir.glob("*.md"))
    ]
    return sorted(notes, key=lambda note: note.note_id)


def search_corpus(notes: list[CorpusNote], terms: list[str], limit: int = 4) -> list[Evidence]:
    """Score notes by keyword overlap and return the top ``limit`` as evidence."""
    scored: list[Evidence] = []
    for note in notes:
        haystack = f"{note.title} {note.claim} {note.body}".lower()
        score = float(sum(haystack.count(term) for term in terms))
        if score > 0:
            excerpt = note.body[:200].strip()
            scored.append(
                Evidence(
                    note_id=note.note_id,
                    title=note.title,
                    claim=note.claim,
                    excerpt=excerpt,
                    score=score,
                )
            )
    scored.sort(key=lambda item: (-item.score, item.note_id))
    return scored[:limit]


def read_note(notes: list[CorpusNote], note_id: str) -> CorpusNote | None:
    """Return the note with ``note_id``, or ``None`` if it does not exist."""
    for note in notes:
        if note.note_id == note_id:
            return note
    return None


def extract_citations(text: str) -> list[str]:
    """Return the citation ids (``[note-id]`` markers) appearing in ``text``."""
    return re.findall(r"\[([a-z0-9][a-z0-9\-]*)\]", text)
