"""Attempt facts from bulk-runner records (``axiom-encode-bulk/attempt/v1``).

Backfill only: each fact gets its dimension block from the same function the
runner will call at the source, and is marked ``backfilled``. A field the
record does not hold (backend, each reviewer's identity) stays ``unknown``;
nothing is assumed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

from .compare import AttemptOutcome
from .dimensions import mix_cell, unit_dimensions

ATTEMPT_SCHEMA = "axiom-encode-bulk/attempt/v1"
PASS_OUTCOME = "clean_candidate"
INFRA_OUTCOMES = frozenset({"rate_limited", "infra_error", "interrupted"})
# Records in results.jsonl that are notes, not attempts: the runner's NOTE_OUTCOMES, and
# `context_incomplete`, a stop of the pre-encode gate before any model call.
NOTE_OUTCOMES = frozenset(
    {"already_cited_on_main", "review_retry_not_run", "context_incomplete"}
)


def _int(value: object) -> int | None:
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def read_attempts(paths: Iterable[str | Path]) -> Iterator[dict]:
    """Attempt facts with dimension blocks; infra outcomes and notes are left out."""
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                if row.get("schema") != ATTEMPT_SCHEMA:
                    continue
                outcome = str(row.get("outcome") or "")
                if (
                    outcome in INFRA_OUTCOMES
                    or outcome in NOTE_OUTCOMES
                    or not row.get("citation")
                ):
                    continue
                yield {
                    "citation": row["citation"],
                    "encoder_version": str(row.get("encoder_version") or "unknown"),
                    "model": str(row.get("model") or "unknown"),
                    "backend": str(row.get("backend") or "unknown"),
                    "corpus_ref": str(row.get("corpus_ref") or "unknown"),
                    "outcome": outcome,
                    "passed": outcome == PASS_OUTCOME,
                    "started_utc": row.get("started_utc"),
                    "ended_utc": row.get("ended_utc"),
                    "review": str(row.get("generalist_review") or "absent"),
                    "backfilled": True,
                    "dimensions": unit_dimensions(
                        row["citation"],
                        chars=_int(row.get("source_chars")),
                        corpus_release=str(row.get("corpus_ref") or "") or None,
                    ),
                }


def outcomes_of(facts: Iterable[dict]) -> list[AttemptOutcome]:
    return [
        AttemptOutcome(
            fact["encoder_version"], mix_cell(fact["dimensions"]), bool(fact["passed"])
        )
        for fact in facts
    ]
