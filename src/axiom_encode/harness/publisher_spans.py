"""Publisher-confirmed positions in a single verified NZ corpus body."""

from __future__ import annotations

import logging
from bisect import bisect_right
from dataclasses import dataclass

from axiom_encode.corpus_resolver import (
    PROOF_EVIDENCE_SEGMENT_SEPARATOR,
    CorpusResolutionError,
    LocalCorpusRelease,
    resolve_local_corpus_source,
)

logger = logging.getLogger(__name__)

_DISCHARGING_KINDS = {"label", "citation", "extref", "intref", "leg-title"}


@dataclass(frozen=True)
class PublisherSpans:
    """Disjoint outermost discharging intervals in the stripped body.

    Keep the exact original body for binding. Even an empty tuple means the
    publisher's marks were checked and replaces text-based locator guesses.
    """

    citation_path: str
    body: str
    ranges: tuple[tuple[int, int], ...]

    def covers(self, start: int, end: int) -> bool:
        index = bisect_right(self.ranges, start, key=lambda span: span[0]) - 1
        return index >= 0 and start < end <= self.ranges[index][1]

    def matches(self, citation_path: str, text: str) -> bool:
        if not citation_path.startswith("nz/"):
            return False
        if citation_path != self.citation_path:
            reason = "citation mismatch"
        elif text == self.body:
            return True
        elif PROOF_EVIDENCE_SEGMENT_SEPARATOR in text:
            reason = "appended source history"
        else:
            reason = "body mismatch"
        logger.warning("Refused publisher_spans for %s: %s", citation_path, reason)
        return False


def parse_publisher_spans(
    raw: object, *, body: str, citation_path: str
) -> PublisherSpans:
    """Validate the entire row in stored Unicode code points before projecting."""

    if not isinstance(raw, list):
        raise ValueError("expected a list")
    entries: list[tuple[int, int, str]] = []
    for entry in raw:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError("expected a three-element list")
        start, end, kind = entry
        if type(start) is not int or type(end) is not int:
            raise ValueError("offsets must be integers")
        if not isinstance(kind, str) or (
            kind != "heading" and kind not in _DISCHARGING_KINDS
        ):
            raise ValueError("unknown kind")
        if not 0 <= start < end <= len(body):
            raise ValueError("empty, reversed or out-of-range span")
        if entries and (start, end, kind) < entries[-1]:
            raise ValueError("unsorted spans")
        entries.append((start, end, kind))

    # Open outer intervals first for equal starts. Check headings too, even
    # though only a reference or label within a heading can excuse a number.
    lead = len(body) - len(body.lstrip())
    active_ends: list[int] = []
    ranges: list[tuple[int, int]] = []
    for start, end, kind in sorted(entries, key=lambda item: (item[0], -item[1])):
        while active_ends and start >= active_ends[-1]:
            active_ends.pop()
        if active_ends and end > active_ends[-1]:
            raise ValueError("crossing spans")
        active_ends.append(end)
        if kind in _DISCHARGING_KINDS and (not ranges or start - lead >= ranges[-1][1]):
            # Never merge adjacent intervals. A number straddling them stays.
            ranges.append((start - lead, end - lead))
    return PublisherSpans(citation_path, body, tuple(ranges))


def corpus_publisher_spans(
    corpus_citation_path: str, release: object
) -> PublisherSpans | None:
    """Read marks only from the signed provisions artifact.

    Encode's source attestation selects the citation. As in validate, resolve
    that citation against the release instead of trusting a caller's dict.
    """

    if not corpus_citation_path.startswith("nz/") or not isinstance(
        release, LocalCorpusRelease
    ):
        return None
    try:
        source = resolve_local_corpus_source(corpus_citation_path, release)
    except (CorpusResolutionError, OSError, TypeError, ValueError):
        return None
    record = source.selected_record
    if record is None:
        return None
    metadata = record.metadata
    if "publisher_spans" not in metadata:
        if reason := metadata.get("publisher_spans_refused"):
            logger.warning(
                "Refused publisher_spans for %s: %s", corpus_citation_path, reason
            )
        return None
    try:
        if source.component_rows:
            raise ValueError("composed body has no single row coordinate system")
        if source.slice_required:
            raise ValueError("slice start is unknown")
        return parse_publisher_spans(
            metadata["publisher_spans"],
            body=source.body,
            citation_path=corpus_citation_path,
        )
    except ValueError as exc:
        logger.warning("Refused publisher_spans for %s: %s", corpus_citation_path, exc)
        return None
