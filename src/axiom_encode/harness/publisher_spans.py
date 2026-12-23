"""Publisher-confirmed positions in a single verified NZ corpus body."""

from __future__ import annotations

import logging
import re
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
_LINE_BREAK_THEN_AN = re.compile(r"[\r\n]\s*an", re.IGNORECASE)
_NUMBERED_LABEL = re.compile(r"\d+[A-Z]*")
_APPLICATION_HEADING = re.compile(
    r"(?:When|How and when) (?:(?:this|these) )?"
    r"(?:section|subpart|part|regulation|clause|schedule)s? appl(?:y|ies)[ \t]*\r?\n"
)


@dataclass(frozen=True)
class PublisherSpans:
    """Checked marks of one row, at positions in its stripped body.

    ``ranges`` are the disjoint outermost marks that excuse a number, and
    ``labels`` are all `label` marks, nested ones included. ``body`` is the
    exact stored body, kept for binding. The publisher marks every label but
    not every reference, so a number outside the marks, or in a row whose
    list is empty, can still be a reference.
    """

    citation_path: str
    body: str
    ranges: tuple[tuple[int, int], ...]
    labels: tuple[tuple[int, int], ...]

    def covers(self, start: int, end: int) -> bool:
        index = bisect_right(self.ranges, start, key=lambda span: span[0]) - 1
        return index >= 0 and start < end <= self.ranges[index][1]

    def is_label_read_with_an(self, source_text: str, start: int, end: int) -> bool:
        """Whether `start:end` is a label joined to the next line's word "An".

        The extractor reads `1`, a line break and `An` as the French duration
        "1 an". No other next word counts, so `4`, a line break and `Week`
        keeps its demand of 28 days. Real labels often stand before "An" and
        hardly ever before "Week", so the exception stays with the one word.
        The cost is that a file for such a label must name a 28 that the text
        does not state. A later "four weeks" is not the reason: with the
        label excused, `_publisher_recall_view` would still find it.
        """

        return any(
            label_start <= start < label_end < end
            and _LINE_BREAK_THEN_AN.fullmatch(source_text, label_end, end) is not None
            for label_start, label_end in self.labels
        )

    def application_heading(self) -> tuple[int, int] | None:
        """Where a heading like "When this section applies" stands, if first.

        Such a heading says that the numbered text tells when the provision
        applies, and states no condition itself. The publisher's kind
        `heading` marks examples and some other headings, but none of this form
        in the release of 22 December 2026, so the first label mark places it:
        a number alone on its line, right below the heading.
        """

        if not self.labels:
            return None
        text = self.body.strip()
        start, end = self.labels[0]
        if (
            _NUMBERED_LABEL.fullmatch(text, start, end) is None
            or text[end : end + 1] not in {"\n", "\r"}
            or _APPLICATION_HEADING.fullmatch(text, 0, start) is None
        ):
            return None
        return 0, start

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
    return PublisherSpans(
        citation_path=citation_path,
        body=body,
        ranges=tuple(ranges),
        labels=tuple(
            (start - lead, end - lead)
            for start, end, kind in entries
            if kind == "label"
        ),
    )


def corpus_publisher_spans(
    corpus_citation_path: str, release: object
) -> PublisherSpans | None:
    """Read marks only from the signed provisions artifact.

    Encode's source attestation selects the citation. As in validate, resolve
    that citation against the release instead of trusting a caller's dict.

    ``None`` means that no marks apply and the text reading decides alone. A
    New Zealand row that states a refusal, a composed body and a slice are
    logged with the reason, whether or not a list is present. A whole row
    without either key was never checked and is not logged.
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
    try:
        if "publisher_spans_refused" in metadata:
            reason = metadata["publisher_spans_refused"]
            raise ValueError(str(reason or "").strip() or "no reason given")
        if source.component_rows:
            raise ValueError("composed body has no single row coordinate system")
        if source.slice_required:
            raise ValueError("slice start is unknown")
        if "publisher_spans" not in metadata:
            return None
        return parse_publisher_spans(
            metadata["publisher_spans"],
            body=source.body,
            citation_path=corpus_citation_path,
        )
    except ValueError as exc:
        logger.warning("Refused publisher_spans for %s: %s", corpus_citation_path, exc)
        return None
