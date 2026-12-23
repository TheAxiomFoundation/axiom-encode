"""The publisher's amendment notes of a legislation row, and the start-date check.

New Zealand's corpus rows carry, as metadata, the note that the publisher prints
under a provision for each amendment to it (axiom-corpus
``docs/nz-history-notes.md``). The unit text leaves the notes out. Every other
date of the row belongs to the whole document or to the corpus's copy, so none
of them says when a provision began. The encoder prompt shows the notes, and

    ``complete-source-unit:effective-date/start-is-as-at-date``

refuses a start that equals such a date when nothing about the unit prints it.

Both read the unit's own row and those above it (a schedule and its parts, but
not the document's row), because the publisher prints the note on a new or
replaced schedule once, under its heading, and not again on each clause. A unit
composed from the rows inside it has their notes too. A row without
``publisher_history_notes``, and a document that is no statute or regulation,
has no notes here, and then nothing changes.

The check compares dates only. It doesn't tell which words a note changed, so a
date that any of these notes prints is accepted for every rule of the unit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date
from functools import cached_property, partial
from itertools import chain
from textwrap import shorten

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.corpus_resolver import (
    ActiveCorpusBodyRow,
    CorpusResolutionError,
    LocalCorpusRelease,
    iter_active_local_corpus_rows,
    resolve_local_corpus_source,
)
from axiom_encode.harness.start_date_evidence import (
    _START_FIELD,
    _engine_start_payload,
    _stated_starts,
    _StatedStart,
    _strict_iso_date,
    start_date_proof_texts,
    text_prints_date,
)

HISTORY_NOTES_KEY = "publisher_history_notes"
_LEFT_OUT_KEY = "publisher_history_notes_left_out"
_FIRST_VALID_DATE_KEY = "document_first_valid_date"
#: Every key that this module reads; the raw metadata in a prompt drops them.
HISTORY_METADATA_KEYS = (HISTORY_NOTES_KEY, _LEFT_OUT_KEY, _FIRST_VALID_DATE_KEY)
#: Characters of notes that the prompt shows.
NOTES_TEXT_LIMIT = 6_000

CHECK_START_IS_AS_AT_DATE = declare_check(
    "complete-source-unit:effective-date/start-is-as-at-date",
    title="Start date is only the date of the document or of the corpus's copy",
    requires=(
        "In a statute or regulation row that carries the publisher's amendment "
        "notes, a rule starts on the row's `version_date`, `expression_date` or "
        "`source_as_of` only if the unit text, an amendment note of the row or of "
        "a part above it, or an `effective_period` proof excerpt of the same rule "
        "prints that date, or if it is the document's first valid date."
    ),
    why=(
        "Those dates say which version of the whole document the corpus holds and "
        "when it was read. A rule that starts there gives no answer for the time "
        "before, although the wording was already law."
    ),
    fix=(
        "Start the rule on the date from which the amendment note that last "
        "changed the quoted words says they apply; a remark in the note goes "
        "before its amendment date. When neither `./source.txt` nor a note gives "
        "a date, use the `0001-01-01` scaffold. Move the companion test periods "
        "with the start."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/publisher_history_notes.py:as_at_start_issues",
)


@dataclass(frozen=True)
class PublisherHistoryNotes:
    """One unit's row, and how to read the rows of its document class."""

    unit: ActiveCorpusBodyRow
    load_rows: Callable[[], Iterable[ActiveCorpusBodyRow]]

    @cached_property
    def notes(self) -> tuple[list[str], list[str]]:
        """The notes on the unit and those above it, each newest first.

        A note above that names the unit comes first there: the notes on a
        schedule's definitions all stand on the schedule. A note without an
        amendment date counts as new.
        """

        path = self.unit.row.citation_path
        composed = self.unit.row.body_sha256 is None
        heading = (self.unit.heading or "").casefold()
        found: tuple[list[tuple[bool, str, str]], ...] = ([], [])
        for row in self.load_rows():
            other = row.row.citation_path
            above = path.startswith(other + "/") and _LEFT_OUT_KEY not in row.metadata
            inside = composed and other.startswith(path + "/")
            if not (above or inside or other == path):
                continue
            for note in row.metadata.get(HISTORY_NOTES_KEY) or ():
                text = note["text"].replace("\N{ZERO WIDTH NO-BREAK SPACE}", "")
                names_unit = above and heading in text.partition(":")[0].casefold()
                day = note.get("amendment_date") or "9999"
                found[above].append((names_unit, day, text))
        for notes in found:
            notes.sort(key=lambda note: note[:2], reverse=True)
        own, higher = ([text for *_, text in notes] for notes in found)
        return own, higher

    @property
    def first_valid_date(self) -> date | None:
        return _strict_iso_date(self.unit.metadata.get(_FIRST_VALID_DATE_KEY))

    @property
    def as_at_dates(self) -> dict[date, str]:
        """Each date of the document or of the corpus's copy, and what it is."""

        row = self.unit.row
        named = {
            row.source_as_of: "`source_as_of`, the day the corpus read the text",
            row.expression_date: "`expression_date`, the date of the corpus's copy",
            self.unit.metadata.get("version_date"): (
                "`version_date`, the as-at date of the whole document"
            ),
        }
        return {
            day: name
            for value, name in named.items()
            if (day := _strict_iso_date(value)) is not None
        }

    def render(self) -> str:
        """The notes as plain text, at most ``NOTES_TEXT_LIMIT`` characters of them."""

        titles = (
            "Notes on this provision, newest first:",
            "Notes on the schedule or part above it, those that name this provision "
            "first, then newest first:",
        )
        lines: list[str] = []
        room = NOTES_TEXT_LIMIT
        for title, notes in zip(titles, self.notes, strict=True):
            lines.append(title)
            for index, note in enumerate(notes):
                room -= len(note)
                if room < 0:
                    left_out = len(notes) - index
                    lines.append(f"({left_out} more don't fit and are left out here.)")
                    break
                lines.append(f"- {note}")
            if not notes:
                lines.append("(none printed)")
        lines.append(
            "First version of the whole document that the publisher holds: "
            f"{self.first_valid_date or 'not known'}"
        )
        return "\n".join(lines)


def publisher_history_notes(
    unit: ActiveCorpusBodyRow | None,
    load_rows: Callable[[], Iterable[ActiveCorpusBodyRow]],
) -> PublisherHistoryNotes | None:
    """The notes of a statute or regulation row that carries the key, or ``None``."""

    if (
        unit is None
        or unit.row.document_class not in ("statute", "regulation")
        or HISTORY_NOTES_KEY not in unit.metadata
    ):
        return None
    return PublisherHistoryNotes(unit, load_rows)


def corpus_publisher_history_notes(
    corpus_citation_path: str, release: LocalCorpusRelease | None
) -> PublisherHistoryNotes | None:
    """Read the notes from the bound release, for encode and for validate.

    The source attestation has the row's identity and dates but none of its
    metadata, and its fields are fixed and signed. So the row itself is read, as
    for the publisher's marks (``publisher_spans.py``). Without a release, or a
    row in it, there are no notes.
    """

    try:
        source = resolve_local_corpus_source(corpus_citation_path, release)
    except (CorpusResolutionError, OSError, TypeError, ValueError):
        return None
    return publisher_history_notes(
        source.selected_record,
        partial(
            iter_active_local_corpus_rows,
            release,
            jurisdiction=source.row.jurisdiction,
            document_class=source.row.document_class,
            include_bodyless=True,
        ),
    )


def as_at_start_issues(
    content: str,
    source_text: str,
    *,
    corpus_citation_path: str,
    notes: PublisherHistoryNotes,
) -> list[ValidationIssue]:
    """Refuse a start that is only a date of the document or of the corpus's copy."""

    as_at = notes.as_at_dates
    refused: dict[date, list[_StatedStart]] = {}
    for stated in _stated_starts(_engine_start_payload(content)):
        start = stated.start
        if start not in as_at or start == notes.first_valid_date:
            continue
        proof = start_date_proof_texts(stated.rule)
        if not any(
            text_prints_date(text, start)
            for text in chain([source_text], proof, *notes.notes)
        ):
            refused.setdefault(start, []).append(stated)
    return [
        ValidationIssue(
            f"[complete-source-unit:effective-date] `{_START_FIELD}` is `{start}` "
            f"in {len(sites)} version(s) (rules "
            f"{_first_five([f'`{site.rule_label}`' for site in sites], ', ')}). "
            f"That is only the row's {as_at[start]}. It doesn't say when this "
            "provision began, and neither the unit text nor an amendment note "
            f"prints it. {_quoted([*chain(*notes.notes)])} Start each rule on the date "
            "from which its quoted words apply, or on the `0001-01-01` scaffold "
            "when neither the text nor a note gives one.",
            check=CHECK_START_IS_AS_AT_DATE,
            subject=IssueSubject(
                citation=corpus_citation_path or None,
                rule=sites[0].rule_name or None,
                field=sites[0].field,
            ),
            expected="a date that the unit text or an amendment note gives, or the "
            "`0001-01-01` scaffold",
            found=start.isoformat(),
        )
        for start, sites in sorted(refused.items())
    ]


def _quoted(notes: list[str]) -> str:
    """What the first notes changed and when, without the amending Act's name."""

    if not notes:
        return "The publisher prints no amendment note for this unit."
    quotes = [shorten(note.partition(", by ")[0], 200) for note in notes]
    return f"The notes say: {_first_five([f'"{quote}"' for quote in quotes], '; ')}."


def _first_five(items: list[str], separator: str) -> str:
    more = [f"and {len(items) - 5} more"] if len(items) > 5 else []
    return separator.join(items[:5] + more)
