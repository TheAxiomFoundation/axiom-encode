"""The publisher's amendment notes of a legislation row, and the start-date check.

New Zealand's corpus rows carry, as metadata, the note that the publisher prints
under a provision for each amendment to it (axiom-corpus
``docs/nz-history-notes.md``). The unit text leaves the notes out. Every other
date of the row belongs to the whole document or to the corpus's copy, so none
of them says when a provision began. The encoder prompt shows the notes, and

    ``complete-source-unit:effective-date/start-is-as-at-date``

refuses a start that equals such a date when nothing about the unit gives it.
Notes that don't have the documented shape are reported by

    ``complete-source-unit:effective-date/notes-unreadable``

and the prompt then tells the drafter to stop.

Both read the unit's own row and those above it (a schedule and its parts, but
not the document's row), because the publisher prints the note on a new or
replaced schedule once, under its heading, and not again on each clause. A unit
composed from the rows inside it has their notes too. Both leave out the notes
that change no words a rule quotes, and those above that name another row, such
as another definition of the schedule. A row without
``publisher_history_notes``, and a document that is no statute or regulation,
has no notes here, and then nothing changes.

The check compares dates only. It doesn't tell which words a note changed, so a
date that any of these notes gives is accepted for every rule of the unit. A rule
that quotes another row may start on a date that the notes of that row give, and
a rule may start with a rule that it uses: it can't start before that one.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from functools import cache, cached_property, partial
from textwrap import shorten
from typing import Any

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.corpus_resolver import (
    ActiveCorpusBodyRow,
    CorpusResolutionError,
    LocalCorpusRelease,
    iter_active_local_corpus_rows,
    resolve_local_corpus_source,
)
from axiom_encode.harness.proof_validator import rule_proof_atoms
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
#: Jurisdictions whose publisher prints such notes in the documented shape. The
#: key on a row of another one (a US row) is not read: that unit keeps the
#: start-basis rule (#2212).
NOTES_JURISDICTIONS = frozenset({"nz"})
_LEFT_OUT_KEY = "publisher_history_notes_left_out"
_FIRST_VALID_DATE_KEY = "document_first_valid_date"
#: Every key that this module reads; the raw metadata in a prompt drops them.
HISTORY_METADATA_KEYS = (HISTORY_NOTES_KEY, _LEFT_OUT_KEY, _FIRST_VALID_DATE_KEY)
#: Characters of notes that the prompt shows. Of the 10,392 New Zealand rows with
#: a text, 10 have more on the newest note of each part (14 at 9,000, 26 at 6,000).
NOTES_TEXT_LIMIT = 12_000
#: Starts the line that names the parts whose newest note doesn't fit.
NEWEST_LEFT_OUT = "Newest note left out for lack of room, on:"
#: A note on a heading, a list of defined terms or a compare note, or of an
#: editorial change or a mere renumbering: it changes no words that a rule quotes.
_CHANGES_NO_WORDS = re.compile(
    r"[^:]*(?:heading|list of defined terms[^:]*|compare note):"
    r"|[^:]*: (?:editorial change|renumbered(?![^,(]* and ))",
    re.IGNORECASE,
)

CHECK_START_IS_AS_AT_DATE = declare_check(
    "complete-source-unit:effective-date/start-is-as-at-date",
    title="Start date is only the date of the document or of the corpus's copy",
    requires=(
        "In a statute or regulation row that carries the publisher's amendment "
        "notes, a rule starts on the row's `version_date`, `expression_date` or "
        "`source_as_of` only if the unit text, an `effective_period` proof excerpt "
        "of the same rule, an amendment note of the row or of a part above it, or "
        "a note of another row that a proof atom of the same rule cites gives that "
        "date, if a rule of the module that it uses, directly or through others, "
        "starts on that date for one of these reasons, or if it is the document's "
        "first valid date, on which the document may have commenced. A note on the "
        "document's own row, on a heading, a list of defined terms or a compare "
        "note, and one of an editorial change or a renumbering, doesn't count."
    ),
    why=(
        "Those dates say which version of the whole document the corpus holds and "
        "when it was read. A rule that starts there gives no answer for the time "
        "before, although the wording was already law."
    ),
    fix=(
        "Start the rule on the latest start that an amendment note on the quoted "
        "words gives: the day from which its remark applies the change, else the "
        "date `with effect on`, else the amendment date. When neither "
        "`./source.txt` nor a note gives a date, use the `0001-01-01` scaffold. "
        "Move the companion test periods with the start."
    ),
    cause="encoder_output",
    gate="ci",
    site="axiom_encode/harness/publisher_history_notes.py:as_at_start_issues",
)

CHECK_NOTES_UNREADABLE = declare_check(
    "complete-source-unit:effective-date/notes-unreadable",
    title="The publisher's amendment notes in the corpus can't be read",
    requires=(
        "`publisher_history_notes` of the unit's row and of the parts above it is a "
        "list of mappings, each with a `text` and, where it has an "
        "`amendment_date`, a YYYY-MM-DD date."
    ),
    why=(
        "Without the notes neither the drafter nor the check can tell a start date "
        "from the as-at date of the document."
    ),
    fix=(
        "Repair the row in the corpus and pin a release that holds it. No change to "
        "the encoding resolves this finding."
    ),
    cause="source_corpus",
    gate="ci",
    site="axiom_encode/harness/publisher_history_notes.py:as_at_start_issues",
)


class UnreadableNotesError(ValueError):
    """The notes of a corpus row don't have the documented shape."""


@dataclass(frozen=True)
class _Note:
    target: str  # what it changed, as printed: "Section 16(1)(b)"
    text: str
    day: date  # of the amendment; the last possible day where it has none


def _row_notes(row: ActiveCorpusBodyRow) -> Iterator[_Note]:
    """The notes of one row, each on one line. The one place that reads the shape."""

    where = f"The amendment notes of corpus row `{row.row.citation_path}` can't be read"
    notes = row.metadata.get(HISTORY_NOTES_KEY, [])
    if not isinstance(notes, list):
        raise UnreadableNotesError(f"{where}: they are no list.")
    for number, note in enumerate(notes, 1):
        printed = note.get("text") if isinstance(note, Mapping) else None
        if not isinstance(printed, str):
            printed = ""
        text = " ".join(printed.replace("\N{ZERO WIDTH NO-BREAK SPACE}", "").split())
        if not text:
            raise UnreadableNotesError(f"{where}: note {number} has no text.")
        day = date.max
        if "amendment_date" in note:
            day = _strict_iso_date(note["amendment_date"])
        if day is None:
            raise UnreadableNotesError(
                f"{where}: the `amendment_date` of note {number} is no date."
            )
        yield _Note(text.partition(":")[0], text, day)


@dataclass(frozen=True)
class PublisherHistoryNotes:
    """One unit's row, and how to read other rows of the release."""

    unit: ActiveCorpusBodyRow
    load_rows: Callable[[], Iterable[ActiveCorpusBodyRow]]
    load_notes: Callable[[str], PublisherHistoryNotes | None] = lambda path: None

    @cached_property
    def _found(self) -> tuple[list[_Note], list[_Note], int]:
        """The notes on the unit, those above it, and how many others there are.

        The others change no words, or stand above and name another row: the
        notes on a schedule's definitions all stand on the schedule. Each list
        is newest first; a note without an amendment date counts as new.
        """

        path = self.unit.row.citation_path
        composed = self.unit.row.body_sha256 is None
        rows = list(self.load_rows())

        def below(row: ActiveCorpusBodyRow, higher: str) -> bool:
            return row.row.citation_path.startswith(higher + "/")

        own = [
            row
            for row in rows
            if row.row.citation_path == path or (composed and below(row, path))
        ]
        above = [
            row
            for row in rows
            if path.startswith(row.row.citation_path + "/")
            and _LEFT_OUT_KEY not in row.metadata
        ]
        mine = {(row.heading or "").casefold() for row in own + above}
        headings = {
            row.heading.casefold()
            for row in rows
            if row.heading
            and any(below(row, higher.row.citation_path) for higher in above)
        }

        def names_another_row(note: _Note) -> bool:
            target = f" {note.target.casefold()} "
            named = [(len(name), name) for name in headings if f" {name} " in target]
            return bool(named) and max(named)[1] not in mine

        on_unit = [note for row in own for note in _row_notes(row)]
        on_higher = [note for row in above for note in _row_notes(row)]
        kept = (
            [n for n in on_unit if not _CHANGES_NO_WORDS.match(n.text)],
            [
                n
                for n in on_higher
                if not (_CHANGES_NO_WORDS.match(n.text) or names_another_row(n))
            ],
        )
        for notes in kept:
            notes.sort(key=lambda note: note.day, reverse=True)
        return *kept, len(on_unit) + len(on_higher) - sum(map(len, kept))

    @property
    def texts(self) -> list[str]:
        """The notes on the unit, then those above it, each newest first."""

        own, above, _ = self._found
        return [note.text for note in (*own, *above)]

    @property
    def first_valid_date(self) -> date | None:
        return _strict_iso_date(self.unit.metadata.get(_FIRST_VALID_DATE_KEY))

    @property
    def as_at_dates(self) -> dict[date | None, str]:
        """Each date of the document or of the corpus's copy, and what it is."""

        row = self.unit.row
        named = (
            (row.source_as_of, "`source_as_of`, the day the corpus read the text"),
            (row.expression_date, "`expression_date`, the date of the corpus's copy"),
            (
                self.unit.metadata.get("version_date"),
                "`version_date`, the as-at date of the whole document",
            ),
        )
        return {_strict_iso_date(value): name for value, name in named}

    def render(self) -> str:
        """The notes as plain text, at most ``NOTES_TEXT_LIMIT`` characters of them.

        First the newest note on each part, then older ones while there is room.
        A part whose newest note doesn't fit is named, and then no older note is
        shown: it could pass for the newest.
        """

        try:
            own, above, others = self._found
        except UnreadableNotesError as error:
            return (
                f"{error} Stop with an explicit unresolved-context blocker that says "
                "so; without the notes no start date can be chosen."
            )
        own_newest, own_older = _newest_and_older(own)
        above_newest, above_older = _newest_and_older(above)
        room = NOTES_TEXT_LIMIT

        def fitting(notes: list[_Note]) -> tuple[list[str], list[_Note]]:
            nonlocal room
            shown, left_out = [], []
            for note in notes:
                if len(note.text) > room:
                    left_out.append(note)
                    continue
                room -= len(note.text)
                shown.append(f"- {note.text}")
            return shown, left_out

        shown, newest_left_out = fitting(own_newest)
        lines = ["Notes on this provision, the newest on each part of it:"]
        lines += shown or ["(none)"]
        shown, left_out = fitting(above_newest)
        newest_left_out += left_out
        if shown:
            lines += ["Newest notes on the schedule or part above it:", *shown]
        if newest_left_out:
            room = 0
        shown, left_out = fitting(own_older + above_older)
        if shown:
            lines += ["Older notes on the same parts:", *shown]
        if newest_left_out:
            targets = "; ".join(note.target for note in newest_left_out)
            lines.append(f"{NEWEST_LEFT_OUT} {targets}.")
        if left_out:
            lines.append(f"Older notes left out for lack of room: {len(left_out)}.")
        if others:
            lines.append(
                f"Notes left out because they change none of these words: {others} (on "
                "a heading, a list of defined terms, a compare note or another "
                "provision, or of an editorial change or a renumbering)."
            )
        lines.append(
            "First version of the whole document that the publisher holds: "
            f"{self.first_valid_date or 'not known'}"
        )
        return "\n".join(lines)


def _newest_and_older(notes: list[_Note]) -> tuple[list[_Note], list[_Note]]:
    """Split notes, newest first, into the newest on each target and the others.

    A note without an amendment date may be older than a dated one, so it takes
    no other note's place.
    """

    newest: list[_Note] = []
    older: list[_Note] = []
    seen: set[str] = set()
    for note in notes:
        target = note.target.casefold()
        (older if target in seen else newest).append(note)
        if note.day != date.max:
            seen.add(target)
    return newest, older


def publisher_history_notes(
    unit: ActiveCorpusBodyRow | None,
    load_rows: Callable[[], Iterable[ActiveCorpusBodyRow]],
    load_notes: Callable[[str], PublisherHistoryNotes | None] = lambda path: None,
) -> PublisherHistoryNotes | None:
    """The notes of a statute or regulation row that carries the key, or ``None``."""

    if (
        unit is None
        or unit.row.jurisdiction not in NOTES_JURISDICTIONS
        or unit.row.document_class not in ("statute", "regulation")
        or HISTORY_NOTES_KEY not in unit.metadata
    ):
        return None
    return PublisherHistoryNotes(unit, load_rows, load_notes)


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
        cache(partial(corpus_publisher_history_notes, release=release)),
    )


def as_at_start_issues(
    content: str,
    source_text: str,
    *,
    corpus_citation_path: str,
    notes: PublisherHistoryNotes,
) -> list[ValidationIssue]:
    """Refuse a start that is only a date of the document or of the corpus's copy."""

    try:
        texts = notes.texts
    except UnreadableNotesError as error:
        return [
            ValidationIssue(
                f"[complete-source-unit:effective-date] {error} No start date of "
                "this unit can be checked until the corpus row is repaired.",
                check=CHECK_NOTES_UNREADABLE,
                subject=IssueSubject(citation=corpus_citation_path or None),
            )
        ]
    as_at = notes.as_at_dates
    accepted: dict[date, set[str]] = {}
    refused: dict[date, list[_StatedStart]] = {}
    for stated in _stated_starts(_engine_start_payload(content)):
        start = stated.start
        if start not in as_at or start == notes.first_valid_date:
            continue
        printed = (source_text, *start_date_proof_texts(stated.rule))
        if (
            any(text_prints_date(text, start) for text in printed)
            or any(_gives_start(text, start) for text in texts)
            or any(
                _gives_start(text, start) for text in _cited_texts(stated.rule, notes)
            )
        ):
            accepted.setdefault(start, set()).add(stated.rule_name)
        else:
            refused.setdefault(start, []).append(stated)
    for start in accepted.keys() & refused.keys():
        users = _rules_that_use(accepted[start], start, content)
        sites = [site for site in refused.pop(start) if site.rule_name not in users]
        if sites:
            refused[start] = sites
    return [
        ValidationIssue(
            f"[complete-source-unit:effective-date] `{_START_FIELD}` is `{start}` "
            f"in {len(sites)} version(s) (rules "
            f"{_first_five([f'`{site.rule_label}`' for site in sites], ', ')}). "
            f"That is only the row's {as_at[start]}. It doesn't say when this "
            "provision began, and neither the unit text nor an amendment note "
            f"gives it. {_quoted(texts)} Start each rule on the date "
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


def _gives_start(note: str, day: date) -> bool:
    """Whether a note gives ``day`` as the prompt reads notes.

    It prints the day, names the income year that begins on it, or puts the
    change on the close of the day before.
    """

    return (
        text_prints_date(note, day)
        or (
            (day.month, day.day) == (4, 1)
            and re.search(
                rf"\b{day.year}[-\N{{EN DASH}}]\d\d\b[a-z ]*\b(?:income|tax) year", note
            )
            is not None
        )
        or ("the close of" in note and text_prints_date(note, day - timedelta(days=1)))
    )


def _rules_that_use(names: set[str], day: date, content: str) -> set[str]:
    """The rules that on ``day`` use one of ``names``, directly or through others.

    The check that refuses a rule for starting before a rule it uses says what
    "uses" means.
    """

    from .validator_pipeline import local_rule_uses

    in_force = [
        use
        for use in local_rule_uses(content)
        if use.effective_from <= day
        and (use.effective_to is None or day <= use.effective_to)
    ]
    users: set[str] = set()
    while found := {u.rule for u in in_force if u.used in names | users} - users:
        users |= found
    return users


def _cited_texts(
    rule: Mapping[str, Any], notes: PublisherHistoryNotes
) -> Iterator[str]:
    """The notes of each row that a proof atom of ``rule`` cites, where readable.

    A rule can quote an amount from another row, such as a rate from a schedule.
    The document's own row holds notes on other provisions: they don't count.
    """

    for atom in rule_proof_atoms(rule):
        source = atom.get("source")
        path = source.get("corpus_citation_path") if isinstance(source, dict) else None
        cited = notes.load_notes(path) if isinstance(path, str) else None
        if cited is not None and _LEFT_OUT_KEY not in cited.unit.metadata:
            try:
                yield from cited.texts
            except UnreadableNotesError:
                continue


def _quoted(notes: list[str]) -> str:
    """What the first notes changed and when, without the amending Act's name."""

    if not notes:
        return "The publisher prints no amendment note on this unit's words."
    quotes = [shorten(note.partition(", by ")[0], 200) for note in notes]
    return f"The notes say: {_first_five([f'"{quote}"' for quote in quotes], '; ')}."


def _first_five(items: list[str], separator: str) -> str:
    more = [f"and {len(items) - 5} more"] if len(items) > 5 else []
    return separator.join(items[:5] + more)
