"""Start-date evidence for a date-silent source unit (#2212).

A source unit that prints no date gives no start date for its rules. This
module holds the one rule for such a unit, shared by the encoder prompt and by
the ``complete-source-unit:effective-date/start-unsupported`` check:

    An ``effective_from`` (including its ``from`` alias) is *supported* when
    it is printed in the unit text or in the start-date proof evidence of its
    own version, equals the corpus ``expression_date`` or ``source_as_of``,
    equals the evidence floor, or is the ``0001-01-01`` scaffold. A date
    copied from a neighbouring module is not support.

The *evidence floor* is the first day of the first full calendar month that
starts on or after ``source_as_of``. It is a proposed calendar convention, not
a claimed legal commencement date: the calculation only rounds a date. It
establishes no legal commencement, first corpus custody or text continuity,
and the other supported dates can lie before it. A unit whose recorded
publisher heading prints a month with a year, a full numeric date, or a year
after a temporal label (:func:`heading_looks_dated`), or states a start that
is not the floor (:func:`heading_effective_date`), dates its own text: for it
the floor is no support.

The check is the narrow form of that rule, to keep false refusals low. It
looks only at a unit that is all of: a corpus ``manual`` document, date-silent
and without amendment context. There every start date must be one of the
supported dates above: the scaffold, the ``expression_date``, ``source_as_of``,
the evidence floor, or a date printed in the start-date proof evidence of
that version. Any other start is refused, also one that lies after the
snapshot.

*Start-date proof evidence* of a version is the evidence text of a proof atom
that belongs to the same rule and has ``kind: effective_period``. A date quoted
by any other atom (another kind, or an atom of another rule) is not support:
such an atom proves something else, for example an amount of a sibling
provision. The atom's ``path`` is not examined: public candidates anchor their
``effective_period`` atoms at ``versions[i].formula`` (replay control
``41648809989-control``), and a path rule would refuse them. The check is date
equality only: a start passes when same-rule ``effective_period`` evidence
prints that date. It does not bind the atom to a version path, and it does not
establish that the printed date is the commencement of that version. The atoms
and evidence texts are read with the proof validator's own reader, so every spelling that
proof validation authenticates (``metadata.proof`` or ``proof``;
``source.excerpt`` or ``source.quote``) is read here. The start-basis rule of
a new candidate (:func:`start_basis`) is stricter: there an atom counts only
when its ``source.corpus_citation_path`` is the unit's own requested or
resolved path.

Imports can only add supported dates; they never take a module out of the
check. A start that equals a version start of an export the module verifiably
imports passes (whether such a date is support is an open decision of #2212).
An import that cannot be verified contributes nothing.

``effective_to``, ``values`` keys and companion test periods are not examined.
Rule-level starts are examined when the engine uses an implicit version: the
``versions`` list is absent or empty and the rule has a formula or start.

*Recorded publisher heading.* A corpus row records the unit's ``heading``
apart from its body, so a date printed only there (a table block headed
"Effective: October 1, 2025") is not in ``./source.txt``. Such a date is
support only when the heading is shown to be this unit's own text cut from
the publisher document (:func:`recorded_publisher_heading`), and only when
the heading states it in the effective-label shape: a commencement label
right before the date, the date at the end, and before the label only a
short subject of neutral words such as "Policy" or "Income Limits"
(:func:`heading_effective_date`). A limit ("prior to", "before", "ended as
of"), a revision or transmittal stamp, another date, or a date without the
label states no start. The witness is structural and reads release-bound row
fields only; it uses no word list, and every unproven case counts as no
heading. Extractors also synthesize headings ("Page 12", a manifest title, a
sheet name); those never count.

*The start basis of a new candidate (#2212, strict option A).* A run that
validates a new candidate (the encoder's resolver attestation is supplied)
uses one positive rule for every corpus document class: a start is supported
only when a basis holds, computed by code from
:class:`StartDateEvidence`, never written by the model
(:func:`start_basis`):

* ``printed``: the unit text, or the start-date proof evidence of the same
  rule, prints the date; not in a manual whose words around the date speak
  against a start on it (:func:`_words_deny_start`), in a manual, policy or
  guidance unit only in a start form (:func:`_in_start_form`), and not only as
  the last day
  of something or behind a title that does not say what the date is
  (:func:`_prints_no_start`);
* ``heading``: the unit's witnessed publisher heading states it in the
  effective-label shape;
* ``metadata``: the corpus row metadata states it (:data:`STATED_DATE_FIELDS`),
  or it is an ``expression_date`` apart from ``source_as_of`` of which the row
  says that it states a start (:func:`_expression_states_a_start`), and it is
  not the day of a server date of the row (:data:`SERVER_DATE_FIELDS`). Alone
  the ``expression_date`` can be an edition, a download or a memo date;
* ``revision``: it is the row's revision date and nothing states it as an
  effective date. It has no basis when the unit text prints "effective"
  directly before a full date;
* ``unchanged_since``: it is the date since which the corpus proves the row's
  text unchanged (:mod:`axiom_encode.harness.text_unchanged_since`), and
  nothing else states a date
  (:meth:`StartDateEvidence.unchanged_since_start`);
* ``snapshot``: it is ``source_as_of`` or the evidence floor, and the body,
  the heading and the metadata state no date at all
  (:meth:`StartDateEvidence.snapshot_barriers`).

A title above the unit that ends in the month of its amounts ("... for January
2018") takes a ``metadata``, ``revision``, ``unchanged_since`` or ``snapshot``
date away when that date is not in the 12 months from the month, or when a
section beside it has the same title and a later month
(:meth:`StartDateEvidence.title_refusal`).

One more basis exists for a block of an Arizona DES manual page only (owner
decision of 24 December 2026, new candidates only):

* ``page_line``: the last line of the page's last block prints ``last revised
  <date> effective <date>``, the start is that effective date, and an
  ``effective_period`` proof atom of the rule quotes the line under the last
  block's path (:class:`PageLine`, :meth:`StartDateEvidence.page_line_refusal`).
  While a page has such a line, the snapshot and the ``expression_date`` are no
  basis for a rule of that page, and no start is carried.

Nothing else is support: not the ``0001-01-01`` scaffold, not a date that
equals a start of a context or imported module, not a date derived from a
printed one. Every unproven case is no basis. ``validate`` of an existing
module (no attestation supplied) keeps the narrow manual-only rule above.

The basis says where a start stands; its *kind* (:func:`start_kind`, #2782)
says what the date is. A kind never decides whether a start is supported.
"""

from __future__ import annotations

import calendar
import json
import re
import unicodedata
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from dataclasses import field as dataclass_field
from datetime import date, datetime, timedelta
from functools import lru_cache
from importlib import resources
from typing import Any
from urllib.parse import urlsplit

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.harness import reviewed_date_readings
from axiom_encode.harness.amendment_start_evidence import (
    AmendmentStarts,
    amendment_start_supported,
)
from axiom_encode.harness.numeric_recall_structural_labels import (
    STATE_REGISTER_REPORTERS,
)
from axiom_encode.harness.proof_validator import (
    collapse_evidence_whitespace,
    proof_source_evidence_texts,
    rule_proof_atoms,
)
from axiom_encode.harness.reviewed_alternative_lists import scanned_source_text
from axiom_encode.harness.text_number_forms import (
    manual_prefixes,
    prints_year_range,
    without_manual_numbers,
    year_ranges,
)
from axiom_encode.harness.text_unchanged_since import (
    FIELD as UNCHANGED_SINCE_FIELD,
)
from axiom_encode.harness.text_unchanged_since import read_text_unchanged_since

SCAFFOLD_START = date(1, 1, 1)
# The dates that earlier encodes wrote when they had none. A replacement never
# carries one of them (:func:`replacement_carry_refusal`).
DEFAULT_STARTS = frozenset({date(1974, 1, 1), date(1990, 1, 1), date(2024, 1, 1)})
# No signed manifest labels one of these dates ``carried`` or ``page_line``.
NEVER_CARRIED_STARTS = DEFAULT_STARTS | {SCAFFOLD_START}
# A date that earlier encodes also wrote by default (129 rule versions in 41 of
# the 44 modules of 7 USC on main), but that is the real start of some rules. A
# replacement carries it only when a reviewed record states that the rule was in
# force on it, or for the modules that the owner decision of 24 December 2026
# names.
IN_FORCE_STATEMENT_STARTS = frozenset({date(2008, 10, 1)})
IN_FORCE_DECIDED_MODULES = frozenset(
    {"us/statutes/7/2012/j.yaml", "us/statutes/7/2017/a.yaml"}
)
MANUAL_DOCUMENT_CLASS = "manual"

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")

# The start bases (#2212). Code computes them; the model never writes one.
START_BASIS_PRINTED = "printed"
START_BASIS_HEADING = "heading"
START_BASIS_METADATA = "metadata"
START_BASIS_PAGE_LINE = "page_line"
START_BASIS_REVISION = "revision"
START_BASIS_UNCHANGED_SINCE = "unchanged_since"
START_BASIS_SNAPSHOT = "snapshot"
START_BASES = (
    START_BASIS_PRINTED,
    START_BASIS_HEADING,
    START_BASIS_METADATA,
    START_BASIS_PAGE_LINE,
    START_BASIS_REVISION,
    START_BASIS_UNCHANGED_SINCE,
    START_BASIS_SNAPSHOT,
)
# The start of a replaced module, kept by a reviewed replacement because the
# source states no date (:func:`replacement_carry_refusal`). It says where the
# date is from, not that the source supports it, so it is no basis of a new
# module and only a replacement's signed manifest may name it.
START_BASIS_CARRIED = "carried"
REPLACEMENT_START_BASES = (*START_BASES, START_BASIS_CARRIED)

# The snapshot barrier of a unit text that prints a date: the one barrier that
# a reviewed date reading can lift for a carried start.
TEXT_PRINTS_A_DATE = "the unit text prints a date"

# What kind of date a start rests on (#2782). ``effective``: the source states
# it as an effective date. ``version``: it dates this version of the text (its
# issue or revision, the day through which the compilation is current, or the
# first day since which the text stands unchanged); it does not show when the
# rule began. ``unclear``: nothing shows which one.
START_KIND_EFFECTIVE = "effective"
START_KIND_VERSION = "version"
START_KIND_SNAPSHOT = "snapshot"
START_KIND_UNCLEAR = "unclear"
_STATED_DATE_KINDS = (START_KIND_EFFECTIVE, START_KIND_VERSION, START_KIND_UNCLEAR)
#: The kinds that each basis can have.
START_KINDS_OF_BASIS: Mapping[str, tuple[str, ...]] = {
    START_BASIS_PRINTED: _STATED_DATE_KINDS,
    START_BASIS_HEADING: (START_KIND_EFFECTIVE,),
    START_BASIS_METADATA: _STATED_DATE_KINDS,
    # The line dates a version of the page: "last revised ... effective ...".
    START_BASIS_PAGE_LINE: (START_KIND_UNCLEAR,),
    START_BASIS_REVISION: (START_KIND_VERSION,),
    START_BASIS_UNCHANGED_SINCE: (START_KIND_VERSION,),
    START_BASIS_SNAPSHOT: (START_KIND_SNAPSHOT,),
    # The source states no date, so nothing shows the kind of the kept one.
    START_BASIS_CARRIED: (START_KIND_UNCLEAR,),
}

# Row metadata fields whose value is the date a publisher states for the text
# itself. ``EFFECTIVE_DATE_FIELDS`` state an effective date;
# ``CURRENCY_DATE_FIELDS`` state a revision date or the date the compilation is
# current through. Only a strict ``YYYY-MM-DD`` value is a stated date; any
# other value still states something, so it bars the snapshot and supports
# nothing. Every other metadata value that holds an ISO date bars the
# snapshot too (the exemptions are :data:`MECHANICAL_DATE_FIELDS`, on a US Code
# row only :data:`US_CODE_CAPTURE_DATE_FIELDS`, a capture note
# (:data:`CAPTURE_NOTE_FIELDS`), the day a page was last saved
# (:data:`SITEMAP_DATE_FIELD`) and the row's own section number) and supports
# nothing: its meaning for the start is not known.
EFFECTIVE_DATE_FIELDS = (
    "effective_date_printed",
    "source_document_effective_date",
    "latest_register_effective_date",
    "regulation_effective_date",
    "rule_effective_date",
    "manual_effective_date",
    "effective_date",
    "effective_start",
)
CURRENCY_DATE_FIELDS = (
    "manual_revision_date",
    "compiled_through_date",
    "nmac_current_through",
)
STATED_DATE_FIELDS = EFFECTIVE_DATE_FIELDS + CURRENCY_DATE_FIELDS
#: Beside a stated field: the publisher printed a month without a day. The value
#: is that month (``2016-12``), and the field is the first day of the next one.
MONTH_ONLY_SUFFIX = "_month_only"
#: The one of them that says when the text was last revised.
REVISION_DATE_FIELD = "manual_revision_date"
#: What the corpus says that the ``expression_date`` of the row is. Only these
#: kinds state a start; a ``section-revision`` is read as the revision date of the
#: page (:data:`REVISION_DATE_FIELD`), with the same conditions. Every other kind
#: (an edition, a download, a memo, a compile date) and no kind state none.
EXPRESSION_DATE_KIND_FIELD = "expression_date_kind"
EXPRESSION_START_KINDS = ("section-effective", "document-effective")
EXPRESSION_REVISION_KIND = "section-revision"
#: Without a kind: the year that a yearly tax document is for.
TAX_YEAR_FIELD = "tax_year"
# Where the corpus records the printed line that a section-level date comes from,
# and the row that prints it.
SECTION_DATE_TEXT_FIELD = "section_date_text"
SECTION_DATE_CITATION_FIELD = "section_date_citation_path"
# The effective-date fields that date the rule itself (#2782): two of them, and
# only on a row that is one instrument, such as a memorandum, a notice or a plan
# amendment. The corpus copies the metadata of a document to each of its rows. On
# a statute, regulation or manual row these two hold the date of the current text
# of a section or a whole chapter. Every other effective-date field holds the
# date of a page version or a whole book: the current version of a POMS section
# (``effective_date_printed``) or of a whole Colorado rule
# (``rule_effective_date``), the active filing of a whole Rhode Island part
# (``regulation_effective_date``), a manual's edition or its latest change.
INSTRUMENT_DATE_FIELDS = ("effective_date", "effective_start")
INSTRUMENT_DOCUMENT_CLASSES = frozenset({"policy", "guidance", "rulemaking"})
# A row of these kinds of document (its ``document_subtype``) is part of a yearly
# edition. There the two fields hold the first day of the plan year or of the
# data year, not the date of a rule.
YEARLY_EDITION_SUBTYPES = ("state_plan", "qc_technical_documentation")
# Metadata keys (at any depth) whose date records how the corpus captured the
# text, not what the text says: they never bar the snapshot. Any other date
# bars it unless it equals ``source_as_of`` (it then restates the snapshot,
# as an ``expression_date`` equal to ``source_as_of`` does).
MECHANICAL_DATE_FIELDS = (
    "source_as_of",
    "retrieved",
    "retrieved_at",
    "retrieval_date",
    "retrieved_date",
    "fetched_at",
    "fetch_date",
    "fetched_date",
)
# The US Code ingest of the corpus copies the creation date of the OLRC USLM
# file (``<created>`` in its ``<meta>``) into the row metadata as
# ``created_date``: a capture date. Only on a row whose ``source_url`` host is
# exactly :data:`US_CODE_SOURCE_HOST` is that top-level key a capture field.
# Elsewhere it stays a stated date: another ingest writes an enactment date
# under the same name.
US_CODE_SOURCE_HOST = "uscode.house.gov"
US_CODE_CAPTURE_DATE_FIELDS = ("created_date",)
# The day on which the publisher last saved the page, from the site's sitemap
# (#3151). It doesn't say from when a rule of the page counts, and it leaves the
# snapshot alone only where the page was last saved on the snapshot day or before.
# A later date bars: the stored text can be older or newer than that change. So
# does any copy from a web archive (``archive_timestamp``): the page can have been
# saved again after the copy was made, on the same day too.
SITEMAP_DATE_FIELD = "sitemap_lastmod"
ARCHIVE_TIME_FIELD = "archive_timestamp"
# The day on which the publisher's server or index last changed the file. The
# ingest can write it as the ``expression_date`` too. That day dates neither the
# rule nor the text, so it is then no ``metadata`` basis
# (:func:`_server_dates`), and it bars the snapshot as before.
SERVER_DATE_FIELDS = (
    "source_last_modified",
    "source_file_modified",
    "original_last_modified",
    "source_index_updated",
)
_SITEMAP_DATE = re.compile(
    r"(?P<day>\d{4}-\d{2}-\d{2})"
    r"(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:\d{2})?)?"
)
_ANY_ISO_DATE = re.compile(r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)")
# Top-level notes that the corpus ingest writes about how it found or fetched
# the document ("program-bundle-gaps-2026-10-06 wave 6 ..."). An ISO date is the
# date of that work only directly after one of the leads that the ingest writes
# (:data:`_CAPTURE_DATE`). Any other date or year in the note bars the snapshot:
# it can come from the document ("FY 2027 SNAP allotments").
CAPTURE_NOTE_FIELDS = ("discovered_via", "access_note")
_CAPTURE_DATE = re.compile(
    r"(?:\bbundle[ -]gaps[ -]|\bgap list |\bneeds-closure-|\bconfirmed by agent "
    r"|\bread |\bstaleness triage |\bmanual-review |\bdocs/ingest-runs/"
    r"|\bagent-queue batch \d{1,3} \()"
    r"(?P<date>\d{4}-\d{2}-\d{2})(?!\d)"
)
_ANY_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
# The section number of a statute or regulation row, when a metadata field
# repeats the end of the row's own citation path ("12-6-1110" on
# ``us-sc/statute/12-6-1110``): numbers joined by hyphens, with at most three
# digits in the first one, so an ISO date is none.
_SECTION_NUMBER_CLASSES = ("statute", "regulation")
_HYPHENATED_SECTION_NUMBER = re.compile(r"[A-Z]?\d{1,3}[A-Z]?(?:-\d{1,5}[A-Z]?)+")
# Free-text row metadata fields about the text's effective or revision date.
# A note that prints any date bars the snapshot; a note never supports a start
# (one note can print several dates, and which one is the start is not shown).
EFFECTIVE_DATE_NOTE_FIELDS = (
    "effective_date_note",
    "effective_basis",
    "source_document_effective_date_note",
)
STATED_DATE_NOTE_FIELDS = EFFECTIVE_DATE_NOTE_FIELDS + (
    "source_note",
    "official_manual_revision",
    "official_revision",
    "manual_release_date",
)


@dataclass(frozen=True)
class MetadataStartDates:
    """What the unit's corpus row metadata states about the text's date.

    ``dates`` are the readable stated dates as ``(field, date)``.
    ``unreadable_fields`` name fields that state something date-like that is
    not one readable date (a timestamp, a note that prints a date): they bar
    the snapshot and support nothing. ``yearly_edition`` says that a row is part
    of one (:data:`YEARLY_EDITION_SUBTYPES`); only the kind of a date reads it.
    ``unchanged_since`` is the date since which the corpus proves the text
    unchanged. The field is then one of ``unreadable_fields`` too: the proved
    date takes the place of the snapshot. So is a field that is no proof, for
    any reason of form. A proof that gives this unit no date, because of the
    text above it, says nothing against the snapshot and is not one of them
    (:func:`candidate_start_date_evidence`). ``refused_revisions`` are the
    revision dates whose month marker does not fit: no basis, also where the
    text prints them.
    """

    dates: tuple[tuple[str, date], ...] = ()
    unreadable_fields: tuple[str, ...] = ()
    yearly_edition: bool = False
    unchanged_since: date | None = None
    refused_revisions: tuple[date, ...] = ()

    @property
    def states_a_date(self) -> bool:
        return bool(self.dates or self.unreadable_fields)


def _states_another_date(value: object, source_as_of: date | None) -> bool:
    """Whether ``value`` states a date other than the snapshot.

    A string states a date when it holds an ISO date other than
    ``source_as_of``, or when it prints a date in any other form
    (:func:`metadata_text_prints_date`). Only a value that is exactly the
    ISO ``source_as_of`` restates the snapshot. Mappings and lists are read
    at every depth; a key in :data:`MECHANICAL_DATE_FIELDS` is skipped at
    every depth. A date that is not a calendar date is never
    ``source_as_of``.
    """

    if isinstance(value, str):
        exact = _strict_iso_date(value.strip())
        if exact is not None:
            return source_as_of is None or exact != source_as_of
        return any(
            _strict_iso_date(found) != source_as_of or source_as_of is None
            for found in _ANY_ISO_DATE.findall(value)
        ) or metadata_text_prints_date(value)
    if isinstance(value, Mapping):
        return any(
            _states_another_date(item, source_as_of)
            for key, item in value.items()
            if str(key) not in MECHANICAL_DATE_FIELDS
        )
    if isinstance(value, (list, tuple)):
        return any(_states_another_date(item, source_as_of) for item in value)
    if isinstance(value, date):
        return value != source_as_of
    return False


def _is_capture_sitemap_date(
    metadata: Mapping[str, object], source_as_of: date | None
) -> bool:
    """Whether ``sitemap_lastmod`` leaves the snapshot (:data:`SITEMAP_DATE_FIELD`)."""

    value = metadata.get(SITEMAP_DATE_FIELD)
    match = _SITEMAP_DATE.fullmatch(value) if isinstance(value, str) else None
    touched = _strict_iso_date(match["day"]) if match else None
    if touched is None or source_as_of is None:
        return False
    return touched <= source_as_of and ARCHIVE_TIME_FIELD not in metadata


def _is_capture_note(value: object) -> bool:
    """Whether a capture note states only the dates of the capture work.

    Each real ISO date directly after a lead of :data:`_CAPTURE_DATE` is one.
    The rest of the note must print no date and no year in any form.
    """

    if not isinstance(value, str):
        return False
    rest = _CAPTURE_DATE.sub(
        lambda found: found[0] if _strict_iso_date(found["date"]) is None else " ",
        value,
    )
    return not (
        _ANY_YEAR.search(rest)
        or _ANY_ISO_DATE.search(rest)
        or _note_prints_any_date(rest)
    )


def _names_a_year(values: Iterable[object], source_as_of: date | None) -> bool:
    """Whether a text that names the document prints a year.

    ``source_as_of`` itself is taken out first: a path often holds it.
    """

    snapshot = "" if source_as_of is None else source_as_of.isoformat()
    return any(
        isinstance(value, str)
        and _ANY_YEAR.search(value.replace(snapshot, " ") if snapshot else value)
        for value in values
    )


def _is_own_section_number(value: object, citation_path: str | None) -> bool:
    """Whether ``value`` is the row's own section number, not a date.

    The row must be a statute or a regulation, the value must be exactly the
    last segment of its citation path, and its form must be a hyphenated
    section number. A last number from 1900 to 2099 can be a year
    ("10-01-2025"), so it stays unproven.
    """

    if not isinstance(value, str) or not isinstance(citation_path, str):
        return False
    segments = citation_path.split("/")
    return (
        len(segments) > 2
        and segments[1] in _SECTION_NUMBER_CLASSES
        and value == segments[-1]
        and _HYPHENATED_SECTION_NUMBER.fullmatch(value) is not None
        and re.search(r"-(?:19|20)\d{2}[A-Z]?\Z", value) is None
    )


def is_us_code_source_url(source_url: object) -> bool:
    """Whether ``source_url`` is an http(s) URL on exactly the US Code host."""

    if not isinstance(source_url, str):
        return False
    try:
        parts = urlsplit(source_url)
        port = parts.port
    except ValueError:
        return False
    # The whole network location is the host and at most a valid port: no user
    # part, and no backslash, which some readers take for a slash.
    return parts.scheme.lower() in {"http", "https"} and parts.netloc.lower() in {
        US_CODE_SOURCE_HOST,
        f"{US_CODE_SOURCE_HOST}:{port}",
    }


def _day_after_month(value: object) -> date | None:
    """The first day after the month ``value`` (``YYYY-MM``), or ``None``."""

    if not isinstance(value, str) or not re.fullmatch(r"[0-9]{4}-[0-9]{2}", value):
        return None
    first = _strict_iso_date(f"{value}-01")
    if first is None or first.year == date.max.year:
        return None
    return date(first.year + first.month // 12, first.month % 12 + 1, 1)


def _expression_marker_fits(metadata: Mapping[str, Any], expression: date) -> bool:
    marker = "expression_date" + MONTH_ONLY_SUFFIX
    return marker not in metadata or expression == _day_after_month(metadata[marker])


def _expression_states_a_start(
    metadata: Mapping[str, Any] | None, expression: date | None
) -> bool:
    """Whether the row says that its ``expression_date`` is the start of its text.

    It says so with a kind of :data:`EXPRESSION_START_KINDS`, or, on a row without a
    kind, with a ``tax_year`` whose January 1 the date is.
    """

    if not isinstance(metadata, Mapping) or expression is None:
        return False
    if not _expression_marker_fits(metadata, expression):
        return False
    if EXPRESSION_DATE_KIND_FIELD in metadata:
        return metadata[EXPRESSION_DATE_KIND_FIELD] in EXPRESSION_START_KINDS
    year = metadata.get(TAX_YEAR_FIELD)
    return (
        type(year) in (int, str)
        and str(year) == f"{expression.year:04d}"
        and (expression.month, expression.day) == (1, 1)
    )


def _names_a_revision_date(metadata: Mapping[str, Any]) -> bool:
    """Whether the row has a value for the revision date; a blank one is none."""

    return str(metadata.get(REVISION_DATE_FIELD) or "").strip() != ""


def _row_revision_date(record: Any, records: Sequence[Any]) -> date | None:
    """The revision date of a row: the named field, else an ``expression_date`` of
    the kind :data:`EXPRESSION_REVISION_KIND` that is neither the capture day nor
    the day of a server date of any of the unit's ``records``."""

    metadata = record.metadata or {}
    if _names_a_revision_date(metadata):
        return _strict_iso_date(metadata[REVISION_DATE_FIELD])
    if metadata.get(EXPRESSION_DATE_KIND_FIELD) != EXPRESSION_REVISION_KIND:
        return None
    expression = _strict_iso_date(record.row.expression_date)
    if (
        expression is None
        or expression == _strict_iso_date(record.row.source_as_of)
        or not _expression_marker_fits(metadata, expression)
        or expression in _server_dates(records)
    ):
        return None
    return expression


def metadata_start_dates(
    metadata: Mapping[str, Any] | None,
    *,
    source_as_of: date | None = None,
    source_url: str | None = None,
    citation_path: str | None = None,
    row_heading: str | None = None,
) -> MetadataStartDates:
    """Read the stated dates of a corpus row's metadata (see the field lists).

    A stated field with a strict ``YYYY-MM-DD`` value is a stated date. A
    stated field with any other value or with a month marker
    (:data:`MONTH_ONLY_SUFFIX`) of another month, a month marker without its
    field, a note field that prints a date, and
    any other field whose value holds an ISO date other than ``source_as_of``
    (the argument, else the metadata's own ``source_as_of``; the keys in
    :data:`MECHANICAL_DATE_FIELDS` are skipped at every depth) are
    unreadable: they bar the snapshot and support nothing. So does the
    ``text_unchanged_since`` field when it is present, with any value; the
    date that it can prove is read in :func:`candidate_start_date_evidence`.
    On a row whose ``source_url`` is a US Code URL
    (:func:`is_us_code_source_url`), the
    top-level :data:`US_CODE_CAPTURE_DATE_FIELDS` with a strict ISO date are
    skipped too. So are a top-level ``sitemap_lastmod`` that leaves the snapshot
    (:func:`_is_capture_sitemap_date`), a top-level capture note
    (:data:`CAPTURE_NOTE_FIELDS`) that states only when the corpus found or
    fetched the document (:func:`_is_capture_note`), unless the heading, the
    ``title``, the ``source_url`` or the ``citation_path`` of the row prints a
    year ("2024 Premium Chart": no other reader sees a bare year there) or no
    ``citation_path`` is given, and a field that repeats the section number at
    the end of the row's ``citation_path`` (:func:`_is_own_section_number`).
    """

    if not isinstance(metadata, Mapping):
        return MetadataStartDates()
    dates: list[tuple[str, date]] = []
    unreadable: list[str] = []
    refused_revisions: tuple[date, ...] = ()
    for name in STATED_DATE_FIELDS:
        value = metadata.get(name)
        marker = name + MONTH_ONLY_SUFFIX
        if value is None or (isinstance(value, str) and not value.strip()):
            if metadata.get(marker) is not None:
                unreadable.append(marker)
            continue
        parsed = _strict_iso_date(value.strip() if isinstance(value, str) else value)
        if parsed is None or (
            marker in metadata and parsed != _day_after_month(metadata[marker])
        ):
            if parsed is not None and name == REVISION_DATE_FIELD:
                refused_revisions = (parsed,)
            unreadable.append(name)
        else:
            dates.append((name, parsed))
    for name in STATED_DATE_NOTE_FIELDS:
        value = metadata.get(name)
        if isinstance(value, str) and _note_prints_any_date(value):
            unreadable.append(name)
        elif value is not None and not isinstance(value, str):
            unreadable.append(name)
    listed = set(STATED_DATE_FIELDS) | set(STATED_DATE_NOTE_FIELDS)
    listed |= {name + MONTH_ONLY_SUFFIX for name in STATED_DATE_FIELDS}
    capture = set(MECHANICAL_DATE_FIELDS)
    if is_us_code_source_url(source_url):
        # Only the ISO date that the US Code ingest writes is a file date.
        capture.update(
            name
            for name in US_CODE_CAPTURE_DATE_FIELDS
            if _strict_iso_date(metadata.get(name)) is not None
        )
    if source_as_of is None:
        source_as_of = _strict_iso_date(metadata.get("source_as_of"))
    if _is_capture_sitemap_date(metadata, source_as_of):
        capture.add(SITEMAP_DATE_FIELD)
    # Without the row's path its heading and URL are not known here either.
    named_year = citation_path is None or _names_a_year(
        (row_heading, metadata.get("title"), source_url, citation_path), source_as_of
    )
    for name in sorted(str(key) for key in metadata):
        if name in listed or name in capture:
            continue
        value = metadata.get(name)
        if name in CAPTURE_NOTE_FIELDS and not named_year and _is_capture_note(value):
            continue
        if _is_own_section_number(value, citation_path):
            continue
        if name == UNCHANGED_SINCE_FIELD or _states_another_date(value, source_as_of):
            unreadable.append(name)
    return MetadataStartDates(
        tuple(dates),
        tuple(unreadable),
        metadata.get("document_subtype") in YEARLY_EDITION_SUBTYPES,
        refused_revisions=refused_revisions,
    )


@dataclass(frozen=True)
class TitleMonth:
    """A title that ends in the month of its amounts ("... for January 2018").

    ``replaced_by`` is the corpus path of the section with the same title and a
    later month that has begun, if the release holds one.
    """

    title: str
    month: date
    replaced_by: str | None = None

    def refusal(self, start: date) -> str | None:
        """Why ``start`` is no start of these amounts, or ``None``."""

        if start == self.month:
            return None
        named = f"the title `{self.title}` names the month of the amounts"
        if self.replaced_by is not None:
            return f"{named}, and `{self.replaced_by}` replaces them"
        if not self.month <= start < self.month.replace(year=self.month.year + 1):
            return f"{named}, and `{start}` is not in the 12 months from it"
        return None


@dataclass(frozen=True)
class ReplacedModule:
    """The module on main that a reviewed replacement replaces."""

    # The checkout-relative path, with the jurisdiction directory.
    path: str
    content: str
    # The rules that may carry a start; ``None``: every rule. An encode of one
    # paragraph of a split names the rules of that paragraph (``split_offer``).
    carried_names: frozenset[str] | None = None


@dataclass(frozen=True)
class PageLine:
    """The effective-date line of the unit's Arizona manual page.

    Built by :func:`corpus_page_line` only for a page that prints ``last
    revised`` with an effective date, or that could not be read. ``start`` is
    the date after ``effective``, or ``None`` with the ``refusal`` that says
    why the line gives no start. A refused line still bars the snapshot, the
    ``expression_date`` and a carried start: the page dates its text.
    """

    # The corpus path of the page's last block, which prints the line.
    citation_path: str
    text: str
    start: date | None
    refusal: str | None = None
    # The whole text of the last block.
    block_text: str = ""

    @property
    def barrier(self) -> str:
        if self.refusal is not None:
            return (
                "the effective-date line of the unit's manual page gives no start ("
                f"{self.refusal})"
            )
        return (
            f"the last line of the unit's manual page, `{self.text}` in "
            f"`{self.citation_path}`, states an effective date"
        )


@dataclass(frozen=True)
class StartDateEvidence:
    """The unit's corpus metadata dates, ``source_as_of`` and ``expression_date``.

    ``problems`` names every date field that is missing, malformed or
    contradictory. A field with a problem is ``None`` and supports nothing.
    ``amendment_context`` is true when the run binds amendment or commencement
    documents. For a new candidate, ``amendment_starts`` then holds what they
    offer (``amendment_start_evidence``); ``validate`` of an existing module
    leaves such a unit alone. ``publisher_heading`` is the unit's
    recorded corpus heading when :func:`recorded_publisher_heading` shows it
    to be the unit's own publisher text, else ``None``.

    ``basis_rule`` is true for a new candidate (the encoder's resolver
    attestation is supplied): the check then applies the start-basis rule to
    every document class (:func:`start_basis`). ``stated_metadata`` is what
    the unit's corpus row metadata states (:func:`metadata_start_dates`), or
    ``None`` when no row metadata was read: unread metadata is never shown to
    state nothing, so it bars the snapshot.

    ``row_heading`` is the heading recorded on the unit's attested corpus row,
    witnessed or not: a heading that dates the text bars the snapshot in
    every class. Only the witnessed ``publisher_heading`` is a ``heading``
    basis. ``unit_citation_paths`` are the unit's requested and resolved
    corpus paths: an ``effective_period`` proof atom is start-date evidence of
    a new candidate only when it cites one of them.

    ``predecessor_rulespec`` is the signed predecessor module of a reviewed
    repair (``apply-reviewed-repair`` only; ``None`` everywhere else). A
    start that is byte-equal to the predecessor's start of the same rule and
    version is carried, not encoded: the start-basis rule leaves it alone
    (:func:`carried_start_sites`). Every changed, added or moved start is
    checked as a new candidate's.

    ``replaced_module`` is the module of main that a reviewed replacement
    replaces (the replacement promotion, only while the signed manifest can
    label the start, a local replacement trial, and an encode of one paragraph
    of a split, which gives the landed section; the last two sign nothing;
    ``None`` everywhere else). A start with no
    basis of its own may then have the basis ``carried``
    (:func:`replacement_carry_refusal`).

    ``page_line`` is the effective-date line of the unit's Arizona manual page
    (:func:`corpus_page_line`; a new candidate only), or ``None`` when the
    unit is no block of such a page or the page has no such line.

    ``effective_phrases`` are the places where the unit text prints an
    effective date (:func:`effective_date_phrases`). The revision date of the
    row metadata is then no basis (:attr:`overridden_revision_dates`).

    ``manual_prefixes`` are the prefixes of the manual numbers that the unit's
    row names (:func:`manual_prefixes`): such a number prints no date.
    """

    source_as_of: date | None
    expression_date: date | None
    problems: tuple[str, ...] = ()
    amendment_context: bool = False
    publisher_heading: str | None = None
    basis_rule: bool = False
    stated_metadata: MetadataStartDates | None = None
    row_heading: str | None = None
    unit_citation_paths: tuple[str, ...] = ()
    manual_prefixes: tuple[str, ...] = ()
    predecessor_rulespec: str | None = None
    replaced_module: ReplacedModule | None = None
    page_line: PageLine | None = None
    effective_phrases: tuple[str, ...] = ()
    # Where the text above the unit prints a start after the capture day
    # (:func:`_starts_above_after`); ``None`` when that text was not readable.
    starts_above: tuple[str, ...] | None = ()
    # The titles at and above the unit that name the month of its amounts
    # (:func:`_title_months`); ``None`` when the rows were not readable.
    title_months: tuple[TitleMonth, ...] | None = ()
    # The ``expression_date`` of the unit's row or of a component row when it is
    # the day of a server date of the same row (:func:`_server_dates`).
    server_dates: frozenset[date] = frozenset()
    # Whether the unit's row says that its ``expression_date`` states a start.
    expression_states_a_start: bool = False
    # The ``expression_date`` values of component rows that do not say it.
    unexplained_component_dates: frozenset[date] = frozenset()
    # The corpus revision dates that no printed line proves
    # (:func:`_unprinted_revision_dates`).
    unprinted_revision_dates: frozenset[date] = frozenset()
    # The text above the unit (:func:`_texts_above`), read for a replacement
    # only; ``None`` when it was not read, and then no start is carried.
    texts_above: tuple[str, ...] | None = None
    # Not compared: it holds the reader of the bound release.
    amendment_starts: AmendmentStarts | None = dataclass_field(
        default=None, compare=False
    )

    def title_refusal(self, start: date) -> str | None:
        """Why a title above the unit refuses a date that no text prints.

        A payment table is silent about its year; only the title of its section
        names it. The date of the web page then says nothing about the amounts.
        A start that the unit or its heading states is not judged here.
        """

        if self.title_months is None:
            return "the titles above the unit were not read"
        return next(filter(None, (t.refusal(start) for t in self.title_months)), None)

    @property
    def revision_dates(self) -> frozenset[date]:
        """The stated revision dates that nothing else states.

        A date that another field of :data:`STATED_DATE_FIELDS`, the heading's
        effective label or an "effective" phrase of the unit text states too
        keeps the basis that it has without the revision date. An
        ``expression_date``, of the unit or of a component row, only repeats
        the revision date. The date of a manual page's effective-date line
        (:attr:`page_line`) is no revision date either.
        """

        read = self.stated_metadata or MetadataStartDates()
        dates = read.dates + tuple(
            (REVISION_DATE_FIELD, value) for value in read.refused_revisions
        )
        others: set[date | None] = {
            value
            for name, value in dates
            if name in STATED_DATE_FIELDS and name != REVISION_DATE_FIELD
        }
        if self.page_line is not None:
            others.add(self.page_line.start)
        others.add(heading_effective_date(self.publisher_heading))
        return frozenset(
            value
            for name, value in dates
            if name == REVISION_DATE_FIELD
            and value not in others
            and not any(_phrase_states(p, value) for p in self.effective_phrases)
        )

    @property
    def overridden_revision_dates(self) -> frozenset[date]:
        """The revision dates that an effective date overrides.

        The unit text, or the effective-date line of its manual page
        (:attr:`page_line`), then dates the text, and the revision date only
        says when the page was printed. An ``expression_date`` with the same
        value is that revision date again.
        """

        if self.effective_phrases or self.page_line is not None:
            return self.revision_dates
        return frozenset()

    @property
    def unproved_revision_dates(self) -> frozenset[date]:
        """The revision dates that are no basis because no printed line proves them.

        The corpus can write one date for a whole volume, its newest revision. A
        page with an older line, or without one, then has a date that is not its
        own. A date that is no metadata basis for another reason (an effective
        date, a title above the unit) is not in this set: that reason decides.
        """

        if not self.unprinted_revision_dates:
            return frozenset()
        without = replace(self, unprinted_revision_dates=frozenset()).metadata_dates
        return self.revision_dates & self.unprinted_revision_dates & without

    @property
    def refused_revision_dates(self) -> tuple[date, ...]:
        """The revision dates that an effective date overrides.

        They are no basis, also where the page prints them. A date that only a
        title above the unit refuses is not one of them.
        """

        return tuple(
            sorted(
                value
                for value in self.revision_dates - self.metadata_dates_as_recorded
                if self.title_refusal(value) is None
            )
        )

    @property
    def title_refusals(self) -> tuple[str, ...]:
        """Why the title above the unit takes corpus metadata dates away."""

        stated = (self.stated_metadata or MetadataStartDates()).dates
        dates = {value for _name, value in stated} | {self.expression_date}
        dates = {value for value in dates if value not in (None, self.source_as_of)}
        return tuple(
            dict.fromkeys(filter(None, map(self.title_refusal, sorted(dates))))
        )

    def page_line_refusal(self, source_text: str) -> str | None:
        """Why the page's line gives this unit no start; ``None`` when it does.

        A date or a start word in the unit's own text, or a dated heading, goes
        first: the unit may state another start, and code cannot show that it
        does not. A default date of earlier encodes never has this basis.
        """

        line = self.page_line
        if line is None:
            return "the unit's page has no effective-date line"
        if line.refusal is not None or line.start is None:
            return line.refusal or "the line has no readable date"
        if line.start in NEVER_CARRIED_STARTS:
            return "earlier encodes wrote its date by default"
        if len(self.unit_citation_paths) != 1:
            return "the unit is not one whole block of the page"
        # The wide reader: it holds every place of `text_prints_any_date`.
        if carry_date_spans(scanned_source_text(source_text)):
            return "the unit's own text prints a date or words that date a start"
        if self._heading_dates_the_text():
            return "the unit's recorded heading dates its text"
        return None

    def page_line_start(self, source_text: str) -> date | None:
        """The start that the page's line gives this unit, or ``None``."""

        if self.page_line is None or self.page_line_refusal(source_text) is not None:
            return None
        return self.page_line.start

    def _page_line_barrier(self, source_text: str) -> str:
        """What the page's line bars, without its date when it gives no start.

        The text goes into the prompt and into the messages of the checks. A
        date in a sentence that offers no start is still read as an offer. The
        page's last block prints the line itself: there the date is ``printed``.
        """

        refusal = self.page_line_refusal(source_text)
        prints_it = self.page_line.citation_path in self.unit_citation_paths
        if self.page_line.refusal is not None or refusal is None or prints_it:
            return self.page_line.barrier
        return (
            "the unit's manual page has an effective-date line, and that line is no "
            f"basis for this unit either ({refusal})"
        )

    def _heading_dates_the_text(self) -> bool:
        return any(
            heading is not None
            and (
                heading_effective_date(heading) is not None
                or heading_looks_dated(heading)
            )
            for heading in (self.publisher_heading, self.row_heading)
        )

    @property
    def metadata_basis_fields(self) -> tuple[tuple[str, date], ...]:
        """The stated metadata dates that are a ``metadata`` basis.

        Every readable stated field, except that a revision or
        current-through date (:data:`CURRENCY_DATE_FIELDS`) is no basis while
        an effective-date field (:data:`EFFECTIVE_DATE_FIELDS`) states a
        date, readable or not, or an effective-date note
        (:data:`EFFECTIVE_DATE_NOTE_FIELDS`) prints one: the effective date
        then dates the text. So does an effective date in the unit text for a
        revision date (:attr:`overridden_revision_dates`), and so does the
        effective-date line of a manual page (:attr:`page_line`). A date that the
        title above the unit refuses (:meth:`title_refusal`) is no basis, and
        neither is a component ``expression_date`` that is a server date or does
        not say what it is, nor a revision date that nothing prints
        (:attr:`unproved_revision_dates`).
        """

        read = self.stated_metadata or MetadataStartDates()
        stated = read.dates
        effective = any(
            name in EFFECTIVE_DATE_FIELDS for name, _value in stated
        ) or any(
            name.removesuffix(MONTH_ONLY_SUFFIX) in EFFECTIVE_DATE_FIELDS
            or name in EFFECTIVE_DATE_NOTE_FIELDS
            for name in read.unreadable_fields
        )
        return tuple(
            (name, value)
            for name, value in stated
            if not (effective and name in CURRENCY_DATE_FIELDS)
            and value not in self.overridden_revision_dates
            and not (self.page_line is not None and name == REVISION_DATE_FIELD)
            and value not in self.unproved_revision_dates
            and self.title_refusal(value) is None
            and not (
                name == COMPONENT_EXPRESSION_DATE_FIELD
                and value in self.server_dates | self.unexplained_component_dates
            )
        )

    @property
    def dated_expression(self) -> date | None:
        """The ``expression_date`` when it dates the text, else ``None``.

        It then differs from ``source_as_of``, the row says that it states a start
        (:func:`_expression_states_a_start`), it is no revision date that the
        unit text overrides or that nothing prints, no title above the unit refuses
        it, and it is not the day of a server date (:data:`SERVER_DATE_FIELDS`).
        On a manual page with an effective-date line (:attr:`page_line`) it never
        does: there the ``expression_date`` is the revision date, and the line
        dates the text.
        """

        if (
            self.page_line is not None
            or self.expression_date is None
            or not self.expression_states_a_start
            or self.source_as_of is None
            or self.expression_date == self.source_as_of
            or self.expression_date in self.overridden_revision_dates
            or self.expression_date in self.unproved_revision_dates
            or self.title_refusal(self.expression_date) is not None
            or self.expression_date in self.server_dates
        ):
            return None
        return self.expression_date

    @property
    def unsupported_server_dates(self) -> tuple[date, ...]:
        """The server dates that no named metadata field states too."""

        return tuple(
            sorted(
                self.server_dates - self.metadata_dates - self.unproved_revision_dates
            )
        )

    @property
    def unexplained_expressions(self) -> tuple[date, ...]:
        """The ``expression_date`` values, of the unit or of a component row, that
        are no basis because their row does not say that they state a start.

        A date that is refused for another reason is not one of them.
        """

        values = set(self.unexplained_component_dates)
        if (
            self.expression_date is not None
            and self.expression_date != self.source_as_of
            and not self.expression_states_a_start
        ):
            values.add(self.expression_date)
        other = (
            self.metadata_dates
            | self.revision_dates
            | self.server_dates
            | self.overridden_currency_dates
        )
        return tuple(sorted(v for v in values - other if self.title_refusal(v) is None))

    @property
    def overridden_currency_dates(self) -> frozenset[date]:
        """Revision or current-through dates that an effective date overrides."""

        stated = (self.stated_metadata or MetadataStartDates()).dates
        kept = set(self.metadata_basis_fields)
        return frozenset(
            value
            for name, value in stated
            if name in CURRENCY_DATE_FIELDS and (name, value) not in kept
        )

    @property
    def metadata_dates(self) -> frozenset[date]:
        """The dates the corpus metadata states for this unit's text.

        The stated fields that are a basis (:attr:`metadata_basis_fields`),
        and the ``expression_date`` when the row says that it states a start
        (:attr:`dated_expression`).
        """

        dates = {value for _name, value in self.metadata_basis_fields}
        if self.dated_expression is not None:
            dates.add(self.dated_expression)
        return frozenset(dates)

    @property
    def metadata_dates_as_recorded(self) -> frozenset[date]:
        """:attr:`metadata_dates` without the three checks of what a field holds.

        Such a date can still be a printed start when a server date, a missing
        printed line or an ``expression_date`` that does not say what it is takes
        the corpus field away. An ``expression_date`` that does not say what it is
        gives a revision date no support: that date keeps its own rule. A date that is refused for
        another reason cannot.
        """

        return replace(
            self,
            server_dates=frozenset(),
            unprinted_revision_dates=frozenset(),
            expression_states_a_start=self.expression_states_a_start
            or self.expression_date not in self.revision_dates,
            unexplained_component_dates=self.unexplained_component_dates
            & self.revision_dates,
        ).metadata_dates

    @property
    def snapshot_dates(self) -> frozenset[date]:
        """``source_as_of`` and the evidence floor."""

        if self.source_as_of is None:
            return frozenset()
        return frozenset({self.source_as_of, evidence_floor(self.source_as_of)})

    def snapshot_barriers(self, source_text: str) -> tuple[str, ...]:
        """Why the snapshot is no basis for this unit; empty when it is one.

        The snapshot is a basis only when the body, the heading and the
        metadata state no date: the body prints none
        (:func:`text_prints_any_date`), neither the witnessed heading nor the
        heading recorded on the unit's row dates the text (it states no
        start, :func:`heading_effective_date`, and does not look dated,
        :func:`heading_looks_dated`), the row metadata was read and states
        none, the ``expression_date`` equals ``source_as_of``, both dates
        are readable, and the unit's Arizona manual page has no effective-date
        line (:attr:`page_line`). Every unproven case is a barrier.
        """

        barriers: list[str] = []
        if self.source_as_of is None or self.problems:
            barriers.append(
                "the corpus snapshot dates are not readable ("
                + "; ".join(self.problems or ("source_as_of is missing",))
                + ")"
            )
        if text_prints_any_date(
            without_manual_numbers(source_text, self.manual_prefixes)
        ):
            barriers.append(TEXT_PRINTS_A_DATE)
        if self._heading_dates_the_text():
            barriers.append(
                "the unit's recorded publisher heading dates the unit's text"
            )
        if self.stated_metadata is None:
            barriers.append("the unit's corpus row metadata was not read")
        elif self.stated_metadata.states_a_date:
            barriers.append("the unit's corpus row metadata states a date")
        if (
            self.expression_date is not None
            and self.source_as_of is not None
            and self.expression_date != self.source_as_of
        ):
            barrier = "the corpus `expression_date` differs from `source_as_of`"
            if self.expression_date in self.unexplained_expressions:
                barrier += ", and the row does not state it as a start"
            barriers.append(barrier)
        if self.page_line is not None:
            barriers.append(self._page_line_barrier(source_text))
        if self.starts_above is None:
            barriers.append("the text above the unit was not read")
        elif self.starts_above:
            barriers.append(
                "the text above the unit prints a start word with a date after the capture ("
                + ", ".join(f"`{phrase}`" for phrase in self.starts_above[:3])
                + ")"
            )
        titles = map(self.title_refusal, sorted(self.snapshot_dates))
        barriers += dict.fromkeys(filter(None, titles))
        return tuple(barriers)

    def snapshot_permitted(self, source_text: str) -> bool:
        return not self.snapshot_barriers(source_text)

    def unchanged_since_start(self, source_text: str) -> date | None:
        """The date since which the corpus proves the text, when it is a basis.

        It takes the place of the snapshot: it is a basis only when the field
        itself is the one thing that bars the snapshot. A text, a heading or
        another metadata field that states a date decides about the start, and
        a text can stand before its rule applies ("beginning October 1"). A
        proof under a dated text is not set at all
        (:func:`candidate_start_date_evidence`).
        """

        stated = self.stated_metadata
        if stated is None or stated.unchanged_since is None:
            return None
        without = replace(
            stated,
            unreadable_fields=tuple(
                name
                for name in stated.unreadable_fields
                if name != UNCHANGED_SINCE_FIELD
            ),
            unchanged_since=None,
        )
        if not replace(self, stated_metadata=without).snapshot_permitted(source_text):
            return None
        if self.title_refusal(stated.unchanged_since) is not None:
            return None
        return stated.unchanged_since

    @property
    def preferred_metadata_start(self) -> date | None:
        """The stated metadata date to prefer over the floor, or ``None``.

        The stated date fields that are a basis
        (:attr:`metadata_basis_fields`: the effective-date fields, or the
        revision and current-through fields only when no effective date is
        stated), their one date when they agree. When they disagree, no
        single date is named (every stated date is still a ``metadata``
        basis). Without a stated field, the ``expression_date`` when the row
        says that it states a start (:attr:`dated_expression`).
        """

        values = {
            value
            for name, value in self.metadata_basis_fields
            if name in STATED_DATE_FIELDS
        }
        if len(values) == 1:
            return next(iter(values))
        if values:
            return None
        return self.dated_expression

    @property
    def evidence_floor(self) -> date | None:
        return None if self.source_as_of is None else evidence_floor(self.source_as_of)

    @property
    def floor_barred_by_heading(self) -> bool:
        """Whether the unit's own recorded heading rules out the evidence floor.

        A witnessed publisher heading that prints a month with a year, a full
        numeric date, or a year or short date right after a temporal label,
        readable as one start or not (:func:`heading_looks_dated`), dates
        this unit's text itself, and so does a start that the heading states
        in the effective-label shape (:func:`heading_effective_date`): the
        calendar floor, which only rounds the snapshot date, then supports no
        start. A heading that states the floor itself does not bar it.
        """

        heading = self.publisher_heading
        if heading is None or self.evidence_floor is None:
            return False
        stated = heading_effective_date(heading)
        dated = stated is not None or heading_looks_dated(heading)
        return dated and stated != self.evidence_floor

    @property
    def supported_corpus_dates(self) -> frozenset[date]:
        """The scaffold and every date the corpus metadata itself supports.

        The evidence floor counts unless the unit's own recorded heading bars
        it (:attr:`floor_barred_by_heading`). This is the rule of ``validate``
        for an existing module. A new candidate (:attr:`basis_rule`) is
        checked by :func:`start_basis` instead, and the scaffold is never one
        of its supported dates.
        """

        dates = {self.expression_date, self.source_as_of}
        if not self.basis_rule:
            dates.add(SCAFFOLD_START)
        if not self.floor_barred_by_heading:
            dates.add(self.evidence_floor)
        return frozenset(item for item in dates if item is not None)


def evidence_floor(source_as_of: date) -> date:
    """First day of the first full calendar month on or after ``source_as_of``.

    This is date rounding only: the first day of a month returns itself, and
    any later day returns the first day of the next month. It does not
    establish that the source text stays the same through that month.
    """

    if source_as_of.day == 1:
        return source_as_of
    return (source_as_of.replace(day=1) + timedelta(days=32)).replace(day=1)


def _strict_iso_date(value: object) -> date | None:
    """``YYYY-MM-DD`` and nothing else; a timestamp or a blank is not a date."""

    if not isinstance(value, str) or not _ISO_DATE.fullmatch(value):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def start_date_evidence_from_metadata(
    source_metadata: Mapping[str, Any] | None,
    *,
    amendment_context: bool = False,
) -> StartDateEvidence:
    """Read ``source_as_of`` and ``expression_date`` from a resolver attestation.

    The attestation can state each field twice (top level and ``row``). A
    field that only one copy states is read from that copy. When both copies
    state it, they must be the same date. Every stated copy must be a strict
    ISO date; anything else is a problem and the field supports nothing.
    """

    attestation = (
        source_metadata.get("source_attestation")
        if isinstance(source_metadata, Mapping)
        else None
    )
    if not isinstance(attestation, Mapping):
        return StartDateEvidence(
            None,
            None,
            ("source_attestation is missing",),
            amendment_context,
        )
    row = attestation.get("row")
    values: dict[str, date | None] = {}
    problems: list[str] = []
    for name in ("source_as_of", "expression_date"):
        stated = [
            holder[name]
            for holder in (attestation, row)
            if isinstance(holder, Mapping) and holder.get(name) is not None
        ]
        parsed = {_strict_iso_date(item) for item in stated}
        if not stated:
            problems.append(f"source_attestation.{name} is missing")
            values[name] = None
        elif None in parsed:
            problems.append(f"source_attestation.{name} is not a YYYY-MM-DD date")
            values[name] = None
        elif len(parsed) != 1:
            problems.append(
                f"source_attestation.{name} and source_attestation.row.{name} differ"
            )
            values[name] = None
        else:
            values[name] = parsed.pop()
    return StartDateEvidence(
        values["source_as_of"],
        values["expression_date"],
        tuple(problems),
        amendment_context,
    )


# --------------------------------------------------------------------------
# Dates in text
# --------------------------------------------------------------------------

# "may" is left out of the case-insensitive month words: the modal verb is
# everywhere in a manual ("any 2 may be excluded"). The month May is matched
# with its capital letter only.
_MONTH_WORD = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|june?|july?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?"
)
_ORDINAL = r"(?i:st|nd|rd|th)?"
# The words that may stand between a day number and its month name:
# "15th of March", "the 15th day of March".
_DAY_OF = r"(?i:(?:\s+day)?\s+of)"
# Two digits before a four-digit year are a day, not a year: "Payment 2 June
# 15, 2026" is 15 June 2026 and no 2 June 2015. A comma, an ordinal and one
# line break may stand between; a blank line ends the date.
_BEFORE_A_YEAR = rf"{_ORDINAL}(?:[^\S\n]*,)?[^\S\n]*\n?[^\S\n]*(?:19|20)\d{{2}}(?!\d)"


def _month_forms(month: str) -> tuple[str, ...]:
    """July 17, 2026; July 17; 17 July 2026; 11 Aug 25; July 2026."""

    return (
        rf"\b{month}\s+\d{{1,2}}{_ORDINAL}(?![\d)])\b",
        rf"(?<![\d/-])\d{{1,2}}{_ORDINAL}\s+{month},?\s+\d{{2,4}}\b",
        rf"\b{month},?\s+\d{{4}}\b",
    )


_ANY_DATE = re.compile(
    "|".join(
        (
            # 2026-07-17, 7/17/2026, 07-17-26, 07/2026
            r"(?<![\d/-])\d{4}-\d{1,2}-\d{1,2}(?![\d/-])",
            r"(?<![\d/-])\d{1,2}[/-]\d{1,2}[/-]\d{2,4}(?![\d/-])",
            r"(?<![\d/-])\d{1,2}/\d{4}(?![\d/-])",
            *_month_forms(_MONTH_WORD),
            # FY26, FY 2026
            r"\bFY\s?\d{2}(?:\d{2})?\b",
            # A bare year: 1900 to 2099, not money and not a percentage.
            r"(?<![$\d,.\-/])(?:19|20)\d{2}(?![,.\-/]\d)(?!\d)(?!\s*%)",
        )
    ),
    re.IGNORECASE,
)
_MAY_DATE = re.compile("|".join(_month_forms("May")))
# The date forms of ``_ANY_DATE`` without the bare year, and a numeric date
# only with a four-digit year or as a slash date with a valid month and day
# (``3/1/26``): in row metadata a bare number such as a section (``2014``) or
# an identifier (``/us/usc/t7/s2014``) is no date, and neither is a memo or
# outline number (``PM 06-24-07``, ``WAG 03-16-02``). A month with a year
# also counts with a dash or slash (``03-2026``, ``March-2026``), and so do
# a dotted date with a valid day and month (``1.1.2026``, ``2026.01.01``), a
# day, month name and year (``01-Jan-2026``), a month name with an
# apostrophe year (``Jan '26``) and a
# month-and-year stamp alone at the start or end of a line (``10/24 VOLUME
# V``). A short date after a temporal label (``Rev. 10-24``) is read by
# :func:`metadata_text_prints_date`. These forms are shared: the unit text
# reads them too (:func:`text_prints_any_date`).
_METADATA_DATE = re.compile(
    "|".join(
        (
            r"(?<![\d/-])\d{4}-\d{1,2}-\d{1,2}(?![\d/-])",
            r"(?<![\d/-])\d{1,2}[/-]\d{1,2}[/-]\d{4}(?![\d/-])",
            # 3/1/26: a slash date with a two-digit year, with a valid month
            # and day (a memo number such as 06-24-07 has dashes).
            r"(?<![\d/-])(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/\d{2}(?![\d/-])",
            r"(?<![\d/-])\d{1,2}/\d{4}(?![\d/-])",
            # 03-2026, March-2026, Mar/2026, May-2026.
            r"(?<![\w/-])(?:0?[1-9]|1[0-2])-(?:19|20)\d{2}(?![\w/-])",
            rf"\b(?:{_MONTH_WORD}|may)[-/](?:19|20)\d{{2}}(?![\d/-])",
            # 1.1.2026, 15.03.2026, 2026.01.01: a dotted date, valid day and month.
            r"(?<![\d.])(?:0?[1-9]|[12]\d|3[01])\.(?:0?[1-9]|[12]\d|3[01])\."
            r"(?:19|20)\d{2}(?!\.?\d)",
            r"(?<![\d.])(?:19|20)\d{2}\.(?:0?[1-9]|1[0-2])\."
            r"(?:0?[1-9]|[12]\d|3[01])(?!\.?\d)",
            # 01-Jan-2026, 1/Jan/26.
            rf"(?<![\w/-])\d{{1,2}}[-/](?:{_MONTH_WORD}|may)[-/]\d{{2,4}}(?![\w/-])",
            # Jan '26.
            rf"\b(?:{_MONTH_WORD}|may)\s*'\d{{2}}(?!\d)",
            # 10/24 alone at the start of a line before a stamp in capitals,
            # or at the end of a line.
            r"(?m:^)[ \t]*(?:0?[1-9]|1[0-2])/\d{2}(?=[ \t]+[A-Z]{2,}|[ \t]*(?m:$))",
            r"(?<![\w/.-])(?:0?[1-9]|1[0-2])/\d{2}[ \t]*(?m:$)",
            *_month_forms(_MONTH_WORD),
            # FY26, FY 2026 (SFY26 reads as a temporal label with a number).
            r"\bFY\s?\d{2}(?:\d{2})?\b",
        )
    ),
    re.IGNORECASE,
)


# A day of a month without a year that the shared forms miss: "(October 1)" and
# "1 October", "15th day of March". Month names with their capital ("May", not
# "may" or "MAY"). Only the unit text and a metadata note are read for it.
_MONTH_NAME = (
    r"(?:Jan(?:uary|\.)?|Feb(?:ruary|\.)?|Mar(?:ch|\.)?|Apr(?:il|\.)?|May|June?"
    r"|July?|Aug(?:ust|\.)?|Sept?(?:ember|\.)?|Oct(?:ober|\.)?|Nov(?:ember|\.)?"
    r"|Dec(?:ember|\.)?|JAN(?:UARY)?|FEB(?:RUARY)?|MAR(?:CH)?|APR(?:IL)?|JUNE?"
    r"|JULY?|AUG(?:UST)?|SEPT?(?:EMBER)?|OCT(?:OBER)?|NOV(?:EMBER)?|DEC(?:EMBER)?)"
)
_MONTH_DAY = r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th|ST|ND|RD|TH)?"
# "Effective", then a full date, on text with single spaces: "Effective July 1,
# 2024", "effective date: 10/1/08", "effective as of October 1, 2025". The day
# after "through" is an end and "effective May 1" has no year: neither counts.
# The pattern only takes a basis away, so it also reads "no longer effective
# June 30, 2024" and a range that starts with a date.
_EFFECTIVE_FULL_DATE = re.compile(
    r"\beffective(?: dates?)? ?[:,]?"
    r"(?: (?:is|on|as of|from|with|beginning|starting))? ?"
    rf"(?:(?P<mdy_month>{_MONTH_NAME}) (?P<mdy_day>{_MONTH_DAY}),? ?"
    r"(?P<mdy_year>(?:19|20)\d\d)"
    rf"|(?P<dmy_day>{_MONTH_DAY}) (?:day )?(?:of )?(?P<dmy_month>{_MONTH_NAME}),? "
    r"(?P<dmy_year>(?:19|20)\d\d)"
    r"|(?P<num_month>\d{1,2})[/-](?P<num_day>\d{1,2})[/-]"
    r"(?P<num_year>(?:19|20)\d\d|\d\d)"
    r"|(?P<iso_year>(?:19|20)\d\d)-(?P<iso_month>\d\d)-(?P<iso_day>\d\d))(?!\d)",
    re.IGNORECASE | re.ASCII,
)
_DAY_WITHOUT_YEAR = re.compile(
    rf"\b{_MONTH_NAME}\s+{_MONTH_DAY}(?!\w|[-/.]\d)"
    rf"|(?<![\w.$/-]){_MONTH_DAY}\s+(?:day\s+)?(?:of\s+)?{_MONTH_NAME}(?!\w)"
)


# A section number that looks like a year ("section 2015(d)", "section 2015 of
# this title", "section 2024 of the Social Security Act"), in this form only:
# "section", the number, then a subsection letter ("(d)", "(aa)") without a space
# in front, or "of this title", or "of the <Name> Act", with no blank line
# between the parts. "section 2015" alone, "section 2015 (as amended)" and "in
# this section 2015" stay a year.
_SPACE = r"(?:(?!\n\s*\n)\s)+"
_SECTION_NUMBER_YEAR = re.compile(
    r"(?<![\w-])(?<!\b(?i:this)\s)(?<!\b(?i:that)\s)(?<!\b(?i:such)\s)"
    r"(?<!\b(?i:each)\s)"
    rf"[Ss]ection{_SPACE}(?P<year>(?:19|20)\d{{2}})"
    r"(?:\((?P<letter>[a-z])(?P=letter)?\)"
    rf"|{_SPACE}of{_SPACE}this{_SPACE}title\b"
    rf"|{_SPACE}of{_SPACE}the{_SPACE}[A-Z][\w'\u2019-]*,?{_SPACE}"
    rf"(?:(?:and|of|for|[A-Z][\w'\u2019-]*),?{_SPACE}){{0,8}}?Act\b)"
)


# The same number inside a whole list of sections that "of this title" or "of
# the ... Act" closes ("sections 2015, 2025(e)(1), and section 2012(m)(4) of
# this title"), and in a U.S. Code citation that a letter label or "et seq."
# follows ("7 U.S.C. 2014(d)"). "(26 U.S.C. 1986)" can be an edition: a year.
# "(d)" or "(aa)": the label of a subsection, as in the single form above.
_LETTER_LABEL = r"\((?P<letter>[a-z])(?P=letter)?\)"
_LISTED_PARAGRAPHS = r"(?:\([A-Za-z0-9]{1,5}\))*"
_LISTED_SECTION = (
    r"[1-9]\d{0,4}[a-z]{0,2}(?:-\d{1,3}[a-z]?)?(?![\w-])" + _LISTED_PARAGRAPHS
)
_LIST_JOINER = (
    rf"(?:,{_SPACE}(?:(?:and|or){_SPACE})?|{_SPACE}(?:and|or){_SPACE})"
    rf"(?:[Ss]ections?{_SPACE})?"
)
_SECTION_LIST = re.compile(
    r"(?<![\w-])"
    rf"(?P<list>[Ss]ections?{_SPACE}{_LISTED_SECTION}"
    rf"(?:{_LIST_JOINER}{_LISTED_SECTION}){{1,20}})"
    rf"{_SPACE}of{_SPACE}(?:this{_SPACE}title\b|the{_SPACE}"
    rf"(?P<name>[A-Z][\w'\u2019-]*,?{_SPACE}"
    rf"(?:(?:and|of|for|[A-Z][\w'\u2019-]*),?{_SPACE}){{0,8}}?)?(?P<act>Act)\b)"
)
_POINTS_AT_THIS_TEXT = re.compile(
    r"\b(?:this|that|such|each|these|those)\Z", re.IGNORECASE
)
_LIST_MEMBER = re.compile(
    rf"(?:(?P<word>[Ss]ections?){_SPACE})?(?P<number>[1-9]\d{{0,4}})"
    r"(?P<suffix>[a-z]{0,2}(?:-\d{1,3}[a-z]?)?)(?![\w-])"
    rf"(?P<paragraphs>{_LISTED_PARAGRAPHS})"
)
_US_CODE_NUMBER_YEAR = re.compile(
    rf"(?<![\w.$-])\d{{1,2}}{_SPACE}U\.?\s?S\.?\s?C\.?(?:\s?A\.?)?{_SPACE}"
    r"(?:§{1,2}\s*)?(?P<year>(?:19|20)\d{2})"
    rf"(?={_LETTER_LABEL}|{_SPACE}et{_SPACE}seq)"
)


# The year in the name of an Act that only names a law ("payments under Title I
# of the Domestic Volunteer Service Act of 1973"), in three forms only. The
# name stands as the law that something is paid or required under, that defines
# or describes something, or that something accords with:
# - a noun of :data:`_UNDER_AN_ACT`, "under", an optional locator ("section
#   6(d)(2) of the") and the name;
# - "defined in" or "described in", a locator and the name;
# - "in accordance with", a locator and the name.
# The name is capitalized words in one sentence, "Act of" and a year up to 2019:
# a rule of this decade often starts with the Act that it names. A full stop
# inside the name follows a single initial only ("Carl D. Perkins"), and a word
# that opens a sentence ("The", "Under") is no name word. A text with a listed
# word that can date something (:data:`_CAN_DATE`, anywhere in the unit) keeps
# every Act year; that list only narrows. Any other year of an Act or of a
# public law stays a stated date (7 U.S.C. 2016(f)(3): "Effective on the date
# of enactment of the ... Act of 2008").
_UNDER_AN_ACT = (
    r"(?:[Pp]rograms?|[Pp]ayments?|[Bb]enefits?|[Aa]llowances?|[Aa]ssistance"
    r"|[Rr]equirements?)"
)
_ACT_LOCATOR = (
    rf"(?:[Ss]ection|[Tt]itle){_SPACE}(?:\d{{1,4}}|[IVX]{{1,6}})"
    rf"(?:\([A-Za-z0-9]{{1,5}}\))*(?:{_SPACE}\([^()\d]{{1,60}}\))?{_SPACE}of{_SPACE}"
)
_ACT_NAME_WORD = (
    r"(?!(?:The|This|That|These|Those|Such|An?|It|If|When|Where|Under|By|In|On|At"
    r"|For|From|With|As|No|All|Any|Each|Every|Act)\b)"
    r"(?:[A-Z]\.|[A-Z][\w'\u2019-]*,?)"
)
_ACT_NAME = (
    rf"(?:the{_SPACE})?{_ACT_NAME_WORD}{_SPACE}"
    rf"(?:(?:and|of|for|{_ACT_NAME_WORD}){_SPACE}){{0,12}}?"
    rf"Act{_SPACE}of{_SPACE}(?P<year>19\d{{2}}|20[01]\d)"
    r"(?!\d)"
)
_ACT_NAME_YEAR = re.compile(
    rf"\b(?:{_UNDER_AN_ACT}{_SPACE}under{_SPACE}(?:the{_SPACE})?(?:{_ACT_LOCATOR})?"
    rf"|(?:(?:defined|described){_SPACE}in|[Ii]n{_SPACE}accordance{_SPACE}with)"
    rf"{_SPACE}{_ACT_LOCATOR})"
    rf"{_ACT_NAME}"
)
_CAN_DATE_WORDS = (
    # A stem with every ending, so that no form of the word is missed.
    r"effect\w*",
    "eff",
    r"re-?enact\w*",
    r"enact\w*",
    r"pass(?:age|ed|es|ing)",
    r"becom\w*",
    "became",
    r"adopt\w*",
    r"sign(?:ed|ing|ature)",
    "since",
    "after",
    r"afterwards?",
    "thereafter",
    "hereafter",
    "before",
    "prior",
    r"previous(?:ly)?",
    "earlier",
    "later",
    "until",
    "till",
    "through",
    "thru",
    "upon",
    r"as\s+of",
    r"time\s+of",
    r"wake\s+of",
    r"first\s+time",
    r"first\s+appl\w*",
    r"beg[aiu]n\w*",
    r"commenc\w*",
    r"start\w*",
    r"end(?:s|ed|ing)?",
    r"ceas\w*",
    r"no\s+longer",
    r"expir\w*",
    r"sunset\w*",
    r"terminat\w*",
    r"date[sd]?",
    r"in\s+force",
    "operative",
    r"retroactive(?:ly)?",
    r"amend\w*",
    r"repeal\w*",
    r"revis\w*",
    r"replac\w*",
    r"chang\w*",
    r"rais\w*",
    r"increas\w*",
    r"decreas\w*",
    r"added",
    "new",
    "now",
    r"(?:fiscal|calendar|tax|taxable|plan|program)\s+years?",
)
_CAN_DATE = re.compile(r"\b(?:" + "|".join(_CAN_DATE_WORDS) + r")\b", re.IGNORECASE)


def _act_name_years(text: str) -> Iterator[tuple[int, int]]:
    """The years in a form of :data:`_ACT_NAME_YEAR`; none in a text that can date."""

    if _CAN_DATE.search(text) is None:
        for found in _ACT_NAME_YEAR.finditer(text):
            yield found.span("year")


def _listed_section_years(text: str) -> Iterator[tuple[int, int]]:
    """The year-shaped section numbers of each closed list of sections.

    A number with a paragraph letter, or with its own word "section", is a
    section. A bare one is a section only after the plural "sections", when
    every number of the list has four digits and the only "and" or "or" stands
    before the last one: "sections 7(a) and 9(b), 2026, and section 8(b) of
    this title" and "sections 1601 and 1602, 2024, and section 1603 of this
    title" keep their year. Before "the Act" without a name, a number without a
    paragraph letter also needs another member that has one.
    """

    for found in _SECTION_LIST.finditer(text):
        start = found.start("list")
        before = start
        while before > 0 and text[before - 1].isspace():
            before -= 1
        if _POINTS_AT_THIS_TEXT.search(text, max(0, before - 8), before):
            continue
        members = list(_LIST_MEMBER.finditer(found["list"]))
        closed = (
            found["act"] is None
            or found["name"] is not None
            or any(re.match(_LETTER_LABEL, member["paragraphs"]) for member in members)
        )
        gaps = [
            found["list"][left.end() : right.start()]
            for left, right in zip(members, members[1:], strict=False)
        ]
        joined = [bool(re.search(r"\b(?:and|or)\b", gap)) for gap in gaps]
        bare_is_section = (
            members[0]["word"].lower() == "sections"
            and all(len(member["number"]) == 4 for member in members)
            and joined == [False] * (len(gaps) - 1) + [True]
        )
        for member in members:
            if re.fullmatch(r"(?:19|20)\d{2}", member["number"]) and (
                re.match(_LETTER_LABEL, member["paragraphs"])
                or (
                    closed
                    and not member["paragraphs"]
                    and ((member["word"] or "").lower() == "section" or bare_is_section)
                )
            ):
                yield start + member.start("number"), start + member.end("number")


def _without_name_and_section_years(text: str) -> str:
    """``text`` with each year blanked that is a section number or only names an Act."""

    spans = {
        *(match.span("year") for match in _SECTION_NUMBER_YEAR.finditer(text)),
        *(match.span("year") for match in _US_CODE_NUMBER_YEAR.finditer(text)),
        *_listed_section_years(text),
        *_act_name_years(text),
    }
    for start, end in sorted(spans, reverse=True):
        text = text[:start] + "#" * (end - start) + text[end:]
    return text


def effective_date_phrases(text: str) -> tuple[str, ...]:
    """The places where ``text`` prints "effective" directly before a full date."""

    text = " ".join(text.split())
    return tuple(dict.fromkeys(m.group(0) for m in _EFFECTIVE_FULL_DATE.finditer(text)))


def _phrase_states(phrase: str, value: date) -> bool:
    """Whether an :func:`effective_date_phrases` phrase states ``value``.

    Reads every form that the phrase pattern reads. A two-digit year matches
    the year with the same last two digits.
    """

    match = _EFFECTIVE_FULL_DATE.fullmatch(phrase)
    if match is None:
        return False
    parts = {
        name.rpartition("_")[2]: text
        for name, text in match.groupdict().items()
        if text is not None
    }
    month = parts["month"]
    number = int(month) if month.isdigit() else _MONTH_NUMBERS[month[:3].lower()]
    day = int(re.match(r"\d+", parts["day"]).group())
    year = value.year if len(parts["year"]) == 4 else value.year % 100
    return (number, day, int(parts["year"])) == (value.month, value.day, year)


def text_prints_any_date(text: str) -> bool:
    """Whether ``text`` prints anything that reads as a calendar date or year.

    Deliberately broad: every form that a metadata string can print
    (:func:`metadata_text_prints_date`: one shared pattern set), and also a
    bare year and a numeric date with a two-digit year (``07-17-26``), which
    in metadata are identifiers. Such a unit text is not date-silent: it bars
    the snapshot. So does a day of a month without a year (``(October 1)``,
    ``1 October``), and a range of years (``2026-27``,
    :func:`prints_year_range`). The year of an Act's name or of a public law citation is a
    year like any other, but a year behind a hyphen (``P.L.260-2013``) is not
    read; nor is a section number, or the year of an Act that only names a law,
    in a form of :func:`_without_name_and_section_years`.
    """

    return (
        _legacy_text_prints_any_date(_without_name_and_section_years(text))
        or prints_year_range(text)
        or metadata_text_prints_date(text)
        or bool(_DAY_WITHOUT_YEAR.search(text))
    )


def _date_matches(text: str) -> Iterator[tuple[int, int]]:
    """Each match of the patterns of :func:`text_prints_any_date`, unsorted."""

    without_years = _without_name_and_section_years(text)
    for pattern, read in (
        (_ANY_DATE, without_years),
        (_MAY_DATE, without_years),
        (_METADATA_DATE, text),
        (_MAY_DATE, text),
        (_DAY_WITHOUT_YEAR, text),
    ):
        for match in pattern.finditer(read):
            found = match.group()
            yield (
                match.end() - len(found.lstrip()),
                match.start() + len(found.rstrip()),
            )
    yield from year_ranges(text)
    if _LABEL_ANYWHERE.search(text):
        # The heading reader folds the whitespace; ``offsets`` leads back.
        offsets: list[int] = []
        for word in re.finditer(r"\S+", text):
            offsets.extend(range(word.start(), word.end() + 1))
        for start, end in _heading_date_spans(_folded_heading(text)):
            yield offsets[start], offsets[end - 1] + 1


def printed_date_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Every place where :func:`text_prints_any_date` sees a date, in order.

    The detector decides when the list is complete: the found places are
    blanked and the text is read again, until the detector sees no date in
    the rest. Matches that overlap are one place, and so are a day of a month
    and the year behind it (``October 1, 2008``).
    """

    places: list[tuple[int, int]] = []
    rest = text
    while text_prints_any_date(rest):
        found = list(_date_matches(rest))
        if not found:
            raise ValueError("a printed date has no place in the text")
        places += found
        for start, end in found:
            rest = rest[:start] + "#" * (end - start) + rest[end:]
    merged: list[tuple[int, int]] = []
    for start, end in sorted(places):
        if merged and (
            start < merged[-1][1]
            or (
                _DAY_WITHOUT_YEAR.fullmatch(text[slice(*merged[-1])])
                and re.fullmatch(r",?[^\S\n]*\n?[^\S\n]*", text[merged[-1][1] : start])
                and re.fullmatch(r"(?:19|20)\d{2}", text[start:end])
            )
        ):
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((start, end))
    return tuple(merged)


# --------------------------------------------------------------------------
# Dates that only the carried start reads
#
# :func:`text_prints_any_date` also decides the snapshot basis of a new module,
# and it misses the forms below. A missed date lets a replacement keep an old
# start without a review, so :func:`carry_date_spans` reads them too. A reviewed
# record can lift each place.
# --------------------------------------------------------------------------

_RANGE_DASH = r"\s?[-/\u2010-\u2015\u2212]\s?"
_YEAR = r"(?:19|20)\d{2}"
_TWO_DIGIT_MONTH_DAY = r"(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])"
_ORDINAL_WORDS = tuple(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh "
    "twelfth thirteenth fourteenth fifteenth sixteenth seventeenth eighteenth "
    "nineteenth twentieth twenty-first twenty-second twenty-third twenty-fourth "
    "twenty-fifth twenty-sixth twenty-seventh twenty-eighth twenty-ninth "
    "thirtieth thirty-first".split()
)
_ORDINAL_WORD = (
    "(?i:"
    + "|".join(
        word.replace("-", r"[-\s]") for word in sorted(_ORDINAL_WORDS, reverse=True)
    )
    + "|last)"
)
# The month names of the day forms, and "MAY" in capitals before a day only.
_NAMED_MONTH = rf"{_MONTH_NAME}(?![A-Za-z])"
_CARRY_DATE = re.compile(
    "|".join(
        (
            # 1994-95, 2008/2009, 2008-2010
            rf"(?<![\d.,$/-]){_YEAR}{_RANGE_DASH}(?:{_YEAR}|\d{{2}})(?!\d|[-/]\d)",
            # 20081001, 10012008
            rf"(?<![\w.$-])(?:{_YEAR}{_TWO_DIGIT_MONTH_DAY}"
            rf"|{_TWO_DIGIT_MONTH_DAY}{_YEAR})(?!\w)",
            # 10.1.08
            r"(?<![\w.$-])(?:0?[1-9]|1[0-2])\.(?:0?[1-9]|[12]\d|3[01])\.\d{2}"
            r"(?![\w-]|\.\d)",
            # Oct. \u201908 (the shared forms read the straight mark only)
            rf"\b(?:{_MONTH_NAME}|MAY)\s*\u2019\d{{2}}(?!\d)",
            # MAY 1
            rf"\bMAY\s+{_MONTH_DAY}(?!\w|[-/.]\d)",
            # October first, the first day of October, the last day of June
            rf"\b(?:{_NAMED_MONTH}|MAY)\s+(?i:the\s+)?{_ORDINAL_WORD}\b",
            rf"\b{_ORDINAL_WORD}\s+(?i:day\s+)?(?i:of\s+)(?:{_NAMED_MONTH}|MAY\b)",
        )
    )
)
_TIME_WORD = (
    r"(?:(?i:days?|dates?|weeks?|months?|quarters?|years?|periods?|enactment"
    rf"|immediately|retroactively)\b|{_NAMED_MONTH})"
)
# Words that date a start without a date. "effective date" alone is left out: the
# corpus uses it for the date of a notice, a claim or an action (1.1 percent of
# its silent units). "The effective date of this section" is read.
_START_WORDS = re.compile(
    "|".join(
        (
            r"\bdate\s+of\s+(?:the\s+)?enactment\b",
            r"\b(?:after|before|on|upon|since|following|of)\s+(?:the\s+)?enactment\b",
            rf"\b(?:tak(?:es?|ing|en)|took|becom(?:es?|ing)|became)\s+effect(?:ive)?\b"
            rf"[^.;:]{{0,60}}?\b(?:passage|publication|(?-i:{_TIME_WORD}))",
            r"\b(?:shall|will)\s+(?:only\s+)?apply\b[^.;:]{0,80}?\b(?:beginning|begins?"
            r"|commencing|starting|on\s+(?:or|and)\s+after|after|before|as\s+of|until"
            rf"|effective|prior\s+to)\b[^.;:]{{0,30}}?\b(?-i:{_TIME_WORD})",
            rf"\beffective\s+(?!dates?\b)[^.;:]{{0,40}}?\b(?-i:{_TIME_WORD})",
            r"\beffective\s+dates?\s+of\s+(?:this|the)\s+(?:act|amendments?|article"
            r"|chapter|law|paragraph|part|regulations?|rules?|section|statute"
            r"|subchapter|subdivision|subparagraph|subsection|subtitle|title)\b",
            r"\b(?:beginning|commencing|starting)\s+(?:(?:in|on|with|from)\s+)?"
            rf"(?:the\s+month\s+of\s+)?(?-i:{_NAMED_MONTH})",
        )
    ),
    re.IGNORECASE,
)


def carry_date_spans(text: str) -> tuple[tuple[int, int], ...]:
    """Every place that a silent source must not have, for a carried start.

    The places of :func:`printed_date_spans`, the date forms that it misses
    (:data:`_CARRY_DATE`; matches that overlap are one place), and the words
    that date a start (:data:`_START_WORDS`) where no date stands in them. The
    year of an Act that only names a law counts here: it can be later than the
    old start, and then the text is newer than the start.
    """

    dates = [*printed_date_spans(text), *_act_name_years(text)]
    dates += [match.span() for match in _CARRY_DATE.finditer(text)]
    places: list[tuple[int, int]] = []
    for start, end in sorted(dates):
        if places and start < places[-1][1]:
            places[-1] = (places[-1][0], max(end, places[-1][1]))
        else:
            places.append((start, end))
    words = [
        match.span()
        for match in _START_WORDS.finditer(text)
        if all(match.end() <= start or end <= match.start() for start, end in places)
    ]
    return tuple(sorted(places + words))


# The parts of a date as a reviewed record quotes it (:func:`_date_parts`).
_PART_YEAR = r"(?P<y>(?:19|20)\s?\d{2}|['\u2019]\d{2}|\d{2})(?!\d)"
_PART_MONTH = r"\b(?P<m>[A-Za-z]{3,9})\b\.?"
_OF = r"(?:,|\s|\bday\b|\bof\b|\bthe\b|[-/])*"
_DATE_PARTS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        # Not the "2008-9-30" of 10-1-2008-9-30-2009.
        r"(?<!\d)(?<!\d[-./])(?P<y>\d{4})(?P<s>[-./])(?P<m>\d{1,2})(?P=s)"
        r"(?P<d>\d{1,2})(?!\d)",
        r"(?<!\d)(?P<m>\d{1,2})(?P<s>[-./])(?P<d>\d{1,2})(?P=s)"
        r"(?P<y>\d{4}|\d{2})(?!\d)",
        r"(?<!\d)(?P<y>(?:19|20)\d{2})(?P<m>\d{2})(?P<d>\d{2})(?!\d)",
        r"(?<!\d)(?P<m>\d{2})(?P<d>\d{2})(?P<y>(?:19|20)\d{2})(?!\d)",
        rf"(?<!\d)(?P<d>\d{{1,2}})(?:st|nd|rd|th)?{_OF}{_PART_MONTH}(?:{_OF}{_PART_YEAR})?",
        rf"{_PART_MONTH}{_OF}(?P<d>\d{{1,2}})(?!\d)(?:st|nd|rd|th)?(?:{_OF}{_PART_YEAR})?",
        rf"{_PART_MONTH}{_OF}{_PART_YEAR}",
        rf"\b(?P<w>{_ORDINAL_WORD}){_OF}{_PART_MONTH}",
        rf"{_PART_MONTH}{_OF}(?P<w>{_ORDINAL_WORD})\b",
        _PART_MONTH,
        # 10/2008; 10/08 is a month with a year, or a month with a day.
        r"(?<!\d)(?P<m>\d{1,2})[-/](?P<y>\d{4})(?!\d)",
        r"(?<!\d)(?P<m>\d{1,2})[-/](?P<y>\d{2})(?!\d)",
        r"(?<!\d)(?P<y>(?:19|20)\d{2})(?!\d)",
        # The "95" of 1994-95, whose first year is blanked by now, and of FY 95.
        r"(?:\A|####\s?[-/\u2010-\u2015\u2212]\s?|FY\s?)(?P<y>\d{2})(?!\d)",
    )
)
_FISCAL_YEAR_BEFORE = re.compile(
    r"\b(?:(?:fiscal|school|program|plan|award|benefit)\s+years?|[FS]?FY)[\s\d,-]*"
    r"(?:(?:and|or|through|to)[\s\d,-]*)*$",
    re.IGNORECASE,
)
_ACT_NAME_BEFORE = re.compile(r"\b(?:Acts?|Amendments?)\s+of\s+$")


def _date_parts(printed: str) -> Iterator[tuple[int | None, int | None, int | None]]:
    """``(year, month, day)`` of each date in a recorded place.

    A part that the place does not print is ``None``; a year of two digits
    stays one. Numbers that can be read in two orders give both.
    """

    for pattern in _DATE_PARTS:
        for match in reversed(list(pattern.finditer(printed))):
            parts = match.groupdict()
            name = parts.get("m")
            if name is not None and not name.isdigit():
                if re.fullmatch(rf"(?:{_MONTH_WORD}|may)", name, re.IGNORECASE) is None:
                    continue
                if name == "may" and not any(map(parts.get, "dyw")):
                    continue  # The verb: "the State may pay".
                month = _MONTH_NUMBERS[name[:3].lower()]
            else:
                month = int(name) if name is not None else None
            word = parts.get("w")
            if word is not None:
                word = "-".join(re.split(r"[-\s]+", word.lower()))
                day = _ORDINAL_WORDS.index(word) + 1 if word in _ORDINAL_WORDS else None
            else:
                day = int(parts["d"]) if parts.get("d") else None
            year = re.sub(r"\D", "", parts.get("y") or "")
            yield int(year) if year else None, month, day
            if day and not year:  # "Oct 08" is a day, or a month with a year.
                yield day, month, None
            if name is not None and name.isdigit() and (day or len(year) == 2):
                yield int(year) if day else None, day or int(year), month
                if not day:
                    yield None, month, int(year)
            printed = (
                printed[: match.start()]
                + "#" * len(match.group())
                + printed[match.end() :]
            )


def _is_yearly_day(text: str, place: tuple[int, int]) -> bool:
    """Whether the place is a day that comes back each year.

    ``each October 1`` or ``October 1 of every year``. A day without these words
    (``takes effect on October 1``) can be a start.
    """

    start, end = place
    return _DAY_WITHOUT_YEAR.fullmatch(text[start:end]) is not None and bool(
        re.search(r"\b(?:each|every)\s+\Z", text[max(0, start - 20) : start], re.I)
        or re.match(r"\s+(?:of\s+)?(?:each|every)\s+year\b", text[end:], re.I)
    )


def _agrees_with_start(text: str, place: tuple[int, int], start: date) -> bool:
    """Whether nothing in the printed date at ``place`` differs from ``start``.

    Each part that is printed counts, and a part that is not printed does not
    differ: ``October 1`` agrees with every start on an October 1, and
    ``2008`` with every start in 2008. A fiscal year agrees with a start in
    the year before too. A bare year in the name of an Act (``Act of 2008``)
    agrees with nothing.
    """

    printed, before = text[slice(*place)], text[max(0, place[0] - 80) : place[0]]
    if re.fullmatch(_YEAR, printed) and (
        _ACT_NAME_BEFORE.search(before) or re.match(r"\s+Act\b", text[place[1] :])
    ):
        return False
    fiscal = bool(_FISCAL_YEAR_BEFORE.search(before) or re.match(r"[FS]?FY", printed))
    for year, month, day in _date_parts(printed):
        if (year, month, day) == (None, None, None):
            continue
        years = {start.year, start.year + 1} if fiscal else {start.year}
        if (
            (year is None or year in years or year in {item % 100 for item in years})
            and month in (None, start.month)
            and day in (None, start.day)
        ):
            return True
    return False


def _note_prints_any_date(text: str) -> bool:
    """:func:`text_prints_any_date` for a metadata note: a section number counts."""

    return (
        _legacy_text_prints_any_date(text)
        or metadata_text_prints_date(text)
        or bool(_DAY_WITHOUT_YEAR.search(text))
    )


def _legacy_text_prints_any_date(text: str) -> bool:
    """The unit-text forms that are not metadata forms (bare year, 07-17-26).

    Alone, this is also the earlier reader of the manual-only check of
    ``validate`` (:func:`date_silent_start_issues` without the basis rule),
    which takes a unit that prints a date out of that check: a broader
    reader there would check fewer existing modules.
    """

    return bool(_ANY_DATE.search(text) or _MAY_DATE.search(text))


def _month_alternatives(month: int) -> str:
    """The month's name as a pattern that is matched case-sensitively.

    The full name and its first three letters (``Sept`` too), capitalized
    or in capitals. May only as ``May``: the verb "may" (also "MAY" in a
    heading in capitals) is everywhere in a manual.
    """

    full = calendar.month_name[month]
    names = [full] if len(full) <= 3 else [full, rf"{full[:3]}\.?"]
    if month == 9:
        names.append(r"Sept\.?")
    if month != 5:
        names += [name.upper() for name in names]
    return "(?:" + "|".join(names) + ")"


# What must stand directly in front of a month-level date (``March 2026``,
# ``03/2026``) for it to print the first of that month: a word that dates a
# start or an edition ("effective", "revised", "beginning"), or "(for the)
# benefit month of". Any other text in front may name a part of the month ("the
# fifteenth day of", "the end of", "mid-", "15-") or its end ("through"), so
# the date is not read. A parenthesis ("(03/2026)") is no dating text: it also
# closes "repealed (03/2026)" and a law citation.
#
# The dating text itself must open its clause: directly in front of it stands
# the start of the text, a blank line, a character that is no letter ("Page 15
# Rev.", "The limit is $50, effective"), or a form of "be" or "become". After
# any other word the date is not read, so "no longer effective March 2026"
# prints nothing. The condition sees only that one word: "will no longer be
# effective March 2026" still prints (a known limit).
#
# Every word in the list has a reading in the published corpus. A form without
# one ("eff.", "revision", "amended") is not in the list. "Effective date",
# "issue date" and "revision date" are labels (:func:`text_prints_date`). "As
# of" and "for the month of" are not read: most of their corpus readings date a
# fact, a claim or an example month, not a start.
_MONTH_LEVEL_WORDS = (
    "effective",
    "revised",
    "rev",
    "updated",
    "issued",
    "dated",
    "beginning",
    "starting",
    "commencing",
)
_MONTH_LEVEL_LEAD = re.compile(
    r"(?:^|\n\s*\n|[\d_]|[^\w\s]|\b(?:is|are|was|were|be|becomes?|became))\s*"
    r"(?<!\w[-\u2010\u2011])"
    rf"\b(?:(?:{'|'.join(_MONTH_LEVEL_WORDS)})\b\.?"
    r"\s*:?\s*(?:(?:in|with|for)\s+)?(?:the\s+month\s+of\s+)?"
    r"|(?:for\s+the\s+)?benefit\s+month\s+of\s+)$",
    re.IGNORECASE,
)


def _month_level_lead(text: str, start: int) -> bool:
    """Whether a month-level date at ``start`` prints the first of the month."""

    before = text[max(0, start - _LABEL_WINDOW) : start]
    if start > _LABEL_WINDOW:
        # The window does not begin at the start of the text: no clause opens there.
        before = "x" + before
    return bool(_MONTH_LEVEL_LEAD.search(before))


def text_prints_date(text: str, value: date) -> bool:
    """Whether ``text`` prints exactly the calendar date ``value``.

    Day-level forms: ``2026-03-01``, ``3/1/2026``, ``03-01-26``,
    ``March 1, 2026``, ``1 Mar 2026``, ``1st of March, 2026``, ``the 1st day
    of March, 2026``. For the first day of a month, the month-level forms
    ``March 2026`` and ``03/2026`` also count, but only directly after an
    explicit date label (``ISSUE DATE 08/2020``, ``Effective Date: March
    2026``, ``Revision Date``: label and month name in any case), or after a
    text that dates a start or an edition (``effective March 2026``, ``Rev.
    3/2026``: :func:`_month_level_lead`). Any other text in front may name a
    part of the month (``15 March 2026``, ``the fifteenth day of March,
    2026``, ``the end of March 2026``).
    """

    return next(_printed_date_starts(text, value), None) is not None


# The citation of an issue of a register, with the issue's date alone in the
# brackets: "13 DE Reg. 1335 (04/01/10)", "62 Fed. Reg. 61344 (Nov. 17, 1997)".
# The date says when the issue appeared. The rule in it has its own date
# ("effective October 11, 2019 23 DE Reg. 308 (10/01/19)").
# The names are a closed list: the federal register and the state registers of
# the numeric recall rule for history notes. A federal citation also writes the
# date behind a comma ("62 FR 61344, November 17, 1997"). The volume can be
# missing, because a quote can lose it, but not before "FR", which can also name
# a form.
_FEDERAL_REGISTER = (
    r"(?:\d{1,3}\s+FR|(?:\d{1,3}\s+)?(?:Fed\.[ \t]*Reg\.|Federal[ \t]+Register))"
)
_STATE_REGISTER = (
    r"(?:\d{1,3}\s+)?(?:"
    + "|".join(name for names in STATE_REGISTER_REPORTERS.values() for name in names)
    + ")"
)
_REGISTER_PAGE = r"\d[\d,]*(?:\s?[-\u2013]\s?\d[\d,]*)?(?:,\s\d+)?"
_ISSUE_DAY = r"[A-Z][a-z]{2,8}\.?\s+\d{1,2},\s+\d{4}"
_REGISTER_CITATION_DATE = re.compile(
    rf"(?<![\w.,/-])(?:{_FEDERAL_REGISTER}|{_STATE_REGISTER})\s+"
    rf"{_REGISTER_PAGE}(?:\s\(Final\))?\s?\(\s?"
    rf"(?P<date>\d{{1,2}}/\d{{1,2}}/(?:\d{{4}}|\d{{2}})|{_ISSUE_DAY})(?=\s?\))"
    rf"|(?<![\w.,/-]){_FEDERAL_REGISTER}\s+"
    rf"{_REGISTER_PAGE}\s?,\s(?P<day>{_ISSUE_DAY})(?!\d)"
)


def without_register_citation_dates(text: str) -> str:
    """``text`` with each date of a register citation blanked, at equal length."""

    return _REGISTER_CITATION_DATE.sub(
        lambda found: (
            found[0][: -len(found[found.lastgroup])] + " " * len(found[found.lastgroup])
        ),
        text,
    )


def _register_citation_of(text: str, start: str) -> str | None:
    """The register citation that is the one print of ``start`` in the text."""

    day = _strict_iso_date(start)
    if day is None or text_prints_date(without_register_citation_dates(text), day):
        return None
    return next(
        (
            " ".join(found[0].split())
            for found in _REGISTER_CITATION_DATE.finditer(text)
            if text_prints_date(found[found.lastgroup], day)
        ),
        None,
    )


def _printed_date_starts(text: str, value: date) -> Iterator[int]:
    """Where ``text`` prints ``value``, in the forms of :func:`text_prints_date`."""

    year, month, day = value.year, value.month, value.day
    name = _month_alternatives(month)
    ordinal = _ORDINAL
    year_forms = rf"(?:{year:04d}|{year % 100:02d})"
    patterns = [
        rf"(?<![\d/-]){year:04d}-0?{month}-0?{day}(?![\d/-])",
        rf"(?<![\d/-])0?{month}[/-]0?{day}[/-]{year_forms}(?![\d/-])",
        rf"\b{name}\s+0?{day}{ordinal},?\s+{year:04d}(?!\d)",
        rf"(?<![\d/-])0?{day}{ordinal}\s+{name},?\s+{year:04d}(?!\d)",
        rf"(?<![\d/-])0?{day}{ordinal}\s+{name},?\s+{year % 100:02d}(?!\d)"
        rf"(?!{_BEFORE_A_YEAR})",
        # With "of" only a four-digit year: "Directive 21 of February 12, 2013"
        # is no 21 February 2012.
        rf"(?<![\d/-])0?{day}{ordinal}{_DAY_OF}\s+{name},?\s+{year:04d}(?!\d)",
    ]
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            yield match.start()
    if day != 1:
        return
    numeric = rf"(?<![\d/-])0?{month}/{year:04d}(?![\d/-])"
    named = rf"\b{name},?\s+{year:04d}(?!\d)"
    for match in re.finditer(
        rf"\b(?:issue|effective|revision)\s+date\s*:?\s*(?P<date>{numeric}|{named})",
        text,
        re.IGNORECASE,
    ):
        yield match.start("date")
    for pattern in (numeric, named):
        for match in re.finditer(pattern, text):
            if _month_level_lead(text, match.start()):
                yield match.start()


# What stands directly in front of a date in a manual, as far as it says that no
# rule of the page starts there (#2941): the end of a period or of a rule, also as
# a beginning that the text negates (`end`), "after" (`after`), or inside a sentence
# the day of an event (`event`) or since when somebody has a status (`since`).
# "Takes effect on" is none of them, and a capital opens the sentence of a rule
# ("Beginning January 1, 2011, we"). On folded text, as below: a blank line ends
# the sentence, and a single line break is a wrap.
_START_WORD = (
    r"(?:effective|operative|(?:in|takes?|took|into) effect|in force"
    r"|into (?:force|operation)|beg(?:ins?|an)|start(?:s|ed)?|commence[sd]?)"
)
_FRONT_OF_DAY = re.compile(
    r"(?:(?P<end>\b(?:before|prior to|until|through|thru|by|(?:no|not) later than)|\d,? to"
    r"|\b(?:no longer|not|never|cannot|ceases? to)(?: (?:be|become|come|go))*"
    rf" {_START_WORD}(?: on)?)"
    r"|(?P<after>\bafter)"
    r"|(?P<since>\b(?-i:beginning|starting|commencing)(?: (?:on|with|from))?)"
    rf"|\b{_START_WORD} on|(?P<event>\b(?-i:on))) (?:the )?\Z",
    re.IGNORECASE,
)
# A negation in the same clause turns the end around: "shall not begin prior to
# August 1, 2016" names the first day. So does "the August 1, 2016 effective date".
_NOT_BEFORE_DAY = re.compile(
    r"\b(?:no|not|never|cannot)\b[^.;:\n]*\b(?:before|prior to|until) (?:the )?\Z",
    re.IGNORECASE,
)
_EFFECTIVE_DATE_BEHIND = re.compile(
    r"(?:[A-Za-z]+\.?\s+\d{1,2},?\s+\d{4}|[\d/-]+),?\s+(?:which\s+is\s+)?"
    r"(?:the\s+)?effective\s+date\b",
    re.IGNORECASE,
)


def _one_space(text: str) -> str:
    """``text`` with one space for white space, and a line break for a blank line."""

    return re.sub(r"\s+", lambda run: "\n" if run[0].count("\n") > 1 else " ", text)


def _words_deny_start(text: str, places: Iterable[int]) -> bool:
    """Whether the words in front of a date, printed at ``places``, deny a start.

    They deny it only where each place can be read: one of them is an end ("prior
    to July 1, 2004, count it; on or after July 1, 2004, do not"), or they tell of
    one person ("entered on 5/16/80 ... beginning 5/16/80").
    One place in any other form, such as "effective", "not before" or the stamp of
    a page, keeps the date.
    """

    kinds = set()
    for place in places:
        before = _one_space(text[max(0, place - _LABEL_WINDOW) : place])
        if _NOT_BEFORE_DAY.search(before) or _EFFECTIVE_DATE_BEHIND.match(text, place):
            return False
        found = _FRONT_OF_DAY.search(before)
        kinds.add(found and found.lastgroup)
    return None not in kinds and ("end" in kinds or kinds == {"since", "event"})


# The document classes whose printed day is a `printed` start only in a start form
# (:func:`_in_start_form`, #2941). Their pages print many stamps: the day of an
# issue, a revision, an update, a memo or a manual letter, which two readers found
# as the printed start of landed files. Statutes, regulations and rulemaking keep
# the reading of :func:`_prints_start` without the forms.
PRINTED_START_FORM_CLASSES = frozenset({MANUAL_DOCUMENT_CLASS, "policy", "guidance"})


def needs_printed_start_form(citation_paths: Iterable[str]) -> bool:
    """Whether a unit with these citation paths needs a start form for `printed`."""

    return any(
        citation_document_class(path) in PRINTED_START_FORM_CLASSES
        for path in citation_paths
    )


# A stamp label directly in front of the day: the day of an issue, a revision, an
# update or a release is never a printed start ("Revised June 20, 2025", "REVISED
# 12/18/18", "Rev. 3/2022", "Reissued March 1, 2012", "Issue Date: 08/2020").
_STAMP_LABEL_IN_FRONT = re.compile(
    r"\b(?:revised|rev|revision(?:\s+date)?|updated|reissued|issued|issue\s+date"
    r"|date\s+issued|released|release\s+date|reviewed|review\s+date|dated|published"
    r"|posted|printed|last\s+(?:revised|updated|reviewed|modified|changed))"
    r"(?:\s+(?:on|as\s+of|in))?\s*[.:,]?\s*\Z",
    re.IGNORECASE,
)
# A start word of the same clause (form 1): "effective", "eff.", "operative", "takes
# effect", "in effect", "in force", "beginning", "starting", "commencing", "as of",
# "on and after", "on or after", "(on|equal to) or later than", "for months
# beginning". On folded text, with compatibility forms ("E\ufb00ective") folded.
_START_PHRASE = re.compile(
    # Not glued to a word in front by a hyphen: "in\u00adeffective", "non-effective".
    # A dash (U+2012 to U+2015) in front is a head: "Rates\u2014Effective".
    r"(?<![\w\u00ad\u2010\u2011-])(?:effective|eff\.|operative|(?P<verb>takes?\s+effect"
    r"|took\s+effect|(?:goes|go|went|came|comes?)\s+into\s+(?:effect|force))|in\s+effect"
    r"|into\s+effect|in\s+force|into\s+force|into\s+operation|beginning|starting"
    r"|commencing|as\s+of|on\s+(?:and|or)\s+after|(?:on|equal\s+to)\s+or\s+later\s+than)"
    r"(?!\w)",
    re.IGNORECASE,
)
# Form 1 is positive in its shape: the start word stands directly in front of the
# day (only "on", "with", "from", "in", "the month of" or a colon between) and heads
# the clause of the rule. It heads it where the clause opens with it, behind a
# dash, a colon, a bracket, a comma or a list mark ("Income - Effective", "(a)
# Effective", "$500, beginning"), behind a form of "be", "apply" or "effective"
# ("are effective", "is in effect", "effective as of"), behind the verb of a
# history note ("Amended effective", "Adopted effective"), where it is written as a
# label with a capital ("Monthly Deductions Effective", "AS OF"), where a colon
# behind the day makes the clause a heading ("Payment levels effective January 1,
# 2018:"), or where another
# start word heads the same clause ("Effective with periods beginning"). A verb
# that says the rule starts ("takes effect", "went into effect") needs no head.
# So a start word inside a description is none: "coverage effective 10/6/16",
# "the income level as of", "AFDC program in effect on", "born on or after".
_PHRASE_TO_DAY = re.compile(
    r"\s*(?:dates?\b)?\s*[:,]?\s*(?:(?:on|with|from|in)\s+"
    r"|with\s+[a-z]+(?:\s+[a-z]+)?\s+(?:on|of|in)\s+)?"
    r"(?:the\s+(?:month\s+of\s+)?)?\Z",
    re.IGNORECASE,
)
_HEADS_CLAUSE = re.compile(
    r"(?:\A|[-\u2013\u2014:(\[,]|\(\w{1,4}\))\s*(?:(?:and|or|but)\s+)?\Z"
    r"|\b(?i:is|are|was|were|be|been|becomes?|became|remains?|applies|apply"
    r"|amended|adopted|enacted|added|effective|eff\.)\s+\Z"
)
# New positive shapes for a start beside a day (#2941), each with the words on both
# sides: "the implementation date of June 1, 2012", "Effective date for Amendment 1
# is January 5, 1999", "the program began July 1, 2008", "paid by the agency since
# 7-1-92", "effective 6/15/84 and later". "Retroactively to", "back to" and "from
# <day> forward" count only behind an approval, an eligibility or a coverage
# ("approved back to 12/1/2001", "coverage from July 1, 2024 forward").
_LABELLED_START_IN_FRONT = re.compile(
    r"\b(?:implementation|effective)\s+dates?(?:\s*\(s\))?"
    r"(?:\s+for\s+[^.;:\n]{1,60}?)?\s+(?:is|was|will\s+be|of)\s+(?:the\s+)?\Z"
    r"|\bpaid(?:\s+by\s+(?:the\s+)?\w+(?:\s+\w+)?)?\s+since\s+\Z"
    r"|\beffective\s+since\s+\Z"
    r"|\bimplementation\s+date\s*:\s*\Z"
    r"|\bprogram\s+(?:began|begins|started|starts)\s+(?:on\s+)?\Z",
    re.IGNORECASE,
)
_GRANT_WORD = (
    r"\b(?:approv(?:ed|al)|eligib(?:le|ility)|covered|coverage|benefits?"
    r"|dates?\s+of\s+service)\b[^.;:\n]{0,40}?"
)
_GRANTED_BACK_TO = re.compile(
    _GRANT_WORD + r"\b(?:retroactive(?:ly)?|back)\s+to\s+(?:the\s+)?\Z",
    re.IGNORECASE,
)
_FROM_DAY_FORWARD = re.compile(_GRANT_WORD + r"\bfrom\s+\Z", re.IGNORECASE)
_FORWARD_BEHIND_DAY = re.compile(r"\s+(?:forward|onward)\b", re.IGNORECASE)
_LATER_BEHIND_DAY = re.compile(r"\s+and\s+(?:later|after)\b", re.IGNORECASE)
_PAID_IN_FRONT = re.compile(r"\b(?:paid|effective)\s+\Z", re.IGNORECASE)
# Behind the day of a labelled start, a word in the same clause that takes the start
# back: "the program began July 1, 2008 as a pilot and ended ...", "The original
# implementation date of June 1, 2012 was delayed".
_PROGRAM_BEGAN = re.compile(r"\bprogram\s+\w+\s+(?:on\s+)?\Z", re.IGNORECASE)
_PROGRAM_ENDS_BEHIND = re.compile(
    r"[^.;\n]*?\b(?:ended|until|through)\b", re.IGNORECASE
)
_IMPLEMENTATION_OF = re.compile(r"\bimplementation\s+dates?\s+of\s+(?:the\s+)?\Z", re.I)
_START_PUT_OFF_BEHIND = re.compile(
    r",?\s+(?:was|were|is|has\s+been|had\s+been)\s+(?:delayed|postponed)\b",
    re.IGNORECASE,
)
# A noun phrase that opens its line or sentence, then a start word (form 1): "Rates
# effective August 1, 2026", "Income limits effective October 1, 2026", "Limits
# beginning July 1, 2024". The phrase has at most three words and no verb: no form
# of "be", "have", "do" or a modal, no word that ends in "-ed", and no subject
# pronoun. Also "effective" or "on or after" behind what a rule applies to or
# covers: "The COLA applies to allotments effective", "It covers services on or
# after". Both count only where the day ends the clause (:data:`_DAY_ENDS_CLAUSE`),
# so a verb behind the day makes prose of them ("Her coverage effective 10/6/16
# ended").
_NOUN_PHRASE_HEAD = re.compile(
    r"\A\s*[A-Z][A-Za-z'\-]*(?:\s+[A-Za-z][A-Za-z'\-]*){0,2}\s+\Z"
)
_NOT_A_NOUN = re.compile(
    r"\b(?i:is|are|was|were|be|been|being|has|have|had|do|does|did|will|would"
    r"|shall|should|may|might|can|could|must|it|he|she|they|we|you|i|\w+ed)\b"
)
_NOUN_PHRASE_START = re.compile(
    r"\A(?:effective|beginning|starting|commencing)\Z", re.IGNORECASE
)
# A value noun phrase that opens its clause, then a start word and the day, inside a
# clause: "Standard Deduction amounts as of 10/1/2026 are $209", "Income limits
# effective October 1, 2026 are shown below". The phrase has at most three words,
# no verb, ends in a noun of an amount, and opens with no possessive or older rule
# (:data:`_OWNED_OR_OLDER_LEAD`). Behind the day the clause ends, or a colon
# follows, or "is", "are" or "will be" with an amount, a percent, a number that
# ends the clause, a colon, "shown below", "listed below" or "as follows".
_VALUE_NOUN_LAST = re.compile(
    r"\b(?i:amounts?|standards?|rates?|limits?|allotments?|deductions?|incomes?"
    r"|allowances?|levels?|thresholds?)\s+\Z"
)
_VALUE_START = re.compile(
    r"\A(?:effective|as\s+of|beginning|starting|commencing)\Z", re.IGNORECASE
)
_VALUE_BEHIND_DAY = re.compile(
    r"[ \t]*(?:\Z|\n|:|\.(?=\s|\Z)"
    r"|,?\s*(?:is|are|will\s+be)\s*(?::|\$\s?\d|\d[\d,.]*\s?%"
    # A bare number only where the clause ends behind it: "are 209.", "are 3,000".
    r"|\d[\d,]*(?:\.\d+)?(?=[ \t]*(?:\Z|\n|[.;](?=\s|\Z)))"
    r"|(?:shown|listed)\s+below\b|as\s+follows\b))",
    re.IGNORECASE,
)
# A lead that opens with a possessive or an older rule names a value of one case or
# of the past: "His income as of June 1, 1997", "Old limits effective 1/1/2010".
_OWNED_OR_OLDER_LEAD = re.compile(
    r"\A\s*(?i:his|her|their|its|old|prior|former|previous|example)\b"
)
_DAY_ENDS_CLAUSE = re.compile(r"[ \t]*(?:\Z|\n|:|\.(?=\s|\Z))")
_APPLIES_TO_IN_FRONT = re.compile(
    r"\b(?:appl(?:y|ies)\s+to|covers?)\s+[^.;:,\n]{1,40}?\s+\Z", re.IGNORECASE
)
# "For months beginning after September 30, 2008": the period opens behind the day.
_START_AFTER = re.compile(
    r"\b(?:beginning|starting|commencing|on\s+(?:and|or))\s+after\s+(?:the\s+)?\Z",
    re.IGNORECASE,
)
# An older document anywhere in the clause in front of the start word: "Supersedes
# Chapter 7 of the Manual, Effective", "[Repealed] Effective".
_CLAUSE_OLDER_DOCUMENT = re.compile(
    r"\b(?:supersed\w*|repeal\w*|rescind\w*)\b", re.IGNORECASE
)
# A negation, an older rule or a change of the page in the two words directly in
# front of the start word: "no longer effective", "Prior Effective Date", "has been
# updated effective". Farther away it belongs to something else: "The revised
# income standards are effective", "Households that do not report are certified
# effective".
_NEGATION_NEXT_TO_START = re.compile(
    r"\b(?:not|no\s+longer|never|cannot|prior|previous|former|replac\w*|updated"
    r"|revised|changed)\b\W*(?:\w+\W*)?\Z",
    re.IGNORECASE,
)
# A clause that opens with a change of the page: the log of the page ("Updated to
# show waivers in effect as of October 1, 2025").
_CHANGE_LOG_CLAUSE = re.compile(r"\A\W*(?:updated|revised|changed)\b", re.IGNORECASE)
# The end of a clause on folded text: a blank line, ";", "!", "?", or a full stop
# behind whitespace. Not the full stop of an abbreviation: a single letter ("i.e.",
# "U.S.", "P.L."), a word in capitals, a month ("Oct."), "eff.", "Rev." or "No.".
_CLAUSE_END = re.compile(r"\n|[;!?](?=\s)|\.(?=\s)")
_ABBREVIATION = re.compile(
    r"(?:\b[A-Za-z]|[A-Z]+|\b(?i:eff|rev|no|jan|feb|mar|apr|jun|jul|aug|sept?"
    r"|oct|nov|dec|etc|vs))\Z"
)
# Only joining words between two days of one list: "beginning Oct. 1, 2025 and
# again on Oct. 1, 2026".
_DAY_LIST_JOIN = re.compile(
    r"\s*,?\s*(?:and|or)\s+(?:again\s+)?(?:(?:on|in)\s+)?(?:the\s+)?\Z",
    re.IGNORECASE,
)
# The head of a table column that says the cells below are effective dates (form 3):
# "Effective Date" above "... $208 10/01/11" (the Nebraska deduction tables). Only
# cells: no sentence and no other date head between the head and the day, and
# directly in front of the day a cell border, an amount or the head itself.
_EFFECTIVE_DATE_HEAD = re.compile(r"\beffective\s+dates?\b", re.IGNORECASE)
_OLDER_HEAD = re.compile(
    r"\b(?:prior|previous|former|old|supersed\w*|repeal\w*|rescind\w*)\W*\Z",
    re.IGNORECASE,
)
_OTHER_DATE_HEAD = re.compile(
    r"\b(?:revis\w+|rev\.|updated|issued?|release|review)\b", re.IGNORECASE
)
_SENTENCE_BETWEEN = re.compile(r"[a-z]{2}[.!?](?:\s|\Z)")
# In front of the cell: a cell border, a dollar amount, a percentage, another day
# or the head itself. A bare number can be the number of a section.
_CELL_FRONT = re.compile(
    r"(?:(?:\||\$\s?\d[\d,.]*|\d[\d,.]*\s?%|\d{1,2}/\d{1,2}/\d{2,4})[ \t|]*"
    r"|\beffective\s+dates?\s*[:|]?\s*)\Z",
    re.IGNORECASE,
)
_TABLE_WINDOW = 2000


# Form 2, "effective date" behind the day, only where the day is no cell of another
# date label: no "<word> Date" label or "Approved" directly in front of the day
# ("Approval Date 05/03/2024 Effective Date 7/1/2024"), and no day or "N/A" behind
# the label, which then heads its own cell.
_DATE_LABEL_IN_FRONT = re.compile(
    r"\b(?:[A-Za-z]+\s+date|approved)\s*:?\s*\Z", re.IGNORECASE
)
_LABEL_HEADS_A_CELL = re.compile(
    r"\s*:?\s*(?:\d|[A-Z][a-z]{2,8}\.?\s+\d|N\s*/\s*A\b)", re.IGNORECASE
)
# Form 4, a period, only as the subject or the heading of a rule: the period opens
# its line or clause, stands in a title line in capitals, or behind "for",
# "during", "from", "of" or "in" ("for the period October 1, 2026 through ...",
# "FY 2027 (October 1, 2026 - September 30, 2027)"). Not inside brackets behind a
# name ("Vietnam era (Aug. 5, 1964 - May 7, 1975)"), nor behind a verb ("served July
# 1, 2022 through ...", "your base period is October 1, 2019 to ...").
_PERIOD_HEAD = re.compile(
    r"(?:\A|\n|[.;:]\s|\bFY\s?\d{2,4}\s*\(|\b(?i:for|during|from|of|in)\s+(?:the\s+)?)\s*\Z"
)
_PAGE_N_OF_N = re.compile(r"\A\s*Page\s+\d+\s+of\s+\d+\s+")
_TITLE_LINE_IN_CAPITALS = re.compile(r"(?:\A|\n)[^a-z\n]*[A-Z]{3}[^a-z\n]*\Z")


def _opens_stated_period(text: str, place: int, before: str, cut: bool) -> bool:
    """Whether the day at ``place`` opens a period that heads a rule (form 4)."""

    day = _DATE_ON_LINE.match(text, place)
    if day is None or not _PERIOD_GOES_ON.match(text, day.end()):
        return False
    line = text[text.rfind("\n", 0, place) + 1 : place]
    # A title behind the page number on the same line: "Page 3 of 7 SNAP INCOME
    # ELIGIBILITY STANDARDS OCTOBER 1, 2026, THROUGH ...".
    line = _PAGE_N_OF_N.sub("", line, count=1)
    return bool(
        _PERIOD_HEAD.search(("x" if cut else "") + before)
        or _TITLE_LINE_IN_CAPITALS.search("\n" + line)
    )


def _effective_date_behind(text: str, place: int, before: str) -> bool:
    """Whether "effective date" behind the day at ``place`` dates it (form 2)."""

    behind = _EFFECTIVE_DATE_BEHIND.match(text, place)
    return (
        behind is not None
        and not _DATE_LABEL_IN_FRONT.search(before)
        and not _LABEL_HEADS_A_CELL.match(text, behind.end())
    )


def _start_word_heads_the_day(
    clause: str,
    *,
    heading: bool = False,
    ends_clause: bool = False,
    value_behind: bool = False,
) -> bool:
    """Whether a start word directly in front of the day heads its clause (form 1).

    ``heading``: a colon follows the day, so the clause is the heading of what
    follows ("Payment levels effective January 1, 2018: ..."). ``ends_clause``: the
    day ends its clause, for the noun-phrase and applies-to shapes.
    ``value_behind``: the clause ends or a form of "be" or "apply" follows the
    day, for the value-noun shape.
    """

    phrases = list(_START_PHRASE.finditer(clause))
    if not phrases or not _PHRASE_TO_DAY.fullmatch(clause[phrases[-1].end() :]):
        return False
    last = phrases[-1]
    lead = clause[: last.start()]
    if (
        _CLAUSE_OLDER_DOCUMENT.search(lead)
        or _NEGATION_NEXT_TO_START.search(lead)
        or _CHANGE_LOG_CLAUSE.search(clause)
    ):
        return False
    return bool(
        heading
        or last["verb"]
        or last[0][0].isupper()
        or any(_HEADS_CLAUSE.search(clause[: p.start()]) for p in phrases)
        or (
            ends_clause
            and _NOUN_PHRASE_START.match(last[0])
            and _NOUN_PHRASE_HEAD.match(lead)
            and not _NOT_A_NOUN.search(lead)
            and not _OWNED_OR_OLDER_LEAD.match(lead)
        )
        or (
            value_behind
            and _VALUE_START.match(last[0])
            and _NOUN_PHRASE_HEAD.match(lead)
            and _VALUE_NOUN_LAST.search(lead)
            and not _NOT_A_NOUN.search(lead)
            and not _OWNED_OR_OLDER_LEAD.match(lead)
        )
        or (
            ends_clause
            and last[0].lower() == "effective"
            and _APPLIES_TO_IN_FRONT.search(lead)
        )
    )


def _in_effective_date_column(text: str, place: int) -> bool:
    """Whether the day at ``place`` is a cell under an "Effective Date" head."""

    front = unicodedata.normalize("NFKC", text[max(0, place - _TABLE_WINDOW) : place])
    heads = list(_EFFECTIVE_DATE_HEAD.finditer(front))
    if not heads or _OLDER_HEAD.search(front[: heads[-1].start()]):
        return False
    between = front[heads[-1].end() :]
    return (
        not _SENTENCE_BETWEEN.search(between)
        and not _OTHER_DATE_HEAD.search(between)
        and bool(_CELL_FRONT.search(front))
    )


def _clause_in_front(before: str) -> str:
    """The clause of ``before`` that runs up to the day, for a start word (form 1).

    It begins behind the last clause end that is no abbreviation, and behind the
    last earlier day, unless only joining words stand between that day and this
    one: then the clause in front of the list counts.
    """

    start = 0
    for end in _CLAUSE_END.finditer(before):
        if end[0] != "." or not _ABBREVIATION.search(before[: end.start()]):
            start = end.end()
    clause = before[start:]
    while earlier := list(_DATE_ON_LINE.finditer(clause)):
        # A start word in front of another day belongs to that day.
        tail = clause[earlier[-1].end() :]
        if not _DAY_LIST_JOIN.fullmatch(tail):
            return tail
        clause = clause[: earlier[-1].start()]
    return clause


def _in_start_form(text: str, place: int) -> bool:
    """Whether the day printed at ``place`` stands in a start form (#2941).

    The closed list, for a manual, policy or guidance unit, each a positive shape:
    (1) a start word directly in front of the day that heads its clause
    (:func:`_start_word_heads_the_day`), also "not ... before" the day and a
    heading "for ... beginning after" / "on or after" it; (2) "effective date"
    behind the day, where the day is no cell of another date label; (3) an
    "Effective (Date)" label in front of the day, also as the head of a table
    column whose cell holds the day; (4) the day opens a period that heads a rule
    (:func:`_opens_stated_period`); (5) a labelled start ("implementation date of",
    "effective date for ... is", "paid by ... since", "program began"), "paid <day>
    and later", and behind an approval, an eligibility or a coverage
    "retroactively to", "back to" and "from <day> forward". A stamp
    label directly in front ("Revised", "Rev.", "Updated", "Reissued", "Issued",
    "Issue date") makes no form. Any other place makes none.
    """

    start = max(0, place - _LABEL_WINDOW)
    # U+019F stands for "ti" in stored text ("E\ufb00ec\u019fve"); NFKC does not fold
    # it. The fold is only in this window, where it can only refuse less of what
    # main already prints.
    before = unicodedata.normalize("NFKC", _one_space(text[start:place])).replace(
        "\u019f", "ti"
    )
    if start:
        # The window can cut a word in two. What is left of it says nothing.
        before = re.sub(r"\A\w+", "", before)
    if _STAMP_LABEL_IN_FRONT.search(before):
        return False
    day = _DATE_ON_LINE.match(text, place)
    if _NOT_BEFORE_DAY.search(before) or _effective_date_behind(text, place, before):
        return True
    if (
        _LABELLED_START_IN_FRONT.search(before) or _GRANTED_BACK_TO.search(before)
    ) and not (
        day is not None
        and (
            (
                _PROGRAM_BEGAN.search(before)
                and _PROGRAM_ENDS_BEHIND.match(text, day.end())
            )
            or (
                _IMPLEMENTATION_OF.search(before)
                and _START_PUT_OFF_BEHIND.match(text, day.end())
            )
        )
    ):
        return True
    if day is not None and (
        (
            _FROM_DAY_FORWARD.search(before)
            and _FORWARD_BEHIND_DAY.match(text, day.end())
        )
        or (_PAID_IN_FRONT.search(before) and _LATER_BEHIND_DAY.match(text, day.end()))
    ):
        return True
    front = _FRONT_OF_DAY.search(before)
    if front is None or front.lastgroup not in {"end", "after"}:
        heading = day is not None and text[day.end() : day.end() + 1] == ":"
        ends_clause = day is not None and bool(_DAY_ENDS_CLAUSE.match(text, day.end()))
        value_behind = day is not None and bool(
            _VALUE_BEHIND_DAY.match(text, day.end())
        )
        if _start_word_heads_the_day(
            _clause_in_front(before),
            heading=heading,
            ends_clause=ends_clause,
            value_behind=value_behind,
        ):
            return True
    after = _START_AFTER.search(before)
    lead = after and _clause_in_front(before[: after.start()])
    if after and not (
        _HEADS_CLAUSE.search(lead)
        or (
            _APPLIES_TO_IN_FRONT.search(lead)
            and re.search(r"\bon\s+(?:and|or)\s+after\s+\Z", before, re.I)
            and day is not None
            and _DAY_ENDS_CLAUSE.match(text, day.end())
        )
    ):
        # "For months beginning after September 30, 2008": the period opens behind
        # the day, and "for" heads it.
        after = re.search(r"\bfor\s+(?:\w+\s+){0,3}\Z", before[: after.start()], re.I)
    return (
        bool(after)
        or _opens_stated_period(text, place, before, bool(start))
        or _in_effective_date_column(text, place)
    )


# The last day of something, in the words directly in front of its date, in every
# document class: "through September 30, 2009", and an end verb with the last day of
# a month: "shall expire not later than December 31, 2028" (7 U.S.C. 2015(o)(7)(D)).
# What follows starts on the next day. Another end can be the first day of the rule
# behind it, so it is not read here: "before January 1, 2026", "expires July 1,
# 2025". Nor is a deadline ("shall, not later than ..., establish").
_THROUGH_DAY = re.compile(
    r"(?<!\bnot )\b(?:through|thru)(?: and including)? (?:the )?\Z", re.IGNORECASE
)
_ENDS_ON_DAY = re.compile(
    r"\b(?:expires?|terminates?|sunsets?|ceases?|ends?)"
    r"(?: to (?:be effective|have effect|apply))?"
    r"(?: on(?: or before)?| by| (?:no|not) later than)? (?:the )?\Z"
    r"|(?<=\band )ending(?: on)? \Z",
    re.IGNORECASE,
)
# "The grant does not automatically expire December 31, 2028."
_NEGATED_VERB = re.compile(r"\b(?:not|never|cannot)(?: \w+)?\s*\Z", re.IGNORECASE)
# "The period beginning January 1, 2024 and ending December 31, 2025."
_PERIOD_BEGINS = re.compile(
    r"\b(?:beginning|commencing|starting)\b[^.;:\n]*\Z", re.IGNORECASE
)
# "Tax years that end December 31, 1995 and thereafter" begins a rule.
_YEARS_THAT_END = re.compile(
    r"\b(?:years?|quarters?|months?|periods?)\b[^.;:\n]*\Z", re.IGNORECASE
)
_GOES_ON_BEHIND_DAY = re.compile(
    # The printed date itself, in one of its forms.
    r"(?:[A-Za-z]+\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
    r"|\d{1,2}(?:st|nd|rd|th)?(?:\s+(?:day\s+)?of)?\s+[A-Za-z]+\.?,?\s+\d{2,4}"
    r"|\d+[/-]\d+[/-]\d+)"
    r"\s*(?:,\s*)?(?:\(\s*)?(?:and|or)\s+"
    r"(?:(?:thereafter|later|after|afterwards?|beyond|subsequently)\b"
    r"|(?:for\s+|in\s+)?(?:each|every|any|all|subsequent|succeeding|following|later)\s+"
    r"(?:\w+\s+){0,3}?(?:years?|quarters?|months?|periods?)\b)",
    re.IGNORECASE,
)


def _recurs_in(text: str, value: date) -> bool:
    """Whether ``text`` names the day of ``value`` as a day of each year."""

    day = rf"{_month_alternatives(value.month)}\s+0?{value.day}\b"
    return bool(
        re.search(
            rf"\b(?:each|every|annual(?:ly)?)\s+(?:\w+\s+){{0,3}}?{day}"
            rf"|{day}\s+(?:of\s+)?(?:each|every)\b",
            text,
            re.IGNORECASE,
        )
    )


def _is_last_day(text: str, place: int, value: date) -> bool:
    """Whether the words in front of ``value``, printed at ``place``, make it a last day."""

    month_ends = value.day == calendar.monthrange(value.year, value.month)[1]
    before = _one_space(text[max(0, place - _LAST_DAY_WINDOW) : place])
    near = before[-_LABEL_WINDOW:]
    if _THROUGH_DAY.search(near):
        # "Each July 1 beginning July 1, 2023, through July 1, 2027": a start.
        last = not _recurs_in(before, value)
    else:
        end = _ENDS_ON_DAY.search(near) if month_ends else None
        front = "" if end is None else before[: len(before) - len(end[0])]
        last = (
            end is not None
            and not _NEGATED_VERB.search(front)
            and (
                not end[0].lower().startswith("ending")
                or bool(_PERIOD_BEGINS.search(front))
            )
            and not (
                _YEARS_THAT_END.search(front) and _GOES_ON_BEHIND_DAY.match(text, place)
            )
        )
    return last


# A line that holds only a title or the number of a document, and behind it a date
# that no word explains: "IM-65 July 12, 2023" (the day of a memo; the rule of memo
# IM-143 of December 5, 2022 starts on January 1, 2023), "2271 Definition of a Resource
# 07/01/97", "BEM 400 7 of 77 ASSETS BPB 2026-002 1-1-2026", "Executive Order 14389
# of February 20, 2026". A date alone on its line, as the head of a table column, or
# in front of a title is not such a line.
_DATE_ON_LINE = re.compile(
    r"(?<![\w/\-])(?:[A-Z][A-Za-z]{2,8}\.?\s+\d{1,2}(?:st|nd|rd|th)?,?\s+\d{4}"
    r"|\d{1,2}(?:st|nd|rd|th)?\s+[A-Z][A-Za-z]{2,8}\.?,?\s+\d{4}"
    r"|\d{1,4}[/-]\d{1,2}[/-]\d{1,4})"
    r"(?![\w/\-])"
)
_TITLE_WORD = re.compile(
    r"[(\"'#]?(?:[A-Z][\w&.'/\-:()]*|\d[\w.\-]*)[)\"',:]?|[&|:;,\-]"
)
_SMALL_WORDS = frozenset(
    "a an the and or of in for to with by on at from under".split()
)
_TITLE_WORDS = 24
_PAGE_OF_LINE = re.compile(r"\s*Page \d+(?: of \d+)?\W*\Z")


def _is_title(words: Sequence[str]) -> bool:
    """Whether the words in front of a date are a title or the number of a document."""

    words = [word for word in words if word not in {";", ",", "|", "-", ":", "("}]
    small = [word.lower() in _SMALL_WORDS for word in words]
    if not 0 < len(words) <= _TITLE_WORDS or small[0]:
        return False
    # "Order 14389 of February 20, 2026", but not "Payment Standards for October 1".
    if words[-1] == "of" and (words[-2][0].isdigit() or words[-2] == "Memorandum"):
        words = words[:-1]
        small = small[:-1]
    return (
        not small[-1]
        # "Paid July 1, 2024" is a sentence without its verb, "(1) July 1, 2029;" an
        # item of a list whose words stand above it.
        and (
            len(words) > 1
            or words == ["Memorandum"]
            or bool(re.search(r"[A-Z].*\d", words[0]))
        )
        and all(
            is_small or _TITLE_WORD.fullmatch(w) for w, is_small in zip(words, small)
        )
    )


# A word of the line that says what a date is.
_SAYS_WHAT_THE_DATE_IS = re.compile(
    r"\b(?:r\.|(?:effective|eff|effect|operative|force|valid|applicable"
    r"|revis\w+|rev|reissued?|issued?|issue|amended|amendments?"
    r"|adopted|updated?|dated?|published|approved|enacted|begin\w*|start\w*|commenc\w+"
    r"|as of|since|after|until|through|thru|before|expires?|ends?|ending)(?=\W|\Z))",
    re.IGNORECASE,
)
# The head of a table column that says it for the line below ("Form and Effective
# Date"). Not "before" or "after", which a sentence above the stamp can hold.
_HEAD_SAYS_WHAT_THE_DATE_IS = re.compile(
    r"\b(?:effective|eff|operative|revis\w+|rev|reissued?|issued?|issue|dates?"
    r"|begin\w*|start\w*)(?=\W|\Z)",
    re.IGNORECASE,
)
# "October 1, 2025, to September 30, 2026", also over a line break: a period.
_PERIOD_GOES_ON = re.compile(
    rf"\s*(?:,\s*)?(?:(?i:to|through|thru|until)\s+|[-\u2013\u2014]\s*){_DATE_ON_LINE.pattern}"
)
# The number of a notice directly in front of its day, wherever it stands: the memos of
# Missouri ("IM-50 September 23, 2024 ; IM-81 September 21, 2023"), the bulletins of
# Michigan ("BPB 2026-002 1-1-2026"), the change notices of North Carolina ("Change
# #6-20XX July 12, 2021 D. Receives ..."; the manual calls the day a revised date), and
# the page heads of the Arkansas manuals ("4420 Household Goods SNAP Manual 10/01/08
# The following items ..."). A mention of such a notice in a sentence gives its day too.
_NOTICE_NUMBER = re.compile(
    r"(?:\b(?i:change)\s+(?i:notice\s+|no\.?\s+)?#?\s*[\dX]{1,3}(?:\s?[-\u2010-\u2013]\s?|\s)"
    r"[\dX]{4}"
    # A year of two digits only behind "#" or "No.": "the limits change 10-24".
    r"|\b(?i:change)\s+(?i:notice\s+)?(?:#|(?i:no)\b\.?)\s*\d{1,3}\s?[-\u2010-\u2013]\s?\d\d"
    r"|\bIM\s?[-\u2010-\u2013]\s?\d+|(?:BPB|RFB)\s+\d{4}\s?-\s?\w+)"
    # The day can stand alone on the next line; see `_is_notice_day`.
    r"[,;:]?(?:[^\S\n]+\(?|(?P<next_line>\s{1,20}))\Z"
    r"|\b[A-Z]{2,8}\s*M(?:anual|ANUAL)[,;:]?[^\S\n]+\(?\Z"
)
_DATE_WORDS_BEHIND = re.compile(
    r"(?:\b(?:dates?|with|by|on|in|as|of|the)\b\W*)*\Z", re.IGNORECASE
)


def _is_title_line(text: str, place: int) -> bool:
    """Whether the line of ``place`` holds only titles, each with a date behind it."""

    start = text.rfind("\n", 0, place) + 1
    end = text.find("\n", place)
    end = end if end >= 0 else len(text)
    line = text[start:end].strip()
    if len(line) > _TITLE_LINE_LENGTH or text[start:place].rstrip().endswith("|"):
        return False
    # A line above that ends a sentence, or behind a blank line, is no column head.
    above = text[: max(0, start - 1)].rsplit("\n", 1)[-1].rstrip()
    # Titles and dates in turn: "IM-65 July 12, 2023 ; IM-142 December 2, 2005".
    *titles, tail = _DATE_ON_LINE.split(_PAGE_OF_LINE.sub("", line))
    return (
        bool(titles)
        # A full stop ends a sentence.
        and not re.search(r"\w|\.", tail)
        and all(_is_title(title.split()) for title in titles)
        and not _SAYS_WHAT_THE_DATE_IS.search(line)
        and (
            above.endswith(".")
            or not _HEAD_SAYS_WHAT_THE_DATE_IS.search(above[-_TITLE_LINE_LENGTH:])
        )
    )


def _is_notice_day(text: str, place: int) -> bool:
    """Whether the number of a notice or the head of a manual page stands directly in
    front of ``place``."""

    front = text[max(0, place - _TITLE_LINE_LENGTH) : place]
    notice = _NOTICE_NUMBER.search(front)
    if notice is None:
        return False
    if notice["next_line"]:
        # "Change #02-2024\nOctober 01, 2024": only a day that is alone on its line. A
        # sentence of the text can also open with a date.
        date_there = _DATE_ON_LINE.match(text, place)
        if date_there is None:
            return False
        line_end = text.find("\n", date_there.end())
        rest = text[date_there.end() : line_end if line_end >= 0 else len(text)]
        if rest.strip().strip(")"):
            return False
    # Directly in front, not in a title ("Front End Referrals Change #1-2017").
    before = _DATE_WORDS_BEHIND.sub("", front[: notice.start()]).rstrip()
    word = before.split()[-1] if before else ""
    # The last word of the sentence in front says nothing of the date: "The policy is
    # effective. Change #02-2024 October 01, 2024".
    ends = word.endswith(".") and word.lower() not in {"r.", "rev.", "eff."}
    return ends or not _SAYS_WHAT_THE_DATE_IS.search(word)


def _says_nothing_of_the_date(text: str, place: int) -> bool:
    """Whether the date at ``place`` stands behind a bare title or a notice number."""

    date_there = _DATE_ON_LINE.match(text, place)
    if date_there and _PERIOD_GOES_ON.match(text, date_there.end()):
        return False
    return _is_notice_day(text, place) or _is_title_line(text, place)


def _prints_last_days_only(text: str, value: date) -> bool:
    """Whether each place in ``text`` that prints ``value`` makes it a last day."""

    places = list(_printed_date_starts(text, value))
    return bool(places) and all(_is_last_day(text, p, value) for p in places)


def _prints_no_start(text: str, value: date) -> bool:
    """Whether each place in ``text`` that prints ``value`` makes it a last day or a
    date behind a title that nothing explains."""

    places = list(_printed_date_starts(text, value))
    return bool(places) and all(
        _is_last_day(text, p, value) or _says_nothing_of_the_date(text, p)
        for p in places
    )


# The label directly in front of a printed date that says what kind of date it
# is, on folded text: a blank line is a line break, any other white space is one
# space. The label opens its clause, so "no longer effective July 1, 2024" and
# "Prior Effective Date" give no kind. Nor does a sentence ("the change is
# effective July 1, 2024" can be an example) or a bare "Revised", "Rev." or
# "Issued", which can date a form that the text names. The Minnesota Combined
# Manual prints its stamp behind its title ("COMBINED MANUAL ISSUE DATE").
_DATE_KIND_LABEL = re.compile(
    r"(?:^|\n|\d|(?<!\w)[-\u2010-\u2014]|[.,:;()\[\]\u2022\"\u201c]"
    r"|\bmanual(?= issue)) ?"
    r"(?P<label>(?P<effective>(?:effective|eff\.)(?P<stamp> dates?)? ?[:,]?"
    r"(?: (?:is|on|on (?:and|or) after|as of|in|for|from|with|beginning|starting))?"
    r"(?: the month of)?)"
    r"|(?:(?:last )?(?:issue|revision) date|last (?:revised|updated)) ?:?"
    r"(?: (?:is|on|in))?) ?\Z",
    re.IGNORECASE,
)
# What takes the label from the date: another label without a date ("Issue Date:
# Effective Date: 8/1/2020 9/1/2020": which date is which?), also any other word
# with a colon ("Published: Effective: ..."; not "Note:" or "as follows:", which
# open a rule), a negation ("not (yet) effective"), an older document in the same
# sentence ("Supersedes Chapter 7 of the Manual, Effective 7/13/2017") or an end ("repealed, effective", "Repealed. Effective"; for a repeal also with
# its law in between: "Repealed. 1991, No. 186, s. 8(b), eff. May 7, 1992"). The
# lists name words, so a word that they do not name lets the label through.
_LABEL_NOT_OF_DATE = re.compile(
    r"(?:\b(?:dates?|effective|eff\.?|issued?|revised|revision|rev\.?|versions?"
    r"|updated|not|never|longer)[^\w.;]*(?:\(\w+\)[^\w.;]*)?"
    r"|\b(?:ends?|ended|ceases?|expired|repealed|rescinded|revoked|terminated"
    r"|discontinued|deleted|obsolete|withdrawn|suspended|removed)\W*"
    r"(?:\(\w+\)\W*)?"
    r"|\b(?:repealed|rescinded|revoked)\b[^;\n]*"
    r"|\bsupersed(?:es|ed|ing)\b[^;\n]*(?<!\.)(?<!\. )"
    r"|[^\d\s](?<!\bnote)(?<!\bas follows) ?:\s*)\Z",
    re.IGNORECASE,
)
# A revision stamp in front of an effective-date label: the word, at most two
# more words, and its number or date. The label then dates the page version:
# "Revision 25-4; Effective Oct. 1, 2025" (Texas), "Release Date: 04/04/2022
# Effective Date: 04/04/2022" (Wisconsin).
_REVISION_STAMP = re.compile(
    r"\b(?:revision|revised|rev|version|release|updated|transmittal)\b[^\w\s]*"
    r"(?:\s[^\s\d]+){0,2}\s?[^\s\d]*\d\S*(?:\s[^\s\d]*\d\S*)*\W*\Z",
    re.IGNORECASE,
)
# "Effective Dates: 08/08/2023 - Present", at the date: the header of a POMS
# section, which dates its current version.
_DATE_TO_PRESENT = re.compile(
    r".{4,28}?\d\s*(?:[-\u2010-\u2014]|to|through)\s*present\b",
    re.IGNORECASE | re.DOTALL,
)


def _printed_date_kinds(
    text: str, value: date, *, manual: bool, excerpt: bool = False
) -> set[str]:
    """The kinds that the labels in ``text`` give the printed date ``value``.

    Where the text in front is cut off, at the start of an ``excerpt`` or of the
    window, the label needs a whole word in front of it: the cut may have removed
    "no longer" or "repealed". On a ``manual`` row a label with the word "Date"
    gives no kind: it is mostly the stamp of the current page version.
    """

    kinds: set[str] = set()
    for start in _printed_date_starts(text, value):
        window = max(0, start - _LABEL_WINDOW)
        before = text[window:start]
        if window:
            # The window can cut a word in two. What is left of it says nothing.
            before = re.sub(r"\A\w+", "", before)
        before = re.sub(
            r"\s+", lambda run: "\n" if run[0].count("\n") > 1 else " ", before
        )
        found = _DATE_KIND_LABEL.search(before)
        if found is None:
            continue
        lead = before[: found.start("label")]
        if (excerpt or window) and not re.search(r"[^\W\d_]", lead):
            continue
        if _LABEL_NOT_OF_DATE.search(lead):
            continue
        if not found["effective"]:
            kinds.add(START_KIND_VERSION)
        elif manual and found["stamp"]:
            continue
        elif not (_REVISION_STAMP.search(lead) or _DATE_TO_PRESENT.match(text, start)):
            kinds.add(START_KIND_EFFECTIVE)
    return kinds


_MONTH_NAMES = (
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)
# English names whatever the locale: the full name, its first three letters,
# and "sept".
_MONTH_NUMBERS = {
    **{name: n for n, name in enumerate(_MONTH_NAMES, start=1)},
    **{name[:3]: n for n, name in enumerate(_MONTH_NAMES, start=1)},
    "sept": 9,
}
# The date at the very end of a heading, with a four-digit year from 1900 to
# 2099; only closing punctuation may follow it.
_HEADING_TAIL_DATE = re.compile(
    r"(?P<date>"
    r"(?P<mdy_month>[A-Za-z]{3,9})\.?\s+(?P<mdy_day>\d{1,2})(?:st|nd|rd|th)?,?\s+"
    r"(?P<mdy_year>(?:19|20)\d{2})"
    r"|(?P<dmy_day>\d{1,2})(?:st|nd|rd|th)?\s+(?P<dmy_month>[A-Za-z]{3,9})\.?,?\s+"
    r"(?P<dmy_year>(?:19|20)\d{2})"
    r"|(?P<my_month>[A-Za-z]{3,9})\.?,?\s+(?P<my_year>(?:19|20)\d{2})"
    r"|(?P<num_month>\d{1,2})/(?P<num_day>\d{1,2})/(?P<num_year>(?:19|20)\d{2})"
    r"|(?P<nmy_month>\d{1,2})/(?P<nmy_year>(?:19|20)\d{2})"
    r"|(?P<iso_year>(?:19|20)\d{2})-(?P<iso_month>\d{1,2})-(?P<iso_day>\d{1,2})"
    r")[\s.)\]]*$",
    re.ASCII,
)
# The positive shape: the commencement label stands right before the date:
# "Effective", "Effective:", "Effective Date:", "Effective on".
_EFFECTIVE_LABEL = re.compile(
    r"(?:^|(?<=[\s,;:(\[]))effective(?:\s+date)?(?:\s*:)?(?:\s+on)?\s*$",
    re.IGNORECASE | re.ASCII,
)
# The positive subject before the label: an optional outline marker ("C.",
# "2."), then a short noun phrase that names a table, a rate or a policy
# ("Policy", "Income Limits", "Basis-of-Issuance Tables"), then an optional
# separator. The phrase ends with a head noun, so no word that modifies the
# label stands right before it ("Maximum Effective Date", "Or Effective"),
# and a conjunction never opens it. Any other word (a limit, an end, a
# negation, a revision or transmittal stamp, a condition, an identifier)
# states no start: the lists name what may stand there, so a word they do
# not name refuses.
_HEADING_SUBJECT_HEAD = (
    r"(?:policy|policies|table|tables|limit|limits|standard|standards|rate|"
    r"rates|payment|payments|chart|charts|allowance|allowances|amount|amounts|"
    r"principle|procedures)"
)
_HEADING_SUBJECT_MODIFIER = (
    r"(?:new|basis-of-issuance|income|care|sheltered|personal|nursing|program|"
    r"tanf|snap|maximum|operating|or|and)"
)
_HEADING_SUBJECT = re.compile(
    r"(?:(?:[A-Za-z]|\d{1,2})\.\s+)?"
    r"(?:(?!(?:or|and)\b)"
    rf"(?:(?:{_HEADING_SUBJECT_MODIFIER}|{_HEADING_SUBJECT_HEAD})\s+)*"
    rf"{_HEADING_SUBJECT_HEAD})?"
    r"\s*[,:;(\[\u2014\u2013-]?\s*",
    re.IGNORECASE | re.ASCII,
)


def _tail_date(match: re.Match[str]) -> date | None:
    groups = match.groupdict()
    try:
        if groups["mdy_month"]:
            month = _MONTH_NUMBERS.get(groups["mdy_month"].casefold())
            values = (int(groups["mdy_year"]), month, int(groups["mdy_day"]))
        elif groups["dmy_month"]:
            month = _MONTH_NUMBERS.get(groups["dmy_month"].casefold())
            values = (int(groups["dmy_year"]), month, int(groups["dmy_day"]))
        elif groups["my_month"]:
            month = _MONTH_NUMBERS.get(groups["my_month"].casefold())
            values = (int(groups["my_year"]), month, 1)
        elif groups["nmy_month"]:
            values = (int(groups["nmy_year"]), int(groups["nmy_month"]), 1)
        elif groups["num_month"]:
            first, second = int(groups["num_month"]), int(groups["num_day"])
            if first <= 12 and second <= 12 and first != second:
                # 01/04/2025 is 4 January or 1 April: no single start.
                return None
            values = (
                int(groups["num_year"]),
                int(groups["num_month"]),
                int(groups["num_day"]),
            )
        else:
            values = (
                int(groups["iso_year"]),
                int(groups["iso_month"]),
                int(groups["iso_day"]),
            )
        if values[1] is None:
            return None
        return date(*values)
    except ValueError:
        return None


def heading_effective_date(heading: str | None) -> date | None:
    """The start date that a heading states in the effective-label shape.

    The positive structure is a commencement label followed by the date at
    the end of the heading: ``Effective: October 1, 2025``, ``Rates,
    Effective January 1, 2025``, ``Policy Effective Date: July 1, 2023``.
    Before the label stands only a short subject: an optional outline marker
    (``C.``, ``2.``), neutral words that name a table, a rate or a policy
    (``Policy``, ``Income Limits``, ``Basis-of-Issuance Tables``), and an
    optional separator. Anything else states no start: a limit (``prior
    to``, ``before``, ``ended as of``), an end, a negation, a condition, a
    revision, amendment or transmittal stamp, an identifier or another date
    or year before the label (none is a subject word), a date in the middle
    of the heading or followed by more than closing punctuation, a heading
    without the label, a two-digit year or a year outside 1900-2099, a
    numeric day and month that can be read either way (``01/04/2025``), and
    any letter or digit outside ASCII.
    """

    if not isinstance(heading, str):
        return None
    text = " ".join(heading.split())
    match = _HEADING_TAIL_DATE.search(text)
    if match is None:
        return None
    value = _tail_date(match)
    if value is None:
        return None
    label = _EFFECTIVE_LABEL.search(text[: match.start("date")])
    if label is None:
        return None
    if _HEADING_SUBJECT.fullmatch(text[: label.start()]) is None:
        return None
    return value


# What makes a heading dated (:func:`heading_looks_dated`). A positive
# structure, never a list of exceptions. The heading is read as words and
# whole number runs (digits joined by "/", "-" or "."; every dash is a "-").
# It is dated when it prints:
#   (a) a month with a year: a month name with a four-digit or split year
#       ("October 1, 2024", "December 1988", "Oct-2024", "October 1, 20 20"),
#       an apostrophe year ("Oct '25") or two digits that cannot be a day
#       ("Dec/96"); or a run of exactly a month and a
#       year, the year four digits after "/" or "-" ("10/2024", "10-2025"),
#       or after "/" two digits that cannot be a day ("12/96");
#   (b) a full numeric date as one run, its month and day in range: with
#       slashes ("4/1/80", "10/01/2025"), with dashes or periods and a
#       four-digit year ("10-01-2025", "10.1.2024"), year first with a
#       two-digit month and day ("2024-10-01"), or two such dates joined by
#       "-" or "/" ("10/1/2025-9/30/2026");
#   (c) right after a temporal label ("Effective", "Prior to", "Revised",
#       "Fiscal Year", "FFY"): a year or a year range ("Effective 2024",
#       "FFY 2024-25"); a month and two digits, read as a month and a year
#       ("Revised 10-24", "Rev. Oct-25"); a month, day and two-digit year
#       ("Effective 10-01-24"); a month and a four-digit year with a period
#       ("Effective 10.2025"). The label may be followed by ":", "-", "(" or
#       an apostrophe ("Revised (2024)", "Effective: '24"). A fiscal-year
#       label also takes a two-digit year or range ("FFY25", "FY 24-25").
# Any other run is an outline, section or memo number, not a date ("1900.3.3",
# "1900-3-3", "06-38-04", "17-01-02", "7.2010"); a year without a temporal
# label names something else ("Act of 1990", "Income Limits 2025"); a month or
# a day without a year ("October Rates", "9/11") dates nothing.
_HEADING_MONTH_STEM = (
    r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
)
_HEADING_MONTH_WORD = rf"\b{_HEADING_MONTH_STEM}"
_HEADING_MONTH = rf"{_HEADING_MONTH_WORD}\b\.?"
_TEMPORAL_LABEL = (
    r"(?:\b(?:effective(?:\s+dates?)?|eff\b\.?|prior\s+to|before|after|through|"
    r"thru|until|till|as\s+of|since|from|beginning|starting|ending|ended|"
    r"expires?|revised|revision|rev\b\.?|updated|amended|issued|dated)"
    r"|(?P<fiscal>\b(?:(?:federal|state)\s+)?fiscal\s+years?|\bcalendar\s+years?"
    r"|\bprogram\s+years?|(?<![A-Za-z])(?:[FSC]?FY|CY)))"
    # The label's own abbreviation may follow it: "Fiscal Year (FFY) 2025".
    r"(?:\s*[(\[][A-Za-z]{1,5}[)\]])?"
    r"\s*[:\-]?\s*[(\[]?\s*(?:(?:on|in)\s+)?'?"
)
_LABEL_BEFORE = re.compile(rf"{_TEMPORAL_LABEL}$", re.IGNORECASE | re.ASCII)
_LABEL_ANYWHERE = re.compile(_TEMPORAL_LABEL, re.IGNORECASE | re.ASCII)
_SPLIT_YEAR = r"(?:19|20)\s?\d{2}(?!\d)"
_HEADING_DATED_WORDS = re.compile(
    "|".join(
        (
            # (a) a month name with a four-digit, split or apostrophe year
            rf"{_HEADING_MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?"
            rf"(?:\s?-\s?\d{{1,2}}(?:st|nd|rd|th)?)?(?:,\s*|\s+)(?:of\s+)?"
            rf"{_SPLIT_YEAR}",
            rf"{_HEADING_MONTH}(?:,\s*|\s*)(?:of\s+)?{_SPLIT_YEAR}",
            rf"{_HEADING_MONTH}(?:\s+\d{{1,2}}(?:st|nd|rd|th)?)?,?\s*'\d{{2}}(?!\d)",
            rf"{_HEADING_MONTH}\s?[/\-]\s?(?:19|20)\d{{2}}(?!\d)",
            # (a) a month name with two digits that cannot be a day ("Dec/96",
            # "December 96") or a four-digit year joined to it ("Oct2024"),
            # and a day, month name and year ("1-Oct-24", "01Oct2024")
            rf"{_HEADING_MONTH}\s?[/\-]\s?(?:3[2-9]|[4-9]\d)(?!\d)",
            r"\b(?:january|february|march|april|june|july|august|september|"
            r"october|november|december)\s(?:3[2-9]|[4-9]\d)(?!\d)",
            rf"{_HEADING_MONTH_WORD}(?:19|20)\d{{2}}(?!\d)",
            rf"(?<!\d)\d{{1,2}}(?P<dmy>-?)(?<![A-Za-z]){_HEADING_MONTH_STEM}\.?(?P=dmy)"
            r"(?:(?:19|20)\d{2}|\d{2})(?!\d)",
            # (c) after a label: a month name and two digits, a split year
            rf"{_TEMPORAL_LABEL}(?:{_HEADING_MONTH}\s?[/\-]\s?\d{{2}}(?!\d)"
            r"|(?:19|20)\s\d{2}(?!\d))",
        )
    ),
    re.IGNORECASE | re.ASCII,
)
_NUMBER_RUN = re.compile(r"\d+(?:[./\-]\d+)*", re.ASCII)
# The longest temporal label with its separators is shorter than this.
_LABEL_WINDOW = 64
# How far in front of a last day its year or its period is read.
_LAST_DAY_WINDOW = 240
# A longer line is a sentence.
_TITLE_LINE_LENGTH = 160
_HEADING_DASHES = str.maketrans(
    {
        **dict.fromkeys("\u2010\u2011\u2012\u2013\u2014\u2015\u2212", "-"),
        **dict.fromkeys("\u2018\u2019\u02bc", "'"),
    }
)


def _is_year(part: str) -> bool:
    return len(part) == 4 and part[:2] in ("19", "20")


def _is_month(part: str) -> bool:
    return len(part) <= 2 and 1 <= int(part) <= 12


def _is_day(part: str) -> bool:
    return len(part) <= 2 and 1 <= int(part) <= 31


def _run_is_date(parts: list[str], seps: list[str], label: str | None) -> bool:
    """Whether one whole number run is a date; ``label`` is "fiscal", "time" or None."""

    if len(parts) == 1:
        (only,) = parts
        return (label is not None and _is_year(only)) or (
            label == "fiscal" and len(only) == 2
        )
    if len(parts) == 2:
        first, second = parts
        if label == "fiscal" and len(first) == 2 and len(second) in (2, 4):
            # A fiscal-year range: "FY 24-25", "SFY 24/25".
            return seps[0] != "."
        if seps[0] == ".":
            # A dotted pair is a section number unless a label dates a month
            # and a four-digit year ("Effective 10.2025").
            return label is not None and _is_month(first) and _is_year(second)
        if _is_month(first) and _is_year(second):
            return True
        if seps[0] == "/" and _is_month(first) and len(second) == 2:
            return label is not None or int(second) >= 32
        if label is not None and _is_month(first) and len(second) == 2:
            return True
        return (
            label is not None
            and _is_year(first)
            and (len(second) == 2 or _is_year(second))
        )
    if len(parts) != 3 or seps[0] != seps[1]:
        return False
    first, second, third = parts
    if _is_year(first):
        return (
            seps[0] != "."
            and len(second) == 2
            and len(third) == 2
            and _is_month(second)
            and _is_day(third)
        )
    if not (_is_day(first) and _is_day(second)):
        return False
    if not (_is_month(first) or _is_month(second)):
        return False
    if seps[0] == "/":
        return len(third) == 2 or _is_year(third)
    return _is_year(third) or (label is not None and len(third) == 2)


def _run_dated(run: str, label: str | None) -> bool:
    parts = re.split(r"[./\-]", run)
    seps = re.findall(r"[./\-]", run)
    if _run_is_date(parts, seps, label):
        return True
    # A run that joins a date to more numbers by "-" or "/"
    # ("10/1-9/30/2026", "10/1/2025-9/30/2026", "TN 3-10/2024") prints that
    # date: a full three-part date or a month and a four-digit year on one
    # side, or a date on both sides.
    for index, sep in enumerate(seps):
        if sep == ".":
            continue
        left = (parts[: index + 1], seps[:index])
        right = (parts[index + 1 :], seps[index + 1 :])
        dates = [
            len(side[0]) > 1 and _run_is_date(*side, label) for side in (left, right)
        ]
        # A full three-part date, or a month and a four-digit year
        # ("TN 3-10/2024", "RTN 425/06-2013"), prints a date on its own.
        full = [
            dated
            and (len(side[0]) == 3 or (_is_month(side[0][0]) and _is_year(side[0][1])))
            for side, dated in zip((left, right), dates)
        ]
        if any(full) or all(dates):
            return True
    return False


def metadata_text_prints_date(text: str) -> bool:
    """Whether a row metadata string prints a date in any form.

    A calendar date, a month with a year, a fiscal year and the other shared
    forms of ``_METADATA_DATE`` (the unit text reads them too, with the bare
    year: :func:`text_prints_any_date`), or a short date after a temporal
    label (``Rev. 10-24``: :func:`heading_looks_dated` with a label in the
    text).
    """

    return bool(
        _METADATA_DATE.search(text)
        or _MAY_DATE.search(text)
        or (_LABEL_ANYWHERE.search(text) and heading_looks_dated(text))
    )


def heading_looks_dated(heading: str | None) -> bool:
    """Whether a heading dates the unit's text, readable as one start or not.

    True when the heading prints a month with a year, a full numeric date,
    or a year or short date right after a temporal label (see the rule
    above), also when it does not parse as one date (a split year such as
    ``October 1, 20 20``, a limit such as ``prior to April 3, 1982``). An
    outline, section or memo number (``1900.3.3``, ``06-38-04``), a year
    without a temporal label (``Act of 1990``), and a month or day without a
    year are not.
    """

    return isinstance(heading, str) and any(
        True for _span in _heading_date_spans(_folded_heading(heading))
    )


def _folded_heading(heading: str) -> str:
    """The heading with plain dashes and quotes and single spaces."""

    return " ".join(heading.translate(_HEADING_DASHES).split())


def _heading_date_spans(text: str) -> Iterator[tuple[int, int]]:
    """Each place that dates a folded heading (:func:`heading_looks_dated`)."""

    for match in _HEADING_DATED_WORDS.finditer(text):
        yield match.span()
    for match in _NUMBER_RUN.finditer(text):
        start = match.start()
        before = _LABEL_BEFORE.search(text[max(0, start - _LABEL_WINDOW) : start])
        label = None
        if before is not None:
            label = "fiscal" if before.group("fiscal") else "time"
            # An apostrophe year after a label: "Revised '24".
            if text[start - 1] == "'" and len(match.group()) == 2:
                yield match.span()
                continue
        if _run_dated(match.group(), label):
            yield match.span()


# --------------------------------------------------------------------------
# The recorded publisher heading
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class RecordedHeadingRow:
    """The release-bound fields of one corpus row that the witness reads."""

    citation_path: str
    version: str
    source_path: str | None
    heading: str | None
    metadata: Mapping[str, Any]


def _heading_key(value: object) -> str:
    return " ".join(value.split()).casefold() if isinstance(value, str) else ""


def _names_a_position(heading: str, row: RecordedHeadingRow) -> bool:
    """Whether the heading prints the unit's own position in the document.

    The position is the last segment of the citation path and the source
    page number the row records. Extractors label positional cuts with them
    ("Page 12", "HTS 7201", "Section 3" for ``section-3``); a heading that
    prints one is not shown to be the publisher's own text. A separator
    (``-``, ``_``, ``.`` or a space) in the position matches any run of them.
    """

    positions = {row.citation_path.rpartition("/")[2]}
    page = row.metadata.get("page_number")
    if isinstance(page, int) and not isinstance(page, bool):
        positions.add(str(page))
    elif isinstance(page, str) and page.strip():
        positions.add(page.strip())
    for position in positions:
        parts = [part for part in re.split(r"[-_.\s]+", position) if part]
        if not parts:
            continue
        joined = r"[-_.\s]+".join(re.escape(part) for part in parts)
        if re.search(
            rf"(?<![0-9A-Za-z]){joined}(?![0-9A-Za-z])", heading, re.IGNORECASE
        ):
            return True
    return False


def recorded_publisher_heading(
    row: RecordedHeadingRow,
    *,
    parent: RecordedHeadingRow | None,
    siblings: Sequence[RecordedHeadingRow] = (),
) -> str | None:
    """The unit's recorded heading when it is shown to be its own publisher text.

    All of these must hold; anything else returns ``None``:

    1. The heading is not empty.
    2. The unit is a part cut from one publisher document: its parent row (the
       citation path less its last segment) is in the same version and records
       the same, non-empty ``source_path``. A document-level row has no such
       parent: its heading is the manifest's title, not text cut from inside
       the document.
    3. The heading is not a label of the document or the unit: it differs
       from the parent's heading and from every text field of the unit's and
       the parent's metadata (a ``title``, a ``sheet_name``).
    4. The heading does not print the unit's position (:func:`_names_a_position`).
    5. No sibling (another row under the same parent, in the same version)
       records the same heading: a shared heading is not shown to be this
       unit's own.

    The comparisons ignore case and runs of whitespace.
    """

    heading = " ".join((row.heading or "").split())
    if not heading:
        return None
    parent_path = row.citation_path.rpartition("/")[0]
    if (
        parent is None
        or not parent_path
        or parent.citation_path != parent_path
        or parent.version != row.version
        or not row.source_path
        or parent.source_path != row.source_path
    ):
        return None
    key = heading.casefold()
    labels = {_heading_key(parent.heading)} | {
        _heading_key(value)
        for metadata in (row.metadata, parent.metadata)
        for value in metadata.values()
        if isinstance(value, str)
    }
    if key in labels or _names_a_position(heading, row):
        return None
    for sibling in siblings:
        if (
            sibling.citation_path != row.citation_path
            and sibling.citation_path.rpartition("/")[0] == parent_path
            and sibling.version == row.version
            and _heading_key(sibling.heading) == key
        ):
            return None
    return heading


def _heading_row(record: Any) -> RecordedHeadingRow:
    return RecordedHeadingRow(
        citation_path=record.row.citation_path,
        version=record.row.version,
        source_path=record.row.source_path,
        heading=record.heading if isinstance(record.heading, str) else None,
        metadata=record.metadata if isinstance(record.metadata, Mapping) else {},
    )


def publisher_heading_in_records(unit: Any, records: Iterable[Any]) -> str | None:
    """The witnessed publisher heading of ``unit`` among its release's rows.

    ``records`` are the active rows of the unit's jurisdiction and document
    class (bodyless rows included). The unit's citation path and its parent's
    must each name exactly one row there; the witness is
    :func:`recorded_publisher_heading`. The encoder and the start-date check
    both read the heading through this function.
    """

    citation_path = unit.row.citation_path
    parent_path = citation_path.rpartition("/")[0]
    if not parent_path:
        return None
    family = [
        record
        for record in records
        if record.row.citation_path == parent_path
        or record.row.citation_path.rpartition("/")[0] == parent_path
    ]
    units = [r for r in family if r.row.citation_path == citation_path]
    parents = [r for r in family if r.row.citation_path == parent_path]
    if len(units) != 1 or len(parents) != 1 or units[0].row != unit.row:
        return None
    return recorded_publisher_heading(
        _heading_row(unit),
        parent=_heading_row(parents[0]),
        siblings=tuple(_heading_row(r) for r in family if r is not units[0]),
    )


def _attested_resolved_path(
    corpus_citation_path: str,
    release: object,
    attestation: object,
) -> str | None:
    """The attested resolved path of ``corpus_citation_path``, or ``None``.

    The attestation must have resolved exactly this request
    (``requested_corpus_citation_path``) in this release (same release name,
    content digest and selector digest), and its row must sit at the
    resolved path it names. A sliced unit (a paragraph of a stored section)
    resolves to its parent row; the request and the resolved path then
    differ, and the row is read at the resolved path.
    """

    from axiom_encode.corpus_resolver import LocalCorpusRelease

    if (
        not corpus_citation_path
        or not isinstance(release, LocalCorpusRelease)
        or not isinstance(attestation, Mapping)
    ):
        return None
    attested_row = attestation.get("row")
    resolved_path = attestation.get("resolved_corpus_citation_path")
    if (
        not isinstance(attested_row, Mapping)
        or not isinstance(resolved_path, str)
        or not resolved_path
        or attestation.get("requested_corpus_citation_path") != corpus_citation_path
        or attestation.get("corpus_release") != release.name
        or attestation.get("corpus_release_content_sha256") != release.content_sha256
        or attestation.get("corpus_release_selector_sha256") != release.selector_sha256
        or attested_row.get("citation_path") != resolved_path
    ):
        return None
    return resolved_path


def _is_attested_row(row: Any, attestation: Mapping[str, Any], path: str) -> bool:
    attested_row = attestation["row"]
    return (
        row.citation_path == path
        and attested_row.get("record_id") == row.record_id
        and attested_row.get("provision_file_sha256") == row.provision_file_sha256
    )


def corpus_publisher_heading(
    corpus_citation_path: str,
    release: object,
    *,
    attestation: object,
) -> str | None:
    """The unit's witnessed publisher heading in a bound release, or ``None``.

    The source attestation must have resolved this request in this release
    (:func:`_attested_resolved_path`), and the row at the attested resolved
    path must be the row it names (same ``record_id`` and provision file
    digest): a heading read for any other row or release is never this
    unit's evidence. Without a release, an attestation or a readable scope
    there is no heading.
    """

    from axiom_encode.corpus_resolver import iter_active_local_corpus_rows

    resolved_path = _attested_resolved_path(corpus_citation_path, release, attestation)
    if resolved_path is None:
        return None
    parts = resolved_path.split("/")
    if len(parts) < 3 or not all(parts):
        return None
    try:
        records = tuple(
            iter_active_local_corpus_rows(
                release,
                jurisdiction=parts[0],
                document_class=parts[1],
                include_bodyless=True,
            )
        )
    except Exception:  # noqa: BLE001 - no heading is never a pass
        return None
    units = [r for r in records if r.row.citation_path == resolved_path]
    if len(units) != 1 or not _is_attested_row(
        units[0].row, attestation, resolved_path
    ):
        return None
    return publisher_heading_in_records(units[0], records)


# A block of a page of the Arizona DES manual (its FAA chapters).
_AZ_PAGE_BLOCK = re.compile(
    r"(?P<page>us-az/manual/des/faa[0-9]+/[^/]+)/block-(?P<number>[1-9][0-9]*)"
)
# Arizona's form of the line, the whole last line of a page.
_AZ_PAGE_LINE = re.compile(
    r"last revised (?P<revised>[0-9]{2}/[0-9]{2}/[0-9]{4});? "
    r"effective (?P<effective>[0-9]{2}/[0-9]{2}/[0-9]{4})"
)
_LAST_REVISED = re.compile(r"last\s+revised", re.IGNORECASE)
# A date, or a phrase that names a time of the year: a month and day (also
# without a year), a year, a month name, a fiscal year or the yearly COLA.
# "10-15 minutes" is an amount and "R6-12-704" a section, not a month and day.
_PAGE_WHEN = (
    r"(?:(?<![\w$.,-])(?:0?[1-9]|1[0-2])\s?"
    r"(?:/\s?(?:0?[1-9]|[12]\d|3[01])|-\s?(?:0?[1-9]|[12]\d|3[01])"
    r"(?!\d|[\s-]?(?i:(?:business|calendar|working)\s)?"
    r"(?i:minute|hour|day|week|month|year|member|person|people|percent|%)))"
    r"(?:\s?[/-]\s?(?:\d{4}|\d{2}))?(?!\d|-\d)"
    r"|(?<![\d$.,])\d{1,2}\.\d{1,2}\.\d{2,4}(?!\d)"
    r"|(?<![\d$.,])(?:19|20)\d{2}(?!\d)"
    r"|\b(?i:january|february|march|april|june|july|august|september|october"
    r"|november|december)\b"
    r"|\b(?:Jan|Feb|Mar|Apr|May|MAY|Jun|Jul|Aug|Sept?|Oct|Nov|Dec)\b"
    r"|\b(?i:jan|feb|mar|apr|may|jun|jul|aug|sept?|oct|nov|dec)\.?\s?\d"
    r"|\b(?:FF?Y|CY)\s?(?:\d|\b)"
    r"|\b(?i:fiscal\s+year|cost[\s-]of[\s-]living)\b"
    r"|\bCOLA\b)"
)
# The words between, in one sentence. A period ends it only at the end of a line or
# before a capitalized word, and not after a single letter ("U.S. Code").
_PAGE_GAP = r"(?:[^.;]|(?<=\b[A-Za-z])\.|\.(?!\s*\n|\s*\Z|\s+[A-Z][a-z]))"
_EFFECTIVE_WORD = r"(?i:eff\.|eff(?:ect(?:ive)?)?\b)"
# In both orders: "effective 05/01/2026", "05/01/2026 is the effective date".
_EFFECTIVE_WHEN = re.compile(
    rf"\b{_EFFECTIVE_WORD}{_PAGE_GAP}{{0,80}}?{_PAGE_WHEN}"
    rf"|{_PAGE_WHEN}{_PAGE_GAP}{{0,40}}?\b{_EFFECTIVE_WORD}"
)
# "On or after" counts only where it opens a sentence: inside one it also dates an
# event ("paroled on or after 04/21/1980").
_START_WHEN = re.compile(
    rf"{_EFFECTIVE_WHEN.pattern}"
    r"|\b(?:(?i:begin(?:s|ning)?|start(?:s|ing)?|commenc(?:es?|ing)"
    r"|as\s+of|on\s+and\s+after)|On\s+or\s+after|ON\s+OR\s+AFTER)\b"
    rf"{_PAGE_GAP}{{0,80}}?{_PAGE_WHEN}"
)
_REVISED_WHEN = re.compile(
    rf"\b(?i:(?:last\s*)?(?:revised|updated)|revision|rev)\b"
    rf"{_PAGE_GAP}{{0,80}}?{_PAGE_WHEN}"
)


def _page_text(text: str | None) -> str:
    """``text`` with its dashes, slashes, digits and hidden characters folded."""

    folded = unicodedata.normalize("NFKC", text or "")
    folded = re.sub(r"[\u2010-\u2015\u2212]", "-", folded).replace("\u2044", "/")
    return "".join(c for c in folded if unicodedata.category(c) != "Cf")


def _states_revision_and_effect(text: str | None) -> bool:
    """Whether one block prints a revision date and an effective date.

    ``revised``, ``revision``, ``rev.`` or ``updated``, and ``effective`` in any
    form, each with a date near it. The words alone (``was last revised to be
    effective``) date nothing, and the date of a revision is no effective date.
    """

    def undated(revision: re.Match[str]) -> str:
        found = revision.group()
        return found if re.search(rf"\b{_EFFECTIVE_WORD}", found) else ";"

    read = _page_text(text)
    return bool(
        _REVISED_WHEN.search(read)
        and _EFFECTIVE_WHEN.search(_REVISED_WHEN.sub(undated, read))
    )


def _us_date(value: str) -> date | None:
    try:
        return datetime.strptime(value, "%m/%d/%Y").date()
    except ValueError:
        return None


def corpus_page_line(
    corpus_citation_path: str,
    release: object,
    *,
    attestation: object,
    source_as_of: date | None,
) -> PageLine | None:
    """The effective-date line of the unit's Arizona manual page, or ``None``.

    ``None`` for a unit that is no block of an Arizona DES manual page, and
    for a page where no block prints a revision date together with an effective
    date (:func:`_states_revision_and_effect`; a page with only ``last revised
    <date>`` stays as it is). The page is read
    from the bound release, as the unit's heading and metadata are: the unit
    must be the attested row (:func:`_attested_resolved_path`,
    :func:`_is_attested_row`). The line gives a start only when all hold, and
    every unproven case is a :class:`PageLine` with a ``refusal``:

    * every block of the page stands in the unit's own provisions file (same
      file and digest), and the blocks are whole: numbered 1 to N without a
      gap or a repeat, with N as the ``block_count`` of each row;
    * ``last revised`` stands once on the page, in block N;
    * the last nonblank line of block N is exactly ``last revised MM/DD/YYYY
      effective MM/DD/YYYY``, with or without ``;`` before ``effective``, and
      both dates are real;
    * no other text of the page, in a block (also the unit itself) or in a
      heading, prints a start word with a date, also with a month and day alone,
      a month name, a fiscal year or the COLA (``Effective 10/1``): it may state
      another start for a part of the page;
    * the effective date is not after ``source_as_of``, the only fixed date
      that the start-basis rule has: a later date is a future start for the
      text that the corpus captured.
    """

    from axiom_encode.corpus_resolver import (
        LocalCorpusRelease,
        iter_active_local_corpus_rows,
    )

    resolved_path = _attested_resolved_path(corpus_citation_path, release, attestation)
    unit_path = resolved_path or corpus_citation_path
    match = _AZ_PAGE_BLOCK.fullmatch(unit_path or "")
    # Without a bound release there is no page to read, and no row metadata
    # either: the snapshot is barred there already.
    if match is None or not isinstance(release, LocalCorpusRelease):
        return None
    unread = PageLine(unit_path, "", None, "the page could not be read")
    if resolved_path is None:
        return unread
    try:
        records = tuple(
            iter_active_local_corpus_rows(
                release,
                jurisdiction="us-az",
                document_class=MANUAL_DOCUMENT_CLASS,
                include_bodyless=True,
            )
        )
    except Exception:  # noqa: BLE001 - an unread page is never a pass
        return unread
    blocks = sorted(
        (
            (int(block["number"]), record)
            for record in records
            if (block := _AZ_PAGE_BLOCK.fullmatch(record.row.citation_path))
            and block["page"] == match["page"]
        ),
        key=lambda item: item[0],
    )
    units = [r for _number, r in blocks if r.row.citation_path == resolved_path]
    if len(units) != 1 or not _is_attested_row(
        units[0].row, attestation, resolved_path
    ):
        return unread
    if not any(_states_revision_and_effect(r.body) for _number, r in blocks):
        return None

    last = blocks[-1][1]
    body = last.body or ""
    text = next((s.strip() for s in reversed(body.splitlines()) if s.strip()), "")

    def refused(reason: str) -> PageLine:
        return PageLine(last.row.citation_path, text, None, reason, body)

    file = (units[0].row.provision_file, units[0].row.provision_file_sha256)
    if any(
        (r.row.provision_file, r.row.provision_file_sha256) != file
        for _number, r in blocks
    ):
        return refused("the blocks of the page stand in more than one provisions file")
    if [number for number, _r in blocks] != list(range(1, len(blocks) + 1)) or any(
        r.metadata.get("block_count") != len(blocks) for _number, r in blocks
    ):
        return refused("the corpus does not hold every block of the page")
    if sum(len(_LAST_REVISED.findall(r.body or "")) for _number, r in blocks) != 1:
        return refused("`last revised` does not stand exactly once on the page")
    line = _AZ_PAGE_LINE.fullmatch(text)
    if line is None:
        return refused(
            "the last line of the page is not `last revised MM/DD/YYYY effective "
            "MM/DD/YYYY`"
        )
    effective = _us_date(line["effective"])
    if effective is None or _us_date(line["revised"]) is None:
        return refused("the line prints a date that does not exist")
    others = [r.body for _number, r in blocks[:-1]]
    others.append(body[: body.rindex(text)])
    others += [r.heading for _number, r in blocks]
    others += [r.heading for r in records if r.row.citation_path == match["page"]]
    for other in others:
        if second := _START_WHEN.search(_page_text(other)):
            found = " ".join(second.group().split())
            return refused(f"the page also prints a start in `{found}`")
    if source_as_of is None or effective > source_as_of:
        return refused("the effective date is after the corpus `source_as_of`")
    return PageLine(last.row.citation_path, text, effective, None, body)


def _cites_page_line(rule: Mapping[str, Any], line: PageLine) -> bool:
    """Whether a start-date proof atom of ``rule`` quotes the page's line.

    The atom has ``kind: effective_period``, cites the page's last block and
    quotes the whole line, equal up to whitespace as proof validation compares
    a quote (:func:`collapse_evidence_whitespace`).
    """

    return any(
        str(atom.get("kind") or "").strip() == START_DATE_PROOF_KIND
        and _atom_citation_path(atom) == line.citation_path
        and any(
            collapse_evidence_whitespace(text)
            == collapse_evidence_whitespace(line.text)
            for _field, text in proof_source_evidence_texts(atom.get("source"))
        )
        for atom in rule_proof_atoms(rule)
    )


_SITE = "axiom_encode/harness/start_date_evidence.py:date_silent_start_issues"
_START_FIELD = "rules[].versions[].effective_from"

CHECK_START_UNSUPPORTED = declare_check(
    "complete-source-unit:effective-date/start-unsupported",
    title="Start date of a date-silent unit has no support in its own evidence",
    requires=(
        f"In a manual source unit that prints no date, every `{_START_FIELD}` "
        "(including its `from` alias and rule-level implicit versions) "
        "is the `0001-01-01` scaffold, the corpus `expression_date` or "
        "`source_as_of`, the evidence floor (the first day of the first full "
        "calendar month on or after `source_as_of`; not when the unit's "
        "recorded publisher heading dates the text (a month with a year, a "
        "full date, a year after a temporal label, or another stated start) "
        "and does not state the floor itself), "
        "a date printed in the "
        "evidence text of an `effective_period` proof atom of the same rule, "
        "or the start date that the unit's recorded publisher heading "
        "states as a commencement label followed by its only date (for "
        "example `Effective: <date>`)."
    ),
    why=(
        "A start date that nothing in the unit supports was copied from a "
        "neighbouring module or guessed. The rule then claims to apply from a "
        "date for which the corpus holds no evidence about this unit, and "
        "compile, the other completeness checks and the companion tests all "
        "pass on it."
    ),
    fix=(
        f"Change `{_START_FIELD}` (and the companion test periods that depend "
        "on it) to a date the unit's own evidence supports: a date printed in "
        "`./source.txt`, a date printed in the evidence text of a proof atom "
        "of the same rule with `kind: effective_period`, the start date that "
        "the unit's recorded publisher heading states (`Effective: <date>`, "
        "shown in `./provision-metadata.txt`, when the check names it as "
        "support), the "
        "corpus `expression_date` or `source_as_of`, the evidence floor "
        "(unless the check says the unit's dated heading bars it), or "
        "the `0001-01-01` scaffold. A date quoted by any other proof atom is "
        "not support. Do not copy the start date of a neighbouring "
        "module. The evidence floor is a proposed calendar convention, not a "
        "claimed legal commencement date. The same rule applies to a `from` "
        "alias and to the start on a rule with absent or empty `versions`."
    ),
    cause="encoder_output",
    gate="ci",
    site=_SITE,
)

_BASIS_SITE = "axiom_encode/harness/start_date_evidence.py:start_basis_issues"
_BASIS_REQUIRES = (
    "the date is printed in the unit text, not only as the last day of something or "
    "behind a title that does not say what the date is, "
    "or in the evidence text of an "
    "`effective_period` proof atom of the same rule that cites the unit's "
    "requested corpus path and lies outside the unit text (a text inside "
    "it, or an atom of the stored parent of a slice, adds nothing; a month "
    "or day-first date at the very start of such a text is not read) "
    "(`printed`), is the start that the unit's witnessed publisher heading "
    "states (`heading`), is a date that the corpus row metadata of the unit "
    "or of a component row of a composed unit states, or an "
    "`expression_date` of either of which the row says that it states a start "
    "(`metadata`; the kind `section-effective` or `document-effective`, or January "
    "1 of the row's `tax_year`; a revision or current-through date is no basis while an "
    "effective-date field states a date, readable or not, or an "
    "effective-date note prints one), or is `source_as_of` or the evidence "
    "floor while the unit text, the heading recorded on its row and the "
    "metadata state no date (`snapshot`)"
)
_BASIS_FIX = (
    f"Change `{_START_FIELD}` (and the companion test periods that depend on "
    "it) to a date with a basis that the issue lists: a printed date, the "
    "heading's start, a stated metadata date, or the snapshot floor when "
    "nothing states a date. Prefer them in that order. Do not use the "
    "`0001-01-01` scaffold, and do not copy or import the start of a "
    "context module: a date that equals another module's start gets no "
    "support from that match. When no basis gives a start, stop with an "
    "unresolved-context blocker that names the missing start-date evidence."
)

CHECK_START_WITHOUT_BASIS = declare_check(
    "complete-source-unit:effective-date/start-without-basis",
    title="Start date of a new candidate has no basis in its unit's evidence",
    requires=(
        f"In a new candidate of any corpus document class, every "
        f"`{_START_FIELD}` (including its `from` alias and rule-level "
        f"implicit versions) has a code-computed basis: {_BASIS_REQUIRES}. "
        "The `0001-01-01` scaffold and a date copied from a context or "
        "imported module have no basis. With amendment or commencement "
        "context a start without a basis passes only when it is the "
        "`commencement_date` of a bound document that targets the unit, or "
        "when an `effective_period` proof atom of the same version quotes a "
        "bound document, or another manual page of the same publisher, and "
        "the quote and that page both state the date after `effective` at "
        "the start of a statement (in a reviewed replacement never when it is "
        "`1974-01-01`, `1990-01-01` or `2024-01-01`, when it is `2008-10-01` "
        "without the statement named below, or when a module on the list below "
        "already had it). Such an atom may instead quote a whole "
        "commencement sentence, to its full stop, of a bound document that is "
        "required for the unit and that no `commencement_date` speaks for: a "
        "numbered provision starts on that date, or the act itself when the "
        "document holds nothing but that sentence and its heading. A reviewed "
        "repair of a signed "
        "module may keep a start without a basis only at a site where the "
        "signed predecessor writes the same start scalar, at the same rule "
        "index and label, version and start key, in files where no two rules "
        "share a label. A reviewed replacement may keep the replaced module's "
        "start of the one rule with the same name, at the same version and "
        "start key, only while the source states no date, the unit is no "
        "manual unit, the date is not `1974-01-01`, `1990-01-01` or "
        "`2024-01-01` (which "
        "earlier encodes wrote by default), a reviewed record states that the "
        "rule was in force on the date when it is `2008-10-01` (7 USC 2012(j) "
        "and 2017(a) need none), the module is not on the list of "
        "modules known to have an unsupported start and the signed manifest "
        "labels the start `carried`. For this the reader also sees year ranges, "
        "dates without separators, days in words and words that date a start "
        "(`takes effect on the first day of the month`). A date that only the "
        "unit text prints does not "
        "count when a reviewed date reading of this rule and this exact text "
        "says of every printed date why it is no start of the rule."
    ),
    why=(
        "A start with no basis in the unit's own evidence is a scaffold, a "
        "date copied from a neighbouring module or a guess. The engine "
        "applies a rule only from its first start, so a scaffold silently "
        "applies today's text to every past period, and a copied date is "
        "arbitrary; compile, the other checks and the companion tests all "
        "pass on it. On a block of an Arizona DES manual page, the effective "
        "date in the page's last line can also be a basis (`page_line`); the "
        "issue then names the date and the proof atom that it needs."
    ),
    fix=_BASIS_FIX,
    cause="encoder_output",
    gate="ci",
    site=_BASIS_SITE,
)

CHECK_SNAPSHOT_START_WITH_STATED_DATE = declare_check(
    "complete-source-unit:effective-date/snapshot-start-with-stated-date",
    title="Snapshot start used while the unit states a date",
    requires=(
        f"In a new candidate of any corpus document class without amendment "
        f"context, a `{_START_FIELD}` "
        "that equals `source_as_of` or the evidence floor and has no other "
        "basis is used only when the unit text prints no date, for a statute "
        "or regulation the stored rows above the unit could be read and print "
        "no start word with a date after the capture, no heading "
        "recorded on the unit's row (witnessed or not) dates the text, the "
        "corpus row metadata of the unit and of every component row of a "
        "composed unit states none (a value of any field that holds an ISO "
        "date other than `source_as_of`, or prints a date in another form "
        "such as `October 1, 2024`, `10/01/2024`, `3/1/26`, `03/2026`, "
        "`03-2026` or `FY 2026`, states one; the capture fields are skipped, "
        "and so is `created_date` on a row whose `source_url` is an http(s) "
        "URL on the US Code host), the corpus `expression_date` equals "
        "`source_as_of`, and every component row has the unit's "
        "`source_as_of` and an `expression_date` equal to it."
    ),
    why=(
        "The evidence floor only rounds the corpus snapshot date to a month. "
        "When the unit's text, heading or metadata states a date, that date "
        "dates the text, and a snapshot start hides it: the module claims the "
        "text starts at the capture, which no evidence says. The effective "
        "date in the last line of an Arizona DES manual page also dates every "
        "block of that page."
    ),
    fix=_BASIS_FIX,
    cause="encoder_output",
    gate="ci",
    site=_BASIS_SITE,
)


def citation_document_class(corpus_citation_path: str | None) -> str | None:
    """The corpus document class: the second segment of a citation path."""

    parts = (corpus_citation_path or "").strip().split("/")
    return parts[1] if len(parts) > 2 and parts[0] and parts[1] else None


def is_manual_citation(corpus_citation_path: str | None) -> bool:
    """The scope of the start-date rule, for the prompt and for the check."""

    return citation_document_class(corpus_citation_path) == MANUAL_DOCUMENT_CLASS


def _mappings(node: object) -> Iterator[Mapping[str, Any]]:
    for item in node if isinstance(node, list) else ():
        if isinstance(item, Mapping):
            yield item


START_DATE_PROOF_KIND = "effective_period"


def start_date_proof_texts(
    rule: Mapping[str, Any],
    *,
    citation_paths: Sequence[str] | None = None,
    unit_text: str | None = None,
) -> tuple[str, ...]:
    """The start-date proof evidence of ``rule``.

    Each evidence text of a rule-level proof atom of this rule with ``kind:
    effective_period``. Atoms of another kind and atoms of another rule are
    not start-date evidence. The ``path`` is not examined (module docstring).
    With ``citation_paths`` (the start-basis rule of a new candidate), an
    atom counts only when its ``source.corpus_citation_path`` is the first of
    them, the requested unit: a date quoted from another unit (also the
    stored parent of a sliced unit, whose other paragraphs do not date the
    slice), or from no named unit, does not date this unit's text. An
    evidence text inside ``unit_text`` adds nothing either: the unit text
    itself is read for a printed date, and a fragment cut from it can print a
    date the text does not (``March 2026`` cut from ``15 March 2026``). What
    is left is evidence outside the unit body (such as its source history),
    read by :func:`excerpt_prints_date`.

    The atoms and their texts come from the proof validator's reader. It reads
    ``rules[].metadata.proof.atoms``, or ``rules[].proof.atoms`` when the rule
    has no ``metadata.proof``, and both ``source.excerpt`` and
    ``source.quote``; proof validation authenticates exactly those texts
    against the corpus. An ``excerpt`` anywhere else is not proof evidence.
    """

    paths = None if citation_paths is None else tuple(citation_paths)
    texts: list[str] = []
    for atom in rule_proof_atoms(rule):
        if str(atom.get("kind") or "").strip() != START_DATE_PROOF_KIND:
            continue
        cited = _atom_citation_path(atom)
        if paths is not None and (not paths or cited != paths[0]):
            continue
        for _field, text in proof_source_evidence_texts(atom.get("source")):
            if paths is not None and _inside(text, unit_text):
                continue
            texts.append(text)
    return tuple(texts)


# A date form at the very start of an excerpt that may be the tail of a longer
# date whose day number the cut removed: a month with a year (``March 2026``,
# ``03/2026``, cut from ``15 March 2026``, ``15/03/2026``) or a day-first date
# (``1 March 2026`` cut from ``21 March 2026``). The words that join a day to
# its month may stand in front (``day of March, 2026``, ``month of March 2026``).
_EXCERPT_LEADING_TAIL = re.compile(
    r"[^\w]*(?:(?:days?|of|in|on|for|from|with|the|benefit|month)\s+)*(?:"
    rf"(?:{_MONTH_WORD}|may\.?),?\s+\d{{4}}(?!\d)"
    r"|\d{1,2}[/-]\d{4}(?![\d/-])"
    rf"|\d{{1,2}}{_ORDINAL}(?:{_DAY_OF})?\s+(?:{_MONTH_WORD}|may\.?),?\s+\d{{2,4}}(?!\d)"
    r")",
    re.IGNORECASE,
)


def excerpt_prints_date(text: str, value: date) -> bool:
    """Whether an excerpt from outside the unit body prints ``value``.

    As :func:`text_prints_date`, except that a date form at the very start
    of the excerpt that may have lost a day number in front of it (a month
    with a year, or a day-first date) does not count: the excerpt is read
    without it.
    """

    match = _EXCERPT_LEADING_TAIL.match(text)
    return text_prints_date(text[match.end() :] if match else text, value)


def _inside(text: str, unit_text: str | None) -> bool:
    """Whether ``text`` (whitespace folded) is a nonblank part of ``unit_text``."""

    needle = " ".join(text.split())
    return (
        bool(needle) and unit_text is not None and needle in " ".join(unit_text.split())
    )


def _atom_citation_path(atom: Mapping[str, Any]) -> str | None:
    source = atom.get("source")
    value = source.get("corpus_citation_path") if isinstance(source, Mapping) else None
    return value.strip() if isinstance(value, str) and value.strip() else None


_LENIENT_ISO_DATE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")


def _version_start_field(version: Mapping[str, Any]) -> str:
    """Name the stated field, including a duplicate alias pair."""

    fields = (name for name in ("effective_from", "from") if name in version)
    return "/".join(fields) or "effective_from"


def version_bound(version: Mapping[str, Any], bound: str) -> date | str | None:
    """The ``from`` or ``to`` date of one version, as the engine reads it.

    Returns a date, an unreadable text, or ``None`` when the version states
    none. ``from`` and ``to`` are serde aliases of ``effective_from`` and
    ``effective_to`` at the CI engine pin; supplying both names is a duplicate
    field, not a precedence rule. The engine also compiles a date without zero
    padding (``2025-10-1``), and YAML reads an unquoted timestamp as a
    ``datetime``; both are read as their calendar day. Any other non-null value
    is returned as text: the caller cannot show that it is a date.
    """

    name = f"effective_{bound}"
    if name in version and bound in version:
        return f"duplicate {name}/{bound} fields"
    raw = version.get(name, version.get(bound))
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw.date()
    if isinstance(raw, date):
        return raw
    if isinstance(raw, str):
        match = _LENIENT_ISO_DATE.fullmatch(raw.strip())
        if match is not None:
            try:
                return date(*(int(part) for part in match.groups()))
            except ValueError:
                pass
    return repr(raw) if not isinstance(raw, str) else raw


def _version_start(version: Mapping[str, Any]) -> date | str | None:
    """The start of one version. ``None``: the compiler refuses a missing start."""

    return version_bound(version, "from")


def _version_end(version: Mapping[str, Any]) -> date | str | None:
    """The end of one version. ``None``: the version has no end."""

    return version_bound(version, "to")


@dataclass(frozen=True)
class _StatedStart:
    """One stated start of an effective version, and where it stands."""

    rule: Mapping[str, Any]
    rule_index: int
    field: str
    start: date | str
    end: date | str | None = None

    @property
    def rule_name(self) -> str:
        return str(self.rule.get("name") or "").strip()

    @property
    def rule_label(self) -> str:
        """The rule name, or its position when the rule has no name."""

        return self.rule_name or f"rules[{self.rule_index}]"


def _stated_starts(payload: Mapping[str, Any]) -> Iterator[_StatedStart]:
    """Each stated start of the engine's effective versions.

    Mirror ``RuleDefinition.effective_versions`` at the CI engine pin:
    nonempty versions replace rule-level fields; absent or empty versions
    use the rule's formula and start as one implicit version. Malformed
    version containers remain the compiler's responsibility.
    """

    rules = payload.get("rules")
    for rule_index, rule in enumerate(rules if isinstance(rules, list) else ()):
        if not isinstance(rule, Mapping):
            continue
        versions = rule.get("versions", [])
        # serde_yaml reads a blank/comment-only scalar as an empty Vec. The
        # explicit null spellings also load as None here, but compile refuses
        # those independently rather than supplying an implicit start.
        if versions is None:
            versions = []
        if not isinstance(versions, list):
            continue
        selected: Iterator[tuple[Mapping[str, Any], str]]
        if versions:
            selected = (
                (version, f"versions[{index}].{_version_start_field(version)}")
                for index, version in enumerate(versions)
                if isinstance(version, Mapping)
            )
        elif (
            rule.get("formula") is not None
            or rule.get("effective_from") is not None
            or rule.get("from") is not None
        ):
            selected = iter(((rule, _version_start_field(rule)),))
        else:
            continue
        for version, field in selected:
            start = _version_start(version)
            if start is not None:
                yield _StatedStart(
                    rule, rule_index, field, start, _version_end(version)
                )


def _version_starts(
    payload: Mapping[str, Any],
) -> Iterator[tuple[str, str, date | str]]:
    """``(rule name, field path, start)`` for the engine's effective versions."""

    for stated in _stated_starts(payload):
        yield stated.rule_name, stated.field, stated.start


_SYMBOL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class _EngineStartLoader(yaml.SafeLoader):
    """Project raw keys without YAML merge inheritance, as serde structs do."""

    def flatten_mapping(self, node):
        # The engine ignores the unknown << field on RuleDefinition and
        # RuleVersion. Filter the raw nodes before SafeLoader can inherit
        # versions or an alias date that the engine never consumes.
        node.value = [
            (key, value)
            for key, value in node.value
            if key.tag != "tag:yaml.org,2002:merge"
        ]
        super().flatten_mapping(node)

    def construct_mapping(self, node, deep=False):
        payload = super().construct_mapping(node, deep=deep)
        for key, value in node.value:
            if (
                key.value == "versions"
                and value.tag == "tag:yaml.org,2002:null"
                and value.value
            ):
                # Unlike an empty scalar, explicit null/~ is not an engine
                # Vec. Keep it non-list so an invalid imported provider
                # cannot lend its unused rule-level start as evidence.
                payload["versions"] = value.value
        return payload


def _node_value(node: object, key: str) -> object | None:
    """The value node of the one ``key`` of a mapping node, else ``None``."""

    if not isinstance(node, yaml.MappingNode):
        return None
    values = [
        value
        for name, value in node.value
        if isinstance(name, yaml.ScalarNode) and name.value == key
    ]
    return values[0] if len(values) == 1 else None


def _start_scalar_texts(
    content: str,
) -> dict[tuple[int, str, str], tuple[object, ...]] | None:
    """``(rule index, rule label, field) -> the start scalars as written``.

    Each scalar is read from the YAML nodes as (text, style, tag), so two
    starts are equal only when their bytes spell the same scalar. A site
    whose start key is repeated, or is not a scalar, has no entry. ``None``
    when the content cannot be read, or when two rules have the same label
    (a repeated name, or a name such as ``rules[3]`` that is also the label
    of an unnamed rule): a label then does not name one rule.
    """

    try:
        root = yaml.compose(content, Loader=_EngineStartLoader)
    except yaml.YAMLError:
        return None
    rules = _node_value(root, "rules")
    if not isinstance(rules, yaml.SequenceNode):
        return None
    labels: list[str] = []
    for rule_index, rule in enumerate(rules.value):
        name = _node_value(rule, "name") if isinstance(rule, yaml.MappingNode) else None
        labels.append(
            name.value.strip()
            if isinstance(name, yaml.ScalarNode) and name.value.strip()
            else f"rules[{rule_index}]"
        )
    if len(set(labels)) != len(labels):
        return None
    texts: dict[tuple[int, str, str], tuple[object, ...]] = {}
    for rule_index, rule in enumerate(rules.value):
        if not isinstance(rule, yaml.MappingNode):
            continue
        label = labels[rule_index]
        versions = _node_value(rule, "versions")
        if isinstance(versions, yaml.SequenceNode) and versions.value:
            sites = [
                (f"versions[{index}].", version)
                for index, version in enumerate(versions.value)
            ]
        else:
            sites = [("", rule)]
        for prefix, node in sites:
            if not isinstance(node, yaml.MappingNode):
                continue
            keys = [
                key
                for key in ("effective_from", "from")
                if any(
                    isinstance(name, yaml.ScalarNode) and name.value == key
                    for name, _value in node.value
                )
            ]
            values = [_node_value(node, key) for key in keys]
            if not keys or not all(isinstance(v, yaml.ScalarNode) for v in values):
                continue
            texts[(rule_index, label, prefix + "/".join(keys))] = tuple(
                (value.value, value.style, value.tag) for value in values
            )
    return texts


def carried_start_sites(
    content: str, predecessor: str | None
) -> frozenset[tuple[int, str]]:
    """The ``(rule index, field)`` sites whose start a reviewed repair carries.

    A site is carried only when the signed ``predecessor`` writes a start at
    the same rule and the same version, under the same start key, as the same
    YAML scalar: the same text, style and tag (so the engine reads the same
    date). The rule is the same only at the same index with the same label.
    A start that changes, moves to another rule or version, or is new is not
    carried. No predecessor, a file that cannot be read, or a file where two
    rules have the same label (:func:`_start_scalar_texts`) carries nothing.
    """

    if predecessor is None:
        return frozenset()
    before = _start_scalar_texts(predecessor)
    after = _start_scalar_texts(content)
    if before is None or after is None:
        return frozenset()
    return frozenset(
        (index, field)
        for (index, label, field), scalars in after.items()
        if before.get((index, label, field)) == scalars
    )


@lru_cache(maxsize=1)
def doubtful_start_modules() -> frozenset[str]:
    """Landed modules known to have a start without support.

    ``data/doubtful_starts.json``: modules found in reviews, such as Arizona
    pages whose modules start on the date of the page capture. A replacement
    never carries a start of these modules. The list is not complete: a module
    that is not on it was not shown to have a good start. So the dates that
    encodes wrote by default do not depend on it (:data:`SCAFFOLD_START`,
    :data:`DEFAULT_STARTS`). A file that cannot be read raises: nothing is
    carried without the list.
    """

    payload = json.loads(
        resources.files("axiom_encode")
        .joinpath("data/doubtful_starts.json")
        .read_text(encoding="utf-8")
    )
    if payload.get("schema") != "axiom-encode/doubtful-starts/v1":
        raise ValueError("unknown schema of the list of doubtful starts")
    return frozenset(payload["modules"])


def _named_starts(content: str) -> dict[tuple[str, str], str] | None:
    """``(rule name, field) -> start date`` of the named rules of a module.

    Only starts written once, as one scalar, that are a readable date.
    ``None`` when the content cannot be read or two rules share a label
    (:func:`_start_scalar_texts`): a name then does not name one rule.
    """

    sites = _start_scalar_texts(content)
    if sites is None:
        return None
    try:
        stated = list(_stated_starts(_engine_start_payload(content)))
    except (ValueError, yaml.YAMLError):
        return None
    return {
        (item.rule_name, item.field): item.start.isoformat()
        for item in stated
        if item.rule_name
        and isinstance(item.start, date)
        and (item.rule_index, item.rule_name, item.field) in sites
    }


def rules_named(content: str, name: str) -> list[Mapping[str, Any]]:
    """The rules of a module with this name, compared without outer spaces."""

    payload = yaml.safe_load(content)
    rules = payload.get("rules") if isinstance(payload, Mapping) else None
    return [
        rule for rule in _mappings(rules) if str(rule.get("name") or "").strip() == name
    ]


def _dated_proof_text(content: str, rule_name: str) -> bool:
    """Whether an ``effective_period`` proof text of the rule prints a date.

    Every such text counts, whatever unit it cites: the author of a module
    chooses the citation, so a dated text must not leave the barrier because
    it cites the stored parent, a note or nothing.
    """

    return any(
        carry_date_spans(text)
        for rule in rules_named(content, rule_name)
        for text in start_date_proof_texts(rule)
    )


def _has_reviewed_reading(
    requested: str,
    text: str,
    rule_name: str,
    places: Sequence[tuple[int, int]],
) -> bool:
    """Whether a reviewed record says of every place that it starts nothing.

    The record is for this rule and this exact text of the requested unit
    (:mod:`reviewed_date_readings`). Its dates must be exactly the places.
    """

    record = reviewed_date_readings.lookup(requested, text, rule_name)
    return record is not None and reviewed_date_readings.recorded_dates(record) == {
        (start, text[start:end]) for start, end in places
    }


def _lacks_in_force_statement(
    evidence: StartDateEvidence, source_text: str, rule_name: str, start: date
) -> bool:
    """Whether this start needs a statement that nobody made.

    True for a date of :data:`IN_FORCE_STATEMENT_STARTS` outside
    :data:`IN_FORCE_DECIDED_MODULES`, when no reviewed record of this rule and
    this exact text states that the rule was in force on it. The record must
    also name exactly the dates that the text prints.
    """

    replaced = evidence.replaced_module
    if start not in IN_FORCE_STATEMENT_STARTS or (
        replaced is not None and replaced.path in IN_FORCE_DECIDED_MODULES
    ):
        return False
    text = scanned_source_text(source_text)
    requested = (evidence.unit_citation_paths or ("",))[0]
    record = reviewed_date_readings.lookup(requested, text, rule_name)
    return not (
        reviewed_date_readings.states_in_force(record, start)
        and reviewed_date_readings.recorded_dates(record)
        == {(a, text[a:b]) for a, b in carry_date_spans(text)}
    )


def _starts_of(content: str, rule_name: str | None = None) -> set[date]:
    """The readable starts of a module, or of its rule with this name."""

    return {
        stated.start
        for stated in _stated_starts(_engine_start_payload(content))
        if isinstance(stated.start, date) and rule_name in (None, stated.rule_name)
    }


def _dropped_period(replaced: str, new: str, rule_name: str) -> str | None:
    """What the new module drops of the rule's old periods; ``None`` for nothing.

    Without an old start or an old end, the content of one version would cover
    the period of another, or a time after the old rule ended. A start that is
    no readable date counts too, as its text. A new end counts as a dropped
    period as well: the engine takes the latest start among the versions that
    apply, so an open earlier version applies again when a later one ends. An
    end that is no readable date cannot be compared, so it counts too.
    """

    def periods(content: str) -> list[_StatedStart]:
        return [
            stated
            for stated in _stated_starts(_engine_start_payload(content))
            if stated.rule_name == rule_name
        ]

    old, now = periods(replaced), periods(new)
    starts = {stated.start for stated in now}
    for stated in sorted(old, key=lambda item: str(item.start)):
        if stated.start not in starts:
            return (
                f"has another start of `{rule_name}` (`{stated.start}`) that the "
                "new module does not write"
            )
    for stated in (*old, *now):
        if isinstance(stated.end, str):
            return (
                f"or the new one has a version of `{rule_name}` whose end is no "
                f"readable date (`{stated.end}`)"
            )
    for stated in old:
        if (stated.start, stated.end) not in {(item.start, item.end) for item in now}:
            return (
                f"has the end `{stated.end}` for the version of `{rule_name}` from "
                f"`{stated.start}`, and the new module has another end"
            )
    return None


def replacement_carry_refusal(
    evidence: StartDateEvidence,
    *,
    source_text: str,
    raw_content: str,
    rule_name: str,
    field: str,
    start: date | str,
) -> str | None:
    """Why a replacement may not carry this start; ``None`` when it may.

    Owner decision of 24 December 2026, for one case only. The start of the
    replaced module stays when (1) it is a real date, not the scaffold,
    (2) the source states no date: the snapshot has no barrier
    (:meth:`StartDateEvidence.snapshot_barriers`, which also counts what was
    not read), no amendment document dates the unit, and no start-date proof
    text of the rule prints a date, and (3) the replaced module writes the
    same date for the one rule with the same name, at the same version and
    start key. A changed name, a moved date and a repeated name carry nothing,
    and no start of a rule is carried when the new module drops another start or
    an end date of that rule (:func:`_dropped_period`): today's content would
    cover the dropped version, or a time after the old rule ended.
    Neither does a default date of earlier encodes (:data:`DEFAULT_STARTS`), in
    any module, nor the capture date of the release
    (:attr:`StartDateEvidence.snapshot_dates`; a silent source gives it the
    snapshot basis), nor a module on the list of known unsupported starts
    (:func:`doubtful_start_modules`), nor a manual unit: a later ``validate
    --require-complete-source-unit`` has no attestation and no replaced module,
    and it refuses such a start in a manual unit that prints no date
    (:data:`CHECK_START_UNSUPPORTED`). A replacement then needs a basis.

    A date of :data:`IN_FORCE_STATEMENT_STARTS` also needs a reviewed record that
    states that the rule was in force on it, except in the modules of
    :data:`IN_FORCE_DECIDED_MODULES`.

    One barrier of (2) can be lifted, by a second decision of the same day:
    a date that the unit text prints, when a reviewed record says of every
    printed date that it is no start of this rule
    (:func:`_has_reviewed_reading`). A date in the heading, the metadata,
    an amendment document or a proof text stays a barrier. A record lifts
    nothing when a printed date agrees with a start of the rule itself, in
    either module (:func:`_agrees_with_start`). One case is left out: a day
    of each year ("adjusted each October 1", :func:`_is_yearly_day`), when the
    record also states that the rule was in force on that start.

    The unit text and the proof texts are read with the wide reader
    (:func:`carry_date_spans`).

    The text above the unit must be read, and it must print no start after the
    carried one: "Beginning October 1, 2020, the following apply:" starts each
    paragraph below it. No record lifts this.
    """

    replaced = evidence.replaced_module
    if replaced is None:
        return "no replaced module was given"
    if replaced.carried_names is not None and rule_name not in replaced.carried_names:
        return f"the replaced section does not place `{rule_name}` in this unit"
    if not isinstance(start, date):
        return "it is not a readable date"
    if start == SCAFFOLD_START:
        return "the `0001-01-01` scaffold is no date"
    if start in DEFAULT_STARTS:
        return f"earlier encodes wrote `{start}` by default"
    if start in evidence.snapshot_dates:
        return (
            f"`{start}` is a capture date of the source; only the snapshot basis "
            "supports it, and the source must then state no date"
        )
    if not evidence.unit_citation_paths:
        return "the requested corpus path of the unit is not known"
    requested = evidence.unit_citation_paths[0]
    if is_manual_citation(requested):
        return (
            "the unit is a manual unit, where a later complete-source check "
            "of the landed module refuses a start without support"
        )
    if replaced.path in doubtful_start_modules():
        return "the replaced module is on the list of doubtful starts"
    title = evidence.title_refusal(start)
    if title is not None:
        return title
    if evidence.texts_above is None:
        return "the text above the unit was not read"
    later = _start_phrases_after_in(evidence.texts_above, start, month_as_day=1)
    if later:
        return (
            f"the text above the unit prints a start after `{start}` ("
            + ", ".join(f"`{phrase}`" for phrase in later[:3])
            + ")"
        )
    barriers = list(evidence.snapshot_barriers(source_text))
    text = scanned_source_text(source_text)
    places = carry_date_spans(text)
    if places or TEXT_PRINTS_A_DATE in barriers:
        barriers = [item for item in barriers if item != TEXT_PRINTS_A_DATE]
        if not _has_reviewed_reading(requested, text, rule_name, places):
            barriers.append(
                f"{TEXT_PRINTS_A_DATE} or words that date a start ("
                + ", ".join(f"`{text[a:b]}`" for a, b in places[:3])
                + "), and no reviewed date reading of this "
                "rule covers every printed date"
            )
    if evidence.amendment_context:
        barriers.append("the unit has amendment or commencement documents")
    try:
        dated_proof = any(
            _dated_proof_text(content, rule_name)
            for content in (raw_content, replaced.content)
        )
    except (ValueError, yaml.YAMLError):
        return "the replaced or the new module cannot be read"
    if dated_proof:
        barriers.append(f"an `{START_DATE_PROOF_KIND}` proof text prints a date")
    if barriers:
        return "the source is not silent on dates (" + "; ".join(barriers) + ")"
    if _lacks_in_force_statement(evidence, source_text, rule_name, start):
        return (
            f"earlier encodes also wrote `{start}` by default, and no reviewed "
            f"record states that `{rule_name}` was in force on it"
        )
    before = _named_starts(replaced.content)
    after = _named_starts(raw_content)
    if before is None or after is None:
        return (
            "the replaced or the new module cannot be read, or two of its rules "
            "share a name"
        )
    if after.get((rule_name, field)) != start.isoformat():
        return "the rule has no name, or does not write this start once"
    if rule_name not in {name for name, _field in before}:
        return f"the replaced module has no rule `{rule_name}` with a start"
    if before.get((rule_name, field)) != start.isoformat():
        return (
            f"the replaced module does not write this date for `{rule_name}` "
            f"at `{field}`"
        )
    starts = _starts_of(replaced.content, rule_name) | _starts_of(
        raw_content, rule_name
    )
    record = reviewed_date_readings.lookup(requested, text, rule_name)
    for place in places:
        yearly = _is_yearly_day(text, place)
        for stated in sorted(starts):
            if yearly and reviewed_date_readings.states_in_force(record, stated):
                continue
            if _agrees_with_start(text, place, stated):
                return (
                    f"the reviewed date reading says that `{text[slice(*place)]}` is "
                    f"no start of `{rule_name}`, but the rule has the start `{stated}`"
                )
    dropped = _dropped_period(replaced.content, raw_content, rule_name)
    if dropped is not None:
        return (
            f"the replaced module {dropped}, so this start would give one "
            "version's content to a period that is not its own"
        )
    return None


def offered_carried_starts(
    evidence: StartDateEvidence, source_text: str
) -> tuple[tuple[str, str, date, date | None], ...]:
    """The starts of the replaced module that a replacement may write again.

    ``(rule name, field, start, end)`` per start, in the module's order, for each
    rule whose every start :func:`replacement_carry_refusal` admits in a new
    module equal to the replaced one. A rule with one refused start is offered
    nothing: a start is carried only beside every other start and end of its
    rule. The
    fields must be ``versions[0].effective_from`` and so on without a gap, the
    form that the prompt asks for. The new module is checked again with its own
    bytes. Empty without a replaced module, and for a module that cannot be
    read.
    """

    replaced = evidence.replaced_module
    if replaced is None:
        return ()
    try:
        stated = tuple(_stated_starts(_engine_start_payload(replaced.content)))
    except (ValueError, yaml.YAMLError):
        return ()
    by_rule: dict[int, list[_StatedStart]] = {}
    for item in stated:
        by_rule.setdefault(item.rule_index, []).append(item)
    return tuple(
        (item.rule_name, item.field, item.start, item.end)
        for items in by_rule.values()
        if all(
            item.field == f"versions[{index}].effective_from"
            and isinstance(item.start, date)
            and (item.end is None or isinstance(item.end, date))
            and replacement_carry_refusal(
                evidence,
                source_text=source_text,
                raw_content=replaced.content,
                rule_name=item.rule_name,
                field=item.field,
                start=item.start,
            )
            is None
            for index, item in enumerate(items)
        )
        for item in items
        if isinstance(item.start, date) and not isinstance(item.end, str)
    )


def replacement_start_bar(
    evidence: StartDateEvidence, source_text: str, rule_name: str, start: str
) -> str | None:
    """Why a replacement never writes this start without a basis of its own.

    ``None`` for a new module and for a repair, and for every other start. The
    scaffold, a default date of earlier encodes, a start that a module on the
    list of known unsupported starts already had, and a date that needs a
    statement that nobody made (:func:`_lacks_in_force_statement`) came from
    the replaced module. An amendment document that states the same date does
    not change that.
    """

    replaced = evidence.replaced_module
    if replaced is None or not _ISO_DATE.fullmatch(start):
        return None
    try:
        value = date.fromisoformat(start)
    except ValueError:
        return None
    if value == SCAFFOLD_START:
        return "the `0001-01-01` scaffold is no date"
    if value in NEVER_CARRIED_STARTS:
        return f"earlier encodes wrote `{start}` by default"
    if replaced.path in doubtful_start_modules() and value in _starts_of(
        replaced.content
    ):
        return (
            f"the replaced module already had `{start}`, and it is on the list of "
            "doubtful starts"
        )
    if _lacks_in_force_statement(evidence, source_text, rule_name, value):
        return (
            f"earlier encodes also wrote `{start}` by default, and no reviewed "
            f"record states that `{rule_name}` was in force on it"
        )
    return None


def unsupported_replacement_starts(
    records: Sequence[StartBasisRecord],
    evidence: StartDateEvidence,
    source_text: str,
) -> list[StartBasisRecord]:
    """The starts that a replacement never writes, also with amendment documents.

    In such a unit a bound document can support a start that has no basis of its
    own (:func:`amendment_start_supported`). It never supports the starts of
    :func:`replacement_start_bar`. Empty for a new module and for a repair.
    """

    return [
        record
        for record in records
        if record.basis is None
        and replacement_start_bar(
            evidence, source_text, record.rule, record.effective_from
        )
        is not None
    ]


def _engine_start_payload(content: str) -> Mapping[str, Any]:
    payload = yaml.load(content, Loader=_EngineStartLoader)
    if not isinstance(payload, Mapping):
        raise ValueError("RuleSpec start-date input is not a mapping")
    return payload


def _import_symbols(imports: object) -> set[str]:
    """The ``#symbol`` names of an ``imports`` list."""

    return {
        item.rsplit("#", 1)[1].strip()
        for item in (imports if isinstance(imports, list) else ())
        if isinstance(item, str) and "#" in item
    }


def imported_export_starts(
    payload: Mapping[str, Any],
    imported_symbol_contents: Sequence[tuple[str, str]],
) -> frozenset[date]:
    """Version starts of the exports the module verifiably imports.

    An import can only add supported dates; it never takes a module out of
    the check. An ``imports`` item contributes the version starts of its
    export when it is a ``path#symbol`` string and a supplied provider of that
    symbol declares exactly one rule of that name. Every other item
    contributes nothing: a file-level import without ``#symbol``, a provider
    that was not supplied or cannot be read, a provider with no rule or with
    several rules of that name, and an item that is not a string.

    A module cannot support its own start through an import. An item whose
    symbol the module itself declares (a self-import) contributes nothing, and
    so does a provider that imports a symbol this module declares (a circular
    pair). The engine refuses both as an import cycle; this check does not
    rely on that.
    """

    imports = payload.get("imports")
    own_names = {
        rule.get("name")
        for rule in _mappings(payload.get("rules"))
        if isinstance(rule.get("name"), str)
    }
    providers: dict[str, list[str]] = {}
    for symbol, content in imported_symbol_contents:
        providers.setdefault(symbol, []).append(content)
    starts: set[date] = set()
    for item in imports if isinstance(imports, list) else ():
        if not isinstance(item, str) or "#" not in item:
            continue
        symbol = item.rsplit("#", 1)[1].strip()
        if not _SYMBOL.fullmatch(symbol) or symbol in own_names:
            continue
        for content in providers.get(symbol, ()):
            try:
                provider = _engine_start_payload(content)
            except (yaml.YAMLError, TypeError, ValueError):
                continue
            if not isinstance(provider, Mapping):
                continue
            if _import_symbols(provider.get("imports")) & own_names:
                continue
            exports = [
                rule
                for rule in _mappings(provider.get("rules"))
                if rule.get("name") == symbol
            ]
            if len(exports) != 1:
                continue
            starts.update(
                start
                for _name, _field, start in _version_starts({"rules": exports})
                if isinstance(start, date)
            )
    return frozenset(starts)


def _permitted_dates_text(evidence: StartDateEvidence) -> str:
    parts = [
        "a date printed in the unit text",
        "a date printed in the evidence text of a proof atom of the same rule "
        f"with `kind: {START_DATE_PROOF_KIND}` (a date quoted by any other "
        "proof atom is not support)",
    ]
    heading_start = heading_effective_date(evidence.publisher_heading)
    if heading_start is not None:
        parts.append(
            f"the start date `{heading_start}` that the unit's recorded "
            f"publisher heading `{evidence.publisher_heading}` states"
        )
    if evidence.expression_date is not None:
        parts.append(f"the corpus `expression_date` `{evidence.expression_date}`")
    if evidence.source_as_of is not None:
        parts.append(f"the corpus `source_as_of` `{evidence.source_as_of}`")
        if not evidence.floor_barred_by_heading:
            parts.append(
                f"the evidence floor `{evidence.evidence_floor}` (first day of "
                "the first full calendar month on or after `source_as_of`; a "
                "proposed calendar convention, not a claimed legal "
                "commencement date)"
            )
    parts.append(f"the `{SCAFFOLD_START.isoformat()}` scaffold")
    return "; ".join(parts)


def date_silent_start_issues(
    payload: Mapping[str, Any],
    source_text: str,
    *,
    corpus_citation_path: str,
    evidence: StartDateEvidence,
    imported_symbol_contents: Sequence[tuple[str, str]] = (),
    raw_content: str | None = None,
) -> list[ValidationIssue]:
    """Refuse an unsupported start date of a date-silent manual unit.

    Out of scope (no issue): a unit that is not a corpus ``manual`` document,
    prints any date, or has amendment context. In scope, one issue per distinct
    refused date. When ``source_as_of`` is missing or unreadable there is no
    snapshot date and no evidence floor, so only the scaffold, a readable
    ``expression_date`` or a printed date pass: missing metadata never counts
    as support. A printed date is support for the rule that proves it only:
    the date must stand in the start-date proof evidence of that rule
    (:func:`start_date_proof_texts`).

    A new candidate (``evidence.basis_rule``) is checked by
    :func:`start_basis_issues` instead, in every document class.
    """

    if evidence.basis_rule:
        return start_basis_issues(
            payload,
            source_text,
            corpus_citation_path=corpus_citation_path,
            evidence=evidence,
            raw_content=raw_content,
        )
    if (
        not is_manual_citation(corpus_citation_path)
        or evidence.amendment_context
        or _legacy_text_prints_any_date(source_text)
    ):
        return []
    # The analyzer's ordinary mapping may already contain PyYAML-expanded
    # merges. Select starts from raw fields; keep its authenticated proof
    # excerpts as the existing evidence channel.
    start_payload = (
        _engine_start_payload(raw_content) if raw_content is not None else payload
    )
    supported = evidence.supported_corpus_dates | imported_export_starts(
        start_payload, imported_symbol_contents
    )
    # Proof atoms come from the analyzer's mapping, which proof validation
    # authenticates; the rule list has the same order in both readings.
    proof_rules = payload.get("rules")
    proof_rules = proof_rules if isinstance(proof_rules, list) else []
    refused: dict[str, list[_StatedStart]] = {}
    for stated in _stated_starts(start_payload):
        start = stated.start
        if isinstance(start, date):
            if start in supported:
                continue
            if (
                evidence.publisher_heading is not None
                and heading_effective_date(evidence.publisher_heading) == start
            ):
                continue
            proof_rule = (
                proof_rules[stated.rule_index]
                if stated.rule_index < len(proof_rules)
                else None
            )
            if isinstance(proof_rule, Mapping) and any(
                text_prints_date(text, start)
                for text in start_date_proof_texts(proof_rule)
            ):
                continue
            start = start.isoformat()
        # A start that is not a readable date cannot be shown to be supported.
        refused.setdefault(start, []).append(stated)
    issues: list[ValidationIssue] = []
    permitted = _permitted_dates_text(evidence)
    no_proof = f"no `{START_DATE_PROOF_KIND}` proof atom of the same rule prints it"
    for start, sites in sorted(refused.items()):
        first = sites[0]
        # A rule without a name is named by its position (`rules[2]`).
        named = ", ".join(f"`{site.rule_label}`" for site in sites[:5])
        more = f" and {len(sites) - 5} more" if len(sites) > 5 else ""
        if evidence.floor_barred_by_heading and start == str(evidence.evidence_floor):
            reason = (
                "the unit's recorded publisher heading "
                f"`{evidence.publisher_heading}` dates the unit's text (a "
                "month with a year, a full date, a year after a temporal "
                "label, or another stated start), so the evidence floor "
                f"`{evidence.evidence_floor}` is "
                "not support; it is not "
                f"the corpus `source_as_of` `{evidence.source_as_of}` or the "
                f"corpus `expression_date`, and {no_proof}"
            )
        elif evidence.floor_barred_by_heading:
            reason = (
                f"it is not the corpus `source_as_of` `{evidence.source_as_of}` "
                f"or the corpus `expression_date`, and {no_proof}"
            )
        elif evidence.source_as_of is not None:
            reason = (
                "it is not the evidence floor "
                f"`{evidence.evidence_floor}`, the corpus `source_as_of` "
                f"`{evidence.source_as_of}` or the corpus `expression_date`, "
                f"and {no_proof}"
            )
        else:
            reason = (
                "the corpus `source_as_of` is unavailable ("
                + "; ".join(evidence.problems or ("source_as_of is missing",))
                + "), so there is no snapshot date and no evidence floor to "
                f"equal, it is not the corpus `expression_date`, and {no_proof}"
            )
        issues.append(
            ValidationIssue(
                "[complete-source-unit:effective-date] "
                f"`{_START_FIELD}` is `{start}` in {len(sites)} "
                f"version(s) (rules {named}{more}), but the source unit prints "
                f"no date and nothing in its own evidence supports that start: "
                f"{reason}. A date copied from a neighbouring module is not "
                f"support. Permitted start dates: {permitted}.",
                check=CHECK_START_UNSUPPORTED,
                subject=IssueSubject(
                    citation=corpus_citation_path or None,
                    rule=first.rule_name or None,
                    field=first.field,
                ),
                expected=permitted,
                found=start,
            )
        )
    return issues


# --------------------------------------------------------------------------
# The start basis of a new candidate (#2212, strict option A)
# --------------------------------------------------------------------------


def _attested_unit_resolution(
    corpus_citation_path: str,
    release: object,
    attestation: object,
) -> Any | None:
    """The unit's request resolved again in the bound release, or ``None``.

    The result must land on the attested resolved path and on the attested
    row (same ``record_id`` and provision file digest), and a composed text
    must come from the attested component rows.
    """

    from axiom_encode.corpus_resolver import resolve_local_corpus_source

    resolved_path = _attested_resolved_path(corpus_citation_path, release, attestation)
    if resolved_path is None:
        return None
    try:
        resolved = resolve_local_corpus_source(corpus_citation_path, release)
    except Exception:  # noqa: BLE001 - an unread row is never a pass
        return None
    record = resolved.selected_record
    if record is None or not _is_attested_row(record.row, attestation, resolved_path):
        return None
    components = [asdict(row) for row in resolved.component_rows]
    if components != (attestation.get("component_rows") or []):
        return None
    return resolved


def _attested_unit_record(
    corpus_citation_path: str,
    release: object,
    attestation: object,
) -> Any | None:
    """The attested corpus record of the unit, or ``None``."""

    resolved = _attested_unit_resolution(corpus_citation_path, release, attestation)
    return None if resolved is None else resolved.selected_record


def _attested_component_records(resolved: Any, release: object) -> list[Any] | None:
    """The rows a composed unit text was built from, or ``None`` if one is unread.

    Each component row is found in the bound release by its full row
    identity (path, record id, provision file and its digest). A unit that
    is not composed has none.
    """

    from axiom_encode.corpus_resolver import iter_active_local_corpus_rows

    wanted = tuple(resolved.component_rows)
    if not wanted:
        return []
    found: dict[Any, Any] = {}
    for scope in sorted({(row.jurisdiction, row.document_class) for row in wanted}):
        try:
            for record in iter_active_local_corpus_rows(
                release,
                jurisdiction=scope[0],
                document_class=scope[1],
                include_bodyless=True,
            ):
                if record.row in wanted:
                    found.setdefault(record.row, record)
        except Exception:  # noqa: BLE001 - an unread row is never a pass
            return None
    if any(row not in found for row in wanted):
        return None
    return [found[row] for row in wanted]


COMPONENT_EXPRESSION_DATE_FIELD = "component_rows.expression_date"
COMPONENT_SOURCE_AS_OF_FIELD = "component_rows.source_as_of"


def _merged_metadata_start_dates(
    unit_record: Any, components: Sequence[Any], *, source_as_of: date | None
) -> MetadataStartDates:
    """What the unit's row and its component rows state, together.

    The metadata of every row is read (:func:`metadata_start_dates`). The
    dates of a component row are read as the unit's own row dates are: a
    component ``expression_date`` that differs from the row's
    ``source_as_of`` dates that row's text apart from the snapshot, so it is
    a stated date (:data:`COMPONENT_EXPRESSION_DATE_FIELD`), and a basis only
    when the row says that it states a start
    (:func:`_unexplained_component_dates`). An ``expression_date`` of the kind
    :data:`EXPRESSION_REVISION_KIND` is also the revision date of its row. A component
    ``source_as_of`` that differs from the unit's, or a component date that
    is not one ``YYYY-MM-DD`` date, states something about the text's date
    that is not one date of this unit (:data:`COMPONENT_SOURCE_AS_OF_FIELD`
    and :data:`COMPONENT_EXPRESSION_DATE_FIELD` as unreadable fields). Each
    bars the snapshot.
    """

    dates: list[tuple[str, date]] = []
    unreadable: list[str] = []
    refused_revisions: list[date] = []
    yearly_edition = False

    def add_unreadable(name: str) -> None:
        if name not in unreadable:
            unreadable.append(name)

    for record in (unit_record, *components):
        read = metadata_start_dates(
            dict(record.metadata),
            source_as_of=source_as_of,
            source_url=record.source_url,
            citation_path=record.row.citation_path,
            row_heading=record.heading,
        )
        yearly_edition = yearly_edition or read.yearly_edition
        found = list(read.dates)
        revision = _row_revision_date(record, (unit_record, *components))
        if revision is not None and not _names_a_revision_date(record.metadata):
            found.append((REVISION_DATE_FIELD, revision))
        dates.extend(item for item in found if item not in dates)
        for name in read.unreadable_fields:
            add_unreadable(name)
        refused_revisions.extend(read.refused_revisions)
    for record in components:
        row = record.row
        row_as_of = _strict_iso_date(row.source_as_of)
        expression = _strict_iso_date(row.expression_date)
        if row_as_of is None or source_as_of is None or row_as_of != source_as_of:
            add_unreadable(COMPONENT_SOURCE_AS_OF_FIELD)
        if expression is None:
            add_unreadable(COMPONENT_EXPRESSION_DATE_FIELD)
        elif row_as_of is not None and expression != row_as_of:
            item = (COMPONENT_EXPRESSION_DATE_FIELD, expression)
            if item not in dates:
                dates.append(item)
    return MetadataStartDates(
        tuple(dates),
        tuple(unreadable),
        yearly_edition,
        refused_revisions=tuple(dict.fromkeys(refused_revisions)),
    )


def _unexplained_component_dates(components: Sequence[Any]) -> frozenset[date]:
    """The ``expression_date`` values that a component row does not explain.

    One component row without an explanation is enough: the day is then no basis
    through another component row. The row of the unit itself is read apart.
    """

    return frozenset(
        value
        for record in components
        if (value := _strict_iso_date(record.row.expression_date)) is not None
        and value != _strict_iso_date(record.row.source_as_of)
        and not _expression_states_a_start(record.metadata, value)
    )


def _server_dates(records: Sequence[Any]) -> frozenset[date]:
    """The ``expression_date`` values that a server date of the same row repeats.

    A server date is a value of a top-level :data:`SERVER_DATE_FIELDS` that
    begins with an ISO date. A row where only one of the two dates is known, or
    where they differ, gives none, and neither does an ``expression_date`` that is
    the capture day: that is the snapshot. In a composed unit the day of one row
    counts for the unit.
    """

    found = set()
    for record in records:
        expression = _strict_iso_date(record.row.expression_date)
        days = {
            _strict_iso_date(str((record.metadata or {}).get(name) or "")[:10])
            for name in SERVER_DATE_FIELDS
        }
        if (
            expression is not None
            and expression in days
            and expression != _strict_iso_date(record.row.source_as_of)
        ):
            found.add(expression)
    return frozenset(found)


def _prints_start(
    text: str,
    value: date,
    *,
    prefixes: tuple[str, ...],
    manual: bool,
    explained: bool = False,
    forms: bool = False,
) -> bool:
    """Whether a unit text prints ``value`` as a day that can be a start.

    Not as the number of a manual section or the date of a register issue, and in
    a manual not only with words that deny a start (:func:`_words_deny_start`). In no
    text only as the last day of something or, with ``explained`` false, as a date
    behind a title that nothing explains (:func:`_prints_no_start`). ``explained``: a
    corpus field says what the day is, and the text only has to print it. With
    ``forms`` (a manual, policy or guidance unit, :func:`needs_printed_start_form`)
    one place must also stand in a start form and be no last day
    (:func:`_in_start_form`). The forms only narrow: the places and every other
    test read the stored text as on main, so no day is printed here that main
    refuses. The form test folds its window with NFKC only to refuse more.
    """

    text = without_register_citation_dates(without_manual_numbers(text, prefixes))
    places = list(_printed_date_starts(text, value))
    return (
        bool(places)
        and not (manual and _words_deny_start(text, places))
        and not (_prints_last_days_only if explained else _prints_no_start)(text, value)
        and (
            not forms
            or any(
                _in_start_form(text, place) and not _is_last_day(text, place, value)
                for place in places
            )
        )
    )


def _unprinted_revision_dates(
    unit_text: str, records: Sequence[Any], release: object
) -> frozenset[date]:
    """The :data:`REVISION_DATE_FIELD` dates of the rows that nothing prints.

    A date is proved when the unit's own text prints the day
    (:func:`_prints_start`), or when each row that states it also records the
    printed line of its section, with the day, and the row that prints it
    (:data:`SECTION_DATE_TEXT_FIELD`, :data:`SECTION_DATE_CITATION_FIELD`); that
    row of the release must hold the line. That it belongs to the same section is
    the statement of the corpus; it is not checked here.
    """

    unproved: list[tuple[date, tuple[str, str, str, str] | None]] = []
    for record in records:
        metadata = record.metadata or {}
        value = _row_revision_date(record, records)
        reader = {
            "prefixes": manual_prefixes(metadata),
            "manual": is_manual_citation(record.row.citation_path),
            "explained": True,
        }
        if value is None or _prints_start(unit_text, value, **reader):
            continue
        line = metadata.get(SECTION_DATE_TEXT_FIELD)
        path = metadata.get(SECTION_DATE_CITATION_FIELD)
        cited = (
            isinstance(line, str)
            and isinstance(path, str)
            and _prints_start(line, value, **reader)
        )
        scope = (record.row.jurisdiction, record.row.document_class)
        unproved.append((value, (*scope, path, line) if cited else None))
    held = _held_lines({cited for _value, cited in unproved if cited}, release)
    return frozenset(value for value, cited in unproved if cited not in held)


def _held_lines(
    cited: set[tuple[str, str, str, str]], release: object
) -> set[tuple[str, str, str, str]]:
    """Those of the (jurisdiction, class, path, line) whose row holds the line."""

    from axiom_encode.corpus_resolver import iter_active_local_corpus_rows

    held = set()
    for jurisdiction, document_class in sorted({item[:2] for item in cited}):
        try:
            for row in iter_active_local_corpus_rows(
                release, jurisdiction=jurisdiction, document_class=document_class
            ):
                held |= {
                    item
                    for item in cited
                    if item[:3] == (jurisdiction, document_class, row.row.citation_path)
                    and _inside(item[3], row.body)
                }
        except Exception:  # noqa: BLE001 - an unread row is never a pass
            return set()
    return held


_GUIDANCE_DAY = (
    r"(?:January|February|March|April|May|June|July|August|September|October"
    r"|November|December) [0-9]{1,2}, [0-9]{4}"
)
_GUIDANCE_CITATION = r"[0-9]{1,3} FR [0-9]{1,6}"
#: The one form of a section footnote that dates nothing: it points to a named
#: guidance document, and its only date is the day that document was published.
#: No other wording is read; a new one needs a reviewed change here.
_GUIDANCE_FOOTNOTE = re.compile(
    r"\[(?P<number>[1-9][0-9]?)\] For guidance, see "
    r"(?:Exhibit [A-Z] to Attachment [1-9] of )?the DOJ Interim Guidance published "
    rf"(?:{_GUIDANCE_DAY} \({_GUIDANCE_CITATION}\)"
    rf"|at {_GUIDANCE_CITATION} on {_GUIDANCE_DAY})\."
)


def _guidance_footnote_count(piece: str, section_body: str) -> int:
    """How many guidance footnotes ``piece`` is, or 0 when it is anything else.

    eCFR prints a section's footnotes behind its last paragraph, so they stand
    in the section's own text although each belongs to the place that prints
    its number. The piece must end the section, stand there only, hold one footnote per block,
    numbered from 1 without a gap, each in the form of
    :data:`_GUIDANCE_FOOTNOTE`, and the section must print every number before
    them. Any other block or word keeps the whole piece as text of the section.
    """

    body = section_body.rstrip()
    if not body.endswith(piece) or body.count(piece) != 1:
        return 0
    notes = [
        _GUIDANCE_FOOTNOTE.fullmatch(block.strip())
        for block in re.split(r"\n[ \t]*\n", piece)
    ]
    if any(
        note is None or int(note["number"]) != number
        for number, note in enumerate(notes, 1)
    ):
        return 0
    before = body[: -len(piece)]
    if not all(f"[{number}]" in before for number in range(1, len(notes) + 1)):
        return 0
    return len(notes)


def _can_cite_a_footnote(text: str, count: int) -> bool:
    """Whether ``text`` prints a number that can be that of a footnote 1 to ``count``.

    eCFR prints the same reference as ``[1]`` in one paragraph and as a bare
    ``1`` in the next one, so every place counts where such a number stands
    that is no part of a longer number and no paragraph marker ``(1)``. So does
    the word "footnote".
    """

    text = unicodedata.normalize("NFKC", text)
    return "footnote" in text.lower() or any(
        re.search(rf"(?<![0-9])(?<![0-9]\.)(?!(?<=\(){n}\)){n}(?![0-9])", text)
        for n in range(1, count + 1)
    )


def _text_above_is_dateless(corpus_citation_path: str, release: object) -> bool:
    """Whether the text above a unit is proven, whole, and prints no date.

    A dated lead-in ("Beginning October 1, 2026, the following apply:") stands
    in an ancestor row and dates the paragraphs under it, although their own
    text and the lead-in stood unchanged for longer. The ancestors' headings
    and own text are read (:mod:`axiom_encode.harness.surrounding_context`).
    Text that cannot be separated from its paragraphs, as for a unit that is a
    slice of a stored row, is not proven. Every ancestor from the section down
    must be a stored row with text: ``ancestor_texts`` reports only the text
    that it reads, not a row that is missing.

    The guidance footnotes at the end of the section
    (:func:`_guidance_footnote_count`) count only for a unit whose text or
    heading, or the text above it, can cite one of them
    (:func:`_can_cite_a_footnote`): their text is not part of what the
    corpus compared for the unit.
    """

    from axiom_encode.corpus_resolver import (
        iter_active_local_corpus_rows,
        parent_citation_paths,
    )
    from axiom_encode.harness.surrounding_context import (
        _ancestor_paths,
        ancestor_texts,
    )

    parents = parent_citation_paths(corpus_citation_path)
    if not parents:
        return True
    jurisdiction, document_class = corpus_citation_path.split("/")[:2]
    try:
        rows = {
            row.row.citation_path: row
            for row in iter_active_local_corpus_rows(
                release,
                jurisdiction=jurisdiction,
                document_class=document_class,
                include_bodyless=True,
            )
            if (row.row.citation_path + "/").startswith(parents[-1] + "/")
        }
        # `us/regulation/<title>/<part>/<section>` has five parts.
        if not all(
            path in rows and rows[path].body for path in parents if path.count("/") >= 4
        ):
            return False
        above = ancestor_texts(corpus_citation_path, rows)
        unit = rows.get(corpus_citation_path)
        if unit is None:
            return False
    except Exception:  # noqa: BLE001 - an unread row is never a pass
        return False
    # Also the heading of an ancestor that only its printed number states.
    texts = [
        rows[path].heading or ""
        for path in _ancestor_paths(corpus_citation_path, rows)
        if path in rows
    ]
    notes, count = "", 0
    for item in above.ancestors:
        pieces = list(item.pieces)
        # The section row; a paragraph below it has no footnotes of its own.
        if item.citation_path.count("/") == 4:
            count = _guidance_footnote_count(pieces[-1], rows[item.citation_path].body)
            if count:
                notes = pieces.pop()
        texts += pieces
    if count and any(
        _can_cite_a_footnote(text, count)
        for text in (*texts, unit.heading or "", unit.body or "")
    ):
        texts.append(notes)
    return not above.unproven and not any(map(text_prints_any_date, texts))


# A word that starts a rule, then at most 30 characters of the same clause, then
# a day or a month with its year. It only takes the capture day away.
_START_WORD_DATE = re.compile(
    r"\b(?:beginning|commencing|starting|effective|operative|from|after|as\s+of"
    r"|begins?|commences?|starts?|tak(?:es?|ing)\s+effect|into\s+force)\b"
    r"[^.;]{0,30}?"
    rf"(?<![\w/-])(?:(?P<mdy_month>{_MONTH_NAME})\s+(?P<mdy_day>{_MONTH_DAY}),?\s+"
    r"(?P<mdy_year>(?:19|20)\d\d)"
    rf"|(?P<dmy_day>{_MONTH_DAY})\s+(?:day\s+)?(?:of\s+)?(?P<dmy_month>{_MONTH_NAME})"
    r",?\s+(?P<dmy_year>(?:19|20)\d\d)"
    rf"|(?P<my_month>{_MONTH_NAME}),?\s+(?P<my_year>(?:19|20)\d\d)"
    r"|(?P<num_month>\d{1,2})[/-](?P<num_day>\d{1,2})[/-]"
    r"(?P<num_year>(?:19|20)\d\d|\d\d)"
    r"|(?P<nmy_month>\d{1,2})/(?P<nmy_year>(?:19|20)\d\d)"
    r"|(?P<iso_year>(?:19|20)\d\d)-(?P<iso_month>\d\d)-(?P<iso_day>\d\d))(?![\d/-])",
    re.IGNORECASE | re.ASCII,
)


def start_phrases_after(
    text: str, day: date, *, month_as_day: int = 31
) -> tuple[str, ...]:
    """The places where ``text`` prints a start word with a date after ``day``.

    A month with its year counts as its last day, so "beginning April 2026" is
    after 17 April 2026, a capture day. A carried start is a stated start, so
    ``month_as_day`` is 1 there: "beginning October 2020" is not after
    1 October 2020.
    """

    text = " ".join(text.split())
    found: list[str] = []
    for match in _START_WORD_DATE.finditer(text):
        parts = {
            name.rpartition("_")[2]: value
            for name, value in match.groupdict().items()
            if value is not None
        }
        month = parts["month"]
        number = int(month) if month.isdigit() else _MONTH_NUMBERS[month[:3].lower()]
        year = int(parts["year"]) + (2000 if len(parts["year"]) == 2 else 0)
        printed = (
            int(re.match(r"\d+", parts["day"]).group())
            if "day" in parts
            else month_as_day
        )
        if (year, number, printed) > (day.year, day.month, day.day):
            found.append(match.group())
    return tuple(dict.fromkeys(found))


def _starts_above_after(
    corpus_citation_path: str, release: object, day: date
) -> tuple[str, ...] | None:
    """The start phrases above a unit with a date after ``day``.

    "Beginning October 1, 2026, the following apply:" in the parent of a
    paragraph starts the paragraph too, so the capture day in April is no
    start. ``None`` when the text above cannot be read.
    """

    texts = _texts_above(corpus_citation_path, release)
    return None if texts is None else _start_phrases_after_in(texts, day)


def _start_phrases_after_in(
    texts: Sequence[str], day: date, *, month_as_day: int = 31
) -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            phrase
            for text in texts
            for phrase in start_phrases_after(text, day, month_as_day=month_as_day)
        )
    )


def _texts_above(
    corpus_citation_path: str | None, release: object
) -> tuple[str, ...] | None:
    """The headings and own texts of the stored rows above a unit.

    Text that cannot be separated from its paragraphs, as for a slice, is read
    whole. ``None`` when the rows cannot be read.
    """

    if not corpus_citation_path:
        return None

    from axiom_encode.corpus_resolver import (
        iter_active_local_corpus_rows,
        parent_citation_paths,
    )
    from axiom_encode.harness.surrounding_context import (
        _ancestor_paths,
        ancestor_texts,
    )

    parents = parent_citation_paths(corpus_citation_path)
    if not parents:
        return ()
    jurisdiction, document_class = corpus_citation_path.split("/")[:2]
    try:
        rows = {
            row.row.citation_path: row
            for row in iter_active_local_corpus_rows(
                release,
                jurisdiction=jurisdiction,
                document_class=document_class,
                include_bodyless=True,
            )
            if (row.row.citation_path + "/").startswith(parents[-1] + "/")
        }
        above = ancestor_texts(corpus_citation_path, rows)
        # Also an ancestor that only its printed number states, and one whose row
        # has a heading and no text.
        texts = [
            rows[path].heading or ""
            for path in _ancestor_paths(corpus_citation_path, rows)
            if path in rows
        ]
        texts += [piece for item in above.ancestors for piece in item.pieces]
        texts += [rows[item.citation_path].body or "" for item in above.unproven]
    except Exception:  # noqa: BLE001 - an unread row is never a pass
        return None
    return tuple(texts)


# The end of a title that names the month of its amounts: "... for January 2018",
# "... - January 2002 Payment Levels", "... for 01/09 Payment Levels". A closed
# form: "effective January 2018", "after January 2018" and "January 2018 edition:
# ..." are not in it.
_TITLE_MONTH = re.compile(
    r"(?:\bfor|\s[\u2014\u2013-])\s+(?:(?P<month>"
    r"January|February|March|April|May|June|July|August|September|October"
    r"|November|December)\s+(?P<year>(?:19|20)\d\d)(?:\s+Payment Levels)?"
    r"|(?P<number>0?[1-9]|1[0-2])[/-](?P<short>\d\d)\s+Payment Levels)\s*$",
    re.ASCII,
)
_ENDS_IN_MONTH = re.compile(r"(?:19|20)\d\d\s*$", re.ASCII)


def title_month(title: str | None) -> tuple[str, date] | None:
    """The words before the month and the month, for a title in the closed form."""

    match = _TITLE_MONTH.search(title or "")
    if match is None or _ENDS_IN_MONTH.search(title[: match.start()]):
        # "October 1981 - March 1982" names the end of a period, not its start.
        return None
    if match["month"]:
        month = _MONTH_NUMBERS[match["month"][:3].lower()]
        year = int(match["year"])
    else:
        month, year = int(match["number"]), int(match["short"])
        year += 1900 if year >= 70 else 2000
    return title[: match.start()], date(year, month, 1)


def _title_without_number(words: str, path: str) -> str:
    """The title words without the section number that its path ends in."""

    number = path.rpartition("/")[2]
    if number in words:
        words = words.partition(number)[2].lstrip(": ")
    return " ".join(words.split())


def _title_months(
    corpus_citation_path: str, release: object, day: date
) -> tuple[TitleMonth, ...] | None:
    """The titles at and above a unit that name the month of its amounts.

    A title is the heading of the unit's own stored row or of a stored row that
    its path runs through. A section replaces it when it stands beside it, has the same
    title without the section number, and names a later month that has begun on
    ``day``. ``None`` when the rows cannot be read. Statutes and regulations
    have no such titles and are not read.
    """

    from axiom_encode.corpus_resolver import iter_active_local_corpus_rows

    parts = corpus_citation_path.split("/")
    if parts[1:2] and parts[1] in {"statute", "regulation", "legislation"}:
        return ()
    above = {"/".join(parts[:end]) for end in range(3, len(parts) + 1)}
    beside = {path.rpartition("/")[0] for path in above}
    found: list[tuple[str, str, str, date]] = []
    try:
        for row in iter_active_local_corpus_rows(
            release,
            jurisdiction=parts[0],
            document_class=parts[1],
            include_bodyless=True,
        ):
            path = row.row.citation_path
            read = (
                title_month(row.heading) if path.rpartition("/")[0] in beside else None
            )
            if read is not None:
                words, month = read
                found.append(
                    (path, row.heading, _title_without_number(words, path), month)
                )
    except Exception:  # noqa: BLE001 - an unread row is never a pass
        return None
    months = []
    for path, title, words, month in sorted(found):
        if path not in above:
            continue
        later = [
            (other_month, other)
            for other, _title, other_words, other_month in found
            if other_words == words
            and other.rpartition("/")[0] == path.rpartition("/")[0]
            and month < other_month <= day
        ]
        months.append(TitleMonth(title, month, max(later)[1] if later else None))
    return tuple(months)


def corpus_unit_metadata(
    corpus_citation_path: str,
    release: object,
    *,
    attestation: object,
) -> Mapping[str, Any] | None:
    """The metadata of the unit's attested corpus row, or ``None``.

    The row is the attested one (:func:`_attested_unit_record`); for a sliced
    unit it is the stored parent row that holds the slice. ``None`` means no
    metadata was read, which never shows that the metadata states no date.
    """

    record = _attested_unit_record(corpus_citation_path, release, attestation)
    return None if record is None else dict(record.metadata)


def corpus_unit_row_heading(
    corpus_citation_path: str,
    release: object,
    *,
    attestation: object,
) -> str | None:
    """The heading recorded on the unit's attested corpus row, witnessed or not."""

    record = _attested_unit_record(corpus_citation_path, release, attestation)
    heading = getattr(record, "heading", None) if record is not None else None
    return heading if isinstance(heading, str) and heading.strip() else None


def candidate_start_date_evidence(
    corpus_citation_path: str,
    source_metadata: Mapping[str, Any] | None,
    release: object,
    *,
    amendment_context: bool = False,
    replaced_module: ReplacedModule | None = None,
) -> StartDateEvidence:
    """The start-date evidence of a new candidate (:attr:`StartDateEvidence.basis_rule`).

    The snapshot dates come from the resolver attestation in
    ``source_metadata``; the unit's row metadata, the heading recorded on its
    row and, for a manual unit, its witnessed publisher heading come from the
    bound release, only for the attested row (:func:`corpus_unit_metadata`,
    :func:`corpus_unit_row_heading`, :func:`corpus_publisher_heading`); so does
    the effective-date line of an Arizona manual page (:func:`corpus_page_line`). The
    validator, the encoder prompt and the promotion manifest writer all build
    the evidence here. A replacement gives its ``replaced_module``: the text
    above the unit is then read for the carried start, also when a date in the
    unit already bars the snapshot.
    """

    evidence = start_date_evidence_from_metadata(
        source_metadata, amendment_context=amendment_context
    )
    attestation = (
        source_metadata.get("source_attestation")
        if isinstance(source_metadata, Mapping)
        else None
    )
    resolved = _attested_unit_resolution(corpus_citation_path, release, attestation)
    components = (
        None if resolved is None else _attested_component_records(resolved, release)
    )
    unit_paths = [corpus_citation_path] if corpus_citation_path else []
    resolved_path = _attested_resolved_path(corpus_citation_path, release, attestation)
    if resolved_path is not None and resolved_path not in unit_paths:
        unit_paths.append(resolved_path)
    heading = (
        corpus_publisher_heading(corpus_citation_path, release, attestation=attestation)
        if is_manual_citation(corpus_citation_path)
        else None
    )
    stated = (
        None
        if resolved is None or components is None
        else _merged_metadata_start_dates(
            resolved.selected_record,
            components,
            source_as_of=evidence.source_as_of,
        )
    )
    if stated is not None and UNCHANGED_SINCE_FIELD in stated.unreadable_fields:
        proofs = [
            read_text_unchanged_since(
                record.metadata,
                citation_path=record.row.citation_path,
                source_as_of=evidence.source_as_of,
            )
            for record in (resolved.selected_record, *components)
            if UNCHANGED_SINCE_FIELD in (record.metadata or {})
        ]
        if None not in proofs:
            # A composed text has no proved date: a row that was removed between
            # its rows shows in none of them.
            if not components and _text_above_is_dateless(
                corpus_citation_path, release
            ):
                stated = replace(stated, unchanged_since=proofs[0])
            else:
                # The proof says that the text stood on the capture day too. A
                # proof that gives no start takes none away.
                stated = replace(
                    stated,
                    unreadable_fields=tuple(
                        name
                        for name in stated.unreadable_fields
                        if name != UNCHANGED_SINCE_FIELD
                    ),
                )
    evidence = replace(
        evidence,
        basis_rule=True,
        stated_metadata=stated,
        publisher_heading=heading,
        row_heading=corpus_unit_row_heading(
            corpus_citation_path, release, attestation=attestation
        ),
        unit_citation_paths=tuple(unit_paths),
        page_line=corpus_page_line(
            corpus_citation_path,
            release,
            attestation=attestation,
            source_as_of=evidence.source_as_of,
        ),
        effective_phrases=(
            () if resolved is None else effective_date_phrases(resolved.body)
        ),
        manual_prefixes=(
            ()
            if resolved is None
            else manual_prefixes(resolved.selected_record.metadata)
        ),
        title_months=(
            ()
            if resolved is None or evidence.source_as_of is None
            else _title_months(corpus_citation_path, release, evidence.source_as_of)
        ),
        expression_states_a_start=(
            resolved is not None
            and _expression_states_a_start(
                resolved.selected_record.metadata, evidence.expression_date
            )
        ),
        unexplained_component_dates=_unexplained_component_dates(components or ()),
        server_dates=(
            frozenset()
            if resolved is None
            else _server_dates((resolved.selected_record, *(components or ())))
        ),
        unprinted_revision_dates=(
            frozenset()
            if resolved is None
            else _unprinted_revision_dates(
                resolved.body,
                (resolved.selected_record, *(components or ())),
                release,
            )
        ),
        replaced_module=replaced_module,
        texts_above=(
            None
            if replaced_module is None or resolved is None
            else _texts_above(corpus_citation_path, release)
        ),
    )
    if (
        resolved is None
        or evidence.source_as_of is None
        or not evidence.snapshot_permitted(resolved.body)
    ):
        return evidence
    # Only the capture day is at stake here, so the text above is read last.
    return replace(
        evidence,
        starts_above=_starts_above_after(
            corpus_citation_path, release, evidence.source_as_of
        ),
    )


def start_basis(
    evidence: StartDateEvidence,
    start: date,
    *,
    source_text: str,
    proof_texts: Sequence[str] = (),
    page_line_cited: bool = False,
) -> str | None:
    """The code-computed basis of one start date, or ``None`` when it has none.

    First, a revision date of the row metadata is ``revision``, also when the
    page prints it, and has no basis when an effective date overrides it: the
    record then tells a revision date from an effective date. After that, in
    order: ``printed`` (the unit text prints the date, not only as the date of
    a register issue that it cites, as the last day of something or behind a bare
    title, :func:`_prints_no_start`, and in a manual its words
    do not deny a start there, :func:`_words_deny_start`; in a manual, policy or
    guidance unit one place stands in a start form, :func:`_in_start_form`; or a
    start-date
    proof text of the same rule from outside the unit body, whose atom cites
    this unit's requested path, prints it: :func:`start_date_proof_texts`,
    :func:`excerpt_prints_date`),
    ``heading`` (the witnessed heading states it
    in the effective-label shape), ``metadata`` (a date the corpus row
    metadata states, or an ``expression_date`` of which the row says that it
    states a start), ``page_line`` (the effective date in the last line of the
    unit's Arizona manual page, :meth:`StartDateEvidence.page_line_start`, when
    ``page_line_cited`` says that a proof atom of the rule quotes the line),
    ``unchanged_since`` (exactly the date since which the corpus proves the text
    unchanged, only while nothing else states a date), ``snapshot``
    (``source_as_of`` or the evidence floor, only while nothing states a date).
    The scaffold never has a basis, and a
    date that equals another module's start gets none from that match.
    """

    if start == SCAFFOLD_START:
        return None
    if start in evidence.revision_dates:
        # Also when the page prints it: that is the page's revision label.
        if start in evidence.metadata_dates:
            return START_BASIS_REVISION
        if start not in evidence.metadata_dates_as_recorded:
            return None
    prefixes = evidence.manual_prefixes
    manual = any(map(is_manual_citation, evidence.unit_citation_paths))
    forms = needs_printed_start_form(evidence.unit_citation_paths)
    quotes = (
        without_register_citation_dates(without_manual_numbers(text, prefixes))
        for text in proof_texts
    )
    if _prints_start(
        source_text, start, prefixes=prefixes, manual=manual, forms=forms
    ) or any(
        excerpt_prints_date(text, start) and not _prints_no_start(text, start)
        for text in quotes
    ):
        return START_BASIS_PRINTED
    if (
        evidence.publisher_heading is not None
        and heading_effective_date(evidence.publisher_heading) == start
    ):
        return START_BASIS_HEADING
    if start in evidence.metadata_dates:
        return START_BASIS_METADATA
    if page_line_cited and start == evidence.page_line_start(source_text):
        return START_BASIS_PAGE_LINE
    if start == evidence.unchanged_since_start(source_text):
        return START_BASIS_UNCHANGED_SINCE
    if start in evidence.snapshot_dates and evidence.snapshot_permitted(source_text):
        return START_BASIS_SNAPSHOT
    return None


def start_kind(
    evidence: StartDateEvidence,
    start: date,
    basis: str | None,
    *,
    source_text: str,
    proof_texts: Sequence[str] = (),
) -> str | None:
    """What kind of date the ``basis`` of ``start`` is, computed by code (#2782).

    ``effective`` and ``version`` need a positive form: a label directly in
    front of the printed date, the witnessed heading, a field of
    :data:`CURRENCY_DATE_FIELDS`, or a field of :data:`INSTRUMENT_DATE_FIELDS`
    on a unit that is one instrument (:data:`INSTRUMENT_DOCUMENT_CLASSES`) and no
    yearly edition (:data:`YEARLY_EDITION_SUBTYPES`).
    Every other printed or metadata date is ``unclear``: a metadata field with
    the effective date of a page version or a whole book, and an
    ``expression_date`` that states a start.
    """

    if basis is None:
        return None
    if len(START_KINDS_OF_BASIS[basis]) == 1:
        return START_KINDS_OF_BASIS[basis][0]
    classes = {citation_document_class(path) for path in evidence.unit_citation_paths}
    manual = MANUAL_DOCUMENT_CLASS in classes
    kinds = _printed_date_kinds(source_text, start, manual=manual)
    for text in proof_texts:
        kinds |= _printed_date_kinds(text, start, manual=manual, excerpt=True)
    if heading_effective_date(evidence.publisher_heading) == start:
        kinds.add(START_KIND_EFFECTIVE)
    stated = evidence.stated_metadata or MetadataStartDates()
    instrument = bool(classes) and classes <= INSTRUMENT_DOCUMENT_CLASSES
    instrument = instrument and not stated.yearly_edition
    for name, value in stated.dates:
        if value == start and name in CURRENCY_DATE_FIELDS:
            kinds.add(START_KIND_VERSION)
        elif value == start and name in INSTRUMENT_DATE_FIELDS and instrument:
            kinds.add(START_KIND_EFFECTIVE)
    return next(
        (kind for kind in _STATED_DATE_KINDS if kind in kinds), START_KIND_UNCLEAR
    )


@dataclass(frozen=True)
class StartBasisRecord:
    """One stated start: where it stands, its date, its basis and its kind."""

    rule: str
    field: str
    effective_from: str
    basis: str | None
    # The rule's position in ``rules``; not part of a manifest entry.
    rule_index: int = -1
    kind: str | None = None
    # Why a reviewed replacement does not carry this start (never signed).
    carry_refusal: str | None = None


def module_start_bases(
    payload: Mapping[str, Any],
    source_text: str,
    *,
    evidence: StartDateEvidence,
    raw_content: str | None = None,
) -> tuple[StartBasisRecord, ...]:
    """The basis of every stated start of the engine's effective versions.

    Starts are read as the engine reads them (:func:`_stated_starts`); a
    start that is not a readable date has no basis. In a reviewed replacement
    (``evidence.replaced_module``) a start with no basis of its own may be
    ``carried`` (:func:`replacement_carry_refusal`); that reads the module
    text, so without ``raw_content`` nothing is carried.
    """

    start_payload = (
        _engine_start_payload(raw_content) if raw_content is not None else payload
    )
    proof_rules = payload.get("rules")
    proof_rules = proof_rules if isinstance(proof_rules, list) else []
    records: list[StartBasisRecord] = []
    for stated in _stated_starts(start_payload):
        start = stated.start
        basis: str | None = None
        kind: str | None = None
        carry_refusal: str | None = None
        page_line = evidence.page_line
        page_line_cited = False
        if isinstance(start, date):
            proof_rule = (
                proof_rules[stated.rule_index]
                if stated.rule_index < len(proof_rules)
                else None
            )
            proof_texts = (
                start_date_proof_texts(
                    proof_rule,
                    citation_paths=evidence.unit_citation_paths,
                    unit_text=source_text,
                )
                if isinstance(proof_rule, Mapping)
                else ()
            )
            if page_line is not None and isinstance(proof_rule, Mapping):
                # The page's last block is not this unit's own evidence,
                # also when an atom quotes it under this unit's path.
                proof_texts = tuple(
                    text
                    for text in proof_texts
                    if not _inside(text, page_line.block_text)
                )
                page_line_cited = _cites_page_line(proof_rule, page_line)
            texts = {"source_text": source_text, "proof_texts": proof_texts}
            basis = start_basis(
                evidence, start, page_line_cited=page_line_cited, **texts
            )
            kind = start_kind(evidence, start, basis, **texts)
        if (
            basis is None
            and evidence.replaced_module is not None
            and raw_content is not None
        ):
            carry_refusal = replacement_carry_refusal(
                evidence,
                source_text=source_text,
                raw_content=raw_content,
                rule_name=stated.rule_name,
                field=stated.field,
                start=start,
            )
            if carry_refusal is None:
                basis, kind = START_BASIS_CARRIED, START_KIND_UNCLEAR
        records.append(
            StartBasisRecord(
                stated.rule_label,
                stated.field,
                start.isoformat() if isinstance(start, date) else start,
                basis,
                stated.rule_index,
                kind,
                carry_refusal,
            )
        )
    return tuple(records)


def metadata_date_fields(evidence: StartDateEvidence) -> dict[date, list[str]]:
    fields: dict[date, list[str]] = {}
    for name, value in evidence.metadata_basis_fields:
        fields.setdefault(value, []).append(name)
    if evidence.dated_expression is not None:
        fields.setdefault(evidence.dated_expression, []).append("expression_date")
    return fields


def _stated_metadata_values(evidence: StartDateEvidence) -> set[str]:
    """Every date of the row metadata and the ``expression_date``, basis or not."""

    stated = (evidence.stated_metadata or MetadataStartDates()).dates
    values = {value for _name, value in stated} | {evidence.expression_date}
    return {value.isoformat() for value in values if value is not None}


UNPRINTED_REVISION_REASON = (
    "the unit text does not print this day as a date that can be a start or a "
    "revision, and the corpus records no printed line of the section with it. It can be the newest revision of the whole "
    "volume"
)
UNEXPLAINED_EXPRESSION_REASON = (
    "the row does not state this day as a start in a form that counts: a named date "
    "field with the same day, an `expression_date_kind` `section-effective` or "
    "`document-effective` (or `section-revision`, with a printed line), or January 1 "
    "of the row's `tax_year` (a `_month_only` marker must fit its date). The day can be an edition, a download, a memo or a "
    "compile date"
)
REVISION_MARKER_REASON = (
    "its `_month_only` marker does not give this day, the first day after the "
    "printed month"
)
SERVER_DATE_REASON = (
    "it is the day on which the publisher's server last changed the file. It counts "
    "only where a printed line or a named date field states it too. The page can print the date of its section in another "
    "corpus row, which this check does not read"
)


def refused_dates_text(evidence: StartDateEvidence) -> str | None:
    """The corpus dates that are no basis, as the issue says it."""

    parts = []
    marked = (evidence.stated_metadata or MetadataStartDates()).refused_revisions
    overridden = [d for d in evidence.refused_revision_dates if d not in marked]
    if overridden:
        parts.append(refused_revision_dates_text(overridden))
    if marked:
        parts.append(
            "no basis by its corpus field: "
            + ", ".join(f"`{value}`" for value in marked)
            + f" (corpus `{REVISION_DATE_FIELD}`), {REVISION_MARKER_REASON}"
        )
    if evidence.title_refusals:
        parts.append(
            "a date of the corpus metadata is not a basis: "
            + "; ".join(evidence.title_refusals)
        )
    if evidence.unproved_revision_dates:
        parts.append(
            "no basis by its corpus field: "
            + ", ".join(f"`{d}`" for d in sorted(evidence.unproved_revision_dates))
            + f" (corpus `{REVISION_DATE_FIELD}`), {UNPRINTED_REVISION_REASON}"
        )
    if evidence.unsupported_server_dates:
        parts.append(
            "no basis by its corpus field: "
            + ", ".join(f"`{value}`" for value in evidence.unsupported_server_dates)
            + f" (corpus `expression_date`), {SERVER_DATE_REASON}"
        )
    if evidence.unexplained_expressions:
        parts.append(
            "no basis by its corpus field: "
            + ", ".join(f"`{value}`" for value in evidence.unexplained_expressions)
            + f" (corpus `expression_date`), {UNEXPLAINED_EXPRESSION_REASON}"
        )
    return "; ".join(parts) or None


def refused_revision_dates_text(dates: Sequence[date]) -> str:
    """The revision dates that are no basis, as the prompt and the issue say it."""

    return (
        "not a basis, also where the unit text prints it: "
        + ", ".join(f"`{value}`" for value in dates)
        + ", the corpus revision date of the page or its volume, because an "
        "effective date is stated"
    )


def available_start_bases_text(
    evidence: StartDateEvidence, source_text: str, rule_names: Sequence[str] = ()
) -> str:
    """The bases this unit offers, as the issue and its `expected` name them.

    A commencement date that a replacement never writes for one of
    ``rule_names`` (:func:`replacement_start_bar`) is not offered.
    """

    parts = [
        "`printed`: a date printed in the unit text (no last day, no bare title line; in a manual none that only "
        "ends something, such as `prior to` a date) or in the evidence text of "
        f"an `{START_DATE_PROOF_KIND}` proof atom of the same rule"
    ]
    heading_start = heading_effective_date(evidence.publisher_heading)
    if heading_start is not None:
        parts.append(
            f"`heading`: `{heading_start}`, which the unit's recorded "
            f"publisher heading `{evidence.publisher_heading}` states"
        )
    metadata = metadata_date_fields(evidence)
    if metadata:
        parts.append(
            "`metadata`: "
            + ", ".join(
                f"`{value}` (corpus `{'`, `'.join(names)}`)"
                for value, names in sorted(metadata.items())
            )
        )
    line = evidence.page_line
    if line is not None:
        refusal = evidence.page_line_refusal(source_text)
        parts.append(
            f"`page_line`: `{line.start}`, for a rule with an "
            f"`{START_DATE_PROOF_KIND}` proof atom that cites "
            f"`{line.citation_path}` and quotes exactly its last line `{line.text}`"
            if refusal is None
            else f"`page_line`: none, because {refusal}"
        )
    refused = refused_dates_text(evidence)
    if refused is not None:
        parts.append(refused)
    unchanged_since = evidence.unchanged_since_start(source_text)
    if unchanged_since is not None:
        parts.append(
            f"`{START_BASIS_UNCHANGED_SINCE}`: exactly `{unchanged_since}`, since "
            "which the corpus proves this text unchanged (in force at least "
            "since that day; not an effective date)"
        )
    barriers = evidence.snapshot_barriers(source_text)
    if not barriers:
        parts.append(
            f"`snapshot`: the evidence floor `{evidence.evidence_floor}` or the "
            f"corpus `source_as_of` `{evidence.source_as_of}`, because the unit "
            "text, the heading and the metadata state no date (a calendar "
            "convention, not a claimed legal commencement date)"
        )
    else:
        parts.append("`snapshot`: none, because " + "; ".join(barriers))
    if evidence.amendment_context:
        starts = evidence.amendment_starts
        parts.append(
            "amendment documents: "
            + "".join(
                f"the `commencement_date` `{value}`, or "
                for value in (starts.commencement_dates if starts else ())
                if not any(
                    replacement_start_bar(evidence, source_text, name, str(value))
                    for name in rule_names
                )
            )
            + f"a date that an `{START_DATE_PROOF_KIND}` proof atom of the same "
            "version (`path: versions[N].effective_from`) quotes from a bound "
            "amendment document, or from another manual page of the same "
            "publisher, where the text that states the start opens with "
            '"Effective" and the date (or prints "is effective" and the date); '
            "or quotes a complete commencement sentence, to its full stop, of "
            'a required bound document ("Section 9 takes effect on ...", '
            '"Artikel 2 tritt am ... in Kraft", "§ 3 træder i kraft den ..."). '
            "It names the numbered provision that starts, unless the document "
            "holds nothing but that sentence and its heading"
        )
    return "; ".join(parts)


def start_basis_issues(
    payload: Mapping[str, Any],
    source_text: str,
    *,
    corpus_citation_path: str,
    evidence: StartDateEvidence,
    raw_content: str | None = None,
) -> list[ValidationIssue]:
    """Refuse every start of a new candidate that has no basis.

    Scope: a corpus citation of any document class. With amendment or
    commencement context, a start without a basis passes only when the bound
    documents support it (:func:`amendment_start_supported`); the scaffold
    never passes, and in a reviewed replacement the starts of
    :func:`unsupported_replacement_starts` never pass either. One issue per
    distinct refused value. A snapshot date (``source_as_of`` or the evidence
    floor) that the snapshot barriers refuse is
    :data:`CHECK_SNAPSHOT_START_WITH_STATED_DATE`; every other
    refused start is :data:`CHECK_START_WITHOUT_BASIS`.
    """

    if citation_document_class(corpus_citation_path) is None:
        return []
    records = module_start_bases(
        payload, source_text, evidence=evidence, raw_content=raw_content
    )
    snapshot_values = {value.isoformat() for value in evidence.snapshot_dates}
    carried = (
        carried_start_sites(raw_content, evidence.predecessor_rulespec)
        if raw_content is not None
        else frozenset()
    )
    never = unsupported_replacement_starts(records, evidence, source_text)
    rules = payload.get("rules")
    rules = rules if isinstance(rules, list) else []
    refused: dict[tuple[bool, str], list[StartBasisRecord]] = {}
    for record in records:
        if record.basis is not None or (record.rule_index, record.field) in carried:
            continue
        if (
            evidence.amendment_context
            and record not in never
            and amendment_start_supported(
                evidence.amendment_starts,
                rules[record.rule_index] if record.rule_index < len(rules) else None,
                field=record.field,
                start=record.effective_from,
                unit_paths=evidence.unit_citation_paths,
            )
        ):
            continue
        snapshot = (
            record.effective_from in snapshot_values and not evidence.amendment_context
        )
        refused.setdefault((snapshot, record.effective_from), []).append(record)
    if not refused:
        return []
    issues: list[ValidationIssue] = []
    for (snapshot, start), sites in sorted(refused.items()):
        first = sites[0]
        rule_names = sorted({site.rule for site in sites})
        available = available_start_bases_text(evidence, source_text, rule_names)
        named = ", ".join(f"`{site.rule}`" for site in sites[:5])
        more = f" and {len(sites) - 5} more" if len(sites) > 5 else ""
        where = f"`{_START_FIELD}` is `{start}` in {len(sites)} version(s) (rules {named}{more})"
        if snapshot:
            check = CHECK_SNAPSHOT_START_WITH_STATED_DATE
            reason = (
                f"{where}, a corpus snapshot date (`source_as_of` "
                f"`{evidence.source_as_of}` or the evidence floor "
                f"`{evidence.evidence_floor}`), but the snapshot is no basis "
                "for this unit: "
                + "; ".join(evidence.snapshot_barriers(source_text))
                + (
                    ". Use the date that the unit states"
                    if evidence.unchanged_since_start(source_text) is None
                    else ". Use the `unchanged_since` date"
                )
            )
        else:
            check = CHECK_START_WITHOUT_BASIS
            what = (
                "the `0001-01-01` scaffold"
                if start == SCAFFOLD_START.isoformat()
                else "a start"
            )
            overridden = start in {
                value.isoformat() for value in evidence.overridden_currency_dates
            }
            printed_effective = start in {
                value.isoformat() for value in evidence.overridden_revision_dates
            }
            title = (
                evidence.title_refusal(date.fromisoformat(start))
                if start in _stated_metadata_values(evidence)
                else None
            )
            reason = (
                f"{where}: a date of the corpus metadata, which is no basis for "
                f"this unit: {title}"
                if title is not None
                else f"{where}: the corpus `{REVISION_DATE_FIELD}`, which is no basis "
                f"for this unit: {UNPRINTED_REVISION_REASON}"
                if start
                in {value.isoformat() for value in evidence.unproved_revision_dates}
                else f"{where}: the corpus `expression_date`, which is no basis for "
                f"this unit: {SERVER_DATE_REASON}"
                if start
                in {value.isoformat() for value in evidence.unsupported_server_dates}
                else f"{where}: the corpus `expression_date`, which is no basis for "
                f"this unit: {UNEXPLAINED_EXPRESSION_REASON}"
                if start in map(str, evidence.unexplained_expressions)
                else f"{where}: the corpus `{REVISION_DATE_FIELD}`, which is no basis "
                f"for this unit: {REVISION_MARKER_REASON}"
                if start
                in map(
                    str,
                    (
                        evidence.stated_metadata or MetadataStartDates()
                    ).refused_revisions,
                )
                else f"{where}: the revision date of the corpus metadata, which is no "
                "basis while the unit text prints an effective date ("
                + ", ".join(f"`{p}`" for p in evidence.effective_phrases[:5])
                + "): that date dates the rule that it stands with"
                if printed_effective and evidence.effective_phrases
                else f"{where}: a revision date of the corpus metadata, which is no "
                f"basis here: {evidence._page_line_barrier(source_text)}"
                if evidence.page_line is not None and (printed_effective or overridden)
                else f"{where}: a revision or current-through date of the corpus "
                "metadata, which is no basis while the metadata also states an "
                "effective date: the effective date dates the text"
                if overridden
                else f"{where}: the last day of something in the unit text "
                "(`through` it, or `expires` on it), which is no start: what follows "
                "starts on the next day. No other evidence of this unit gives it a "
                "basis"
                if (day := _strict_iso_date(start)) is not None
                and _prints_last_days_only(
                    without_register_citation_dates(
                        without_manual_numbers(source_text, evidence.manual_prefixes)
                    ),
                    day,
                )
                else f"{where}: a date that the unit text prints only behind a title "
                "or the number of a document, on a line that does not say what the "
                "date is. It can be the day of a memo, a bulletin or an edition. No "
                "other evidence of this unit gives it a basis"
                if day is not None
                and _prints_no_start(
                    without_register_citation_dates(
                        without_manual_numbers(source_text, evidence.manual_prefixes)
                    ),
                    day,
                )
                else f"{where}: a date that the unit text prints, but in no start "
                "form. In a manual, policy or guidance unit a printed day is a start "
                "only in one of these forms: a start word in front of it in the same "
                "clause (`effective`, `beginning`, `as of`, `on or after`), `effective "
                "date` behind it, an `Effective Date` label or table column, the first "
                "day of a period that the text states, or a sentence of a rule that "
                "opens with it. A day of an issue, a revision, an update, a memo or a "
                "page head is none. No other evidence of this unit gives it a basis"
                if day is not None
                and needs_printed_start_form(evidence.unit_citation_paths)
                and _prints_start(
                    source_text,
                    day,
                    prefixes=evidence.manual_prefixes,
                    manual=any(map(is_manual_citation, evidence.unit_citation_paths)),
                )
                else f"{where}: {what} with no basis in this unit's evidence. It "
                "is not printed in the unit text (or, in a manual, only with "
                "words that deny a start, such as `prior to`) or in an "
                f"`{START_DATE_PROOF_KIND}` proof atom of the same rule that "
                "cites this unit, it "
                "is not the heading's start, the corpus metadata does not "
                "state it, and it is not a permitted snapshot date. A date "
                "copied or imported from another module gets no support from "
                "that match"
            )
        citation = _register_citation_of(source_text, start)
        if citation is not None:
            reason += (
                f". The unit text prints it only in `{citation}`: that is the date "
                "of the register issue, not a start of the rule"
            )
        not_carried = sorted(
            {site.carry_refusal for site in sites if site.carry_refusal is not None}
        )
        if not_carried:
            reason += ". The start of the replaced module is not carried: " + "; ".join(
                not_carried
            )
        if evidence.amendment_context:
            barred = {
                replacement_start_bar(evidence, source_text, name, start)
                for name in rule_names
            } - {None}
            if barred:
                reason += (
                    ". An amendment document does not support this start in a "
                    "replacement: " + "; ".join(sorted(barred))
                )
        issues.append(
            ValidationIssue(
                "[complete-source-unit:effective-date] "
                f"{reason}. Bases this unit offers: {available}.",
                check=check,
                subject=IssueSubject(
                    citation=corpus_citation_path or None,
                    rule=first.rule if not first.rule.startswith("rules[") else None,
                    field=first.field,
                ),
                expected=available,
                found=start,
            )
        )
    return issues


def start_basis_manifest_entries(
    records: Sequence[StartBasisRecord],
) -> list[dict[str, str]]:
    """The ``start_basis`` entries of a signed manifest, one per stated start.

    Every record must have a basis: a module whose start has none is not
    signed with a label.
    """

    entries: list[dict[str, str]] = []
    for record in records:
        if record.basis not in REPLACEMENT_START_BASES:
            raise ValueError(
                f"start `{record.effective_from}` of `{record.rule}` "
                f"({record.field}) has no start basis"
            )
        if record.kind not in START_KINDS_OF_BASIS[record.basis]:
            raise ValueError(
                f"start `{record.effective_from}` of `{record.rule}` "
                f"({record.field}) has no kind of date"
            )
        entries.append(
            {
                "rule": record.rule,
                "field": record.field,
                "effective_from": record.effective_from,
                "basis": str(record.basis),
                "kind": str(record.kind),
            }
        )
    return entries
