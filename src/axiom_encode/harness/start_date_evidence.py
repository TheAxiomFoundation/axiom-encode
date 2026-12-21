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
``source.excerpt`` or ``source.quote``) is read here.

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
"""

from __future__ import annotations

import calendar
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import yaml

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.harness.proof_validator import (
    proof_source_evidence_texts,
    rule_proof_atoms,
)

SCAFFOLD_START = date(1, 1, 1)
MANUAL_DOCUMENT_CLASS = "manual"

_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")


@dataclass(frozen=True)
class StartDateEvidence:
    """The unit's corpus metadata dates, ``source_as_of`` and ``expression_date``.

    ``problems`` names every date field that is missing, malformed or
    contradictory. A field with a problem is ``None`` and supports nothing.
    ``amendment_context`` is true when the run binds amendment or commencement
    documents; their dates are evidence this module does not read, so the
    check leaves such a unit alone. ``publisher_heading`` is the unit's
    recorded corpus heading when :func:`recorded_publisher_heading` shows it
    to be the unit's own publisher text, else ``None``.
    """

    source_as_of: date | None
    expression_date: date | None
    problems: tuple[str, ...] = ()
    amendment_context: bool = False
    publisher_heading: str | None = None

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
        it (:attr:`floor_barred_by_heading`).
        """

        dates = {SCAFFOLD_START, self.expression_date, self.source_as_of}
        if not self.floor_barred_by_heading:
            dates.add(self.evidence_floor)
        return frozenset(item for item in dates if item is not None)

    @property
    def preferred_start(self) -> date:
        """The start to prefer when nothing prints a date.

        The evidence floor, or the ``expression_date`` when that is later: the
        corpus then says that the text is not in force before it. Without a
        snapshot, or when the unit's recorded heading bars the floor, the
        ``expression_date``; without it, the scaffold.
        """

        floor = self.evidence_floor
        if floor is None or self.floor_barred_by_heading:
            return self.expression_date or SCAFFOLD_START
        if self.expression_date is not None and self.expression_date > floor:
            return self.expression_date
        return floor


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
_ORDINAL = r"(?:st|nd|rd|th)?"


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


def text_prints_any_date(text: str) -> bool:
    """Whether ``text`` prints anything that reads as a calendar date or year.

    Deliberately broad: a revision stamp, a fiscal year or a bare year all
    count. A unit with any of them is not date-silent, and the check leaves it
    alone.
    """

    return bool(_ANY_DATE.search(text) or _MAY_DATE.search(text))


def _month_alternatives(month: int) -> str:
    full = calendar.month_name[month]
    names = [full] if len(full) <= 3 else [full, rf"{full[:3]}\.?"]
    if month == 9:
        names.append(r"Sept\.?")
    return "(?:" + "|".join(names) + ")"


def text_prints_date(text: str, value: date) -> bool:
    """Whether ``text`` prints exactly the calendar date ``value``.

    Day-level forms: ``2026-03-01``, ``3/1/2026``, ``03-01-26``,
    ``March 1, 2026``, ``1 Mar 2026``. For the first day of a month, the
    month-level forms ``March 2026`` and ``03/2026`` also count, unless a day
    number stands in front of them (``15 March 2026``, ``10/03/2026``).
    """

    year, month, day = value.year, value.month, value.day
    name = _month_alternatives(month)
    ordinal = _ORDINAL
    year_forms = rf"(?:{year:04d}|{year % 100:02d})"
    patterns = [
        rf"(?<![\d/-]){year:04d}-0?{month}-0?{day}(?![\d/-])",
        rf"(?<![\d/-])0?{month}[/-]0?{day}[/-]{year_forms}(?![\d/-])",
        rf"\b{name}\s+0?{day}{ordinal},?\s+{year:04d}(?!\d)",
        rf"(?<![\d/-])0?{day}{ordinal}\s+{name},?\s+{year_forms}(?!\d)",
    ]
    if any(re.search(pattern, text, re.IGNORECASE) for pattern in patterns):
        return True
    if day != 1:
        return False
    if re.search(rf"(?<![\d/-])0?{month}/{year:04d}(?![\d/-])", text):
        return True
    for match in re.finditer(rf"\b{name},?\s+{year:04d}(?!\d)", text, re.IGNORECASE):
        if not re.search(rf"\d{{1,2}}{ordinal}\s+$", text[: match.start()]):
            return True
    return False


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

    if not isinstance(heading, str):
        return False
    text = " ".join(heading.translate(_HEADING_DASHES).split())
    if _HEADING_DATED_WORDS.search(text):
        return True
    for match in _NUMBER_RUN.finditer(text):
        start = match.start()
        before = _LABEL_BEFORE.search(text[max(0, start - _LABEL_WINDOW) : start])
        label = None
        if before is not None:
            label = "fiscal" if before.group("fiscal") else "time"
            # An apostrophe year after a label: "Revised '24".
            if text[start - 1] == "'" and len(match.group()) == 2:
                return True
        if _run_dated(match.group(), label):
            return True
    return False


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


def corpus_publisher_heading(
    corpus_citation_path: str,
    release: object,
    *,
    attestation: object,
) -> str | None:
    """The unit's recorded publisher heading in a bound release, or ``None``.

    The source attestation must have resolved this citation in this release
    (same release name, content digest and selector digest), and the unit
    row must be the row it names (same ``record_id``, provision file digest
    and citation path): a heading read for any other row or release is never
    this unit's evidence. Without a release, an attestation or a readable
    scope there is no heading.
    """

    from axiom_encode.corpus_resolver import (
        LocalCorpusRelease,
        iter_active_local_corpus_rows,
    )

    if (
        not corpus_citation_path
        or not isinstance(release, LocalCorpusRelease)
        or not isinstance(attestation, Mapping)
    ):
        return None
    attested_row = attestation.get("row")
    if (
        not isinstance(attested_row, Mapping)
        or attestation.get("resolved_corpus_citation_path") != corpus_citation_path
        or attestation.get("corpus_release") != release.name
        or attestation.get("corpus_release_content_sha256") != release.content_sha256
        or attestation.get("corpus_release_selector_sha256") != release.selector_sha256
        or attested_row.get("citation_path") != corpus_citation_path
    ):
        return None
    parts = corpus_citation_path.split("/")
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
    units = [r for r in records if r.row.citation_path == corpus_citation_path]
    if (
        len(units) != 1
        or attested_row.get("record_id") != units[0].row.record_id
        or attested_row.get("provision_file_sha256")
        != units[0].row.provision_file_sha256
    ):
        return None
    return publisher_heading_in_records(units[0], records)


# --------------------------------------------------------------------------
# The check
# --------------------------------------------------------------------------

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


def start_date_proof_texts(rule: Mapping[str, Any]) -> tuple[str, ...]:
    """The start-date proof evidence of ``rule``.

    Each evidence text of a rule-level proof atom of this rule with ``kind:
    effective_period``. Atoms of another kind and atoms of another rule are
    not start-date evidence. The ``path`` is not examined (module docstring).

    The atoms and their texts come from the proof validator's reader. It reads
    ``rules[].metadata.proof.atoms``, or ``rules[].proof.atoms`` when the rule
    has no ``metadata.proof``, and both ``source.excerpt`` and
    ``source.quote``; proof validation authenticates exactly those texts
    against the corpus. An ``excerpt`` anywhere else is not proof evidence.
    """

    return tuple(
        text
        for atom in rule_proof_atoms(rule)
        if str(atom.get("kind") or "").strip() == START_DATE_PROOF_KIND
        for _field, text in proof_source_evidence_texts(atom.get("source"))
    )


_LENIENT_ISO_DATE = re.compile(r"(\d{4})-(\d{1,2})-(\d{1,2})")


def _version_start_field(version: Mapping[str, Any]) -> str:
    """Name the stated field, including a duplicate alias pair."""

    fields = (name for name in ("effective_from", "from") if name in version)
    return "/".join(fields) or "effective_from"


def _version_start(version: Mapping[str, Any]) -> date | str | None:
    """The start of one version: a date, an unreadable text, or ``None``.

    ``from`` is a serde alias of ``effective_from`` at the CI engine pin;
    supplying both is a duplicate field, not a precedence rule. ``None``
    means that the version states no start: the compiler refuses a missing
    start rather than supplying a default. The engine also compiles
    a start without zero padding (``2025-10-1``), and YAML reads an unquoted
    timestamp as a ``datetime``; both are read as their calendar day. Any
    other non-null value is returned as text: the caller cannot show that it
    is a supported date.
    """

    if "effective_from" in version and "from" in version:
        return "duplicate effective_from/from fields"
    raw = version.get("effective_from", version.get("from"))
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


@dataclass(frozen=True)
class _StatedStart:
    """One stated start of an effective version, and where it stands."""

    rule: Mapping[str, Any]
    rule_index: int
    field: str
    start: date | str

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
                yield _StatedStart(rule, rule_index, field, start)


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
    """

    if (
        not is_manual_citation(corpus_citation_path)
        or evidence.amendment_context
        or text_prints_any_date(source_text)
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
