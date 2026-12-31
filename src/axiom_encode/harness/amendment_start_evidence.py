"""The start dates that a unit's bound amendment documents support (#2212).

A run that binds amendment documents can date a rule by them, so its starts may
come from outside the unit. Before this module such a run accepted every date
but the scaffold. Now a start that has no basis of its own
(``start_date_evidence.start_basis``) needs one of two supports:

- the ``commencement_date`` of a bound document that targets the unit by its
  citation, or of the commencement section that it names (authenticated row
  metadata);
- an ``effective_period`` proof atom of the same version that quotes a bound
  document, or another manual page of the same publisher in the bound release,
  where the quote and the page's own text both print the date as an effective
  date (:func:`prints_effective_date`). In a bound document that is required for
  this unit and that no ``commencement_date`` speaks for, the quote may instead
  be a whole commencement sentence of the act, in English, German or Danish
  (:func:`prints_commencement`).

Known limits: the code sees that the page dates something by that day, not that
the day belongs to this rule, or that it is a start ("The waiver ended. Effective
01/31/2026"). An act that starts its articles on different days supports each of
these days. The proof names the text for a reader.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from typing import Any

from axiom_encode.corpus_resolver import (
    CorpusResolutionError,
    LocalCorpusRelease,
    resolve_local_corpus_source,
)
from axiom_encode.harness.amendment_timing import normalize_proof_location
from axiom_encode.harness.proof_validator import (
    proof_source_evidence_texts,
    rule_proof_atoms,
)

_ATOM_KIND = "effective_period"
_VERSION_INDEX = re.compile(r"versions\[(\d+)\](?:\.|$)")
_ISO_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# jurisdiction, document class and publisher ("us-az/manual/des").
_PUBLISHER_DEPTH = 3
_SCAFFOLD_START = date(1, 1, 1)

# "Effective" (or "for the benefit month of") must open its statement: with a
# capital at the start of a paragraph or after the end of a clause, or after "is",
# "shall be" or another plain form. After any other word the date is not read, so
# "no longer effective", "will not be effective" and "is repealed, effective" date
# no start. Many right headings ("Income Limits Effective October 1, 2025") are not
# read either: the strict side.
_CLAUSE_OPENS = re.compile(
    r"\b(?:is|are|was|were|becomes?|became|(?:shall|will) be)\s*$", re.IGNORECASE
)
_STATEMENT_STARTS = re.compile(r"(?:^|[.;:\u2022\u25cf\u25aa])\s*$")
# Publishers whose budget month is the month from which a benefit changes. In other
# States it is an earlier month: its income decides the benefit of a later one. An
# entry needs a review of the publisher's own pages, kept in
# docs/review-evidence/budget-month-publishers/<jurisdiction>-<publisher>.md.
BUDGET_MONTH_PUBLISHERS = frozenset({"us-az/manual/des"})
# Words of that later month. A notice that has one of them can use both months.
_BENEFIT = r"(?:payment|issuance|issue|allotment|benefit)s?"
_LATER_MONTH = re.compile(
    rf"\b{_BENEFIT}\W+months?\b"
    rf"|\bmonths?\s+of\s+(?:\w+\s+){{0,3}}{_BENEFIT}\b"
    r"|\bmonths?\s+(?:in\s+which|before|after|later)\b"
    r"|\bretrospective|\bprior[\s-]+month\b",
    re.IGNORECASE,
)
# The last part of the path of a row that can hold one piece of a document
# ("block-2", "page-1", "p-1").
_PIECE = re.compile(r"[a-z]+-\d+")
# The date line of a page: "last revised 03/23/2026; effective 03/01/2026".
_REVISED_BEFORE = re.compile(
    r"\blast revised \d{1,2}/\d{1,2}/\d{4};?\s*$", re.IGNORECASE
)

# The commencement sentences that count, and the places where one can begin. What
# is not certain is not read: the start then needs its ``commencement_date``.
_GERMAN_MONTHS = (
    "Januar Februar M\u00e4rz April Mai Juni Juli August September Oktober "
    "November Dezember"
).split()
_DANISH_MONTHS = (
    "januar februar marts april maj juni juli august september oktober "
    "november december"
).split()
_NUMBER = r"[1-9][0-9]*[a-z]?"
_GERMAN_PROVISION = (
    rf"(?:(?:Die )?Artikel|\u00a7|Absatz) {_NUMBER}(?:, {_NUMBER})*(?: und {_NUMBER})?"
    rf"(?: (?:Nummer|Nr\.) {_NUMBER})?"
)
_DANISH_PROVISION = rf"\u00a7 {_NUMBER}(?:, nr\. {_NUMBER},)?"
_ENGLISH_PROVISION = (
    rf"(?:Article|Section|Paragraph)s? {_NUMBER}(?:, {_NUMBER})*(?: and {_NUMBER})?"
)
_NUMBERED = rf"(?:Artikel|Article|Section|SEC\.|\u00a7) {_NUMBER}[.:]? "
_TITLE = (
    r"(?:Commencement|COMMENCEMENT|Effective [Dd]ate|EFFECTIVE DATE|Entry into force"
    r"|Inkrafttreten|Ikrafttr\u00e6den)[.:]? "
)
_ACT_OPENS = rf"^(?:(?:{_NUMBERED}|[1-9][0-9]*[.:]? )?{_TITLE}|{_NUMBERED})?"
# Inside an act: under a numbered commencement heading, or after a sentence that
# ends in a year or in "in Kraft". Any other full stop can belong to an
# abbreviation ("The repeal of 42 U.S.C. Section 9 takes effect on ...").
_PROVISION_OPENS = (
    rf"(?:{_ACT_OPENS}|(?<=[.\u2026] ){_NUMBERED}{_TITLE}"
    r"|(?<=[0-9]{4}\. )|(?<=Kraft\. ))"
)
_PARAGRAPH = r"(?:\([1-9][0-9]*\) |Stk\. [1-9][0-9]*\. )?"
# Marks that open one way and close another. A text with any other mark that
# Unicode names a quotation mark is not read, and neither is one with an apostrophe
# outside a word or with another sign that can stand for a quotation mark: these
# don't tell whether they open or close.
_QUOTES = {
    "\u201e": "\u201c\u201d",
    "\u201c": "\u201d",
    "\u00ab": "\u00bb",
    "\u00bb": "\u00ab",
}
_UNCLEAR_QUOTE = re.compile(
    r"(?<![^\W_])['\u2019]|['\u2019](?![^\W_])|,,|[`\u00b4\u2032\u2033\u300c-\u300f\uff07]"
)


@dataclass(frozen=True)
class AmendmentStarts:
    """What the bound amendment documents of a run offer for its starts."""

    # Citation path and authenticated text of each bound document.
    texts: tuple[tuple[str, str], ...] = ()
    commencement_dates: tuple[date, ...] = ()
    # The text of a page of the bound release, or None when it has none.
    page_text: Callable[[str], str | None] | None = None
    # The documents whose commencement sentences count: discovery requires them
    # for this unit, and no row metadata states a commencement date for them, for
    # a row below them, or for a document that names them (or a row below them) as
    # its commencement section.
    sentence_paths: frozenset[str] = frozenset()

    def text_of(self, citation_path: str, unit_paths: Sequence[str]) -> str | None:
        """The text that a proof may quote for a start, or ``None``.

        A bound document, or another manual page of the unit's publisher. The
        unit itself, or the stored parent of a slice, is read by the ordinary
        bases only.
        """

        if citation_path in unit_paths:
            return None
        for path, text in self.texts:
            if path == citation_path and text.strip():
                return text
        manuals = citation_path.split("/")[:_PUBLISHER_DEPTH]
        if (
            self.page_text is None
            or manuals[1:2] != ["manual"]
            or not any(
                path.split("/")[:_PUBLISHER_DEPTH] == manuals for path in unit_paths
            )
        ):
            return None
        return self.page_text(citation_path)

    def budget_month_starts(self, citation_path: str, page: str) -> bool:
        """Whether the budget month of this notice is the month of the benefit.

        Only for a publisher of the reviewed list, and only when no other row of
        the notice names a later month (:func:`prints_effective_date` reads the
        cited one). A notice that can't be read whole does not count.
        """

        parts = citation_path.split("/")
        if "/".join(parts[:_PUBLISHER_DEPTH]) not in BUDGET_MONTH_PUBLISHERS:
            return False
        if self.page_text is None:
            return False
        rows_above = [
            text
            for depth in range(_PUBLISHER_DEPTH + 1, len(parts))
            if (text := self.page_text("/".join(parts[:depth]))) is not None
        ]
        if not rows_above:
            return _PIECE.fullmatch(parts[-1]) is None
        return _fold(page) in _fold(rows_above[0]) and not any(
            _LATER_MONTH.search(text) for text in rows_above
        )


def release_page_text(release: object, citation_path: str) -> str | None:
    """The text of one page of the bound corpus release, or ``None``."""

    if not isinstance(release, LocalCorpusRelease):
        return None
    try:
        return resolve_local_corpus_source(citation_path, release).body
    except (CorpusResolutionError, OSError, TypeError, ValueError):
        return None


def amendment_starts(
    documents: Sequence[object],
    texts: Mapping[str, str],
    page_text: Callable[[str], str | None] | None,
) -> AmendmentStarts:
    """Collect the evidence of the run's bound amendment documents.

    Discovery also binds other provisions of the same act, and documents that
    match by name only. Their ``commencement_date`` can date another provision,
    so it counts only for a document that targets this unit by its citation, or
    for the commencement section that such a document names.
    """

    found = dict(texts)
    commencement: list[date] = []
    required_paths: set[str] = set()
    dated_paths: set[str] = set()
    for document in documents:
        path = str(getattr(document, "citation_path", "") or "").strip(" /")
        body = getattr(document, "body", None)
        if path and isinstance(body, str) and body.strip():
            found.setdefault(path, body)
        metadata = getattr(document, "metadata", None)
        value = (
            metadata.get("commencement_date")
            if isinstance(metadata, Mapping)
            and getattr(document, "required_for_target", False)
            and getattr(document, "match_tier", None) != "name"
            else None
        )
        if (
            getattr(document, "required_for_target", False)
            and getattr(document, "match_tier", None) != "name"
        ):
            required_paths.add(path)
            if value:
                section = str(metadata.get("commencement_citation_path") or "")
                dated_paths |= {path, section.strip(" /")}
        if isinstance(value, date):
            value = value.isoformat()
        if isinstance(value, str) and _ISO_DATE.fullmatch(value.strip()):
            try:
                commencement.append(date.fromisoformat(value.strip()))
            except ValueError:
                pass
    return AmendmentStarts(
        tuple(sorted(found.items())),
        tuple(sorted(set(commencement))),
        page_text,
        frozenset(
            path
            for path in required_paths
            if not any(f"{dated}/".startswith(f"{path}/") for dated in dated_paths)
        ),
    )


def prints_effective_date(
    text: str, value: date, *, budget_month: bool = False
) -> bool:
    """Whether ``text`` prints ``value`` as the day something is effective.

    "Effective" directly before the full date (``effective_date_phrases``), or
    for the first day of a month ``effective 03/2026``, ``benefit month of
    03/2026 and ongoing`` and, with ``budget_month``, ``effective for the budget
    month of 03/2026 and ongoing``. The words must open their clause. A printed
    date without them ("updated as of 03/23/2026") dates no start.

    A budget month can be the month whose income counts for a later benefit. So
    the caller says whether this notice uses the word for the month of the benefit
    (:meth:`AmendmentStarts.budget_month_starts`), and the form is not read in a
    text that names a later month.
    """

    from axiom_encode.harness import start_date_evidence as dates

    budget_month = budget_month and not _LATER_MONTH.search(text)
    for paragraph in re.split(r"\n\s*\n", text):
        folded = " ".join(paragraph.split())
        for match in dates._EFFECTIVE_FULL_DATE.finditer(folded):
            if (
                _opens(folded, match.start())
                and dates._phrase_states(match.group(), value)
                and _year_window(match.group(), value)
            ):
                return True
        if value.day == 1:
            name = dates._month_alternatives(value.month)
            month = (
                rf"(?:0?{value.month}/{value.year:04d}(?![\d/-])"
                rf"|(?-i:{name}),? {value.year:04d}(?!\d))"
            )
            for match in re.finditer(
                rf"\b(?:effective(?: dates?)? ?:? ?(?:(?:in|with|for) )?"
                rf"(?:the month of )?{month}"
                rf"|(?:for (?:the )?)?benefit month (?:of )?{month} and ongoing\b"
                rf"|effective for the budget month of {month} and ongoing"
                r"(?=[.,;:]|$)(?P<budget_month>))",
                folded,
                re.IGNORECASE,
            ):
                if match["budget_month"] is not None and not budget_month:
                    continue
                if _opens(folded, match.start()):
                    return True
    return False


def _fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _without_quotations(text: str) -> str | None:
    """``text`` with "\u2026" for each quotation, or ``None`` if they can't be told."""

    if _UNCLEAR_QUOTE.search(text):
        return None
    parts = []
    closing: list[str] = []
    for char in text:
        if closing and char in closing[-1]:
            closing.pop()
        elif char in _QUOTES:
            if not closing:
                parts.append("\u2026")
            closing.append(_QUOTES[char])
        elif char != "\u2019" and "QUOTATION MARK" in unicodedata.name(char, ""):
            return None
        elif not closing:
            parts.append(char)
    return None if closing else "".join(parts)


def prints_commencement(
    text: str, value: date, *, quotes: Sequence[str] | None = None
) -> bool:
    """Whether the act states in a whole sentence of its own that it starts then.

    The subject is a numbered provision. "This Act" counts only when the text
    holds nothing but this sentence and its heading: any further text can start
    a provision on another day. A proof quotes the whole sentence: alone, with its
    paragraph number, or with its whole heading.
    """

    from axiom_encode.harness import start_date_evidence as dates

    page = _without_quotations(_fold(text))
    if page is None:
        return False
    day = str(value.day)
    year = f"{value.year:04d}"
    month = dates._month_alternatives(value.month)
    suffix = (
        "th"
        if 11 <= value.day <= 13
        else {1: "st", 2: "nd", 3: "rd"}.get(value.day % 10, "th")
    )
    ordinal = rf"{day}(?:{suffix})?"

    def sentence(german: str, danish: str, english: str) -> str:
        return (
            rf"(?P<body>(?:(?:{german}) (?:tritt|treten) "
            rf"am {day}\. {_GERMAN_MONTHS[value.month - 1]} {year} in Kraft"
            rf"|(?:{danish}) tr\u00e6der i kraft "
            rf"den {day}\. {_DANISH_MONTHS[value.month - 1]} {year}"
            rf"|(?:{english}) (?:comes? into force|takes? effect) on "
            rf"(?:{value.isoformat()}|(?:the )?{ordinal} (?:day of )?{month} {year}"
            rf"|{month} {ordinal},? {year}))\.)"
        )

    act = sentence("(?:Dieses|Das) Gesetz", "Loven", "This (?:[Aa]ct|[Ll]aw)")
    provision = sentence(_GERMAN_PROVISION, _DANISH_PROVISION, _ENGLISH_PROVISION)
    excerpts = None if quotes is None else [_fold(quote) for quote in quotes]
    return any(
        excerpts is None
        or any(
            quote in (match["body"], match["numbered"], match.group())
            for quote in excerpts
        )
        for pattern in (
            rf"{_ACT_OPENS}(?P<numbered>{act})$",
            rf"{_PROVISION_OPENS}(?P<numbered>{_PARAGRAPH}{provision})(?= |$)",
        )
        for match in re.finditer(pattern, page)
    )


def _year_window(phrase: str, value: date) -> bool:
    """A two-digit year ("3/1/26") is a year of this window, of no other century."""

    return f"{value.year:04d}" in phrase or 1950 <= value.year < 2050


def _opens(text: str, start: int) -> bool:
    # The words before it fit in this window (the text has single spaces).
    window = max(0, start - 40)
    if _REVISED_BEFORE.search(text, window, start):
        return True
    if _STATEMENT_STARTS.search(text, window, start):
        # A lower-case word can be the rest of a sentence ("130% F.P.L. effective").
        return text[start].isupper()
    return _CLAUSE_OPENS.search(text, window, start) is not None


def amendment_start_supported(
    starts: AmendmentStarts | None,
    rule: object,
    *,
    field: str,
    start: str,
    unit_paths: Sequence[str],
) -> bool:
    """Whether the bound documents support ``start`` of the version ``field``."""

    if starts is None or not _ISO_DATE.fullmatch(start):
        return False
    try:
        value = date.fromisoformat(start)
    except ValueError:
        return False
    if value == _SCAFFOLD_START:
        return False
    if value in starts.commencement_dates:
        return True
    if not isinstance(rule, Mapping):
        return False
    for atom in rule_proof_atoms(rule):
        if str(atom.get("kind") or "").strip() != _ATOM_KIND:
            continue
        source = atom.get("source")
        path = (
            source.get("corpus_citation_path") if isinstance(source, Mapping) else None
        )
        if not isinstance(path, str) or not _names_version(atom, rule, field):
            continue
        path = path.strip()
        page = starts.text_of(path, unit_paths)
        if page is None:
            continue
        quotes = [text for _name, text in proof_source_evidence_texts(source)]
        # The page itself too: a quote can cut "no longer" or "if" away.
        budget_month = starts.budget_month_starts(path, page)
        if prints_effective_date(page, value, budget_month=budget_month) and any(
            prints_effective_date(quote, value, budget_month=budget_month)
            for quote in quotes
        ):
            return True
        if path in starts.sentence_paths and prints_commencement(
            page, value, quotes=quotes
        ):
            return True
    return False


def _names_version(
    atom: Mapping[str, Any], rule: Mapping[str, Any], field: str
) -> bool:
    """Whether the atom proves the start of the version of ``field``.

    An atom without a version index proves the start of a rule that has one
    version only.
    """

    location = normalize_proof_location(str(atom.get("path") or ""))
    if location.rpartition(".")[2] in {"effective_to", "to"}:
        return False
    named = _VERSION_INDEX.match(location)
    version = _VERSION_INDEX.match(field)
    if named is not None:
        return version is not None and named.group(1) == version.group(1)
    versions = rule.get("versions")
    return not isinstance(versions, list) or len(versions) <= 1
