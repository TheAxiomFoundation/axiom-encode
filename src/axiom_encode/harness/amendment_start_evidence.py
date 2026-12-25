"""The start dates that a unit's bound amendment documents support (#2212).

A run that binds amendment documents can date a rule by them, so its starts may
come from outside the unit. Before this module such a run accepted every date
but the scaffold. Now a start that has no basis of its own
(``start_date_evidence.start_basis``) needs one of two supports:

- the ``commencement_date`` of a bound document that targets the unit by its
  citation (authenticated row metadata);
- an ``effective_period`` proof atom of the same version that quotes a bound
  document, or another manual page of the same publisher in the bound release,
  where the quote and the page's own text both print the date as an effective
  date (:func:`prints_effective_date`). In a bound document that is required for
  this unit, both may instead state that the text comes into force on that date,
  in English, German or Danish (:func:`prints_commencement`).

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
# Also a bracket, a table cell, a list mark or bold type, but not after a word
# that ends something in the same statement ("Discontinued (Effective 03/01/2026)").
_MARK_OPENS = re.compile(
    r"(?:[(\[|\u25e6\u25a0]|(?:^|\s)(?:[-\u2013\u2014*]|\(?\d{1,2}\))|\*\*)\s*$"
)
_ENDS_BEFORE_MARK = re.compile(
    r"\b(?:not|never|no longer|until|end(?:s|ed|ing)?|ceas(?:es?|ed|ing)"
    r"|clos(?:es?|ed|ing)|obsolete|(?:repeal|discontinu|expir|terminat|delet|remov"
    r"|suspend|withdr|rescind|rescission|revo[ck]|supersed|eliminat|abolish)\w*)\b"
    r"(?:[^.;:]*|\W*)$",
    re.IGNORECASE,
)
# The date line of a page: "last revised 03/23/2026; effective 03/01/2026".
_REVISED_BEFORE = re.compile(
    r"\blast revised \d{1,2}/\d{1,2}/\d{4};?\s*$", re.IGNORECASE
)

# "tritt ... am 1. Januar 2025 in Kraft", "traeder i kraft den 1. januar 2026" and
# "comes into force on 1 January 2026". The date stands directly at its verb.
# Between the German verb and the date only a reference to another provision may
# stand ("vorbehaltlich des Absatzes 2"): the act states the date itself. Any
# other word there ("nicht", "fruehestens", a subject) is not read.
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
    rf"(?:(?:Die )?Artikel|§|Absatz) {_NUMBER}(?:, {_NUMBER})*(?: und {_NUMBER})?"
    rf"(?: (?:Nummer|Nr\.) {_NUMBER})?"
)
_GERMAN_REFERENCE = (
    rf"(?:vorbehaltlich des (?:Absatzes|§) {_NUMBER}"
    rf"|abweichend von Absatz {_NUMBER}(?: Satz {_NUMBER})?"
    rf"|mit Ausnahme der Nummern {_NUMBER} bis {_NUMBER}(?:, {_NUMBER})*(?: und {_NUMBER})?"
    rf"|mit Ausnahme von Artikel {_NUMBER} Nummer {_NUMBER} Buchstabe [a-z])"
)
_DANISH_PROVISION = rf"§ {_NUMBER}(?:, nr\. {_NUMBER},)?"
_ENGLISH_PROVISION = (
    rf"(?:Article|Section|Paragraph)s? {_NUMBER}(?:, {_NUMBER})*(?: and {_NUMBER})?"
)
_ENGLISH_REFERENCE = rf"subject to (?:article|section|paragraph) {_NUMBER}"
_COMMENCEMENT_VERB = re.compile(
    r"\b(?:comes? into force|takes? effect|in Kraft|i kraft)\b"
)
# Hide entire quotations, including internal sentence boundaries. A marker
# keeps the words on either side from joining into a new sentence.
_QUOTE_PAIRS = {
    "„": "“”",
    "‚": "‘’",
    "“": "”",
    "‘": "’",
    "«": "»",
    "»": "«",
    "❝": "❞",
    "❛": "❜",
    "〝": "〞〟",
    "＂": "＂",
    "＇": "＇",
    "‹": "›",
    "›": "‹",
    '"': '"',
    "'": "'",
    "「": "」",
    "『": "』",
}


@dataclass(frozen=True)
class AmendmentStarts:
    """What the bound amendment documents of a run offer for its starts."""

    # Citation path and authenticated text of each bound document.
    texts: tuple[tuple[str, str], ...] = ()
    commencement_dates: tuple[date, ...] = ()
    # The text of a page of the bound release, or None when it has none.
    page_text: Callable[[str], str | None] | None = None
    # The bound documents that discovery requires for this unit: an act that
    # targets the unit, and the section that holds its commencement.
    required_paths: frozenset[str] = frozenset()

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


def release_page_text(release: object, citation_path: str) -> str | None:
    """The text of one page of the bound corpus release, or ``None``."""

    if not isinstance(release, LocalCorpusRelease):
        return None
    try:
        return resolve_local_corpus_source(citation_path, release).body
    except (CorpusResolutionError, OSError, TypeError, ValueError):
        return None


def amendment_starts(
    target_citation_path: str,
    documents: Sequence[object],
    texts: Mapping[str, str],
    page_text: Callable[[str], str | None] | None,
) -> AmendmentStarts:
    """Collect the evidence of the run's bound amendment documents.

    Discovery also binds other provisions of the same act, and documents that
    match by name only. Their ``commencement_date`` can date another provision,
    so it counts only for a document that targets this unit by its citation. The
    commencement section of such a document may be required too.
    Its text can state a date even if its own targets do not include the unit.
    """

    from axiom_encode.harness.evals import _amendment_targets_provision

    found = dict(texts)
    required_paths: set[str] = set()
    commencement: list[date] = []
    for document in documents:
        path = str(getattr(document, "citation_path", "") or "").strip(" /")
        body = getattr(document, "body", None)
        if path and isinstance(body, str) and body.strip():
            found.setdefault(path, body)
        if (
            not getattr(document, "required_for_target", False)
            or getattr(document, "match_tier", None) == "name"
        ):
            continue
        required_paths.add(path)
        metadata = getattr(document, "metadata", None)
        value = (
            metadata.get("commencement_date")
            if isinstance(metadata, Mapping)
            and _amendment_targets_provision(metadata, target_citation_path)
            else None
        )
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
        frozenset(required_paths),
    )


def prints_effective_date(text: str, value: date) -> bool:
    """Whether ``text`` prints ``value`` as the day something is effective.

    "Effective" directly before the full date (``effective_date_phrases``), or
    for the first day of a month ``effective 03/2026`` and ``benefit month of
    03/2026 and ongoing``. The words must open their clause. A printed date
    without them ("updated as of 03/23/2026") dates no start.
    """

    from axiom_encode.harness import start_date_evidence as dates

    for paragraph in re.split(r"\n\s*\n", text):
        folded = " ".join(paragraph.split())
        folded = re.sub(r"(?i)\b(effective) on and after\b", r"\1 on", folded)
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
                rf"|(?:for (?:the )?)?benefit month (?:of )?{month} and ongoing\b)",
                folded,
                re.IGNORECASE,
            ):
                if _opens(folded, match.start()):
                    return True
    return False


def _fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).split())


def _outside_quotes(text: str) -> str:
    parts = []
    closing: list[str] = []
    for i, char in enumerate(text):
        apostrophe = (
            char in "'’"
            and i
            and text[i - 1].isalnum()
            and text[i + 1 : i + 2].isalnum()
        )
        if closing and char in closing[-1] and not apostrophe:
            closing.pop()
            continue
        if char in _QUOTE_PAIRS and not apostrophe:
            if not closing:
                parts.append("…")
            closing.append(_QUOTE_PAIRS[char])
        if not closing:
            parts.append(char)
    return "".join(parts)


def prints_commencement(
    text: str, value: date, *, quotes: Sequence[str] | None = None
) -> bool:
    """Match a complete sentence at its unquoted occurrence in the act.

    A proof may omit the paragraph label, but must include the subject and
    final stop. Multiple starts require a numbered provision as the subject.
    """
    from axiom_encode.harness import start_date_evidence as dates

    page = _outside_quotes(_fold(text))
    named = len(_COMMENCEMENT_VERB.findall(page)) > 1
    german = _GERMAN_PROVISION
    danish = _DANISH_PROVISION
    english = _ENGLISH_PROVISION
    if not named:
        german += r"|(?:Dieses|Das) Gesetz"
        danish += r"|Loven"
        english += r"|This (?:Act|Law|act|law)"

    day = rf"0?{value.day}" if value.day < 10 else str(value.day)
    year = f"{value.year:04d}"
    month = dates._month_alternatives(value.month)
    suffix = (
        "th"
        if 11 <= value.day <= 13
        else {1: "st", 2: "nd", 3: "rd"}.get(value.day % 10, "th")
    )
    ordinal = rf"{day}(?:{suffix})?"
    forms = (
        rf"(?:{german}) (?:tritt|treten)(?:,? {_GERMAN_REFERENCE},?)? "
        rf"am {day}\. {_GERMAN_MONTHS[value.month - 1]} {year} in Kraft",
        rf"(?:{danish}) træder i kraft den {day}\. {_DANISH_MONTHS[value.month - 1]} {year}",
        rf"(?:{english}) (?:comes? into force|takes? effect)(?:,? {_ENGLISH_REFERENCE},?)? on "
        rf"(?:{value.isoformat()}|(?:the )?{ordinal} (?:day of )?{month} {year}|{month} {ordinal},? {year})",
    )
    excerpts = None if quotes is None else {_fold(quote) for quote in quotes}
    for form in forms:
        sentence = rf"(?:^|(?<=\. ))(?:\([1-9][0-9]*\) )?(?P<body>{form}\.)(?= |$)"
        for match in re.finditer(sentence, page):
            if (
                excerpts is None
                or match.group() in excerpts
                or match["body"] in excerpts
            ):
                return True
    return False


def _year_window(phrase: str, value: date) -> bool:
    """A two-digit year ("3/1/26") is a year of this window, of no other century."""

    return f"{value.year:04d}" in phrase or 1950 <= value.year < 2050


def _opens(text: str, start: int) -> bool:
    # On folded text a list mark is a single token. Check it locally,
    # but inspect the entire preceding statement for a repeal.
    end = start - 1 if start and text[start - 1] == " " else start
    token = max(0, text.rfind(" ", 0, end))
    if _STATEMENT_STARTS.search(text, max(0, end - 1), start):
        # A lower-case word can be the rest of a sentence ("130% F.P.L. effective").
        return (
            text[start].isupper() or _REVISED_BEFORE.search(text, 0, start) is not None
        )
    mark = _MARK_OPENS.search(text, token, start)
    if mark is not None:
        return (
            text[start].isupper()
            and _ENDS_BEFORE_MARK.search(text, 0, mark.start()) is None
        )
    return (
        _CLAUSE_OPENS.search(text, 0, start) is not None
        or _REVISED_BEFORE.search(text, 0, start) is not None
    )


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
        if prints_effective_date(page, value) and any(
            prints_effective_date(quote, value) for quote in quotes
        ):
            return True
        if path in starts.required_paths and prints_commencement(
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
