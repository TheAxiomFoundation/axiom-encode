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
_GERMAN_REFERENCE = (
    r"(?:,? ?(?:vorbehaltlich|abweichend von|mit Ausnahme)"
    r"(?: (?:von|der|des|dem|den|und|bis|sowie|oder|Abs(?:atz(?:es)?|\u00e4tzen?|\.)"
    r"|Art(?:ikel[ns]?|\.)|Nummern?|Nr\.|Satz(?:es)?|S\u00e4tzen?|Buchstaben?"
    r"|\u00a7\u00a7?|[a-z]|\d{1,3}[a-z]?)"
    r",?){1,25} )?"
)
_GERMAN_COMMENCEMENT = re.compile(
    rf"\b(?:tritt|treten)(?: |(?=,)){_GERMAN_REFERENCE}am (?P<day>\d{{1,2}})\. ?"
    rf"(?P<month>{'|'.join(_GERMAN_MONTHS)}) (?P<year>\d{{4}}) in Kraft\b"
)
_DANISH_COMMENCEMENT = re.compile(
    r"\btr\u00e6der i kraft den (?P<day>\d{1,2})\. ?"
    rf"(?P<month>{'|'.join(_DANISH_MONTHS)}) (?P<year>\d{{4}})(?!\d)"
)
_ENGLISH_COMMENCEMENT = re.compile(r"\b(?:comes? into force|takes? effect) on ")
# What takes the date away: before the verb in the same sentence a condition, a
# negation at the verb or of the subject, or the end of a rule as the subject;
# directly after the date a condition or another day, or in the same sentence
# another day from which the rule applies. "Unless otherwise provided"
# is no condition: the sentence states the day.
_REFERRED = (
    r"(?:(?:des|der|den|dem|von|the|provisions|of) )*(?:Abs|Art|Nummer|Nr|Satz"
    r"|S\u00e4tze|\u00a7|(?:sub)?(?:section|paragraph)|part|schedule|regulation)"
)
_NO_COMMENCEMENT_BEFORE = re.compile(
    r"\b(?:if|unless|whether|when|once|upon|provided that|in the event"
    r"|wenn|falls|sofern|sobald|solange|es sei denn|hvis|s\u00e5fremt|medmindre|forudsat)\b"
    r"|\b(?:day on which|until|before|after|kan (?:bestemme|fasts\u00e6tte))\b"
    r"|\b(?:der|som|which|that)\s*$"
    r"|\bom (?:loven|\u00a7[^,]*)\s*$"
    r"|(?:\b(?:not|never|no longer|cannot|would|may|might|could|ikke|aldrig)"
    r"|n['\u2019]t)(?: \w+)?\s*$"
    r"|^\W*(?:\w{1,3}\)\W*|\d+[a-z]? )*(?:no(?!\.)|none|neither|nothing|kein\w*|weder|ingen"
    r"|hverken)\b"
    r"|(?<!and )(?<!and the )\b(?:repeal|revocation|abolition|expiry|expiration"
    r"|termination|cessation)s? (?:of|by|made)\b"
    r"|(?<!und )(?<!und die )\b(?:Aufhebung|Streichung|Wegfall|Au\u00dferkrafttreten)(?:en)? (?:des|der|von)\b"
    r"|(?<!og )\boph\u00e6velsen? af\b"
    r"|^\W*(?:the |die )?(?:repeals?|revocations?|Aufhebung(?:en)?"
    r"|oph\u00e6velser?n?e?)\s*$"
    rf"|\b(?:vorbehaltlich|subject to) (?!{_REFERRED})",
    re.IGNORECASE,
)
_NO_COMMENCEMENT_AFTER = re.compile(
    r"[ ,(]*(?:(?:but|and|aber|jedoch|und|men|dog|og|only|nur|kun),? )*"
    r"(?:(?:if|unless|when|wenn|sofern|soweit|medmindre)\b"
    r"(?! otherwise\b| andet\b|[^.;]{0,60}\bnichts (?:anderes|Abweichendes)\b)"
    r"|(?:provided|once|upon|after|pending|nicht (?:aber|jedoch|vor)|as long as|contingent|conditional|or(?!, for)"
    r"|at the (?:earliest|latest)|no earlier|not (?:before|earlier)"
    r"|falls|oder|es sei denn|vorausgesetzt|fr\u00fchestens|sp\u00e4testens"
    r"|hvis|s\u00e5fremt|eller|forudsat|tidligst|senest)\b"
    rf"|(?:vorbehaltlich|subject to) (?!{_REFERRED}))"
    r"|.*\b(?:whichever|appl(?:y|ies)|ha(?:s|ve) effect|har (?:\w+ )?virkning"
    r"|finder (?:\w+ )?anvendelse|anzuwenden|anwendbar)\b",
    re.IGNORECASE,
)
# A sentence ends at a line of its own or before a capital, but not after an
# abbreviation ("U.S. Secretary", "Nr. 5") and not at a colon or a list mark.
_SENTENCE_BREAK = re.compile(
    r"\n|(?:(?<!\b[A-Z])(?<!\b\d)(?<!\b\d\d)(?<!\b(?i:nr|no))(?<!\b(?i:art|abs|stk|pkt))\.|[;!?]) "
    r"(?=[^\W\d_a-z\u00df-\u00ff]|[\u00a7\u201e])"
)
# Words in quotation marks are text that the act changes, not its own start.
_QUOTED = re.compile(
    r"\u201e[^\u201e\u201c\u201d]*(?:[\u201c\u201d]|$)"
    r"|\u201c[^\u201c\u201d]*(?:\u201d|$)|\u00bb[^\u00bb\u00ab]*(?:\u00ab|$)"
    r"|\"[^\"]*(?:\"|$)"
)
_NAMES_SUBJECT = re.compile(r"[^\W\d_]{2,}|\u00a7")
_COMMENCEMENT_VERB = re.compile(
    r"\b(?:comes? into force|takes? effect|in Kraft|i kraft)\b"
)
# How much text around a date is read for these words.
_BEFORE = 2000
_AFTER = 300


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


def prints_commencement(text: str, value: date, *, named: bool = False) -> bool:
    """Whether ``text`` states that something comes into force on ``value``.

    Reads the English, German and Danish verb with its own full date. A date
    that only another sentence or paragraph sets is not read, nor is a numeric
    date (its order differs between countries). With ``named`` the words before the
    verb must say what starts.
    """

    from axiom_encode.harness import start_date_evidence as dates

    text = unicodedata.normalize("NFC", text)
    # A paragraph that goes on in small letters continues its sentence.
    paragraphs = re.split(r"\n\s*\n(?!\s*[a-z\u00df-\u00ff])", text)
    folded = "\n".join(" ".join(paragraph.split()) for paragraph in paragraphs)
    ends: list[tuple[int, int]] = []
    for pattern, months in (
        (_GERMAN_COMMENCEMENT, _GERMAN_MONTHS),
        (_DANISH_COMMENCEMENT, _DANISH_MONTHS),
    ):
        for match in pattern.finditer(folded):
            stated = (
                int(match["year"]),
                months.index(match["month"]) + 1,
                int(match["day"]),
            )
            if stated == (value.year, value.month, value.day):
                ends.append((match.start(), match.end()))
    for match in _ENGLISH_COMMENCEMENT.finditer(folded):
        phrase = dates._EFFECTIVE_FULL_DATE.match(
            "effective " + folded[match.end() : match.end() + 60].removeprefix("the ")
        )
        if (
            phrase is not None
            and phrase["num_month"] is None
            and dates._phrase_states(phrase.group(), value)
        ):
            end = folded.index(phrase.group()[len("effective ") :], match.end())
            ends.append((match.start(), end + len(phrase.group()) - len("effective ")))
    quoted = [match.span() for match in _QUOTED.finditer(folded)] if ends else []
    for start, end in ends:
        before = _statement_before(folded, start)
        after = _SENTENCE_BREAK.split(folded[end : end + _AFTER])[0]
        if (
            _NO_COMMENCEMENT_BEFORE.search(before) is None
            and _NO_COMMENCEMENT_AFTER.match(after) is None
            and not any(opens < start < closes for opens, closes in quoted)
            and (not named or _NAMES_SUBJECT.search(before) is not None)
        ):
            return True
    return False


def _statement_before(text: str, start: int) -> str:
    """The words of the sentence before ``start``.

    A clause before a semicolon that has its own commencement verb is another
    statement ("Section 1 takes effect upon enactment; section 2 ...").
    """

    sentence = _SENTENCE_BREAK.split(text[max(0, start - _BEFORE) : start])[-1]
    earlier, _semicolon, last = sentence.rpartition(";")
    return last if _COMMENCEMENT_VERB.search(earlier) else sentence


def _year_window(phrase: str, value: date) -> bool:
    """A two-digit year ("3/1/26") is a year of this window, of no other century."""

    return f"{value.year:04d}" in phrase or 1950 <= value.year < 2050


def _opens(text: str, start: int) -> bool:
    before = text[max(0, start - _BEFORE) : start]
    if _STATEMENT_STARTS.search(before):
        # A lower-case word can be the rest of a sentence ("130% F.P.L. effective").
        return text[start].isupper() or _REVISED_BEFORE.search(before) is not None
    mark = _MARK_OPENS.search(before)
    if mark is not None:
        return (
            text[start].isupper()
            and _ENDS_BEFORE_MARK.search(before[: mark.start()]) is None
        )
    return (
        _CLAUSE_OPENS.search(before) is not None
        or _REVISED_BEFORE.search(before) is not None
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
        # An act with several starts: the quote must show the reader which one.
        named = len(_COMMENCEMENT_VERB.findall(page)) > 1
        if (
            path in starts.required_paths
            and prints_commencement(page, value)
            and any(prints_commencement(quote, value, named=named) for quote in quotes)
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
