"""Reviewed pages whose printed years only belong to the names of Acts.

A unit text that prints a year states a date, so a new candidate may not take
the corpus snapshot as its start. The year in "built under Section 202 of the
Housing Act of 1959" starts nothing, but no word test can tell it from "With
passage of the ... Act of 2008, the old criteria were eliminated". Readers can.

A record is about one page and one exact text. It names every such year with its
place and the name of the Act. ``scripts/act_year_record.py`` writes it from the
verdict files of two or more independent readers. No person types one.

The code still checks what it can, each time that it uses a record
(:func:`year_problems`): the text has the recorded digest, each year ends the
name of an Act, and no word that dates something (:data:`_DATING_WORDS`) stands
close to that name. A year that no record names stays a printed date, and so do
a month, a day, a fiscal year and a range of years.

A record stands in the jurisdiction repository, in
``unit-classification/act-years/<document>.json``. It lands before the module that
uses it. A wrong record is withdrawn with a reason; it is never deleted or edited
(:func:`change_issues`, :func:`module_issues`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

from axiom_encode import reviewed_unit_rows as rows
from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check
from axiom_encode.corpus_resolver import require_canonical_corpus_citation_path
from axiom_encode.dating_words import CAN_DATE_WORDS

logger = logging.getLogger(__name__)

SCHEMA = "axiom-encode/act-year-pages/v1"
#: The one folder of these files, below that of the duty rows.
ACT_YEARS_ROOT = f"{rows.CLASSIFICATION_ROOT}/act-years"
#: The one verdict that opens a page: every year only belongs to an Act's name.
NAME_ONLY = "NAME_ONLY"
STARTS_A_RULE = "STARTS_A_RULE"
NOT_SURE = "NOT_SURE"
VERDICTS = (NAME_ONLY, STARTS_A_RULE, NOT_SURE)
HIGH = "high"
CONFIDENCES = (HIGH, "medium", "low")
MINIMUM_READERS = 2
#: How far from the Act's name a dating word refuses the record, in characters.
DATING_WORD_REACH = 60

_SHA256 = re.compile(r"[0-9a-f]{64}")
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}", re.ASCII)
_YEAR = re.compile(r"(?:19|20)\d{2}", re.ASCII)
# "Housing Act of 1959", "Food Stamp Act Amendments of 1980", "WIA of 1998" and
# the "W I A of 1998" of a scanned page. Only a listed acronym counts: "FFY of 2009",
# "MARCH of 2009" and "COLA of 2009" are none. A name has capitalized and joining
# words only: "limit was cut in the Food Act of 1977" is no name.
_ACT_ACRONYMS = (
    "ACA ADA ARPA ARRA BBA BIPA CARA CHIPRA COBRA DRA FFCRA FLSA FMLA IIRIRA INA "
    "JTPA MIPPA OBRA PRWORA TEFRA TWWIIA WIA WIOA"
).split()
_ACRONYM = "|".join(r"\s?".join(name) for name in _ACT_ACRONYMS)
_CAPITAL_WORD = r"[A-Z][\w.,'\u2019&()-]*"
_JOINING_WORD = r"(?:and|or|of|for|from|the|in|on|to|with|&)"
_ACT_NAME = re.compile(
    rf"(?P<words>(?:{_CAPITAL_WORD}\s+(?:{_JOINING_WORD}\s+)*)*)"
    rf"(?:(?:Acts?|ACTS?)(?:\s+\([A-Z]+\))?|Amendments?|AMENDMENTS?|{_ACRONYM})"
    r"\s+of\s+(?:19|20)\d{2}"
)
# The words of a name that stand in front of the part that a reader copied.
_NAME_GOES_BACK = re.compile(rf"(?:{_CAPITAL_WORD}\s+(?:{_JOINING_WORD}\s+)*)+\Z")
#: No name is longer; a bound for the search backwards.
_LONGEST_NAME = 300
# A range ("Act of 1998-99", "of 1998 to '99"), a list ("of 1977, 78 and 79") or a
# longer number behind the year. "of 1959, 12 U.S.C. 1701" cites a title of the Code.
_YEAR_GOES_ON = re.compile(
    r"\d|\.\d|\s?[-/\u2010-\u2015\u2212]\s?\d|"
    r"(?:\s*,)?\s*(?:\b(?:and|or|to|through|thru)\b|&|,)\s*"
    r"(?:['\u2018\u2019]\d\d|\d\d(?!\s*(?:C\.?\s?F\.?\s?R|U\.?\s?S|Stat)))(?!\d)",
    re.IGNORECASE,
)
# Words that can make the Act the start, the end or the change of a rule. "Through"
# mostly names a way ("eligible through a program under the W I A of 1998"), "one
# of the following" is a list, and "as amended" behind a name belongs to it.
_NO_DATING_WORDS = {"through", "thru", r"amend\w*"}
_DATING_WORDS = re.compile(
    r"\b(?:"
    + "|".join(word for word in CAN_DATE_WORDS if word not in _NO_DATING_WORDS)
    + r"|(?<!\bas\s)amend\w*|amend\w*\s+(?:by|in|under|with)|(?<!\bthe\s)following|"
    r"formerly|old|eliminat\w*|remov\w*|"
    r"reduc\w*|discontinu\w*|supersed\w*|lower(?:s|ed|ing)|modif\w*|abolish\w*|"
    r"introduc\w*|result\s+of|pre|post|implement\w*|exten(?:d|s)\w*|expan[ds]\w*|"
    r"suspen[ds]\w*|restor\w*|laps\w*|delet\w*|institut(?:ed|ing)|substitut\w*|"
    r"cut(?:s|ting)?|drop(?:s|ped|ping)?|struck|away\s+with|first\s+year)\b",
    re.IGNORECASE,
)

# Words of common names that date nothing there, in the spelling of a name only. The
# text ends in front of "Act", so "Adoptions" at the end belongs to a name.
_WORDS_OF_NAMES = re.compile(
    r"\bDeficit\s+Reduction\b|\bHead\s+Start\b|"
    r"\b(?:Increasing\s+)?Adoptions?(?=\s+(?:and\s+Safe|Assistance)\b|\s+\Z)"
)

_FILE_FIELDS = {"schema", "document", "pages"}
_PAGE_FIELDS = {
    "citation_path",
    "source_text_sha256",
    "act_years",
    "evidence",
    "withdrawn",
}
_YEAR_FIELDS = {"physical_start", "text", "act"}
_EVIDENCE_FIELDS = {"packet_sha256", "planted_pages", "readers"}
_READER_FIELDS = {"model", "date", "verdict", "confidence", "verdict_file_sha256"}


CHECK_CHANGE = declare_check(
    "act-year-pages:change",
    title="Reviewed Act-year record deleted, edited or malformed",
    requires=(
        "A change to `unit-classification/act-years/` keeps every record of the "
        "base: it adds records, or it withdraws one. Each file can be read, and a "
        "page has its records in one file."
    ),
    why=(
        "A signed module does not name the record that opened its start date. A "
        "deleted or edited record would hide that the start lost its proof."
    ),
    fix=(
        "Restore the record. To correct a wrong reading set `withdrawn` to the "
        "reason; for a new text of the page add a new record."
    ),
    cause="infra",
    gate="guard-generated",
    site="axiom_encode/act_year_pages.py:change_issues",
)
CHECK_MODULE = declare_check(
    "act-year-pages:module",
    title="Changed module relies on an unlanded or withdrawn Act-year record",
    requires=(
        "A changed module comes after the Act-year record of its page. After a "
        "withdrawal each of its starts has a basis without that record."
    ),
    why=(
        "The record is the only proof that a printed year starts no rule. A "
        "change that brings the module and its proof together has no reviewed "
        "proof."
    ),
    fix=(
        "Land the change of the records first, then the module. For a withdrawn "
        "record encode the page again with a start that the page states."
    ),
    cause="encoder_output",
    gate="guard-generated",
    site="axiom_encode/act_year_pages.py:module_issues",
)


class ActYearRecordError(ValueError):
    """A record, or a file of records, that cannot be used."""


def scanned_text(source_text: str) -> str:
    """The text that a digest covers and whose characters an offset counts."""

    return source_text.strip()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ActYear:
    """One printed year, at its place, and the name of the Act that it ends."""

    physical_start: int
    text: str
    act: str

    @property
    def end(self) -> int:
        return self.physical_start + len(self.text)


@dataclass(frozen=True)
class ActYearPage:
    citation_path: str
    source_text_sha256: str
    act_years: tuple[ActYear, ...]
    withdrawn: str | None = None
    raw: Mapping[str, Any] = field(repr=False, compare=False, default_factory=dict)

    @property
    def key(self) -> tuple[str, str]:
        return self.citation_path, self.source_text_sha256

    def without_years(self, source_text: str) -> str:
        """``source_text`` with the recorded years blanked.

        The text comes back unchanged when the record does not hold for it: it
        is another text, the record is withdrawn, or the code refuses a year.
        """

        text = scanned_text(source_text)
        if (
            self.withdrawn is not None
            or text_sha256(text) != self.source_text_sha256
            or year_problems(text, self.act_years)
        ):
            return source_text
        for year in self.act_years:
            text = text[: year.physical_start] + "#" * len(year.text) + text[year.end :]
        return text


def _readings(part: str) -> tuple[str, ...]:
    """``part``, and ``part`` with the words whole that a line or a mark breaks.

    "Effec-" at the end of a line, a soft hyphen in a word and "_Effective_" hide
    a word. Both are read, because "pre-" at the end of a line is a word itself.
    """

    whole = re.sub(r"\u00ad\s*|(?<=\w)[-\u2010]\s*\n\s*(?=\w)", "", part)
    return part, whole.replace("_", " ")


def year_problems(text: str, years: Iterable[ActYear]) -> list[str]:
    """Why the code refuses recorded years, whatever the readers said."""

    problems = []
    for year in years:
        begin = year.end - len(year.act)
        if (
            begin < 0
            or text[begin : year.end] != year.act
            or text[year.physical_start : year.end] != year.text
            or not year.act.endswith(year.text)
        ):
            problems.append(f"`{year.act}` does not stand at {year.physical_start}")
            continue
        name = _ACT_NAME.fullmatch(year.act)
        if name is None or (begin and re.match(r"\w", text[begin - 1])):
            problems.append(f"`{year.act}` is not the name of an Act and its year")
        if _YEAR_GOES_ON.match(text, year.end):
            problems.append(f"the year of `{year.act}` goes on behind it")
        # The name may begin before the copied part, so the reach counts from there.
        lead = _NAME_GOES_BACK.search(text[max(0, begin - _LONGEST_NAME) : begin])
        first = begin - len(lead.group()) if lead else begin
        name_words = begin + len(name["words"] if name else year.act)
        near = (
            _WORDS_OF_NAMES.sub(
                "#", text[max(0, first - DATING_WORD_REACH) : name_words]
            ),
            text[year.end : year.end + DATING_WORD_REACH],
        )
        for part in near:
            words = (_DATING_WORDS.search(reading) for reading in _readings(part))
            word = next((word for word in words if word is not None), None)
            if word is not None:
                problems.append(
                    f"`{' '.join(word.group().split())}` stands next to `{year.act}`"
                )
    return problems


# -- the file -------------------------------------------------------------------


def _require(condition: object, message: str) -> None:
    if not condition:
        raise ActYearRecordError(message)


def _fields(value: object, expected: set[str], label: str) -> dict[str, Any]:
    if not isinstance(value, dict) or set(value) != expected:
        raise ActYearRecordError(f"{label} must have exactly {sorted(expected)}")
    return value


def _line(value: object, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or "\n" in value
    ):
        raise ActYearRecordError(f"{label} must be one non-empty trimmed line")
    return value


def _digest(value: object, label: str) -> str:
    if not isinstance(value, str) or _SHA256.fullmatch(value) is None:
        raise ActYearRecordError(f"{label} must be a lowercase sha256")
    return value


def check_day(value: object, label: str) -> str:
    try:
        if isinstance(value, str) and _DATE.fullmatch(value):
            date.fromisoformat(value)
            return value
    except ValueError:
        pass
    raise ActYearRecordError(f"{label} must be a date YYYY-MM-DD")


def _parse_evidence(value: object, label: str) -> None:
    evidence = _fields(value, _EVIDENCE_FIELDS, label)
    _digest(evidence["packet_sha256"], f"{label}.packet_sha256")
    planted = evidence["planted_pages"]
    _require(
        type(planted) is int and planted >= 1,
        f"{label}.planted_pages: each reader needs a planted page",
    )
    readers = evidence["readers"]
    _require(
        isinstance(readers, list) and len(readers) >= MINIMUM_READERS,
        f"{label}.readers needs {MINIMUM_READERS} readers",
    )
    files = set()
    for index, item in enumerate(readers):
        name = f"{label}.readers[{index}]"
        reader = _fields(item, _READER_FIELDS, name)
        _line(reader["model"], f"{name}.model")
        check_day(reader["date"], f"{name}.date")
        _require(reader["verdict"] == NAME_ONLY, f"{name} does not say {NAME_ONLY}")
        _require(reader["confidence"] == HIGH, f"{name} is not of high confidence")
        files.add(_digest(reader["verdict_file_sha256"], f"{name}.verdict_file_sha256"))
    _require(len(files) == len(readers), f"{label}: two readers have one verdict file")


def _parse_page(value: object, document: str, label: str) -> ActYearPage:
    page = _fields(value, _PAGE_FIELDS, label)
    citation = _line(page["citation_path"], f"{label}.citation_path")
    _require(
        citation == document or citation.startswith(f"{document}/"),
        f"{label}.citation_path is outside {document}",
    )
    try:
        # A record under another spelling would never be found.
        require_canonical_corpus_citation_path(citation)
    except (TypeError, ValueError) as exc:
        raise ActYearRecordError(f"{label}.citation_path: {exc}") from exc
    years = page["act_years"]
    _require(isinstance(years, list) and years, f"{label}.act_years is empty")
    parsed = []
    end = 0
    for index, item in enumerate(years):
        name = f"{label}.act_years[{index}]"
        year = _fields(item, _YEAR_FIELDS, name)
        start, text, act = year["physical_start"], year["text"], year["act"]
        _require(
            isinstance(text, str) and _YEAR.fullmatch(text), f"{name}.text is no year"
        )
        _require(
            isinstance(act, str)
            and len(act) <= _LONGEST_NAME
            and _ACT_NAME.fullmatch(act)
            and act.endswith(text),
            f"{name}.act must be the name of an Act that ends with its year",
        )
        _require(
            type(start) is int and start >= end,
            f"{name} must stand behind the year before it",
        )
        parsed.append(ActYear(start, text, act))
        end = start + len(text)
    if page["withdrawn"] is not None:
        _line(page["withdrawn"], f"{label}.withdrawn")
    _parse_evidence(page["evidence"], f"{label}.evidence")
    return ActYearPage(
        citation,
        _digest(page["source_text_sha256"], f"{label}.source_text_sha256"),
        tuple(parsed),
        page["withdrawn"],
        page,
    )


def unique_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        _require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def load_json(raw: bytes, label: str) -> Any:
    try:
        return json.loads(raw.decode("utf-8"), object_pairs_hook=unique_keys)
    except ActYearRecordError:
        raise
    except (ValueError, RecursionError) as exc:
        raise ActYearRecordError(f"{label} is not JSON in UTF-8: {exc}") from exc


def parse_file(raw: bytes, *, document: str) -> tuple[ActYearPage, ...]:
    """The records of one document. One malformed record refuses the whole file."""

    payload = _fields(load_json(raw, "the file"), _FILE_FIELDS, "the file")
    _require(payload["schema"] == SCHEMA, f"the file must have schema {SCHEMA}")
    _require(payload["document"] == document, f"the file must name {document}")
    _require(isinstance(payload["pages"], list), "pages must be a list")
    pages: dict[tuple[str, str], ActYearPage] = {}
    for index, item in enumerate(payload["pages"]):
        page = _parse_page(item, document, f"pages[{index}]")
        _require(page.key not in pages, f"pages[{index}] repeats a page and its text")
        pages[page.key] = page
    return tuple(pages.values())


# -- the files of a checkout ----------------------------------------------------

#: The bytes of a file of one tree, ``None`` when it is absent.
Read = Callable[[str], bytes | None]


def is_act_years_path(relative: str) -> bool:
    return relative.startswith(f"{ACT_YEARS_ROOT}/")


def act_years_document(relative: str) -> str | None:
    """The document of a record file, ``None`` for every other path."""

    if not is_act_years_path(relative):
        return None
    # The same names as the files of the duty rows, one folder deeper.
    name = relative.removeprefix(f"{ACT_YEARS_ROOT}/")
    return rows.classification_document(f"{rows.CLASSIFICATION_ROOT}/{name}")


def _file_pages(read: Read, relative: str) -> tuple[ActYearPage, ...]:
    document = act_years_document(relative)
    if document is None:
        raise ActYearRecordError(f"{relative} is no record file")
    try:
        raw = read(relative)
    except rows.ReviewedRowError as exc:
        raise ActYearRecordError(str(exc)) from exc
    return () if raw is None else parse_file(raw, document=document)


def page_records(read: Read, citation_path: str) -> tuple[ActYearPage, ...]:
    """Every record of one page. Two files with records of one page are refused."""

    found = {}
    for path in rows.classification_paths(citation_path):
        name = path.removeprefix(f"{rows.CLASSIFICATION_ROOT}/")
        relative = f"{ACT_YEARS_ROOT}/{name}"
        records = tuple(
            page
            for page in _file_pages(read, relative)
            if page.citation_path == citation_path
        )
        if records:
            found[relative] = records
    if len(found) > 1:
        raise ActYearRecordError(f"{citation_path} has records in {sorted(found)}")
    return next(iter(found.values()), ())


def load_page(
    checkout_root: Path | None, citation_path: str, source_text: str
) -> ActYearPage | None:
    """The record of this page and exact text, or ``None``.

    A file that cannot be read opens nothing.
    """

    if checkout_root is None:
        return None
    digest = text_sha256(scanned_text(source_text))
    try:
        records = page_records(
            rows.checkout_row_files(checkout_root).raw, citation_path
        )
    except (OSError, TypeError, ValueError) as exc:
        logger.warning("No Act-year record for %s: %s", citation_path, exc)
        return None
    return next(
        (
            page
            for page in records
            if page.source_text_sha256 == digest and page.withdrawn is None
        ),
        None,
    )


# -- guard ----------------------------------------------------------------------


def _reading(page: ActYearPage) -> str:
    return json.dumps(
        {key: value for key, value in page.raw.items() if key != "withdrawn"},
        sort_keys=True,
    )


def change_issues(relative: str, base: Read, head: Read) -> list[ValidationIssue]:
    """A change may add a record or withdraw one; it may not delete or edit one."""

    def issue(message: str, page: ActYearPage | None = None) -> ValidationIssue:
        return ValidationIssue(
            f"{relative}: {message}",
            check=CHECK_CHANGE,
            subject=IssueSubject(
                module=relative, citation=page.citation_path if page else None
            ),
        )

    if act_years_document(relative) is None:
        return [issue(f"{ACT_YEARS_ROOT}/ holds only <document>.json")]
    try:
        before = _file_pages(base, relative)
    except ActYearRecordError as exc:
        return [issue(f"the file on the base cannot be read: {exc}")]
    try:
        after = {page.key: page for page in _file_pages(head, relative)}
        for citation in sorted({page.citation_path for page in after.values()}):
            page_records(head, citation)
    except ActYearRecordError as exc:
        return [issue(str(exc))]
    found = []
    for page in before:
        now = after.get(page.key)
        if now is None:
            message = "was deleted; withdraw it instead"
        elif _reading(now) != _reading(page):
            message = "was edited; only `withdrawn` can change"
        elif page.withdrawn is not None and now.withdrawn != page.withdrawn:
            message = "is withdrawn and stays withdrawn with the same reason"
        else:
            continue
        found.append(issue(f"the record of {page.citation_path} {message}", page))
    return found


def module_issues(
    module: str,
    *,
    citation_path: object,
    base: Read,
    head: Read,
    changed_files: Sequence[str],
    starts_without_basis: Callable[[tuple[ActYearPage, ...]], Sequence[str]],
) -> list[ValidationIssue]:
    """Issues of one new or changed module with the records.

    - A change may not hold a module and a changed record file with a record of
      its page, of a page above it or of one below it.
    - ``starts_without_basis`` gives, for the withdrawn records of the page at the
      base, the starts of the module that have no basis without them. It is called
      only after a withdrawal, and an error in it is a refusal.
    """

    def issue(message: str) -> ValidationIssue:
        return ValidationIssue(
            f"{module}: {message}",
            check=CHECK_MODULE,
            subject=IssueSubject(
                module=module,
                citation=citation_path if isinstance(citation_path, str) else None,
            ),
        )

    try:
        if not isinstance(citation_path, str):
            raise TypeError("the module names no single page")
        require_canonical_corpus_citation_path(citation_path)
    except (TypeError, ValueError) as exc:
        # Another spelling would find no record. Without a changed record file
        # there is nothing that this module could rely on.
        return [issue(f"its page is not named: {exc}")] if changed_files else []
    try:
        for relative in changed_files:
            before = {
                (_reading(p), p.withdrawn): p for p in _file_pages(base, relative)
            }
            after = {(_reading(p), p.withdrawn): p for p in _file_pages(head, relative)}
            for state in before.keys() ^ after.keys():
                page = before.get(state) or after[state]
                if f"{citation_path}/".startswith(
                    f"{page.citation_path}/"
                ) or page.citation_path.startswith(f"{citation_path}/"):
                    return [
                        issue(
                            f"the same change edits the record of {page.citation_path} "
                            f"in {relative}; land the records first, then the module"
                        )
                    ]
        withdrawn = tuple(
            page
            for page in page_records(base, citation_path)
            if page.withdrawn is not None
        )
    except ActYearRecordError as exc:
        return [issue(f"the Act-year records cannot be read: {exc}")]
    if not withdrawn:
        return []
    try:
        starts = starts_without_basis(withdrawn)
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        return [
            issue(
                "the Act-year record of its page was withdrawn, and the starts "
                f"cannot be judged again: {exc}"
            )
        ]
    reasons = "; ".join(sorted({str(page.withdrawn) for page in withdrawn}))
    return [
        issue(
            f"the start {start} has no basis after the Act-year record of its page "
            f"was withdrawn ({reasons})"
        )
        for start in starts
    ]
