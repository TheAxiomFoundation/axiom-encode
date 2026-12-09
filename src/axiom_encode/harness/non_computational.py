"""The ``non_computational`` outcome: a unit that states nothing to compute.

A RuleSpec module with no rules and no ``module.deferred_outputs`` claims that
its source unit states no computable rule (an *empty claim*). Such a module is
never a pass: it encodes nothing, so counting it as an encoded rule, or landing
it, would claim coverage of law it does not encode. It is not a refusal either
when the claim is true.

The complete-source gate accepts an empty claim only on positive structural
proof: the whole authoritative unit text must parse, with nothing left over,
as one of the forms below. Each form is a whitelist grammar of document
furniture (page frames, reference designators, title words, dotted leaders).
No form is a list of words whose absence is taken as proof; a unit that holds
one sentence outside the grammar has no proof.

``blank_page``
    a "This page (is) (left) intentionally (left) blank." notice, optionally
    inside the page header and footer of a CMS State-plan page.
``reference_list``
    a list of manual references, each item a title and one or more manual
    designators (``Basic Alien Eligibility Requirements, SI 00502.100``,
    ``SI 00830.741 - Exclusion of EEOICP payments from income``), optionally
    after one fixed lead-in line.
``contents_list``
    a table of contents: entries of a title and a dotted leader to a page
    number (``11100 Age ........ 2``), optionally ended by the page's number.
``document_header``
    the Georgia DFCS policy-manual header block and nothing else.
``authority_note``
    a regulation's history block: an optional ``Author:`` line, one
    ``Statutory Authority:`` citation line, and optionally the Alabama
    Administrative Code website notice about quarterly versions.

A title is made of words and full dates only: a title with an amount, a
count, a percent or any other number outside a date or a designator is not a
title, so its item has no proof. The other checks of the gate still run on an
empty claim (numeric recall demands every source amount), so a proof never
releases a value.

Outcome of a validated unit (``unit_outcome``):

``pass``
    the module has at least one rule, or defers outputs precisely;
``non_computational``
    an empty claim with a proof, and no other blocking finding;
``fail``
    any blocking finding, including an empty claim without a proof
    (:data:`CHECK_NON_COMPUTATIONAL_UNPROVEN`).

A ``non_computational`` unit never enters the landing lane:
:func:`non_computational_admission_refusal` refuses an empty claim at apply,
at reviewed-candidate promotion and in a review record.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

import yaml

from axiom_encode.checks import ValidationIssue, declare_check

#: The outcome value used in the encode outcome, the run log, the queue
#: summary and EncodeBench.
NON_COMPUTATIONAL = "non_computational"
#: ``outcome.status`` of an encode whose candidate is non-computational.
NON_COMPUTATIONAL_STATUS = "standalone_non_computational"
#: ``EvalResult.error`` of a non-computational candidate. It is not one of the
#: retryable validation errors, so the encode loop never retries it.
NON_COMPUTATIONAL_ERROR = "Generated RuleSpec states no computable rule"
#: The typed reasons, one per structural form.
NON_COMPUTATIONAL_KINDS: tuple[str, ...] = (
    "blank_page",
    "reference_list",
    "contents_list",
    "document_header",
    "authority_note",
)
UNIT_OUTCOMES: tuple[str, ...] = ("pass", NON_COMPUTATIONAL, "fail")

_SITE = "axiom_encode/harness/non_computational.py"

CHECK_NON_COMPUTATIONAL_UNPROVEN = declare_check(
    "complete-source-unit:non-computational/unproven",
    title="Empty module for a unit that is not a recognized non-computational form",
    requires=(
        "A module with no rules and no `module.deferred_outputs` claims that "
        "the unit states nothing to compute. The claim is accepted only when "
        "the whole unit text is a recognized non-computational form: a blank "
        "page, a reference list, a table of contents, a document header or a "
        "regulation's authority note."
    ),
    why=(
        "An empty module encodes no law. Without structural proof the "
        "validator cannot tell a unit with nothing to compute from a unit "
        "whose rule the encoder left out, so an unproven empty module would "
        "let a hard unit escape by emitting nothing."
    ),
    fix=(
        "Encode every rule the unit states, or list each operative branch "
        "that cannot be encoded in `module.deferred_outputs` with a reason "
        "that names the exact missing dependency. Do not invent a rule the "
        "source does not state."
    ),
    cause="encoder_output",
    gate="ci",
    site=f"{_SITE}:non_computational_unit_issues",
)

CHECK_NON_COMPUTATIONAL_ADMISSION = declare_check(
    "admission:non-computational-module",
    title="A module that encodes nothing cannot land",
    requires=(
        "A module offered for apply, reviewed-candidate promotion or a review "
        "record has at least one rule or a `module.deferred_outputs` entry."
    ),
    why=(
        "A non-computational unit is its own outcome, never a pass: a landed "
        "empty module would count as encoded law and hide the unit from the "
        "coverage that it does not have."
    ),
    fix=(
        "Do not apply or promote the module. Record the unit as "
        "`non_computational` in the run summary and the queue ledger; encode "
        "it only if a later source states a rule."
    ),
    cause="encoder_output",
    gate="workflow",
    site=f"{_SITE}:non_computational_admission_refusal",
)


@dataclass(frozen=True)
class NonComputationalProof:
    """The structural proof that a unit states nothing to compute."""

    kind: str
    #: Number of structural items the unit parsed into (list items, contents
    #: entries, the notice), for the record.
    items: int

    def to_dict(self) -> dict[str, object]:
        return {"outcome": NON_COMPUTATIONAL, "kind": self.kind, "items": self.items}


# -- empty claim ---------------------------------------------------------------


def is_empty_module_claim(payload: object) -> bool:
    """Whether a loaded RuleSpec document encodes nothing and defers nothing.

    True for a ``rulespec/v1`` mapping whose ``rules`` is absent, null or an
    empty list and whose ``module.deferred_outputs`` is absent or empty. A
    module that defers outputs is a deferral, not an empty claim.
    """

    if not isinstance(payload, Mapping):
        return False
    rules = payload.get("rules")
    if rules not in (None, []):
        return False
    module = payload.get("module")
    deferred = module.get("deferred_outputs") if isinstance(module, Mapping) else None
    return not deferred


def is_empty_module_claim_text(content: str | bytes) -> bool:
    """:func:`is_empty_module_claim` of RuleSpec text; False when unreadable."""

    try:
        if isinstance(content, bytes):
            content = content.decode("utf-8")
        payload = yaml.safe_load(content)
    except (UnicodeError, yaml.YAMLError, ValueError, TypeError, RecursionError):
        return False
    return (
        isinstance(payload, Mapping)
        and payload.get("format") == "rulespec/v1"
        and is_empty_module_claim(payload)
    )


# -- structural forms ----------------------------------------------------------

_DATE = r"\d{1,2}/\d{1,2}/\d{2,4}"
# A title word: letters, with inner apostrophes, dots (`U.S.`) and hyphens or
# slashes between letter groups (`AR/AER`, `Non-SSI`), optionally in
# parentheses. No digit.
_TITLE_WORD = (
    r"\(?[A-Za-z][A-Za-z'’]*(?:\.[A-Za-z]+)*\.?(?:[-/][A-Za-z][A-Za-z'’]*)*\)?"
)
# A system code inside a title (`A5 Diary`): one to three capitals, then one
# or two digits, as a whole word. It names a code, never a quantity.
_TITLE_CODE = r"[A-Z]{1,3}\d{1,2}(?![\w.,/$%-])"
_TITLE_TOKEN = rf"(?:{_TITLE_CODE}|{_TITLE_WORD}|{_DATE})"
_TITLE_SEPARATOR = r"(?:,?[ ]|[ ]?--[ ]?|[ ][-–—][ ]|-[ ])"
_TITLE = rf"{_TITLE_TOKEN}(?:{_TITLE_SEPARATOR}{_TITLE_TOKEN}){{0,24}}"
# An SSA POMS designator: two capitals, a five-digit chapter and a three-digit
# section, then an optional subsection path (`SI 00502.100B.1.`, `SM
# 01601.475C.`) and `ff.`.
_DESIGNATOR = r"[A-Z]{2}[ ]\d{5}\.\d{3}(?:[A-Z](?:\.\d{1,2})*)?\.?(?:[ ]ff\.)?"
_DESIGNATOR_JOIN = r"(?:[ ]?,[ ]|[ ][-–][ ]|[ ]and[ ])"
_DESIGNATORS = rf"{_DESIGNATOR}(?:{_DESIGNATOR_JOIN}{_DESIGNATOR})*"
_REFERENCE_ITEM = re.compile(
    rf"(?:[A-Z][a-z]+:[ ])?"
    rf"(?:{_TITLE}[ ]?,[ ]{_DESIGNATORS}"
    rf"|{_DESIGNATORS}[ ]?,[ ]{_TITLE}"
    rf"|{_DESIGNATORS}(?:[ ][-–—][ ]{_TITLE})?)"
    rf"[ ]?\.?"
)
_REFERENCE_LEAD_IN = re.compile(
    r"(?:The following is a (?:partial )?list of references that relate to "
    r"these instructions|References|Related references|See also):"
)
_BULLET = re.compile(r"[ ]*[•▪◦·][ ]*")

_STATE_NAME = r"[A-Z][a-z]+(?:[ ][A-Z][a-z]+){0,2}"
_STATE_PLAN_HEADER = (
    rf"{_STATE_NAME} Application for the State Children['’]s Health "
    r"Insurance Program"
)
_PLAN_DATE = r"\d{2}/\d{2}/\d{4}"
_STATE_PLAN_FOOTER = (
    rf"Effective Date: {_PLAN_DATE} Approval Date:(?: {_PLAN_DATE})? Bold "
    rf"Italics Added Information Prior Approval Date:(?: {_PLAN_DATE})? "
    r"Strikethrough Deleted Information - \d{1,3}[A-Z]? -"
)
_BLANK_NOTICE = r"This page (?:is )?(?:left )?intentionally (?:left )?blank\.?"
_BLANK_PAGE = re.compile(
    rf"(?:{_STATE_PLAN_HEADER} )?{_BLANK_NOTICE}(?: {_STATE_PLAN_FOOTER})?"
)

_CONTENTS_TITLE = (
    rf"(?:(?:Chapter|Section|Part|Appendix)[ ][0-9A-Z]{{1,4}}|\d{{3,6}}(?:\.\d{{1,3}})?"
    rf"(?:[ ]{_TITLE})?|{_TITLE})"
)
_CONTENTS_ENTRY = re.compile(
    rf"({_CONTENTS_TITLE})[ ]?\.{{4,}}[ ]?(\d{{1,4}})(?:[ ]|$)"
)
_PAGE_NUMBER_END = re.compile(r"\d{1,4}")

_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December)"
)
_GEORGIA_HEADER = re.compile(
    r"Georgia Division of Family and Children Services SNAP Policy Manual "
    rf"Policy Title: {_TITLE} Effective Date: {_MONTH} \d{{4}} "
    r"Chapter: (?:Appendix [A-Z]|\d{4}) "
    r"Policy Number: (?:Appendix [A-Z]|\d{4}(?:\.\d{1,2})?) "
    r"Previous MT Number\(s\): (?:MT-\d{1,3}(?:, ?MT-\d{1,3})*|None|N/A) "
    r"Updated or Reviewed in MT: MT-\d{1,3}"
)


def _normalized(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _lines(text: str) -> list[str]:
    """Non-empty lines, each split at list bullets, whitespace-normalized."""
    pieces: list[str] = []
    for line in text.splitlines():
        for piece in _BULLET.split(line):
            normalized = _normalized(piece)
            if normalized:
                pieces.append(normalized)
    return pieces


def _blank_page(text: str) -> NonComputationalProof | None:
    if _BLANK_PAGE.fullmatch(_normalized(text)):
        return NonComputationalProof("blank_page", 1)
    return None


def _reference_list(text: str) -> NonComputationalProof | None:
    items = _lines(text)
    if items and _REFERENCE_LEAD_IN.fullmatch(items[0]):
        items = items[1:]
    if not items or not all(_REFERENCE_ITEM.fullmatch(item) for item in items):
        return None
    return NonComputationalProof("reference_list", len(items))


def _contents_list(text: str) -> NonComputationalProof | None:
    normalized = _normalized(text)
    position = 0
    entries = 0
    while position < len(normalized):
        match = _CONTENTS_ENTRY.match(normalized, position)
        if match is None:
            break
        entries += 1
        position = match.end()
    rest = normalized[position:].strip()
    if rest and not (entries and _PAGE_NUMBER_END.fullmatch(rest)):
        return None
    if entries < 3:
        return None
    return NonComputationalProof("contents_list", entries)


def _document_header(text: str) -> NonComputationalProof | None:
    if _GEORGIA_HEADER.fullmatch(_normalized(text)):
        return NonComputationalProof("document_header", 1)
    return None


# A regulation's authority note. The citation line holds citation tokens
# only (words, section and title numbers, `§`, `et seq`, separators) and
# names at least one source of law.
_AUTHOR_LINE = re.compile(
    r"Author: [A-Z][a-z'’-]+(?: [A-Z]\.)?(?: [A-Z][a-z'’-]+){1,2}"
    r"(?:(?:, | and )[A-Z][a-z'’-]+(?: [A-Z]\.)?(?: [A-Z][a-z'’-]+){1,2}){0,3}"
)
_AUTHORITY_LINE = re.compile(
    r"Statutory Authority: (?=[^\n]*(?:U\.S\.C\.|C\.F\.R\.|Code of|Act\b|§|"
    r"Interpretation))[A-Za-z0-9 .,;:§()'’&-]{1,400}"
)
_AUTHORITY_WEBSITE_NOTICE = re.compile(
    r"State regulations are updated quarterly; we currently have two versions "
    r"available\. Below is a comparison between our most recent version and the "
    r"prior quarterly release\. More comparison features will be added as we "
    r"have more versions to compare\."
)


def _authority_note(text: str) -> NonComputationalProof | None:
    lines = [_normalized(line) for line in text.splitlines() if line.strip()]
    if lines and _AUTHOR_LINE.fullmatch(lines[0]):
        lines = lines[1:]
    if not lines or not _AUTHORITY_LINE.fullmatch(lines[0]):
        return None
    rest = lines[1:]
    if rest and not (len(rest) == 1 and _AUTHORITY_WEBSITE_NOTICE.fullmatch(rest[0])):
        return None
    return NonComputationalProof("authority_note", 1)


_FORMS = (
    _blank_page,
    _reference_list,
    _contents_list,
    _document_header,
    _authority_note,
)


def _is_us_citation_path(corpus_citation_path: str) -> bool:
    first = corpus_citation_path.strip("/").split("/", 1)[0]
    return re.fullmatch(r"us(?:-[a-z]{2})?", first) is not None


def prove_non_computational(
    source_text: str, *, corpus_citation_path: str
) -> NonComputationalProof | None:
    """The structural proof that a US unit states nothing to compute, or None.

    The whole text must parse as one form; there is no partial proof.
    """

    if not _is_us_citation_path(corpus_citation_path):
        return None
    text = source_text.strip()
    if not text or len(text) > 20_000:
        return None
    for form in _FORMS:
        proof = form(text)
        if proof is not None:
            return proof
    return None


# -- gate ----------------------------------------------------------------------


def non_computational_unit_issues(
    payload: Mapping[str, Any],
    source_text: str,
    *,
    corpus_citation_path: str,
) -> tuple[tuple[ValidationIssue, ...], NonComputationalProof | None]:
    """The gate's reading of an empty claim: a refusal or a proof.

    Returns no issue and no proof for a module that is not an empty claim.
    """

    if not is_empty_module_claim(payload):
        return (), None
    proof = prove_non_computational(
        source_text, corpus_citation_path=corpus_citation_path
    )
    if proof is not None:
        return (), proof
    issue = ValidationIssue(
        "[complete-source-unit:non-computational] The module has no rules and "
        "no `module.deferred_outputs`, so it claims that "
        f"{corpus_citation_path or 'the source unit'} states nothing to "
        "compute. The unit text is not a recognized non-computational form "
        "(blank page, reference list, table of contents, document header, "
        "authority note), "
        "so the claim is not accepted. Encode every rule the unit states, or "
        "defer each operative branch with a precise reason; do not invent a "
        "rule the source does not state.",
        check=CHECK_NON_COMPUTATIONAL_UNPROVEN,
        expected="a rule, a precise deferral, or a recognized non-computational form",
        found="rules: [] without deferred_outputs",
    )
    return (issue,), None


def non_computational_record(
    content: str, source_text: str, *, corpus_citation_path: str
) -> dict[str, object] | None:
    """The outcome record of a gate-clean candidate, or None for a pass.

    Called only after the gate found no blocking issue, so an empty claim
    here was proven; it is proven again from the same text for the record.
    """

    if not is_empty_module_claim_text(content):
        return None
    proof = prove_non_computational(
        source_text, corpus_citation_path=corpus_citation_path
    )
    if proof is None:
        # Fail closed: an empty claim is never a pass.
        return {"outcome": NON_COMPUTATIONAL, "kind": None, "items": 0}
    return proof.to_dict()


def unit_outcome(*, gate_clean: bool, content: str) -> str:
    """``pass``, ``non_computational`` or ``fail`` of one validated candidate."""

    if not gate_clean:
        return "fail"
    return NON_COMPUTATIONAL if is_empty_module_claim_text(content) else "pass"


# -- admission -----------------------------------------------------------------


def non_computational_admission_refusal(rulespec: str | bytes) -> str | None:
    """The refusal of a module that encodes nothing, or None.

    Every landing entry point calls this on the exact module bytes: a
    non-computational unit can never be applied, promoted or reviewed for
    landing, whatever its run record says.
    """

    if not is_empty_module_claim_text(rulespec):
        return None
    return (
        f"[{CHECK_NON_COMPUTATIONAL_ADMISSION.id}] The module has no rules and "
        "no `module.deferred_outputs`: a non_computational unit is not an "
        "encoding and cannot be applied, promoted or signed."
    )
