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
    a block whose corpus heading names it a references section
    (``D. References``), each item one or more SSA manual designators and a
    title (``Basic Alien Eligibility Requirements, SI 00502.100``),
    optionally after one fixed lead-in line.
``document_header``
    the Georgia DFCS policy-manual header block and nothing else, whose
    policy title is the unit's own corpus heading.
``authority_note``
    a block whose corpus heading is ``Notes``: an optional ``Author:`` line,
    one ``Statutory Authority:`` line of citations only, and optionally the
    Alabama Administrative Code website notice about quarterly versions.
``navigation_list``
    one pointer lead-in line (``See the following for more information on
    allowable expenses:``) and two or more distinct bulleted items, each a
    title that names a sibling unit: the item's words are the corpus heading,
    or its leading words, of one other unit under the same parent in the
    bound release. Each word of the lead-in's topic, apart from articles and
    prepositions, is in the unit's or a sibling's corpus heading.

The unit heading comes from the bound corpus release, never from the model.
A title has no sentence boundary and no number outside a date, a year or a
system code, so its item has no proof otherwise. A table of contents has no
form: the corpus gives its entries no heading to prove them by. A navigation
list is proven by its siblings' corpus headings, which also come from the
release, never from the model. The other checks of the gate still run on an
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
:func:`zero_rule_admission_refusal` refuses, at the same points, every module
with zero rules: an empty claim, and a ``deferred_only`` module (owner decision
2026-12-09: no new zero-rule module lands; modules already on the base branch
stay until they are re-encoded).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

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
    "document_header",
    "authority_note",
    "navigation_list",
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
        "page, or, under the matching corpus heading, a references block, a "
        "document header or a regulation's authority note, or a navigation "
        "list whose every item names a sibling unit's corpus heading."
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
    #: Number of structural items the unit parsed into (list items,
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
#
# Every form needs two proofs. The document's own structure: the unit's
# heading in the corpus release (resolver-owned, never model text) names the
# block's role (`D. References`, `Notes`) or carries the title the text
# repeats. And the unit's whole text: it parses, with nothing left over, as
# the grammar of that role. A title is a noun-phrase slot between fixed
# fields (a manual designator, a field label); its grammar has no sentence
# boundary, so two sentences, a period inside an item or a number outside a
# date, a year or a code is never a title. Without a bound corpus release (no
# heading, no siblings) only the blank-page form, which has no title, can be
# proven; a navigation list is proven by its siblings' headings.

_DATE = r"\d{1,2}/\d{1,2}/\d{2,4}"
_YEAR = r"(?:19|20)\d{2}(?![\d.,/$%-])"
# A title word: letters with inner apostrophes and hyphen or slash joins
# (`AR/AER`, `Non-SSI`), optionally in parentheses; or a dotted initialism
# (`U.S.`). No other period, so a title never ends a sentence.
_TITLE_WORD = (
    r"[(\"“]{0,2}[A-Za-z][A-Za-z'’]*(?:[-/][A-Za-z][A-Za-z'’]*)*(?:\(s\))?"
    r"[)\"”]{0,2}"
)
_INITIALISM = r"\(?(?:[A-Z]\.){2,}\)?"
# A system code inside a title (`A5 Diary`): one to three capitals, then one
# or two digits, as a whole word. It names a code, never a quantity.
# A form or event name with a hyphenated code (`SSA-L1103-U3`, `COVID-19`)
# is a code too: letters, then hyphen-joined letter-digit groups.
_TITLE_CODE = r"(?:[A-Z]{1,3}\d{1,2}|[A-Za-z]{2,6}(?:-[A-Z0-9]{1,6}){1,3})(?![\w./$%-])"
_TITLE_TOKEN = rf"(?:{_TITLE_CODE}|{_INITIALISM}|{_TITLE_WORD}|{_DATE}|{_YEAR})"
_TITLE_SEPARATOR = r"(?:,?[ ]|[ ]?--[ ]?|[ ][-–—][ ]|—)"
_TITLE = rf"{_TITLE_TOKEN}(?:{_TITLE_SEPARATOR}{_TITLE_TOKEN}){{0,24}}"
# An SSA POMS designator: two capitals, a five-digit chapter and a three-digit
# section, then an optional subsection path (`SI 00502.100B.1.`, `SM
# 01601.475C.`) and `ff.`.
_DESIGNATOR = r"[A-Z]{2}[ ]\d{5}\.\d{3}(?:[A-Z](?:\.\d{1,2})*)?\.?(?:[ ]ff\.)?"
_DESIGNATOR_JOIN = r"(?:[ ]?,[ ]|[ ][-–][ ]|[ ]and[ ]|[ ]through[ ])"
_DESIGNATORS = rf"{_DESIGNATOR}(?:{_DESIGNATOR_JOIN}{_DESIGNATOR})*"
# Between a designator and its title: a comma, a spaced dash, a double dash,
# an em dash, a spaced period, or one space.
# The designator may also touch its title (`SI 00810.410Infrequent`).
_DESIGNATOR_TITLE_SEPARATOR = (
    r"(?:[ ]?,[ ]|[ ][-–—][ ]|[ ]?--[ ]?|[ ]?—[ ]?|[ ]\.[ ]|[ ]|(?=[A-Z][a-z]))"
)
# An item: one or more title-designator pairs, or designators then a title.
# It may end with a comma or a period, never inside a title.
_TITLE_FIRST_PAIR = rf"{_TITLE}[ ]?,[ ]{_DESIGNATORS}"
_REFERENCE_ITEM = re.compile(
    rf"(?:[A-Z][a-z]+:[ ])?"
    rf"(?:{_TITLE_FIRST_PAIR}(?:[ ]{_TITLE_FIRST_PAIR})*"
    rf"|{_DESIGNATORS}{_DESIGNATOR_TITLE_SEPARATOR}{_TITLE}"
    rf"|{_DESIGNATORS})"
    rf"(?:[ ]?[.,])?"
)
_REFERENCE_LEAD_IN = re.compile(
    r"(?:The following is a (?:partial )?list of (?:references|topics) that "
    r"relate to "
    r"these instructions|References|Related references|See also):"
)
# The corpus heading of a manual's references block (`D. REFERENCES`).
_REFERENCES_HEADING = re.compile(
    r"(?:[A-Z]\.[ ])?(?:References|REFERENCES|Related [Rr]eferences)"
)
_BULLET_MARKERS = "•▪◦·●"
_BULLET = re.compile(rf"[ ]*[{_BULLET_MARKERS}][ ]*")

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

_MONTH = (
    r"(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December)"
)
_GEORGIA_HEADER = re.compile(
    r"Georgia Division of Family and Children Services SNAP Policy Manual "
    rf"Policy Title: (?P<title>{_TITLE}) Effective Date: {_MONTH} \d{{4}} "
    r"Chapter: (?:Appendix [A-Z]|\d{4}) "
    r"Policy Number: (?:Appendix [A-Z]|\d{4}(?:\.\d{1,2})?) "
    r"Previous MT Number\(s\): (?:MT-\d{1,3}(?:, ?MT-\d{1,3})*|None|N/A) "
    r"Updated or Reviewed in MT: MT-\d{1,3}"
)

# A regulation's authority note: citation tokens only.
_AUTHOR_LINE = re.compile(
    r"Author: [A-Z][a-z'’-]+(?: [A-Z]\.)?(?: [A-Z][a-z'’-]+){1,2}"
    r"(?:(?:, | and )[A-Z][a-z'’-]+(?: [A-Z]\.)?(?: [A-Z][a-z'’-]+){1,2}){0,3}"
)
_SUBDIVISION = r"(?:\([0-9A-Za-z]{1,4}\))"
_SECTION_NUMBER = rf"\d{{1,5}}(?:\.\d{{1,4}})?{_SUBDIVISION}*"
_ET_SEQ = r"(?:[ ]et[ ]seq\.?)?"
_CITATION = (
    rf"(?:\d{{1,2}}[ ]U\.S\.C\.[ ](?:§[ ])?{_SECTION_NUMBER}{_ET_SEQ}"
    rf"|\d{{1,2}}[ ]C\.F\.R\.[ ](?:§[ ])?{_SECTION_NUMBER}"
    rf"(?:[ ]?,[ ]?(?:{_SECTION_NUMBER}|{_SUBDIVISION}+))*{_ET_SEQ}"
    rf"|Code[ ]of[ ]Ala\.[ ]\d{{4}}[ ]?,[ ]§[ ]\d{{1,3}}(?:-\d{{1,3}}){{1,3}}"
    rf"{_SUBDIVISION}*"
    rf"|(?:[A-Z][a-z]+[ ]){{1,4}}Act[ ]of[ ]\d{{4}}"
    rf"|(?:[A-Z][a-z]+[ ]){{1,3}}Office,[ ](?:[A-Z][a-z]+[ ]|and[ ]){{1,6}}"
    rf"Interpretation)"
)
_AUTHORITY_LINE = re.compile(
    rf"Statutory Authority: {_CITATION}(?:[ ]?[;,][ ]?{_CITATION})*[ ]?\."
)
_AUTHORITY_WEBSITE_NOTICE = re.compile(
    r"State regulations are updated quarterly; we currently have two versions "
    r"available\. Below is a comparison between our most recent version and the "
    r"prior quarterly release\. More comparison features will be added as we "
    r"have more versions to compare\."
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


def _words(text: str) -> set[str]:
    return {word.casefold() for word in re.findall(r"[A-Za-z0-9]+", text)}


def _blank_page(text: str, heading: str | None) -> NonComputationalProof | None:
    if _BLANK_PAGE.fullmatch(_normalized(text)):
        return NonComputationalProof("blank_page", 1)
    return None


def _reference_list(text: str, heading: str | None) -> NonComputationalProof | None:
    if heading is None or not _REFERENCES_HEADING.fullmatch(_normalized(heading)):
        return None
    items = _lines(text)
    if items and _REFERENCE_LEAD_IN.fullmatch(items[0]):
        items = items[1:]
    if not items or not all(_REFERENCE_ITEM.fullmatch(item) for item in items):
        return None
    return NonComputationalProof("reference_list", len(items))


def _document_header(text: str, heading: str | None) -> NonComputationalProof | None:
    match = _GEORGIA_HEADER.fullmatch(_normalized(text))
    if match is None or heading is None:
        return None
    # The policy title is the document's own title: every word of it is in the
    # unit's corpus heading.
    if not _words(match.group("title")) <= _words(heading):
        return None
    return NonComputationalProof("document_header", 1)


def _authority_note(text: str, heading: str | None) -> NonComputationalProof | None:
    if heading is None or _normalized(heading) != "Notes":
        return None
    lines = [_normalized(line) for line in text.splitlines() if line.strip()]
    if lines and _AUTHOR_LINE.fullmatch(lines[0]):
        lines = lines[1:]
    if not lines or not _AUTHORITY_LINE.fullmatch(lines[0]):
        return None
    rest = lines[1:]
    if rest and not (len(rest) == 1 and _AUTHORITY_WEBSITE_NOTICE.fullmatch(rest[0])):
        return None
    return NonComputationalProof("authority_note", 1)


_FORMS = (_blank_page, _reference_list, _document_header, _authority_note)

# A navigation list: one pointer lead-in, then bulleted titles of sibling
# units. The lead-in is a fixed frame around a title slot; it states no
# condition and no value.
# The lead-in's topic: plain title words only, no number, date, year or code.
_NAVIGATION_TOPIC = rf"{_TITLE_WORD}(?:,?[ ]{_TITLE_WORD}){{0,15}}"
_NAVIGATION_LEAD_IN = re.compile(
    r"See (?:any of )?the following(?: (?:sections|topics|pages|links))? for "
    r"(?:more|additional|further) information"
    rf"(?: (?:on|about|regarding) (?P<topic>{_NAVIGATION_TOPIC}))?:"
)
_NAVIGATION_ITEM_LINE = re.compile(
    rf"[ \t]*[{_BULLET_MARKERS}][ \t]*(?P<item>[^{_BULLET_MARKERS}]+)"
)
_NAVIGATION_ITEM = re.compile(_TITLE)
# The conjunction inside a compound title (`Gas and Propane` for `Gas or
# Propane`) is a join, not a word of the title.
_TITLE_JOINS = frozenset({"and", "or"})
# The articles and prepositions a topic phrase may add to heading words
# (`the allowable expenses for NA`).
_TOPIC_FUNCTION_WORDS = frozenset({"the", "a", "an", "for", "of", "on", "in", "to"})

SiblingHeadings = Sequence[str] | Callable[[], Sequence[str]] | None


def _ordered_title_words(text: str) -> tuple[str, ...]:
    """Casefolded words; a join between two words is dropped, not counted.

    An empty tuple when a join opens or closes the text (``Rent and``): a
    title does not end on a conjunction.
    """

    words = [word.casefold() for word in re.findall(r"[A-Za-z0-9]+", text)]
    if words and (words[0] in _TITLE_JOINS or words[-1] in _TITLE_JOINS):
        return ()
    return tuple(word for word in words if word not in _TITLE_JOINS)


def _singular(word: str) -> str:
    return word[:-1] if len(word) > 3 and word.endswith("s") else word


def _navigation_list(
    text: str, heading: str | None, sibling_headings: SiblingHeadings
) -> NonComputationalProof | None:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) < 3:
        return None
    lead_in = _NAVIGATION_LEAD_IN.fullmatch(_normalized(lines[0]))
    if lead_in is None:
        return None
    items: list[tuple[str, ...]] = []
    for line in lines[1:]:
        match = _NAVIGATION_ITEM_LINE.fullmatch(line)
        if match is None:
            return None
        item = _normalized(match.group("item"))
        words = _ordered_title_words(item)
        if not _NAVIGATION_ITEM.fullmatch(item) or not words or words in items:
            return None
        items.append(words)
    # The text alone is not the proof: each item must name a sibling unit.
    # Loaded only now, from the bound release, so a unit that is not this
    # shape never reads its siblings.
    siblings = sibling_headings() if callable(sibling_headings) else sibling_headings
    if not siblings:
        return None
    sibling_words = [
        words for words in (_ordered_title_words(name) for name in siblings) if words
    ]
    # An item is a sibling heading or its leading words, in order
    # (`Energy Assistance` for `Energy Assistance Utility Expense`).
    # Each item names a different sibling.
    # Items that are a whole heading are matched first, so an item that is
    # a heading's leading words never takes a heading another item names.
    named: set[int] = set()
    for exact in (True, False):
        for words in items:
            whole = any(heading_words == words for heading_words in sibling_words)
            if whole != exact:
                continue
            index = next(
                (
                    index
                    for index, heading_words in enumerate(sibling_words)
                    if index not in named
                    and (
                        heading_words == words
                        if exact
                        else heading_words[: len(words)] == words
                    )
                ),
                None,
            )
            if index is None:
                return None
            named.add(index)
    # The topic names nothing the release does not: each of its words, apart
    # from articles and prepositions, is in the unit's or a sibling's heading.
    topic = lead_in.group("topic")
    if topic is not None:
        known = {
            _singular(word)
            for name in (heading or "", *siblings)
            for word in _ordered_title_words(name)
        }
        topic_words = {
            _singular(word)
            for word in _ordered_title_words(topic)
            if word not in _TOPIC_FUNCTION_WORDS
        }
        # An empty set proves nothing: a topic that opens or ends on a join,
        # or holds only articles and prepositions, has no proof.
        if not topic_words or not topic_words <= known:
            return None
    return NonComputationalProof("navigation_list", len(items))


def _is_us_citation_path(corpus_citation_path: str) -> bool:
    first = corpus_citation_path.strip("/").split("/", 1)[0]
    return re.fullmatch(r"us(?:-[a-z]{2})?", first) is not None


def prove_non_computational(
    source_text: str,
    *,
    corpus_citation_path: str,
    unit_heading: str | None = None,
    sibling_headings: SiblingHeadings = None,
) -> NonComputationalProof | None:
    """The structural proof that a US unit states nothing to compute, or None.

    ``unit_heading`` is the unit's heading in the bound corpus release, and
    ``sibling_headings`` the headings of the other units under the same
    parent there (a sequence, or a callable that loads them on demand). The
    whole text must parse as one form; there is no partial proof.
    """

    if not _is_us_citation_path(corpus_citation_path):
        return None
    text = source_text.strip()
    if not text or len(text) > 20_000:
        return None
    heading = unit_heading.strip() if isinstance(unit_heading, str) else None
    for form in _FORMS:
        proof = form(text, heading or None)
        if proof is not None:
            return proof
    return _navigation_list(text, heading or None, sibling_headings)


def corpus_unit_heading(corpus_citation_path: str, release: object) -> str | None:
    """The heading of one unit in a bound corpus release, or ``None``."""

    from axiom_encode.corpus_resolver import (
        LocalCorpusRelease,
        resolve_local_corpus_source,
    )

    if not corpus_citation_path or not isinstance(release, LocalCorpusRelease):
        return None
    try:
        record = resolve_local_corpus_source(
            corpus_citation_path, release
        ).selected_record
    except Exception:  # noqa: BLE001 - no heading means no proof, never a pass
        return None
    heading = getattr(record, "heading", None)
    return heading if isinstance(heading, str) and heading.strip() else None


def sibling_parent(corpus_citation_path: str) -> str | None:
    """The parent path whose other children are a unit's siblings, or None.

    Only a canonical path (no leading, trailing or doubled ``/``) at least four
    segments deep has siblings: a document-level path has none to prove a
    navigation list by.
    """

    parts = corpus_citation_path.split("/")
    if len(parts) < 4 or not all(parts):
        return None
    return corpus_citation_path.rpartition("/")[0]


def corpus_sibling_headings(
    corpus_citation_path: str, release: object
) -> tuple[str, ...]:
    """Headings of the other units under the same parent in a bound release.

    Empty without a release, for a top-level path, or when the release cannot
    be read: no sibling means no navigation-list proof, never a pass.
    """

    from axiom_encode.corpus_resolver import (
        LocalCorpusRelease,
        iter_active_local_corpus_rows,
    )

    if not corpus_citation_path or not isinstance(release, LocalCorpusRelease):
        return ()
    parent = sibling_parent(corpus_citation_path)
    if parent is None:
        return ()
    path = corpus_citation_path
    parts = path.split("/")
    try:
        # Containers too: a sibling section's heading is release metadata.
        rows = iter_active_local_corpus_rows(
            release,
            jurisdiction=parts[0],
            document_class=parts[1],
            include_bodyless=True,
        )
        return tuple(
            record.heading.strip()
            for record in rows
            if record.row.citation_path != path
            and record.row.citation_path.rpartition("/")[0] == parent
            and isinstance(record.heading, str)
            and record.heading.strip()
        )
    except Exception:  # noqa: BLE001 - no sibling means no proof, never a pass
        return ()


# -- gate ----------------------------------------------------------------------


def non_computational_unit_issues(
    payload: Mapping[str, Any],
    source_text: str,
    *,
    corpus_citation_path: str,
    unit_heading: str | None = None,
    sibling_headings: SiblingHeadings = None,
) -> tuple[tuple[ValidationIssue, ...], NonComputationalProof | None]:
    """The gate's reading of an empty claim: a refusal or a proof.

    Returns no issue and no proof for a module that is not an empty claim.
    """

    if not is_empty_module_claim(payload):
        return (), None
    proof = prove_non_computational(
        source_text,
        corpus_citation_path=corpus_citation_path,
        unit_heading=unit_heading,
        sibling_headings=sibling_headings,
    )
    if proof is not None:
        return (), proof
    issue = ValidationIssue(
        "[complete-source-unit:non-computational] The module has no rules and "
        "no `module.deferred_outputs`, so it claims that "
        f"{corpus_citation_path or 'the source unit'} states nothing to "
        "compute. The unit text is not a recognized non-computational form "
        "(a blank page, or, under the matching corpus heading, a references "
        "block, a document header or an authority note, or a navigation list "
        "whose every item names a sibling unit's corpus heading), "
        "so the claim is not accepted. Encode every rule the unit states, or "
        "defer each operative branch with a precise reason; do not invent a "
        "rule the source does not state.",
        check=CHECK_NON_COMPUTATIONAL_UNPROVEN,
        expected="a rule, a precise deferral, or a recognized non-computational form",
        found="rules: [] without deferred_outputs",
    )
    return (issue,), None


def non_computational_record(
    content: str,
    source_text: str,
    *,
    corpus_citation_path: str,
    unit_heading: str | None = None,
    sibling_headings: SiblingHeadings = None,
) -> dict[str, object] | None:
    """The outcome record of a gate-clean candidate, or None for a pass.

    Called only after the gate found no blocking issue, so an empty claim
    here was proven; it is proven again from the same text for the record.
    """

    if not is_empty_module_claim_text(content):
        return None
    proof = prove_non_computational(
        source_text,
        corpus_citation_path=corpus_citation_path,
        unit_heading=unit_heading,
        sibling_headings=sibling_headings,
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


#: A gate-clean module with no rule that only defers outputs. Not a rule pass:
#: EncodeBench and the queue facts count it apart (``deferred_module`` in the
#: queue). It may still land through the deferral lane.
DEFERRED_ONLY = "deferred_only"
#: Re-score bucket of a stored module that cannot be read as RuleSpec.
UNREADABLE = "unreadable"
#: ``outcome.status`` of a validated deferral-only encode without apply. Exit
#: 0 and no retry: it is not an error, but it is not an encoded rule either.
DEFERRED_ONLY_STATUS = "standalone_deferred_only"


def is_deferred_only_module(payload: object) -> bool:
    """A module with no rules and at least one ``module.deferred_outputs`` entry."""

    if not isinstance(payload, Mapping) or payload.get("rules") not in (None, []):
        return False
    module = payload.get("module")
    return isinstance(module, Mapping) and bool(module.get("deferred_outputs"))


def rescored_outcome(
    content: str,
    source_text: str,
    *,
    recorded_pass: bool,
    corpus_citation_path: str,
    unit_heading: str | None = None,
    sibling_headings: SiblingHeadings = None,
) -> tuple[str, str | None]:
    """The outcome bucket of a stored result under this module's rule.

    For results recorded before the outcome existed: a recorded refusal stays
    ``fail``; a recorded pass becomes ``non_computational`` (an empty module
    with a proof, its kind returned), ``fail`` (an empty module without one:
    the gate now refuses it), ``deferred_only`` (no rule, deferrals only) or
    stays ``pass`` (at least one rule).
    """

    if not recorded_pass:
        return "fail", None
    try:
        payload = yaml.safe_load(content)
    except (yaml.YAMLError, ValueError, TypeError, RecursionError):
        # Never a pass by default: a module that cannot be read is its own
        # bucket.
        return UNREADABLE, None
    if not isinstance(payload, Mapping) or payload.get("format") != "rulespec/v1":
        return UNREADABLE, None
    if is_deferred_only_module(payload):
        return DEFERRED_ONLY, None
    if not is_empty_module_claim(payload):
        return "pass", None
    proof = prove_non_computational(
        source_text,
        corpus_citation_path=corpus_citation_path,
        unit_heading=unit_heading,
        sibling_headings=sibling_headings,
    )
    return (NON_COMPUTATIONAL, proof.kind) if proof else ("fail", None)


# -- admission -----------------------------------------------------------------


def non_computational_admission_refusal(rulespec: str | bytes) -> str | None:
    """The refusal of a module that encodes nothing, or None.

    Every landing entry point calls this on the exact module bytes, in every
    validation mode (an apply without the complete-source gate included): a
    module that encodes nothing can never be applied, promoted or reviewed
    for landing, whatever its run record says.
    """

    if not is_empty_module_claim_text(rulespec):
        return None
    return (
        f"[{CHECK_NON_COMPUTATIONAL_ADMISSION.id}] The module has no rules and "
        "no `module.deferred_outputs`: a non_computational unit is not an "
        "encoding and cannot be applied, promoted or signed."
    )


CHECK_ZERO_RULE_DEFERRED_ONLY_ADMISSION = declare_check(
    "admission:zero-rule-module/deferred-only",
    title="A module that only defers outputs cannot land",
    requires=(
        "A module offered for apply, reviewed-candidate promotion (new or "
        "replacement) or a review record has at least one rule."
    ),
    why=(
        "A deferral-only module encodes no rule: a new signing of it would "
        "count as encoded law. Deferral-only modules already on the base "
        "branch stay until they are re-encoded; no new one lands, and none "
        "replaces another module."
    ),
    fix=(
        "Do not apply or promote the module. Keep the unit in the queue as "
        "`deferred_only` and encode it when the deferred dependency exists, "
        "or encode the rules the unit states with the dependency as an input."
    ),
    cause="encoder_output",
    gate="workflow",
    site=f"{_SITE}:zero_rule_admission_refusal",
)


def zero_rule_admission_refusal(rulespec: str | bytes) -> str | None:
    """The landing refusal of a module with zero rules, or None.

    An empty claim keeps its own reason
    (:func:`non_computational_admission_refusal`); a module with no rule and
    at least one ``module.deferred_outputs`` entry gets
    :data:`CHECK_ZERO_RULE_DEFERRED_ONLY_ADMISSION`. Called on the exact bytes
    to be signed, so it never reads a module that the landing does not write.
    """

    refusal = non_computational_admission_refusal(rulespec)
    if refusal is not None:
        return refusal
    try:
        text = rulespec.decode("utf-8") if isinstance(rulespec, bytes) else rulespec
        payload = yaml.safe_load(text)
    except (UnicodeError, yaml.YAMLError, ValueError, TypeError, RecursionError):
        return None
    if (
        not isinstance(payload, Mapping)
        or payload.get("format") != "rulespec/v1"
        or not is_deferred_only_module(payload)
    ):
        return None
    return (
        f"[{CHECK_ZERO_RULE_DEFERRED_ONLY_ADMISSION.id}] The module has no rules "
        "and only `module.deferred_outputs`: a deferred_only module is not an "
        "encoded rule and cannot be applied, promoted or signed."
    )


# -- administering-agency duty sentences ---------------------------------------
#
# A sentence of a federal SNAP regulation can state only a duty of the agency
# that administers the program: `If the exemption claimed is questionable, the
# State agency is responsible for verifying the exemption.` Such a sentence
# computes nothing for a household: it states no eligibility, amount, count,
# exclusion, denial, approval or sanction. The proof below is a positive
# grammar of the whole sentence, never a list of words whose absence is taken
# as proof:
#
#   [leading condition ,] ACTOR (shall|must|will) VERB OBJECT .
#   [leading condition ,] ACTOR (is|are) responsible for VERB-ing OBJECT .
#
# * The document type: a unit of 7 CFR parts 271-285 (the Food and Nutrition
#   Service regulations of the SNAP program, `us/regulation/7/<part>/...`).
#   The actor set is defined for these parts only (7 CFR 271.2 defines the
#   "State agency" and "FNS"); no other regulation, statute, manual or State
#   source gets the rule.
# * ACTOR, a closed set of administering-agency subjects of 7 CFR 271-285:
#   the State agency, State agencies, each State agency (the agency that
#   administers SNAP in a State), FNS and the Food and Nutrition Service (the
#   federal agency that administers it), the Department and the Secretary (the
#   Department of Agriculture and its Secretary, 7 CFR 271.2). A pronoun (`it`,
#   `we`), a designee or any other subject is not in the set.
# * The modal is a duty: shall, must or will. `May` grants an option, and an
#   option of the State agency can change what a household gets, so it has no
#   proof.
# * VERB, a closed set of informational duties that by themselves change no
#   household result: verify, notify, inform, advise, document, record,
#   annotate, submit, publish, explain, mail, request, contact; and provide,
#   send or issue only with a document object (a notice, notification, form or
#   copy).
# * The leading condition opens with if, when, whenever, where or upon and
#   holds one clause: no comma, semicolon, colon or modal. Its consequence is
#   the agency's own duty.
# * OBJECT is one phrase: no comma, semicolon or colon; no finite verb or
#   modal; no subordinate clause (that, which, who, whom, whose, whether, if,
#   unless, except, provided, when, where, until, while, because, so); a
#   coordination joins only another duty verb or a determiner-led noun phrase.
# * No number, dollar amount or percentage outside a citation.
#
# Anything outside the grammar has no proof, so an ambiguous sentence stays
# computational. A sentence that states both an agency duty and a household
# result has a second clause or a non-duty verb and stays computational.

_DUTY_PARTS = frozenset(str(part) for part in range(271, 286))
_DUTY_ACTOR = (
    r"(?:(?:[Tt]he|[Ee]ach)\s+State\s+agency|(?:[Tt]he\s+)?State\s+agencies|FNS|"
    r"[Tt]he\s+Food\s+and\s+Nutrition\s+Service|[Tt]he\s+Department|"
    r"[Tt]he\s+Secretary)"
)
_DUTY_VERBS = (
    "verify",
    "notify",
    "inform",
    "advise",
    "document",
    "record",
    "annotate",
    "submit",
    "publish",
    "explain",
    "mail",
    "request",
    "contact",
)
_DOCUMENT_VERBS = ("provide", "send", "issue")
_GERUNDS = {
    "verify": "verifying",
    "notify": "notifying",
    "inform": "informing",
    "advise": "advising",
    "document": "documenting",
    "record": "recording",
    "annotate": "annotating",
    "submit": "submitting",
    "publish": "publishing",
    "explain": "explaining",
    "mail": "mailing",
    "request": "requesting",
    "contact": "contacting",
    "provide": "providing",
    "send": "sending",
    "issue": "issuing",
}
_ALL_DUTY_VERBS = (*_DUTY_VERBS, *_DOCUMENT_VERBS)
_DUTY_VERB_ALTERNATION = "|".join(_ALL_DUTY_VERBS)
_DUTY_GERUND_ALTERNATION = "|".join(_GERUNDS[verb] for verb in _ALL_DUTY_VERBS)
_DUTY_CONDITION = r"(?:If|When|Whenever|Where|Upon)\b[^,;:]{1,200}"
_DUTY_SENTENCE = re.compile(
    rf"(?:(?P<condition>{_DUTY_CONDITION}),\s+)?"
    rf"{_DUTY_ACTOR}\s+"
    rf"(?:(?:shall|must|will)\s+(?P<verb>{_DUTY_VERB_ALTERNATION})|"
    rf"(?:is|are)\s+responsible\s+for\s+(?P<gerund>{_DUTY_GERUND_ALTERNATION}))"
    r"\b(?P<object>[^,;:]*)\.",
)
_MODAL_OR_FINITE = re.compile(
    r"\b(?:shall|must|will|may|might|can|cannot|could|would|should|is|are|was|"
    r"were|be|been|being|has|have|had|does|do|did|not)\b",
    flags=re.IGNORECASE,
)
_SUBORDINATOR = re.compile(
    r"\b(?:that|which|who|whom|whose|whether|if|unless|except|provided|when|"
    r"whenever|where|until|while|because|so|than)\b",
    flags=re.IGNORECASE,
)
_CONDITION_MODAL = re.compile(
    r"\b(?:shall|must|will|may|might|can|cannot|could|would|should)\b",
    flags=re.IGNORECASE,
)
_COORDINATION = re.compile(r"\b(?:and|or|nor)\s+(?P<next>[A-Za-z]+)")
_COORDINATED_DETERMINERS = frozenset(
    {"the", "a", "an", "any", "all", "each", "its", "their", "such", "other", "FNS"}
)
_DOCUMENT_OBJECT = re.compile(
    r"\s+(?:(?:the|a|an)\s+(?:[a-z]+\s+){0,2}"
    r"(?:household|individual|participant|applicant|recipient|member)\s+with\s+)?"
    r"(?:a|an|the)\s+(?:[a-z]+\s+){0,2}(?:notice|notification|form|copy)\b"
)
# Citations may carry numbers; nothing else in a duty sentence may.
_DUTY_CITATION = re.compile(
    r"§+\s*\d+(?:\.\d+)?(?:\s*\(\s*[0-9A-Za-z]{1,6}\s*\))*|"
    r"\b\d+\s+CFR\s+\d+(?:\.\d+)?(?:\s*\(\s*[0-9A-Za-z]{1,6}\s*\))*|"
    r"\b(?:paragraphs?|sections?)\s+(?:\(\s*[0-9A-Za-z]{1,6}\s*\)\s*)+"
)
_DUTY_HEADING = re.compile(r"[A-Z][A-Za-z'\- ]{0,60}\.")
_DUTY_LABEL = re.compile(r"(?:\(\s*[0-9A-Za-z]{1,6}\s*\)\s*)+")
_SENTENCE_END = re.compile(r"(?<!\bU\.S)(?<!\be\.g)(?<!\bi\.e)(?<!\d)\.(?=\s+|$)")


@dataclass(frozen=True)
class AgencyDutyProof:
    """The structural proof that a text states only administering-agency duties."""

    #: Number of duty sentences the text parsed into.
    sentences: int

    def to_dict(self) -> dict[str, object]:
        return {
            "outcome": NON_COMPUTATIONAL,
            "kind": "agency_duty",
            "sentences": self.sentences,
        }


def agency_duty_rule_applies(corpus_citation_path: str) -> bool:
    """Whether the unit is a federal SNAP regulation (7 CFR parts 271-285)."""

    parts = corpus_citation_path.strip("/").split("/")
    return (
        len(parts) >= 4
        and parts[:3] == ["us", "regulation", "7"]
        and parts[3] in _DUTY_PARTS
    )


def is_agency_duty_sentence(sentence: str) -> bool:
    """Whether one whole sentence parses as an administering-agency duty."""

    text = " ".join(sentence.split())
    if not text or len(text) > 600:
        return False
    match = _DUTY_SENTENCE.fullmatch(text)
    if match is None:
        return False
    condition = match.group("condition") or ""
    if _CONDITION_MODAL.search(condition):
        return False
    obj = match.group("object")
    if _MODAL_OR_FINITE.search(obj) or _SUBORDINATOR.search(obj):
        return False
    for coordination in _COORDINATION.finditer(obj):
        following = coordination.group("next")
        if following not in _COORDINATED_DETERMINERS and (
            following.lower() not in _ALL_DUTY_VERBS
        ):
            return False
    verb = match.group("verb") or next(
        base for base, gerund in _GERUNDS.items() if gerund == match.group("gerund")
    )
    if verb in _DOCUMENT_VERBS and _DOCUMENT_OBJECT.match(obj) is None:
        return False
    without_citations = _DUTY_CITATION.sub(" ", text)
    if re.search(r"\d|\$|\bpercent\b|%", without_citations, flags=re.IGNORECASE):
        return False
    return True


def _split_duty_sentences(text: str) -> list[str] | None:
    """Split a branch text into sentences, or None when a part has no end."""

    sentences: list[str] = []
    start = 0
    for end in _SENTENCE_END.finditer(text):
        sentences.append(text[start : end.end()].strip())
        start = end.end()
    if text[start:].strip():
        return None
    return [sentence for sentence in sentences if sentence]


def prove_agency_duty_text(
    text: str, *, corpus_citation_path: str
) -> AgencyDutyProof | None:
    """The proof that a whole text states only administering-agency duties.

    The text may open with structural labels (`(v)`) and one short heading
    (`Verification.`); every sentence after that must be a duty sentence
    (:func:`is_agency_duty_sentence`). A text with any other sentence, or a
    unit outside 7 CFR parts 271-285, has no proof.
    """

    if not agency_duty_rule_applies(corpus_citation_path):
        return None
    collapsed = " ".join(text.split())
    labels = _DUTY_LABEL.match(collapsed)
    body = collapsed[labels.end() :] if labels else collapsed
    sentences = _split_duty_sentences(body)
    if not sentences:
        return None
    first = sentences[0]
    if (
        len(sentences) > 1
        and _DUTY_HEADING.fullmatch(first)
        and len(first.split()) <= 8
        and not _MODAL_OR_FINITE.search(first)
        and not is_agency_duty_sentence(first)
    ):
        sentences = sentences[1:]
    if not all(is_agency_duty_sentence(sentence) for sentence in sentences):
        return None
    return AgencyDutyProof(len(sentences))


def span_is_agency_duty_sentence(
    source_text: str, start: int, end: int, *, corpus_citation_path: str
) -> bool:
    """Whether every sentence that the span ``[start, end)`` touches is a duty.

    The span is a clause of the source (a condition the exception-pair check
    lists). Its whole sentence is read, also past a `;`, so a sentence that
    joins an agency duty and a household result has no proof. A span that
    reaches outside one line of the source has no proof.
    """

    if not agency_duty_rule_applies(corpus_citation_path):
        return False
    if not (0 <= start < end <= len(source_text)):
        return False
    line_start = source_text.rfind("\n", 0, start) + 1
    line_end = source_text.find("\n", end - 1)
    if line_end == -1:
        line_end = len(source_text)
    if "\n" in source_text[start:end].rstrip("\n"):
        return False
    line = source_text[line_start:line_end]
    labels = _DUTY_LABEL.match(line.lstrip())
    offset = line_start + (len(line) - len(line.lstrip()))
    if labels:
        offset += labels.end()
    body = source_text[offset:line_end]
    touched: list[str] = []
    sentence_start = 0
    for sentence_end in _SENTENCE_END.finditer(body):
        absolute_start = offset + sentence_start
        absolute_end = offset + sentence_end.end()
        if absolute_start < end and start < absolute_end:
            touched.append(body[sentence_start : sentence_end.end()])
        sentence_start = sentence_end.end()
    if body[sentence_start:].strip() and offset + sentence_start < end:
        return False
    return bool(touched) and all(
        is_agency_duty_sentence(sentence) for sentence in touched
    )
