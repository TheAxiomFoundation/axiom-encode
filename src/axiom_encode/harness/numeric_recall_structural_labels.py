"""Structural labels that complete-source numeric recall discharges, with records.

Numeric recall demands a named scalar for every number of the authoritative
unit. Some numbers are labels of the document's own structure, not rule
quantities. This module discharges such a number only when a grammar proves
what it is, and only that occurrence: the same value elsewhere in the unit
keeps its demand. Every discharge carries its rule id, the span of the number
and the span of the whole grammar match, so a reviewer can audit it.

Rules (``STRUCTURAL_LABEL_RULES``):

``list-ordinal/consecutive-run``
    A label ``N.``, ``N)`` or ``(N)`` is an ordinal only inside a proven run of
    labels of the same form, ``1, 2, ..., k`` (k >= 2) in text order with no gap,
    no repeat and at most ``LIST_RUN_WINDOW`` characters between two labels.
    Each item text starts with a letter (an item that starts with a number or an
    amount is a table row, whose key may be a quantity). The run must match one
    list grammar as a whole: a line list, an enumeration (``when: 1) ...; 2)
    ...; and 3) ...``) or a sentence list that opens a line (see
    ``_run_is_proven``). Lists flattened into running text are not admitted.
``register-history/state-register-note``
    A state register history note, as one whole citation: volume, the
    jurisdiction's own register reporter (a closed list per State), page, and a
    parenthesized date (``13 DE Reg. 1086 (02/01/10)``), at a history position
    (it opens a line or follows the end of a sentence or of another note).
    Every number inside the note is discharged.
``section-label/own-document``
    A cross-reference to a section of the unit's own document: a cue
    (``Section``, ``Sections``, ``§``, ``§§``, or a recorded document cue such as
    ``DSSM``) and a label that matches the document's section-number grammar,
    with an optional list of further labels and a ``Chart N`` suffix. The
    grammar is derived from the citation path (``.../9000-food-stamp-program/
    9046``: four digits that start with ``9``) or recorded for the document
    (``SECTION_LABEL_DOCUMENTS``).
``rounding-band/whole-dollar-ceiling``
    The band ``1-99¢`` (or ``1 through 99 cents``) of an instruction to round up
    to the next whole dollar. Discharged only when a money rule of the module
    rounds up (``ceil(`` in its formula or ``rounding: ceil``) and its proof
    cites that whole instruction (``ceiling_citations``).

No rule is a list of words near which numbers are ignored: each matches the
whole label, and a number that the grammar does not cover keeps its demand.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

RULE_LIST_ORDINAL = "list-ordinal/consecutive-run"
RULE_REGISTER_HISTORY = "register-history/state-register-note"
RULE_SECTION_LABEL = "section-label/own-document"
RULE_CEILING_BAND = "rounding-band/whole-dollar-ceiling"
#: Not a discharge: the record of a number read after a digit joiner
#: (`888-1`), which the tokenizer reads as `1`, never `-1`.
RULE_DIGIT_JOINER = "digit-joiner/not-a-sign"

#: The registered rules and what each proves.
STRUCTURAL_LABEL_RULES: Mapping[str, str] = {
    RULE_LIST_ORDINAL: "a label of a proven consecutive list run 1..k",
    RULE_REGISTER_HISTORY: "a whole state register history note citation",
    RULE_SECTION_LABEL: "a cued label of the unit's own document's sections",
    RULE_CEILING_BAND: "the 1-99 cent band of a whole-dollar ceiling instruction",
    RULE_DIGIT_JOINER: "a number after a dash between digit groups, read unsigned",
}


@dataclass(frozen=True)
class StructuralLabelDischarge:
    """One discharged region of the (stripped) authoritative source text."""

    rule: str
    #: Every occurrence that lies wholly inside this span is discharged.
    span: tuple[int, int]
    #: The whole grammar match that proves the label.
    matched: tuple[int, int]

    def covers(self, span: tuple[int, int] | None) -> bool:
        return (
            span is not None
            and self.span[0] <= span[0]
            and span[1] <= self.span[1]
            and span[0] < span[1]
        )

    def record(self, source_text: str) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "span": list(self.span),
            "matched": list(self.matched),
            "text": source_text[self.matched[0] : self.matched[1]],
        }


def discharge_covering(
    discharges: Sequence[StructuralLabelDischarge],
    span: tuple[int, int] | None,
) -> StructuralLabelDischarge | None:
    """The first discharge whose span holds the whole occurrence span."""

    if span is None:
        return None
    for discharge in discharges:
        if discharge.covers(span):
            return discharge
    return None


def _jurisdiction(corpus_citation_path: str) -> str:
    return corpus_citation_path.strip("/").split("/", 1)[0].lower()


def _is_us(corpus_citation_path: str) -> bool:
    return (
        re.fullmatch(r"us(?:-[a-z]{2})?", _jurisdiction(corpus_citation_path))
        is not None
    )


# -- R1: list ordinals ---------------------------------------------------------

# A label never continues a number, an amount, a citation or a word.
_LABEL_BEFORE = r"(?<![\w.,$¢£€%/\-–−(+=×*#§&'’])"
_LIST_FORMS: Mapping[str, re.Pattern[str]] = {
    "dot": re.compile(_LABEL_BEFORE + r"(?P<n>[1-9]\d?)\.(?=[ \t]+\S)"),
    "close": re.compile(_LABEL_BEFORE + r"(?P<n>[1-9]\d?)\)(?=[ \t]+\S)"),
    "paren": re.compile(r"(?<![\w.,$¢£€%/\-–−()\]])\((?P<n>[1-9]\d?)\)(?=[ \t]+\S)"),
}
# The item text: a letter, optionally after an opening quote or parenthesis.
_ITEM_LETTER = re.compile(r"[ \t]+[\"“‘'(]?(?P<first>[^\W\d_])")
# The position of a label inside its line, read from the text before it on
# that line. `line`: nothing (or only a list conjunction). `lead`: the colon of
# a lead-in clause. `semicolon`: an item separator `;`, optionally with a list
# conjunction (`; or 2)`). `sentence`: a full stop after a word. Anything else
# (a label directly after a word, `household size is 2. Bob`) stands in no list
# position: `other`.
_LABEL_POSITIONS = (
    ("line", re.compile(r"\A[ \t]*(?:(?:and|or)[ \t]+)?\Z", re.IGNORECASE)),
    ("lead", re.compile(r":[ \t]*\Z")),
    ("semicolon", re.compile(r";[ \t]*(?:(?:and|or)[ \t]+)?\Z", re.IGNORECASE)),
    ("sentence", re.compile(r"[^\W\d_)\]][.][ \t]+\Z|[)\]][.][ \t]+\Z")),
)
#: The longest distance between two labels of one run, in characters.
LIST_RUN_WINDOW = 600


@dataclass(frozen=True)
class _ListLabel:
    value: int
    digits: tuple[int, int]
    label: tuple[int, int]
    position: str
    capital: bool
    # The first word of the item, lower case, without a plural `s`.
    stem: str
    # A count or unit word after the label (`2. Adults`, `3. Calendar ...`).
    count_word: bool


def _label_position(text: str, start: int) -> str:
    line = text[text.rfind("\n", 0, start) + 1 : start]
    for name, pattern in _LABEL_POSITIONS:
        if pattern.search(line):
            return name
    return "other"


def _list_labels(text: str, form: re.Pattern[str]) -> list[_ListLabel]:
    # Refusal guards shared with the structural locator reader (rule 9 of
    # `_us_structural_locator_spans_more`): they only ever keep a demand.
    from axiom_encode.harness.source_completeness import (
        _MORE_VALUE_AFTER,
        _US_MANUAL_ABBREVIATION_BEFORE,
        _US_MANUAL_QUANTITY_WORD,
    )

    labels = []
    for match in form.finditer(text):
        item = _ITEM_LETTER.match(text, match.end())
        if item is None:
            # An item that starts with a number or an amount is a table row.
            continue
        before = text[max(0, match.start() - 12) : match.start()].rstrip(" \t")
        if _US_MANUAL_ABBREVIATION_BEFORE.search(before):
            continue  # `pp. 4.`, `e.g. 1.`: a number after an abbreviation
        position = _label_position(text, match.start())
        capital = item["first"].isupper()
        if position == "other":
            continue  # no list grammar admits this position
        word = re.match(r"[ \t]+[\"“‘'(]?([^\W\d_]+)", text[match.end() :])
        stem = word.group(1).lower() if word else ""
        labels.append(
            _ListLabel(
                int(match["n"]),
                match.span("n"),
                match.span(),
                position,
                capital,
                stem[:-1] if stem.endswith("s") else stem,
                bool(
                    _MORE_VALUE_AFTER.match(text, match.end())
                    or re.match(
                        r"[ \t]+" + _US_MANUAL_QUANTITY_WORD, text[match.end() :]
                    )
                ),
            )
        )
    return labels


def _run_is_proven(run: Sequence[_ListLabel]) -> bool:
    """One of three list grammars, each a whole run from 1 with no gap.

    - Line list: every label opens a line (k >= 2).
    - Enumeration: label 1 opens a line or follows a lead-in colon; every
      later label follows the `;` that ends the item before it, or opens a
      line (k >= 2).
    - Sentence list: label 1 opens a line; every later label opens a line or
      follows a full stop; every item starts with a capital (k >= 3).

    A list flattened into running text (`A. Assets 1. Cash 2. Bonds`) is not
    admitted: between two labels that directly follow words, nothing proves
    that the text is an item and not a sentence that ends in a quantity
    (`Ann lives alone 2. Bob ...`).
    """

    if len(run) < 2:
        return False
    first, rest = run[0], run[1:]
    positions = {label.position for label in rest}
    # A series of one count noun (`1. Adult`, `2. Adults`) counts, it does not
    # number items.
    count_series = bool(rest) and (
        len({label.stem for label in run}) == 1
        and all(label.count_word for label in rest)
    )
    if not count_series:
        if first.position == "line" and positions <= {"line"}:
            return True
        if first.position in {"line", "lead"} and positions <= {"line", "semicolon"}:
            return True
    # A sentence list also refuses any count or unit word after a label, as
    # the structural locator reader does (`5. Days later`).
    if (
        len(run) < 3
        or not all(label.capital for label in run)
        or any(label.count_word for label in run)
    ):
        return False
    return first.position == "line" and positions <= {"line", "sentence"}


def _proven_runs(labels: Sequence[_ListLabel]) -> Iterable[list[_ListLabel]]:
    """Walk labels in text order into runs `1, 2, ..., k`; yield proven runs.

    A label that does not continue the run ends it: a `1` starts a new run, a
    gap or a repeated or earlier number starts none (it is not a member of
    any run), and so does a next number beyond ``LIST_RUN_WINDOW``. Of each
    run, the longest proven prefix is yielded, so a later member that stands
    in no list position keeps its demand.
    """

    run: list[_ListLabel] = []

    def proven_prefix() -> list[_ListLabel]:
        for end in range(len(run), 0, -1):
            if _run_is_proven(run[:end]):
                return run[:end]
        return []

    for label in labels:
        if (
            run
            and label.value == run[-1].value + 1
            and label.label[0] - run[-1].label[0] <= LIST_RUN_WINDOW
        ):
            run.append(label)
            continue
        if prefix := proven_prefix():
            yield prefix
        run = [label] if label.value == 1 else []
    if prefix := proven_prefix():
        yield prefix


def list_ordinal_discharges(text: str) -> tuple[StructuralLabelDischarge, ...]:
    found = []
    for form in _LIST_FORMS.values():
        for run in _proven_runs(_list_labels(text, form)):
            found.extend(
                StructuralLabelDischarge(RULE_LIST_ORDINAL, label.digits, label.label)
                for label in run
            )
    return tuple(found)


# -- R3: state register history notes ------------------------------------------

#: Register reporters by jurisdiction: the citation token of each State's own
#: register of regulations. A closed list; a State that is not listed has no
#: register note grammar.
STATE_REGISTER_REPORTERS: Mapping[str, tuple[str, ...]] = {
    "us-de": (r"DE[ \t]+Reg\.",),
    "us-pa": (r"Pa\.[ \t]?B\.",),
    "us-nj": (r"N\.J\.R\.",),
    "us-il": (r"Ill\.[ \t]+Reg\.",),
    "us-md": (r"Md\.[ \t]+R\.",),
    "us-va": (r"Va\.[ \t]?R\.",),
}
_MONTH = (
    r"(?:Jan(?:uary|\.)?|Feb(?:ruary|\.)?|Mar(?:ch|\.)?|Apr(?:il|\.)?|May|"
    r"June?|July?|Aug(?:ust|\.)?|Sept?(?:ember|\.)?|Oct(?:ober|\.)?|"
    r"Nov(?:ember|\.)?|Dec(?:ember|\.)?)"
)
_REGISTER_DATE = (
    r"(?:(?:0?[1-9]|1[0-2])/(?:0?[1-9]|[12]\d|3[01])/(?:(?:19|20)\d{2}|\d{2})"
    rf"|{_MONTH}[ \t]+(?:0?[1-9]|[12]\d|3[01]),[ \t]+(?:19|20)\d{{2}})"
)


def _register_note_pattern(reporters: Sequence[str]) -> re.Pattern[str]:
    # A history position: the note opens a line (or the text), or follows the
    # end of a sentence or of another note (`.`, `!`, `?`, `)` or `]`, then a
    # space). `Households of 5 DE Reg. ...` is no history note.
    opening = r"(?:^[ \t]*|(?<=[.!?)\]][ \t]))"
    return re.compile(
        opening + r"(?P<vol>[1-9]\d{0,2})[ \t]+"
        rf"(?:{'|'.join(reporters)})[ \t]+(?P<page>[1-9]\d{{0,4}})[ \t]*"
        rf"\((?P<date>{_REGISTER_DATE})\)",
        re.MULTILINE,
    )


_REGISTER_NOTES = {
    jurisdiction: _register_note_pattern(reporters)
    for jurisdiction, reporters in STATE_REGISTER_REPORTERS.items()
}


def register_history_discharges(
    text: str, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    pattern = _REGISTER_NOTES.get(_jurisdiction(corpus_citation_path))
    if pattern is None:
        return ()
    return tuple(
        StructuralLabelDischarge(RULE_REGISTER_HISTORY, match.span(), match.span())
        for match in pattern.finditer(text)
    )


# -- R4: labels of the unit's own document's sections --------------------------


@dataclass(frozen=True)
class SectionLabelGrammar:
    """The section-number grammar of one document."""

    label: str
    cues: tuple[str, ...] = ()


_GENERAL_SECTION_CUES = (r"(?i:sections?)", r"§§?")
#: Documents whose citation path does not carry the section number. Each entry
#: is the document's citation prefix and its recorded section-number grammar.
#: The Maine SNAP rules number sections `<three equal digits>-<n>` (`444-3`),
#: as the chapter's own tables of contents list them, and cite them with
#: `Section` or `FS`.
SECTION_LABEL_DOCUMENTS: Mapping[str, SectionLabelGrammar] = {
    "us-me/regulation/dhhs/ofi/chapter-301/": SectionLabelGrammar(
        label=r"(?:111|222|333|444|555|666|777|888|999)-[1-9]\d?",
        cues=(r"FS",),
    ),
}
#: Cues that one State's documents use for their own sections.
_STATE_SECTION_CUES: Mapping[str, tuple[str, ...]] = {
    "us-de": (r"DSSM",),
}
# A unit label in the path (`9046`, `9085.2`) under a document numbered with the
# same number of digits (`9000-food-stamp-program`).
_PATH_SECTION = re.compile(r"(?P<integer>\d{3,5})(?:\.\d{1,3}){0,2}")
_PATH_DOCUMENT = re.compile(r"(?P<number>\d{3,5})(?:-[a-z0-9]+)+")


def section_label_grammar(corpus_citation_path: str) -> SectionLabelGrammar | None:
    """The unit's own document's section-number grammar, or None if unproven."""

    path = corpus_citation_path.strip("/")
    if not _is_us(path):
        return None
    for prefix, grammar in SECTION_LABEL_DOCUMENTS.items():
        if path.startswith(prefix):
            return SectionLabelGrammar(
                grammar.label, _GENERAL_SECTION_CUES + grammar.cues
            )
    segments = path.split("/")
    if len(segments) < 3:
        return None
    unit = _PATH_SECTION.fullmatch(segments[-1])
    document = _PATH_DOCUMENT.fullmatch(segments[-2])
    if unit is None or document is None:
        return None
    number = document["number"]
    width = len(number)
    if len(unit["integer"]) != width:
        return None
    lead = number.rstrip("0")
    if not lead or len(lead) >= width or not unit["integer"].startswith(lead):
        return None
    label = rf"{re.escape(lead)}\d{{{width - len(lead)}}}(?:\.\d{{1,3}}){{0,2}}"
    cues = _GENERAL_SECTION_CUES + _STATE_SECTION_CUES.get(_jurisdiction(path), ())
    return SectionLabelGrammar(label, cues)


def _section_reference_pattern(grammar: SectionLabelGrammar) -> re.Pattern[str]:
    label = rf"(?<![\w.,$/\-–]){grammar.label}(?:\([A-Za-z0-9]{{1,3}}\))*(?![\w$%]|[.,\-–/]\d)"
    joiner = r"(?:[ \t]*,[ \t]*(?:(?:and|or)[ \t]+)?|[ \t]+(?:and|or|through)[ \t]+)"
    chart = (
        r"(?:[ \t]+(?:Charts?|pages?)[ \t]+[1-9]\d?(?:(?:[ \t]*,[ \t]*|[ \t]+(?:and|or)[ \t]+)[1-9]\d?)*"
        r"(?![\w$%]|[.,\-–/]\d|[ \t]*(?:%|percent\b|per[ \t]cent\b)))?"
    )
    # Refusal only: a label list followed by a unit of quantity is not proven.
    no_unit = r"(?![ \t]*(?:%|¢|percent\b|per[ \t]cent\b|dollars?\b|cents?\b))"
    return re.compile(
        rf"(?<![\w])(?P<cue>{'|'.join(grammar.cues)})[ \t]+"
        rf"(?P<labels>{label}(?:{joiner}{label})*{chart}){no_unit}"
    )


def section_label_discharges(
    text: str, *, corpus_citation_path: str
) -> tuple[StructuralLabelDischarge, ...]:
    grammar = section_label_grammar(corpus_citation_path)
    if grammar is None:
        return ()
    return tuple(
        StructuralLabelDischarge(RULE_SECTION_LABEL, match.span("labels"), match.span())
        for match in _section_reference_pattern(grammar).finditer(text)
    )


# -- whole-dollar ceiling band -------------------------------------------------

_CEILING_BAND = re.compile(
    r"\bround(?:ed|ing|s)?\b[^.;\n]{0,60}?\bup[ \t]+to[ \t]+the[ \t]+next[ \t]+"
    r"(?:higher[ \t]+)?whole[ \t]+dollar\b[^.;\n]{0,40}?\bends?[ \t]+in[ \t]+"
    r"(?P<band>1[ \t]*(?:[-–][ \t]*|through[ \t]+|to[ \t]+)99)[ \t]*(?:¢|cents?\b)",
    re.IGNORECASE,
)


def ceiling_band_discharges(text: str) -> tuple[StructuralLabelDischarge, ...]:
    """The 1-99 cent band of each whole-dollar round-up instruction."""

    return tuple(
        StructuralLabelDischarge(RULE_CEILING_BAND, match.span("band"), match.span())
        for match in _CEILING_BAND.finditer(text)
    )


_CEIL_CALL = re.compile(r"(?<![\w.])ceil\s*\(")


def _currency_units(payload: Mapping[str, Any]) -> set[str]:
    units = payload.get("units")
    return {
        unit["name"]
        for unit in (units if isinstance(units, list) else ())
        if isinstance(unit, Mapping)
        and isinstance(unit.get("name"), str)
        and unit.get("kind") == "currency"
    }


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _proof_excerpts(rule: Mapping[str, Any]) -> list[str]:
    metadata = rule.get("metadata")
    proof = metadata.get("proof") if isinstance(metadata, Mapping) else None
    atoms = proof.get("atoms") if isinstance(proof, Mapping) else None
    excerpts = []
    for atom in atoms if isinstance(atoms, list) else ():
        source = atom.get("source") if isinstance(atom, Mapping) else None
        excerpt = source.get("excerpt") if isinstance(source, Mapping) else None
        if isinstance(excerpt, str) and excerpt.strip():
            excerpts.append(_normalized(excerpt))
    return excerpts


def ceiling_citations(payload: object) -> tuple[str, ...]:
    """The proof excerpts of the module's money rules that round up.

    A rule counts when it is a currency rule (`dtype: Money`, `unit: USD`, or
    a unit the module declares with `kind: currency`) and rounds up
    (`rounding: ceil`, or a `ceil(` call in its formula). Its proof excerpts
    (`metadata.proof.atoms[].source.excerpt`, whitespace-normalized) are what
    it cites; a cent band is released only when one of them holds the whole
    round-up instruction. A `ceil` that cites no such instruction (`ceil(months
    / 12) * 100`) releases nothing.
    """

    if not isinstance(payload, Mapping):
        return ()
    rules = payload.get("rules")
    if not isinstance(rules, list):
        return ()
    currency_units = {"USD"} | _currency_units(payload)
    citations: list[str] = []
    for rule in rules:
        if not isinstance(rule, Mapping):
            continue
        if not (rule.get("dtype") == "Money" or rule.get("unit") in currency_units):
            continue
        versions = rule.get("versions")
        rounds_up = rule.get("rounding") == "ceil" or any(
            isinstance(version, Mapping)
            and isinstance(version.get("formula"), str)
            and _CEIL_CALL.search(version["formula"])
            for version in (versions if isinstance(versions, list) else ())
        )
        if rounds_up:
            citations.extend(_proof_excerpts(rule))
    return tuple(citations)


# -- digit joiner records --------------------------------------------------------

_DIGIT_JOINER_DASHES = "-\u2010\u2011\u2012\u2013\u2212"


def digit_joiner_records(
    source_text: str, spans: Iterable[tuple[int, int] | None]
) -> tuple[dict[str, Any], ...]:
    """Records of the occurrences that follow a dash between two digit groups.

    The tokenizer (`_blank_orphaned_digit_joiners`) never reads such a dash as
    a minus sign; each occurrence it applies to is recorded for audit, with
    the dash and the digit group before it as the matched span.
    """

    records = []
    for span in spans:
        if span is None:
            continue
        start, end = span
        if not (
            2 <= start < len(source_text)
            and source_text[start - 1] in _DIGIT_JOINER_DASHES
            and source_text[start - 2].isdigit()
            and source_text[start].isdigit()
        ):
            continue
        left = start - 2
        while left > 0 and source_text[left - 1].isdigit():
            left -= 1
        records.append(
            {
                "rule": RULE_DIGIT_JOINER,
                "span": [start, end],
                "matched": [left, end],
                "text": source_text[left:end],
            }
        )
    return tuple(records)


# -- entry point ---------------------------------------------------------------


def structural_label_discharges(
    source_text: str,
    *,
    corpus_citation_path: str,
    ceiling_citations: Sequence[str] = (),
) -> tuple[StructuralLabelDischarge, ...]:
    """Every proven structural label of a US unit, in source order.

    ``source_text`` is the stripped authoritative text; spans are positions in
    it. Units outside the US have none. ``ceiling_citations`` are the excerpts
    that the module's money round-up rules cite (``ceiling_citations()``).
    """

    if not _is_us(corpus_citation_path):
        return ()
    found = [
        *list_ordinal_discharges(source_text),
        *register_history_discharges(
            source_text, corpus_citation_path=corpus_citation_path
        ),
        *section_label_discharges(
            source_text, corpus_citation_path=corpus_citation_path
        ),
    ]
    found.extend(
        band
        for band in ceiling_band_discharges(source_text)
        if any(
            _normalized(source_text[band.matched[0] : band.matched[1]]) in citation
            for citation in ceiling_citations
        )
    )
    return tuple(sorted(found, key=lambda item: (item.span, item.rule)))
