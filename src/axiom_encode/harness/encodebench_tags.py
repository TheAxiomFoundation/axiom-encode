"""Deterministic EncodeBench unit tags, from the corpus path and the source text.

No model call. Every tag is computed by a rule written here, and every tag
has an explicit ``unknown`` value: a unit whose text is not available, or
whose text matches no rule, is tagged ``unknown``, never guessed.

Tags
----
``jurisdiction``
    First path segment (``us``, ``us-nc``, ``uk``).
``doc_class``
    Second path segment (``statute``, ``regulation``, ``manual``, ``policy``,
    ``guidance``, ``form``), or ``table`` when the text is table-shaped.
``programs`` / ``program``
    From a program-bundle index that the caller passes (citation or document
    path -> program ids). Without one, ``unknown``. ``program`` is the first
    id in the index order, or ``multi`` when there are several.
Difficulty signals
    ``chars``, ``numbers``, ``money_values``, ``percent_values``, ``xrefs``,
    ``table_lines``, and ``furniture_risk`` when the caller supplies it
    (the offline furniture score of the local queue; not computed here).
    ``size_tier`` and ``risk_tier`` bucket them.
``rule_forms`` / ``rule_form`` / ``rule_form_signals``
    Rule-based, multi-label. ``rule_form`` is the first matched form in
    ``RULE_FORM_PRECEDENCE``; ``unknown`` when none matches. The matched
    signal names are kept so a reader can see why.
``pair_obligations`` / ``formula_branches`` (optional)
    How many exception pairs and formula branches the validator would demand
    of the unit, from ``axiom_encode.harness.test_obligations.
    source_test_obligations`` when that module is importable (it is not part
    of every encoder version). Without it, or when it fails on a text, the
    counts are ``None`` and the tiers ``unknown``.
``role``
    ``replacement`` or ``new_leaf`` when the caller knows whether the target
    module already exists; else ``unknown``. Whether a replaced module has
    readers, and whether it is on a served program's benefit path, are not
    computable from the path and text: ``has_readers`` and
    ``on_benefit_path`` are always ``unknown`` here.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Mapping, Sequence

UNKNOWN = "unknown"

PATH_DOC_CLASSES = frozenset(
    {"statute", "regulation", "manual", "policy", "guidance", "form"}
)

RULE_FORM_PRECEDENCE = (
    "bracket_table",
    "phase_out",
    "parameter",
    "cross_person",
    "eligibility_condition",
    "definition",
    "procedural",
)

SIZE_TIERS = ((800, "s"), (2000, "m"))  # chars below bound -> tier; else "l"

_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?")
_PERCENT = re.compile(r"\d+(?:\.\d+)?\s?(?:%|percent\b)", re.IGNORECASE)
_NUMBER = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
_XREF = re.compile(
    r"(?:§+|\bsections?\b|\bsec\.|\bparagraph\b|\bsubsection\b|\bchapter\b|"
    r"\bU\.?\s?S\.?\s?C\.?|\bC\.?\s?F\.?\s?R\.?)\s*\(?[0-9A-Za-z]",
    re.IGNORECASE,
)
_TABLE_SEP = re.compile(r"\t| {2,}|\|")

_FORM_PATTERNS: Mapping[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    "bracket_table": (
        (
            "bracket_words",
            re.compile(
                r"\bbrackets?\b|\brate schedule\b|\btax table\b|\bfollowing table\b|"
                r"\bthe table below\b|\bchart\b",
                re.IGNORECASE,
            ),
        ),
    ),
    "phase_out": (
        (
            "phase_out_words",
            re.compile(
                r"phase[- ]?(?:out|down)|phased out|\btaper",
                re.IGNORECASE,
            ),
        ),
        (
            "reduced_per_increment",
            re.compile(
                r"(?:reduced|decreased)\s+by\b.{0,60}\b(?:for each|for every|per)\b|"
                r"\bfor (?:each|every) \$",
                re.IGNORECASE | re.DOTALL,
            ),
        ),
    ),
    "cross_person": (
        (
            "other_person_words",
            re.compile(
                r"\bspouses?\b|\bhousehold members?\b|\beach member\b|\bdependents?\b|"
                r"\bsponsors?\b|\bdeem(?:ed|ing)\b|\bparents?\b",
                re.IGNORECASE,
            ),
        ),
    ),
    "eligibility_condition": (
        (
            "eligibility_words",
            re.compile(
                r"\beligib|\bineligib|\bqualif|\bmust (?:be|have|meet)\b|"
                r"\bonly if\b|\bunless\b|\bexempt",
                re.IGNORECASE,
            ),
        ),
    ),
    "definition": (
        (
            "definition_words",
            re.compile(
                r"\bmeans\b|\bis defined as\b|\bthe term\b|\bdefinitions?\b|"
                r"\bfor (?:the )?purposes? of\b",
                re.IGNORECASE,
            ),
        ),
    ),
    "procedural": (
        (
            "procedure_words",
            re.compile(
                r"\bnotices?\b|\bnotify\b|\bhearings?\b|\bverif|\bapplications?\b|"
                r"\bsubmit|\bwithin \d+ (?:calendar |working |business )?days\b|"
                r"\bcase record\b|\bworkers?\b|\bappeals?\b",
                re.IGNORECASE,
            ),
        ),
    ),
}


@dataclass(frozen=True)
class UnitTags:
    """Tags of one unit. Every field has an explicit unknown value."""

    citation: str
    jurisdiction: str
    doc_class: str
    path_doc_class: str
    program: str
    programs: tuple[str, ...]
    text_available: bool
    chars: int | None
    numbers: int | None
    money_values: int | None
    percent_values: int | None
    xrefs: int | None
    table_lines: int | None
    table_shaped: bool | None
    furniture_risk: int | None
    size_tier: str
    risk_tier: str
    rule_form: str
    rule_forms: tuple[str, ...]
    rule_form_signals: tuple[str, ...]
    role: str
    pair_obligations: int | None = None
    formula_branches: int | None = None
    pair_obligation_tier: str = UNKNOWN
    has_formula_branch: str = UNKNOWN
    has_readers: str = UNKNOWN
    on_benefit_path: str = UNKNOWN
    extra: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["programs"] = list(self.programs)
        data["rule_forms"] = list(self.rule_forms)
        data["rule_form_signals"] = list(self.rule_form_signals)
        return data


def jurisdiction_of(citation: str) -> str:
    head = citation.split("/", 1)[0].strip()
    return head or UNKNOWN


def path_doc_class_of(citation: str) -> str:
    parts = citation.split("/")
    if len(parts) > 1 and parts[1] in PATH_DOC_CLASSES:
        return parts[1]
    return UNKNOWN


def count_table_lines(text: str) -> int:
    """Lines with two or more numbers and a column separator."""
    count = 0
    for line in text.splitlines():
        if len(_NUMBER.findall(line)) >= 2 and _TABLE_SEP.search(line.strip()):
            count += 1
    return count


def size_tier_of(chars: int | None) -> str:
    if chars is None:
        return UNKNOWN
    for bound, tier in SIZE_TIERS:
        if chars < bound:
            return tier
    return "l"


def risk_tier_of(risk: int | None) -> str:
    if risk is None:
        return UNKNOWN
    if risk <= 0:
        return "r0"
    if risk <= 2:
        return "r1-2"
    return "r3+"


def rule_forms_of(
    text: str, *, money_values: int, percent_values: int, table_shaped: bool
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Matched rule forms (precedence order) and the signals that matched."""
    signals: list[str] = []
    forms: set[str] = set()
    values = money_values + percent_values
    if table_shaped and values >= 4:
        forms.add("bracket_table")
        signals.append("table_with_values")
    if values >= 1:
        forms.add("parameter")
        signals.append("stated_value")
    for form, patterns in _FORM_PATTERNS.items():
        for name, pattern in patterns:
            if pattern.search(text):
                if form == "bracket_table" and values < 2:
                    continue
                forms.add(form)
                signals.append(name)
    ordered = tuple(form for form in RULE_FORM_PRECEDENCE if form in forms)
    return ordered, tuple(signals)


def obligation_counts(text: str, citation: str) -> tuple[int, int] | None:
    """(pair conditions, formula branches) of a source text, or None.

    None when ``harness.test_obligations`` is not importable in this encoder
    version or when it cannot read the text. Imported lazily, so this module
    does not depend on it.
    """
    try:
        from axiom_encode.harness.test_obligations import (  # type: ignore[import-not-found]
            source_test_obligations,
        )
    except ImportError:
        return None
    try:
        obligations = source_test_obligations(text, citation)
        return len(obligations.pair_conditions), len(obligations.formula_branches)
    except Exception:  # noqa: BLE001 - a tag is unknown, never a crash
        return None


def pair_tier_of(count: int | None) -> str:
    if count is None:
        return UNKNOWN
    return "2+" if count >= 2 else str(count)


def compute_tags(
    citation: str,
    text: str | None,
    *,
    programs: Sequence[str] | None = None,
    furniture_risk: int | None = None,
    target_exists: bool | None = None,
    with_obligations: bool = True,
) -> UnitTags:
    """Tags of one unit. ``text`` None means the source text was not available."""
    path_class = path_doc_class_of(citation)
    program_ids = tuple(programs or ())
    if not program_ids:
        program = UNKNOWN
    elif len(program_ids) == 1:
        program = program_ids[0]
    else:
        program = "multi"
    role = UNKNOWN
    if target_exists is True:
        role = "replacement"
    elif target_exists is False:
        role = "new_leaf"
    if text is None:
        return UnitTags(
            citation=citation,
            jurisdiction=jurisdiction_of(citation),
            doc_class=path_class,
            path_doc_class=path_class,
            program=program,
            programs=program_ids,
            text_available=False,
            chars=None,
            numbers=None,
            money_values=None,
            percent_values=None,
            xrefs=None,
            table_lines=None,
            table_shaped=None,
            furniture_risk=furniture_risk,
            size_tier=UNKNOWN,
            risk_tier=risk_tier_of(furniture_risk),
            rule_form=UNKNOWN,
            rule_forms=(),
            rule_form_signals=(),
            role=role,
        )
    money = len(_MONEY.findall(text))
    percent = len(_PERCENT.findall(text))
    table_lines = count_table_lines(text)
    table_shaped = table_lines >= 3
    forms, signals = rule_forms_of(
        text, money_values=money, percent_values=percent, table_shaped=table_shaped
    )
    obligations = obligation_counts(text, citation) if with_obligations else None
    pairs, formulas = obligations if obligations is not None else (None, None)
    return UnitTags(
        citation=citation,
        jurisdiction=jurisdiction_of(citation),
        doc_class="table" if table_shaped else path_class,
        path_doc_class=path_class,
        program=program,
        programs=program_ids,
        text_available=True,
        chars=len(text),
        numbers=len(_NUMBER.findall(text)),
        money_values=money,
        percent_values=percent,
        xrefs=len(_XREF.findall(text)),
        table_lines=table_lines,
        table_shaped=table_shaped,
        furniture_risk=furniture_risk,
        size_tier=size_tier_of(len(text)),
        risk_tier=risk_tier_of(furniture_risk),
        rule_form=forms[0] if forms else UNKNOWN,
        rule_forms=forms,
        rule_form_signals=signals,
        role=role,
        pair_obligations=pairs,
        formula_branches=formulas,
        pair_obligation_tier=pair_tier_of(pairs),
        has_formula_branch=UNKNOWN
        if formulas is None
        else ("yes" if formulas > 0 else "no"),
    )
