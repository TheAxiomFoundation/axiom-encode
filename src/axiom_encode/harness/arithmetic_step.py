"""Entries for words that only describe an arithmetic step.

"The excess (if any) of A over B", "A (or, if greater, the B)" and "If the amount is not a
multiple of $50, such amount shall be rounded to the next lowest multiple of $50" hold a
condition word, but ask no fact: the step itself answers it. An entry with the reading
`arithmetic_step` says so for one of these three printed forms. The pair of cases for that
word then falls away if one rule quotes the words and is this step and nothing else.
Which amounts belong to the step is for the reviewers.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any, NamedTuple

from .entry_evidence import covers, is_plain, occurrences, quotes, sets_something

# Plain words that name an amount, and no word that can state a condition.
_WORD = (
    r"(?!(?:and|are|except|if|is|not|only|or|provided|subject|that|unless|when|where|"
    r"which|who|whose|without)\b)[a-z]+(?:-[a-z]+)*"
)
_PLACE = r"(?:(?:sub)?(?:section|paragraph)|(?:sub)?clause)\s+(?:\([0-9A-Za-z]{1,5}\))+"


class Form(NamedTuple):
    """The whole printed words of an entry, its step and the questions that it has to ask.

    ``cue`` is the condition word that the step answers. In ``steps``, each capital letter
    stands for the plain name of another amount. The first question is about the source,
    the second about the file under review.
    """

    printed: re.Pattern[str]
    cue: str
    steps: tuple[str, ...]
    questions: tuple[str, str]


FORMS = {
    "excess_if_any": Form(
        re.compile(r"excess \(if any\) of"),
        "(if any)",
        ("max(0, A - B)", "max(A - B, 0)"),
        (
            "Which amount is taken from which, for whom (each person, each activity or "
            "all together), and what does the page do with the excess: pay it, use it "
            "as a limit, or take it into another step?",
            "Does the file take exactly these two amounts, each whole and not already "
            "limited or netted with another, for the same people, and then use the "
            "excess just as the page says, with no step left out and none added?",
        ),
    ),
    "greater_of": Form(
        re.compile(rf"\(or, if greater, the(?:\s+{_WORD}){{1,8}}\)", re.ASCII),
        "if greater",
        ("max(A, B)",),
        (
            "Which two amounts does the page compare, and what does it work out from "
            "the greater one: from all of it, or only from the part above another "
            "amount?",
            "Does the file compare exactly these two amounts, work out from the "
            "greater one exactly what the page says, and use it nowhere else?",
        ),
    ),
    "rounding_applies": Form(
        re.compile(
            r"If\s+(?:any|the)\s+(?:dollar\s+)?amount"
            rf"(?:\s+in\s+{_PLACE})?(?:,\s+after\s+being\s+increased\s+under\s+{_PLACE},)?"
            r"\s+is\s+not\s+a\s+multiple\s+of\s+\$([1-9]\d*),\s+such\s+amount\s+shall\s+be"
            r"\s+rounded\s+to\s+the\s+next\s+lowest\s+multiple\s+of\s+\$\1\.",
            re.ASCII,
        ),
        "If",
        ("floor(A / U) * U",),
        (
            "Which amount is rounded, after which steps, and how many times?",
            "Does the file round exactly this whole amount, not only the increase and "
            "not an amount already rounded, down to this multiple, and leave the "
            "result as it is?",
        ),
    ),
}


def valid(row: Mapping[str, Any]) -> bool:
    """Whether an entry prints the form that it names."""

    form = FORMS.get(row["step"]) if isinstance(row["step"], str) else None
    return form is not None and form.printed.fullmatch(row["text"]) is not None


def questions(row: Mapping[str, Any]) -> tuple[str, ...]:
    """What the reviewer of a file has to answer: about the page, then about the file."""

    return FORMS[row["step"]].questions


def has_condition(text: str) -> bool:
    """Whether the check reads a condition word in these words."""

    from . import source_completeness as sc

    return bool(sc._source_exception_or_applicability_matches(text))


def stands_alone(row: Mapping[str, Any], text: str) -> bool:
    """Whether the words end where the source's words end and hold no other condition."""

    start = row["physical_start"]
    before, after = text[:start][-1:], text[start + len(row["text"]) :][:1]
    if before.isalnum() or after.isalnum():
        return False
    if row["text"].endswith(".") and after.strip():
        # "$50." in "$50.25" ends no sentence.
        return False
    return not has_condition(row["text"].replace(FORMS[row["step"]].cue, " ", 1))


def _tokens(formula: str, more: str) -> tuple[tuple[str, str, int, int], ...]:
    """A formula of plain words and ``more`` as RuleSpec reads it: a path is one token."""

    from . import source_completeness as sc

    plain = is_plain(formula, more=more)
    return (sc._rulespec_formula_tokens(formula) or ()) if plain else ()


def _is_step(step: str, formula: str) -> bool:
    """Whether a formula is the step and nothing else, with plain names as its amounts."""

    found = _tokens(formula, "*/,-")
    for shape in FORMS[step].steps:
        names: dict[str, str] = {}
        # Both end in a token without words, so another length is another formula.
        if found and all(
            value
            == (
                names.setdefault(word, value)
                if kind == "IDENT" and len(word) == 1
                else word
            )
            for (_, word, *_), (kind, value, *_) in zip(
                _tokens(shape.lower(), "*/,-"), found, strict=False
            )
        ):
            return len(set(names.values())) == len(names)
    return False


def _reads(rule: Mapping[str, Any]) -> set[str]:
    """The names that a rule with one version reads. With another version it gives none."""

    versions = rule.get("versions") or ()
    if len(versions) != 1:
        return set()
    formula = " ".join(str(versions[0].get("formula", "")).split())
    tokens = _tokens(formula, "+-*/,:<>=!.[]")
    if "ASSIGN" in {kind for kind, *_ in tokens}:
        # Here a name can be an argument.
        return set()
    return {
        value
        for (before, *_), (_, value, *_), (after, *_) in zip(
            (("", "", 0, 0), *tokens), tokens, tokens[1:]
        )
        # A name can also be a function or a field of a row. A path is one token.
        if before != "DOT" and after not in ("LPAREN", "DOT")
    }


def _reaches(reader: str, name: str, reads: Mapping[str, set[str]]) -> bool:
    """Whether a rule reads another one, itself or through other rules."""

    seen: set[str] = set()
    pending = [reader]
    while pending:
        read = reads.get(pending.pop(), set()) - seen
        if name in read:
            return True
        seen |= read
        pending += read
    return False


def is_carried(
    row: Mapping[str, Any],
    text: str,
    others: Iterable[Mapping[str, Any]],
    cited: Iterable[str],
    clause: Iterable[str],
    payload: Mapping[str, Any],
) -> bool:
    """Whether one rule of the clause quotes the entry's words and is its step.

    ``others`` are the other entries of this kind for the text. ``cited`` names the derived rules whose `source` cites the clause itself,
    ``clause`` all that the check takes for the clause, also by a quote. One rule of the
    module, of whatever kind, quotes all of the words at their place. It is one of the
    first, gives an amount, has one version, and its formula is the step alone. Every other
    amount of the clause, and every rule that quotes a part of the words, reads this rule
    or is read by it, only through rules with one version. The rule quotes the words of no
    other entry.
    """

    from . import source_completeness as sc

    place, *elsewhere = (
        (entry["physical_start"], entry["physical_start"] + len(entry["text"]))
        for entry in (row, *others)
    )
    rules = {rule["name"]: rule for rule in payload["rules"]}
    quoted = {
        name: [quote for _path, _cite, quote in quotes(rule)]
        for name, rule in rules.items()
    }
    whole = [
        n for n, found in quoted.items() if any(covers(text, q, *place) for q in found)
    ]
    if (
        len(whole) != 1
        or len(rules) != len(payload["rules"])
        # Such a record gives a rule another value than its formula's.
        or sets_something(payload)
    ):
        return False
    step = whole[0]
    if any(
        covers(text, quote, *other) for quote in quoted[step] for other in elsewhere
    ):
        return False
    versions = rules[step]["versions"]
    reads = {name: _reads(rule) for name, rule in rules.items()}
    parts = {
        name
        for name, found in quoted.items()
        if any(
            a < place[1] and place[0] < b
            for q in found
            for a, b in occurrences(text, q)
        )
    }
    amounts = {
        name
        for name in clause
        if str(rules[name].get("dtype")).lower() not in ("boolean", "judgment")
    }
    return (
        step in amounts.intersection(cited)
        and len(versions) == 1
        and versions[0].keys() <= {"effective_from", "effective_to", "formula"}
        and _is_step(row["step"], str(versions[0]["formula"]))
        and any(
            sc._formula_proof_version_index(sc._normalize_atom_path(path)) == 0
            and cite.strip("/").lower() == row["citation_path"].lower()
            and covers(text, quote, *place, once=True)
            for path, cite, quote in quotes(rules[step])
        )
        and all(
            _reaches(step, other, reads) or _reaches(other, step, reads)
            for other in (amounts | parts) - {step}
        )
    )


def explain(issues: list[str], clause: str, row: Mapping[str, Any]) -> None:
    """Say on the finding that lists the entry's clause what would meet the entry."""

    from . import source_completeness as sc

    pair = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    for place, issue in enumerate(issues):
        if getattr(issue, "check", None) == pair and f"{clause} [" in issue:
            hint = (
                f" For `{row['text']}`, no pair of cases is needed if one derived rule is"
                " the step itself: its `source` cites this clause, it has one version, its"
                f" whole formula is `{FORMS[row['step']].steps[0]}` on one line with a plain"
                " lower-case name for each capital letter, and its formula proof quotes all"
                " of these words in a passage that stands once in the source. No other rule"
                " quotes all of them, and no rule of the file has a relation of the type"
                " `sets`. Every other amount of this clause, and every rule that quotes a"
                " part of these words, reads that rule or is read by it, only through rules"
                " with one version. Each entry of this kind needs a rule of its own."
            )
            issues[place] = sc.retype(issue, issue + hint)
            return
