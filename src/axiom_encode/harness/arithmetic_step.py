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

from .entry_evidence import (
    covers,
    holds,
    is_plain,
    occurrences,
    quotes,
    sets_something,
)

# Plain words that name an amount, and no word that can state a condition.
_WORD = (
    r"(?!(?:and|are|except|if|is|not|only|or|provided|subject|that|unless|when|where|"
    r"which|who|whose|without)\b)[a-z]+(?:-[a-z]+)*"
)
_PLACE = r"(?:(?:sub)?(?:section|paragraph)|(?:sub)?clause)\s+(?:\([0-9A-Za-z]{1,5}\))+"
# The functions of the formula language. RuleSpec reads `(floor)(rent)` as a call.
_FUNCTIONS = frozenset(
    "abs all any calendar_years_to_months ceil count count_over_periods count_where "
    "date_add_days date_add_months date_add_years days_between exactly_one exists floor "
    "input_for_year len max max_over_periods max_where min min_over_periods min_where "
    "only only_related round sum sum_over_periods sum_top_n_over_periods "
    "sum_where".split()
)
_HYPHENS = frozenset("-\u00ad\u2010\u2011\u2012\u2013\u2212\ufe63\uff0d")


class Form(NamedTuple):
    """The whole printed words of an entry, its step and the questions that it has to ask.

    ``cue`` holds the condition words that the step answers. In ``steps``, `a`, `b` and `u`
    stand for the plain names of two amounts, and everything else stands for itself. The
    first question is about the source, the second about the file under review.
    """

    printed: re.Pattern[str]
    cue: str
    steps: tuple[str, ...]
    questions: tuple[str, str]


FORMS = {
    "excess_if_any": Form(
        re.compile(r"excess \(if any\) of"),
        "if any",
        ("max(0, a - b)", "max(a - b, 0)"),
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
        ("max(a, b)",),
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
        ("floor(a / u) * u",),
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


def cue(row: Mapping[str, Any]) -> tuple[int, int]:
    """The place in the source of the condition words that the step answers."""

    words = FORMS[row["step"]].cue
    start = row["physical_start"] + row["text"].index(words)
    return start, start + len(words)


def _is_edge(beside: str) -> bool:
    """Whether a word ends here: at a blank, a bracket or a mark, and at no hyphen.

    ``beside`` is the text from the edge on, read away from the words.
    """

    return (
        not beside
        or (beside[0].isspace() or beside[0] in '()[]{}.,;:"\u201c\u201d\u2014')
        and beside.lstrip()[:1] not in _HYPHENS
    )


def stands_alone(row: Mapping[str, Any], text: str) -> bool:
    """Whether the words end where words of the source end."""

    start = row["physical_start"]
    before, after = text[:start][::-1], text[start + len(row["text"]) :]
    if not _is_edge(before) or not _is_edge(after):
        return False
    # "$50." in "$50.25" ends no sentence.
    return not (row["text"].endswith(".") and after[:1].strip())


def _is_step(step: str, formula: str) -> bool:
    """Whether a formula is the step, sign for sign, with plain names as its amounts."""

    from . import source_completeness as sc

    for shape in FORMS[step].steps:
        seen: set[str] = set()
        pattern = ""
        for part in re.split(r"\b([abu])\b", shape):
            if part not in ("a", "b", "u"):
                pattern += re.escape(part)
            elif part in seen:
                pattern += f"(?P={part})"
            else:
                seen.add(part)
                pattern += f"(?P<{part}>[a-z_][a-z0-9_]*)"
        found = re.fullmatch(pattern, formula)
        if found:
            names = found.groupdict().values()
            kinds = {(sc._rulespec_formula_tokens(n) or (("",),))[0][0] for n in names}
            return kinds == {"IDENT"} and len(set(names)) == len(names)
    return False


def _formulas(rule: Mapping[str, Any]) -> list[str]:
    return [str(version.get("formula", "")) for version in rule.get("versions") or ()]


def _names_a_function(payload: Mapping[str, Any]) -> bool:
    """Whether a rule, a fact or an import of the file is named like a function."""

    names = {rule["name"] for rule in payload["rules"]}
    names |= {
        str(address).rpartition("#")[2] for address in payload.get("imports") or ()
    }
    names |= {
        str(fact.get("name") if isinstance(fact, Mapping) else fact)
        for fact in payload.get("inputs") or ()
    }
    # A fact needs no entry of its own: a formula can just read it.
    word = re.compile(rf"\b(?:{'|'.join(sorted(_FUNCTIONS))})\b(?!\s*\()")
    return bool(names & _FUNCTIONS) or any(
        word.search(re.sub(r"#[^\n\r]*", " ", formula))
        for rule in payload["rules"]
        for formula in _formulas(rule)
    )


def _reads(formula: str) -> set[str]:
    """The names that a formula reads, or none if it could be read otherwise."""

    from . import source_completeness as sc

    formula = " ".join(formula.split())
    if not is_plain(formula, more="+-*/,:<>=!.[]"):
        return set()
    tokens = sc._rulespec_formula_tokens(formula) or ()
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
    """Whether a rule reads another one, itself or through rules of ``reads``."""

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
    span: tuple[int, int],
    cited: set[str],
    parts: set[str],
    payload: Mapping[str, Any],
) -> bool:
    """Whether one rule of the clause quotes the entry's words and is its step.

    ``others`` are the other entries of this kind for the text. ``span`` is the clause's
    place in the text. ``cited`` names the derived rules whose `source` cites the clause
    itself, and ``parts`` those that cite a part of it.

    One rule of the file, of whatever kind, quotes all of the words. It is one of the
    first, derived, gives `Money`, and its formula is the step alone. It quotes the words
    of no other entry. Tied to it, itself or through other rules, is every other amount
    that cites or quotes the clause, and every rule that quotes a part of the words. Each
    rule on the way, both ends included, and each rule that reads the step has exactly one
    version, from the step's first day and without a last day.
    """

    from . import source_completeness as sc
    from .reviewed_readings import related

    unit = row["citation_path"]
    place, *elsewhere = (
        (entry["physical_start"], entry["physical_start"] + len(entry["text"]))
        for entry in (row, *others)
    )
    rules = {rule["name"]: rule for rule in payload["rules"]}
    if (
        len(rules) != len(payload["rules"])
        # Such a record gives a rule another value than its formula's.
        or sets_something(payload)
        or _names_a_function(payload)
    ):
        return False
    quoted = {name: quotes(rule) for name, rule in rules.items()}
    # Quotes that aren't in the unit's own text: they begin or end in the text above.
    above = {
        name: [
            quote
            for _path, cite, quote in found
            if related(cite or unit, unit) and not occurrences(text, quote)
        ]
        for name, found in quoted.items()
    }

    def has_words(name: str, start: int, end: int) -> bool:
        return any(
            covers(text, quote, start, end) for *_, quote in quoted[name]
        ) or any(holds(quote, text[start:end]) for quote in above[name])

    def has_a_part(name: str, start: int, end: int) -> bool:
        return any(
            a < end and start < b
            for *_, quote in quoted[name]
            for a, b in occurrences(text, quote)
        )

    def cuts_the_words(quote: str) -> bool:
        """Whether a quote of the text above ends or begins among the words."""

        quote, words = " ".join(quote.split()), " ".join(row["text"].split())
        # One or two letters could be the end or the start of any word.
        return any(
            quote.endswith(words[:n]) or quote.startswith(words[-n:])
            for n in range(3, len(words))
        )

    whole = [name for name in rules if has_words(name, *place)]
    if len(whole) != 1 or any(has_words(whole[0], *other) for other in elsewhere):
        return False
    (step,) = whole
    version = rules[step]["versions"][0]
    # The rules that hold as long as the step, with what each one reads.
    reads = {
        name: _reads(*_formulas(rule))
        for name, rule in rules.items()
        if len(rule.get("versions") or ()) == 1
        and rule["versions"][0].get("effective_from") == version["effective_from"]
        and rule["versions"][0].get("effective_to") is None
    }
    readers = {
        name
        for name, rule in rules.items()
        if re.search(rf"\b{step}\b", str(rule.get("versions")))
    }
    tied = {
        name
        for name, rule in rules.items()
        if (
            name in cited | parts
            or rule.get("kind") == "derived"
            and has_a_part(name, *span)
        )
        and rule.get("dtype") != "Judgment"
    }
    tied |= {
        name
        for name in rules
        if has_a_part(name, *place) or any(map(cuts_the_words, above[name]))
    }
    return (
        step in cited
        and rules[step].get("kind") == "derived"
        and rules[step].get("dtype") == "Money"
        and version.keys() <= {"effective_from", "effective_to", "formula"}
        and _is_step(row["step"], version["formula"])
        and any(
            sc._formula_proof_version_index(sc._normalize_atom_path(path)) == 0
            and cite.strip("/").lower() == unit.lower()
            and covers(text, quote, *place, once=True)
            for path, cite, quote in quoted[step]
        )
        and readers | tied <= reads.keys()
        and all(
            _reaches(step, name, reads) or _reaches(name, step, reads)
            for name in tied - {step}
        )
    )
