"""Take a reviewed entry for one demand that a file can't meet at the place that asks it.

A pair of cases can't switch an output of another module, and no case of this file can stand
at a printed number that another module applies. For these two the entry names the output of
the other module. A line that ends in "if:" holds no fact either: the items of the list below
it do. For this one the entry names the file's own rule for each item and the file's result.

The entry stands for one exact place in one exact text. The check compares only that it asks
about this very place, that no pair of this file fits the condition there, and

* that the file imports the output for one of its rules, or for a number that a description
  names it;
* or that one rule joins the rules of the items and holds no more, that nothing but a yes or
  no stands beside this list, and that cases show the result with none of the items met, with
  each one alone and with all.

What the file does beyond that is for the reviewer of each version of the file. A note in the
check's output names each entry that was used.
"""

import calendar
import hashlib
import json
import re

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

from . import entry_evidence as evidence
from .decided_elsewhere import (
    _ADDRESS,
    _FIELDS,
    _answers,
    _keys,
    _module,
    _tree,
    in_definitions,
)

CHECK_ANSWERED_ELSEWHERE = declare_check(
    "complete-source-unit:tests/answered-elsewhere",
    title="A reviewed entry says that this place has its answer elsewhere",
    requires="The entry's questions have written answers for this version of the file.",
    why=(
        "The check asks here for a pair of cases, or for a case at a printed number, that"
        " this file can't have. A reviewed entry names where the answer stands, and its"
        " questions are for a reviewer of this file."
    ),
    fix=(
        "Answer each question under the entry's `reviewer_must_verify` and note the SHA-256"
        " of the file, its cases, the entry and the other file if the entry names one. The"
        " module can't clear this note."
    ),
    cause="validator",
    gate="ci",
    site="axiom_encode/harness/answered_elsewhere.py:notes",
    enforcement="advisory",
)

_KEYS = {"citation_path", "output", "demand"}
_LIST = {"items", "join", "result", "effect", "demand"}
_HOLDS = {"holds": True, "not_holds": False}
# The engine also takes the short names, and all four beside the name of a rule.
_DAYS_OF_A_VERSION = {"effective_from", "effective_to", "from", "to"}
_CASES = {
    "or": "with none of them met, with each one alone, and with all",
    "and": "with all of them met, with each one alone missing, and with none",
}
# "Paragraph (1) shall not apply if:" has one condition: these words are its result.
_RESULT = re.compile(r"(?:shall|does)\s+not\s+apply", re.IGNORECASE)
# "If the member is:" says no more than "if:" where the clause speaks of this member.
_BARE = re.compile(
    r"(?:if|unless|when)(?:\s+(?:the|such)\s+(?P<one>[a-z]+)\s+(?:is|are))?\s*[:\u2014]",
    re.IGNORECASE,
)
_ARTICLE = r"(?:an?|any|each|every|no|all|the)\s+"
_VERB = r"(?:shall|may|must|will|can|cannot|is|are|does|do|has|have)"
# A second list, or a limit that the check for conditions doesn't read as one.
_MORE = re.compile(
    r"[:;\u2013\u2014]|\b(?:after|before|during|once|only|provided|that|until|where|"
    r"which|while|who|whom|whose|within|without)\b",
    re.IGNORECASE,
)
_WRITTEN = (
    "Answer these questions in writing for every new version of the file or of its cases."
    " The answers carry the SHA-256 of the file, its cases{other} and this entry."
)
_DAYS = (
    "On the first day of the rule, and on every day on which it or anything it reads changes,"
    " also a day that a formula compares with: is the result right? Work out two cases on each"
    " of these days, one with {this} and one without."
)
_LEFT_OUT = (
    " Does the page put a condition on {these} that the file leaves out? Write the page's"
    " words for every condition there, and beside each the file's own fact or rule for it."
)
_RESULTS = (
    "Take each result that the sentence and the list under it govern and that no other rule"
    " of this file reads."
)
_THERE = (
    "Open {citation_path}. Quote its sentence and the other file's rule for {address}, and"
    " say when that rule holds. Is it the output that these words mean, of the same person or"
    " household and for the same month?"
)
_QUESTIONS = {
    "pair": (
        _WRITTEN,
        _THERE,
        _DAYS,
        "Does this output alone decide the condition? If a second one does too, directly or"
        " through another rule, the entry is wrong.",
        _RESULTS + " Work it out for every combination of this output with the other"
        " conditions on the page, also those in which they aren't met. Is each one right?",
        _RESULTS + " Does one turn on anything that the page doesn't name?" + _LEFT_OUT,
        "Which rules read the output, also through a rule that hands it on, and what does"
        " each do with it? Does one that should read it not do so?",
    ),
    "case_at_number": (
        _WRITTEN,
        _THERE,
        _DAYS,
        "This file may state the number as a parameter. Does any of its rules apply the limit"
        " by itself, in any spelling (0.5, 50 / 100, income / 2), or give the amount itself, or"
        " does the file ask for it? Then the entry doesn't fit the file.",
        "Does one named amount hold exactly this number, with its unit, on every day?",
        "Work out the other file's result just below, exactly at and just above the number."
        " Which case in its table stands exactly at it? Does it read the number from here, for"
        " the same quantity? If nobody has written and read that file yet, the entry is wrong."
        " It needn't be on main.",
    ),
    "opening": (
        _WRITTEN,
        "Count the items on the page first. Then quote the words of each beside the formula of"
        " its rule: {items}. Is an item left out, or is one of these no item? Does the rule ask"
        " for exactly what the item asks, of the same person and at the same time? For each"
        " condition inside an item, work out two cases that differ only in it, with the last"
        " result in each.",
        "The words between the items and behind the last one: is there an item among them, and"
        " which rule holds the rest?",
        'The page joins the items by "{join}", and the cases show {result} {cases}. When the'
        " list is met, this result {met}. Do the page's own words say the same? Quote them. Is"
        " this the file's last result for the list? Write down what else decides it. Is that on"
        " the page, is it the same in all these cases, and does it let the list show, also when"
        " two items are met at once?",
        "Write out the words before the colon and mark every condition in them, also one"
        ' without an "if". Which rule holds each, and which two cases show it?'
        + _LEFT_OUT,
        "Which other results have to follow this list? Work out one case for each.",
        _DAYS,
    ),
}


def address(row):
    by = row["answered_by"]
    return f"{_module(by['citation_path'])}#{by['output']}"


def _items(by):
    return ", ".join(f"{mark} {rule}" for mark, rule in by["items"].items())


def questions(row):
    """What the reviewer has to answer, in these words."""
    by = row["answered_by"]
    if by["demand"] == "opening":
        words = {"items": _items(by), "join": by["join"], "result": by["result"]}
        words |= {"cases": _CASES[by["join"]], "other": "", "this": "the list met"}
        words |= {"met": "holds" if by["effect"] == "raises" else "doesn't hold"}
        words["these"] = f"the list, on one of its items, or on {by['result']},"
    else:
        words = {"address": address(row), "citation_path": by["citation_path"]}
        words |= {"other": ", the other file", "this": "the output"}
        words["these"] = "one of them"
    return [question.format(**words) for question in _QUESTIONS[by["demand"]]]


class Contradiction(ValueError):
    """Two cases agree in the list and in all that stands beside it, but not in the result."""

    def __init__(self, first, second, result):
        super().__init__(
            f" The cases `{first}` and `{second}` agree on whether the list is met and in"
            f" everything that {result} reads beside it, but not in this result."
        )


def _right(fits, field):
    """It's an error with this field's name if the entry doesn't have it right."""
    if not fits:
        raise ValueError(f"`answered_by.{field}`")


def _is_address(value):
    return isinstance(value, str) and _ADDRESS.fullmatch(value) is not None


def _module_at(path, field):
    """The module for a path. It's an error with the field's name if there is none."""
    try:
        return _module(path)
    except ValueError as error:
        raise ValueError(f"`{field}`") from error


def valid(row):
    """One output of another module, or a rule of this one for each item and a result.

    An error names the first field that isn't right.
    """
    by, cite = row["answered_by"], row["citation_path"]
    if not isinstance(by, dict) or not isinstance(cite, str):
        return False
    own, demand = f"{_module_at(cite, 'citation_path')}#", by.get("demand")
    _right(isinstance(demand, str) and demand in _QUESTIONS, "demand")
    if demand == "opening":
        if by.keys() != _LIST:
            raise ValueError(
                "`answered_by` for a list holds `items` by their marks and exactly"
                f" {', '.join(sorted(_LIST))}, not {', '.join(sorted(map(str, by)))}"
            )
        items = by["items"]
        _right(isinstance(items, dict) and len(items) > 1, "items")
        _right(str(by["join"]) in _CASES, "join")
        _right(str(by["effect"]) in ("raises", "lowers"), "effect")
        for mark, rule in items.items():
            _right(
                re.fullmatch(r"\(\w+\)", mark) is not None
                and _is_address(rule)
                and rule.startswith(own),
                f"items {mark}",
            )
            same = " and ".join(m for m, other in items.items() if other == rule)
            _right(same == mark, f"items {same}")
        result = by["result"]
        _right(
            _is_address(result)
            and result.startswith(own)
            and result not in items.values(),
            "result",
        )
        return True
    if by.keys() != _KEYS:
        raise ValueError(
            f"`answered_by` holds exactly {', '.join(sorted(_KEYS))}, not"
            f" {', '.join(sorted(map(str, by)))}"
        )
    for field in sorted(_KEYS):
        _right(isinstance(by[field], str) and by[field].strip(" /"), field)
    other = f"{_module_at(by['citation_path'], 'answered_by.citation_path')}#"
    _right(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", by["output"]) is not None, "output")
    _right(
        _is_address(address(row)) and other.casefold() != own.casefold(),
        "citation_path",
    )
    return True


def bare(text):
    """Whether the only condition of a clause is an "if" with a list below it.

    The "if" can name the one that the clause speaks of, as in "if the member is:".
    """
    from . import source_completeness as sc

    words = sc._source_exception_condition_text(text).strip()
    *before, last = sc._source_exception_or_applicability_matches(text) or [None]
    condition = _BARE.fullmatch(words)
    if condition is None or any(not _RESULT.fullmatch(cue.group()) for cue in before):
        return False
    between = text[before[0].end() : last.start()].strip() if before else ""
    one = condition["one"]
    return not between if one is None else _speaks_of(one, text, before, last, between)


def _speaks_of(one, text, before, last, between):
    """Whether a clause says something of this one and holds no other list or limit.

    The one is its subject, or stands alone behind "shall not apply to". It's named once.
    """
    from . import source_completeness as sc

    said = sc._strip_source_clause_marker(text[: last.start()]).strip()
    if before:
        form, words = rf"to\s+(?:{_ARTICLE})?{one}", between
    else:
        form, words = rf"(?:{_ARTICLE})?{one}\s+{_VERB}\b.*", said
    return (
        re.fullmatch(form, words, re.IGNORECASE | re.DOTALL) is not None
        and len(re.findall(rf"\b{one}\b", said, re.IGNORECASE)) == 1
        and _MORE.search(said) is None
    )


def _comes_back(rule):
    """Whether an earlier version counts again after the last one has ended."""
    spans = sorted(
        (str(v.get("effective_from") or ""), str(v.get("effective_to") or "9999"))
        for v in rule.get("versions") or ()
    )
    return any(end > spans[-1][1] for _start, end in spans[:-1])


def _is_name(word):
    """Whether the formula language reads this word as one name."""
    from . import source_completeness as sc

    tokens = [token[:2] for token in sc._rulespec_formula_tokens(word) or ()]
    return tokens == [("IDENT", word), ("EOF", "")]


def _tokens(rule):
    """Each formula of a rule as the repository's own tokenizer reads it: kinds and words.

    A comment, a quoted text and a word of the language are no names there. It's an error if
    a formula can't be read.
    """
    from . import source_completeness as sc

    found = []
    for version in rule.get("versions") or ():
        formula = str(version.get("formula") or "")
        # The engine reads all formulas of a file as one text, so this could go on in another.
        tokens = '"""' not in formula and sc._rulespec_formula_tokens(formula)
        if not tokens or any(kind == "PATH" for kind, *_ in tokens):
            raise ValueError("a formula that can't be read")
        found.append([(kind, word) for kind, word, *_ in tokens])
    return found


def _on_one_line(formula):
    """A formula on one line.

    The formula language skips these characters. A remark stays one: it's no plain formula.
    """
    return " ".join(re.split(r"[ \t\n\r\v\f]+", formula)).strip(" ")


def _is_plain(rule):
    """Whether a rule is a plain yes or no: names, and, or, not and brackets."""
    versions = [
        version | {"formula": _on_one_line(formula)}
        if isinstance(formula := version.get("formula"), str)
        else version
        for version in rule.get("versions") or ()
    ]
    return _tree(rule | {"versions": versions}) is not None


def _joined(rule, join):
    """The names that each formula of a rule joins by this one word.

    Brackets change nothing where every name stands beside the same word.
    """
    return [
        re.sub(r"[ ()]+", " ", _on_one_line(str(version.get("formula"))))
        .strip(" ")
        .split(f" {join} ")
        for version in rule.get("versions") or ()
    ]


def _names(rule):
    """All names in a rule's formulas."""
    return {word for each in _tokens(rule) for kind, word in each if kind == "IDENT"}


def _reads(rule, name):
    """Whether a formula reads this name itself, not a function or a field of another row."""
    return any(
        (kind, word) == ("IDENT", name)
        and before not in ("DOT", "FK")
        and after not in ("DOT", "FK", "LPAREN")
        for each in _tokens(rule)
        for (before, _), (kind, word), (after, _) in zip(
            [("", ""), *each], each, each[1:]
        )
    )


def _below(name, rules, stop):
    """This name and all that it reads, also through other rules, down to ``stop``."""
    found, more = set(), {name}
    while more:
        found |= more
        more = {
            word for one in (more & {*rules}) - stop for word in _names(rules[one])
        } - found
    return found


def _way(rules, items, result, joins):
    """The rules from the result down to the join, and what they read beside it, or ``None``.

    Each of these rules is a plain yes or no. ``None`` means that one isn't, that the result
    doesn't read the join, or is the join itself, or that it reads the rule of an item beside
    the join too.
    """
    way, beside, todo, reached = set(), set(), {result} - joins, False
    while todo:
        name = todo.pop()
        way.add(name)
        if not _is_plain(rules[name]):
            return None
        for word in _names(rules[name]):
            below = _below(word, rules, joins)
            if below & {*items}:
                return None
            reached |= word in joins
            if not below & joins:
                beside.add(word)
            elif word not in joins | way:
                todo.add(word)
    return (way, beside) if reached else None


def _is_dated(rule):
    """Whether a rule has its formulas and their days only where this check reads them."""
    return not rule.keys() & {"formula", *_DAYS_OF_A_VERSION} and all(
        version.keys() <= {"effective_from", "effective_to", "formula", "values"}
        for version in rule.get("versions") or ()
    )


def _start(rules):
    """The last day on which one of these rules changes."""
    versions = [version for rule in rules for version in rule.get("versions") or ()]
    return max(str(version.get("effective_from") or "") for version in versions)


def _period(case):
    """The first and the last day of a case, however it writes its period."""
    from . import source_completeness as sc

    first = sc._case_runtime_period_start(case)
    if first is sc._UNRESOLVED_CONDITION_VALUE:
        raise ValueError("no period that the runner takes, or one that ends first")
    period = case["period"]
    if isinstance(period, dict):
        return first.isoformat(), str(period["end"])
    day = calendar.monthrange(first.year, first.month)[1]
    last = first.replace(day=day) if isinstance(period, str) else first
    return first.isoformat(), last.isoformat()


def _fact(case, name, module):
    """What a case gives for a fact of this file. It's an error if it isn't there once."""
    from . import source_completeness as sc

    (key,) = (k for k in case["input"] if name in sc._input_key_names(k))
    owner, _, said = str(key).rpartition("#")
    if owner not in ("", module) or said.removeprefix("input.") != name:
        raise ValueError("a fact of another module")
    # The runner takes every other value, also "holds", for a text or a number.
    if type(case["input"][key]) is not bool:
        raise ValueError("no plain yes or no")
    return case["input"][key]


def _gives(case, name):
    """Whether a case names this rule, as an input or as a result. No value counts.

    It's an error if the case has no such parts.
    """
    from . import source_completeness as sc

    if not isinstance(case["output"], dict) or not isinstance(
        case.get("input") or {}, dict
    ):
        raise ValueError("a case without inputs or results by name")
    return any(name in sc._input_key_names(key) for key in _keys(case))


def _worked_out(row, payload, cases):
    """Whether cases that agree in all else show the result as the page joins the items.

    Only stated answers count, and no quote is read. One rule joins the rules of the items
    and holds no more. What the result reads beside it is a yes or no that each case with the
    result states, and it stays the same in those that show the list. If one of the cases
    with the result can't be read, the entry doesn't count. If two of them contradict each
    other, ``Contradiction`` names them.
    """
    from . import source_completeness as sc

    by, module = row["answered_by"], _module(row["citation_path"])
    names = [a.partition("#")[2] for a in (*by["items"].values(), by["result"])]
    *items, result = names
    rules = {rule["name"]: rule for rule in payload["rules"]}
    imports = [address.partition("#")[2] for address in payload.get("imports") or ()]
    facts = {fact["name"]: fact for fact in payload.get("inputs") or ()}
    # Each name belongs to one rule, fact or import, and no rule sets a value elsewhere.
    count = sum(map(len, (payload["rules"], payload.get("inputs") or (), imports)))
    own = {*rules, *facts, *imports}
    if count != len(own) or not all(map(_is_name, own)):
        return False
    if evidence.sets_something(payload):
        return False
    # The cases stand after the last start, so no version may count again after it.
    if any(_comes_back(rule) or not _is_dated(rule) for rule in rules.values()):
        return False
    joins = {
        name
        for name, rule in rules.items()
        if sorted(items) in map(sorted, _joined(rule, by["join"]))
    }
    if any(
        (rule.get("kind"), rule.get("dtype")) != ("derived", "Judgment")
        or len(rule.get("versions") or ()) != 1
        or rule.keys() - _FIELDS
        for rule in (rules.get(name, {}) for name in (*names, *joins))
    ) or not all(_is_plain(rules[name]) for name in joins):
        return False
    found = _way(rules, items, result, joins)
    if found is None:
        return False
    way, beside = found
    # Beside the list stand rules that hold or don't hold, and yes-or-no facts.
    told, given = sorted(beside & {*rules}), sorted(beside & {*facts})
    if (
        beside - {*rules, *facts}
        or any(
            (rules[name].get("kind"), rules[name].get("dtype"))
            != ("derived", "Judgment")
            for name in told
        )
        or any(
            facts[name].get("dtype") not in ("Boolean", "Judgment") for name in given
        )
    ):
        return False
    newest = _start(rules.values())
    settled = _start(rules[name] for name in {*names, *way, *joins})
    met_by, size = all if by["join"] == "and" else any, len(items)
    alone = {
        tuple((i == n) == (met_by is any) for i in range(size)) for n in range(size)
    }
    wanted = alone | {(False,) * size, (True,) * size}
    shown_at, answers = {}, {}
    for number, case in enumerate(cases, 1):
        try:
            # What a case tells an outside program is nothing that this file reads.
            case = {key: part for key, part in case.items() if key != "oracle_inputs"}
            if not _gives(case, result):
                continue
            title = case.get("name") or number
            # A row alone in its table is read as the check for pairs reads it.
            flat = sc._sole_row_witness_case(case, rules[result], rules)
            if flat is not None:
                case = {key: part for key, part in flat.items() if key != "tables"}
            period = _period(case)
            if period[0] < settled:
                continue
            # The rows of an imported list stand under its name.
            lists = {str(key).partition("#relation.")[2] for key in case["input"]}
            taken = {*rules, *({*imports} - lists)}
            *met, answer = _answers(case, names, rules, taken, module)
            same = (
                *(_HOLDS[case["output"][f"{module}#{name}"]] for name in told),
                *(_fact(case, name, module) for name in given),
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            return False
        # No version changes after these starts, so these alone decide the result.
        first = answers.setdefault((met_by(met), same), (answer, title))
        if first[0] != answer:
            raise Contradiction(first[1], title, by["result"])
        if period[0] >= newest and answer == (
            met_by(met) == (by["effect"] == "raises")
        ):
            shown_at.setdefault((period, same), set()).add(tuple(met))
    return any(wanted <= seen for seen in shown_at.values())


def _imports(row, payload):
    """Whether a rule reads the entry's output, and every proof for it says the same."""
    from .proof_validator import rule_proof_atoms

    target, name = address(row), row["answered_by"]["output"]
    rules, imports = payload["rules"], payload.get("imports") or ()
    named = [part["name"] for part in (*rules, *(payload.get("inputs") or ()))]
    # Each proof that names this address or this output, also one that isn't read.
    proofs = [
        {
            tuple(str(proof.get(part)) for part in ("target", "output", "hash"))
            for atom in rule_proof_atoms(rule)
            for proof in [atom.get("import")]
            if isinstance(proof, dict)
            and {str(proof.get("target")).strip(), str(proof.get("output")).strip()}
            & {target, name}
        }
        for rule in rules
    ]
    agreed = set().union(*proofs)
    return (
        # The name means this output alone.
        [a for a in {*imports} if "#" not in a or a.rpartition("#")[2] in (name, "")]
        == [target]
        and _is_name(name)
        and name not in named
        and len(agreed) == 1
        and all(
            proof[:2] == (target, name)
            and re.fullmatch(r"sha256:[0-9a-f]{64}", proof[2]) is not None
            for proof in agreed
        )
        and any(found and _reads(rule, name) for rule, found in zip(rules, proofs))
    )


def shown(row, text, payload, cases):
    """Whether the file imports or names the output, or its cases show the list.

    Two cases that contradict each other raise ``Contradiction``, a ``ValueError``.
    """
    if in_definitions(row, text):
        return False
    rules, demand = payload["rules"], row["answered_by"]["demand"]
    if demand == "opening":
        return bare(row["text"]) and _worked_out(row, payload, cases)
    if demand == "pair":
        return _imports(row, payload)
    return any(address(row) in str(rule.get("description")).split() for rule in rules)


def steps(row):
    """What would meet the entry, for the finding on its place."""
    by = row["answered_by"]
    fits = " The entry counts only if no pair of cases of this file fits these words."
    if by["demand"] == "opening":
        return (
            f" For `{row['text']}`, join these rules by `{by['join']}` in one rule that holds"
            f" no more: {_items(by)}. {by['result']} is another rule and reads that one. Give"
            f" cases {_CASES[by['join']]}, in one period, on or after the last change in this"
            f" file. When the list is met, it {by['effect']} the result. The result, and each"
            " rule between it and the list, is made of names, `and`, `or`, `not` and brackets."
            " Beside the list they read only Judgment rules of this file, which read no item's"
            " rule again, and facts that `inputs` declares as Boolean or Judgment. Every case"
            " of the file that gives the result also gives the items' rules and each of these"
            " rules and facts, but no result of another entity. It gives them as a plain case"
            " or the only row of a table, and each fact as `true` or `false`. The rules and"
            f" facts beside the list stay the same in the cases above.{row.get('found', '')}"
            f"{fits}"
        )
    if by["demand"] == "pair":
        return (
            f" For `{row['text']}`, import {address(row)} into the proof of the rule that"
            f" reads it, with this target, this output and its hash. No other proof names one of"
            f" them with another.{fits}"
        )
    return (
        f" For `{row['text']}`, name {address(row)} in a description, between blanks."
    )


class Places:
    """The places that the entries for these demands name, and the entries that were used.

    ``unmet`` holds the entries that the file doesn't meet. They free no place.
    """

    def __init__(self, rows, *demands, unmet=()):
        def named(rows):
            return {
                (row["physical_start"], row["physical_start"] + len(row["text"])): row
                for row in rows
                if row.get("answered_by", {}).get("demand") in demands
            }

        self._named, self._unmet = named(rows), named(unmet)
        self._used, self._asked = {}, []

    def __bool__(self):
        return bool(self._named or self._unmet)

    def frees(self, place, demand, *, fitted=False):
        """Whether an entry takes away this demand, which stands at exactly this place.

        None does for a condition that a pair of cases already fits.
        """
        if place in self._unmet:
            self._asked.append((demand, self._unmet[place]))
        if fitted or place not in self._named:
            return False
        self._used[place] = self._named[place]
        return True

    def advice(self, demands):
        """What would meet the entries at the places of these demands."""
        open_ones = {*map(id, demands)}
        return "".join(
            dict.fromkeys(
                steps(row) for demand, row in self._asked if id(demand) in open_ones
            )
        )

    def notes(self):
        """A note for each entry that took a demand away."""
        return [
            ValidationIssue(
                "[complete-source-unit:tests] The file passes a place under the reviewed"
                f" entry {digest(row)} (`answered_elsewhere`,"
                f" {row['answered_by']['demand']}): `{row['text']}` at {start} of"
                f" {row['citation_path']}, answered by {_where(row)}. A reviewer looks at"
                " what the file does there: the entry's questions need written answers for"
                " this version of the file.",
                check=CHECK_ANSWERED_ELSEWHERE,
                subject=IssueSubject(
                    citation=row["citation_path"], span=f"{start}:{end}"
                ),
            )
            for (start, end), row in sorted(self._used.items())
        ]


def _where(row):
    by = row["answered_by"]
    if by["demand"] != "opening":
        return address(row)
    met = f"when met, it {by['effect']} {by['result']}"
    return f"{_items(by)}; joined by `{by['join']}`; {met}"


def digest(row):
    """The first 16 letters of the entry's SHA-256, with its fields in alphabetical order.

    An entry that names its words by their digest counts as it stands in the list.
    """
    listed = {k: v for k, v in row.items() if k != "text" or "physical_end" not in row}
    return hashlib.sha256(json.dumps(listed, sort_keys=True).encode()).hexdigest()[:16]
