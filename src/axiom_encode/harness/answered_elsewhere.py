"""Take a reviewed entry for one demand that a file can't meet at the place that asks it.

A pair of cases can't switch an output of another module, and no case of this file can stand
at a printed number that another module applies. For these two the entry names the output of
the other module. A line that ends in "if:" holds no fact either: the items of the list below
it do. For this one the entry names the file's own rule for each item and the file's result.

The entry stands for one exact place in one exact text. The check compares only that it asks
about this very place, that no pair of this file fits the condition there, and

* that the file imports the output for one of its rules, or for a number that a description
  names it;
* or that one rule joins the rules of the items and holds no more, and that cases show the
  result with none of the items met, with each one alone and with all.

What the file does beyond that is for the reviewer of each version of the file. A note in the
check's output names each entry that was used.
"""

import hashlib
import json
import re

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

from . import entry_evidence as evidence
from .decided_elsewhere import _ADDRESS, _answers, _module, in_definitions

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
    site="axiom_encode/harness/answered_elsewhere.py:Places.notes",
    enforcement="advisory",
)

_KEYS = {"citation_path", "output", "demand"}
_LIST = {"items", "join", "result", "effect", "demand"}
_CASES = {
    "or": "with none of them met, with each one alone, and with all",
    "and": "with all of them met, with each one alone missing, and with none",
}
# "Paragraph (1) shall not apply if:" has one condition: these words are its result.
_RESULT = re.compile(r"(?:shall|does)\s+not\s+apply", re.IGNORECASE)
_BARE = re.compile(r"(?:if|unless|when)\s*[:\u2014]", re.IGNORECASE)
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
        "Take each result that the sentence and the list under it govern and that no other"
        " rule of this file reads. Work it out for every combination of this output with the"
        " other conditions on the page, also those in which they aren't met. Is each one"
        " right?",
        "Does a result turn on anything that the page doesn't name?" + _LEFT_OUT,
        "Which rules read the output, also through a rule that hands it on, and what does"
        " each do with it? Does one that should read it not do so?",
    ),
    "case_at_number": (
        _WRITTEN,
        _THERE,
        _DAYS,
        "Does any rule use the number in any spelling (0.5, 50 / 100, income / 2), or give the"
        " amount itself, or does the file ask for it? Then the entry doesn't fit the file.",
        "Does one named amount hold exactly this number, with its unit, on every day?",
        "Work out the other file's result just below, exactly at and just above the number."
        " Which case in its table stands exactly at it? Does it read the number from here, for"
        " the same quantity? If that file doesn't exist yet, the entry is wrong.",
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
        words["these"] = (
            "the list, on one of its items, or on the result of the question before this one,"
        )
    else:
        words = {"address": address(row), "citation_path": by["citation_path"]}
        words |= {"other": ", the other file", "this": "the output"}
        words["these"] = "any result of the question before this one"
    return [question.format(**words) for question in _QUESTIONS[by["demand"]]]


def valid(row):
    """One output of another module, or a rule of this one for each item and a result."""
    by, cite = row["answered_by"], row["citation_path"]
    if not isinstance(by, dict) or not isinstance(cite, str):
        return False
    if by.get("demand") == "opening":
        if by.keys() != _LIST or not isinstance(by["items"], dict):
            raise ValueError(
                "`answered_by` for a list holds `items` by their marks and exactly"
                f" {', '.join(sorted(_LIST))}, not {', '.join(sorted(map(str, by)))}"
            )
        items = by["items"]
        named = [*items.values(), by["result"]]
        return (
            by["join"] in _CASES
            and by["effect"] in ("raises", "lowers")
            and len(named) > 2
            and len({*named}) == len(named)
            and all(re.fullmatch(r"\(\w+\)", mark) for mark in items)
            and all(_ADDRESS.fullmatch(rule) for rule in named)
            and {rule.partition("#")[0] for rule in named} == {_module(cite)}
        )
    return (
        by.keys() == _KEYS
        and all(
            isinstance(value, str) and value.strip(" /")
            for value in (cite, *by.values())
        )
        and by["demand"] in _QUESTIONS
        and _ADDRESS.fullmatch(address(row)) is not None
        and _module(by["citation_path"]).casefold() != _module(cite).casefold()
    )


def bare(text):
    """Whether the only condition of a clause is an "if" with a list below it."""
    from . import source_completeness as sc

    words = sc._source_exception_condition_text(text).strip()
    *before, last = sc._source_exception_or_applicability_matches(text) or [None]
    return _BARE.fullmatch(words) is not None and (
        not before
        or len(before) == 1
        and _RESULT.fullmatch(before[0].group()) is not None
        and not text[before[0].end() : last.start()].strip()
    )


def _is_printed(rule):
    """Whether a rule is a printed number or a printed table, which no case can change."""
    return rule.get("kind") == "parameter" and all(
        version.get("values")
        if version.get("formula") is None
        else re.fullmatch(r"\s*-?[\d_]*\.?\d+\s*", str(version["formula"]))
        for version in rule["versions"]
    )


def _comes_back(rule):
    """Whether an earlier version counts again after the last one has ended."""
    spans = sorted(
        (str(v.get("effective_from") or ""), str(v.get("effective_to") or "9999"))
        for v in rule.get("versions") or ()
    )
    return any(end > spans[-1][1] for _start, end in spans[:-1])


def _beside(rules, items, result, joins):
    """What the rules from the result down to the join read beside it, or ``None``.

    ``None`` means that the result doesn't read the join, or is the join itself, or that it
    reads the rule of an item beside the join too.
    """
    read = {
        name: {
            word
            for part in (rule, *(rule.get("versions") or ()))
            for word in re.findall(r"[A-Za-z_]\w*", str(part.get("formula") or ""))
        }
        for name, rule in rules.items()
    }

    def leading_to(names):
        """These rules, and all that read one of them, also through other rules."""
        found, more = set(), {*names}
        while more:
            found |= more
            more = {name for name in read if read[name] & found} - found
        return found

    leading = leading_to(joins)
    if result in joins or result not in leading:
        return None
    way, todo = set(), {result}
    while todo:
        way |= todo
        todo = {word for name in todo - joins for word in read[name] & leading} - way
    beside = set().union(*(read[name] for name in way - joins)) - way
    return None if beside & leading_to(items) else beside


def _worked_out(row, payload, cases):
    """Whether cases that agree in all else show the result as the page joins the items.

    Only stated answers count, and no quote is read. One rule joins the rules of the items
    and holds no more. What the result reads beside it is stated in each case, or a fact of
    this file, and stays the same.
    """
    from . import source_completeness as sc

    by, module = row["answered_by"], _module(row["citation_path"])
    names = [a.partition("#")[2] for a in (*by["items"].values(), by["result"])]
    *items, result = names
    rules = {rule["name"]: rule for rule in payload["rules"]}
    addresses = payload.get("imports") or ()
    imports = [address.partition("#")[2] for address in addresses]
    facts = [fact["name"] for fact in payload.get("inputs") or ()]
    # Each name belongs to one rule, fact or import, and no rule sets a value elsewhere.
    count = len(payload["rules"]) + len(facts) + len(imports)
    if count != len({*rules, *facts, *imports}) or evidence.sets_something(payload):
        return False
    # The cases stand after the last start, so no version may count again after it.
    if any(map(_comes_back, rules.values())):
        return False
    joins = {
        name
        for name, rule in rules.items()
        for version in rule.get("versions") or ()
        if sorted(
            " ".join(str(version.get("formula")).split()).split(f" {by['join']} ")
        )
        == sorted(items)
    }
    if any(
        len(rules.get(name, {}).get("versions") or ()) != 1 for name in (*names, *joins)
    ):
        return False
    beside = _beside(rules, items, result, joins)
    if beside is None:
        return False
    # Each word is a rule or a fact of this file, or belongs to the language. A list, or
    # what another file gives, needs a rule of its own. A printed number needs no answer.
    language = sc._PARAMETER_ALIAS_FORMULA_KEYWORDS | sc._ROW_LOCAL_SCALAR_FUNCTIONS
    beside -= language | {"elif"}
    read = {name: rules[name] for name in beside & {*rules}}
    if beside - {*rules, *facts} or any(
        rule.get("kind") == "data_relation" for rule in read.values()
    ):
        return False
    told = [f"{module}#{name}" for name, rule in read.items() if not _is_printed(rule)]
    versions = [v for rule in rules.values() for v in rule.get("versions") or ()]
    newest = max(str(version.get("effective_from") or "") for version in versions)
    every, size = by["join"] == "and", len(items)
    alone = {tuple((i == n) != every for i in range(size)) for n in range(size)}
    wanted = alone | {(False,) * size, (True,) * size}
    shown_at, wrong = {}, set()
    for case in cases:
        try:
            # The rows of an imported list stand under its name.
            lists = {str(key).partition("#relation.")[2] for key in case["input"]}
            taken = {*rules, *({*imports} - lists)}
            *met, answer = _answers(case, names, rules, taken, module)
            if sc._normalized_case_period(case) < newest:
                continue
            same = (
                [case["output"][name] for name in told],
                [
                    (key, value)
                    for key, value in sorted(case["input"].items())
                    if re.split(r"[#.]", key)[-1] in beside
                ],
            )
            place = str(case["period"]), json.dumps(same, default=str)
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        if answer == ((all if every else any)(met) == (by["effect"] == "raises")):
            shown_at.setdefault(place, set()).add(tuple(met))
        else:
            wrong.add(place)
    return any(wanted <= seen for place, seen in shown_at.items() if place not in wrong)


def shown(row, text, payload, cases):
    """Whether the file imports or names the output, or its cases show the list."""
    from . import source_completeness as sc

    if in_definitions(row, text):
        return False
    rules, demand = payload["rules"], row["answered_by"]["demand"]
    if demand == "opening":
        return bare(row["text"]) and _worked_out(row, payload, cases)
    if demand == "pair":
        proofs = [sc._rule_external_imports(rule) for rule in rules]
        return address(row) in (payload.get("imports") or ()) and any(
            target == address(row)
            for proof in proofs
            for found in proof.values()
            for target, _output, _digest in found
        )
    return any(address(row) in str(rule.get("description")).split() for rule in rules)


def steps(row):
    """What would meet the entry, for the finding on its place."""
    by = row["answered_by"]
    fits = " The entry counts only if no pair of cases of this file fits these words."
    if by["demand"] == "opening":
        return (
            f" For `{row['text']}`, join these rules by `{by['join']}` in one rule that holds"
            f" no more: {_items(by)}. {by['result']} is another rule and reads that one. Give"
            f" cases {_CASES[by['join']]}. Each states the items' rules, the result, which the"
            f" list {by['effect']} when it is met, and every rule that the result reads beside"
            " the list. These rules read no item's rule again. Their answers, and the facts that"
            " the result reads there, declared under `inputs`, stay the same. A list or another"
            " file's result stands in a rule of its own. The cases have one period, on or after"
            f" the last change in this file.{fits}"
        )
    if by["demand"] == "pair":
        return (
            f" For `{row['text']}`, import {address(row)} into the proof of the rule that"
            f" reads it.{fits}"
        )
    return (
        f" For `{row['text']}`, name {address(row)} in a description, between blanks."
    )


class Places:
    """The places that the entries for these demands name, and the entries that were used."""

    def __init__(self, rows, *demands):
        self._named = {
            (row["physical_start"], row["physical_start"] + len(row["text"])): row
            for row in rows
            if row.get("answered_by", {}).get("demand") in demands
        }
        self._used = {}

    def __bool__(self):
        return bool(self._named)

    def frees(self, place):
        """Whether an entry names exactly this place. The check asked about it."""
        if place in self._named:
            self._used[place] = self._named[place]
        return place in self._named

    def notes(self):
        """A note for each entry that took a demand away."""
        return [
            ValidationIssue(
                "[complete-source-unit:tests] The file passes this place under a reviewed"
                f" entry: `{row['text']}` at {start} of {row['citation_path']}, answered by"
                f" {_where(row)} (`answered_elsewhere`, {row['answered_by']['demand']},"
                f" entry {digest(row)}). A reviewer looks at what the file does there: the"
                " entry's questions need written answers for this version of the file.",
                check=CHECK_ANSWERED_ELSEWHERE,
                subject=IssueSubject(citation=row["citation_path"]),
            )
            for (start, _end), row in sorted(self._used.items())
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
