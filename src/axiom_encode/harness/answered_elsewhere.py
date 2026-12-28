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

import calendar
import hashlib
import json
import re

from axiom_encode.checks import IssueSubject, ValidationIssue, declare_check

from . import entry_evidence as evidence
from .decided_elsewhere import _ADDRESS, _FIELDS, _answers, _module, in_definitions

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
# The engine also takes the short names, and all four beside the name of a rule.
_DAYS_OF_A_VERSION = {"effective_from", "effective_to", "from", "to"}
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
        "Does any rule use the number in any spelling (0.5, 50 / 100, income / 2), or give the"
        " amount itself, or does the file ask for it? Then the entry doesn't fit the file.",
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

    def given(version):
        table, formula = version.get("values") or {}, version.get("formula")
        cells = table.values() if isinstance(table, dict) else table
        return [*cells, *([] if formula is None else [formula])]

    return rule.get("kind") == "parameter" and all(
        given(version)
        and all(
            re.fullmatch(r"\s*-?[\d_]*\.?\d+\s*", str(part)) for part in given(version)
        )
        for version in rule["versions"]
    )


def _comes_back(rule):
    """Whether an earlier version counts again after the last one has ended."""
    spans = sorted(
        (str(v.get("effective_from") or ""), str(v.get("effective_to") or "9999"))
        for v in rule.get("versions") or ()
    )
    return any(end > spans[-1][1] for _start, end in spans[:-1])


def _names(rule):
    """The names that a rule's formulas read, without the functions that they call."""
    from . import source_completeness as sc

    return {
        word
        for version in rule.get("versions") or ()
        for word, called in re.findall(
            r"([^\W\d]\w*)(\s*\()?", str(version.get("formula") or "")
        )
        if not (called and word in sc._ROW_LOCAL_SCALAR_FUNCTIONS)
    }


def _way(rules, items, result, joins):
    """The rules from the result down to the join, and what they read beside it, or ``None``.

    ``None`` means that the result doesn't read the join, or is the join itself, or that it
    reads the rule of an item beside the join too.
    """
    read = {name: _names(rule) for name, rule in rules.items()}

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
    return None if beside & leading_to(items) else (way, beside)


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


def _amount(value):
    """A yes or no, or a number, however a case writes it."""
    from . import source_completeness as sc

    if (known := sc._boolean_value(value)) is None:
        known = sc._rulespec_runtime_decimal(value)
    return str(value if known is None else known)


def _fact(case, name, module):
    """What a case gives for a fact of this file. It's an error if it isn't there once."""
    from . import source_completeness as sc

    (key,) = (k for k in case["input"] if name in sc._input_key_names(k))
    owner, _, said = str(key).rpartition("#")
    if owner not in ("", module) or said.removeprefix("input.") != name:
        raise ValueError("a fact of another module")
    return _amount(case["input"][key])


def _states(case, name):
    """Whether a name stands anywhere in a case but in its title."""
    said = case
    if isinstance(case, dict):
        said = [part for part in case.items() if part[0] != "name"]
    return re.search(rf"(?<!\w){re.escape(name)}(?!\w)", repr(said)) is not None


def _worked_out(row, payload, cases):
    """Whether cases that agree in all else show the result as the page joins the items.

    Only stated answers count, and no quote is read. One rule joins the rules of the items
    and holds no more. What the result reads beside it is stated in each case that gives the
    result, and stays the same in those that show the list. If one of the cases that give the
    result can't be read, or contradicts these, the entry doesn't count.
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
    # None is a word of the language, which would hide it in a formula.
    language = sc._PARAMETER_ALIAS_FORMULA_KEYWORDS | {"elif"}
    count, own = len(payload["rules"]) + len(facts) + len(imports), {*rules, *facts}
    if (
        count != len(own | {*imports})
        or (own | {*imports}) & language
        or evidence.sets_something(payload)
    ):
        return False
    # The cases stand after the last start, so no version may count again after it.
    if any(_comes_back(rule) or not _is_dated(rule) for rule in rules.values()):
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
        (rule.get("kind"), rule.get("dtype")) != ("derived", "Judgment")
        or len(rule.get("versions") or ()) != 1
        for rule in (rules.get(name, {}) for name in (*names, *joins))
    ):
        return False
    found = _way(rules, items, result, joins)
    if found is None:
        return False
    # Each word is a rule or a fact of this file, or belongs to the language. A list, or
    # what another file gives, needs a rule of its own. A printed number needs no answer.
    way, beside = found[0], found[1] - language
    read = {name: rules[name] for name in beside & {*rules}}
    printed = {name for name, rule in read.items() if _is_printed(rule)}
    if (
        beside - own
        or any(rule.get("kind") == "data_relation" for rule in read.values())
        or any(rules[name].keys() - _FIELDS - {"unit"} for name in {*names, *way})
    ):
        return False
    told, given = sorted({*read} - printed), sorted(beside & {*facts})
    newest = _start(rules.values())
    settled = _start(rules[name] for name in {*names, *way, *printed})
    every, size = by["join"] == "and", len(items)
    alone = {tuple((i == n) != every for i in range(size)) for n in range(size)}
    wanted = alone | {(False,) * size, (True,) * size}
    shown_at, wrong = {}, set()
    for case in cases:
        if not _states(case, result):
            continue
        try:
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
                *(_amount(case["output"][f"{module}#{name}"]) for name in told),
                *(_fact(case, name, module) for name in given),
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            return False
        if answer != ((all if every else any)(met) == (by["effect"] == "raises")):
            wrong.add(same)
        elif period[0] >= newest:
            shown_at.setdefault((period, same), set()).add(tuple(met))
    return any(
        wanted <= seen and same not in wrong
        for (_period_, same), seen in shown_at.items()
    )


def _imports(row, payload):
    """Whether a rule reads the entry's output, with exactly this import in its proof."""
    from . import source_completeness as sc

    target, name = address(row), row["answered_by"]["output"]
    named = [rule["name"] for rule in payload["rules"]]
    named += [fact["name"] for fact in payload.get("inputs") or ()]
    given = [a for a in payload.get("imports") or () if a.rpartition("#")[2] == name]
    proofs = {
        proof
        for rule in payload["rules"]
        if name in _names(rule)
        # By the output that the proof itself names.
        for proof in sc._rule_external_imports(rule).get(name) or ()
    }
    # The name means this output alone, and every proof for it is the same.
    return (
        {*given} == {target}
        and name not in named
        and len(proofs) == 1
        and all(
            found == target and re.fullmatch(r"sha256:[0-9a-f]{64}", digest) is not None
            for found, _output, digest in proofs
        )
    )


def shown(row, text, payload, cases):
    """Whether the file imports or names the output, or its cases show the list."""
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
            f" file. When the list is met, it {by['effect']} the result. Every case of the file"
            " that gives the result also gives the items' rules, and each rule and fact that the"
            " result reads beside the list, but no result of another entity. These stay the same"
            " in the cases above. No other case contradicts them. These rules read no item's"
            " rule again, and these facts are"
            " declared under `inputs`. A list or another file's result stands in a rule of its"
            f" own. The items' rules, their join and the result are derived Judgments.{fits}"
        )
    if by["demand"] == "pair":
        return (
            f" For `{row['text']}`, import {address(row)} into the proof of the rule that"
            f" reads it, with this target and this output.{fits}"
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
