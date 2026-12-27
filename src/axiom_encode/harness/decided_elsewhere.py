"""Take a reviewed entry that names the outputs of other modules that decide a condition.

A case can't set another module's output, so the check can't see that a pair of cases
switches such an output. The entry names the condition and the exact address of each
output that decides it. One rule holds the condition: its formula only joins rules that
each hand on one of these outputs, so nothing else can change its answer. Its truth table
shows that each output counts, and the cases show each one with a pair.

In doubt the entry changes nothing. No name is compared with the law's words: a reviewer
answers for each address whether it's the right output.
"""

import ast
import re
from itertools import product

from ..rulespec_citation_paths import citation_rulespec_path

_MOST = 12
# The one spelling of an address: no file ending, no empty part, no dot at an edge.
_ADDRESS = re.compile(
    r"(?!.*\.(?i:ya?ml)#)us(?:-[a-z]{2})?:(?:statutes|regulations|policies)"
    r"(?:/[A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)+#[A-Za-z_][A-Za-z0-9_]*"
)
# A rule with another field can read or set more than its formula says.
_FIELDS = {
    *("name", "kind", "entity", "dtype", "period"),
    *("description", "label", "metadata", "proof", "source", "source_url", "sources"),
    "versions",
}
_NODES = (ast.BoolOp, ast.And, ast.Or, ast.UnaryOp, ast.Not, ast.Name, ast.Load)


def _module(citation_path):
    path = citation_rulespec_path(citation_path).with_suffix("")
    return f"{path.parts[0]}:{path.relative_to(path.parts[0]).as_posix()}"


def questions(row):
    """What the reviewer has to answer, in these words."""
    return [
        *(f"Is {a} the right output for this condition?" for a in row["decided_by"]),
        "How are the addresses joined by the page's words (and, or, not): does each one"
        " alone decide where the text says so? Name one case for each address alone.",
        "Does anything else in these words decide the condition: an amount, a count, a day"
        " or another fact?",
        "Does the unit's own result depend on the result in which the pairs are shown?",
    ]


def valid(row):
    """Two to twelve different addresses, none of them in the entry's own module."""
    decided = row["decided_by"]
    return (
        isinstance(row["citation_path"], str)
        and isinstance(decided, list)
        and 2 <= len(decided) <= _MOST
        and all(isinstance(a, str) and _ADDRESS.fullmatch(a) for a in decided)
        and len({a.casefold() for a in decided}) == len(decided)
        and _module(row["citation_path"]).casefold()
        not in {a.split("#")[0].casefold() for a in decided}
    )


def _tree(rule):
    """The formula of a plain yes or no that holds only names, and, or, not and brackets."""
    from . import source_completeness as sc

    versions = rule.get("versions") or ()
    if (
        not rule.keys() <= _FIELDS
        or (rule.get("kind"), rule.get("dtype")) != ("derived", "Judgment")
        or len(versions) != 1
        or not versions[0].keys() <= {"effective_from", "effective_to", "formula"}
        or not str(versions[0]["formula"]).isascii()
    ):
        return None
    tree = sc._parse_formula_expression(str(versions[0]["formula"]))
    if tree is None or not all(isinstance(node, _NODES) for node in ast.walk(tree)):
        return None
    return tree


def _value(node, given):
    if isinstance(node, ast.Name):
        return given[node.id]
    if isinstance(node, ast.UnaryOp):
        return not _value(node.operand, given)
    join = all if isinstance(node.op, ast.And) else any
    return join(_value(value, given) for value in node.values)


def _keys(value):
    """Each key that a case sets, also in its lists of rows."""
    if isinstance(value, dict):
        yield from value
        value = value.values()
    if not isinstance(value, str) and hasattr(value, "__iter__"):
        for item in value:
            yield from _keys(item)


def _answers(case, names, rules, imports, module):
    """What a case states for these rules. It's an error if the case doesn't count."""
    from . import source_completeness as sc
    from .validator_pipeline import ValidatorPipeline

    if case.keys() - {"name"} != {"period", "input", "output"}:
        raise ValueError("another key")
    ValidatorPipeline._coerce_rulespec_period(None, case["period"])
    if any(sc._selected_rule_formula_version_index(rules[n], case) != 0 for n in names):
        raise ValueError("outside the version")
    set_here = {
        str(key).rpartition("#")[2].removeprefix("input.")
        for key in _keys({**case["input"]})
    }
    if set_here & {*rules, *imports}:
        raise ValueError("a result as an input")
    stated = {}
    for key, value in case["output"].items():
        owner, _, name = key.rpartition("#")
        if owner != module or rules[name].get("entity") != rules[names[0]].get(
            "entity"
        ):
            raise ValueError("a result of another module or entity")
        stated[name] = value
    return tuple({"holds": True, "not_holds": False}[stated[n]] for n in names)


def shown(row, text, payload, cases):
    """Whether one rule holds the condition, and the cases show each output with a pair."""
    from . import reviewed_readings as readings
    from . import source_completeness as sc

    cite = row["citation_path"]
    # Outputs of several definitions share one path, so the words name no one output.
    structure = sc.recognize_source_structure(text, corpus_citation_path=cite)
    if any(branch.kind == "definition" for branch in structure):
        return False
    rules = {rule["name"]: rule for rule in payload["rules"]}
    addresses = payload.get("imports") or ()
    imports = {address.rpartition("#")[2]: address for address in addresses}
    facts = [fact["name"] for fact in payload.get("inputs") or ()]
    # Each name belongs to one rule, fact or import, and each import gives a name.
    count = len(payload["rules"]) + len(facts) + len(addresses)
    if count != len({*rules, *facts, *imports}) or not all("#" in a for a in addresses):
        return False
    trees = {name: _tree(rule) for name, rule in rules.items()}
    handed_on = {}
    for name, node in trees.items():
        while isinstance(node, ast.UnaryOp):
            node = node.operand
        if isinstance(node, ast.Name) and node.id in imports:
            handed_on[name] = imports[node.id]
    start, end = readings.span(row)
    end -= len(row["text"]) - len(row["text"].rstrip())
    holders = [
        name
        for name, rule in rules.items()
        if name not in handed_on
        and rule.get("kind") != "parameter"
        and any(
            a <= start and end <= b
            for source, quote in sc._rule_source_excerpts(rule)
            if readings.related(source, cite)
            for a, b in readings.places(text, quote)
        )
    ]
    if len(holders) != 1 or trees[holders[0]] is None:
        return False
    (holder,) = holders
    tree = trees[holder]
    read = sorted({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)})
    set_by = str([rule.get("source_relation") for rule in rules.values()])
    if (
        sorted(handed_on.get(name, "") for name in read) != sorted(row["decided_by"])
        or len({rules[name].get("period") for name in (holder, *read)}) != 1
        or any(re.search(rf"\b{name}\b", set_by) for name in (holder, *read))
    ):
        return False
    table = {
        values: _value(tree, dict(zip(read, values)))
        for values in product((False, True), repeat=len(read))
    }
    seen = set()
    for case in cases:
        try:
            *values, answer = _answers(
                case, [*read, holder], rules, imports, module=_module(cite)
            )
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        if table[tuple(values)] == answer:
            seen.add(tuple(values))

    def switched(values, place):
        """The same answers with the other one here, if that turns the condition."""
        other = (*values[:place], not values[place], *values[place + 1 :])
        return other if table[other] != table[values] else None

    # An output that never turns the condition has no such pair either.
    return all(
        any(switched(values, place) in seen for values in seen)
        for place in range(len(read))
    )


def steps(row):
    """What would meet the entry, for the finding on its condition."""
    return (
        f" For `{row['text']}`, one rule each hands on {'; '.join(row['decided_by'])}: its"
        " whole formula is the import, or its opposite. One other derived rule quotes all of"
        " these words, and its formula holds only these rules, `and`, `or`, `not` and"
        " brackets; each of them can turn its answer. All are Judgments of one entity and"
        f" period, with one version and only the fields {', '.join(sorted(_FIELDS))}, and no"
        " `source_relation` names them. What else the page asks stands in a rule that reads"
        " this one and doesn't quote all of these words. For each address, two cases assert"
        " this rule and all rules that it reads as holds or not_holds, and differ there only"
        " in the rule for this address and in this rule. A case counts if it has only a"
        " name, a period inside the version, inputs and outputs, asserts results of one"
        " entity with their complete addresses, and sets no rule of this file and no"
        " imported result as an input. In a text of definitions this entry changes nothing."
    )
