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
from . import entry_evidence as evidence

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
        or not evidence.is_plain(versions[0]["formula"])
    ):
        return None
    tree = sc._parse_formula_expression(versions[0]["formula"])
    if tree is None or not all(isinstance(node, _NODES) for node in ast.walk(tree)):
        return None
    return tree


def _handed_on(rules, imports):
    """The address that a rule hands on, for each rule that is an import or its opposite."""
    found = {}
    for name, rule in rules.items():
        for version in rule.get("versions") or ():
            read = re.sub(r"\bnot\b|[\s()]", "", str(version.get("formula")))
            if read in imports:
                found[name] = imports[read]
    return found


def _defines(text, start, end, structure):
    """Whether "means" stands in the words, or before them in their sentence or item.

    The item is the innermost marked one that holds them, or the text if none does.
    """
    item = max(
        (b.start for b in structure if b.path and b.start <= start < end <= b.end),
        default=0,
    )
    # An abbreviation such as "U.S." or "No. 5" ends no sentence.
    stop = r"(?<=[a-z0-9)\]”\"])[.!?][)\]”\"]*\s+(?=[A-Z(\[“\"])"
    sentence = max((m.end() for m in re.finditer(stop, text[: start + 1])), default=0)
    before = text[min(item, sentence) : end]
    return re.search(r"\bmeans?\b", before, re.IGNORECASE) is not None


def in_definitions(row, text):
    """Whether the entry's words can stand for several results.

    Outputs of several definitions share one path, so the words name no one output.
    """
    from . import reviewed_readings as readings
    from . import source_completeness as sc

    cite, start, end = row["citation_path"], *readings.span(row)
    end -= len(row["text"]) - len(row["text"].rstrip())
    structure = sc.recognize_source_structure(text, corpus_citation_path=cite)
    return any(branch.kind == "definition" for branch in structure) or _defines(
        text, start, end, structure
    )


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


def _answers(case, names, rules, taken, module):
    """What a case states for these rules. It's an error if the case doesn't count."""
    from . import source_completeness as sc

    if case.keys() - {"name"} != {"period", "input", "output"}:
        raise ValueError("another key")
    if sc._case_runtime_period_start(case) is sc._UNRESOLVED_CONDITION_VALUE:
        raise ValueError("no period that the runner takes, or one that ends first")
    if any(sc._selected_rule_formula_version_index(rules[n], case) != 0 for n in names):
        raise ValueError("outside the version")
    # A case gives the rows of a list that this file declares under this one key.
    lists = {
        f"relation.{name}"
        for name, rule in rules.items()
        if rule.get("kind") == "data_relation"
    }
    for key in map(str, _keys({**case["input"]})):
        if key.partition("#")[2] not in lists and (
            key.startswith(f"{module}#relation.") or taken & sc._input_key_names(key)
        ):
            raise ValueError("a result as an input, or a list that isn't declared")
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

    cite, start, end = row["citation_path"], *readings.span(row)
    end -= len(row["text"]) - len(row["text"].rstrip())
    if in_definitions(row, text):
        return False
    rules = {rule["name"]: rule for rule in payload["rules"]}
    addresses = payload.get("imports") or ()
    imports = {address.rpartition("#")[2]: address for address in addresses}
    facts = [fact["name"] for fact in payload.get("inputs") or ()]
    # Each name belongs to one rule, fact or import, and each import gives a name.
    count = len(payload["rules"]) + len(facts) + len(addresses)
    if (
        count != len({*rules, *facts, *imports})
        or not all("#" in a for a in addresses)
        or evidence.sets_something(payload)
    ):
        return False
    handed_on = _handed_on(rules, imports)
    listed = sorted(n for n, a in handed_on.items() if a in row["decided_by"])
    quoting = {
        name: [
            quote
            for _path, source, quote in evidence.quotes(rule)
            if readings.related(source or cite, cite)
            and evidence.holds(quote, row["text"])
        ]
        for name, rule in rules.items()
        if name not in listed and rule.get("kind") != "parameter"
    }
    holders = [name for name, quotes in quoting.items() if quotes]
    if len(holders) != 1 or not any(
        evidence.covers(text, quote, start, end, once=True)
        for quote in quoting[holders[0]]
    ):
        return False
    (holder,) = holders
    trees = {name: _tree(rules[name]) for name in (holder, *listed)}
    if None in trees.values():
        return False
    tree = trees[holder]
    read = sorted({node.id for node in ast.walk(tree) if isinstance(node, ast.Name)})
    set_by = str([rule.get("source_relation") for rule in rules.values()])
    if (
        # One rule hands on each address, and the condition reads these and no other.
        read != listed
        or sorted(handed_on[name] for name in read) != sorted(row["decided_by"])
        or any(len([*ast.walk(trees[name])]) > 4 for name in read)
        or len({rules[name].get("period") for name in (holder, *read)}) != 1
        or any(re.search(rf"\b{name}\b", set_by) for name in (holder, *read))
    ):
        return False
    table = {
        values: _value(tree, dict(zip(read, values)))
        for values in product((False, True), repeat=len(read))
    }
    taken = {*rules, *imports, *row["decided_by"]}
    seen = set()
    for case in cases:
        try:
            *values, answer = _answers(
                case, [*read, holder], rules, taken, module=_module(cite)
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
        f" For `{row['text']}`, exactly one rule for each of {'; '.join(row['decided_by'])}"
        " hands the output on: its whole formula is the import, or the import after one"
        " `not`. One other derived rule quotes all of these words, in a passage that stands"
        " only once in the text, and its formula holds only these rules, `and`, `or`, `not`"
        " and brackets; each of them can turn its answer. All are Judgments of one entity"
        f" and period, with one version and only the fields {', '.join(sorted(_FIELDS))};"
        " their formulas stand on one line, in lower case, with single blanks and without a"
        " comment. The file has no `source_relation` of the type `sets`, and no other one"
        " names these rules. What else the page asks stands in a rule that reads this one"
        " and doesn't quote all of these words. For each address, two cases assert this rule"
        " and all rules that it reads as holds or not_holds, and differ there only in the"
        " rule for this address and in this rule. A case counts if it has only a name, a"
        " period that lies inside the version and doesn't end before it starts, inputs and"
        " outputs, asserts results of one entity with their complete addresses, and gives no"
        " rule of this file and no imported result as an input, also not in the rows of a"
        " list. This entry changes nothing in a list of definitions, or if `means` stands in"
        " these words or before them in their sentence or item."
    )
