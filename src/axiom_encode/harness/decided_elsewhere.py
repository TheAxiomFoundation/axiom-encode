"""Take a reviewed entry that names what decides a condition, how, and with what effect.

The words of a condition can hold no fact: the line ends in "if" and a list follows, or
outputs of other modules decide it, which no case can set. The entry names the items or
the outputs, whether any or all of them meet the condition, and the result of this module
that it raises or lowers. One rule joins one rule for each of them, and its truth table is
that join. A pair of cases for each of them moves the result that way, and what the rules
between the two read beside is the same in both.

In doubt the entry changes nothing. No name is compared with the law's words: a reviewer
answers whether each rule says what its item says, or hands on the right output.
"""

import ast
import math
import re
from itertools import product

from ..rulespec_citation_paths import citation_rulespec_path
from . import entry_evidence as evidence

_MOST = 12
_JOINS = {"any": ("or", any), "all": ("and", all)}
_WAYS = {"raises": 1, "lowers": -1}
_ROMAN = "i ii iii iv v vi vii viii ix x xi xii xiii"
# The marks of a list as a page prints them, one more than an entry can name.
_MARKS = ["a b c d e f g h i j k l m", _ROMAN, " ".join(map(str, range(1, 14)))]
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


def _said(row):
    """The join and what it joins, the way and the result that moves that way."""
    said = row["decided_by"]
    (join,), (way,) = said.keys() & _JOINS, said.keys() & _WAYS
    return join, said[join], way, said[way]


def _addresses(listed):
    """The addresses, without "not"; none for the words of a list, which hold no "#"."""
    named = any("#" in member for member in listed)
    return [member.removeprefix("not ") for member in listed if named]


def questions(row):
    """What the reviewers of the entry and of the module have to answer, in these words."""
    join, listed, way, result = _said(row)
    addresses = _addresses(listed)
    word = _JOINS[join][0]
    if addresses:
        asked = [f"Is {a} the right output for this condition?" for a in addresses]
        asked += ['Does "not" stand before each output that the page turns round?']
    else:
        asked = [
            "Is each item of the page's list named once, and nothing that is no item?",
            "The words between the items and behind the last one: is there an item among"
            " them, and which rule holds the rest?",
            "Does each item's rule say yes exactly when the item, as printed, is met?",
        ]
    return [
        *asked,
        f'Does the page join them by "{word}"? Name one case for each of them alone.',
        "Do these words hold another condition? Which rule holds it, and which two cases"
        " show it?",
        f"If the condition is met and nothing else changes, does that {way[:-1]} {result}?",
        f"Do the rules that read {result} use it the right way round?",
        f"Which other results have to follow this list, and does each read {result}?",
    ]


def valid(row):
    """Two to twelve items or outputs of other modules, one join, one own result."""
    cite, said = row["citation_path"], row["decided_by"]
    if (
        not isinstance(cite, str)
        or not isinstance(said, dict)
        or [len(said.keys() & keys) for keys in (said, _JOINS, _WAYS)] != [2, 1, 1]
    ):
        return False
    _join, listed, _way, result = _said(row)
    if (
        not isinstance(listed, list)
        or not 2 <= len(listed) <= _MOST
        or not all(isinstance(m, str) and m == " ".join(m.split()) for m in listed)
        or not all(listed)
        or not isinstance(result, str)
    ):
        return False
    addresses = [a.casefold() for a in _addresses(listed)]
    own = _module(cite)
    return (
        all(_ADDRESS.fullmatch(a) for a in [result, *_addresses(listed)])
        and result.startswith(f"{own}#")
        and len({*addresses}) == len(addresses)
        and own.casefold() not in {a.split("#")[0] for a in addresses}
    )


def _is_plain(rule):
    """Whether a rule is a yes or no of one version, and no field sets more than it says."""
    versions = rule.get("versions") or ()
    return (
        rule.keys() <= _FIELDS
        and (rule.get("kind"), rule.get("dtype")) == ("derived", "Judgment")
        and len(versions) == 1
        and versions[0].keys() <= {"effective_from", "effective_to", "formula"}
    )


def _tree(rule):
    """The formula of a plain yes or no that holds only names, and, or, not and brackets."""
    from . import source_completeness as sc

    if not _is_plain(rule) or not evidence.is_plain(rule["versions"][0]["formula"]):
        return None
    tree = sc._parse_formula_expression(rule["versions"][0]["formula"])
    if tree is None or not all(isinstance(node, _NODES) for node in ast.walk(tree)):
        return None
    return tree


def _handed_on(rules, imports):
    """The address that a rule hands on and its number of "not", for each such rule."""
    found = {}
    for name, rule in rules.items():
        for version in rule.get("versions") or ():
            formula = str(version.get("formula"))
            read = re.sub(r"\bnot\b|[\s()]", "", formula)
            if read in imports:
                found[name] = imports[read], len(re.findall(r"\bnot\b", formula))
    return found


def between(text, end, listed):
    """The items' places below a line; the words before each item and behind the last."""
    spots = [evidence.occurrences(text, words) for words in listed]
    edges = [end, *(edge for spot in spots for one in spot for edge in one), len(text)]
    if any(len(spot) != 1 for spot in spots) or edges != sorted(edges):
        return None
    words = [text[a:b] for a, b in zip(edges[::2], edges[1::2])]
    return [spot[0] for spot in spots], words


def _items(text, end, listed, word):
    """The items' places if the page prints them as one marked list with this join."""
    found = between(text, end, listed)
    if found is None:
        return []
    places, (*before, behind) = found
    marks = [re.search(r"(?:\b(or|and)\W*)?\((\w+)\)\s*$", gap) for gap in before]
    if None in marks or before[0].strip() != f"({marks[0][2]})":
        return []
    printed = [mark[2] for mark in marks]
    another = re.match(r"\W*(?:(?:or|and)\b\W*)?\((\w+)\)", behind)
    for series in (s.split() for m in _MARKS for s in (m, m.upper())):
        if printed == series[: len(printed)] and {m[1] for m in marks} <= {None, word}:
            return [] if another and another[1] == series[len(printed)] else places
    return []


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


def _stated(case, names, rules, taken, module):
    """What a case states for the rules of this module; an error if it doesn't count."""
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
        words = {"holds": True, "not_holds": False}
        stated[name] = words[value] if rules[name]["dtype"] == "Judgment" else value
    return stated


def _joining_rule(row, text, rules, skipped):
    """The one rule that quotes the condition, in a passage that stands only once."""
    from . import reviewed_readings as readings

    cite, start, end = row["citation_path"], *readings.span(row)
    end -= len(row["text"]) - len(row["text"].rstrip())
    quoting = {
        name: [
            quote
            for _path, source, quote in evidence.quotes(rule)
            if readings.related(source or cite, cite)
            and evidence.holds(quote, row["text"])
        ]
        for name, rule in rules.items()
        if name not in skipped and rule.get("kind") != "parameter"
    }
    holders = [name for name, quotes in quoting.items() if quotes]
    if len(holders) != 1 or not any(
        evidence.covers(text, quote, start, end, once=True)
        for quote in quoting[holders[0]]
    ):
        return None
    return holders[0]


def _members(row, text, rules, handed_on, read):
    """The rule for each item or output, and whether it says the opposite; none in doubt."""
    from . import reviewed_readings as readings

    cite, (join, listed, *_result) = row["citation_path"], _said(row)
    if addresses := _addresses(listed):
        found = [
            [
                (name, (nots == 1) != member.startswith("not "))
                for name, (handed, nots) in handed_on.items()
                if handed == address
            ]
            for member, address in zip(listed, addresses)
        ]
    else:
        end = readings.span(row)[0] + len(row["text"].rstrip())
        quoted = [
            (name, quote)
            for name in sorted(read & rules.keys())
            for _path, source, quote in evidence.quotes(rules[name])
            if readings.related(source or cite, cite)
        ]
        found = [
            [
                (n, False)
                for n in {n for n, q in quoted if evidence.covers(text, q, *at)}
            ]
            for at in _items(text, end, listed, _JOINS[join][0])
        ]
    members = [one[0] for one in found if len(one) == 1]
    names = {name for name, _turned in members}
    if (
        not len(names) == len(members) == len(listed)
        or names != read
        or addresses
        and (
            any(nots > 1 for _address, nots in handed_on.values())
            or not all(_tree(rules[name]) for name in names)
        )
    ):
        return []
    return members


def shown(row, text, payload, cases):
    """Whether one rule joins them as the entry says, and the cases show each of them."""
    from . import reviewed_readings as readings
    from . import source_completeness as sc

    cite, module = row["citation_path"], _module(row["citation_path"])
    join, listed, way, result = _said(row)
    joined, result = _JOINS[join][1], result.rpartition("#")[2]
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
    if (
        count != len({*rules, *facts, *imports})
        or not all("#" in a for a in addresses)
        or evidence.sets_something(payload)
        # What a rule without versions reads is unknown.
        or any(
            not rule.get("versions") and rule.get("kind") != "data_relation"
            for rule in rules.values()
        )
    ):
        return False
    handed_on = _handed_on(rules, imports)
    skipped = {n for n, (a, _nots) in handed_on.items() if a in _addresses(listed)}
    holder = _joining_rule(row, text, rules, skipped)
    if holder is None or (tree := _tree(rules[holder])) is None:
        return False
    read = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    members = _members(row, text, rules, handed_on, read)
    names = [holder, *(name for name, _turned in members)]
    if (
        not members
        or not all(_is_plain(rules[n]) for n in names)
        or len({(rules[n].get("entity"), rules[n].get("period")) for n in names}) != 1
        or any(
            _value(tree, {n: on != turned for on, (n, turned) in zip(met, members)})
            != joined(met)
            for met in product((False, True), repeat=len(members))
        )
    ):
        return False
    reads = {
        name: {
            part
            for version in rule.get("versions") or ()
            for word in sc._formula_read_names(str(version.get("formula") or ""))
            # A name can stand behind a path.
            for part in (word, word.rpartition("/")[2])
        }
        for name, rule in rules.items()
    }
    # Every way up from the joining rule passes through the result.
    way_up, last = {holder}, {*rules} - set().union(*reads.values())
    while more := {n for n in rules if reads[n] & way_up - {result}} - way_up:
        way_up |= more
    outside = [
        [{key: value for key, value in rule.items() if key not in _FIELDS}]
        + [{**version, "formula": None} for version in rule.get("versions") or ()]
        for rule in rules.values()
    ]
    if (
        result not in way_up
        or last & way_up - {result}
        or (result == holder and holder not in last)
        or any(rules[n].get("kind") != "derived" for n in way_up)
        or any(len(rules[n]["versions"]) != 1 for n in way_up)
        or {*names, *way_up} & {*re.findall(r"\w+", str(outside))}
    ):
        return False
    beside = sorted(set().union(*(reads[n] for n in way_up - {holder})) - way_up)
    taken = {*rules, *imports, *addresses}
    seen = {}
    for case in cases:
        try:
            stated = _stated(case, [*names, *way_up], rules, taken, module)
            met = tuple(stated[name] != turned for name, turned in members)
            # A stated result, or each value that the case gives for the name of a fact.
            others = [
                [v for k, v in case["input"].items() if n in sc._input_key_names(k)]
                if n in facts
                else (rules[n].get("kind"), reads[n]) == ("parameter", set())
                or stated[n]
                for n in beside
            ]
            if stated[holder] != joined(met) or not math.isfinite(stated[result]):
                continue
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        # Two cases that agree in all this and state other results show nothing.
        key = str((case["period"], others)), met
        if seen.setdefault(key, stated[result]) != stated[result]:
            return False
    for place in range(len(members)):
        moved = set()
        for (same, met), after in seen.items():
            without = (*met[:place], False, *met[place + 1 :])
            if joined(met) and not joined(without) and (same, without) in seen:
                before = seen[same, without]
                change = (after > before) - (after < before)
                moved.add(change if readings.moves(before, after) else 0)
        if not {_WAYS[way]} <= moved <= {_WAYS[way], 0}:
            return False
    return True


def steps(row):
    """What would meet the entry, for the finding on its condition."""
    join, listed, way, result = _said(row)
    if addresses := _addresses(listed):
        one, each = (
            "address",
            (
                f"exactly one rule for each of {'; '.join(addresses)} hands the output on: its"
                " whole formula is the import, or the import after one `not`."
            ),
        )
        met = f"holds if {join} of these hold: {'; '.join(listed)}"
    else:
        one, each = (
            "item",
            (
                "one rule for each of these items of its list says whether the item is met,"
                f" and quotes its words there and no other item's: `{'`; `'.join(listed)}`."
            ),
        )
        met = f"holds if {join} of these items {'is' if join == 'any' else 'are'} met"
    return (
        f" For `{row['text']}`, {each} One other derived rule joins just these with `and`,"
        f" `or`, `not` and brackets and {met}. It quotes all words of the condition, in a"
        " passage that stands only once in the text. All are Judgments of one entity and"
        f" period, with one version and only the fields {', '.join(sorted(_FIELDS))}; a"
        " formula that joins them or hands an output on stands on one line, in lower case,"
        f" with single blanks and without a comment. The joining rule is `{result}`, and"
        " then no rule reads it, or that one reads it, itself or through rules between, and"
        " no other last rule does. The rules on this way are derived and have one version."
        " Beside it they read only results that the cases assert, parameters whose formula"
        " reads no other name, and facts that the file declares under `inputs`; an import has"
        " a rule of its own that hands it on. Every rule but a list has `versions`, the file has no `source_relation` of"
        " the type `sets`, and no other field names these rules. For each"
        f" {one}, two cases with the same period assert all these rules and results: only"
        f" the rule for this {one} and what follows from it changes, and `{result}`"
        f" {'rises' if way == 'raises' else 'falls'} where the condition is met (`holds` is"
        " above `not_holds`). A case counts if it has only a name, a period that lies"
        " inside the versions and doesn't end before it starts, inputs and outputs, asserts"
        " results of one entity with their complete addresses, and gives no rule of this"
        " file and no imported result as an input, also not in the rows of a list. This"
        " entry changes nothing in a list of definitions without marks in brackets."
    )
