"""Take a reviewed entry that names what decides a condition, how, and with what effect.

The words of a condition can hold no fact: the line ends in "if" and a list follows, or
outputs of other modules decide it, which no case can set. The entry names the items or
the outputs, whether any or all of them meet the condition, and the result of this module
that it raises or lowers. One rule joins one rule for each of them, and its truth table is
that join. A pair of cases for each of them moves the result that way, and what the rules
between the two read beside is the same in both.

In doubt the entry changes nothing, and the finding says what is missing. No name is compared with the law's words: a reviewer
answers whether each rule says what its item says, or hands on the right output.
"""

import ast
import json
import math
import re
from itertools import product

from ..rulespec_citation_paths import citation_rulespec_path
from . import entry_evidence as evidence

_MOST = 12
_JOINS = {"any": ("or", any), "all": ("and", all)}
_WAYS = {"raises": 1, "lowers": -1}
# The marks of a list by the first one, one more than an entry can name.
_ROMAN = "i ii iii iv v vi vii viii ix x xi xii xiii"
_LISTS = ["a b c d e f g h i j k l m", _ROMAN, " ".join(map(str, range(1, 14)))]
_MARKS = {s[0]: s.split() for m in _LISTS for s in (m, m.upper())}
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


class _Missing(ValueError):
    """What a file lacks to meet an entry, in words for its author."""


def _need(met, lack):
    if not met:
        raise _Missing(lack)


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


def _plain(rules, name, joins=False):
    """The formula of a plain yes or no; with ``joins`` only names, and, or, not, brackets."""
    from . import source_completeness as sc

    rule, versions = rules[name], rules[name].get("versions") or [{}]
    other = {*rule} - _FIELDS | {*versions[0]} - {"effective_from", "effective_to"}
    _need(
        (rule.get("kind"), rule.get("dtype")) == ("derived", "Judgment")
        and len(versions) == 1
        and other == {"formula"},
        f"`{name}` is a derived Judgment with one version, a formula and no other field"
        " that sets something",
    )
    formula = versions[0]["formula"]
    tree = evidence.is_plain(formula) and sc._parse_formula_expression(formula)
    _need(
        not joins or tree and all(isinstance(node, _NODES) for node in ast.walk(tree)),
        f"`{name}` only joins names with `and`, `or`, `not` and brackets, on one plain line",
    )
    return tree


def _handing_on(rules, name):
    """The rules of which a version hands this import on, and whether it turns it."""
    from . import source_completeness as sc

    found = {}
    for rule in rules.values():
        for version in rule.get("versions") or ():
            node = sc._parse_formula_expression(str(version.get("formula")))
            turned = isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
            node = node.operand if turned else node
            if isinstance(node, ast.Name) and node.id == name:
                found[rule["name"]] = turned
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
    """The items' places if the page prints them, whole, as one marked list with this join."""
    found = between(text, end, listed)
    _need(found, "each item once below the line, in the page's order")
    places, (before, *gaps) = found
    first = re.fullmatch(r"\s*\(([aA1iI])\)\s*", before)
    _need(
        first, "(a), (A), (1), (i) or (I) stands directly between the line and an item"
    )
    for number, (words, gap) in enumerate(zip(listed, gaps), 1):
        mark, *later = _MARKS[first[1]][number:]
        behind = rf"(?! *\()[^\w()]+(?:(?i:{word})[^\w()]+)?\({mark}\)\s*"
        lack = f"between `{words}` and the next item only punctuation, one `{word}` at most"
        lack = f"{lack} and `({mark})`"
        if number == len(listed):
            # The text ends here, or a mark of a list that goes on starts a new line.
            others = "|".join([mark, *later, "[aA1iI]"])
            behind = rf"[^\w()]*(?:\n\s*\((?!(?:{others})\))\w+\).*)?"
            lack = (
                f"the list ends right behind `{words}`, and no later mark of it follows"
            )
        whole = re.fullmatch(behind, gap, re.DOTALL) and not (
            re.search(r"\b(?:or|and)\W*$", words, re.IGNORECASE)
            or number == len(listed)
            and f"({mark})" in words
        )
        _need(whole, lack)
    return places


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
    _need(
        len(holders) == 1
        and any(
            evidence.covers(text, quote, start, end, once=True)
            for quote in quoting[holders[0]]
        ),
        "one rule quotes the whole condition, in a passage that stands once in the text"
        f" (now {', '.join(holders) or 'none'})",
    )
    return holders[0]


def _members(row, text, rules, read):
    """The rule for each item or output, and whether it says the opposite."""
    from . import reviewed_readings as readings

    cite, (join, listed, *_result) = row["citation_path"], _said(row)
    if addresses := _addresses(listed):
        found = [
            [
                (rule, turned != member.startswith("not "))
                for rule, turned in one.items()
            ]
            for member, address in zip(listed, addresses)
            for one in [_handing_on(rules, address.rpartition("#")[2])]
        ]
        lack = "one rule that hands it on, by its name alone or behind one `not`"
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
        lack = "one rule that the joining rule reads and that quotes it at its place"
    for member, rule in zip(listed, found):
        _need(len(rule) == 1, f"for `{member}`: {lack}")
        _plain(rules, rule[0][0], joins=bool(addresses))
    return [rule[0] for rule in found]


def missing(row, text, payload, cases):
    """What the file lacks to meet the entry, in words; nothing if it meets it."""
    try:
        _check(row, text, payload, cases)
    except _Missing as lack:
        return str(lack)
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        return f"the usual form of a file ({error!r})"
    return ""


def _check(row, text, payload, cases):
    """One rule joins them as the entry says, and the cases show each of them."""
    from . import reviewed_readings as readings
    from . import source_completeness as sc

    cite, module = row["citation_path"], _module(row["citation_path"])
    join, listed, way, result = _said(row)
    joined, result = _JOINS[join][1], result.rpartition("#")[2]
    # Outputs of several definitions share one path, so the words name no one output.
    structure = sc.recognize_source_structure(text, corpus_citation_path=cite)
    listed_terms = any(branch.kind == "definition" for branch in structure)
    _need(not listed_terms, "a text that isn't a list of definitions without marks")
    rules = {rule["name"]: rule for rule in payload["rules"]}
    addresses = payload.get("imports") or ()
    imports = {address.rpartition("#")[2]: address for address in addresses}
    facts = [fact["name"] for fact in payload.get("inputs") or ()]
    # Each name belongs to one rule, fact or import, and each import gives a name.
    count = len(payload["rules"]) + len(facts) + len(addresses)
    _need(
        count == len({*rules, *facts, *imports}) and all("#" in a for a in addresses),
        "a name of its own for each rule, fact and import",
    )
    _need(not evidence.sets_something(payload), "no `source_relation` that `sets`")
    # What a rule without versions reads is unknown.
    _need(
        all(
            r.get("versions") or r.get("kind") == "data_relation"
            for r in rules.values()
        ),
        "`versions` in every rule except a `data_relation`",
    )
    names = [address.rpartition("#")[2] for address in _addresses(listed)]
    _need(
        all(a in addresses for a in _addresses(listed)),
        "an import of each listed output",
    )
    skipped = {rule for name in names for rule in _handing_on(rules, name)}
    holder = _joining_rule(row, text, rules, skipped)
    tree = _plain(rules, holder, joins=True)
    read = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    members = _members(row, text, rules, read)
    names = [holder, *(name for name, _turned in members)]
    _need(
        read == {*names[1:]}
        and all(
            _value(tree, {n: on != turned for on, (n, turned) in zip(met, members)})
            == joined(met)
            for met in product((False, True), repeat=len(members))
        ),
        f"`{holder}` reads just the members' rules and holds if {join} of them are met",
    )
    _need(
        len({(rules[n].get("entity"), rules[n].get("period")) for n in names}) == 1,
        f"one entity and one period for {', '.join(names)}",
    )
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
    _need(
        result in way_up
        and not last & way_up - {result}
        and (result != holder or holder in last),
        f"each way up from `{holder}` passes through `{result}` (last rules above it now:"
        f" {', '.join(sorted(last & way_up)) or 'none'})",
    )
    _need(
        all(rules[n].get("kind") == "derived" for n in way_up)
        and all(len(rules[n]["versions"]) == 1 for n in way_up),
        f"one version of each derived rule: {', '.join(sorted(way_up))}",
    )
    named = {*names, *way_up} & {*re.findall(r"\w+", str(outside))}
    _need(not named, f"only formulas name {', '.join(sorted(named))}")
    beside = sorted(set().union(*(reads[n] for n in way_up - {holder})) - way_up)
    derived = {n for n in rules if rules[n].get("kind") == "derived"}
    fixed = {n for n in rules if rules[n].get("kind") == "parameter" and not reads[n]}
    other = {*beside} - {*facts} - derived - fixed
    _need(
        not other,
        "beside the way only facts under `inputs`, derived results of this file and"
        f" parameters that read no other name (not {', '.join(sorted(other))})",
    )
    taken = {*rules, *imports, *addresses}
    seen, unused = {}, ""
    for case in cases:
        try:
            stated = _stated(case, [*names, *way_up], rules, taken, module)
            met = tuple(stated[name] != turned for name, turned in members)
            for key in map(str, _keys([*case["input"].values()])):
                if sc._input_key_names(key) & {*facts} & {*beside}:
                    raise ValueError(f"{key} inside the rows of a list")
            # A stated result, or each address and value that the case gives for a fact.
            others = [
                sorted(
                    (str(k), repr(v))
                    for k, v in case["input"].items()
                    if n in sc._input_key_names(k)
                )
                if n in facts
                else n in fixed or stated[n]
                for n in beside
            ]
            if stated[holder] != joined(met) or not math.isfinite(stated[result]):
                raise ValueError("answers that don't fit the formula, or no number")
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            unused = unused or f"; one doesn't: {error!r}"
            continue
        # Two cases that agree in all this and state other results show nothing.
        same = json.dumps([case["period"], others], sort_keys=True, default=str)
        key = same, met
        _need(
            seen.setdefault(key, stated[result]) == stated[result],
            f"the same `{result}` in cases that agree in all that it can turn on",
        )
    for place in range(len(members)):
        moved = set()
        for (same, met), after in seen.items():
            without = (*met[:place], False, *met[place + 1 :])
            if joined(met) and not joined(without) and (same, without) in seen:
                before = seen[same, without]
                change = (after > before) - (after < before)
                moved.add(change if readings.moves(before, after) else 0)
        moves = "rise" if way == "raises" else "fall"
        _need(
            {_WAYS[way]} <= moved <= {_WAYS[way], 0},
            f"two cases of one period in which only `{names[place + 1]}` of the members'"
            f" rules changes, {', '.join(beside) or 'nothing'} read beside stays the same"
            f" and `{result}` {moves}s where the condition is met, and none in which it"
            f" moves the other way ({len(seen)} different cases count now{unused})",
        )


def steps(row):
    """What the entry asks of a file, and what this one lacks, for the finding."""
    join, listed, way, result = _said(row)
    each = (
        "hands the output on"
        if _addresses(listed)
        else "says whether the item is met and quotes its words there"
    )
    lack = row.get("missing")
    return (
        f" For `{row['text']}`, a reviewed entry names what decides it: {join} of"
        f" `{'`, `'.join(listed)}`. One rule for each of them {each}; one more rule quotes"
        f" the whole condition and joins just these; and for each of them two cases show"
        f" that `{result}` {'rises' if way == 'raises' else 'falls'} where the condition is"
        " met and nothing else changes."
        + (f" Not met here: {lack}." if lack else "")
        + " docs/reviewed-readings.md lists everything that the file needs."
    )
