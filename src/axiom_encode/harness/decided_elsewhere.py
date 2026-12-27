"""Take a reviewed entry that names the outputs of other modules that decide a condition.

A case can't set another module's output, so the check can't see that a pair of cases
switches such an output. The entry names the condition and the exact address of each
output that decides it. For each address the module has one rule that only hands the
output on, and the cases show that one result of the condition turns on each of them.

Everything that this result reads from another module comes through rules of this kind,
and both cases of a pair assert them. So with the module's own facts alike and one of
these rules different, nothing else can have changed the result. No name is compared
with the law's words: a reviewer answers for each address whether it's the right output.
"""

import ast
import re
from decimal import Decimal
from itertools import combinations

from ..rulespec_citation_paths import citation_rulespec_path

_ADDRESS = re.compile(r"[a-z]{2}(?:-[a-z]{2,3})?:[\w./-]+#[A-Za-z_]\w*")
_AMOUNT = re.compile(r"\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")


def _module(citation_path):
    path = citation_rulespec_path(citation_path).with_suffix("")
    return f"{path.parts[0]}:{path.relative_to(path.parts[0]).as_posix()}"


def questions(row):
    """What the reviewer has to answer, in these words."""
    decided = row["decided_by"]
    return [
        *(f"Is {address} the right output for this condition?" for address in decided),
        *(
            f"Is {amount} the right amount for {address}, and does it go with the {side}"
            " amounts?"
            for address, borders in decided.items()
            for amount, side in borders
        ),
        "How are the addresses joined: does each one alone decide where the text says so?"
        " Name one case for each address alone.",
        "Does the unit's own result depend on the result in which the pairs are shown?",
    ]


def valid(row):
    """An object from each address to the list of its borders, as the text prints them."""
    decided, text = row["decided_by"], row["text"]
    return (
        isinstance(decided, dict)
        and decided
        and all(map(_ADDRESS.fullmatch, decided))
        and _module(row["citation_path"]) not in {a.split("#")[0] for a in decided}
        and all(isinstance(borders, list) for borders in decided.values())
        and all(
            isinstance(border, list)
            and len(border) == 2
            and border[1] in ("lower", "higher")
            and _AMOUNT.fullmatch(border[0])
            and re.search(rf"(?<![\d.,$]){re.escape(border[0])}(?!\d|[.,]\d)", text)
            for borders in decided.values()
            for border in borders
        )
    )


def shown(row, owners, payload, cases):
    """Whether one result has a pair for each address and for each of its borders."""
    from . import source_completeness as sc
    from .validator_pipeline import ValidatorPipeline

    module = _module(row["citation_path"])
    rules = {rule["name"]: rule for rule in payload["rules"]}
    addresses = payload.get("imports") or ()
    imports = {re.split(r"[#./]", address)[-1]: address for address in addresses}
    facts = [fact["name"] for fact in payload.get("inputs") or ()]
    # Each name belongs to one rule, fact or import, and each import gives a name.
    count = len(payload["rules"]) + len(facts) + len(addresses)
    if count != len({*rules, *facts, *imports}) or not all("#" in a for a in addresses):
        return False
    judged = {name for name, rule in rules.items() if rule.get("dtype") == "Judgment"}
    names, only, reads = {}, {}, {}
    for name, rule in rules.items():
        formula = sc._mask_formula_comments(sc._rule_formula_text(rule))
        read = sc._formula_read_names(formula)
        names[name] = {part for path in read for part in path.split("/")}
        # The one name that the rule repeats, itself or its opposite.
        node = sc._parse_formula_expression(formula)
        while isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            node = node.operand if name in judged else None
        only[name] = getattr(node, "id", None)
    for name in rules:
        reads[name], new = set(), {name}
        while new:
            reads[name] |= new
            new = rules.keys() & set().union(*(names[n] for n in new)) - reads[name]
    handed_on = {name: imports[n] for name, n in only.items() if n in imports}
    # These rules read more than their formula, or get another one.
    related = str([rule.get("source_relation") for rule in rules.values()])
    other_form = {
        name
        for name, rule in rules.items()
        if any(
            rule.get(k) for k in ("source_relation", "derived_relation", "indexed_by")
        )
        or re.search(rf"\b{name}\b", related)
    }
    seen = []
    for case in cases:
        try:
            period = ValidatorPipeline._coerce_rulespec_period(None, case["period"])
            given = case["input"].items()
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        if not sc._case_outputs_belong_to_local_module(case, rules, module):
            continue
        apart = ("name", "period", "input", "output")
        # A list of rows can hold facts of both modules.
        own = {
            key: value
            for key, value in given
            if str(key).rpartition("#")[0] in ("", module)
            or isinstance(value, (dict, list))
        }
        same = (period, own, {k: v for k, v in case.items() if k not in apart})
        stated = {
            name: sc._test_case_asserted_output_value(case, name, principal_rules=rules)
            for name in rules
        }
        unknown = sc._UNRESOLVED_CONDITION_VALUE
        seen.append((same, {n: v for n, v in stated.items() if v is not unknown}))
    bearers, wanted = set(), set()
    for address, borders in row["decided_by"].items():
        (bearer,) = (name for name, given in handed_on.items() if given == address)
        if not borders and bearer not in judged:
            return False
        bearers.add(bearer)
        amounts = {(Decimal(re.sub("[$,]", "", p)), side) for p, side in borders}
        wanted |= {(bearer, *amount) for amount in amounts or {()}}
    for result in owners:
        within = reads[result]
        given = {name for name in within if names[name] & imports.keys()}
        between = {name for name in within if reads[name] & bearers}
        if (
            not given <= handed_on.keys()
            or any(len(rules[name]["versions"]) != 1 for name in between)
            or within & other_form
            # A rule that only repeats another, or its opposite, shows no effect.
            or only[result]
        ):
            continue
        open_ = set(wanted)
        for (x, one), (y, other) in combinations(seen, 2):
            if x != y or not {result, *given} <= one.keys() & other.keys():
                continue
            changed = {
                name
                for name in {result, *given}
                if not sc._formula_runtime_values_equal(one[name], other[name])
            }
            if len(changed) != 2 or result not in changed:
                continue
            (bearer,) = changed - {result}
            open_.discard((bearer,))
            pair = [sc._rulespec_runtime_decimal(case[bearer]) for case in (one, other)]
            if None not in pair and max(pair) - min(pair) <= 1:
                open_ -= {(bearer, min(pair), "lower"), (bearer, max(pair), "higher")}
        if not open_:
            return True
    return False


def steps(row):
    """What would meet the entry, for the finding on its condition."""
    outputs = "; ".join(
        address
        + "".join(
            f", with exactly {amount} in one case and at most 1"
            f" {'more' if side == 'lower' else 'less'} in the other"
            for amount, side in borders
        )
        for address, borders in row["decided_by"].items()
    )
    return (
        f" For `{row['text']}`, one rule each hands on {outputs}: its whole formula is the"
        " import, or for a yes or no its opposite. One result that cites these words reads"
        " all of these rules, and other modules only through such rules. For each of them,"
        " two same-period cases with the same facts of this module assert the result and"
        " every such rule that it reads; only this rule and the result change. These rules,"
        " the result and every rule between them have one version, and no relation or index."
    )
