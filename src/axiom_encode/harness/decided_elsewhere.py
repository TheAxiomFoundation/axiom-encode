"""Take a reviewed entry that names the outputs of other modules that decide a condition.

A case can't set another module's output, so the check can't see that a pair of cases
switches such an output. The entry names the condition and the exact address of each
output that decides it. For each address the module has one rule that only hands the
output on, and the cases show that one result of the condition turns on each of them.

Everything that this result reads from another module comes through rules of this kind,
and both cases of a pair assert them. So with the module's own facts alike and one of
these rules different, nothing else can have changed the result. Values are compared as
the file writes them, and in doubt there is no pair. No name is compared with the law's
words: a reviewer answers for each address whether it's the right output.
"""

import ast
import json
import math
import re
from decimal import Decimal
from itertools import combinations
from types import SimpleNamespace

from ..rulespec_citation_paths import citation_rulespec_path

# The one spelling of an address: no file ending, no empty or dotted part.
_ADDRESS = re.compile(
    r"us(?:-[a-z]{2})?:(?:statutes|regulations|policies)"
    r"(?:/(?!\.{1,2}[/#])[\w.-]+)+(?<!\.yaml)(?<!\.yml)#[A-Za-z_]\w*",
    re.ASCII,
)
_AMOUNT = re.compile(r"\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d{1,2})?", re.ASCII)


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
        isinstance(row["citation_path"], str)
        and isinstance(decided, dict)
        and decided
        and all(map(_ADDRESS.fullmatch, decided))
        and _module(row["citation_path"]).casefold()
        not in {address.split("#")[0].casefold() for address in decided}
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


def _written(value):
    return json.dumps(value, sort_keys=True, default=repr)


def _plain(value, judged):
    """Whether an asserted value has the one form that the test runner compares."""
    if judged:
        return value in ("holds", "not_holds")
    return type(value) in (int, float) and math.isfinite(value)


def _belongs_elsewhere(key, module):
    """Whether a fact's own spelling names another module. In doubt it's one of ours."""
    other = str(key).rpartition("#")[0]
    return bool(_ADDRESS.fullmatch(f"{other}#fact")) and (
        other.casefold() != module.casefold()
    )


def results(row, owners, text, rules, paths):
    """The rules that can show the pairs, or none if the condition has several outputs."""
    from . import source_completeness as sc

    cite, start = row["citation_path"], row["physical_start"]
    condition = SimpleNamespace(
        start=start, end=start + len(row["text"]), text=row["text"]
    )
    affected = sc._bare_definition_condition_outputs(
        condition,
        branches=sc.recognize_source_structure(text, corpus_citation_path=cite)
        if sc.bare_outline(text, corpus_citation_path=cite)
        else (),
        principal_rules=rules,
        principal_rule_paths=paths,
        corpus_citation_path=cite,
    )
    return () if len(affected) > 1 else affected or owners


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
    names, only, reads, single = {}, {}, {}, set()
    for name, rule in rules.items():
        formula = sc._rule_formula_text(rule)
        read = sc._formula_read_names(formula)
        names[name] = {part for path in read for part in path.split("/")}
        if len(read) < 2:
            single.add(name)
        # The one name that the rule hands on, itself or its opposite.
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
        apart = ("name", "input", "output")
        try:
            # The runner has to take the period, which then counts as it's written.
            ValidatorPipeline._coerce_rulespec_period(None, case["period"])
            # A list of rows can hold facts of both modules.
            own = {
                key: value
                for key, value in case["input"].items()
                if isinstance(value, (dict, list))
                or not _belongs_elsewhere(key, module)
            }
            same = _written([own, {k: v for k, v in case.items() if k not in apart}])
        except (AttributeError, KeyError, TypeError, ValueError):
            continue
        if not sc._case_outputs_belong_to_local_module(case, rules, module):
            continue
        stated = {}
        for name in rules:
            value = sc._test_case_asserted_output_value(case, name)
            bound = sc._test_case_asserted_output_value(
                case, name, principal_rules=rules
            )
            if value is bound and _plain(value, name in judged):
                stated[name] = value
        seen.append((same, stated))
    bearers, wanted = set(), set()
    for address, borders in row["decided_by"].items():
        (bearer,) = (name for name, given in handed_on.items() if given == address)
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
            # A rule that reads one name can only repeat it, or its opposite.
            or result in single
        ):
            continue
        open_ = set(wanted)
        for (x, one), (y, other) in combinations(seen, 2):
            if x != y or not {result, *given} <= one.keys() & other.keys():
                continue
            changed = {
                name
                for name in {result, *given}
                if _written(one[name]) != _written(other[name])
            }
            if (
                len(changed) != 2
                or result not in changed
                # The same amount in two spellings is no change.
                or any(one[name] == other[name] for name in changed)
            ):
                continue
            (bearer,) = changed - {result}
            if bearer in judged:
                open_.discard((bearer,))
                continue
            low, high = sorted(Decimal(str(case[bearer])) for case in (one, other))
            # With at most two decimals the difference is exact.
            if (
                min(low.as_tuple().exponent, high.as_tuple().exponent) >= -2
                and high - low <= 1
            ):
                open_ -= {(bearer, low, "lower"), (bearer, high, "higher")}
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
        " two cases assert the result and every such rule that it reads, as holds, not_holds"
        " or a plain number, an amount with at most two decimals. Only this rule and the"
        " result change; the period and the facts of this module are written alike in both."
        " These rules, the result and every rule between them have one version and no index,"
        " and no relation of this module names them. If these words govern several defined"
        " outputs, this entry doesn't apply."
    )
