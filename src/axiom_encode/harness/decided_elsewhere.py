"""Take a reviewed entry that names the outputs of other modules that decide a condition.

A case can't set another module's output, so the check can't see that a pair of cases
switches such an output. The entry names the condition and the exact address of each
output that decides it. For each address the module has one rule that only hands the
output on, and the cases show that a result of the condition turns on it alone.

Everything that such a result reads from another module comes through rules of this
kind, and both cases assert them. So with the module's own facts alike and one of these
rules different, nothing else can have changed the result. No name is compared with the
law's words: a reviewer answers for each address whether it's the right output.
"""

import re
from itertools import combinations

_ADDRESS = re.compile(r"[a-z]{2}(?:-[a-z]{2,3})?:[\w./-]+#[A-Za-z_]\w*")
_AMOUNT = re.compile(r"\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
# A rule of this form only repeats another name, or its opposite.
_ONLY = re.compile(r"(not\s+)?(\w+)")


def questions(row):
    """What the reviewer has to answer, one question for each address."""
    return [f"Is {a} the right output for this condition?" for a in row["decided_by"]]


def valid(row):
    """An object from each address to its borders, each as the text prints it."""
    decided, text = row["decided_by"], row["text"]
    return (
        isinstance(decided, dict)
        and decided
        and all(map(_ADDRESS.fullmatch, decided))
        and all(
            side in ("lower", "higher")
            and _AMOUNT.fullmatch(printed)
            and re.search(rf"(?<![\d.,$]){re.escape(printed)}(?!\d|[.,]\d)", text)
            for borders in decided.values()
            for printed, side in borders
        )
    )


def shown(row, owners, payload, cases):
    """Whether each address has its rule, and a pair for it and for each of its borders."""
    from . import source_completeness as sc

    module = sc._rulespec_target_base(row["citation_path"])
    rules = {rule["name"]: rule for rule in payload["rules"]}
    addresses = payload.get("imports") or ()
    imports = {re.split(r"[#./]", address)[-1]: address for address in addresses}
    facts = [fact["name"] for fact in payload.get("inputs") or ()]
    # Each name belongs to one rule, fact or import, and each import gives a name.
    count = len(payload["rules"]) + len(facts) + len(addresses)
    if count != len({*rules, *facts, *imports}) or not all("#" in a for a in addresses):
        return False
    # Such a relation can give a rule another formula than its own.
    if any(rule.get("source_relation") is not None for rule in rules.values()):
        return False
    formulas = {
        name: sc._mask_formula_comments(sc._rule_formula_text(rule)).strip()
        for name, rule in rules.items()
    }
    once = {name for name, rule in rules.items() if len(rule.get("versions", ())) == 1}
    judged = {name for name, rule in rules.items() if rule.get("dtype") == "Judgment"}
    reads, handed_on = {}, {}
    for name, formula in formulas.items():
        only = _ONLY.fullmatch(formula)
        if only and (name in judged or not only[1]):
            handed_on[name] = imports.get(only[2])
        reads[name] = {
            name,
            *sc._rule_transitive_read_names(name, rules),
        } & rules.keys()
    importing = {
        name
        for name, formula in formulas.items()
        if imports.keys() & set(sc._FORMULA_IDENTIFIER.findall(formula))
    }
    seen = []
    for case in cases:
        if not sc._case_outputs_belong_to_local_module(case, rules, module):
            continue
        # A list of rows can hold facts of both modules.
        same = [
            {k: v for k, v in case.items() if k not in ("name", "input", "output")},
            {
                key: value
                for key, value in case["input"].items()
                if str(key).rpartition("#")[0] in ("", module)
                or isinstance(value, (dict, list))
            },
        ]
        stated = {
            name: value
            for name in rules
            if (
                value := sc._test_case_asserted_output_value(
                    case, name, principal_rules=rules
                )
            )
            is not sc._UNRESOLVED_CONDITION_VALUE
        }
        seen.append((same, stated))
    for address, borders in row["decided_by"].items():
        (bearer,) = (name for name, given in handed_on.items() if given == address)
        if not borders and bearer not in judged:
            return False
        open_ = {(float(re.sub("[$,]", "", p)), side) for p, side in borders} or {""}
        for result in owners:
            given = reads[result] & importing
            if (
                not given <= {n for n, a in handed_on.items() if a}
                or not {n for n in reads[result] if bearer in reads[n]} <= once
                or _ONLY.fullmatch(formulas[result])
            ):
                continue
            for (x, one), (y, other) in combinations(seen, 2):
                named = {result, *given}
                if x == y and named <= one.keys() & other.keys():
                    if {bearer, result} == {
                        n
                        for n in named
                        if not sc._formula_runtime_values_equal(one[n], other[n])
                    }:
                        low, high = sorted((one[bearer], other[bearer]))
                        # A case far from the border would hide a border that is one off.
                        if not borders or high - low <= 1:
                            open_ -= {(low, "lower"), (high, "higher"), ""}
        if open_:
            return False
    return True


def steps(row):
    """What would meet the entry, for the finding on its condition."""
    outputs = "; ".join(
        a + "".join(f", with {p} and one {s} amount" for p, s in borders)
        for a, borders in row["decided_by"].items()
    )
    return (
        f" For `{row['text']}`, one rule each hands on {outputs}: its whole formula is the"
        " import, or for a yes or no its opposite. Two same-period cases with the same facts"
        " of this module assert it with two values, beside two values of a result that cites"
        " these words. That result reads other modules only through such rules. Both cases"
        " assert all of those, and no other one changes."
    )
