"""An imported amount that a rule hands on and the cases assert counts like a given one.

A case can't set another module's output. Every file here is built twice: once with the
amount imported and handed on, once with the same amount given. Both must get the same
answer. The rules and sentences are made up.
"""

import copy
import hashlib
import json
import os

import pytest
import yaml

from axiom_encode.harness import source_completeness
from axiom_encode.harness.handed_on_amounts import with_amounts_as_facts
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from axiom_encode.rules_engine_compat import run_rulespec_compile
from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CITATION = "us/manual/fns/synthetic-handbook/page-9"
MODULE = "policies/fns/synthetic-handbook/page-9"
PREFIX = f"us:{MODULE}"
OTHER_MODULE = "policies/fns/synthetic-handbook/page-4"
OTHER = f"us:{OTHER_MODULE}"
BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
PAIR = "complete-source-unit:tests/exception-pair-missing"
MONTHLY = {"entity": "Household", "period": "Month"}
INCOME = "household_net_income"


def typed(dtype):
    return {"dtype": dtype, **({"unit": "USD"} if dtype == "Money" else {})}


def rule(name, dtype, formula, law=None, **extra):
    kind = "parameter" if formula.isdigit() else "derived"
    source = {"corpus_citation_path": CITATION, "excerpt": law}
    atoms = [{"path": "versions[0].formula", "kind": "formula", "source": source}]
    return {
        **{"name": name, "kind": kind, "source": "synthetic", **typed(dtype)},
        **(MONTHLY if kind == "derived" else {}),
        **({"metadata": {"proof": {"atoms": atoms}}} if law else {}),
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
        **extra,
    }


def fact(name, dtype):
    return {"name": name, **MONTHLY, **typed(dtype)}


PROVIDER = yaml.safe_dump(
    {
        "format": "rulespec/v1",
        "inputs": [
            fact("income_after_deductions", "Money"),
            fact("household_is_away", "Boolean"),
        ],
        "rules": [
            rule("net_income", "Money", "income_after_deductions"),
            rule("yearly_income_limit", "Money", "35"),
            rule("income_is_over", "Judgment", "income_after_deductions > 35"),
            rule("household_left", "Judgment", "household_is_away"),
            rule("household_left_in_time", "Boolean", "household_is_away"),
            rule("other_net_income", "Money", "income_after_deductions"),
        ],
    },
    sort_keys=False,
)


def imported(output):
    digest = "sha256:" + hashlib.sha256(PROVIDER.encode()).hexdigest()
    item = {"target": f"{OTHER}#{output}", "output": output, "hash": digest}
    return {"path": "versions[0].formula", "kind": "import", "import": item}


def build(law, results, cases, *, given=False):
    """The file and its cases: ``(income, facts, values of the results)``."""

    formulas = " ".join(text for _dtype, text in results.values())
    named = {"net_income"} - ({"net_income"} if given else set())
    named |= {"yearly_income_limit", "income_is_over"} & set(formulas.split())
    rules = [
        rule("income_limit", "Money", "35", law),
        rule("standard_deduction", "Money", "175", law),
        *([] if given else [rule(INCOME, "Money", "net_income", law)]),
        *(rule(name, dtype, text, law) for name, (dtype, text) in results.items()),
    ]
    for item in rules:
        read = named & set(item["versions"][0]["formula"].split())
        item["metadata"]["proof"]["atoms"] += [imported(name) for name in sorted(read)]
    facts = {
        name: "Boolean" if isinstance(value, bool) else "Money"
        for _income, known, _values in cases
        for name, value in known.items()
    }
    payload = {
        "format": "rulespec/v1",
        "module": {
            "summary": "Synthetic test.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
        "imports": [f"{OTHER}#{name}" for name in sorted(named)],
        "inputs": [fact(*item) for item in facts.items()]
        + ([fact(INCOME, "Money")] if given else []),
        "rules": rules,
    }
    source = (
        f"{PREFIX}#input.{INCOME}"
        if given
        else f"{OTHER}#input.income_after_deductions"
    )
    tests = [
        {
            "name": f"case {number}",
            "period": "2026-05",
            "input": {source: income}
            | {f"{PREFIX}#input.{name}": value for name, value in known.items()},
            "output": ({} if given else {f"{PREFIX}#{INCOME}": income})
            | {
                f"{PREFIX}#{name}": ("not_holds", "holds")[value]
                if isinstance(value, bool)
                else value
                for name, value in zip(results, values, strict=True)
            },
        }
        for number, (income, known, values) in enumerate(cases, start=1)
    ]
    return payload, tests


def findings(law, payload, cases):
    replayed = replay_case(
        ReplayCase(
            case_id="synthetic",
            run_id="synthetic",
            citation=CITATION,
            module_path=f"{MODULE}.yaml",
            candidate=yaml.safe_dump(payload, sort_keys=False),
            tests=yaml.safe_dump(cases, sort_keys=False),
            source=law,
            source_metadata=None,
            policy_prefix="us",
            context={OTHER: PROVIDER},
        )
    )
    assert replayed["error"] is None and not replayed["imports_unresolved"]
    checks = {issue.check for issue in replayed["issues"]}
    return sorted(c for c in checks if c.startswith("complete-source-unit:tests/"))


INCOMES = (0, 34, 35, 36, 100)
GETS = "A household whose net income is more than $35 gets a deduction of $175."
NONE = (
    "No deduction is allowed for a month if the net income of the household exceeds "
    "$35."
)
UNLESS = "A household is entitled to a deduction, unless its net income exceeds $35."


def above(income):
    return income > 35


def deduction(sign, holds):
    text = f"if {INCOME} {sign} LIMIT: standard_deduction else: 0"
    cases = [(income, {}, [175 if holds(income) else 0]) for income in INCOMES]
    return {"deduction": ("Money", text)}, cases


def allowance(sign, holds):
    """The comparison stands in a rule of its own, and the answer reads that rule."""
    results = {
        "income_exceeds_limit": ("Judgment", f"{INCOME} {sign} LIMIT"),
        "deduction_is_allowed": ("Judgment", "not income_exceeds_limit"),
    }
    return results, [(i, {}, [holds(i), not holds(i)]) for i in INCOMES]


def allowance_of_total(sign, holds):
    """The compared amount is worked out from the handed-on one."""
    results, _cases = allowance(sign, holds)
    text = results["income_exceeds_limit"][1].replace(INCOME, "total_income")
    results = {
        "total_income": ("Money", f"wages + {INCOME}"),
        **results,
        "income_exceeds_limit": ("Judgment", text),
    }
    totals = [(wages, income) for wages in (0, 10) for income in INCOMES]
    return results, [
        (i, {"wages": w}, [w + i, holds(w + i), not holds(w + i)]) for w, i in totals
    ]


def made(kind, sign=">", holds=above, limit="income_limit"):
    results, cases = kind(sign, holds)
    return {
        name: (dtype, text.replace("LIMIT", limit))
        for name, (dtype, text) in results.items()
    }, cases


@pytest.mark.parametrize("limit", ["income_limit", "yearly_income_limit"])
@pytest.mark.parametrize(
    ("law", "kind"),
    [
        (GETS, deduction),
        (NONE, allowance),
        (NONE, allowance_of_total),
        (UNLESS, allowance),
        (UNLESS, allowance_of_total),
    ],
)
def test_a_handed_on_amount_counts_like_a_given_one(law, kind, limit):
    """A limit in this file or in another one, compared with an imported amount."""
    results, cases = made(kind, limit=limit)
    given, handed_on = (
        findings(law, *build(law, results, cases, given=given))
        for given in (True, False)
    )
    assert handed_on == given
    assert PAIR not in given
    assert given == [] or limit == "yearly_income_limit"


@pytest.mark.parametrize(
    ("law", "kind", "sign", "holds", "finding"),
    [
        (GETS, deduction, ">=", lambda income: income >= 35, BOUNDARY),
        (GETS, deduction, "<", lambda income: income < 35, BOUNDARY),
        (NONE, allowance, "<=", lambda income: income <= 35, PAIR),
        (UNLESS, allowance, "<=", lambda income: income <= 35, BOUNDARY),
        (UNLESS, allowance_of_total, "<=", lambda income: income <= 35, BOUNDARY),
    ],
)
def test_a_wrong_comparison_gets_the_same_finding(law, kind, sign, holds, finding):
    results, cases = made(kind, sign, holds)
    for given in (True, False):
        assert findings(law, *build(law, results, cases, given=given)) == [finding]


def test_an_imported_yes_or_no_is_no_fact():
    """Handed on and asserted, it still leaves the condition without its pair."""
    results = {
        "income_exceeds_limit": ("Judgment", "income_is_over"),
        "deduction_is_allowed": ("Judgment", "not income_exceeds_limit"),
    }
    cases = [(income, {}, [above(income), not above(income)]) for income in INCOMES]
    assert PAIR in findings(NONE, *build(NONE, results, cases))


def with_another_import(payload, cases, output, *, changes=False, asserted=True):
    """Hand on a yes or no whose input changes, or not, with the income."""
    name = f"{output}_read_here"
    dtype = "Boolean" if output.endswith("in_time") else "Judgment"
    added = rule(name, dtype, output, NONE)
    added["metadata"]["proof"]["atoms"].append(imported(output))
    payload["rules"].append(added)
    payload["imports"].append(f"{OTHER}#{output}")
    for case in cases:
        above = case["input"][f"{OTHER}#input.income_after_deductions"] > 35
        case["input"][f"{OTHER}#input.household_is_away"] = away = above and changes
        value = away if dtype == "Boolean" else ("not_holds", "holds")[away]
        if asserted:
            case["output"][f"{PREFIX}#{name}"] = value


@pytest.mark.parametrize("output", ["household_left", "household_left_in_time"])
@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, []),
        ({"changes": True}, [PAIR]),
        ({"changes": True, "asserted": False}, [PAIR]),
        ({"asserted": False}, [PAIR]),
    ],
)
def test_every_other_import_is_asserted_with_one_value(output, options, expected):
    payload, cases = build(NONE, *made(allowance))
    with_another_import(payload, cases, output, **options)
    checks = findings(NONE, payload, cases)
    assert [check for check in checks if check in (PAIR, BOUNDARY)] == expected


@pytest.mark.parametrize("given", [True, False])
@pytest.mark.parametrize("place", ["input", "output"])
def test_a_second_difference_leaves_no_pair(place, given):
    """Another input of the file, or an assertion that one of two cases has."""
    payload, cases = build(NONE, *made(allowance), given=given)
    payload["inputs"].append(fact("rooms", "Integer"))
    for case, income in zip(cases, INCOMES, strict=True):
        if place == "input":
            case["input"][f"{PREFIX}#input.rooms"] = int(above(income))
        elif above(income):
            case["output"][f"{PREFIX}#income_limit"] = 35
    assert findings(NONE, payload, cases) == [PAIR]


def dated(payload, name, *formulas):
    """Versions of one year each, the last one from 2026."""
    item = next(rule for rule in payload["rules"] if rule["name"] == name)
    item["versions"] = [
        {
            "effective_from": f"{2027 - number}-01-01",
            **({"effective_to": f"{2027 - number}-12-31"} if number > 1 else {}),
            "formula": formula,
        }
        for number, formula in zip(range(len(formulas), 0, -1), formulas, strict=True)
    ]
    item["metadata"]["proof"]["atoms"] = [
        atom | {"path": f"versions[{number}].formula"}
        for number, _formula in enumerate(formulas)
        for atom in item["metadata"]["proof"]["atoms"]
    ]


def test_the_pairs_fill_only_what_every_other_one_leaves_open(monkeypatch):
    """The last step gets the open conditions and no pair of the steps before."""
    first = "No deduction is allowed if a member left or the net income exceeds $35."
    second = "No benefit is allowed if the net income of the household exceeds $35."
    third = "No credit is allowed if a member left."
    law = f"(1) {first}\n(2) {second}\n(3) {third}"
    results = {
        "income_exceeds_limit": ("Judgment", f"{INCOME} > income_limit"),
        "benefit_is_allowed": ("Judgment", "not income_exceeds_limit"),
        "credit_is_allowed": ("Judgment", "true"),
    }
    cases = [
        (income, {"member_left": left}, [income > 35, income <= 35, not left])
        for income, left in ((35, False), (35, True), (36, False))
    ]
    payload, tests = build(law, results, cases)
    for item in payload["rules"]:
        for atom in item["metadata"]["proof"]["atoms"]:
            if "source" in atom:
                credit = item["name"] == "credit_is_allowed"
                atom["source"]["excerpt"] = third if credit else second
    dated(payload, "credit_is_allowed", "true", "not member_left")

    matching = source_completeness._unwitnessed_exception_branches
    steps = []

    def recorded(branches, **options):
        left_open = matching(branches, **options)
        steps.append((branches, options["toggled_exception_selectors"], left_open))
        return left_open

    monkeypatch.setattr(
        source_completeness, "_unwitnessed_exception_branches", recorded
    )
    assert findings(law, payload, tests) == [PAIR]
    (_branches, pairs, left_open), (asked, amounts, still_open) = steps
    assert [branch.path for branch in left_open] == [("1",), ("2",)]
    assert asked == left_open and amounts and not amounts & pairs
    assert [branch.path for branch in still_open] == [("1",)]


@pytest.mark.parametrize(
    "formulas",
    [
        (f"{INCOME} > income_limit", f"{INCOME} > 35"),
        (f"(false and {INCOME} > income_limit) or {INCOME} > 35",),
    ],
)
def test_the_comparison_stands_where_the_day_reaches_it(formulas):
    payload, cases = build(NONE, *made(allowance))
    dated(payload, "income_exceeds_limit", *formulas)
    if len(formulas) > 1:
        cases.append(copy.deepcopy(cases[0]) | {"name": "before", "period": "2025-05"})
    assert findings(NONE, payload, cases) == [PAIR]


@pytest.mark.parametrize(
    ("compared", "expected"),
    [
        (f"{INCOME} > (income_limit)", []),
        (f"({INCOME}) > income_limit", []),
        (f"(wages + {INCOME}) > income_limit", [PAIR]),
    ],
)
def test_the_compared_amount_is_a_name(compared, expected):
    """A total needs a rule of its own."""
    payload, cases = build(NONE, *made(allowance))
    payload["inputs"].append(fact("wages", "Money"))
    for case in cases:
        case["input"][f"{PREFIX}#input.wages"] = 0
    dated(payload, "income_exceeds_limit", compared)
    assert findings(NONE, payload, cases) == expected


def without_the_assertion(payload, cases):
    for case in cases:
        if case["input"][f"{OTHER}#input.income_after_deductions"] >= 35:
            del case["output"][f"{PREFIX}#{INCOME}"]


def asserted_for_another_module(payload, cases):
    for case in cases:
        case["output"][f"{OTHER}#{INCOME}"] = case["output"].pop(f"{PREFIX}#{INCOME}")


def asserted_without_an_address(payload, cases):
    for case in cases:
        case["output"] = {
            key.rsplit("#", 1)[-1]: value for key, value in case["output"].items()
        }


def with_rows(payload, cases):
    for case in cases:
        case["tables"] = {"Household": [copy.deepcopy(case["input"])]}


def asserted_as_a_list(payload, cases):
    for case in cases:
        case["output"][f"{PREFIX}#{INCOME}"] = [case["output"][f"{PREFIX}#{INCOME}"]]


def given_by_an_owner(payload, cases):
    for case in cases:
        case["input"][f"{PREFIX}#household.input.net_income"] = 0


def given_in_a_row(payload, cases):
    for case in cases:
        row = {f"{PREFIX}#member.input.{INCOME}": 0}
        case["input"][f"{PREFIX}#relation.member_of_household"] = [row]


def ending_before_its_start(payload, cases):
    days = {"start": "2026-05-31", "end": "2026-05-01"}
    for case in cases:
        case["period"] = {"period_kind": "custom", "name": "May", **days}


def handing_on(payload):
    return next(rule for rule in payload["rules"] if rule["name"] == INCOME)


def worked_out(payload, cases):
    handing_on(payload)["versions"][0]["formula"] = "max(net_income, 0)"


def import_not_named(payload, cases):
    handing_on(payload)["metadata"]["proof"]["atoms"].pop()


def import_named_like_a_rule(payload, cases):
    law = handing_on(payload)["metadata"]["proof"]["atoms"][0]["source"]["excerpt"]
    payload["rules"].append(rule("net_income", "Money", "wages", law))


def with_another_field(payload, cases):
    handing_on(payload)["indexed_by"] = "household_size"


def listed_twice(payload, cases):
    first = copy.deepcopy(handing_on(payload))
    first["versions"] = [{"effective_from": "2020-01-01", "formula": "0"}]
    payload["rules"].insert(0, first)


def set_by_another_entry(payload, cases, target=f"{PREFIX}#{INCOME}"):
    record = {"type": "sets", "target": target, "value": "other_income"}
    payload["rules"].append(
        {"name": "setting", "kind": "source_relation", "source_relation": record}
    )


def import_set_by_an_entry(payload, cases):
    set_by_another_entry(payload, cases, f"{OTHER}#net_income")


def import_not_declared(payload, cases):
    payload["imports"] = []


def import_named_like_a_parameter(payload, cases):
    law = handing_on(payload)["metadata"]["proof"]["atoms"][0]["source"]["excerpt"]
    payload["rules"].append(rule("net_income", "Money", "35", law))


def import_named_like_an_input(payload, cases):
    payload["inputs"].append(fact("net_income", "Money"))


def another_import_in_the_next_version(payload, cases):
    dated(payload, INCOME, "net_income", "other_net_income")
    handing_on(payload)["metadata"]["proof"]["atoms"].append(
        imported("other_net_income") | {"path": "versions[1].formula"}
    )
    payload["imports"].append(f"{OTHER}#other_net_income")


def read_directly(payload, cases):
    for item in payload["rules"]:
        text = item["versions"][0]["formula"]
        if INCOME in text.split():
            item["versions"][0]["formula"] = text.replace(INCOME, "net_income")
            item["metadata"]["proof"]["atoms"].append(imported("net_income"))


@pytest.mark.parametrize(
    "change",
    [
        without_the_assertion,
        asserted_for_another_module,
        asserted_without_an_address,
        with_rows,
        asserted_as_a_list,
        given_by_an_owner,
        given_in_a_row,
        ending_before_its_start,
        worked_out,
        import_not_named,
        import_named_like_a_rule,
        with_another_field,
        listed_twice,
        set_by_another_entry,
        import_set_by_an_entry,
        import_not_declared,
        import_named_like_a_parameter,
        import_named_like_an_input,
        another_import_in_the_next_version,
        read_directly,
    ],
)
@pytest.mark.parametrize(
    ("law", "kind", "finding"), [(GETS, deduction, BOUNDARY), (NONE, allowance, PAIR)]
)
def test_an_amount_without_that_evidence_has_no_value(law, kind, finding, change):
    payload, cases = build(law, *made(kind))
    change(payload, cases)
    assert finding in findings(law, payload, cases)


@pytest.mark.parametrize(
    ("formula", "output"),
    [
        ("net_income # as given\r + 100", "net_income"),
        ("net_income\r", "net_income"),
        ("net_income\nnet_income", "net_income"),
        ('"net_income"', "net_income"),
        ("Net_income", "net_income"),
        ("true", "true"),
        ("False", "False"),
    ],
)
def test_only_the_bare_name_hands_an_amount_on(formula, output):
    payload, _cases = build(GETS, *made(deduction))
    item = handing_on(payload)
    derived = {r["name"]: r for r in payload["rules"] if r["kind"] == "derived"}
    view = with_amounts_as_facts(derived, {}, payload, {}, PREFIX)
    assert INCOME not in view.rules
    item["versions"][0]["formula"] = formula
    item["metadata"]["proof"]["atoms"][-1]["import"]["output"] = output
    payload["imports"] = [f"{OTHER}#{output}"]
    assert with_amounts_as_facts(derived, {}, payload, {}, PREFIX).rules == derived


def test_the_engine_refuses_a_wrong_asserted_amount(tmp_path, real_engine):
    """The one thing that the asserted value rests on: the engine works it out."""
    payload, cases = build(NONE, *made(allowance_of_total))
    root = tmp_path / "rulespec-us"
    path = root / "us" / f"{MODULE}.yaml"
    other = root / "us" / f"{OTHER_MODULE}.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(payload, sort_keys=False))
    other.write_text(PROVIDER)
    artifact = tmp_path / "compiled.json"
    built = run_rulespec_compile(
        binary=real_engine.binary,
        program=path,
        rulespec_roots=[root],
        output=artifact,
        cwd=real_engine.root,
        env={"PATH": os.environ.get("PATH", "")},
    )
    assert built.returncode == 0, built.stderr or built.stdout
    pipeline = ValidatorPipeline(
        policy_repo_path=root / "us",
        axiom_rules_path=real_engine.root,
        local_corpus_release=None,
        enable_oracles=False,
        enforce_repository_layout=False,
    )

    def run(tests):
        return pipeline._run_rulespec_test_cases(
            rules_file=path,
            compiled_path=artifact,
            compiled_payload=json.loads(artifact.read_text()),
            cases=yaml.safe_load(yaml.safe_dump(tests)),
        )

    assert run(cases) == []
    wrong = copy.deepcopy(cases)
    wrong[-1]["output"][f"{PREFIX}#{INCOME}"] += 10
    (failure,) = run(wrong)
    assert f"#{INCOME}`" in str(failure)
