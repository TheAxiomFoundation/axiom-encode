"""An imported amount has the value that a case asserts for it, in that case only.

No case can set an amount of another module. It can assert it, and the engine then
compares the asserted amount with its own. The law and the modules are made up.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from dataclasses import replace

import pytest
import yaml

from axiom_encode.harness.asserted_import_amounts import (
    exact_case,
    imported_amounts,
)
from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from axiom_encode.rules_engine_compat import run_rulespec_compile
from tests.case_cell_samples import AMOUNT, INCOME, LOCAL, PROVIDER, cases, module
from tests.case_cell_samples import findings as shown

ALL = {2, 3, 4}, {5000, 9000, 15000}
NONE = set(), set()
# Every rate and bound of the law under its own name, and no table.
PLAIN = {
    "yearly_dues": "if farm_income <= top_0: flat_dues\n"
    "else: if farm_income <= top_1: farm_income * rate_1\n"
    "else: if farm_income <= top_2: farm_income * rate_2\n"
    "else: farm_income * rate_3",
}


def provider(**fields):
    rule = {
        "name": "farm_income",
        "kind": "derived",
        **AMOUNT,
        "versions": [{"effective_from": "2020-01-01", "formula": "crop_income"}],
        **fields,
    }
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "inputs": [{"name": "crop_income", **AMOUNT}],
            "rules": [rule],
        }
    )


def export(content, uri=INCOME, imports=(INCOME,)):
    root = "/checkout/rulespec-us/us"
    return ResolvedImportedExport(
        import_uri=uri,
        canonical_target=uri,
        export_name=uri.rpartition("#")[2],
        resolved_path=f"{root}/statutes/99/9998/a.yaml",
        jurisdiction_root=root,
        content_sha256=hashlib.sha256(content.encode()).hexdigest(),
        content=content,
        consumer_imports=tuple(imports),
    )


def findings(payload=None, tests=None, *, passed=None, exports=None):
    payload = payload or module(provider=True)
    tests = tests if tests is not None else cases(provider=True)
    exports = [export(provider())] if exports is None else exports
    return shown(payload, tests, passed=passed, exports=exports)


def test_the_asserted_amount_is_read():
    assert findings() == NONE


def test_it_is_read_without_a_table():
    payload = module(provider=True)
    dues, _band, tops, rates, flat = payload["rules"]
    dues["versions"][0]["formula"] = PLAIN["yearly_dues"]
    named = [flat]
    for prefix, rule in (("top", tops), ("rate", rates)):
        for band, value in rule["versions"][0]["values"].items():
            one = copy.deepcopy(flat)
            one |= {"name": f"{prefix}_{band}", "dtype": rule["dtype"]}
            one["versions"][0]["formula"] = str(value)
            named.append(one)
    payload["rules"] = [dues, *named]
    tests = cases(provider=True)
    for case in tests:
        del case["output"][f"{LOCAL}#dues_band"]
    assert findings(payload, tests) == NONE
    for case in tests:
        del case["output"][INCOME]
    assert findings(payload, tests) == ALL


def test_only_a_case_that_asserts_it_has_it():
    assert findings(tests=cases(provider=True, asserted=None)) == ALL
    tests = cases(provider=True)
    for case in tests:
        if case["output"][INCOME] in (7000, 9000, 5001):
            del case["output"][INCOME]
    assert findings(tests=tests) == ({2}, {9000})


@pytest.mark.parametrize(
    "asserted",
    ["us:statutes/77/7/a#farm_income", f"{LOCAL}#farm_income", "farm_income"],
)
def test_only_the_exact_target_counts(asserted):
    assert findings(tests=cases(provider=True, asserted=asserted)) == ALL


def test_the_module_must_import_it():
    payload = module(provider=True, imports=("us:statutes/77/7/a#crop_size",))
    assert findings(payload) == ALL


def test_an_amount_against_the_inputs_of_its_case_shows_nothing():
    # The engine works out another income from the case's inputs and refuses it.
    tests = cases(provider=True)
    for case in tests:
        case["input"] = {f"{PROVIDER}#input.crop_income": 1}
    assert findings(tests=tests, passed=()) == ALL
    # An income that doesn't fit the asserted dues shows nothing by itself.
    tests = cases(provider=True)
    for case in tests:
        case["output"][INCOME] += 100
    assert findings(tests=tests) == ALL


@pytest.mark.parametrize(
    ("changed", "clauses"),
    [
        ({"rates": {1: 0.03, 2: 0.07, 3: 0.07}}, {3}),
        ({"rates": {1: 0.05, 2: 0.03, 3: 0.07}}, {2, 3}),
        ({"skip": 2}, {3, 4}),
    ],
)
def test_a_wrong_rule_stays_refused(changed, clauses):
    payload, tests = module(provider=True, **changed), cases(provider=True, **changed)
    assert findings(payload, tests)[0] == clauses


def test_a_wrong_edge_stays_refused():
    payload, tests = module(provider=True, below=(1,)), cases(provider=True, below=(1,))
    assert findings(payload, tests) == (set(), {9000})


def test_income_plus_rate_stays_refused():
    dues = "if dues_band == 0: flat_dues\nelse: farm_income + dues_rate[dues_band]"
    tests = cases(lambda income, _band, rate: income + rate, provider=True)
    assert findings(module(provider=True, dues=dues), tests)[0] == {2, 3, 4}


def amounts(content=None, *, taken=(), uri=INCOME, imports=(INCOME,), entity="Person"):
    exports = [export(provider() if content is None else content, uri, imports)]
    rules = {
        "yearly_dues": {
            "entity": entity,
            "versions": [{"formula": "farm_income * dues_rate[dues_band]"}],
        }
    }
    return imported_amounts({"imports": list(imports)}, exports, rules, taken)


def test_which_imports_are_amounts():
    assert amounts() == {"farm_income": INCOME}
    assert amounts(provider(dtype="Judgment")) == {}
    assert amounts(provider(kind="parameter")) == {}
    # A rule about a household doesn't read a person's own amount.
    assert amounts(provider(entity="Household")) == {}
    assert amounts(entity="Household") == {}
    assert amounts(taken={"farm_income"}) == {}
    assert amounts("rules: [") == {}
    assert amounts("rules: none") == {}
    assert amounts(imports=(INCOME, "us:statutes/77/7/a#farm_income")) == {}


def test_the_case_itself_is_not_changed():
    case = cases(provider=True)[0]
    before = copy.deepcopy(case)
    view = exact_case(case, LOCAL, {"farm_income": INCOME})
    assert view["input"] == {INCOME: 3000}
    assert set(view["output"]) == {f"{LOCAL}#dues_band", f"{LOCAL}#yearly_dues"}
    assert case == before


@pytest.mark.parametrize("value", ["3000", True, [3000], None])
def test_only_a_plain_number_is_an_amount(value):
    case = cases(provider=True)[0]
    case["output"][INCOME] = value
    view = exact_case(case, LOCAL, {"farm_income": INCOME})
    assert view is None or view["input"] == {}


def test_an_own_input_and_an_import_of_one_name_cannot_be_told_apart():
    tests = cases(provider=True)
    for case in tests:
        case["input"][f"{LOCAL}#input.farm_income"] = case["output"][INCOME]
    assert exact_case(tests[0], LOCAL, {"farm_income": INCOME}) is None
    assert findings(tests=tests) == ALL


def test_an_edge_of_another_modules_input_shows_nothing():
    # The other module takes $1,000 of costs off $9,000. The rule here gets $8,000,
    # so no case stands on the edge, whatever that module calls its own input.
    tests = cases(provider=True)
    for case in tests:
        if case["name"] == "income 9000":
            case["input"] = {
                f"{PROVIDER}#input.farm_income": 9000,
                f"{PROVIDER}#input.farm_costs": 1000,
            }
            case["output"][INCOME] = 8000
            case["output"][f"{LOCAL}#yearly_dues"] = 240
    assert findings(tests=tests) == (set(), {9000})


def test_the_target_must_be_the_canonical_one():
    moved = replace(
        export(provider()), canonical_target="us:statutes/77/7/a#farm_income"
    )
    assert findings(exports=[moved]) == ALL


def test_the_engine_checks_the_asserted_amount(real_engine, tmp_path):
    root = tmp_path / "rulespec-us"
    folder = root / "us/statutes/99/9998"
    folder.mkdir(parents=True)
    payload = module(provider=True)
    (folder / "a.yaml").write_text(provider())
    (folder / "b.yaml").write_text(yaml.safe_dump(payload, sort_keys=False))
    artifact = tmp_path / "compiled.json"
    compiled = run_rulespec_compile(
        binary=real_engine.binary,
        program=folder / "b.yaml",
        rulespec_roots=[root],
        output=artifact,
        cwd=real_engine.root,
        env={"PATH": os.environ.get("PATH", "")},
    )
    assert compiled.returncode == 0, compiled.stderr or compiled.stdout
    pipeline = ValidatorPipeline(
        policy_repo_path=root / "us",
        axiom_rules_path=real_engine.root,
        enable_oracles=False,
        local_corpus_release=None,
        enforce_repository_layout=False,
    )
    tests = cases(provider=True)
    # Both amounts of this case fit each other, but not the case's own input.
    against = {**tests[3], "name": "against", "input": tests[0]["input"]}
    issues = pipeline._run_rulespec_test_cases(
        rules_file=folder / "b.yaml",
        compiled_path=artifact,
        compiled_payload=json.loads(artifact.read_text()),
        cases=[*tests, against],
    )
    passed = pipeline._passed_companion_cases
    assert issues and all("`against`" in issue for issue in issues), issues
    assert [id(case) for case in passed] == [id(case) for case in tests]
    assert findings(payload, tests, passed=passed) == NONE
    only = [case for case in tests if case["name"] != "income 7000"]
    for case in only:
        if case["output"][INCOME] in (5001, 9000):
            del case["output"][INCOME]
    assert findings(payload, [*only, against], passed=passed) == ({2}, {9000})
