"""New output needs a case just across each printed edge, beside the one at it.

The modules and the short sentences here are test-made. They are no law and no encoder
output.
"""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.checks import load_checks
from axiom_encode.harness import both_sides_of_an_edge as sides
from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CHECK = "complete-source-unit:tests/boundary-one-sided"
BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
CITATION = "us/statute/7/2017/a"
PREFIX = "us:statutes/7/2017/a#"


def _rule(name, formula, excerpt, **fields):
    return {
        "name": name,
        "kind": "derived",
        "entity": "Household",
        "period": "Month",
        "dtype": "Money",
        "unit": "USD",
        "source": "synthetic",
        **fields,
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {
                            "corpus_citation_path": CITATION,
                            "excerpt": excerpt,
                        },
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
    }


def _module(source, formula, input_name, dtype):
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "test-made",
                "source_verification": {"corpus_citation_path": CITATION},
                "proof_validation": {"required": True},
            },
            "inputs": [
                {
                    "name": input_name,
                    "entity": "Household",
                    "dtype": dtype,
                    "period": "Month",
                }
            ],
            "rules": [_rule("grant", formula, source)],
        },
        sort_keys=False,
    )


def _cases(input_name, amounts):
    return [
        {
            "name": f"{input_name} {given}",
            "period": "2026-01",
            "input": {f"{PREFIX}input.{input_name}": given},
            "output": {f"{PREFIX}grant": paid},
        }
        for given, paid in amounts.items()
    ]


def _issues(source, formula, input_name, dtype, amounts, **options):
    return _analyse(
        source,
        _module(source, formula, input_name, dtype),
        _cases(input_name, amounts),
        **options,
    )


def _analyse(source, content, cases, **options):
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    return sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_numeric_grounding_occurrences=(
            vp.extract_typed_numeric_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
        imported_symbol_contents=(),
        imported_export_bindings=(),
        **options,
    ).issues


def _of(issues, check):
    return [issue for issue in issues if issue.check == check]


MORE_THAN = (
    "The grant is $90 a month if the monthly income is more than $500.",
    "if monthly_income > 500: 90 else: 0",
    "monthly_income",
    "Money",
)
AT_LEAST = (
    "The grant is $90 a month if the household has at least 3 members.",
    "if member_count >= 3: 90 else: 0",
    "member_count",
    "Count",
)
NOT_MORE_THAN = (
    "The grant is $90 a month if the monthly income is not more than $500.",
    "if monthly_income <= 500: 90 else: 0",
    "monthly_income",
    "Money",
)
LESS_THAN = (
    "The grant is $90 a month if the head is less than 19 years old.",
    "if head_age < 19: 90 else: 0",
    "head_age",
    "Integer",
)


@pytest.mark.parametrize(
    ("rule", "amounts"),
    [
        (MORE_THAN, {500: 0, 500.01: 90}),
        (MORE_THAN, {500: 0, 501: 90}),
        (AT_LEAST, {3: 90, 2: 0}),
        (NOT_MORE_THAN, {500: 90, 500.01: 0}),
        (LESS_THAN, {19: 0, 18: 90}),
    ],
)
def test_a_case_at_the_edge_and_one_just_across_it_pass(rule, amounts):
    issues = _issues(*rule, amounts, both_sides_of_edges=True)
    assert not _of(issues, BOUNDARY)
    assert not _of(issues, CHECK)


@pytest.mark.parametrize(
    ("rule", "amounts", "side", "near"),
    [
        # None across the edge, the other one too far, only the same side.
        (MORE_THAN, {500: 0}, "above", "500.01 or 501"),
        (MORE_THAN, {500: 0, 600: 90}, "above", "500.01 or 501"),
        (MORE_THAN, {500: 0, 499.99: 0}, "above", "500.01 or 501"),
        (AT_LEAST, {3: 90, 1: 0, 4: 90}, "below", "2"),
        (NOT_MORE_THAN, {500: 90, 499: 90}, "above", "500.01 or 501"),
        (LESS_THAN, {19: 0, 17: 90, 20: 0}, "below", "18"),
    ],
)
def test_an_edge_that_only_its_own_case_tries_is_named(rule, amounts, side, near):
    issues = _issues(*rule, amounts, both_sides_of_edges=True)
    assert not _of(issues, BOUNDARY)
    (issue,) = _of(issues, CHECK)
    name, edge = rule[2], next(iter(amounts))
    assert f"`{name} {edge}` has `{name}` = {edge}" in issue
    assert f"gives it a value just {side}, such as {near}." in issue
    assert issue.expected.startswith(f"case just {side} ")
    assert "same other facts" in issue


@pytest.mark.parametrize("rule", [MORE_THAN, AT_LEAST, NOT_MORE_THAN, LESS_THAN])
def test_nothing_is_asked_unless_the_caller_wants_it(rule):
    edge = 500 if rule[3] == "Money" else 3 if rule is AT_LEAST else 19
    paid = 90 if rule in (AT_LEAST, NOT_MORE_THAN) else 0
    assert not _of(_issues(*rule, {edge: paid}), CHECK)
    assert _of(_issues(*rule, {edge: paid}, both_sides_of_edges=True), CHECK)


def test_a_number_that_is_printed_twice_is_asked_once():
    source = (
        "The grant is $90 a month if the monthly income is more than $500. "
        "A grant of $90 is paid only if the monthly income is more than $500."
    )
    issues = _issues(source, *MORE_THAN[1:], {500: 0}, both_sides_of_edges=True)
    (issue,) = _of(issues, CHECK)
    assert issue.count("has `monthly_income` = 500") == 1


def test_an_input_that_nothing_compares_is_not_the_one_at_the_edge():
    """The rent is $500 too, and the formula that adds it compares nothing."""

    source, formula, *_ = MORE_THAN
    module = yaml.safe_load(_module(source, formula, "monthly_income", "Money"))
    module["inputs"].insert(0, {**module["inputs"][0], "name": "monthly_rent"})
    module["rules"].append(_rule("aid_and_rent", "grant + monthly_rent", source))
    cases = _cases("monthly_income", {500: 0})
    cases[0]["input"] = {f"{PREFIX}input.monthly_rent": 500, **cases[0]["input"]}
    cases[0]["output"][f"{PREFIX}aid_and_rent"] = 500
    issues = _analyse(source, yaml.safe_dump(module), cases, both_sides_of_edges=True)
    (issue,) = _of(issues, CHECK)
    assert "has `monthly_income` = 500" in issue
    assert "monthly_rent" not in issue
    # A rent just above $500 is no case across the edge.
    across = {**cases[0], "name": "more rent", "input": dict(cases[0]["input"])}
    across["input"][f"{PREFIX}input.monthly_rent"] = 501
    across["output"] = {**cases[0]["output"], f"{PREFIX}aid_and_rent": 501}
    issues = _analyse(
        source, yaml.safe_dump(module), [*cases, across], both_sides_of_edges=True
    )
    assert _of(issues, CHECK)


def test_an_edge_without_a_case_is_only_reported_once():
    issues = _issues(*MORE_THAN, {400: 0, 501: 90}, both_sides_of_edges=True)
    assert _of(issues, BOUNDARY)
    assert not _of(issues, CHECK)


def _missing(name, value, *others, above=False, percentage=None):
    return sides.missing_neighbour(
        "tested",
        at_edge=[("at", name, value)],
        given={name: [value, *others]},
        above=above,
        printed_percentage=percentage,
    )


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("monthly_income", 0),
        ("months_worked", 0),
        ("household_size", 1),
        ("family_size", 1),
        ("household_member_count", 1),
        ("number_of_persons_in_household", 1),
        ("size_of_the_assistance_unit", 1),
    ],
)
def test_no_case_below_zero_and_no_household_of_nobody(name, value):
    assert _missing(name, value) is None
    assert _missing(name, value, above=True)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("household_size", 2),
        ("child_count", 1),
        ("number_of_children_in_household", 1),
        ("months_worked", 1),
    ],
)
def test_one_person_less_can_exist(name, value):
    assert _missing(name, value).suggestion("Count") == str(value - 1)
    assert _missing(name, value, value - 1) is None


@pytest.mark.parametrize(
    ("value", "other", "above", "percentage", "near"),
    [
        (500, 501, True, None, True),
        (500, 501.01, True, None, False),
        (500, 499, True, None, False),
        (500, 499, False, None, True),
        (0.25, 0.26, True, 0.25, True),
        (0.25, 0.2501, True, 0.25, True),
        (0.25, 0.27, True, 0.25, False),
        # A percentage given in points, or an amount that isn't one.
        (25, 26, True, 0.25, True),
        (0.25, 1, True, None, True),
    ],
)
def test_just_across_is_at_most_one_unit(value, other, above, percentage, near):
    found = _missing("tested", value, other, above=above, percentage=percentage)
    assert (found is None) is near


@pytest.mark.parametrize(
    ("dtype", "percentage", "text"),
    [("Rate", 0.25, "0.2501"), ("Money", None, "0.26 or 1.25"), ("", None, "1.25")],
)
def test_the_suggested_value_suits_the_input(dtype, percentage, text):
    found = _missing("tested", 0.25, above=True, percentage=percentage)
    assert found.suggestion(dtype) == text


def test_one_of_two_inputs_at_the_edge_is_enough():
    found = sides.missing_neighbour(
        "tested",
        at_edge=[("at", "earned", 500), ("at", "unearned", 500)],
        given={"earned": [500], "unearned": [500, 501]},
        above=True,
        printed_percentage=None,
    )
    assert found is None
    assert (
        sides.missing_neighbour(
            "tested", at_edge=[], given={}, above=True, printed_percentage=None
        )
        is None
    )


def test_a_long_list_is_cut():
    one = _missing("income", 500, above=True)
    text = sides.finding_text([(f"({n})=500", one) for n in range(5)], {}, limit=2)
    assert text.count("has `income` = 500") == 2
    assert "3 more edge(s)" in text


@pytest.mark.parametrize("new_output", [True, False])
def test_the_validator_asks_new_output_only(tmp_path, monkeypatch, new_output):
    seen = {}

    def spy(*_args, **options):
        seen.update(options)
        return "analysis"

    monkeypatch.setattr(vp, "analyze_complete_source_unit", spy)
    policy_repo = tmp_path / "rulespec-us" / "us"
    rules_file = policy_repo / "statutes/7/2017/a.yaml"
    rules_file.parent.mkdir(parents=True)
    content = _module(*MORE_THAN)
    rules_file.write_text(content)
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=policy_repo,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        source_citation_path=CITATION,
        enable_oracles=False,
        enforce_repository_layout=False,
        require_complete_source_unit=True,
        require_version_coverage=new_output,
    )
    source = MORE_THAN[0]
    monkeypatch.setattr(vp, "_fetch_corpus_source_text", lambda _c: source)
    monkeypatch.setattr(vp, "_fetch_corpus_proof_evidence_text", lambda _c: source)
    result = pipeline._complete_source_unit_analysis(
        content,
        validation_source_texts={CITATION: source},
        test_cases=[],
        rules_file=rules_file,
        proof_source_texts={CITATION: source},
    )
    assert result == "analysis"
    assert seen["both_sides_of_edges"] is new_output


def test_the_retry_text_asks_for_the_same_case():
    text = evals._format_validation_retry_feedback(
        ["[complete-source-unit:tests] Companion tests stop at the edge: (a)=500"]
    )
    assert "just across it: at most one unit away" in " ".join(text.split())


def test_the_check_is_declared_and_blocks():
    check = load_checks()[CHECK]
    assert check.enforcement == "blocking"
    assert "just across" in check.fix
