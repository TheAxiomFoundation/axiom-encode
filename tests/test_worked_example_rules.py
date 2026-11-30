"""A worked example encoded as a rule (``complete-source-unit:worked-example``).

All modules and source text here are short and synthetic.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode import checks
from axiom_encode.harness.source_completeness import analyze_complete_source_unit
from axiom_encode.harness.validator_pipeline import (
    GENERALIST_REVIEWER_PROMPT,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)
from axiom_encode.harness.worked_example_rules import (
    CHECK_COMPUTED_FROM_CONSTANTS,
    CHECK_EXAMPLE_NAMED_OUTPUT,
    name_marks_worked_example,
    worked_example_issues,
)

CITATION = "us-zz/manual/agency/program/topic/block-1"
NAMED = CHECK_EXAMPLE_NAMED_OUTPUT.id
CONSTANTS = CHECK_COMPUTED_FROM_CONSTANTS.id


def _rule(name, formula, *, kind="derived", dtype="Money", **extra):
    rule = {"name": name, "kind": kind, "dtype": dtype}
    if kind == "derived":
        rule.update(entity="Household", period="Month")
    rule["versions"] = [{"effective_from": "2026-01-01", "formula": formula}]
    rule.update(extra)
    return rule


def _parameter(name, value, dtype="Money"):
    return _rule(name, str(value), kind="parameter", dtype=dtype)


def _payload(*rules, inputs=None):
    payload = {
        "format": "rulespec/v1",
        "module": {"summary": "Synthetic unit."},
        "rules": list(rules),
    }
    if inputs is not None:
        payload["inputs"] = inputs
    return payload


def _findings(*rules, inputs=None):
    issues = worked_example_issues(
        _payload(*rules, inputs=inputs), corpus_citation_path=CITATION
    )
    return [(issue.check, issue.subject.rule) for issue in issues]


# --------------------------------------------------------------------------
# The name shape
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "example_savings_balance",
        "example",
        "example2_rent",
        "Example_rent",
        "ms_j_countable_checking_balance",
        "mr_t_property_tax",
        "mrs_m_income_after_exemption",
        "income_of_mrs_m",
        "payment_from_mr_y_to_mr_x",
    ],
)
@pytest.mark.parametrize("dtype", ["", "Money", "Judgment"])
def test_names_that_mark_an_example_or_a_sample_person(name, dtype):
    assert name_marks_worked_example(name, dtype)


@pytest.mark.parametrize(
    "name",
    [
        "current_income_example_countable_assets",
        "stated_example_gross_income",
        "shelter_cost_example",
        "rent_example2",
    ],
)
def test_a_later_example_part_marks_an_amount_only(name):
    for dtype in ("Money", "Rate", "Count", "Integer", "Decimal"):
        assert name_marks_worked_example(name, dtype)
    for dtype in ("", "Judgment", "Boolean", "Text", "money"):
        assert not name_marks_worked_example(name, dtype)


@pytest.mark.parametrize(
    "name",
    [
        "countable_assets",
        "ms_snap_gross_income_limit",  # a jurisdiction prefix
        "ms_s_corporation_income_tax",  # a form or entity letter, not a person
        "ms_w_2_withholding",
        "ms_k_12_tuition_credit",
        "ms_w_2g_winnings",
        "ms_h_2a_worker_excluded",
        "ms_k_1_distributive_share",
        "ms_e_and_t_reimbursement",
        "ms_s_corp_rate",
        "ms_pit_2026_rate",
        "mr_rate",
        "exemplary_damages_excluded",
        "counterexample_rate",
        "sample_household_size",  # not a mark: `sample` also names real law
        "examples_total",  # the plural names a list that the law gives
        "notice_gives_document_examples",
        "mrs",
        "ms_",
        "ms_1_rate",
        "ms_ab_rate",
        "exampled",
        "",
    ],
)
@pytest.mark.parametrize("dtype", ["", "Money", "Judgment"])
def test_names_that_do_not(name, dtype):
    assert not name_marks_worked_example(name, dtype)


def test_in_a_mississippi_unit_ms_is_the_jurisdiction_prefix():
    name = "ms_d_snap_benefit"
    assert name_marks_worked_example(name)
    assert not name_marks_worked_example(name, jurisdiction="us-ms")
    assert name_marks_worked_example("mrs_m_income", jurisdiction="us-ms")
    rule = _rule(name, "base_benefit * 2")
    assert (
        worked_example_issues(
            _payload(rule), corpus_citation_path="us-ms/manual/dhs/snap/block-1"
        )
        == []
    )
    assert _findings(rule) == [(NAMED, name)]


# --------------------------------------------------------------------------
# Blocking: an example-named derived rule, or a formula that reads such a name
# --------------------------------------------------------------------------


def test_a_derived_rule_named_for_an_example_is_refused():
    assert _findings(
        _parameter("example_rent", 550),
        _parameter("example_payment", 250),
        _rule("example_shelter_cost", "example_rent - example_payment"),
    ) == [(NAMED, "example_shelter_cost")]


def test_a_derived_rule_named_for_a_sample_person_is_refused():
    assert _findings(
        _parameter("joint_balance", 3000),
        _rule("ms_j_countable_balance", "joint_balance"),
    ) == [(NAMED, "ms_j_countable_balance")]


def test_one_token_input_does_not_hide_an_example_named_output():
    assert _findings(
        _parameter("example_rent", 550),
        _rule("example_shelter_cost", "if example_shares: 0 else: example_rent"),
        inputs=[{"name": "example_shares", "entity": "Household", "dtype": "Boolean"}],
    ) == [(NAMED, "example_shelter_cost")]


def test_a_neutral_output_that_reads_an_example_parameter_is_refused():
    findings = _findings(
        _parameter("example_savings_balance", 900),
        _parameter("example_checking_balance", 900),
        _parameter("wage_deposit", 400),
        _rule(
            "countable_assets",
            "example_savings_balance + example_checking_balance - wage_deposit",
        ),
    )
    assert findings == [(NAMED, "countable_assets")]


def test_a_formula_that_reads_an_example_named_input_is_refused():
    assert _findings(
        _rule("shelter_cost", "max(0, rent - example_payment)"),
        inputs=[{"name": "example_payment", "entity": "Household", "dtype": "Money"}],
    ) == [(NAMED, "shelter_cost")]


def test_a_parameter_whose_formula_reads_an_example_name_is_refused():
    assert _findings(
        _parameter("example_rent", 550),
        _parameter("allowed_rent", "example_rent"),
    ) == [(NAMED, "allowed_rent")]


def test_a_later_example_part_refuses_an_amount_and_what_reads_it():
    assert _findings(
        _parameter("current_example_savings", 900),
        _parameter("current_example_wages", 400),
        _rule(
            "current_example_assets", "current_example_savings - current_example_wages"
        ),
        _rule("assets_match", "current_example_assets == 500", dtype="Judgment"),
    ) == [(NAMED, "current_example_assets"), (NAMED, "assets_match")]


def test_a_later_example_part_on_a_judgment_is_a_legal_list_member():
    # "Examples of verification include ..." is law; the Judgment that reads
    # the list is not a worked example.
    assert (
        _findings(
            _rule(
                "listed_verification_example_present",
                "kind == 'receipt' or kind == 'record'",
                dtype="Judgment",
            ),
            _rule(
                "verified",
                "listed_verification_example_present or notice_gives_examples",
                dtype="Judgment",
            ),
        )
        == []
    )


@pytest.mark.parametrize(
    "inputs",
    [
        [{"name": "stated_example_income", "entity": "Person", "dtype": "Money"}],
        {"stated_example_income": {"entity": "Person", "dtype": "Money"}},
    ],
)
def test_a_declared_amount_input_with_a_later_example_part_is_marked(inputs):
    rule = _rule("budgeted_income", "stated_example_income + extras")
    assert _findings(rule, inputs=inputs) == [(NAMED, "budgeted_income")]
    assert _findings(rule) == []  # an undeclared free name has no type
    flag = [{"name": "stated_example_income", "entity": "Person", "dtype": "Boolean"}]
    assert _findings(rule, inputs=flag) == []


@pytest.mark.parametrize("kind", ["derived_relation", "composition", "Derived", None])
def test_a_marked_rule_of_another_kind_is_refused(kind):
    rule = _rule("example_shelter_cost", "rent - payment")
    rule["kind"] = kind
    assert _findings(rule) == [(NAMED, "example_shelter_cost")]


def test_a_marked_parameter_that_computes_is_refused():
    assert _findings(_parameter("example_assets", "900 + 900 - 400")) == [
        (NAMED, "example_assets")
    ]


@pytest.mark.parametrize("formula", ["550", 550, 0.00001, "-550", "(550)", "1,400"])
def test_a_marked_parameter_that_states_one_value_passes(formula):
    assert _findings(_parameter("example_rent", formula)) == []


def test_a_marked_parameter_table_passes():
    table = {
        "name": "example_balances",
        "kind": "parameter",
        "dtype": "Money",
        "versions": [{"effective_from": "2026-01-01", "values": {1: 900, 2: 900}}],
    }
    assert _findings(table) == []


def test_a_comment_or_a_string_that_says_example_is_not_a_reference():
    assert (
        _findings(
            _rule("shelter_cost", "max(0, rent - paid)  # see example_rent: it's 550"),
            _rule("label", "'it\\'s example_rent'", dtype="Text"),
            _parameter("example_rent", "550  # stated in the example"),
            _parameter("example_status", "'single'", dtype="Text"),
            _parameter("example_bill", "((600))"),
        )
        == []
    )


def test_a_marked_parameter_with_one_computing_version_is_refused():
    rule = _parameter("example_assets", "900 + 900")
    rule["versions"].append({"effective_from": "2027-01-01", "formula": None})
    assert _findings(rule) == [(NAMED, "example_assets")]


def test_findings_do_not_depend_on_the_order_of_the_rules():
    rules = [
        _parameter("example_bill", 600),
        _parameter("months", 6, dtype="Count"),
        _parameter("base", 10),
        _rule("monthly", "example_bill / months"),
        _rule("double_base", "base * 2"),
        _rule("triple", "double_base + base"),
        _rule("loop_a", "loop_b + base"),
        _rule("loop_b", "loop_a + 1"),
        _rule("general", "income - base"),
    ]
    expected = {(NAMED, "monthly"), (CONSTANTS, "double_base"), (CONSTANTS, "triple")}
    for shift in range(len(rules)):
        rotated = rules[shift:] + rules[:shift]
        assert set(_findings(*rotated)) == expected
        assert set(_findings(*reversed(rotated))) == expected


def test_the_finding_names_every_example_name_the_formula_reads():
    (issue,) = worked_example_issues(
        _payload(
            _parameter("example_b", 2),
            _parameter("example_a", 1),
            _rule("total", "example_b + example_a + other"),
        ),
        corpus_citation_path=CITATION,
    )
    assert issue.found == "example_a, example_b"
    assert issue.subject.citation == CITATION
    assert str(issue).startswith("[complete-source-unit:worked-example] ")
    assert not checks.issue_is_advisory(issue)


def test_a_general_rule_beside_unread_example_parameters_passes():
    # Numeric recall asks for a named scalar for the numbers of an example.
    # A parameter that no formula reads is how a module answers it.
    assert (
        _findings(
            _parameter("example_rent", 550),
            _parameter("example_payment", 250),
            _rule(
                "shelter_cost",
                "if shares_expenses: max(0, rent - payment_received) else: rent",
            ),
        )
        == []
    )


def test_a_module_of_unread_example_parameters_only_passes():
    assert (
        _findings(
            _parameter("mrs_m_savings_balance", 3000),
            _parameter("mrs_m_monthly_income", 900),
        )
        == []
    )


def test_an_example_name_inside_a_quoted_label_is_not_a_reference():
    rule = _rule("is_listed", "kind == 'example_kind'", dtype="Judgment")
    assert _findings(rule) == []


# --------------------------------------------------------------------------
# Advisory: a derived amount computed from stated numbers only
# --------------------------------------------------------------------------


def test_an_amount_computed_from_parameters_only_is_an_advisory_finding():
    issues = worked_example_issues(
        _payload(
            _parameter("savings_balance", 900),
            _parameter("checking_balance", 900),
            _parameter("wage_deposit", 400),
            _rule(
                "countable_assets", "savings_balance + checking_balance - wage_deposit"
            ),
        ),
        corpus_citation_path=CITATION,
    )
    assert [(issue.check, issue.subject.rule) for issue in issues] == [
        (CONSTANTS, "countable_assets")
    ]
    assert checks.issue_is_advisory(issues[0])
    assert checks.partition_by_enforcement(issues) == ([], issues)


def test_the_closure_is_transitive_through_derived_rules():
    assert _findings(
        _parameter("property_value", 2350),
        _parameter("savings", 2400),
        _parameter("asset_limit", 4500),
        _rule("combined_assets", "property_value + savings"),
        _rule("asset_excess", "max(0, combined_assets - asset_limit)"),
    ) == [(CONSTANTS, "combined_assets"), (CONSTANTS, "asset_excess")]


def test_literal_arithmetic_with_no_name_is_a_finding():
    assert _findings(_rule("monthly_average", "600 / 6")) == [
        (CONSTANTS, "monthly_average")
    ]


@pytest.mark.parametrize(
    "rules",
    [
        pytest.param(
            (_parameter("limit", 2000), _rule("resource_limit", "limit")),
            id="alias-of-one-parameter",
        ),
        pytest.param((_rule("credit", "0"),), id="literal"),
        pytest.param((_rule("credit", 0),), id="yaml-number"),
        pytest.param((_rule("rate", 0.00001, dtype="Rate"),), id="yaml-small-float"),
        pytest.param((_rule("credit", "(100)"),), id="literal-in-parentheses"),
        pytest.param((_rule("credit", "((-(100)))"),), id="nested-parentheses"),
        pytest.param((_rule("credit", "100  # fixed"),), id="literal-and-comment"),
        pytest.param(
            (_parameter("limit", 2000), _rule("negative_limit", "-limit")),
            id="signed-alias",
        ),
        pytest.param(
            (
                _parameter("standard", 931),
                _parameter("income", 875),
                _rule("eligible", "income < standard", dtype="Judgment"),
            ),
            id="judgment",
        ),
        pytest.param(
            (_rule("not_refundable", "false", dtype="Judgment"),), id="constant-flag"
        ),
        pytest.param(
            (_parameter("rate", "0.3"), _rule("amount", "income * rate")),
            id="reads-a-free-input",
        ),
        pytest.param(
            (
                _parameter("rate", "0.3"),
                _rule("base", "income * rate"),
                _rule("amount", "base - 20"),
            ),
            id="reads-an-input-through-a-derived-rule",
        ),
        pytest.param(
            (
                _rule("household_income", "member_income", kind="parameter"),
                _rule("amount", "household_income - 20"),
            ),
            id="parameter-that-reads-an-input",
        ),
        pytest.param(
            (
                _rule(
                    "days", "days_between(period_start, period_end) + 1", dtype="Count"
                ),
            ),
            id="period",
        ),
        pytest.param(
            (
                {"name": "members", "kind": "data_relation"},
                _rule("size", "len(members) + 1", dtype="Count"),
            ),
            id="relation",
        ),
        pytest.param(
            (
                {
                    "name": "limits",
                    "kind": "parameter",
                    "dtype": "Money",
                    "indexed_by": "household_size",
                    "versions": [{"effective_from": "2026-01-01", "values": {1: 5}}],
                },
                _rule("double_limit", "limits[2] * 2"),
            ),
            id="parameter-table",
        ),
        pytest.param(
            (_rule("a", "b + 1"), _rule("b", "a + 1")),
            id="cycle",
        ),
        pytest.param(
            (_rule("label", "'a' + 'b'", dtype="Text"),),
            id="text",
        ),
    ],
)
def test_shapes_with_no_advisory_finding(rules):
    assert _findings(*rules) == []


def test_a_very_long_chain_is_walked_without_recursion():
    rules = [_rule(f"r{index}", f"r{index + 1} + 1") for index in range(3000)]
    rules.append(_parameter("r3000", 1))
    assert _findings(*rules) == [(CONSTANTS, f"r{index}") for index in range(3000)]
    rules[-1] = _parameter("r3000", "income")
    assert _findings(*rules) == []


def test_a_rule_that_reads_a_cycle_is_not_constant():
    assert (
        _findings(
            _rule("a", "b + 1"),
            _rule("b", "c + 1"),
            _rule("c", "b + 1"),
            _rule("d", "d + 1"),
            _parameter("p", 1),
            _rule("e", "p + a"),
        )
        == []
    )


def test_a_shared_constant_is_reported_for_each_reader():
    assert _findings(
        _parameter("p", 1),
        _rule("shared", "p + 1"),
        _rule("left", "shared + p"),
        _rule("right", "shared * 2"),
        _rule("top", "left + right"),
    ) == [
        (CONSTANTS, "shared"),
        (CONSTANTS, "left"),
        (CONSTANTS, "right"),
        (CONSTANTS, "top"),
    ]


def test_every_version_must_be_free_of_inputs():
    rule = _rule("amount", "base * 2")
    rule["versions"].append({"effective_from": "2027-01-01", "formula": "income * 2"})
    assert _findings(_parameter("base", 10), rule) == []


def test_a_rule_gets_one_finding_and_the_blocking_one_wins():
    assert _findings(
        _parameter("example_bill", 600),
        _parameter("example_months", 6),
        _rule("example_monthly_average", "example_bill / example_months"),
        _rule("monthly_average", "example_bill / example_months"),
    ) == [(NAMED, "example_monthly_average"), (NAMED, "monthly_average")]


@pytest.mark.parametrize(
    "payload",
    [
        {"format": "rulespec/v1"},
        {"format": "rulespec/v1", "rules": None},
        {"format": "rulespec/v1", "rules": "text"},
        {"format": "rulespec/v1", "rules": [None, 7, {"kind": "derived"}]},
        {"format": "rulespec/v1", "rules": [{"name": "a", "kind": ["derived"]}]},
        {
            "format": "rulespec/v1",
            "rules": [
                {"name": "a", "kind": "derived", "dtype": {"x": 1}, "versions": 7},
                {"name": "b", "kind": "derived", "dtype": "Money", "versions": [7]},
                {
                    "name": "c",
                    "kind": "derived",
                    "dtype": "Money",
                    "versions": [{"formula": True}],
                },
            ],
        },
        {
            "format": "rulespec/v1",
            "rules": [_rule("a", "b * 2"), _parameter("b", 1), _parameter("b", 2)],
        },
        {"format": "rulespec/v1", "inputs": {7: {"dtype": "Money"}, "x": 3}},
        {
            "format": "rulespec/v1",
            "inputs": [{"name": 7, "dtype": "Money"}, "text", {"dtype": ["Money"]}],
            "rules": [_rule("a", "x_example_y + 1")],
        },
    ],
)
def test_malformed_and_ambiguous_payloads_give_no_finding_and_do_not_raise(payload):
    assert worked_example_issues(payload, corpus_citation_path=CITATION) == []


# --------------------------------------------------------------------------
# The findings reach the complete-source analysis
# --------------------------------------------------------------------------

SOURCE = (
    "The unit has $900 in a savings account and $900 in a checking account. "
    "It received $400 in wages. The $400 is excluded, leaving $1,400.\n"
)


def _analyze(payload, source=None):
    return analyze_complete_source_unit(
        yaml.safe_dump(payload, sort_keys=False),
        source or SOURCE,
        corpus_citation_path=CITATION,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )


def _worked_example(result):
    return [
        issue
        for issue in result.issues
        if issue.startswith("[complete-source-unit:worked-example]")
    ]


def test_the_analysis_refuses_an_output_that_reads_example_parameters():
    result = _analyze(
        _payload(
            _parameter("example_savings_balance", 900),
            _parameter("example_checking_balance", 900),
            _parameter("wage_deposit", 400),
            _parameter("stated_countable_assets", 1400),
            _rule(
                "countable_assets",
                "example_savings_balance + example_checking_balance - wage_deposit",
            ),
        )
    )
    (issue,) = _worked_example(result)
    assert issue.check == NAMED
    blocking, _advisory = checks.partition_by_enforcement(list(result.issues))
    assert issue in blocking


def test_the_analysis_reports_neutral_names_as_advisory_only():
    result = _analyze(
        _payload(
            _parameter("savings_balance", 900),
            _parameter("checking_balance", 900),
            _parameter("wage_deposit", 400),
            _parameter("stated_countable_assets", 1400),
            _rule(
                "countable_assets", "savings_balance + checking_balance - wage_deposit"
            ),
        )
    )
    (issue,) = _worked_example(result)
    assert issue.check == CONSTANTS
    _blocking, advisory = checks.partition_by_enforcement(list(result.issues))
    assert advisory == [issue]


def test_the_analysis_has_no_finding_for_a_general_rule():
    result = _analyze(
        _payload(
            _parameter("example_savings_balance", 900),
            _parameter("example_wages", 400),
            _parameter("example_result", 1400),
            _rule("countable_assets", "max(0, account_balances - current_income)"),
        )
    )
    assert _worked_example(result) == []


def test_both_checks_are_declared_with_their_enforcement():
    registry = checks.load_checks()
    assert registry[NAMED].enforcement == checks.BLOCKING
    assert registry[CONSTANTS].enforcement == checks.ADVISORY
    assert registry[NAMED].gate == registry[CONSTANTS].gate == "ci"
    assert registry[NAMED].category == "complete-source-unit:worked-example"


def test_the_generalist_reviewer_is_told_that_an_example_is_not_a_rule():
    (line,) = [
        line
        for line in GENERALIST_REVIEWER_PROMPT.splitlines()
        if "Worked examples are not rules" in line
    ]
    assert line.startswith("13. **Worked examples are not rules**: ")
    assert "Fail the review when the file turns the numbers of one such case" in line
    assert "(`example_...`, `ms_j_...`) that no formula reads" in line
    assert "is not an example." in line


# An example that states its arithmetic: `formula-output` asks for a derived
# output, so parameters alone are refused, and the accepted outcome is the
# general computation with inputs.
COMPUTED_SOURCE = (
    "Example: Mr. T receives a property tax bill of $600 every 6 months. "
    "The monthly amount is the $600 bill divided by 6, which equals $100.\n"
)
COMPUTED_PARAMETERS = (
    _parameter("example_bill", 600),
    _parameter("example_interval_months", 6, dtype="Count"),
    _parameter("example_monthly_amount", 100),
)


def _categories(payload):
    result = _analyze(payload, COMPUTED_SOURCE)
    return {
        checks.issue_record(issue, gate="ci")["category"] for issue in result.issues
    }


def test_an_example_that_states_arithmetic_is_accepted_as_a_general_rule():
    general = _rule("monthly_amount", "bill_amount / billing_interval_months")
    general["metadata"] = {
        "proof": {
            "atoms": [
                {
                    "path": "versions[0].formula",
                    "kind": "formula",
                    "source": {
                        "corpus_citation_path": CITATION,
                        "excerpt": (
                            "The monthly amount is the $600 bill divided by 6, "
                            "which equals $100."
                        ),
                    },
                }
            ]
        }
    }
    # The only finding left asks for companion tests; none are passed here.
    assert _categories(_payload(*COMPUTED_PARAMETERS, general)) == {
        "complete-source-unit:tests"
    }


def test_parameters_alone_do_not_answer_an_example_that_states_arithmetic():
    assert "complete-source-unit:formula-output" in _categories(
        _payload(*COMPUTED_PARAMETERS)
    )
    restated = _rule(
        "example_monthly_average", "example_bill / example_interval_months"
    )
    assert "complete-source-unit:worked-example" in _categories(
        _payload(*COMPUTED_PARAMETERS, restated)
    )
