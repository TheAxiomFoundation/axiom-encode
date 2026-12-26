"""A note on a printed limit that the companion cases of new output try on one side only.

The modules and the short sentences here are test-made. They are no law and no encoder
output.
"""

from __future__ import annotations

import pytest
import yaml

from axiom_encode.checks import (
    advisory_check_ids,
    issue_is_advisory,
    issue_record,
    load_checks,
    partition_by_enforcement,
)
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
NOT_MORE_THAN = (
    "The grant is $90 a month if the monthly income is not more than $500.",
    "if monthly_income <= 500: 90 else: 0",
    "monthly_income",
    "Money",
)
AT_LEAST = (
    "The grant is $90 a month if the household has at least 3 members.",
    "if member_count >= 3: 90 else: 0",
    "member_count",
    "Count",
)
LESS_THAN = (
    "The grant is $90 a month if the head is less than 19 years old.",
    "if head_age < 19: 90 else: 0",
    "head_age",
    "Integer",
)


def _notes(rule, amounts):
    issues = _issues(*rule, amounts, both_sides_of_edges=True)
    assert not _of(issues, BOUNDARY)
    return _of(issues, CHECK)


def _note(name, value, side, output="grant"):
    return f"The tests of `{output}` have `{name}` = {value} and nothing {side} it."


@pytest.mark.parametrize(
    ("rule", "amounts", "side"),
    [
        (MORE_THAN, {500: 0}, "above"),
        (MORE_THAN, {500: 0, 400: 0}, "above"),
        (NOT_MORE_THAN, {500: 90, 499: 90}, "above"),
        (AT_LEAST, {3: 90, 4: 90}, "below"),
        (LESS_THAN, {19: 0, 20: 0}, "below"),
    ],
)
def test_a_limit_with_one_side_is_noted(rule, amounts, side):
    (issue,) = _notes(rule, amounts)
    assert issue.endswith("] " + _note(rule[2], next(iter(amounts)), side))
    assert issue_is_advisory(issue)


@pytest.mark.parametrize(
    ("rule", "amounts"),
    [
        (MORE_THAN, {500: 0, 500.01: 90}),
        # Any distance: the amount may be rounded to ten dollars.
        (MORE_THAN, {500: 0, 510: 90}),
        (NOT_MORE_THAN, {500: 90, 900: 0}),
        (AT_LEAST, {3: 90, 1: 0}),
        (LESS_THAN, {19: 0, 18: 90}),
    ],
)
def test_a_case_on_the_other_side_closes_it(rule, amounts):
    assert not _notes(rule, amounts)


def _records(issues):
    """The typed records in their order; two issues with one text can differ in them."""

    return [issue_record(issue, gate="ci") for issue in issues]


@pytest.mark.parametrize("rule", [MORE_THAN, NOT_MORE_THAN, AT_LEAST, LESS_THAN])
def test_the_note_adds_nothing_that_refuses(rule):
    """Without the switch there is no note, and with it the refusals are the same."""

    edge = {"Money": 500, "Count": 3, "Integer": 19}[rule[3]]
    paid = 90 if "=" in rule[1] else 0
    before = _issues(*rule, {edge: paid})
    refusals, notes = partition_by_enforcement(
        _issues(*rule, {edge: paid}, both_sides_of_edges=True)
    )
    assert not _of(before, CHECK)
    assert _records(refusals) == _records(before)
    assert all(record["fingerprint"] for record in _records(before))
    assert [issue.check for issue in notes] == [CHECK]


def _named(formula, cases, *, source=MORE_THAN[0], inputs=("monthly_income",)):
    """A module with the limit $500 and the amount $90 as named parameters."""

    module = yaml.safe_load(_module(source, formula, inputs[0], "Money"))
    module["inputs"] = [{**module["inputs"][0], "name": name} for name in inputs]
    for number, (name, amount) in enumerate({"limit": "500", "amount": "90"}.items()):
        rule = _rule(name, amount, source, kind="parameter")
        del rule["entity"]
        module["rules"].insert(number, rule)
    return source, yaml.safe_dump(module, sort_keys=False), cases


def _income_cases(*rows):
    """Cases from the values of the inputs and the grant that they give."""

    return [
        {
            "name": f"case {number}",
            "period": "2026-01",
            "input": {f"{PREFIX}input.{name}": value for name, value in given.items()},
            "output": {f"{PREFIX}grant": paid},
        }
        for number, (given, paid) in enumerate(rows)
    ]


GRANT = "if monthly_income > limit: amount else: 0"


def test_a_clean_file_stays_clean():
    both = _named(
        GRANT,
        _income_cases(({"monthly_income": 500}, 0), ({"monthly_income": 501}, 90)),
    )
    assert _records(_analyse(*both)) == []
    assert _records(_analyse(*both, both_sides_of_edges=True)) == []


def test_a_case_that_may_not_exist_is_only_noted():
    source = (
        "The grant is $90 a month if the member worked not more than 3 months "
        "in the quarter."
    )
    rule = (source, "if months_worked <= 3: 90 else: 0", "months_worked", "Count")
    (issue,) = _notes(rule, {3: 90})
    assert issue_is_advisory(issue)


def test_the_limit_is_named_as_a_plain_number():
    source = "The grant is $90 a month if the assets are more than $100,000,000."
    rule = (source, "if assets > 100000000: 90 else: 0", "assets", "Money")
    (issue,) = _notes(rule, {100000000: 0})
    assert _note("assets", 100000000, "above") in issue


@pytest.mark.parametrize(
    ("words", "formula", "name", "dtype", "amounts"),
    [
        (
            "the monthly income is more than $500 but less than $600",
            "if monthly_income > 500 and monthly_income < 600: 90 else: 0",
            "monthly_income",
            "Money",
            {500: 0, 600: 0},
        ),
        (
            "the filing year is at least 2026",
            "if filing_period >= 2026: 90 else: 0",
            "filing_period",
            "Integer",
            {2026: 90},
        ),
        (
            "the ratio is at least 150 percent",
            "if ratio >= 1.5: 90 else: 0",
            "ratio",
            "Rate",
            {1.5: 90},
        ),
        (
            "the share is more than 0 percent",
            "if share > 0: 90 else: 0",
            "share",
            "Rate",
            {0: 0},
        ),
        (
            "the share is more than 25%",
            "if share > 0.25: 90 else: 0",
            "share",
            "Rate",
            {0.25: 0},
        ),
    ],
)
def test_no_note_for_a_range_a_year_or_a_percentage(
    words, formula, name, dtype, amounts
):
    rule = (f"The grant is $90 a month if {words}.", formula, name, dtype)
    assert not _notes(rule, amounts)
    # The edge check does ask for a case at each of these numbers.
    far = _issues(*rule, {7: 0}, both_sides_of_edges=True)
    assert _of(far, BOUNDARY)


def test_two_ends_in_two_rules_are_not_noted():
    source = (
        "The grant is $90 a month if the monthly income is more than $500 but "
        "less than $600."
    )
    module = yaml.safe_load(
        _module(source, "if enough and low: 90 else: 0", "monthly_income", "Money")
    )
    for name, formula in (
        ("enough", "monthly_income > 500"),
        ("low", "monthly_income < 600"),
    ):
        rule = _rule(name, formula, source, dtype="Judgment")
        del rule["unit"]
        module["rules"].append(rule)
    cases = _cases("monthly_income", {500: 0, 600: 0})
    # Each rule has a case at its own end only.
    for case, name in zip(cases, ("enough", "low"), strict=True):
        case["output"][f"{PREFIX}{name}"] = "not_holds"
    issues = _analyse(source, yaml.safe_dump(module), cases, both_sides_of_edges=True)
    assert not _of(issues, BOUNDARY)
    assert not _of(issues, CHECK)


def test_two_thousand_dollars_is_no_year():
    source = "The grant is $90 a month if the assets are more than $2000."
    rule = (source, "if assets > 2000: 90 else: 0", "assets", "Money")
    assert _notes(rule, {2000: 0})


@pytest.mark.parametrize(
    ("formula", "noted"),
    [
        ("if monthly_income > limit: 90 else: 0", True),
        ("if limit < monthly_income: 90 else: 0", True),
        ("if monthly_income > limit and monthly_income < 900: 90 else: 0", True),
        ("if monthly_income > limit * 1: 90 else: 0", False),
    ],
)
def test_the_input_is_compared_with_the_limit_itself(formula, noted):
    source, _formula, name, dtype = MORE_THAN
    module = yaml.safe_load(_module(source, formula, name, dtype))
    limit = _rule("limit", "500", "$500", kind="parameter")
    del limit["entity"]
    module["rules"].insert(0, limit)
    cases = _cases(name, {500: 0})
    options = {"both_sides_of_edges": True}
    issues = _analyse(source, yaml.safe_dump(module), cases, **options)
    assert not _of(issues, BOUNDARY)
    assert bool(_of(issues, CHECK)) is noted
    # The limit was another one on the day of the case.
    limit["versions"][0]["formula"] = "400"
    limit["versions"].append({"effective_from": "2027-01-01", "formula": "500"})
    issues = _analyse(source, yaml.safe_dump(module), cases, **options)
    assert not _of(issues, CHECK)


def test_a_comparison_with_another_amount_is_not_the_limit():
    source, _formula, name, dtype = MORE_THAN
    formula = "if monthly_income > limit and monthly_rent > floor: 90 else: 0"
    module = yaml.safe_load(_module(source, formula, name, dtype))
    module["inputs"].append({**module["inputs"][0], "name": "monthly_rent"})
    for parameter, amount in (("limit", "500"), ("floor", "200")):
        rule = _rule(parameter, amount, source, kind="parameter")
        del rule["entity"]
        module["rules"].append(rule)
    cases = _cases(name, {500: 0})
    cases[0]["input"][f"{PREFIX}input.monthly_rent"] = 300
    issues = _analyse(source, yaml.safe_dump(module), cases, both_sides_of_edges=True)
    assert not _of(issues, BOUNDARY)
    (issue,) = _of(issues, CHECK)
    assert _note(name, 500, "above") in issue


def _two_outputs(*cases):
    """A grant and a rebate with the same limit, each in a sentence of its own."""

    source = (
        "(1) The grant is $90 a month if the monthly income is more than $500.\n"
        "(2) The rebate is $70 a month if the monthly income is more than $500."
    )
    first, second = source.split("\n")
    module = yaml.safe_load(_module(first, *MORE_THAN[1:]))
    module["rules"].append(
        _rule("rebate", "if monthly_income > 500: 70 else: 0", second)
    )
    companion = [
        {
            "name": f"{given} {' '.join(output)}",
            "period": "2026-01",
            "input": {f"{PREFIX}input.monthly_income": given},
            "output": {f"{PREFIX}{name}": paid for name, paid in output.items()},
        }
        for given, output in cases
    ]
    issues = _analyse(
        source, yaml.safe_dump(module), companion, both_sides_of_edges=True
    )
    assert not _of(issues, BOUNDARY)
    return _of(issues, CHECK)


def test_one_missing_side_is_one_line():
    (issue,) = _two_outputs((500, {"grant": 0, "rebate": 0}))
    assert issue.endswith(
        "] The tests of `grant`, `rebate` have `monthly_income` = 500 and nothing "
        "above it."
    )


def test_only_a_case_of_the_same_output_closes_it():
    at_limit = (500, {"grant": 0, "rebate": 0})
    (issue,) = _two_outputs(at_limit, (501, {"rebate": 70}))
    assert _note("monthly_income", 500, "above") in issue
    assert not _two_outputs(at_limit, (501, {"rebate": 70}), (501, {"grant": 90}))


def test_an_input_that_nothing_compares_is_not_named():
    source, formula, *_ = MORE_THAN
    module = yaml.safe_load(_module(source, formula, "monthly_income", "Money"))
    module["inputs"].insert(0, {**module["inputs"][0], "name": "monthly_rent"})
    module["rules"].append(_rule("aid_and_rent", "grant + monthly_rent", source))
    cases = _cases("monthly_income", {500: 0})
    cases[0]["input"] = {f"{PREFIX}input.monthly_rent": 500, **cases[0]["input"]}
    cases[0]["output"][f"{PREFIX}aid_and_rent"] = 500
    issues = _analyse(source, yaml.safe_dump(module), cases, both_sides_of_edges=True)
    (issue,) = _of(issues, CHECK)
    # Both outputs rest on the comparison in `grant`.
    both = "aid_and_rent`, `grant"
    assert issue.endswith("] " + _note("monthly_income", 500, "above", output=both))


def test_a_limit_without_a_case_is_left_to_the_edge_check():
    issues = _issues(*MORE_THAN, {400: 0}, both_sides_of_edges=True)
    assert _of(issues, BOUNDARY)
    assert not _of(issues, CHECK)


@pytest.mark.parametrize("given", ["501", True, float("inf"), None, [501], "missing"])
def test_a_case_without_one_plain_number_makes_it_silent(given):
    # Nobody can say that such a case lies on neither side.
    cases = _income_cases(({"monthly_income": 500}, 0), ({"monthly_income": given}, 90))
    if given == "missing":
        cases[1]["input"] = {}
    assert not _of(_analyse(*_named(GRANT, cases), both_sides_of_edges=True), CHECK)


@pytest.mark.parametrize("huge", [10**350, -(10**350)])
def test_a_very_large_integer_is_read_exactly(huge):
    other = ("monthly_income", "assets")
    at_limit = {"monthly_income": 500, "assets": huge}
    cases = _income_cases((at_limit, 0))
    (issue,) = _of(
        _analyse(*_named(GRANT, cases, inputs=other), both_sides_of_edges=True), CHECK
    )
    assert _note("monthly_income", 500, "above") in issue
    cases += _income_cases(
        ({"monthly_income": huge, "assets": 0}, 90 if huge > 0 else 0)
    )
    notes = _of(
        _analyse(*_named(GRANT, cases, inputs=other), both_sides_of_edges=True), CHECK
    )
    assert bool(notes) is (huge < 0)


def _table_case(*rows):
    """The encoder's form for rows: one table, and a list of amounts."""

    return {
        "name": "a table",
        "period": "2026-01",
        "tables": {
            "Household": [
                {f"{PREFIX}input.monthly_income": given} for given, _paid in rows
            ]
        },
        "output": {f"{PREFIX}grant": [paid for _given, paid in rows]},
    }


@pytest.mark.parametrize(
    ("rows", "noted"),
    [
        (((501, 90),), False),
        (((400, 0),), True),
        # Two rows are not read as one case, so nothing is certain.
        (((400, 0), (501, 90)), False),
        (((400, 0), (450, 0)), False),
    ],
)
def test_a_row_of_a_table_is_a_case_too(rows, noted):
    cases = [*_income_cases(({"monthly_income": 500}, 0)), _table_case(*rows)]
    issues = _analyse(*_named(GRANT, cases), both_sides_of_edges=True)
    assert not _of(issues, BOUNDARY)
    assert bool(_of(issues, CHECK)) is noted


@pytest.mark.parametrize(
    ("formula", "rows", "note"),
    [
        # The rent has the number of the limit too, but its comparison decides nothing.
        (
            "if monthly_income > limit * 1 or monthly_rent < limit: amount else: 0",
            (((500, 500), 0), ((501, 500), 90)),
            None,
        ),
        (
            "if monthly_income > limit or monthly_rent < limit: amount else: 0",
            (((500, 500), 0), ((501, 500), 90)),
            None,
        ),
        (
            "if monthly_income > limit or monthly_rent < limit: amount else: 0",
            (((500, 500), 0),),
            "monthly_income",
        ),
        # Either input could be the one that the sentence means.
        (
            "if monthly_income > limit or monthly_rent > limit: amount else: 0",
            (((500, 500), 0),),
            None,
        ),
        (
            "if monthly_income > limit or monthly_rent > limit: amount else: 0",
            (((500, 300), 0), ((300, 500), 0)),
            None,
        ),
        # The first case leaves that open, so the second one alone settles nothing.
        (
            "if monthly_income > limit or monthly_rent > limit: amount else: 0",
            (((500, 500), 0), ((500, 300), 0)),
            None,
        ),
        # The second comparison has the same input and number, but decides nothing here.
        (
            "if monthly_income > limit or (monthly_income > 500 and monthly_rent > 900)"
            ": amount else: 0",
            (((500, 300), 0),),
            "monthly_income",
        ),
        # The same comparison stands there twice: neither decides alone.
        (
            "if monthly_income > limit or monthly_income > limit: amount else: 0",
            (((500, 300), 0),),
            None,
        ),
    ],
)
def test_the_note_names_the_input_and_side_that_the_case_tested(formula, rows, note):
    names = ("monthly_income", "monthly_rent")
    cases = _income_cases(
        *((dict(zip(names, given, strict=True)), paid) for given, paid in rows)
    )
    issues = _analyse(*_named(formula, cases, inputs=names), both_sides_of_edges=True)
    assert not _of(issues, BOUNDARY)
    found = _of(issues, CHECK)
    if note is None:
        assert not found
    else:
        (issue,) = found
        assert issue.endswith("] " + _note(note, 500, "above"))


def test_an_error_in_the_step_costs_only_the_note(monkeypatch):
    def fails(*_args, **_options):
        raise RuntimeError

    clean = _named(GRANT, _income_cases(({"monthly_income": 500}, 0)))
    before = _records(_analyse(*clean))
    assert len(_analyse(*clean, both_sides_of_edges=True)) == len(before) + 1
    for name in ("open_side", "Tested"):
        with monkeypatch.context() as patch:
            patch.setattr(sc, name, fails)
            assert _records(_analyse(*clean, both_sides_of_edges=True)) == before


def test_a_long_list_is_cut():
    # Imported here, so that the file can be collected without the module.
    from axiom_encode.harness import both_sides_of_an_edge as sides

    found = {
        sides.OpenSide(f"input_{number}", "500", True): ["grant"] for number in range(5)
    }
    text = sides.note_text(found, limit=2)
    assert text.count("nothing above it") == 2
    assert text.endswith(" 3 more.")


@pytest.mark.parametrize("new_output", [True, False])
def test_the_validator_looks_at_new_output_only(tmp_path, monkeypatch, new_output):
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


def test_the_check_is_advisory_and_for_people_only():
    assert load_checks()[CHECK].enforcement == "advisory"
    assert load_checks()[CHECK].people_only is True
    assert CHECK in advisory_check_ids()
