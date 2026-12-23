"""Companion row witnesses use the same facts as their flat equivalents."""

from copy import deepcopy
from dataclasses import replace

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from tests.test_source_completeness_paired_list_outputs import (
    CITATION,
    EXTRACT,
    OUTPUT,
    REFERENCE,
    SOURCE,
    _generated_case_set,
    _pair,
    _paired_issues,
    _payload,
    _witnesses,
    extract_named_scalar_occurrences,
    numeric_value_is_grounded,
)


def _rows(*, case_input="empty"):
    cases = _pair()
    for case in cases:
        case["output"][REFERENCE + OUTPUT] = [case["output"][REFERENCE + OUTPUT]]
        if case_input == "absent":
            del case["input"]
        else:
            case["input"] = {}
    return cases


@pytest.mark.parametrize("case_input", ["empty", "absent", "mixed"])
def test_row_pair_credits_flat_equivalent_with_original_identity(case_input):
    cases = _rows(case_input=case_input)
    flat = _pair()
    if case_input == "mixed":
        cases[1] = deepcopy(flat[1])
    untouched = deepcopy(cases)
    expected = _witnesses(_payload()["rules"], flat)
    assert len(expected) == 2
    assert not _paired_issues(flat)
    assert not _paired_issues(cases)
    rules = {OUTPUT: _payload()["rules"][0]}
    views, originals = sc._sole_row_witness_views(rules, {OUTPUT: cases})
    witnesses = sc._toggled_formula_boolean_selectors(
        rules, asserted_by_rule=views, formula_environment={}
    )
    positions = {id(case): index for index, case in enumerate(cases)}
    restored = [sc._original_row_pair(witness, originals) for witness in witnesses]
    assert {
        replace(
            witness,
            case_pair_identity=tuple(
                sorted(positions[key] for key in witness.case_pair_identity)
            ),
        )
        for witness in restored
    } == expected
    assert cases == untouched


@pytest.mark.parametrize(
    "shape",
    [
        "zero_rows",
        "two_rows",
        "zero_items",
        "two_items",
        "second_table",
        "no_table",
        "non_mapping_row",
        "wrong_entity",
        "flat_conflict",
        "null_input",
        "scalar_only",
        "nested_output",
        "unknown_list_output",
        "non_singleton_sibling",
        "shadowing_row",
        "scalar_derived_sibling",
        "different_output_entity",
    ],
)
def test_outside_row_shape_keeps_base_pair_refusal(shape):
    cases = _rows()
    for case in cases:
        output = case["output"]
        value = output[REFERENCE + OUTPUT][0]
        match shape:
            case "zero_rows":
                case["tables"]["Payment"].clear()
            case "two_rows":
                case["tables"]["Payment"] *= 2
            case "zero_items":
                output[REFERENCE + OUTPUT] = []
            case "two_items":
                output[REFERENCE + OUTPUT] = [value, value]
            case "second_table":
                case["tables"]["Person"] = [{}]
            case "no_table":
                del case["tables"]
            case "non_mapping_row":
                case["tables"]["Payment"] = [None]
            case "wrong_entity":
                case["tables"]["Person"] = case["tables"].pop("Payment")
            case "flat_conflict":
                case["input"] = {
                    REFERENCE + "input.exemption_applies": case["name"] == "ordinary"
                }
            case "null_input":
                case["input"] = None
            case "scalar_only":
                output[REFERENCE + OUTPUT] = value
            case "nested_output":
                output[REFERENCE + OUTPUT] = [[value]]
            case "unknown_list_output":
                output[REFERENCE + "unbound"] = [value]
            case "non_singleton_sibling":
                output[REFERENCE + "secondary"] = [value, value]
            case "shadowing_row":
                case["tables"]["Payment"][0][REFERENCE + "input.secondary"] = False
            case "scalar_derived_sibling":
                output[REFERENCE + "secondary"] = True
            case "different_output_entity":
                output[REFERENCE + "secondary"] = [True]
    payload = _payload()
    payload["rules"].append(
        {**payload["rules"][0], "name": "secondary", "versions": [{"formula": "true"}]}
    )
    if shape == "different_output_entity":
        payload["rules"][1]["entity"] = "Person"
    untouched = deepcopy(cases)
    assert _paired_issues(cases, payload=payload)
    assert not _witnesses(payload["rules"], cases)
    assert not sc._sole_row_witness_views(
        {rule["name"]: rule for rule in payload["rules"]}, {OUTPUT: cases}
    )[1]
    assert cases == untouched


def test_repeated_nonempty_flat_input_keeps_legacy_pair_path():
    cases = _rows()
    for case in cases:
        case["input"] = deepcopy(case["tables"]["Payment"][0])
    assert len(_witnesses(_payload()["rules"], cases)) == 2
    assert not _paired_issues(cases)
    rules = {OUTPUT: _payload()["rules"][0]}
    views, originals = sc._sole_row_witness_views(rules, {OUTPUT: cases})
    assert not originals
    assert all(actual is original for actual, original in zip(views[OUTPUT], cases))


def test_scalar_parameter_can_accompany_listed_output():
    cases = _rows()
    payload = _payload()
    payload["rules"].append(
        {
            "name": "limit",
            "kind": "parameter",
            "entity": "Payment",
            "dtype": "Number",
            "versions": [{"formula": "10"}],
        }
    )
    for case in cases:
        case["output"][REFERENCE + "limit"] = 10
    assert not _paired_issues(cases, payload=payload)


def test_row_shape_requires_output_mapping():
    case = _rows()[0]
    del case["output"]
    rule = _payload()["rules"][0]
    assert sc._sole_row_witness_case(case, rule, {OUTPUT: rule}) is None


def test_scalar_only_case_without_principal_assertion_is_not_projected():
    case = _rows()[0]
    case["output"] = {REFERENCE + "limit": 10}
    rule = _payload()["rules"][0]
    assert sc._sole_row_witness_case(case, rule, {OUTPUT: rule}) is None


@pytest.mark.parametrize("family", ["numeric", "numeric_dependency"])
def test_numeric_pair_replay_matches_flat_with_all_assertions(family):
    rules, flat = _generated_case_set(
        family, [(9, 0, False, False), (11, 0, False, False)], True
    )
    cases = deepcopy(flat)
    for case in cases:
        case["input"] = {}
        case["output"] = {key: [value] for key, value in case["output"].items()}
    principal = {rule["name"]: rule for rule in rules}
    assertions = {name: cases for name in principal}
    views, originals = sc._sole_row_witness_views(principal, assertions)
    expected = _witnesses(rules, flat)
    assert expected
    assert not _witnesses(rules, cases)
    assert len(originals) == 2
    assert _witnesses(rules, views[rules[0]["name"]]) == expected


def test_row_pair_must_toggle_source_condition():
    payload = _payload()
    payload["inputs"][0]["name"] = "resident"
    payload["rules"][0]["versions"][0]["formula"] = "not resident"
    cases = _rows()
    for case in cases:
        row = case["tables"]["Payment"][0]
        row[REFERENCE + "input.resident"] = row.pop(
            REFERENCE + "input.exemption_applies"
        )
    # An irrelevant toggle supplies no coverage and leaves baseline feedback intact.
    expected = deepcopy(cases)
    for case in expected:
        del case["tables"]
    assert _paired_issues(expected, payload=payload)
    assert _paired_issues(cases, payload=payload) == _paired_issues(
        expected, payload=payload
    )


def _issues(payload, source, cases, *, citation=CITATION):
    return sc.analyze_complete_source_unit(
        yaml.safe_dump(payload),
        source,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=EXTRACT,
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues


def test_us_row_pair_credits_the_same_source_condition_as_flat_cases():
    citation = "us-zz/statute/example/7"
    payload = _payload()
    payload["module"]["source_verification"]["corpus_citation_path"] = citation
    payload["rules"][0]["source"] = citation + "(1)"

    def pair_findings(cases):
        return [
            issue
            for issue in _issues(payload, SOURCE, cases, citation=citation)
            if issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
        ]

    assert pair_findings(_rows()[:1])
    assert not pair_findings(_pair())
    assert not pair_findings(_rows())


@pytest.mark.parametrize(
    "counterfactual_first", [True, False], ids=["cf_then_p", "p_then_cf"]
)
def test_sole_row_pair_cannot_reuse_independently_discharged_branch_witness(
    counterfactual_first,
):
    citation = "nz/statute/act/public/2025/0101/section/17"
    reference = "nz:statutes/act/public/2025/0101/section/17#"
    counterfactual = (
        "The comparison rate is the rate that would be applicable if section 19(1) "
        "of the Act did not prohibit an award."
    )
    payment = "The payment is payable if an award is not prohibited."
    clauses = (
        (counterfactual, payment) if counterfactual_first else (payment, counterfactual)
    )
    first, second = clauses
    source = f"(1) {first}\n(2) {second}"
    payload = _payload()
    payload["module"]["source_verification"]["corpus_citation_path"] = citation
    payload["inputs"][0]["name"] = "award_prohibited"
    payload["rules"][0].update(
        source=citation,
        versions=[{"formula": "not award_prohibited"}],
        metadata={
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "exception",
                        "source": {"corpus_citation_path": citation, "excerpt": clause},
                    }
                    for clause in clauses
                ]
            }
        },
    )
    flat = _pair()
    for case, prohibited in zip(flat, (False, True), strict=True):
        case["input"] = {reference + "input.award_prohibited": prohibited}
        case["output"] = {reference + OUTPUT: case["output"][REFERENCE + OUTPUT]}
        del case["tables"]
    repeat = [
        {
            **case,
            "tables": {"Payment": [dict(case["input"])]},
            "output": {reference + OUTPUT: [case["output"][reference + OUTPUT]]},
        }
        for case in flat
    ]
    rows = [{**case, "input": {}} for case in repeat]

    # The first condition takes the shared pair before the NZ counterfactual
    # filter runs. The payment is already covered when it comes first.
    expected = (
        [("1 condition(s) unpaired", f"(2) {payment}")] if counterfactual_first else []
    )
    for shape, cases in (("flat", flat), ("repeat", repeat), ("row", rows)):
        findings = [
            (issue.found, issue.evidence)
            for issue in _issues(payload, source, cases, citation=citation)
            if issue.check == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
        ]
        assert findings == expected, shape


@pytest.mark.parametrize("matching_boundary", [True, False])
def test_row_boundary_credit_matches_flat_replay(matching_boundary):
    source = "(1) The payment is payable if income is at least $10."
    payload = _payload()
    payload["inputs"][0].update(name="income", dtype="Money", unit="USD")
    payload["rules"][0]["versions"][0]["formula"] = "if income >= 10: true else: false"
    facts = {REFERENCE + "input.income": 10 if matching_boundary else 11}
    flat = {**_pair()[0], "input": facts}
    del flat["tables"]
    row = {
        **flat,
        "input": {},
        "tables": {"Payment": [facts]},
        "output": {REFERENCE + OUTPUT: ["holds"]},
    }

    def boundaries(case):
        return [
            issue
            for issue in _issues(payload, source, [case])
            if issue.check == sc.CHECK_TESTS_BOUNDARY_UNEXERCISED.id
        ]

    assert bool(boundaries(flat)) is not matching_boundary
    assert boundaries(row) == boundaries(flat)


def test_first_boundary_credit_keeps_surviving_finding_key():
    source = (
        "(1) The income limit is at least $10.\n(2) The asset limit is at least $20."
    )
    payload = _payload()
    payload["inputs"][0].update(name="income", dtype="Money", unit="USD")
    payload["inputs"].append({**payload["inputs"][0], "name": "assets"})
    rule = payload["rules"][0]
    rule["versions"][0]["formula"] = "if income >= 10: true else: false"
    payload["rules"].append(
        {
            **rule,
            "name": "asset_limit_met",
            "source": CITATION + "(2)",
            "versions": [{"formula": "if assets >= 20: true else: false"}],
        }
    )
    case = _rows()[0]
    case["tables"]["Payment"][0] = {REFERENCE + "input.income": 10}

    def finding(test_case):
        return next(
            issue
            for issue in _issues(payload, source, [test_case])
            if issue.check == sc.CHECK_TESTS_BOUNDARY_UNEXERCISED.id
        )

    before = finding({**case, "tables": {}})
    after = finding(case)
    assert before.expected == "case at (1)=10"
    assert before.found == "no case at (1)=10, (2)=20"
    assert after.found == "no case at (2)=20"
    assert (after.subject, after.expected) == (before.subject, before.expected)


def test_row_false_assertion_credit_matches_flat_nonapplicability():
    source = "Subsection (f) shall not apply."
    rule = _payload()["rules"][0]
    rule["metadata"] = {
        "proof": {
            "atoms": [
                {
                    "path": "versions[0].formula",
                    "kind": "exception",
                    "source": {"corpus_citation_path": CITATION, "excerpt": source},
                }
            ]
        }
    }
    branch = sc.SourceStructureBranch(
        ("1",), "paragraph", "(1)", source, 0, len(source)
    )

    def witnesses(case, *, admit_row=False):
        rules = {OUTPUT: rule}
        views, originals = sc._sole_row_witness_views(rules, {OUTPUT: [case]})
        return sc._unconditional_nonapplicability_witnesses(
            branch,
            corpus_citation_path=CITATION,
            principal_rules=rules,
            principal_rule_paths={OUTPUT: {("1",)}},
            asserted_by_rule={OUTPUT: [case]},
            formula_environment={},
            row_views=(views, originals) if admit_row else None,
        )

    assert witnesses(_pair()[1]) == {(OUTPUT, 0)}
    row = _rows()[1]
    assert not witnesses(row)
    assert witnesses(row, admit_row=True) == {(OUTPUT, 0)}

    # Empty row facts already match empty flat facts. One original case can
    # supply only one resource, even when both paths see it.
    rule["versions"][0]["formula"] = "false"
    row["tables"]["Payment"][0].clear()
    assert witnesses(row) == witnesses(row, admit_row=True) == {(OUTPUT, 0)}


def test_row_allocation_can_reassign_a_witness_without_losing_covered_conditions():
    before = {"covered": {"original"}, "competing": {"original"}, "other": set()}
    after = {
        "covered": {"original", "row"},
        "competing": {"original"},
        "other": {"row"},
    }
    missing = sc._unmatched_evidence_obligations(before)
    assert set(missing) == {"competing", "other"}
    assert sc._unmatched_evidence_obligations(after, previously_missing=missing) == (
        "other",
    )


def test_independently_discharged_branches_compete_for_row_pairs():
    branches = tuple(
        sc.SourceStructureBranch((str(i),), "paragraph", str(i), text, i, i + 1)
        for i, text in enumerate(("covered", "competing", "independent", "transfer"))
    )
    covered, competing, independent, transfer = branches
    allocation = sc._RowExceptionAllocation(
        {},
        {},
        set(),
        candidates={
            covered: {(0, "original")},
            independent: {(0, "row")},
            competing: {(0, "original"), (0, "row")},
        },
        missing=(competing, independent),
    )
    assert sc._unmatched_evidence_obligations(allocation.candidates) == (competing,)
    assert allocation.unmatched((competing, transfer)) == (competing, transfer)


def test_row_exception_allocation_prefers_main_covered_branch():
    covered, competing, other = (
        sc.SourceStructureBranch((str(i),), "paragraph", str(i), text, i, i + 1)
        for i, text in enumerate(("covered", "competing", "other"))
    )
    allocation = sc._RowExceptionAllocation(
        {},
        {},
        set(),
        candidates={
            covered: {(0, "original"), (0, "row")},
            competing: {(0, "original")},
            other: {(0, "row")},
        },
        missing=(competing, other),
    )
    assert allocation.unmatched((competing, other)) == (other,)


def test_row_pair_only_covers_its_affected_principal_output(monkeypatch):
    branch = sc.SourceStructureBranch(("1",), "paragraph", "(1)", "if eligible", 0, 11)
    rule = _payload()["rules"][0]
    cases = _rows()
    rules = {OUTPUT: rule}
    views, originals = sc._sole_row_witness_views(rules, {OUTPUT: cases})
    witnesses = sc._toggled_formula_boolean_selectors(
        rules, asserted_by_rule=views, formula_environment={}
    )
    witness = next(witness for witness in witnesses if witness.active_value)
    allocation = sc._RowExceptionAllocation(views, originals, {witness})
    # An enclosing condition produces separate demands for two outputs. Give
    # the other output priority in the source order to expose cross-credit.
    monkeypatch.setattr(
        sc, "_bare_definition_condition_outputs", lambda *args, **kw: ("other", OUTPUT)
    )
    monkeypatch.setattr(
        sc,
        "_exception_witnesses_for_branch",
        lambda *args, toggled_exception_selectors, **kw: toggled_exception_selectors,
    )
    missing = sc._unwitnessed_exception_branches(
        (branch,),
        principal_rules=rules,
        principal_rule_paths={OUTPUT: {("1",)}},
        asserted_by_rule={OUTPUT: cases},
        toggled_exception_selectors=set(),
        extract_numeric_occurrences=EXTRACT,
        row_allocation=allocation,
    )
    assert allocation.unmatched(missing) == (
        replace(branch, required_principal_output="other"),
    )


def _nonapplicability_payload(**rule_excerpts):
    payload = _payload()
    template = payload["rules"][0]
    payload["rules"] = [
        {
            **template,
            "name": name,
            "source": CITATION,
            "metadata": {
                "proof": {
                    "atoms": [
                        {
                            "path": "versions[0].formula",
                            "kind": "exception",
                            "source": {
                                "corpus_citation_path": CITATION,
                                "excerpt": text,
                            },
                        }
                        for text in excerpts
                    ]
                }
            },
        }
        for name, excerpts in rule_excerpts.items()
    ]
    return payload


def _nonapplicability_case(rule_name, *, row=False):
    case = _rows()[1] if row else _pair()[1]
    case["output"][REFERENCE + rule_name] = case["output"].pop(REFERENCE + OUTPUT)
    if not row:
        del case["tables"]
    return case


def _nonapplicability_findings(payload, source, cases):
    return [
        issue
        for issue in _issues(payload, source, cases)
        if issue.check == sc.CHECK_TESTS_NONAPPLICABILITY_UNWITNESSED.id
    ]


def _missing_nonapplicability_excerpts(issue):
    return issue.split("missing: ", 1)[1].split("`")[1::2]


def test_nonapplicability_row_false_case_matches_flat_credit():
    condition = "Subsection (f) shall not apply."
    source = f"(1) {condition}"
    payload = _nonapplicability_payload(r_one=(condition,))
    row_case = _nonapplicability_case("r_one", row=True)
    flat_case = _nonapplicability_case("r_one")

    (without_row_facts,) = _nonapplicability_findings(
        payload, source, [{**row_case, "tables": {}}]
    )
    assert without_row_facts.subject.span == "0:35"
    assert not _nonapplicability_findings(payload, source, [flat_case])
    assert not _nonapplicability_findings(payload, source, [row_case])


def test_nonapplicability_row_pass_preserves_main_allocation():
    first, second, third = (f"Subsection ({label}) shall not apply." for label in "fgh")
    source = f"(1) {first}\n(2) {second}\n(3) {third}"
    payload = _nonapplicability_payload(r_one=(first, second), r_two=(first, third))
    flat_case = _nonapplicability_case("r_one")
    row_case = _nonapplicability_case("r_two", row=True)

    (before,) = _nonapplicability_findings(payload, source, [flat_case])
    (after,) = _nonapplicability_findings(payload, source, [flat_case, row_case])

    assert before.subject.span == "72:107"
    third_excerpt, second_excerpt = _missing_nonapplicability_excerpts(before)
    assert third_excerpt.endswith(third)
    assert second_excerpt.endswith(second)
    assert _missing_nonapplicability_excerpts(after) == [third_excerpt]
    assert after.fingerprint == before.fingerprint


def test_nonapplicability_row_credit_keeps_subject_of_surviving_finding():
    first, second = (f"Subsection ({label}) shall not apply." for label in "fg")
    source = f"(1) {first}\n(2) {second}"
    payload = _nonapplicability_payload(r_one=(first,), r_two=(second,))
    row_case = _nonapplicability_case("r_one", row=True)

    (before,) = _nonapplicability_findings(
        payload, source, [{**row_case, "tables": {}}]
    )
    (after,) = _nonapplicability_findings(payload, source, [row_case])

    assert before.subject.span == "0:35"
    first_excerpt, second_excerpt = _missing_nonapplicability_excerpts(before)
    assert first_excerpt.endswith(first)
    assert second_excerpt.endswith(second)
    assert _missing_nonapplicability_excerpts(after) == [second_excerpt]
    assert after.subject == before.subject
    assert after.fingerprint == before.fingerprint
