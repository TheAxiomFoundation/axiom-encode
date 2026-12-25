"""A clause whose evidence is needed for another clause (#2881).

The Act, the modules and the cases are made up, and the amounts worked out by hand.
"""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans

OWN = "nz/statute/act/public/1999/0042/section/ke-1"
MODULE = "nz:statutes/act/public/1999/0042/section/ke-1#"
IMPORT = "nz:statutes/act/public/1999/0042/section/ke-3#family_net_income"
FORMULA = (
    "The kite credit for a year is calculated using the formula—\n"
    "(prescribed amount − net income) × weekly periods ÷ 52."
)
# The other section works out the net income, so this list has no computation. The check
# reads one, and it asks for the $36,000.
ITEMS = (
    "In the formula,—\na\nprescribed amount is $36,000:\nb\nnet income is the net income, "
    "calculated using the formula in section KE 3, for a tax period, of—\ni\nthe person:"
    "\nii\nthe person and their partner:\nc\nweekly periods is the number of weeks."
)
TEXT = f"1\n{FORMULA}\n2\n{ITEMS}"
# The imported income is 6,000 and the weeks are 26: (36,000 − 6,000) × 26 ÷ 52 = 15,000.
RIGHT = "(prescribed_amount - family_net_income) * weekly_periods / weeks_in_year"
IF_FLYING = "if is_flying: {} else: 0"
USED = "the cases that reach it are needed for other clauses"


def _rule(name, formula, quotes, kind="derived", dtype="Money"):
    source = {"corpus_citation_path": OWN}
    atoms = [{"kind": "formula", "source": source | {"excerpt": q}} for q in quotes]
    if "family_net_income" in formula:
        link = {"target": IMPORT, "output": "family_net_income"}
        atoms.append(
            {"kind": "import", "import": link | {"hash": "sha256:" + "0" * 64}}
        )
    about = {"entity": "Person", "period": "Year"} if kind == "derived" else {}
    return {
        **{"name": name, "kind": kind, **about, "dtype": dtype},
        "metadata": {
            "proof": {"atoms": [{"path": "versions[0].formula", **a} for a in atoms]}
        },
        "versions": [{"effective_from": "2026-04-01", "formula": formula}],
    }


def _missing(rules, *cases):
    """The clauses that no case shows, for formulas and for cases with their results."""
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": OWN}},
        "imports": [IMPORT],
        "inputs": [
            {"name": "is_flying", "entity": "Person", "dtype": "Judgment"},
            {"name": "weekly_periods", "entity": "Person", "dtype": "Count"},
        ],
        "rules": [
            _rule("prescribed_amount", "36000", [ITEMS], "parameter"),
            _rule("weeks_in_year", "52", ["weekly periods ÷ 52"], "parameter", "Count"),
            *(
                _rule(name, formula, [FORMULA, ITEMS])
                for name, formula in rules.items()
            ),
        ],
    }
    year = {"period_kind": "tax_year", "start": "2026-04-01", "end": "2027-03-31"}
    label = [[0, 1, "label"], [len(FORMULA) + 3, len(FORMULA) + 4, "label"]]
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(module),
        TEXT,
        corpus_citation_path=OWN,
        test_cases=[
            {
                "period": year,
                "input": {
                    f"{MODULE}input.is_flying": "holds" if weeks else "not_holds",
                    f"{MODULE}input.weekly_periods": weeks,
                },
                "output": {MODULE + name: value for name, value in results.items()},
            }
            for weeks, results in cases
        ],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        publisher_spans=parse_publisher_spans(label, body=TEXT, citation_path=OWN),
    ).issues
    check = sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
    return [issue for issue in issues if getattr(issue, "check", None) == check]


def test_more_cases_of_one_branch_show_no_second_clause():
    rules = {"credit": IF_FLYING.format(RIGHT)}
    cases = [(26, {"credit": 15000}), (0, {"credit": 0}), (13, {"credit": 7500})]
    (finding,) = _missing(rules, *cases)
    assert finding.found == USED
    assert (
        "`credit` would show this clause, but a branch of a rule with `if` or `match` "
        "shows only one clause, however many cases reach it, and this one is needed for "
        f"characters 0:{len(FORMULA) + 2} (`1 The kite credit for a year is"
    ) in finding
    assert (
        "Put the computation in a rule of its own without `if` or `match`, let `credit` "
        "read it, and assert that rule in one case for each of these clauses."
    ) in finding
    # The right module that follows this advice passes.
    rules = {"full_credit": RIGHT, "credit": IF_FLYING.format("full_credit")}
    cases = [(w, {**r, "full_credit": r["credit"]} if w else r) for w, r in cases]
    assert not _missing(rules, *cases)


def test_one_more_case_of_a_rule_without_branches_shows_the_clause():
    (finding,) = _missing({"credit": RIGHT}, (26, {"credit": 15000}))
    assert finding.found == USED
    assert "but a case shows only one clause for each rule" in finding
    assert "Assert `credit` in one more case that reaches this clause." in finding
    cases = [(26, {"credit": 15000}), (13, {"credit": 7500})]
    assert not _missing({"credit": RIGHT}, *cases)


def test_a_clause_that_nothing_shows_keeps_its_words():
    # No rule reads the $36,000 of the list, so no evidence is used up.
    rules = {"credit": "family_net_income * weekly_periods / weeks_in_year"}
    findings = _missing(rules, (26, {"credit": 3000}))
    assert {finding.found for finding in findings} == {"no executed case reaches it"}
    assert not any("would show this clause" in finding for finding in findings)


def _clause(number):
    text = f"Clause {number} is one plus two. " * 5
    return sc.SourceStructureBranch(
        (), "formula-clause", str(number), text, number, number + 1
    )


@pytest.mark.parametrize(
    ("key", "advice"),
    [
        ("case:1", "Assert `tax` in one more case"),
        ("leaf:a + b", "Put the computation in a rule of its own"),
    ],
)
def test_the_advice_names_at_most_three_other_clauses(key, advice):
    lost, unrelated, missing_too, *others = map(_clause, range(8))
    shown_by = {clause: {("tax", key)} for clause in (*others[::-1], lost, missing_too)}
    shown_by |= {unrelated: {("fee", key)}}
    words = sc._used_evidence_feedback(lost, shown_by, [lost, missing_too])
    assert advice in words
    assert "characters 3:4 (`Clause 3 is one plus two. Clause 3" in words
    assert "characters 5:6" in words and ", 2 more. " in words
    assert not any(f"characters {n}:" in words for n in (0, 1, 2, 6, 7))
