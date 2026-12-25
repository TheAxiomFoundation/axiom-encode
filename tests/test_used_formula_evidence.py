"""A clause whose evidence is needed for another clause (#2881).

The Act, the modules and the cases are made up, and the amounts worked out by hand.
"""

import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans

OWN = "nz/statute/act/public/1999/0042/section/ke-1"
MODULE = "nz:statutes/act/public/1999/0042/section/ke-1#"
IMPORT = "nz:statutes/act/public/1999/0042/section/ke-3#family_net_income"
USED = "its evidence is needed for other clauses"
# The other section works out the net income, so the list has no computation. The check
# reads one, and it asks for the $36,000.
KITES = (
    "The kite credit for a year is calculated using the formula—\n"
    "(prescribed amount − net income) × weekly periods ÷ 52.",
    "In the formula,—\na\nprescribed amount is $36,000:\nb\nnet income is the net income, "
    "calculated using the formula in section KE 3, for a tax period, of—\ni\nthe person:"
    "\nii\nthe person and their partner:\nc\nweekly periods is the number of weeks.",
)
# The imported income is 6,000 and the weeks are 26: (36,000 − 6,000) × 26 ÷ 52 = 15,000.
CREDIT = "(prescribed_amount - family_net_income) * weekly_periods / weeks_in_year"
FLYING = "if is_flying: {} else: 0"
GRANTS = tuple(
    f"The housing grant of {who} for a year is the {cost} minus the deductible."
    for who, cost in (
        ("a tenant", "rent"),
        ("an owner", "interest"),
        ("a lodger", "board"),
    )
)
GRANT = (
    "if is_tenant: rent - deductible else: if is_owner: interest - deductible "
    "else: board {} deductible"
)


def _rule(name, formula, quotes, kind="derived", dtype="Money"):
    source = {"corpus_citation_path": OWN}
    atoms = [{"kind": "formula", "source": source | {"excerpt": q}} for q in quotes]
    if "family_net_income" in formula:
        link = {"target": IMPORT, "output": "family_net_income"}
        atoms.append(
            {"kind": "import", "import": link | {"hash": "sha256:" + "0" * 64}}
        )
    about = {"entity": "Person", "period": "Year"} if kind == "derived" else {}
    proof = {"atoms": [{"path": "versions[0].formula", **atom} for atom in atoms]}
    return {
        **{"name": name, "kind": kind, **about, "dtype": dtype},
        "metadata": {"proof": proof},
        "versions": [{"effective_from": "2026-04-01", "formula": formula}],
    }


def _missing(clauses, rules, *cases, quotes=None):
    """The clauses that no case shows. A case has its facts and its results."""
    text, labels = "", []
    for number, clause in enumerate(clauses, 1):
        labels.append([len(text), len(text) + 1, "label"])
        text += f"{number}\n{clause}\n"
    text = text.rstrip("\n")
    constants = [
        _rule("prescribed_amount", "36000", clauses[1:], "parameter"),
        _rule("weeks_in_year", "52", ["weekly periods ÷ 52"], "parameter", "Count"),
    ]
    facts = {name: value for given, _ in cases for name, value in given.items()}
    module = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": OWN}},
        "imports": [IMPORT] if clauses is KITES else [],
        "inputs": [
            {
                **{"name": name, "entity": "Person"},
                "dtype": "Judgment" if name.startswith("is_") else "Money",
            }
            for name in facts
        ],
        "rules": [
            *(constants if clauses is KITES else ()),
            *(
                _rule(name, formula, (quotes or {}).get(name, clauses))
                for name, formula in rules.items()
            ),
        ],
    }
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(module),
        text,
        corpus_citation_path=OWN,
        test_cases=[
            {
                "period": {
                    **{"period_kind": "tax_year", "start": "2026-04-01"},
                    "end": "2027-03-31",
                },
                "input": {f"{MODULE}input.{name}": v for name, v in given.items()},
                "output": {MODULE + name: value for name, value in results.items()},
            }
            for given, results in cases
        ],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        publisher_spans=parse_publisher_spans(labels, body=text, citation_path=OWN),
    ).issues
    check = sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
    return [issue for issue in issues if getattr(issue, "check", None) == check]


def _kites(weeks, **results):
    flying = "holds" if weeks else "not_holds"
    return {"is_flying": flying, "weekly_periods": weeks}, results


def _home(kind, cost, result):
    kinds = ("tenant", "owner", "lodger")
    given = {f"is_{k}": "holds" if k == kind else "not_holds" for k in kinds}
    costs = dict.fromkeys(("rent", "interest", "board"), 0)
    costs[{"tenant": "rent", "owner": "interest", "lodger": "board"}[kind]] = cost
    return given | costs | {"deductible": 300}, {"grant": result}


def test_a_branch_counts_for_one_clause():
    # More cases of the same branch add no evidence.
    cases = [_kites(26, credit=15000), _kites(0, credit=0), _kites(13, credit=7500)]
    (finding,) = _missing(KITES, {"credit": FLYING.format(CREDIT)}, *cases)
    assert finding.found == USED
    assert (
        " A formula of `credit` fits this clause, but a branch counts for one clause "
        "only, however many cases reach it, while a rule without `if` or `match` counts "
        "in each case with a result other than zero. Each branch that fits is needed for "
        "another clause: `1 The kite credit"
    ) in finding
    assert (
        "Add a case in which this clause applies, with the amount that you work out from "
        "the text, other than zero, and check what the module gives there."
    ) in finding
    # The same amounts from a rule without `if`, which the rule with the condition reads.
    rules = {"full_credit": CREDIT, "credit": FLYING.format("full_credit")}
    cases = [
        _kites(26, full_credit=15000, credit=15000),
        _kites(13, full_credit=7500, credit=7500),
        _kites(0, credit=0),
    ]
    assert not _missing(KITES, rules, *cases)


def test_a_rule_without_branches_gives_evidence_in_each_case():
    (finding,) = _missing(KITES, {"credit": CREDIT}, _kites(26, credit=15000))
    assert finding.found == USED
    assert (
        "but each case of a rule counts for one clause only. Each case that fits is "
        "needed for another clause: `1 The kite credit"
    ) in finding
    # A result of zero shows nothing.
    zero = [_kites(26, credit=15000), _kites(0, credit=0)]
    assert _missing(KITES, {"credit": CREDIT}, *zero)
    cases = [_kites(26, credit=15000), _kites(13, credit=7500)]
    assert not _missing(KITES, {"credit": CREDIT}, *cases)


def test_the_case_that_is_asked_for_shows_an_untested_branch():
    # A tenant pays 5,000 − 300 = 4,700 and an owner 7,000 − 300 = 6,700. No case has a
    # lodger, whose branch is wrong: 2,000 + 300 = 2,300 instead of 1,700.
    homes = [_home("tenant", 5000, 4700), _home("owner", 7000, 6700)]
    (finding,) = _missing(GRANTS, {"grant": GRANT.format("+")}, *homes)
    assert finding.found == USED
    assert "and `2 The housing grant of an owner" in finding.replace("`, `", "` and `")
    lodger = _home("lodger", 2000, 1700)
    assert _missing(GRANTS, {"grant": GRANT.format("+")}, *homes, lodger)
    assert not _missing(GRANTS, {"grant": GRANT.format("-")}, *homes, lodger)


def test_a_clause_that_nothing_fits_keeps_its_words():
    # No rule reads the $36,000 of the list, so no evidence is used up.
    rules = {"credit": "family_net_income * weekly_periods / weeks_in_year"}
    findings = _missing(KITES, rules, _kites(26, credit=3000))
    assert {finding.found for finding in findings} == {"no executed case reaches it"}
    assert not any(" fits this clause" in finding for finding in findings)


def test_only_the_clauses_that_hold_the_evidence_are_named():
    clauses = (
        "The family income for a year is the sum of the income and the bonus.",
        "The income for a year is calculated by adding the interest to the wages.",
        "The family income is calculated without reference to section KB 1.",
    )
    rules = {
        "income": "if is_resident: wages + interest else: 0",
        "family_income": "if is_resident: income + bonus else: 0",
    }
    given = {"is_resident": "holds", "wages": 1000, "interest": 200, "bonus": 500}
    (finding,) = _missing(
        clauses,
        rules,
        (given, {"income": 1200, "family_income": 1700}),
        quotes={"income": clauses[1:2]},
    )
    # `income` shows the second clause, so only the first one needs `family_income`.
    assert "another clause: `1 The family income for a year is the sum" in finding
    assert "`2 The income for a year" not in finding


def _clause(number):
    text = f"Clause {number} is one plus two. " * 5
    return sc.SourceStructureBranch((), "formula-clause", "", text, number, number + 1)


def test_the_words_name_at_most_three_clauses():
    needed_for = {("tax", f"leaf:{n}"): _clause(n) for n in reversed(range(5))}
    words = sc._used_evidence_feedback(needed_for)
    assert "another clause: `Clause 0 is one plus two. Clause 0" in words
    assert "Clause 2 is" in words and "Clause 3 is" not in words
    assert ", 2 more. Add a case" in words
