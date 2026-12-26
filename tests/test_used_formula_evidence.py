"""A clause whose evidence is needed for another clause (#2881).

The Act, the modules and the cases are made up, and the amounts worked out by hand.
"""

import itertools
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans

OWN = "nz/statute/act/public/1999/0042/section/ke-1"
MODULE = "nz:statutes/act/public/1999/0042/section/ke-1#"
IMPORT = "nz:statutes/act/public/1999/0042/section/ke-3#family_net_income"
USED = "the evidence that fits is assigned to other clauses"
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


def _missing(clauses, rules, *cases, quotes=None, earlier=None, label_sep="\n"):
    """The clauses that no case shows. A case has its facts and its results."""
    text, labels = "", []
    for number, clause in enumerate(clauses, 1):
        labels.append([len(text), len(text) + 1, "label"])
        text += f"{number}{label_sep}{clause}\n"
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
    if earlier:
        rule = module["rules"][-1]
        rule["versions"].insert(0, earlier)
        (atoms := rule["metadata"]["proof"]["atoms"]).extend(
            [atom | {"path": "versions[1].formula"} for atom in atoms]
        )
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
        " A formula of `credit` fits this clause, but a computation in a rule with `if` "
        "or `match` in any version (`credit`) counts for one such clause only, however "
        "many cases reach it at the same rates. A rule without `if` or `match` in any "
        "version counts in each case that shows the computation with a result other "
        "than zero. All evidence that fits is assigned "
        "to other clauses: `1 The kite credit"
    ) in finding
    assert (
        "If no case has this clause apply yet, add one, with the amount that you work out "
        "from the text, other than zero if the text of the law permits that, and check what "
        "the module gives there."
    ) in finding
    assert "each case of" not in finding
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
        "but each case of `credit` counts once among clauses settled by cases. "
        "All evidence that fits is assigned to other clauses: `1 The kite credit"
    ) in finding
    assert "in any version" not in finding
    # Zero weeks makes the result zero regardless of the imported income.
    zero = [_kites(26, credit=15000), _kites(0, credit=0)]
    assert _missing(KITES, {"credit": CREDIT}, *zero)
    cases = [_kites(26, credit=15000), _kites(13, credit=7500)]
    assert not _missing(KITES, {"credit": CREDIT}, *cases)


def test_another_case_can_count_without_meeting_the_equality_condition():
    clauses = (
        "The net income of a person is the receipts minus the expenses.",
        "If the receipts equal the expenses, the net income is the receipts minus the "
        "expenses.",
    )
    rules = {"net_income": "receipts - expenses"}
    cases = [
        ({"receipts": 900, "expenses": 200}, {"net_income": 700}),
        ({"receipts": 200, "expenses": 200}, {"net_income": 0}),
        ({"receipts": 800, "expenses": 200}, {"net_income": 600}),
    ]
    (finding,) = _missing(clauses, rules, *cases[:2])
    assert "2 If the receipts equal the expenses" in finding
    assert not _missing(clauses, rules, *cases)


def test_one_case_can_cover_a_range_and_an_ordinary_clause():
    clauses = (
        "If the income is more than $1,000, the benefit of a worker is the income "
        "minus the allowance.",
        "If the income is more than $1,000, the benefit of a pensioner is the income "
        "minus the allowance.",
        "The benefit of a student is the income minus the allowance.",
    )
    rules = {"benefit": "if income > 1000: income - allowance else: 0"}
    case = ({"income": 1200, "allowance": 200}, {"benefit": 1000})
    (finding,) = _missing(clauses, rules, case, label_sep=" ")
    assert "2 If the income is more than $1,000, the benefit of a pensioner" in finding
    assert (
        "each case of `benefit` counts once among clauses settled by cases" in finding
    )
    assert "assigned to other clauses: `1 If the income is more than $1,000" in finding


def test_asserted_zero_does_not_resolve_imported_income():
    # These assertions probe the source check alone. Zero weeks forces zero even
    # without the imported income, but 26 and 13 weeks leave the result unknown.
    rules = {"credit": CREDIT}
    first = _kites(26, credit=0)
    (finding,) = _missing(KITES, rules, first)
    assert finding.found == USED
    assert _missing(KITES, rules, first, _kites(0, credit=0))
    assert not _missing(KITES, rules, first, _kites(13, credit=0))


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
    assert "other clauses: `1 The family income for a year is the sum" in finding
    assert "`2 The income for a year" not in finding


def _clause(number):
    text = f"Clause {number} is one plus two. " * 5
    return sc.SourceStructureBranch((), "formula-clause", "", text, number, number + 1)


def test_the_words_name_at_most_three_clauses():
    needed_for = {("tax", f"leaf:{n}"): _clause(n) for n in reversed(range(5))}
    words = sc._used_evidence_feedback(needed_for)
    assert "other clauses: `Clause 0 is one plus two. Clause 0" in words
    assert "Clause 2 is" in words and "Clause 3 is" not in words
    assert ", 2 more. If no case" in words


def _subsidies():
    """The parent's case, the guardian's branch, and a foster parent whom both fit."""
    clauses = [
        f"The childcare subsidy for a {who} is the fee minus the contribution."
        for who in ("parent", "guardian", "foster parent")
    ]
    computation = "fee - contribution"
    rules = {
        "subsidy": computation,
        "grant": f"if is_guardian: {computation} else: 0",
    }
    given = {"is_guardian": "holds", "contribution": 100}
    # 900 - 100 = 800 in the branchless rule, 700 - 100 = 600 and 500 - 100 = 400.
    cases = [
        (given | {"is_guardian": "not_holds", "fee": 900}, {"subsidy": 800}),
        (given | {"fee": 700}, {"grant": 600}),
        (given | {"fee": 500}, {"grant": 400}),
    ]
    quotes = {"subsidy": clauses[::2], "grant": clauses[1:]}
    return _missing(clauses, rules, *cases, quotes=quotes)


def test_mixed_evidence_is_described_in_both_ways():
    (finding,) = _subsidies()
    assert finding.found == USED
    assert "`3 The childcare subsidy for a foster parent" in finding
    assert (
        " A formula of `grant`, `subsidy` fits this clause, but each case of `subsidy` "
        "counts once among clauses settled by cases, and a computation in a rule with `if` or "
        "`match` in any version (`grant`) counts for one such clause only, however many "
        "cases reach it at the same rates."
    ) in finding
    assert (
        "All evidence that fits is assigned to other clauses: `1 The childcare subsidy "
        "for a parent is the fee minus the contribution.`, `2 The childcare subsidy for "
        "a guardian is the fee minus the contribution.`. If no case"
    ) in finding


def test_a_version_without_branches_does_not_change_how_a_rule_counts():
    # The formula from April 2026 has no `if`, but the one before it has. Two cases of
    # the later version, 900 - 100 = 800 and 700 - 100 = 600, are one piece of evidence.
    clauses = [
        f"The childcare subsidy for a {who} is the fee minus the contribution."
        for who in ("parent", "guardian")
    ]
    cases = [
        ({"is_resident": "holds", "fee": fee, "contribution": 100}, {"subsidy": due})
        for fee, due in ((900, 800), (700, 600))
    ]
    plain = "fee - contribution"
    earlier = {
        "effective_from": "2024-04-01",
        "effective_to": "2026-03-31",
        "formula": f"if is_resident: {plain} else: 0",
    }
    (finding,) = _missing(clauses, {"subsidy": plain}, *cases, earlier=earlier)
    assert "in a rule with `if` or `match` in any version (`subsidy`) counts" in finding
    assert "A rule without `if` or `match` in any version counts in each" in finding
    assert "a branch of" not in finding
    assert not _missing(clauses, {"subsidy": plain}, *cases)


def test_no_case_is_asked_for_that_is_there():
    # Every branch has its case, the guardian's too, and the module is right.
    clauses = [
        f"The childcare subsidy for a {who} is the fee minus the contribution."
        for who in ("parent", "guardian")
    ]
    plain = "fee - contribution"
    rule = f"if is_parent: {plain} else: if is_guardian: {plain} else: 0"
    cases = [
        (
            {
                "is_parent": "holds" if who == "parent" else "not_holds",
                "is_guardian": "holds" if who == "guardian" else "not_holds",
                "fee": fee,
                "contribution": 100,
            },
            {"subsidy": due},
        )
        for who, fee, due in (
            ("parent", 900, 800),
            ("guardian", 700, 600),
            ("neither", 500, 0),
        )
    ]
    (finding,) = _missing(clauses, {"subsidy": rule}, *cases)
    assert "If no case has this clause apply yet, add one, with the amount" in finding
    assert "Add a case" not in finding


def test_a_result_that_the_law_rules_out_is_not_asked_for():
    # Where the receipts equal the expenses the net income is zero by law.
    clauses = (
        "The net income of a person is the receipts minus the expenses.",
        "If the receipts equal the expenses, the net income is the receipts minus the "
        "expenses.",
    )
    given = {"receipts": 900, "expenses": 200}
    (finding,) = _missing(
        clauses, {"net_income": "receipts - expenses"}, (given, {"net_income": 700})
    )
    assert "2 If the receipts equal the expenses" in finding
    assert "other than zero if the text of the law permits that, and check" in finding
    assert "other than zero," not in finding


SUPPLEMENTS = tuple(
    sc.SourceStructureBranch(
        ("1",),
        "formula-clause",
        "",
        f"The accommodation supplement for a {who} is the {cost} minus the contribution.",
        start,
        start + 90,
    )
    for start, (who, cost) in enumerate(
        (
            ("tenant", "rent"),
            ("boarder", "board"),
            ("homeowner", "mortgage interest"),
            ("licensee", "licence fee"),
        )
    )
)


def _supplements(cases, shows, monkeypatch, rules=("supplement",)):
    """The words for the clause that stays open. ``shows`` has its candidates."""
    monkeypatch.setattr(
        sc,
        "_formula_branch_test_witnesses",
        lambda clause, **_: {
            (name, f"case:{id(cases[place])}{more}")
            for name, place, more in shows[SUPPLEMENTS.index(clause)]
        },
    )
    used = {}
    missing = sc._unwitnessed_formula_branches(
        SUPPLEMENTS[: len(shows)],
        used_evidence=used,
        corpus_citation_path=OWN,
        principal_rules={name: {} for name in rules},
        principal_formula_clause_rules=dict.fromkeys(SUPPLEMENTS, set(rules)),
        asserted_by_rule=dict.fromkeys(rules, cases),
        extract_numeric_occurrences=None,
        numeric_value_is_grounded=None,
        formula_environment={},
        dependency_cache={},
        execution_cache={},
    )
    assert len(missing) == 1
    return sc._used_evidence_feedback(used[missing[0]])


def _copies(count):
    """The same cases in every order of their objects' ids."""
    for objects in itertools.permutations(sorted(({} for _ in range(count)), key=id)):
        for place, case in enumerate(objects):
            case["name"] = f"case {place}"
        yield list(objects)


@pytest.mark.parametrize("more", ["", "|version:0|site:7|node:a"])
def test_the_named_clauses_do_not_depend_on_the_ids_of_the_cases(monkeypatch, more):
    first, last = (
        [("supplement", place, more) for place in places] for places in ((0, 1), (1, 2))
    )
    words = {
        _supplements(cases, (first, first, last, last), monkeypatch)
        for cases in _copies(3)
    }
    # The tenant gets the first case, then moves to the second for the boarder. The
    # homeowner has the third one, and the second and the third fit the licensee.
    assert len(words) == 1
    assert (
        "clauses: `The accommodation supplement for a tenant is the rent minus the "
        "contribution.`, `The accommodation supplement for a homeowner"
    ) in words.pop()


def test_evidence_is_taken_in_the_order_of_the_file(monkeypatch):
    # The same four clauses, with a rule for each case. The rules stand in the file as
    # `c`, `b`, `a`. In the order of their names the boarder would hold that of `b`.
    first, last = ([(name, 0, "") for name in names] for names in ("cb", "ba"))
    words = _supplements([{}], (first, first, last, last), monkeypatch, ("c", "b", "a"))
    assert "for a tenant" in words and "for a homeowner" in words
    assert "for a boarder" not in words


def test_the_order_of_the_evidence_has_no_ties():
    # A case has two sites, and a rule two computations, besides its own place.
    cases = [{}, {}]
    first, second = (f"case:{id(case)}" for case in cases)
    evidence = [
        ("z", "leaf:x"),
        ("z", "leaf:y"),
        ("z", first),
        ("z", f"{first}|site:1"),
        ("z", f"{first}|site:2"),
        ("z", second),
        ("a", "leaf:x"),
        ("a", first),
    ]
    order = sc._evidence_order({"z": {}, "a": {}}, {"z": cases, "a": cases})
    assert sorted(evidence, key=order) == evidence
    assert sorted(reversed(evidence), key=order) == evidence


def test_the_named_clauses_stand_in_the_order_of_the_law():
    by_start = [(n, 100 - n, f"Clause {n}.") for n in range(8)]
    by_text = [(0, 100, f"Clause {n}.") for n in range(8)]
    for places in (by_start, by_text):
        words = sc._used_evidence_feedback(
            {
                ("tax", f"leaf:{n}"): sc.SourceStructureBranch(
                    (), "formula-clause", "", text, start, end
                )
                for n, (start, end, text) in reversed(list(enumerate(places)))
            }
        )
        assert "clauses: `Clause 0.`, `Clause 1.`, `Clause 2.`, 5 more." in words


def _same_place():
    """Clauses that start at one character, as a sentence and its first part do."""
    return {
        ("tax", f"leaf:{n}"): sc.SourceStructureBranch(
            (), "formula-clause", "", f"Clause {n}.", 0, 100 - n
        )
        for n in range(8)
    }


def words_of_this_process():
    """What the words are here. The test below asks other processes for the same."""
    return "\n".join([sc._used_evidence_feedback(_same_place()), *_subsidies()])


def test_the_words_are_the_same_in_every_process():
    words = words_of_this_process()
    assert "clauses: `Clause 7.`, `Clause 6.`, `Clause 5.`, 5 more." in words
    script = (
        "import sys, runpy; "
        "sys.stdout.write(runpy.run_path(sys.argv[1])['words_of_this_process']())"
    )
    search_path = os.pathsep.join(filter(None, sys.path))
    for seed in ("1", "2"):
        other = subprocess.run(
            [sys.executable, "-c", script, str(Path(__file__).resolve())],
            env={
                "PYTHONHASHSEED": seed,
                "PYTHONIOENCODING": "utf-8",
                "PYTHONPATH": search_path,
            },
            capture_output=True,
            encoding="utf-8",
            check=True,
        ).stdout
        assert other == words


def test_a_named_clause_is_cut_after_80_characters():
    for length, cut in ((80, False), (81, True)):
        text = "The levy is " + "x" * (length - 13) + "."
        assert len(text) == length
        clause = sc.SourceStructureBranch((), "formula-clause", "", text, 0, length)
        words = sc._used_evidence_feedback({("levy", "leaf:x"): clause})
        assert (f"`{text}`" in words) is not cut
        assert (" ... " in words) is cut
