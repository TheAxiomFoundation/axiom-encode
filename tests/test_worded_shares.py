"""A share that a sentence states in words (#2861).

The sentences, the modules and the cases are made up, and the amounts worked out by hand.
"""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.worded_shares import (
    _added,
    _states_a_proportion,
    why_no_share,
)

ROW = "us/statute/99/9999"
MODULE = "us:statutes/99/9999"
IMPORT = "us:statutes/99/9998#imported_share"
# The credit of the member is 300. The class has 40 of the 120 that the fund earned, so
# its share of the credit is 300 × 40 ÷ 120 = 100.
PROPORTION = (
    "The credit of a member shall be treated as consisting of the same proportion of each "
    "class of items entering into the computation of the income of the fund as the total "
    "of each class bears to the income of the fund."
)
# Five percent of an income of 1,000 is 50.
PERCENTAGE = "The credit of a member is 5 percent of the income of the member."
IN_WORDS = PERCENTAGE.replace("5 percent", "five per cent")
AT_ONCE = "If the member asks, then 5 percent of the income is the credit."
FLAT = "The credit of a member is computed as the income and a flat rate of $20."
# The check reads two clauses here, and the condition is in the first.
IF_ASKED = (
    "If the fund asks, it files a return; the units are computed in the same proportion "
    "as the income of each class bears to the income of the fund."
)
FACTS = {"credit": 300, "class_income": 40, "fund_income": 120, "income": 1000}
FACTS |= {"given_share": 0.25, "classes_are_equal": "not_holds"}
RATES = {"credit_rate": 0.05, "flat_rate": 20, "third_rate": 0.03, "no_rate": 0}


def _dtype(name):
    if name.startswith(("is_", "other_is_")) or name == "classes_are_equal":
        return "Judgment"
    return "Rate" if name.endswith("_rate") else "Money"


def _rule(name, formula, quote="", kind="derived"):
    about = {"entity": "TaxUnit", "period": "Year"} if kind == "derived" else {}
    source = {"source": {"corpus_citation_path": ROW, "excerpt": quote}}
    link = {"target": IMPORT, "output": "imported_share", "hash": "sha256:" + "0" * 64}
    atoms = [{"kind": "formula", **source}] if quote else []
    if formula == "imported_share":
        atoms.append({"kind": "import", "import": link})
    proof = {"atoms": [{"path": "versions[0].formula", **atom} for atom in atoms]}
    return {
        **{"name": name, "kind": kind, **about, "dtype": _dtype(name), "source": ROW},
        "metadata": {"proof": proof},
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    }


def _asked(text, rules, quotes=None):
    """The findings that no case shows a clause.

    Each rule is "name = formula -> the result that the case asserts, if it does".
    """
    parts = [rule.replace(" -> ", " = ").split(" = ") for rule in rules.split("; ")]
    module = {
        "format": "rulespec/v1",
        "imports": [IMPORT] if "imported" in rules else [],
        "inputs": [{"name": name, "dtype": _dtype(name)} for name in FACTS],
        "rules": [
            *(
                _rule(n, str(v), text, "parameter")
                for n, v in RATES.items()
                if n in rules
            ),
            *(_rule(n, f, (quotes or {}).get(n, text)) for n, f, *_ in parts),
        ],
    }
    case = {
        "period": "2025",
        "input": {f"{MODULE}#input.{name}": value for name, value in FACTS.items()},
        "output": {f"{MODULE}#{n}": yaml.safe_load(v[0]) for n, _, *v in parts if v},
    }
    issues = sc.analyze_complete_source_unit(
        yaml.safe_dump(module),
        text,
        corpus_citation_path=ROW,
        test_cases=[case],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    check = sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id
    return [issue for issue in issues if getattr(issue, "check", None) == check]


def _rows(table):
    """The lines "verdict  the rest" of a table, without its remarks."""
    lines = [line.strip() for line in table.splitlines()]
    return [line.split(None, 1) for line in lines if line and line[0] != "#"]


@pytest.mark.parametrize(
    ("verdict", "rules"),
    _rows("""
    right  share = credit * class_income / fund_income -> 100
    right  share = credit * given_share -> 75
    right  part = class_income / fund_income -> 0.3333333333333333; share = credit * part -> 100
    right  is_so = not classes_are_equal -> holds; share = if is_so: credit * given_share else: 0 -> 75
    # The import may be the share, and no case can show that it is.
    right  is_so = not classes_are_equal -> holds; share = imported_share -> 100
    # The whole credit, a sum, a difference, a limit, and yes or no.
    wrong  share = credit -> 300
    wrong  share = credit + class_income -> 340
    wrong  share = credit - class_income -> 260
    wrong  share = min(credit, class_income) -> 40
    wrong  is_so = not classes_are_equal -> holds
    wrong  is_so = class_income > 0 -> holds
    wrong  is_so = not classes_are_equal -> holds; share = (if is_so: credit else: 0) -> 300
    """),
)
def test_a_proportion_needs_a_product_or_a_quotient(verdict, rules):
    found = _asked(PROPORTION, rules)
    assert bool(found) == (verdict == "wrong")
    assert not found or "states a share in words" in found[0]


@pytest.mark.parametrize("text", [PERCENTAGE, IN_WORDS, AT_ONCE])
@pytest.mark.parametrize(
    ("verdict", "rules"),
    _rows("""
    right  paid = income * credit_rate -> 50
    wrong  paid = income + credit_rate -> 1000.05
    wrong  paid = income - credit_rate -> 999.95
    wrong  paid = max(income, credit_rate) -> 1000
    wrong  paid = credit_rate -> 0.05
    """),
)
def test_the_rate_of_a_percentage_is_no_amount(text, verdict, rules):
    found = _asked(text, rules)
    assert bool(found) == (verdict == "wrong")
    assert not found or "but `paid` adds the rate itself" in found[0]


@pytest.mark.parametrize("formula", ["income -> 1000", "income + credit_rate"])
def test_a_clause_that_no_case_shows_has_only_the_finding_it_had(formula):
    (found,) = _asked(PERCENTAGE, f"paid = {formula}")
    assert "states a percentage" not in found


def test_a_condition_before_the_clause_and_a_plain_number_state_no_share():
    assert not _asked(IF_ASKED, "is_so = not classes_are_equal -> holds")
    assert not _asked(FLAT, "paid = income + flat_rate -> 1020")


@pytest.mark.parametrize(("quote", "met"), [("", True), (PERCENTAGE, False)])
def test_a_product_that_only_quotes_another_computation_is_not_the_share(quote, met):
    found = _asked(
        f"{PROPORTION} {PERCENTAGE}",
        "is_so = not classes_are_equal -> holds; paid = income * credit_rate -> 50; "
        "share = credit * class_income / fund_income -> 100",
        {"is_so": PROPORTION, "paid": PERCENTAGE, "share": quote},
    )
    assert met == (not found)
    # The usual advice would name `paid`, which doesn't work out this share.
    assert met or "Asserted principal formula" not in found[0]


@pytest.mark.parametrize(
    ("before", "clause", "stated"),
    [
        ("", PROPORTION, True),
        ("", "The ratio that the wages bear to the income of 2.50.", True),
        ("", "In the proportions, which A and B bear to C.", True),
        ("", "It bears the same ratio to 2.5 percent as A bears to B.", True),
        ("The fund pays if asked. ", PROPORTION, True),
        ("If any tax is due,\n(a) ", PROPORTION, True),
        ("If the fund asks—\n(a) ", PROPORTION, False),
        ("If a tax under 26 U.S.C. 21 is due, ", PROPORTION, False),
        ("If the tax of Pub. L. 99 is due, ", PROPORTION, False),
        ("If a tax under sec. 21 is due, ", PROPORTION, False),
        *(
            (f"{words} ", "the ratio that A bears to B is the part.", False)
            for words in (
                *("Unless", "Whether", "When", "Whenever", "Where", "Wherever"),
                *("Until", "Once", "To the extent", "Provided that", "A fund who"),
                *("Funds whose", "A fund whom", "No fund has", "Not in"),
                *("Without", "Regardless of", "Irrespective of", "If the fund has"),
            )
        ),
        # No computation, or another sense of "bears".
        ("", "The units are held in the same proportion as before.", False),
        ("", "The ratio is computed yearly; a member bears to him no kin.", False),
        ("", "A proportion of the tax that the member bears to a state.", False),
        ("", "The ratio, as to a person who bears to it a relationship.", False),
        ("", "The part as large. The ratio is it. As A bears to B.", False),
        # The usual check reads a sum here, and asks for that one.
        ("", PROPORTION.replace("fund.", "fund, plus the fee."), False),
    ],
)
def test_which_sentences_state_a_proportion(before, clause, stated):
    assert _states_a_proportion(clause, before) is stated


@pytest.mark.parametrize(
    ("formula", "results"),
    [
        ("a + b - 5", ["5.0 a b"]),
        ("max(0, -a)", ["0.0 a"]),
        ("ceil(a) + floor(b) + round(c)", ["a b c"]),
        ("if a > b: c else: d", ["c", "d"]),
        ("(if a: b else: (if c: d else: e))", ["b", "d", "e"]),
        ("f + (if a: b else: (if c: d else: e))", ["0.0 b d e f"]),
        ("match a:\n  1 => b\n  2 => c", ["b", "c"]),
        ("if a / b > c: d else: e", ["d", "e"]),
        *((formula, [""]) for formula in ("a > b", "a and not b")),
        *((formula, []) for formula in ("a * b", "a / b", "a[b]", "f(a)", "a.b")),
        *((formula, []) for formula in ("a / b > c", "a and b * c > d", "", "a +")),
        ("if a: b else: c * d", []),
        (" + ".join(["(if a: b else: c)"] * 40), ["0.0 b c"]),
    ],
)
def test_what_a_formula_adds(formula, results):
    assert sorted(" ".join(sorted(map(str, x))) for x in _added(formula)) == results


def _why(clause, formulas, percentages=(0.05,)):
    """The reason, for "name: formula" rules that quote the clause.

    A rule "_x" quotes no computation, and a rule "other_x" quotes another one.
    """
    rules = {
        name: _rule(name, formula)
        for name, formula in (rule.split(": ", 1) for rule in formulas.split("; "))
    }
    return why_no_share(
        clause,
        "",
        () if clause == PROPORTION else percentages,
        quoting=[name for name in rules if not name.startswith(("_", "other_"))],
        unbound=[name for name in rules if name.startswith("_")],
        rules=rules,
        declared={
            **{name: _rule(name, str(value)) for name, value in RATES.items()},
            "five_cents": _rule("five_cents", "0.05"),
            "given_rate": {"dtype": "Rate", "versions": [{"value": 0.05}]},
            **{name: {"dtype": _dtype(name)} for name in ("a", "b", "c", "is_so")},
            **rules,
        },
    )


@pytest.mark.parametrize(
    ("verdict", "formulas"),
    _rows("""
    wrong  share: a
    # It isn't the check's business to ask for a rule that quotes the sentence.
    maybe  _share: a
    # A condition and a comparison work out no share. A product in a comparison may test it.
    wrong  share: if a / b > c: a else: b
    wrong  is_it: a > b
    maybe  is_it: a * b > c
    # A name that the module doesn't declare may be an imported share.
    maybe  share: if is_so: a else: imported
    wrong  share: if imported > 0: a else: b
    wrong  is_it: imported
    # Rules that the share reads, or that read it, at any distance.
    maybe  share: other_x; other_x: a / b
    maybe  share: other_x; other_x: other_y - b; other_y: a / b
    maybe  is_it: is_so; other_x: if is_it: a / b else: 0
    maybe  share: a; other_x: share + b; other_y: other_x * c
    wrong  share: if other_is_it: a else: b; other_is_it: a / b > c
    wrong  share: other_x + a; other_x: share
    # A product that quotes no computation may be the share. One that quotes another
    # computation, and has no link with these rules, is not.
    maybe  share: a; _x: a / b
    wrong  share: a; other_x: a / b
    # A rate can be for an amount in another module.
    maybe  part_rate: given_rate
    wrong  part_rate: given_rate; other_x: a + part_rate
    """),
)
def test_which_rules_may_work_out_a_proportion(verdict, formulas):
    assert bool(_why(PROPORTION, formulas)) == (verdict == "wrong")
    assert not _why("The share is the credit.", formulas, ())


@pytest.mark.parametrize(
    ("verdict", "formulas"),
    _rows("""
    maybe  all_rate: credit_rate + third_rate
    wrong  all_rate: credit_rate; _x: a + all_rate
    # The sum of an amount and a rate is wrong, whatever happens to it later.
    wrong  paid: a + credit_rate; _x: paid / b
    wrong  paid: a + (if is_so: credit_rate else: 0)
    wrong  paid: a + given_rate
    # The sentence prints neither 3 percent nor $0.05.
    maybe  paid: a + third_rate
    maybe  paid: a + five_cents
    # A rate that is all there is, or stands beside an import, may still be multiplied.
    wrong  paid: if is_so: credit_rate else: 0
    maybe  paid: if is_so: credit_rate else: 0; _x: a * b
    wrong  paid: imported + credit_rate
    maybe  paid: if credit_rate > a: b else: 0
    maybe  paid: if is_so: a else: credit_rate; _x: paid * b
    """),
)
def test_which_rules_may_work_out_a_percentage(verdict, formulas):
    assert bool(_why(PERCENTAGE, formulas)) == (verdict == "wrong")


def test_no_percent_of_an_amount_may_be_a_plain_zero():
    assert not _why(PERCENTAGE, "paid: if is_so: a else: no_rate", (0.0,))


@pytest.mark.parametrize("versions", [None, "a", 5, [None], ["a"], [{}]])
def test_a_rule_without_a_formula_says_nothing(versions):
    share = _rule("share", "a") | {"versions": versions}
    rules = {"rules": {"share": share}, "declared": {"share": share}}
    assert not why_no_share(PROPORTION, "", (), quoting=["share"], unbound=(), **rules)
