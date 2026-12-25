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
SHARE = "member_credit * class_income / fund_income"
# Five percent of an income of 1,000 is 50.
PERCENTAGE = "The credit of a member is 5 percent of the income of the member."
IN_WORDS = PERCENTAGE.replace("5 percent", "five per cent")
AT_ONCE = "If the member asks, then 5 percent of the income is the credit."
# The check reads two clauses here, and the condition is in the first.
IF_ASKED = (
    "If the fund asks, it files a return; the units are computed in the same proportion "
    "as the income of each class bears to the income of the fund."
)
FLAT = "The credit of a member is computed as the income and a flat rate of $20."
FACTS = {
    PROPORTION: {
        "member_credit": 300,
        "class_income": 40,
        "fund_income": 120,
        "given_share": 0.25,
        "terms_divide_classes": "not_holds",
    },
    **dict.fromkeys((PERCENTAGE, IN_WORDS, AT_ONCE, FLAT), {"income": 1000}),
    IF_ASKED: {"class_income": 40, "terms_divide_classes": "not_holds"},
}
FACTS[f"{PROPORTION} {PERCENTAGE}"] = {**FACTS[PROPORTION], **FACTS[PERCENTAGE]}
DIVIDED = {"is_divided": ("not terms_divide_classes", "holds")}


def _dtype(name):
    if name.startswith(("is_", "other_is_")):
        return "Judgment"
    return "Rate" if name.endswith("_rate") else "Money"


def _rule(name, formula, quote="", kind="derived"):
    about = {"entity": "TaxUnit", "period": "Year"} if kind == "derived" else {}
    source = {"source": {"corpus_citation_path": ROW, "excerpt": quote}}
    link = {"target": IMPORT, "output": "imported_share", "hash": "sha256:" + "0" * 64}
    atoms = [{"kind": "formula", **source}] if quote else []
    if "imported_share" in formula:
        atoms.append({"kind": "import", "import": link})
    return {
        **{"name": name, "kind": kind, **about, "dtype": _dtype(name), "source": ROW},
        "metadata": {
            "proof": {"atoms": [{"path": "versions[0].formula", **a} for a in atoms]}
        },
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    }


def _asked(text, rules):
    """The findings that no case shows a clause.

    A rule has a formula, a result that the case asserts, and the words that it quotes.
    """
    rules = {name: (*rule, None, text)[:3] for name, rule in rules.items()}
    law = [
        _rule("credit_rate", "0.05", text, kind="parameter"),
        _rule("flat_rate", "20", text, kind="parameter"),
    ]
    module = {
        "format": "rulespec/v1",
        "imports": [IMPORT] if "imported_share" in str(rules) else [],
        "inputs": [
            {"name": name, "dtype": "Judgment" if value == "not_holds" else "Money"}
            for name, value in FACTS[text].items()
        ],
        "rules": [
            *(rule for rule in law if rule["name"] in str(rules)),
            *(_rule(name, rule[0], rule[2]) for name, rule in rules.items()),
        ],
    }
    case = {
        "period": "2025",
        "input": {f"{MODULE}#input.{name}": v for name, v in FACTS[text].items()},
        "output": {
            f"{MODULE}#{name}": result
            for name, (_, result, _) in rules.items()
            if result is not None
        },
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


@pytest.mark.parametrize(
    ("text", "rules", "met"),
    [
        (PROPORTION, {"class_share": (SHARE, 100)}, True),
        (PROPORTION, {"class_share": ("member_credit * given_share", 75)}, True),
        (
            PROPORTION,
            {
                "class_part": ("class_income / fund_income", 0.3333333333333333),
                "class_share": ("member_credit * class_part", 100),
            },
            True,
        ),
        (
            PROPORTION,
            {**DIVIDED, "class_share": (f"if is_divided: {SHARE} else: 0", 100)},
            True,
        ),
        # The import may be the share, and no case can show that it is.
        (PROPORTION, {**DIVIDED, "class_share": ("imported_share", 100)}, True),
        # The whole credit, a sum, a difference, a limit, and yes or no.
        (PROPORTION, {"class_share": ("member_credit", 300)}, False),
        (PROPORTION, {"class_share": ("member_credit + class_income", 340)}, False),
        (PROPORTION, {"class_share": ("member_credit - class_income", 260)}, False),
        (PROPORTION, {"class_share": ("min(member_credit, class_income)", 40)}, False),
        (PROPORTION, DIVIDED, False),
        (PROPORTION, {"is_divided": ("class_income > 0", "holds")}, False),
        (
            PROPORTION,
            {**DIVIDED, "class_share": ("(if is_divided: member_credit else: 0)", 300)},
            False,
        ),
        *(
            row
            for text in (PERCENTAGE, IN_WORDS, AT_ONCE)
            for row in (
                (text, {"credit": ("income * credit_rate", 50)}, True),
                # The rate is added, taken off, compared, or all there is.
                (text, {"credit": ("income + credit_rate", 1000.05)}, False),
                (text, {"credit": ("income - credit_rate", 999.95)}, False),
                (text, {"credit": ("max(income, credit_rate)", 1000)}, False),
                (text, {"credit": ("credit_rate", 0.05)}, False),
            )
        ),
    ],
)
def test_a_share_in_words_needs_a_rule_that_works_it_out(text, rules, met):
    found = _asked(text, rules)
    assert met == (not found)
    advice = "share in words" if text == PROPORTION else "but `credit` adds the rate"
    assert met or advice in found[0]


@pytest.mark.parametrize(
    "credit", [("income", 1000), ("income + credit_rate",), ("income * credit_rate",)]
)
def test_a_clause_that_no_case_shows_has_only_the_finding_it_had(credit):
    (found,) = _asked(PERCENTAGE, {"credit": credit})
    assert "states a percentage" not in found


def test_a_condition_before_the_clause_and_a_plain_number_state_no_share():
    assert not _asked(IF_ASKED, {"is_divided": ("not terms_divide_classes", "holds")})
    assert not _asked(FLAT, {"credit": ("income + flat_rate", 1020)})


@pytest.mark.parametrize(
    ("quote", "met"), [(PROPORTION, True), ("", True), (PERCENTAGE, False)]
)
def test_a_product_that_only_quotes_another_computation_is_not_the_share(quote, met):
    right = {
        "is_divided": (*DIVIDED["is_divided"], PROPORTION),
        "credit": ("income * credit_rate", 50, PERCENTAGE),
        "class_share": (SHARE, 100, quote),
    }
    found = _asked(f"{PROPORTION} {PERCENTAGE}", right)
    assert met == (not found)
    # The usual advice would name `credit`, which doesn't work out this share.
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
        ("a + b - 5", [{"a", "b", 5}]),
        ("max(0, -a)", [{"a", 0}]),
        ("ceil(a) + floor(b) + round(c)", [{"a", "b", "c"}]),
        ("if a > b: c else: d", [{"c"}, {"d"}]),
        ("(if a: b else: (if c: d else: e))", [{"b"}, {"d"}, {"e"}]),
        ("f + (if a: b else: (if c: d else: e))", [{"f", "b", "d", "e", 0}]),
        ("match a:\n  1 => b\n  2 => c", [{"b"}, {"c"}]),
        ("if a / b > c: d else: e", [{"d"}, {"e"}]),
        ("a > b", [set()]),
        ("a and not b", [set()]),
        *((formula, []) for formula in ("a * b", "a / b", "a[b]", "f(a)", "a.b")),
        *((formula, []) for formula in ("a / b > c", "a and b * c > d", "", "a +")),
        ("if a: b else: c * d", []),
        (" + ".join(["(if a: b else: c)"] * 40), [{"b", "c", 0}]),
    ],
)
def test_what_a_formula_adds(formula, results):
    assert sorted(map(sorted, map(lambda x: map(str, x), _added(formula)))) == sorted(
        sorted(str(float(part)) if isinstance(part, int) else part for part in parts)
        for parts in results
    )


def _why(clause, formulas, percentages=(0.05,)):
    """The reason, for rules that quote the clause. "_x" quotes none, "other_x" another."""
    constants = {
        **{"credit_rate": "0.05", "third_rate": "0.03", "no_rate": "0"},
        "five_cents": "0.05",
    }
    inputs = ("a", "b", "c", "income", "flat", "is_so", "given_rate")
    rules = {name: _rule(name, formula) for name, formula in formulas.items()}
    return why_no_share(
        clause,
        "",
        () if clause == PROPORTION else percentages,
        quoting=[name for name in rules if not name.startswith(("_", "other_"))],
        unbound=[name for name in rules if name.startswith("_")],
        rules=rules,
        declared={
            **{name: _rule(name, formula) for name, formula in constants.items()},
            **{name: {"dtype": _dtype(name)} for name in inputs},
            **rules,
        },
    )


@pytest.mark.parametrize(
    ("clause", "formulas", "refused"),
    [
        (PROPORTION, {"share": "a"}, True),
        ("The share is the credit.", {"share": "a"}, False),
        (PROPORTION, {"_share": "a"}, False),
        # A condition and a comparison work out no share. A product in either may test it.
        (PROPORTION, {"share": "if a / b > c: a else: b"}, True),
        (PROPORTION, {"is_it": "a > b"}, True),
        (PROPORTION, {"is_it": "a * b > c"}, False),
        (PROPORTION, {"share": "other_x + a", "other_x": "share"}, True),
        # A name that the module doesn't declare may be an imported share.
        (PROPORTION, {"share": "if is_so: a else: imported"}, False),
        (PROPORTION, {"share": "if imported > 0: a else: b"}, True),
        (PROPORTION, {"is_it": "imported"}, True),
        # A rule that these rules read, or that reads one, at any distance.
        (PROPORTION, {"share": "other_x", "other_x": "a / b"}, False),
        (
            PROPORTION,
            {"share": "other_x", "other_x": "other_y - b", "other_y": "a / b"},
            False,
        ),
        (PROPORTION, {"is_it": "is_so", "other_x": "if is_it: a / b else: 0"}, False),
        (
            PROPORTION,
            {"share": "a", "other_x": "share + b", "other_y": "other_x * c"},
            False,
        ),
        (
            PROPORTION,
            {"share": "if other_is_it: a else: b", "other_is_it": "a / b > c"},
            True,
        ),
        # A product that quotes no computation may be the share, but not one that quotes
        # another computation and has no link with these rules.
        (PROPORTION, {"share": "a", "_x": "a / b"}, False),
        (PROPORTION, {"share": "a", "other_x": "a / b"}, True),
        # A rate can be for an amount in another module.
        (PROPORTION, {"part_rate": "given_rate"}, False),
        (PROPORTION, {"part_rate": "given_rate", "other_x": "a + part_rate"}, True),
        (PERCENTAGE, {"total_rate": "credit_rate + third_rate"}, False),
        (PERCENTAGE, {"total_rate": "credit_rate", "_x": "income + total_rate"}, True),
        # A rate that is added to an amount is wrong whatever happens to the sum.
        (PERCENTAGE, {"credit": "income + credit_rate", "_x": "credit / b"}, True),
        (PERCENTAGE, {"credit": "a + (if is_so: credit_rate else: 0)"}, True),
        (PERCENTAGE, {"credit": "income + third_rate"}, False),
        (PERCENTAGE, {"credit": "income + five_cents"}, False),
        # A rate that is all there is, or beside an import, may still be multiplied.
        (PERCENTAGE, {"credit": "if is_so: credit_rate else: 0"}, True),
        (PERCENTAGE, {"credit": "if is_so: credit_rate else: 0", "_x": "a * b"}, False),
        (PERCENTAGE, {"credit": "imported + credit_rate"}, True),
        (PERCENTAGE, {"credit": "if credit_rate > a: income else: 0"}, False),
        (
            PERCENTAGE,
            {"credit": "if is_so: flat else: credit_rate", "_x": "credit * income"},
            False,
        ),
    ],
)
def test_the_check_is_silent_where_a_rule_may_work_it_out(clause, formulas, refused):
    assert refused is bool(_why(clause, formulas))


def test_no_percent_of_an_amount_may_be_a_plain_zero():
    formulas = {"credit": "if is_so: income else: no_rate"}
    assert not _why("The credit is 0 percent of the income.", formulas, (0.0,))


@pytest.mark.parametrize("versions", [None, "a", 5, [None], ["a"], [{}]])
def test_a_rule_without_a_formula_says_nothing(versions):
    share = _rule("share", "a") | {"versions": versions}
    rules = {"rules": {"share": share}, "declared": {"share": share}}
    assert not why_no_share(PROPORTION, "", (), quoting=["share"], unbound=(), **rules)
