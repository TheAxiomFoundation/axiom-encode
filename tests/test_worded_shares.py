"""A share that a sentence states in words (#2861).

The sentences, the modules and the cases are made up, and the amounts worked out by hand.
"""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.worded_shares import _stated_shares, lacks_the_share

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
FACTS = {
    PROPORTION: {
        "member_credit": 300,
        "class_income": 40,
        "fund_income": 120,
        "given_share": 0.25,
        "terms_divide_classes": "not_holds",
    },
    PERCENTAGE: {"income": 1000},
    IN_WORDS: {"income": 1000},
}


def _rule(name, formula, quote="", dtype=None, kind="derived"):
    dtype = dtype or ("Judgment" if name.startswith("is_") else "Money")
    dtype = "Rate" if name.endswith("_rate") else dtype
    about = {"entity": "TaxUnit", "period": "Year"} if kind == "derived" else {}
    source = {"source": {"corpus_citation_path": ROW, "excerpt": quote}}
    link = {"target": IMPORT, "output": "imported_share", "hash": "sha256:" + "0" * 64}
    atoms = [{"kind": "formula", **source}] if quote else []
    if "imported_share" in formula:
        atoms.append({"kind": "import", "import": link})
    return {
        **{"name": name, "kind": kind, **about, "dtype": dtype, "source": ROW},
        "metadata": {
            "proof": {"atoms": [{"path": "versions[0].formula", **a} for a in atoms]}
        },
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    }


def _asked(text, rules):
    """The findings that no case shows a clause, for rules with formulas and results."""
    law = [_rule("credit_rate", "0.05", text, kind="parameter")]
    module = {
        "format": "rulespec/v1",
        "imports": [IMPORT] if "imported_share" in str(rules) else [],
        "inputs": [
            {"name": name, "dtype": "Judgment" if value == "not_holds" else "Money"}
            for name, value in FACTS[text].items()
        ],
        "rules": [
            *(law if text != PROPORTION else ()),
            *(_rule(name, formula, text) for name, (formula, _) in rules.items()),
        ],
    }
    case = {
        "period": "2025",
        "input": {f"{MODULE}#input.{name}": v for name, v in FACTS[text].items()},
        "output": {f"{MODULE}#{name}": result for name, (_, result) in rules.items()},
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
            {
                "is_divided": ("not terms_divide_classes", "holds"),
                "class_share": (f"if is_divided: {SHARE} else: 0", 100),
            },
            True,
        ),
        # The import may be the share, and no case can show that it is.
        (
            PROPORTION,
            {
                "is_divided": ("not terms_divide_classes", "holds"),
                "class_share": ("imported_share", 100),
            },
            True,
        ),
        # The whole credit, a sum, a difference, a limit, and yes or no.
        (PROPORTION, {"class_share": ("member_credit", 300)}, False),
        (PROPORTION, {"class_share": ("member_credit + class_income", 340)}, False),
        (PROPORTION, {"class_share": ("member_credit - class_income", 260)}, False),
        (PROPORTION, {"class_share": ("min(member_credit, class_income)", 40)}, False),
        (PROPORTION, {"is_divided": ("not terms_divide_classes", "holds")}, False),
        (
            PROPORTION,
            {
                "is_divided": ("not terms_divide_classes", "holds"),
                "class_share": ("if is_divided: member_credit else: 0", 300),
            },
            False,
        ),
        *(
            row
            for text in (PERCENTAGE, IN_WORDS)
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
    assert met or "The sentence states a share in words" in found[0]


def test_a_formula_without_the_rate_has_only_the_finding_it_had():
    (found,) = _asked(PERCENTAGE, {"credit": ("income", 1000)})
    assert "states a share" not in found


@pytest.mark.parametrize(
    ("clause", "proportion", "percentage"),
    [
        (PROPORTION, True, False),
        (
            "An amount which bears the same ratio to the tax as a does to b.",
            True,
            False,
        ),
        (
            "In the proportion which the months of residence bear to twelve.",
            True,
            False,
        ),
        (PERCENTAGE, False, True),
        (IN_WORDS, False, True),
        ("The credit is $2.50. It is 5.5 percent of the income.", False, True),
        ("The credit is one-tenth percent of the income.", False, True),
        ("The credit under this act is 5 percent of the income.", False, True),
        ("The fund pays if asked. The credit is 5 percent of it.", False, True),
        # Other senses of "bears".
        ("The bond bears interest at the rate of the fund.", False, False),
        ("The part of the tax that the member bears to a foreign state.", False, False),
        ("A person who bears to the member a relationship of kin.", False, False),
        ("The ratio is computed yearly; a member bears to him no kin.", False, False),
        # A condition, a limit, and a percentage without an operation.
        ("The fund pays if all hold shares in the same proportion.", False, False),
        ("The fund pays when 5 percent of the members ask.", False, False),
        ("If the fee is $2.50 the credit is 5 percent of it.", False, False),
        ("The credit is not more than 5 percent of the income.", False, False),
        ("The credit is limited to the same proportion of the tax.", False, False),
        ("The credit is 100.0 percent of the income.", False, False),
        ("The credit is one hundred percent of the income.", False, False),
        # The check reads an operation, so it asks for that one.
        ("The credit is 5% of the income.", False, False),
        ("The credit is the same proportion of the tax, plus the fee.", False, False),
    ],
)
def test_which_sentences_plainly_state_a_share(clause, proportion, percentage):
    assert _stated_shares(clause) == (proportion, percentage)


@pytest.mark.parametrize(
    ("clause", "rules", "lacks"),
    [
        (PROPORTION, {"share": "member_credit"}, True),
        ("The share is the credit.", {"share": "member_credit"}, False),
        (PROPORTION, {"_share": "member_credit"}, False),
        (PROPORTION, {"share": "if a > b: member_credit else: 0"}, True),
        # An import may be the share. Beside the printed rate it can't be.
        (PROPORTION, {"share": "imported_share"}, False),
        (PROPORTION, {"share": "if imported_share > 0: a else: b"}, True),
        (PERCENTAGE, {"credit": "imported_share + credit_rate"}, True),
        # A product, a quotient, a comparison, a table or another function may be it.
        (PROPORTION, {"share": "if a: b else: c * d"}, False),
        (PROPORTION, {"share": "if a / b > c: a else: b"}, False),
        (PROPORTION, {"is_it": "a > b"}, False),
        (PROPORTION, {"share": "shares[class]"}, False),
        (PROPORTION, {"share": "share_of(a, b)"}, False),
        (PROPORTION, {"share": ""}, False),
        (PROPORTION, {"share": "a +"}, False),
        # So may a rule that an amount reads, or that reads a yes or no.
        (PROPORTION, {"share": "a", "_other": "a / b"}, True),
        (PROPORTION, {"share": "_part", "_part": "a / b"}, False),
        (PROPORTION, {"is_it": "a", "_share": "if is_it: a / b else: 0"}, False),
        (
            PROPORTION,
            {"is_it": "a", "is_so": "is_it", "_s": "if is_so: a * b else: 0"},
            False,
        ),
        (PROPORTION, {"share": "a", "_total": "share * b"}, True),
        (
            PROPORTION,
            {
                "s": "if is_it: a else: b",
                "_is_it": "a",
                "_t": "if is_it: a * b else: 0",
            },
            True,
        ),
        # A rate can be for an amount in another module.
        (PERCENTAGE, {"credit_rate": "0.05"}, False),
        (PERCENTAGE, {"credit_rate": "0.05", "credit": "income + credit_rate"}, True),
    ],
)
def test_the_check_is_silent_where_a_rule_may_work_it_out(clause, rules, lacks):
    """A rule whose name begins with "_" doesn't quote the sentence."""
    assert lacks == lacks_the_share(
        clause,
        [name for name in rules if not name.startswith("_")],
        rules={name: _rule(name, formula) for name, formula in rules.items()},
        imported={"imported_share"},
    )


def test_a_rule_without_a_formula_says_nothing():
    rule = _rule("share", "a") | {"versions": ["a"]}
    assert not lacks_the_share(
        PROPORTION, ["share"], rules={"share": rule}, imported=()
    )
