"""The sign of a comparison has to fit the words that the rule quotes.

All modules here are test-made. They are no law and no encoder output.
"""

from __future__ import annotations

import subprocess
from fractions import Fraction

import pytest
import yaml

from axiom_encode.checks import load_checks
from axiom_encode.harness import comparison_sign as cs
from axiom_encode.harness import validator_pipeline as vp

CHECK = "proof:operator-support/comparison-sign"
UNIT = "us/statute/7/2017/a"


def _rule(name, formula, *quotes, **fields):
    return {
        "name": name,
        "kind": "derived",
        "entity": "Household",
        "dtype": "Judgment",
        "period": "Month",
        "source": "synthetic",
        **fields,
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "condition",
                        "source": {"corpus_citation_path": UNIT, "excerpt": quote},
                    }
                    for quote in quotes
                ]
            }
        },
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
    }


def _amount(name, value, *quotes, dtype="Money", **fields):
    return _rule(name, value, *quotes, kind="parameter", dtype=dtype, **fields)


def _content(*rules, **module):
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "test-made",
                "source_verification": {"corpus_citation_path": UNIT},
                **module,
            },
            "rules": list(rules),
        },
        sort_keys=False,
    )


def _find(formula, *quotes, amounts=(), **fields):
    return cs.find_comparison_sign_issues(
        _content(*amounts, _rule("tested", formula, *quotes, **fields))
    )


# --------------------------------------------------------------------------
# The words
# --------------------------------------------------------------------------

LOWER_WORDS = [
    "more than $500",
    "not more than $500",
    "no more than $500",
    "above $500",
    "over $500",
    "not over $500",
    "exceeds $500",
    "does not exceed $500",
    "in excess of $500",
    "greater than $500",
    "up to $500",
    "$500 or less",
    "less than or equal to $500",
    "equal to or less than $500",
    "at or below $500",
    "more than five hundred ($500)",
]
UPPER_WORDS = [
    "at least $500",
    "not less than $500",
    "less than $500",
    "below $500",
    "under $500",
    "$500 or more",
    "$500 or greater",
    "$500 and over",
    "equal to or greater than $500",
    "greater than or equal to $500",
    "equals or exceeds $500",
    "at or above $500",
    "fewer than $500.00",
]


@pytest.mark.parametrize(
    ("words", "side"),
    [(w, cs.LOWER) for w in LOWER_WORDS[:-1]] + [(w, cs.UPPER) for w in UPPER_WORDS],
)
def test_the_words_put_the_number_on_a_side(words, side):
    (reading,) = cs.read_quote(f"Income is {words}.")
    assert (reading.value, reading.side) == (Fraction(500), side)
    assert reading.wording in words.lower()


@pytest.mark.parametrize(
    ("text", "value", "side"),
    [
        ("eighteen (18) years of age or older", 18, cs.UPPER),
        ("at least sixty percent (60%)", Fraction(3, 5), cs.UPPER),
        ("130 percent or less of the guideline", Fraction(13, 10), cs.LOWER),
        ("under £6,000.50 a week", Fraction("6000.50"), cs.UPPER),
        ("households with three or more members", 3, cs.UPPER),
    ],
)
def test_numbers_as_laws_print_them(text, value, side):
    (reading,) = cs.read_quote(text)
    assert (reading.value, reading.side) == (Fraction(value), side)


@pytest.mark.parametrize(
    "text",
    [
        "one or more other persons",
        "at least 5 additional members",
        "no more than or equal to $500",
        "at least $500 or less",
        "more than one-half",
        "more than 5 cents",
        "more than 2 million",
        "less than 30 to 60 days",
        "under section 5",
        "under 7 U.S.C. 2015",
        "over 3 fifths",
    ],
)
def test_words_that_are_no_firm_comparison(text):
    assert not {r.side for r in cs.read_quote(text)} & {cs.LOWER, cs.UPPER}


@pytest.mark.parametrize("text", ["within 30 days", "the limit is $500", "$1 to $500"])
def test_a_bare_number_has_no_side(text):
    assert cs.LOWER not in (sides := {r.side for r in cs.read_quote(text)})
    assert cs.UPPER not in sides


def test_18_or_over_60_is_not_18_or_over():
    under, over = cs.read_quote("a person under 18 or over 60")
    assert (under.wording, under.side) == ("under 18", cs.UPPER)
    assert (over.wording, over.side) == ("over 60", cs.LOWER)


# --------------------------------------------------------------------------
# A wrong sign
# --------------------------------------------------------------------------

SIGNS = {cs.LOWER: (">", "<="), cs.UPPER: (">=", "<")}
OTHER = {">": ">=", ">=": ">", "<": "<=", "<=": "<"}


@pytest.mark.parametrize(
    ("words", "side"),
    [(w, cs.LOWER) for w in LOWER_WORDS[:-1]] + [(w, cs.UPPER) for w in UPPER_WORDS],
)
def test_each_wording_with_its_right_and_its_wrong_signs(words, side):
    quote = f"A household whose income is {words} is treated in this way."
    for right in SIGNS[side]:
        assert not _find(f"income {right} 500", quote)
        (issue,) = _find(f"income {OTHER[right]} 500", quote)
        assert issue.check == CHECK
        assert issue.found == f"income {OTHER[right]} 500"
        assert issue.expected == f"income {right} 500"


def test_the_finding_names_quote_number_sign_and_right_sign():
    (issue,) = _find(
        "resident and income >= income_limit",
        "No aid is due if income is more than $500 a month.",
        amounts=[_amount("income_limit", "500", "more than $500")],
    )
    text = str(issue)
    assert text.startswith(f"[{CHECK}] Rule `tested` versions[0]")
    assert "`income >= income_limit`" in text
    assert '"more than $500"' in text
    assert "Write `income > income_limit`" in text
    assert "500 itself with the smaller amounts" in text


QUOTE = "Aid is paid only to a household with countable income of not more than $500."


@pytest.mark.parametrize(
    ("right", "wrong"),
    [
        ("countable_income <= 500", "countable_income < 500"),
        ("500 >= countable_income", "500 > countable_income"),
        ("not countable_income > 500", "not countable_income >= 500"),
        (
            "if countable_income > 500: 0 else: grant",
            "if countable_income >= 500: 0 else: grant",
        ),
        (
            "if resident: (if countable_income <= 500: grant else: 0) else: 0",
            "if resident: (if countable_income < 500: grant else: 0) else: 0",
        ),
        (
            "resident and (elderly or (disabled and countable_income <= 500))",
            "resident and (elderly or (disabled and countable_income < 500))",
        ),
        (
            "0 < countable_income <= 500",
            "0 < countable_income < 500",
        ),
        (
            "sum_where(member, grant, countable_income <= 500)",
            "sum_where(member, grant, countable_income < 500)",
        ),
        ("countable_income / 12 <= 500", "countable_income / 12 < 500"),
    ],
)
def test_the_sign_is_read_wherever_the_comparison_stands(right, wrong):
    assert not _find(right, QUOTE, dtype="Money")
    assert [issue.check for issue in _find(wrong, QUOTE, dtype="Money")] == [CHECK]


def test_a_percentage_of_an_amount():
    quote = "gross income at or below 130 percent of the poverty guideline"
    rate = _amount("gross_rate", "1.30", quote, dtype="Rate")
    assert not _find("gross_income <= gross_rate * guideline", quote, amounts=[rate])
    (issue,) = _find("gross_income < guideline * gross_rate", quote, amounts=[rate])
    assert issue.expected == "gross_income <= (guideline * gross_rate)"


def test_a_named_amount_with_a_value_for_each_year():
    rule = _amount("limit", "480", "less than $480")
    rule["versions"].append({"effective_from": "2027-01-01", "formula": "500"})
    quote = "earnings of less than $500 a month"
    assert not _find("earnings < limit", quote, amounts=[rule])
    assert _find("earnings <= limit", quote, amounts=[rule])


# --------------------------------------------------------------------------
# Silence
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("formula", "quotes"),
    [
        # Turned round: the sign fits, only the direction is the other one.
        ("income < 500", ["Aid ends if income is at least $500."]),
        ("income > 500", ["income of not more than $500"]),
        # Two wordings for one number.
        ("income >= 500", ["income over $500", "income of $500 or more"]),
        (
            "income >= 500",
            ["If income is less than $500, A. If income exceeds $500, B."],
        ),
        # Another quantity.
        ("rent >= 500", ["Aid ends if income exceeds $500."]),
        ("weekly_wages >= 30 * minimum_wage", ["wages for more than 30 hours a week"]),
        ("income >= 500", ["the ceiling, in any event not more than $500"]),
        # The number stands in the formula with two signs, or with `==`.
        ("income > 500 or rent >= 500", ["income of $500 or more"]),
        ("days_open > 10 or (days_open == 10 and closed)", ["open at least 10 days"]),
        # Used so far, before this month.
        ("months_used < 3", ["aid for not more than 3 months"]),
        ("gaps_used < 2", ["no more than two gaps are allowed"]),
        # An age or a time counted in whole years.
        ("member_age >= 65", ["a member over 65 years of age"]),
        ("record_age_years <= 3", ["kept for no less than three years"]),
        # The person itself is counted too.
        ("liable_persons > 1", ["liable with one or more other persons"]),
        # A table's last row.
        ("children >= 4", ["the amount for up to 4 children"]),
        # Nobody's result differs at the number.
        (
            "if income >= 500: (income - 500) * 0.3 else: 0",
            ["income in excess of $500"],
        ),
        ("if income >= cap: other_cap else: income", ["income of not more than $500"]),
        ("min(income, 500)", ["income of not more than $500"]),
        # No comparison with the number, or no number with a comparison.
        ("household_size >= 4", ["a household of more than 3 persons"]),
        ("income >= 500", ["The income limit is $500."]),
        ("income >= 500", []),
        # Other languages aren't read.
        ("einkommen >= 500", ["ein Einkommen von mehr als 500 Euro"]),
    ],
)
def test_no_finding_where_the_match_is_not_certain(formula, quotes):
    amounts = [_amount("cap", "500")] if "cap" in formula else []
    assert not _find(formula, *quotes, amounts=amounts, dtype="Money")


def test_the_quote_of_a_named_amount_is_only_used_against_a_finding():
    formula, quote = "income >= limit", "Aid ends if income exceeds $500."
    assert not _find(formula, amounts=[_amount("limit", "500", quote)])
    assert _find(formula, quote, amounts=[_amount("limit", "500", quote)])
    assert _find(formula, quote, amounts=[_amount("limit", "500", "$500")])
    other = _amount("limit", "500", "income of $500 or more")
    assert not _find(formula, quote, amounts=[other])
    count = _amount("limit", "500", dtype="Count")
    assert not _find(formula, quote, amounts=[count])


def test_only_a_quote_on_this_version_of_the_formula_counts():
    rule = _rule("tested", "income >= 500", "income of more than $500")
    rule["versions"].insert(
        0, {"effective_from": "2020-01-01", "formula": "income > 500"}
    )
    assert not cs.find_comparison_sign_issues(_content(rule))
    rule["metadata"]["proof"]["atoms"][0]["path"] = "versions[1].formula"
    (issue,) = cs.find_comparison_sign_issues(_content(rule))
    assert "versions[1]" in str(issue)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "a: [",
        "- 1",
        "format: other\n",
        _content(kind="composition"),
        "format: rulespec/v1\nrules: 3\n",
    ],
)
def test_content_without_rules_gives_nothing(content):
    assert cs.find_comparison_sign_issues(content) == []


def test_a_repeated_comparison_gives_one_finding():
    formula = "(resident and income >= 500) or (elderly and income >= 500)"
    assert len(_find(formula, "income of more than $500")) == 1


def test_a_composition_and_an_unreadable_formula_are_left_alone():
    rule = _rule("tested", "income >= 500", "income of more than $500")
    assert cs.find_comparison_sign_issues(_content(rule))
    assert not cs.find_comparison_sign_issues(_content(rule, kind="composition"))
    assert not _find("income >= 500 and (", "income of more than $500")


# --------------------------------------------------------------------------
# In the validator
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("sign", "refused"), [(">=", True), (">", False)])
def test_the_validator_refuses_a_wrong_sign(tmp_path, monkeypatch, sign, refused):
    source = "No aid is due if income is more than $500 a month."
    policy_repo = tmp_path / "rulespec-us" / "us"
    rules_file = policy_repo / "statutes/7/2017/a.yaml"
    rules_file.parent.mkdir(parents=True)
    rules_file.write_text(_content(_rule("no_aid", f"income {sign} 500", source)))
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=policy_repo,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        source_citation_path=UNIT,
        enable_oracles=False,
        enforce_repository_layout=False,
    )
    monkeypatch.setattr(vp, "_fetch_corpus_source_text", lambda _c: source)
    monkeypatch.setattr(vp, "_fetch_corpus_proof_evidence_text", lambda _c: source)
    monkeypatch.setattr(
        pipeline, "_source_texts_for_rulespec_content", lambda _c: {UNIT: source}
    )
    monkeypatch.setattr(
        pipeline,
        "_compile_rulespec_to_artifact",
        lambda _p, _o: (
            subprocess.CompletedProcess(["test-engine"], 0, "", ""),
            {"program": {"parameters": [], "derived": [], "relations": []}},
        ),
    )
    result = pipeline._normalize_validation_staging_result(
        pipeline._run_rulespec_ci(rules_file)
    )
    checks = [getattr(issue, "check", None) for issue in result.issues]
    assert checks.count(CHECK) == refused


def test_the_check_is_declared_and_blocks():
    check = load_checks()[CHECK]
    assert check.enforcement == "blocking"
    assert check.gate == "ci"
