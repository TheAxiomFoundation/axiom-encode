"""The sign of a comparison has to fit the words that the rule quotes, in one form.

All modules and sentences here are test-made. They are no law and no encoder output.
"""

from __future__ import annotations

import subprocess

import pytest
import yaml

from axiom_encode.checks import load_checks
from axiom_encode.harness import comparison_sign as cs
from axiom_encode.harness import validator_pipeline as vp

CHECK = "proof:operator-support/comparison-sign"
UNIT = "us/statute/7/2017/a"
INPUTS = {
    "monthly_income": "Money",
    "monthly_rent": "Money",
    "earnings": "Money",
    "pension": "Money",
    "income_paid_so_far": "Money",
    "points_above": "Money",
    "head_age": "Integer",
    "resident": "Boolean",
    "elderly": "Boolean",
    "disabled": "Boolean",
}


def _rule(name, formulas, *quotes, citation=UNIT, **fields):
    """A rule; ``formulas`` is one formula or a mapping from dates to formulas."""

    if isinstance(formulas, str):
        formulas = {"2026-01-01": formulas}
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
                        "path": f"versions[{version}].formula",
                        "kind": "condition",
                        "source": {"corpus_citation_path": citation, "excerpt": quote},
                    }
                    for version in range(len(formulas))
                    for quote in quotes
                ]
            }
        },
        "versions": [
            {"effective_from": start, "formula": formula}
            for start, formula in formulas.items()
        ],
    }


def _amount(name="income_limit", value="850", quote="$850", **fields):
    fields = {"kind": "parameter", "dtype": "Money", **fields}
    return _rule(name, value, quote, **fields)


def _content(*rules, **module):
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "test-made",
                "source_verification": {"corpus_citation_path": UNIT},
                **module,
            },
            "inputs": [
                {"name": name, "entity": "Household", "dtype": dtype, "period": "Month"}
                for name, dtype in INPUTS.items()
            ],
            "rules": list(rules),
        },
        sort_keys=False,
    )


def _find(formula, *quotes, page=None, rules=None, citation=UNIT, **fields):
    """Findings for one rule; the page prints the rule's quotes and nothing else."""

    rules = [_amount(citation=citation)] if rules is None else rules
    page = " ".join(quotes) if page is None else page
    return cs.find_comparison_sign_issues(
        _content(
            *rules, _rule("tested", formula, *quotes, citation=citation, **fields)
        ),
        source_texts={citation: page},
    )


# --------------------------------------------------------------------------
# The one form
# --------------------------------------------------------------------------

LOWER_WORDS = (
    "more than $850",
    "not more than $850",
    "no more than $850",
    "exceeds $850",
    "not exceeding $850",
    "$850 or less",
    "$850 or less a week",
    "more than $850.00 a month",
)
UPPER_WORDS = (
    "at least $850",
    "less than $850",
    "not less than $850",
    "no less than $850",
    "$850 or more",
    "$850 or more a month",
)
WORDS = [(words, cs.LOWER) for words in LOWER_WORDS] + [
    (words, cs.UPPER) for words in UPPER_WORDS
]
SIGNS = {cs.LOWER: (">", "<="), cs.UPPER: (">=", "<")}
OTHER = {">": ">=", ">=": ">", "<": "<=", "<=": "<"}


@pytest.mark.parametrize(("words", "side"), WORDS)
def test_each_wording_with_its_right_and_its_wrong_signs(words, side):
    quote = f"Aid depends on whether the income is {words}."
    for right in SIGNS[side]:
        assert not _find(f"monthly_income {right} income_limit", quote)
        wrong = OTHER[right]
        (issue,) = _find(f"monthly_income {wrong} income_limit", quote)
        assert issue.check == CHECK
        assert issue.found == f"monthly_income {wrong} income_limit"
        assert issue.expected == f"monthly_income {right} income_limit"


@pytest.mark.parametrize(
    ("citation", "quote"),
    [
        ("us-co/regulation/1/2", "The income exceeds $850."),
        ("uk/regulations/uksi/2012/1/2", "The income exceeds £850."),
        ("uk-leeds/manual/scheme/page-1", "The income exceeds £850."),
        ("nz/statute/2007/97/1", "The income exceeds $850."),
        ("ca/policy/cra/form-1", "The income exceeds $850."),
    ],
)
def test_the_sources_that_are_read(citation, quote):
    assert _find("monthly_income >= income_limit", quote, citation=citation)
    assert not _find("monthly_income > income_limit", quote, citation=citation)


def test_the_finding_names_words_amount_sign_and_place():
    """The excerpt comes from another page than the module's own."""

    other = "us/statute/7/2017/b"
    quote = "No aid is due if the income is more than $850 a month."
    (issue,) = _find(
        "resident and monthly_income >= income_limit", quote, citation=other
    )
    text = str(issue)
    assert text.startswith(f"[{CHECK}] Rule `tested` versions[0]")
    assert "compares `monthly_income >= income_limit`" in text
    assert '"more than $850"' in text
    assert "put $850 itself with the smaller amounts" in text
    assert "Write `monthly_income > income_limit`" in text
    assert "companion case with `monthly_income` at $850" in text
    assert issue.subject.citation == other
    assert issue.subject.rule == "tested"
    assert issue.subject.field == "versions[0].formula"
    assert issue.evidence == quote


def test_the_same_error_in_two_versions_gives_two_findings():
    wrong = "monthly_income >= income_limit"
    first, second = _find(
        {"2026-01-01": wrong, "2027-01-01": wrong}, "The income exceeds $850."
    )
    assert first.subject.field == "versions[0].formula"
    assert second.subject.field == "versions[1].formula"
    assert first.fingerprint != second.fingerprint


QUOTE = "Aid is due to a household with an income of not more than $850."
GRANT = _amount("grant", "90", "$90")
COUNTABLE = _rule(
    "countable_income", "earnings + pension", "The income is counted.", dtype="Money"
)


@pytest.mark.parametrize(
    ("right", "wrong", "dtype"),
    [
        ("income_limit >= monthly_income", "income_limit > monthly_income", "Judgment"),
        (
            "countable_income <= income_limit",
            "countable_income < income_limit",
            "Judgment",
        ),
        (
            "not monthly_income > income_limit",
            "not monthly_income >= income_limit",
            "Judgment",
        ),
        (
            "resident and (elderly or (disabled and monthly_income <= income_limit))",
            "resident and (elderly or (disabled and monthly_income < income_limit))",
            "Judgment",
        ),
        (
            "if monthly_income > income_limit: 0 else: grant",
            "if monthly_income >= income_limit: 0 else: grant",
            "Money",
        ),
        (
            "if resident and monthly_income <= income_limit: 90 else: 0",
            "if resident and monthly_income < income_limit: 90 else: 0",
            "Money",
        ),
    ],
)
def test_the_sign_is_read_wherever_the_comparison_stands(right, wrong, dtype):
    rules = [_amount(), GRANT, COUNTABLE]
    assert not _find(right, QUOTE, rules=rules, dtype=dtype)
    (issue,) = _find(wrong, QUOTE, rules=rules, dtype=dtype)
    assert issue.check == CHECK


# --------------------------------------------------------------------------
# Silence: right rules
# --------------------------------------------------------------------------

EXCEEDS = "The income exceeds $850."
THRESHOLDS = {"2026-01-01": "800", "2027-01-01": "850"}


def test_a_later_value_says_nothing_about_an_earlier_formula():
    limit = _amount(value=THRESHOLDS)
    signs = {
        "2026-01-01": "monthly_income >= income_limit",
        "2027-01-01": "monthly_income > income_limit",
    }
    assert not _find(signs, EXCEEDS, rules=[limit])
    # One formula for both years: the printed value holds for one of them only.
    assert not _find("monthly_income >= income_limit", EXCEEDS, rules=[limit])
    signs["2027-01-01"] = "monthly_income >= income_limit"
    (issue,) = _find(signs, EXCEEDS, rules=[limit])
    assert issue.subject.field == "versions[1].formula"


@pytest.mark.parametrize(
    ("formula", "quote"),
    [
        # A limit on another amount in the same sentence.
        (
            "monthly_income >= income_limit",
            "The minimum income is $850 for tenants paying more than $850 in rent.",
        ),
        (
            "monthly_income >= income_limit",
            "The income test applies to tenants with rent of more than $850.",
        ),
        # Paid so far: another payment is possible as long as the cap isn't reached.
        ("income_paid_so_far < income_limit", "The income is no more than $850."),
        (
            "income_paid_so_far < income_limit",
            "No more than $850 may be paid in total.",
        ),
        ("monthly_income < income_limit", "The income is no more than $850 in total."),
        # Whole years of age.
        ("head_age + 1 <= income_limit", "A person under 18."),
        ("head_age >= income_limit", "A person of more than $850 income aged 18."),
        # Dutch.
        (
            "monthly_income >= income_limit",
            "U betaalt belasting over €850 of meer aan inkomsten.",
        ),
        # The formula has arithmetic, a scale, an offset or the bare number.
        ("earnings + pension >= income_limit", EXCEEDS),
        ("monthly_income * 12 >= income_limit", EXCEEDS),
        ("monthly_income >= income_limit * 2", EXCEEDS),
        ("monthly_income + 1 >= income_limit", EXCEEDS),
        ("monthly_income >= 850", EXCEEDS),
        # The number stands in the formula twice.
        ("monthly_income >= income_limit and monthly_income != income_limit", EXCEEDS),
        ("monthly_income >= income_limit or monthly_rent > income_limit", EXCEEDS),
        # Something else hangs on the same amount, or comes from elsewhere.
        ("monthly_income >= income_limit and monthly_income > 0", EXCEEDS),
        ("monthly_income >= income_limit and imported_condition", EXCEEDS),
        ("imported_income >= income_limit", EXCEEDS),
    ],
)
def test_a_right_rule_in_another_form_is_left_alone(formula, quote):
    assert not _find(formula, quote)


@pytest.mark.parametrize(
    "formula",
    [
        # Nothing changes at exactly $850.
        "if monthly_income >= income_limit: monthly_income - income_limit else: 0",
        "if monthly_income >= income_limit: points_above else: 0",
        "if earnings + pension >= income_limit: earnings - income_limit + pension else: 0",
        "if monthly_income >= income_limit: income_limit else: monthly_income",
        "if monthly_income >= income_limit: income_limit else: 850",
        "if monthly_income >= income_limit: 0 else: 0",
        "max(monthly_income - income_limit, 0)",
        # Other forms of a choice.
        "if resident: (if monthly_income >= income_limit: 90 else: 0) else: 0",
    ],
)
def test_a_result_that_may_be_the_same_at_the_number_is_left_alone(formula):
    assert not _find(formula, EXCEEDS, dtype="Money")


@pytest.mark.parametrize(
    "quote",
    [
        # Words that are ambiguous or not on the list.
        "The income is over $850.",
        "The income is above $850.",
        "The income is in excess of $850.",
        "The income is greater than $850.",
        "The income is equal to or more than $850.",
        "The income is more than or equal to $850.",
        "The income is more than exactly $850.",
        # A second number, phrase, amount or year.
        "The income is more than $850 but less than $900.",
        "The income in 2026 is more than $850.",
        "The income of two persons is more than $850.",
        "The income is more than eight hundred fifty ($850) dollars.",
        "The income is more than $850 unless a waiver applies.",
        # The amount isn't the plain one.
        "The income is more than $850 thousand.",
        "The income is more than NZ$850.",
        "The income is more than 850 dollars.",
        "The income is more than 850 percent of the standard.",
        "The income is more than $850-900.",
        "The income is, more than some would think, $850.",
        # Only the start of a sentence: "equal to or" may stand before it.
        "or more than $850 of income",
        # No amount that the check knows, or a second one.
        "The allowance is more than $850.",
        "The income and the resources are more than $850.",
        # No comparison.
        "The income standard is $850.",
    ],
)
def test_words_in_another_form_are_left_alone(quote):
    reading = cs.read_excerpt(quote)
    assert reading is None or reading.amounts != {"income"}
    for sign in (">", ">=", "<", "<="):
        assert not _find(f"monthly_income {sign} income_limit", quote)


WRONG = "monthly_income >= income_limit"


def test_the_wrong_rule_of_the_next_tests_is_refused():
    assert _find(WRONG, EXCEEDS)


@pytest.mark.parametrize(
    "page",
    [
        None,
        "",
        "The income limit is $850. The income exceeds $850.",
        "An income of at least $850 is too high. The income exceeds $850.",
        "The income is equal to or exceeds $850.",
        "The income exceeds $850 or equals it, or exceeds $850 or equal.",
        "The table shows 850 households. The income exceeds $850.",
    ],
)
def test_the_page_must_print_the_number_only_like_that(page):
    content = _content(_amount(), _rule("tested", WRONG, EXCEEDS))
    assert not cs.find_comparison_sign_issues(content, source_texts={UNIT: page})
    assert not cs.find_comparison_sign_issues(content)


@pytest.mark.parametrize(
    "second",
    [
        "The income is $850.",
        "An income of $850 or more counts.",
        "An income equal to the standard counts.",
        "The income test runs each month in 2026.",
        "An income that reaches the standard counts.",
        "Amounts in excess of the standard count.",
    ],
)
def test_a_second_excerpt_can_only_silence(second):
    assert not _find(WRONG, EXCEEDS, second, page=EXCEEDS)


def test_a_second_excerpt_on_something_else_changes_nothing():
    assert _find(WRONG, EXCEEDS, "The household lives in the State.", page=EXCEEDS)
    assert _find(WRONG, EXCEEDS, "The resources exceed $900.", page=EXCEEDS)


@pytest.mark.parametrize(
    "rules",
    [
        # The named amount is quoted from another page, has no quote or isn't money.
        [_amount(citation="us/statute/7/2017/b")],
        [{**_amount(), "metadata": {}}],
        [_amount(dtype="Count")],
        # The value doesn't fit, or isn't a number.
        [_amount(value="900")],
        [_amount(value="base_amount + 1")],
        # Another rule holds the case at exactly $850.
        [_amount(), _rule("at_the_limit", "monthly_income == income_limit", "x")],
        [_amount(), _rule("above", "monthly_income > income_limit", "x")],
        # The same name twice.
        [_amount(), _amount()],
    ],
)
def test_the_named_amount_must_be_plain(rules):
    assert not _find(WRONG, EXCEEDS, rules=rules)


@pytest.mark.parametrize(
    "formula",
    ["earnings + 1", "ceil(earnings)", "earnings * 1.05", "higher_income + pension"],
)
def test_an_offset_in_the_compared_rule_counts_as_one(formula):
    """In whole dollars, ``earnings + 1 <= 850`` is the same as "less than $850"."""

    quote = "The income is less than $850."
    rules = [
        _amount(),
        _rule("counted_income", formula, "x", dtype="Money"),
        _rule("higher_income", "earnings + 1", "x", dtype="Money"),
    ]
    assert not _find("counted_income <= income_limit", quote, rules=rules)
    rules[1] = _rule("counted_income", "max(0, earnings)", "x", dtype="Money")
    assert _find("counted_income <= income_limit", quote, rules=rules)


@pytest.mark.parametrize(
    ("citation", "quote"),
    [
        ("be/statute/1/2", EXCEEDS),
        ("il/statute/1/2", EXCEEDS),
        ("ca/policy/cra/fr/form-1", EXCEEDS),
        ("ca/policy/revenu-quebec/form-1", EXCEEDS),
        ("uk/regulations/uksi/2012/1/2", EXCEEDS),
        ("us/statute/7/2017/a", "The income exceeds £850."),
    ],
)
def test_other_sources_are_not_read(citation, quote):
    assert not _find(WRONG, quote, citation=citation)


def test_only_a_quote_on_this_version_of_the_formula_counts():
    rule = _rule(
        "tested",
        {"2020-01-01": "resident", "2026-01-01": WRONG},
        EXCEEDS,
    )
    atoms = rule["metadata"]["proof"]["atoms"]
    pages = {UNIT: EXCEEDS}
    limit = _amount(value={"2020-01-01": "850"})
    (issue,) = cs.find_comparison_sign_issues(_content(limit, rule), source_texts=pages)
    assert issue.subject.field == "versions[1].formula"
    del atoms[1]
    assert not cs.find_comparison_sign_issues(_content(limit, rule), source_texts=pages)


@pytest.mark.parametrize(
    "content",
    [
        "",
        "a: [",
        "- 1",
        "format: other\n",
        "format: rulespec/v1\nrules: 3\n",
        "format: rulespec/v1\ninputs: 3\nrules:\n- name: x\n  versions: 3\n",
        _content(_amount(), _rule("tested", WRONG, EXCEEDS), kind="composition"),
        _content(_amount(), _rule("tested", f"{WRONG} and (", EXCEEDS)),
        _content(_amount(), _rule("tested", {"someday": WRONG}, EXCEEDS)),
    ],
)
def test_content_that_cannot_be_read_gives_nothing(content):
    pages = {UNIT: EXCEEDS}
    assert cs.find_comparison_sign_issues(content, source_texts=pages) == []


# --------------------------------------------------------------------------
# In the validator
# --------------------------------------------------------------------------


@pytest.mark.parametrize(("sign", "refused"), [(">=", True), (">", False)])
def test_the_validator_refuses_a_wrong_sign(tmp_path, monkeypatch, sign, refused):
    source = "No aid is due if the income is more than $850 a month."
    policy_repo = tmp_path / "rulespec-us" / "us"
    rules_file = policy_repo / "statutes/7/2017/a.yaml"
    rules_file.parent.mkdir(parents=True)
    rules_file.write_text(
        _content(
            _amount(), _rule("no_aid", f"monthly_income {sign} income_limit", source)
        )
    )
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
