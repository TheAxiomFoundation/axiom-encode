"""A published dollar amount, a change by an amount and a rounding instruction."""

import functools
from unittest.mock import Mock

import pytest
import yaml

from axiom_encode.corpus_resolver import LocalCorpusRelease
from axiom_encode.harness.source_completeness import analyze_complete_source_unit
from axiom_encode.harness.validator_pipeline import (
    _StaticCiPipeline,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    find_unused_modifier_parameter_issues,
    numeric_value_is_grounded,
)

GUIDANCE = "us-ma/guidance/dta/policy-online/snap-cola/2025-10-01"
ALLOWANCES = (
    "Heating/Cooling SUA increase to $914\n\nNon-heating SUA increase to $556\n\n"
    "Phone SUA increase to $64\n\nBay State CAP SUA increase to $914"
)
DEDUCTION = (
    "The Homeless Shelter/Utility Deduction will increase to $198.99 "
    "(which BEACON will round to $199)."
)


# Companion rounding checks run only when there is a principal output.
PRINCIPAL = """\
format: rulespec/v1
module:
  summary: probe
rules:
- name: amount
  kind: derived
  entity: Household
  dtype: Money
  period: Month
  unit: USD
  versions:
  - effective_from: '2025-10-01'
    formula: '199'
"""


def _issues(source, citation=GUIDANCE, *, principal=False):
    return analyze_complete_source_unit(
        PRINCIPAL
        if principal
        else "format: rulespec/v1\nmodule:\n  summary: probe\nrules: []\n",
        source,
        corpus_citation_path=citation,
        test_cases=[{"period": "2025-10", "input": {}, "output": {"amount": 199}}],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    ).issues


def _modifiers(source, excerpt="", *, source_texts=None):
    rule = {
        "kind": "parameter",
        "name": "allowance",
        "source": source,
        "metadata": {"proof": {"atoms": [{"source": {"excerpt": excerpt}}]}},
    }
    return find_unused_modifier_parameter_issues(
        yaml.safe_dump({"format": "rulespec/v1", "rules": [rule]}),
        source_texts=source_texts,
    )


@pytest.mark.parametrize(
    "page",
    (
        "The allowance is $400. For elderly households, the allowance is increased to $500 instead.",
        "For households with children:\n\nthe allowance is increased to $500.",
        "For children:\n\nThe payment increases to $20.\n\nthe allowance is increased to $500.",
        "For children:\nThese limits apply.\nthe allowance is increased to $500.",
        "For children:\n\nThe payment increases\nto $20.\n\nthe allowance is increased to $500.",
        "the allowance is increased to $500 if eligible.",
        "the allowance is increased to $500.99.",
        "the allowance is increased to $400.",
        "",
    ),
)
def test_partial_or_missing_notice_is_a_modifier(page):
    quote = "the allowance is increased to $500"
    assert _modifiers("Adjustments", quote, source_texts={"page": page})
    assert _modifiers(quote, source_texts={"page": page})


@pytest.mark.parametrize("dtype", ["Judgment", "Boolean", "bool"])
def test_eligibility_cannot_use_only_the_old_limit(dtype):
    notice = "The maximum resource limit will increase from $2,750 to $3,000."
    rules = [
        {
            "kind": "parameter",
            "name": name,
            "source": notice,
            "versions": [{"formula": value}],
        }
        for name, value in (("old_limit", 2750), ("new_limit", 3000))
    ]
    version = {"formula": "resources <= old_limit"}
    rules.append(
        {"kind": "derived", "name": "eligible", "dtype": dtype, "versions": [version]}
    )
    issues = find_unused_modifier_parameter_issues(yaml.safe_dump({"rules": rules}))
    assert any("old amount $2750" in issue and "$3000" in issue for issue in issues)
    version["formula"] = "resources <= new_limit"
    assert not find_unused_modifier_parameter_issues(yaml.safe_dump({"rules": rules}))


def _notice_uses(notice, old, new, amount, condition, dtype):
    rules = [
        {
            "name": name,
            "kind": "parameter",
            "source": notice,
            "versions": [{"formula": value}],
        }
        for name, value in (("old", old), ("new", new))
    ]
    payload = {"rules": rules}
    if amount is None:
        payload["module"] = {
            "deferred_outputs": [{"source_values": ["us:guidance/notice#new"]}]
        }
    else:
        rules.append(
            {
                "name": "amount",
                "kind": "derived",
                "dtype": "Money",
                "versions": [{"formula": amount}],
            }
        )
    rules.append(
        {
            "name": "eligible",
            "kind": "derived",
            "dtype": dtype,
            "versions": [{"formula": condition}],
        }
    )
    return find_unused_modifier_parameter_issues(yaml.safe_dump(payload))


@pytest.mark.parametrize("dtype", ["Judgment", "Boolean", "bool"])
@pytest.mark.parametrize(
    "amount, condition", [("old", "new > 0"), ("new", "income <= old")]
)
@pytest.mark.parametrize(
    "notice, old, new",
    [
        ("The allowance will increase from $712 to $744.", 712, 744),
        ("The maximum resource limit will increase from $2,750 to $3,000.", 2750, 3000),
    ],
)
def test_rules_cannot_mask_a_superseded_amount(
    notice, old, new, amount, condition, dtype
):
    issues = _notice_uses(notice, old, new, amount, condition, dtype)
    assert len(issues) == 1
    assert f"old amount ${old}" in issues[0] and f"${new}" in issues[0]


@pytest.mark.parametrize("amount", [None, "64"])
def test_age_can_coincide_with_old_allowance(amount):
    notice = "The allowance will increase from $60 to $64."
    assert not _notice_uses(notice, 60, 64, amount, "age >= 60", "Judgment")


_NOTICE = "The allowance is increased to $500."
_DC_NOTICE = "The allowance is increased to $500 for the 48 States and D.C."


@pytest.mark.parametrize(
    ("prefix", "quote", "suffix"),
    [
        ("For elderly households:\n\nDetails follow.\n\n", _NOTICE, ""),
        ("For elderly households:\n\n1. ", _NOTICE, ""),
        ("In Washington, D.C. ", _NOTICE.lower(), ""),
        ("In the U.S. ", _NOTICE.lower(), ""),
        ("For refugees in the U.S. ", "SUA is increased to $686.", ""),
        ("For elderly households: 1. ", "The allowance will increase to $500.", ""),
        ("**For elderly households:**\n\n", _NOTICE, ""),
        ("__For elderly households:__\nDetails follow.\n", _NOTICE, ""),
        ("Provided the household is elderly,\n\n", _NOTICE, ""),
        ("", _NOTICE, " (elderly households only)"),
        ("", _NOTICE[:-1], " (elderly households only)"),
        ("", _NOTICE[:-1], " Only for elderly households."),
        ("", _DC_NOTICE, " (elderly households only)."),
        ("", _DC_NOTICE, " - elderly households only."),
        ("", _DC_NOTICE, " Only for elderly households."),
        (
            "",
            "The allowance is increased to $500 for the 48 states and D.C.",
            " for elderly households.",
        ),
        ("For elderly households, ", _NOTICE.lower(), ""),
        ("For elderly households, ", "Heating/Cooling SUA increases to $914.", ""),
    ],
)
def test_notice_cannot_drop_context(prefix, quote, suffix):
    pages = {"page": prefix + quote + suffix}
    assert _modifiers("Notice", quote, source_texts=pages)
    assert _modifiers(quote, source_texts=pages)


def test_ci_checks_notice_against_source_page(tmp_path, monkeypatch):
    quote = "the allowance is increased to $500."
    root = tmp_path / "rulespec-us" / "us-ma"
    root.mkdir(parents=True)
    rules_file = root / "notice.yaml"
    assert not rules_file.exists()
    rules_file.write_text(
        yaml.safe_dump(
            {
                "format": "rulespec/v1",
                "module": {"summary": "Notice"},
                "rules": [{"kind": "parameter", "name": "allowance", "source": quote}],
            }
        )
    )
    pipeline = _StaticCiPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path,
        local_corpus_release=Mock(spec=LocalCorpusRelease),
        enable_oracles=False,
        enforce_repository_layout=False,
    )
    pages = {GUIDANCE: "For elderly households, " + quote}
    monkeypatch.setattr(pipeline, "_source_texts_for_rulespec_content", lambda _: pages)
    result = pipeline._run_ci(rules_file)
    assert any("Source-stated modifier parameter" in issue for issue in result.issues)
    pages[GUIDANCE] = quote
    result = pipeline._run_ci(rules_file)
    assert not any(
        "Source-stated modifier parameter" in issue for issue in result.issues
    )


def test_shelter_group_before_verb():
    notice = (
        "The maximum shelter deduction for households without an elderly or "
        "disabled member increased from $744 to $769. (Attachment I)"
    )
    assert not _modifiers(notice)
    assert not _modifiers(notice.removesuffix(" (Attachment I)"))
    assert not _modifiers("Notice", notice, source_texts={"letter": notice})
    for original, replacement in (
        ("maximum shelter deduction", "maximum resource limit"),
        ("maximum shelter deduction", "shelter deduction"),
        ("without", "with"),
        ("increased from", "increased by"),
        ("$769.", "$769 per member."),
        ("Attachment I", "Attachment II"),
    ):
        assert _modifiers(notice.replace(original, replacement))


def test_california_shelter_deduction_supersedes_old_amount():
    notice = (
        "The maximum shelter deduction for households without an elderly or "
        "disabled member increased from $744 to $769. (Attachment I)"
    )
    issues = _notice_uses(notice, 744, 769, "744", "eligible_flag", "Judgment")
    assert any("old amount $744" in issue and "$769" in issue for issue in issues)
    assert not _notice_uses(notice, 744, 769, "769", "eligible_flag", "Judgment")


def test_quote_cannot_insert_a_paragraph_boundary():
    quote = "The allowance increases to $500\n\nThe payment decreases to $25."
    assert _modifiers(
        "Notice", quote, source_texts={"page": quote.replace("\n\n", " ")}
    )


def test_complete_source_sentences_can_be_quoted_together():
    quote = "The allowance increases to $500. The benefit decreases to $25."
    page = "Annual notice. " + quote + " Details follow."
    assert not _modifiers("Notice", quote, source_texts={"page": page})
    for condition in (" if approved", " per child", " instead of $10"):
        partial = quote[:-1] + condition + "."
        assert _modifiers("Notice", quote[:-1], source_texts={"page": partial})


@pytest.mark.parametrize("formula", ["previous", "712", "previous + 0"])
def test_derived_output_cannot_keep_only_the_old_amount(formula):
    notice = "The allowance will increase from $712 to $744."
    rules = [
        {
            "kind": "parameter",
            "name": name,
            "source": notice,
            "versions": [{"effective_from": date, "formula": value}],
        }
        for name, date, value in (
            ("previous", "2024-10-01", 712),
            ("current", "2025-10-01", 744),
        )
    ]

    def issues():
        return find_unused_modifier_parameter_issues(yaml.safe_dump({"rules": rules}))

    assert not issues()
    versions = [{"formula": formula}]
    rules.append(
        {"kind": "derived", "name": "amount", "dtype": "Money", "versions": versions}
    )
    assert issues()
    versions.append({"formula": "current"})
    assert not issues()


@pytest.mark.parametrize(
    "notice",
    (
        "The SUA amount will increase from $663 to $686 (Attachment I).",
        "The LUA amount will increase from $187 to $193 (Attachment I).",
        "The TUA amount will increase from $20 to $21.",
        "The LUA will increase to $193.",
        "The TUA will increase to $21 (Attachment 1).",
        "The minimum benefit allotment amount will increase from $24 to $25 (Attachment I).",
        "The maximum shelter deduction will increase from $744 to $769 "
        "for households without an elderly or disabled member (Attachment I).",
        "The maximum excess shelter deduction will increase to $769.",
        "The maximum resource limit will increase to $3,000.",
        "The Standard Utility Allowance (SUA) of $663.00 will increase to $686.00.",
    ),
)
def test_california_notice_and_conditional_neighbors(notice):
    assert not _modifiers(notice)
    assert not _modifiers("Notice", notice, source_texts={"letter": notice})
    amount = notice.split(" (Attachment")[0].split(" for households")[0].rstrip(".")
    for group in (
        "for households with children",
        "for elderly households",
        "for households where at least one person is 60",
    ):
        assert _modifiers(f"{amount} {group}.")


@pytest.mark.parametrize(
    "source",
    (
        *ALLOWANCES.split("\n\n"),
        ALLOWANCES,
        DEDUCTION,
        "The allowance increases to $950.",
        "The maximum allotment for a family of four in Hawaii will decrease to $1,655.",
        "The shelter cap value will increase to $769 for the 48 States and D.C.",
        "The benefit is increased to $1,250.",
        "The deduction will decrease to $198.99.",
        "The maximum allotment decreases to $1,655.",
        "The payment decreased to $35.",
        "The allowance will increase from $712 to $744.",
        "The allowance decreased from $744 to $712.",
        "The minimum benefit for the 48 States and D.C. will increase to $25.",
        "The minimum SNAP benefit level for eligible one- and two-person households "
        "will increase to $24.",
        "The maximum shelter deduction (for households without an elderly or "
        "disabled member) will increase from $712 to $744.",
    ),
)
def test_published_values_need_no_affected_output(source):
    assert not _modifiers("Annual adjustments", source)
    assert not _modifiers(source)


@pytest.mark.parametrize("verb", ("increase", "decrease"))
@pytest.mark.parametrize(
    "source",
    (
        "The allowance will {verb} by $15.",
        "The allowance will {verb} to $5,00.",
        "The allowance will {verb} to $50.00 + $5.",
        "If rent rises,\n\nthe allowance will {verb} to $550.",
        "The allowance is {verb}d by 3.5 percent.",
        "The allowance is {verb}d to 150 percent of the standard.",
        "The allowance shall be {verb}d to the next higher multiple of $5.",
        "The allowance will {verb} to $500 if the household moves.",
        "If heating costs change, the allowance {verb}s to $500.",
        "The allowance is {verb}d to $500 for households with children.",
        "For elderly households, {verb} the allowance to $500 instead of $400.",
        "The allowance will {verb} to $500 plus the excess shelter costs.",
        "The allowance will {verb} to $500 per additional member.",
        "An {verb} of $20 over the standard applies.",
        "The allowance will {verb} from $400 to $500 only if income falls.",
        "If approved, the allowance will {verb} from $400 to $500.",
        "The allowance will {verb} from $400 to $500 minus countable income.",
        "The allowance will {verb} from $400 to $500 in lieu of $450 for couples.",
    ),
)
def test_changes_still_need_an_affected_output(verb, source):
    assert _modifiers(source.format(verb=verb))


@pytest.mark.parametrize(
    "fragment",
    ("is increased to $2,050", "increased to $1", "will be increased to $1"),
)
def test_unlabelled_change_still_needs_an_output(fragment):
    assert _modifiers(fragment)
    assert _modifiers("Annual adjustments", fragment)


def test_a_published_amount_cannot_hide_a_different_modifier():
    assert _modifiers("The allowance increases to $914.", "Replace $914 with $950.")
    assert _modifiers("Substitute $950 for $914.", "The allowance increases to $914.")
    assert _modifiers("The allowance increases to $914. Increase it by $5 per child.")


@pytest.mark.parametrize(
    "source",
    (
        ALLOWANCES,
        DEDUCTION,
        "Heating/Cooling SUA will rise to $914.",
        "Heating/Cooling SUA will remain at $914.",
        "The Shelter/Utility Deduction will go from $190 to $199.",
    ),
)
def test_allowance_names_are_not_division(source):
    assert not any("formula-output" in i for i in _issues(source))
    assert any("formula-output" in i for i in _issues(source, "us/statute/7/2014"))


@pytest.mark.parametrize(
    "source",
    (
        "Heating/Cooling SUA will rise to $914 if income / 2 exceeds $500.",
        "Heating/Cooling SUA will rise to 150 percent of the standard.",
        "Heating/Cooling SUA will rise to $914 minus the rent.",
        "Heating/Cooling SUA will remain at 20 percent of the total.",
        "Heating/Cooling SUA will remain at $914 plus the supplement.",
        "Heating/Cooling SUA will go from $700 to 30 percent of the rent.",
        "Heating/Cooling SUA will go from $700 to $914 less the copayment.",
        "Heating/Cooling SUA will remain at $914 less half the premium.",
        "Heating/Cooling SUA will go from $700 to $914 plus the credit.",
        "The amount is reduced to the amount of the excess.",
        "The allowance is increased to 150 percent of the standard.",
        "The allowance is increased by 3.5 percent.",
        "The Income/Expenses ratio increases to $20.",
        "Heating/Cooling = $914.",
        "Heating/Cooling SUA increase to $914 plus income / 2.",
        "Shelter/Utility is the ratio of two costs, now $199.",
        "Shelter/Utility Deduction will increase to $199 minus income / 2.",
        DEDUCTION + " Divide income by 12.",
    ),
)
def test_computation_still_needs_a_formula(source):
    assert any("formula-output" in i for i in _issues(source))


@pytest.mark.parametrize(
    "source",
    (
        DEDUCTION,
        "The deduction is $198.99 (which BEACON will round to $199).",
        "The allowance will increase to $198.99 (which the system will round to $199).",
    ),
)
def test_reported_rounding_result_needs_no_rounding_formula(source):
    assert not any("rounding rule" in i for i in _issues(source, principal=True))


@pytest.mark.parametrize(
    "source",
    (
        "BEACON will round to $199.",
        "The benefit is 30 percent of net income. The system will round to $1.",
        "The system will round to $10.",
        "The deduction is $198.99 (which BEACON will round to $250).",
        "The deduction is $198.00 (which BEACON will round to $199).",
        "BEACON will round to $0.01 before subtracting expenses.",
        "BEACON will round to $199 if the deduction exceeds $198.50.",
        "BEACON will round to $0.01.",
        "Round to $5.",
        "The system will round to the nearest dollar.",
        "The system will round to $5 increments.",
        "The allowance will increase to $198.99 (which BEACON will round up to $199).",
        "The allowance will increase to $198.99 (which BEACON will round to $199 "
        "if the household qualifies).",
        "The allowance is 30 percent of income (which BEACON will round to $199).",
        DEDUCTION + " Round the deduction down to the nearest dollar.",
    ),
)
def test_rounding_operation_still_needs_a_formula(source):
    assert any("rounding rule" in i for i in _issues(source, principal=True))
