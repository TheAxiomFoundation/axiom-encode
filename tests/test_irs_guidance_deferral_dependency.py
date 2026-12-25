"""A bare Code citation of an IRS guidance unit binds a deferral reason.

IRS guidance cites title 26 as a bare `§ 63(f)`. The publisher in the citation
path proves the title, so a reason that names this section as missing is precise
under the rules for a U.S.C. citation. Each acceptance has twins that stay
refused: another section, a vague reason, a paragraph that its own facts can
compute, the document itself, and the guidance of another agency.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness import source_completeness
from axiom_encode.harness.source_completeness import (
    _FILING_STATUS_TERM,
    _reason_dependency_is_source_bound,
    analyze_complete_source_unit,
    collect_artifact_numeric_bindings,
)
from axiom_encode.harness.validator_pipeline import (
    _US_TAX_STATUS_COMPONENT_FRAGMENT_PATTERN,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNIT = "us/guidance/irs/rev-proc-2098-7/section-3.15"
TARGET = "us:policies/irs/rev-proc-2098-7/section-3.15"
GENERAL = (
    "(1) In general. For taxable years beginning in 2099, the standard deduction "
    "amounts under § 63(c)(2) are as follows:\n\n"
    "Filing Status Standard Deduction\n"
    "Heads of Households (§ 1(j)(2)(B)) $41,300\n"
    "Unmarried Individuals (other than Surviving Spouses and Heads of Households) "
    "(§ 1(j)(2)(C)) $27,500"
)
DEPENDENT = (
    "(2) Dependent. For taxable years beginning in 2099, the standard deduction "
    "amount under § 63(c)(5) for an individual who may be claimed as a dependent by "
    "another taxpayer cannot exceed the greater of (1) $2,300, or (2) the sum of "
    "$800 and the individual's earned income."
)
AGED = (
    "(3) Aged or blind. For taxable years beginning in 2099, the additional standard "
    "deduction amount under § 63(f) for the aged or the blind is $2,900. The "
    "additional standard deduction amount is increased to $3,600 if the individual is "
    "also unmarried and not a surviving spouse."
)
IMPRECISE = "does not name an exact missing dependency"


def _until(citation: str) -> str:
    return f"Cannot be computed until {citation} is encoded."


def _bound(reason: str, source: str = AGED, unit: str = UNIT) -> bool:
    return _reason_dependency_is_source_bound(
        reason, source, corpus_citation_path=unit, path=("3",)
    )


@pytest.mark.parametrize(
    "citation",
    [
        "26 U.S.C. 63(f)",
        "§ 63(f)",
        "section 63(f)",
        "26 U.S.C. § 63(f)",
        "26 usc § 63(f)",
        "section 63(f) of title 26",
    ],
)
def test_the_cited_code_section_binds(citation):
    assert _bound(_until(citation))
    assert _bound(f"Paragraph (3) cannot be computed until {citation} is encoded.")


@pytest.mark.parametrize(
    "reason",
    [
        # Not cited by the paragraph, or cited by paragraph (1) only.
        _until("§ 151"),
        _until("§ 63(c)"),
        _until("26 U.S.C. 63(c)(2)"),
        # Not the same provision.
        _until("§ 63"),
        _until("§ 63(f)(3)"),
        _until("42 U.S.C. 63(f)"),
        _until("section 63(f) of title 42"),
        _until("§ 63(f) of the Act"),
        _until("ERISA § 63(f)"),
        # Vague, or not said to be missing.
        "The amount needs more facts.",
        "The amount follows § 63(f).",
        "The amount follows § 63(f) and needs more facts.",
        # The document itself.
        _until("section 3.15"),
        _until("section 3"),
        _until("section 3.15 of this revenue procedure"),
        _until("section 63(f) of this revenue procedure"),
        _until("Rev. Proc. 2098-7"),
        _until(f"{TARGET}/3#additional_standard_deduction"),
    ],
)
def test_other_reasons_stay_refused(reason):
    assert not _bound(reason)


@pytest.mark.parametrize(
    ("source", "citation"),
    [
        # Amounts compared or combined.
        (DEPENDENT, "§ 63(c)(5)"),
        (
            "(1) The credit under § 32(i) is not allowed when investment income is "
            "$12,900 or more.",
            "§ 32(i)",
        ),
        ("(1) The amount under § 1(g) is 10% of the parent's income.", "§ 1(g)"),
        # A condition on a plain fact, alone or beside a filing status.
        (
            "(1) The limit under § 125(i) is $4,500. If the plan permits the "
            "carryover of unused amounts, the maximum carryover amount is $900.",
            "§ 125(i)",
        ),
        (
            f"{AGED} If the individual is a nonresident, the amount is $0.",
            "§ 63(f)",
        ),
        (
            "(1) The limit under § 125(i) is $4,500. If the plan permits the "
            "carryover, the maximum for an unmarried individual is $900.",
            "§ 125(i)",
        ),
    ],
)
def test_a_paragraph_that_its_own_facts_can_compute_stays_refused(source, citation):
    assert not _bound(_until(citation), source)
    assert not _bound(_until(citation.replace("§", "26 U.S.C.")), source)


@pytest.mark.parametrize(
    "condition",
    [
        "if the plan permits it",
        "when the plan permits it",
        "where the plan permits it",
        "unless the plan forbids it",
        "except for a short plan year",
        "in the case of a short plan year",
        "subject to the plan's terms",
        "but does not apply to a short plan year",
        "notwithstanding the plan's terms",
        "provided that the plan permits it",
        "as long as the plan permits it",
        "only for a full plan year",
        "for an employee who has a family plan",
        "for an employee whose plan permits it",
    ],
)
def test_a_condition_on_a_plain_fact_stays_refused(condition):
    limit = "(1) The limit under § 125(i) is $4,500"
    assert _bound(_until("§ 125(i)"), f"{limit}.")
    assert _bound(
        _until("§ 125(i)"), f"{limit} for an employee who files a joint return."
    )
    assert not _bound(_until("§ 125(i)"), f"{limit} {condition}.")


@pytest.mark.parametrize(
    "citation",
    [
        "ERISA § 63(f)",
        "29 C.F.R. § 63(f)",
        "§ 63(f) of the Act",
        "§ 63(f) of this revenue procedure",
        "§ 63(f), above,",
        "§ 63(f)-1",
        "§§ 63(c) and 63(f)",
        # The word can name a section of the document itself.
        "section 63(f)",
    ],
)
def test_other_citations_of_the_paragraph_do_not_prove_title_26(citation):
    source = AGED.replace("§ 63(f)", citation)
    for reason in ("26 U.S.C. 63(f)", "§ 63(f)", "section 63(f)"):
        assert not _bound(_until(reason), source)


def test_a_citation_in_a_table_label_is_not_operative():
    assert not _bound(_until("§ 1(j)(2)(B)"), GENERAL)


@pytest.mark.parametrize(
    "unit",
    [
        "us/guidance/ssa/ssr-99-1/section-3",
        "us/guidance/usda/fns/memo-99/section-3",
        "us/guidance/irs-advisory/note-9/section-3",
        "us-ny/guidance/irs/memo-9/section-3",
        "us/statute/26/9999",
        "us/regulation/26/1/9999",
        "ca/guidance/irs/note-9",
    ],
)
def test_a_bare_section_of_any_other_unit_stays_refused(unit):
    for reason in ("26 U.S.C. 63(f)", "§ 63(f)", "section 63(f)"):
        assert not _bound(_until(reason), unit=unit)


def test_an_explicit_title_binds_in_any_guidance_as_before():
    source = DEPENDENT.replace("§ 63(c)(5)", "26 U.S.C. 63(c)(5)")
    for unit in (UNIT, "us/guidance/ssa/ssr-99-1/section-3"):
        assert _bound(_until("26 U.S.C. 63(c)(5)"), source, unit)


def test_the_filing_status_words_are_those_no_module_may_declare():
    for words in (
        "surviving spouse",
        "head of household",
        "qualifying widow",
        "qualifying widower",
        "filing jointly",
        "filing separately",
        "joint return",
        "not married",
        "unmarried",
        "is married",
    ):
        assert _FILING_STATUS_TERM.fullmatch(words)
        assert _US_TAX_STATUS_COMPONENT_FRAGMENT_PATTERN.fullmatch(
            words.replace(" ", "_")
        )


def _issues(*deferrals: tuple[str, str], drop: tuple[int, ...] = ()) -> list[str]:
    """Analyze a module that holds every amount of the unit and no rule for it."""

    amounts = {41300: 1, 27500: 1, 2300: 2, 800: 2, 2900: 3, 3600: 3}
    rules = "".join(
        f"""  - name: amount_{amount}
    kind: parameter
    dtype: Money
    unit: USD
    source: {UNIT}({paragraph})
    versions:
      - effective_from: '2099-01-01'
        formula: "{amount}"
"""
        for amount, paragraph in amounts.items()
        if amount not in drop
    )
    records = "".join(
        f"    - output: {TARGET}/{paragraph}#deferred_amount\n      reason: {reason}\n"
        for paragraph, reason in deferrals
    )
    content = f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {UNIT}
  deferred_outputs:
{records}rules:
{rules}"""
    bindings = collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    return [
        str(issue)
        for issue in analyze_complete_source_unit(
            content,
            f"{GENERAL}\n\n{DEPENDENT}\n\n{AGED}",
            corpus_citation_path=UNIT,
            test_cases=[],
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
            ),
            extract_numeric_grounding_occurrences=functools.partial(
                extract_typed_numeric_occurrences_from_text, profile="en-US"
            ),
            extract_named_scalars=extract_named_scalar_occurrences,
            numeric_value_is_grounded=numeric_value_is_grounded,
            artifact_numeric_values=tuple(value for _, value in bindings),
            artifact_numeric_bindings=bindings,
        ).issues
    ]


@pytest.mark.parametrize("citation", ["26 U.S.C. 63(f)", "§ 63(f)", "section 63(f)"])
def test_the_deferred_choice_leaves_no_finding_when_both_amounts_are_held(citation):
    assert not [issue for issue in _issues(("3", _until(citation))) if "(3)" in issue]


def test_a_refused_reason_still_leaves_the_condition_without_an_output():
    issues = _issues(("3", _until("§ 151")))
    assert any(IMPRECISE in issue for issue in issues)
    assert any("formula-output" in issue and "(3)" in issue for issue in issues)


def test_a_deferred_paragraph_still_owes_its_amounts():
    issues = _issues(("3", _until("§ 63(f)")), drop=(3600,))
    assert any("numeric-recall" in issue and "3600" in issue for issue in issues)


def test_the_paragraph_with_the_greater_of_two_amounts_cannot_be_deferred():
    issues = _issues(("3", _until("§ 63(f)")), ("2", _until("§ 63(c)(5)")))
    assert [IMPRECISE in issue for issue in issues].count(True) == 1


def test_the_reading_is_limited_to_the_irs_folder():
    assert source_completeness._IRS_GUIDANCE_PATH_PREFIX == "us/guidance/irs/"
