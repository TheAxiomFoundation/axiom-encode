"""A filing-status paragraph of IRS guidance can wait on the Code section it cites.

IRS guidance cites title 26 as a bare `§ 63(f)`; the publisher in the citation path
proves the title. One closed shape is read: a reason that names this one section as
missing, for a paragraph of its own that states an amount under the section and a
higher one for a filing status, which no module may declare as an input. Any other
reason, paragraph, place or publisher stays refused.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness.source_completeness import (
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
FLAT = (
    "(3) Aged or blind. For taxable years beginning in 2099, the additional standard "
    "deduction amount under § 63(f) for the aged or the blind is $2,900."
)
CONDITION = "the individual is also unmarried and not a surviving spouse"
HIGHER = "The additional standard deduction amount is increased to $3,600 if "
AGED = f"{FLAT} {HIGHER}{CONDITION}."
IMPRECISE = "does not name an exact missing dependency"
WORDINGS = ("26 U.S.C. 63(f)", "§ 63(f)", "section 63(f)")


def _until(citation: str) -> str:
    return f"Cannot be computed until {citation} is encoded."


def _bound(
    reason: str,
    source: str = AGED,
    unit: str = UNIT,
    path: tuple[str, ...] | None = ("3",),
) -> bool:
    return _reason_dependency_is_source_bound(
        reason, source, corpus_citation_path=unit, path=path
    )


@pytest.mark.parametrize("citation", [*WORDINGS, "26 U.S.C. § 63(f)", "26 USC 63(f)"])
@pytest.mark.parametrize(
    ("unit", "path"),
    [
        (UNIT, ("3",)),
        ("us/guidance/irs/rev-proc-2098-7/page-18", ("14", "3")),
        ("us/guidance/irs/notice-2098-7/page-3", ("3",)),
    ],
)
def test_the_section_that_the_paragraph_cites_binds(citation, unit, path):
    assert _bound(_until(citation), unit=unit, path=path)
    assert _bound(
        f"Paragraph (3) cannot be computed until {citation} is encoded.",
        unit=unit,
        path=path,
    )


@pytest.mark.parametrize(
    "reason",
    [
        # Not what the paragraph cites.
        _until("§ 151"),
        _until("§ 63(c)"),
        _until("26 U.S.C. 63(c)(2)"),
        _until("§ 63"),
        _until("§ 63(f)(3)"),
        _until("42 U.S.C. 63(f)"),
        _until("section 63(f) of title 42"),
        _until("§ 63(f) of the Act"),
        # No statement of what is missing.
        "The amount needs more facts.",
        "The amount follows § 63(f).",
        "Missing facts for § 63(f).",
        "Missing § 63(f).",
        "§ 63(f) is encoded.",
        "Cannot be computed until § 63(f) is reviewed.",
        # A second citation or a second dependency.
        "Cannot be computed until § 63(f) and § 151 are encoded.",
        "Cannot be computed until § 63(f) or § 151 is encoded.",
        "Cannot be computed until § 63(f), § 151 are encoded.",
        "Cannot be computed until 26 U.S.C. 63(f) and 26 U.S.C. 151 are encoded.",
        "Cannot be computed until § 63(f) and the filing statuses are encoded.",
        f"{_until('§ 63(f)')} It also needs the filing status.",
        # Another paragraph, or the document itself.
        "Paragraph (2) cannot be computed until § 63(f) is encoded.",
        _until("section 3.15"),
        _until("section 3"),
        _until("section 63(f) of this revenue procedure"),
        _until("Rev. Proc. 2098-7"),
        _until(f"{TARGET}/3#additional_standard_deduction"),
        _until("3.15 percent"),
    ],
)
def test_other_reasons_stay_refused(reason):
    assert not _bound(reason)


@pytest.mark.parametrize("path", [None, ()])
def test_a_whole_unit_stays_refused(path):
    assert not _bound(_until("§ 63(f)"), path=path)


@pytest.mark.parametrize(
    "condition",
    [
        "the individual is unmarried",
        "the individual is not married",
        "the taxpayer is a head of household",
        "the individual is a surviving spouse or head of a household",
        CONDITION,
    ],
)
def test_a_condition_on_filing_status_alone_binds(condition):
    assert _bound(_until("§ 63(f)"), f"{FLAT} {HIGHER}{condition}.")


@pytest.mark.parametrize(
    "condition",
    [
        "an unmarried employee elects coverage",
        "the individual is unmarried and elects coverage",
        "the individual is unmarried and a resident",
        "the individual is unmarried and has income of $5,000 or more",
        "the individual is unmarried, unless the plan forbids it",
        "the individual is blind",
        "the plan permits the carryover of unused amounts",
    ],
)
def test_a_condition_on_any_other_fact_stays_refused(condition):
    assert not _bound(_until("§ 63(f)"), f"{FLAT} {HIGHER}{condition}.")


@pytest.mark.parametrize(
    "source",
    [
        # No condition: the file can hold the printed amount.
        FLAT,
        # An unrelated amount or a further rule in the same paragraph.
        f"{FLAT} The credit is $900 if {CONDITION}.",
        f"{AGED} The credit is $900.",
        f"{AGED} If the individual is a nonresident, the amount is $0.",
        # Amounts compared or combined.
        DEPENDENT.replace("(2) Dep", "(3) Dep").replace("63(c)(5)", "63(f)"),
        AGED.replace("is $2,900", "is the greater of $2,900 or earned income"),
        AGED.replace("increased to $3,600", "increased by $700"),
        AGED.replace("$3,600", "10% of income"),
        # A condition inside the cited sentence.
        AGED.replace("the aged or the blind", "an employee who elects coverage"),
    ],
)
def test_a_paragraph_of_another_shape_stays_refused(source):
    for citation in WORDINGS:
        assert not _bound(_until(citation), source)


@pytest.mark.parametrize(
    "citation",
    [
        "§ 63(f) hereof",
        "§ 63(f) herein",
        "§ 63(f) hereunder",
        "§ 63(f) of the Act",
        "§ 63(f) of this revenue procedure",
        "§ 63(f), above,",
        "§ 63(f)-1",
        "§§ 63(c) and 63(f)",
        "ERISA § 63(f)",
        "29 C.F.R. § 63(f)",
        "section 63(f)",
    ],
)
def test_a_citation_that_may_not_be_title_26_stays_refused(citation):
    source = AGED.replace("§ 63(f)", citation)
    for reason in WORDINGS:
        assert not _bound(_until(reason), source)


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
def test_the_same_text_of_any_other_unit_stays_refused(unit):
    for reason in WORDINGS:
        assert not _bound(_until(reason), unit=unit)


def test_a_citation_that_prints_its_title_binds_as_before():
    source = DEPENDENT.replace("§ 63(c)(5)", "26 U.S.C. 63(c)(5)")
    for unit in (UNIT, "us/guidance/ssa/ssr-99-1/section-3"):
        assert _bound(_until("26 U.S.C. 63(c)(5)"), source, unit)


@pytest.mark.parametrize(
    "status",
    ["unmarried", "not married", "is married", "surviving spouse", "head of household"],
)
def test_the_filing_statuses_are_refused_as_local_inputs(status):
    assert _US_TAX_STATUS_COMPONENT_FRAGMENT_PATTERN.fullmatch(status.replace(" ", "_"))


def _issues(
    *deferrals: tuple[str, str],
    drop: tuple[int, ...] = (),
    source: str = f"{GENERAL}\n\n{DEPENDENT}\n\n{AGED}",
) -> list[str]:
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
        f"    - output: {TARGET}{paragraph}#deferred_amount\n      reason: {reason}\n"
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
            source,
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


@pytest.mark.parametrize("citation", WORDINGS)
def test_the_deferred_choice_leaves_no_finding_when_both_amounts_are_held(citation):
    issues = _issues(("/3", _until(citation)))
    assert not [issue for issue in issues if "(3)" in issue or IMPRECISE in issue]


@pytest.mark.parametrize(
    "reason",
    [
        _until("§ 151"),
        "Missing facts for § 63(f).",
        "Cannot be computed until § 63(f) and § 151 are encoded.",
    ],
)
def test_a_refused_reason_leaves_the_condition_without_an_output(reason):
    issues = _issues(("/3", reason))
    assert any(IMPRECISE in issue for issue in issues)
    assert any("formula-output" in issue and "(3)" in issue for issue in issues)


def test_a_deferred_paragraph_still_owes_its_amounts():
    issues = _issues(("/3", _until("§ 63(f)")), drop=(3600,))
    assert any("numeric-recall" in issue and "3600" in issue for issue in issues)


def test_the_paragraph_with_the_greater_of_two_amounts_cannot_be_deferred():
    issues = _issues(("/3", _until("§ 63(f)")), ("/2", _until("§ 63(c)(5)")))
    assert [IMPRECISE in issue for issue in issues].count(True) == 1


@pytest.mark.parametrize(
    "source",
    [
        "The limit under § 125(i) is $4,500. The credit is $900 if unmarried.",
        "The limit under § 125(i) is $4,500.",
        AGED.removeprefix("(3) ").replace("§ 63(f)", "§ 125(i)"),
    ],
)
def test_a_page_without_paragraphs_cannot_be_deferred(source):
    issues = _issues(("", _until("§ 125(i)")), source=source)
    assert any(IMPRECISE in issue for issue in issues)
