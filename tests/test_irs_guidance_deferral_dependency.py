"""One paragraph can wait on a definition that its Code section needs.

Rev. Proc. 2026-35, section 3.15(3), gives two amounts of the 2027 additional standard
deduction. Which one applies turns on a filing status, which no module may declare as
an input. Section 63(f) has a file of its own, which waits for the surviving spouse
definition in 26 U.S.C. 2(a), so the choice may be deferred with one reason that says
so. The route is bound to this unit, this paragraph and its wording; only the two
dollar amounts are free. Another page, year, wording or reason stays refused.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness.source_completeness import (
    SourceStructureBranch,
    _aged_or_blind_paragraph_waits_on_code_section,
    _deferred_coverage,
    _reason_dependency_is_source_bound,
    analyze_complete_source_unit,
    collect_artifact_numeric_bindings,
    recognize_source_structure,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

UNIT = "us/guidance/irs/rev-proc-2026-35/section-3.15"
GENERAL = (
    "(1) In general. For taxable years beginning in 2027, the standard deduction "
    "amounts under § 63(c)(2) are as follows:\n\n"
    "Filing Status Standard Deduction\n"
    "Heads of Households (§ 1(j)(2)(B)) $41,300\n"
    "Unmarried Individuals (other than Surviving Spouses and Heads of Households) "
    "(§ 1(j)(2)(C)) $27,500"
)
DEPENDENT = (
    "(2) Dependent. For taxable years beginning in 2027, the standard deduction "
    "amount under § 63(c)(5) for an individual who may be claimed as a dependent by "
    "another taxpayer cannot exceed the greater of (1) $2,300, or (2) the sum of "
    "$800 and the individual's earned income."
)
AGED = (
    "(3) Aged or blind. For taxable years beginning in 2027, the additional standard "
    "deduction amount under § 63(f) for the aged or the blind is $2,900. The "
    "additional standard deduction amount is increased to $3,600 if the individual is "
    "also unmarried and not a surviving spouse."
)
IMPRECISE = "does not name an exact missing dependency"
REASON = (
    "Cannot be computed until the surviving spouse definition in 26 U.S.C. 2(a) is "
    "encoded, which 26 U.S.C. 63(f) needs for the choice between the two amounts."
)


def _page(paragraph: str = AGED) -> str:
    return f"{GENERAL}\n\n{DEPENDENT}\n\n{paragraph}"


def _until(citation: str) -> str:
    return f"Cannot be computed until {citation} is encoded."


def _target(unit: str) -> str:
    return unit.replace("/guidance/", ":policies/", 1)


def _covered(
    reason: str = REASON,
    paragraph: str = AGED,
    *,
    page: str | None = None,
    unit: str = UNIT,
    branch: str = "/3",
) -> bool:
    """Whether the deferral of ``branch`` gets credit."""

    source = _page(paragraph) if page is None else page
    record = {"output": f"{_target(unit)}{branch}#deferred_amount", "reason": reason}
    covered, _issues = _deferred_coverage(
        {"module": {"deferred_outputs": [record]}},
        corpus_citation_path=unit,
        source_text=source,
        branches=recognize_source_structure(source, corpus_citation_path=unit),
    )
    return bool(covered)


def test_the_choice_in_the_paragraph_can_wait_on_the_definition():
    assert _covered(REASON)
    assert _covered(REASON.replace(" is encoded", "\n  is encoded"))


def test_the_two_amounts_are_free():
    assert _covered(paragraph=AGED.replace("2,900", "1,700").replace("3,600", "2,100"))


@pytest.mark.parametrize(
    "reason",
    [
        # Section 63(f) is encoded, so none of these says what is missing.
        _until("26 U.S.C. 63(f)"),
        _until("§ 63(f)"),
        _until("section 63(f)"),
        "Paragraph (3) cannot be computed until § 63(f) is encoded.",
        # Another part of the reason, another provision or another purpose.
        _until("26 U.S.C. 2(a)"),
        _until("the surviving spouse definition in 26 U.S.C. 2(a)"),
        REASON.replace("2(a)", "2(b)"),
        REASON.replace("2(a)", "7703"),
        REASON.replace("63(f)", "63(c)"),
        REASON.replace("surviving spouse", "head of household"),
        REASON.replace("is encoded", "is not encoded"),
        REASON.removesuffix("."),
        f"{REASON} It also needs the filing status.",
        f"Paragraph (2): {REASON}",
        # Not what the paragraph cites.
        _until("§ 151"),
        _until("§ 64(f)"),
        _until("§ 63(c)"),
        _until("§ 63"),
        _until("§ 63(f)(3)"),
        _until("42 U.S.C. 63(f)"),
        _until("section 63(f) of title 42"),
        _until("§ 63(f) of the Act"),
        # No statement of what is missing.
        "The amount needs more facts.",
        "The amount follows § 63(f).",
        "Missing facts for § 63(f).",
        "Cannot be computed until § 63(f) is not encoded.",
        _until("the amount mentioned in § 63(f)"),
        # A second citation or a second dependency.
        "Cannot be computed until § 63(f) and § 151 are encoded.",
        "Cannot be computed until § 63(f) or § 151 is encoded.",
        "Cannot be computed until § 63(f), § 151 are encoded.",
        _until("§ 63(f) and section one hundred fifty one"),
        "Cannot be computed until § 63(f) and the filing statuses are encoded.",
        f"{_until('§ 63(f)')} It also needs the filing status.",
        # Another paragraph, or the document itself.
        "Paragraph (2) cannot be computed until § 63(f) is encoded.",
        _until("section 3.15"),
        _until("section 63(f) of this revenue procedure"),
        _until("Rev. Proc. 2026-35"),
        _until("3.15 percent"),
    ],
)
def test_any_other_reason_stays_refused(reason):
    assert not _covered(reason)


@pytest.mark.parametrize(
    ("printed", "changed"),
    [
        # The heading, the term and the words behind "for the".
        ("Aged or blind.", "The deduction is reduced by earned income."),
        ("Aged or blind. ", ""),
        ("additional standard deduction amount", "limit for employees who elect it"),
        ("additional standard deduction amount", "sum of wages and tips"),
        ("additional standard deduction amount", "amount shown in an example"),
        ("the aged or the blind", "the employed or the insured"),
        ("beginning in 2027", "beginning in 2026"),
        # The condition.
        ("unmarried and not a surviving spouse", "married or not married"),
        ("unmarried and not a surviving spouse", "unmarried"),
        ("unmarried and not a surviving spouse", "unmarried provided income is low"),
        ("a surviving spouse", "a surviving spouse or a resident"),
        ("the individual is also unmarried", "an unmarried employee elects coverage"),
        # The amounts: the second one must be higher.
        ("$3,600", "$2,900"),
        ("$3,600", "$900"),
        ("$3,600", "10% of income"),
        ("increased to $3,600", "increased by $700"),
        ("is $2,900", "is the greater of $2,900 or earned income"),
        # The citation.
        ("§ 63(f)", "§ 63(f) hereof"),
        ("§ 63(f)", "§ 63(f) of the Act"),
        ("§ 63(f)", "ERISA § 63(f)"),
        ("§ 63(f)", "section 63(f)"),
        ("§ 63(f)", "§ 125(i)"),
        # More or less than the paragraph.
        ("spouse.", "spouse. The credit is $900."),
        ("spouse.", "spouse. A $50 fee applies if the individual is employed."),
        (
            " The additional standard deduction amount is increased to $3,600 if the "
            "individual is also unmarried and not a surviving spouse.",
            "",
        ),
    ],
)
def test_any_other_wording_of_the_paragraph_stays_refused(printed, changed):
    assert printed in AGED
    assert not _covered(paragraph=AGED.replace(printed, changed))


@pytest.mark.parametrize(
    "second",
    ["(3) The credit is $900 if employed.", AGED, "(4) Paragraph (3) has no limit."],
)
def test_a_second_paragraph_of_that_number_stays_refused(second):
    assert not _covered(page=f"{_page()}\n\n{second}")
    assert not _covered(page=f"{second}\n\n{_page()}")


@pytest.mark.parametrize(
    ("branch", "page"),
    [
        ("", _page()),
        ("", AGED),
        ("", AGED.removeprefix("(3) ")),
        ("/3", AGED.removeprefix("(3) ")),
        ("/1", _page()),
        ("/2", _page()),
        ("/4", _page(AGED.replace("(3)", "(4)"))),
    ],
)
def test_any_other_place_on_the_page_stays_refused(branch, page):
    for reason in (REASON, _until("§ 63(c)(2)"), _until("§ 63(c)(5)")):
        assert not _covered(reason, page=page, branch=branch)


@pytest.mark.parametrize("path", [("3",), ("2", "3"), ("3", "1"), ()])
def test_only_the_paragraph_of_the_page_itself_is_read(path):
    branch = SourceStructureBranch(path, "paragraph", "3", AGED, 0, len(AGED))
    assert _aged_or_blind_paragraph_waits_on_code_section(
        REASON,
        path,
        corpus_citation_path=UNIT,
        source_text=AGED,
        branches=[branch],
    ) is (path == ("3",))


def test_two_paragraphs_under_one_path_stay_refused():
    other = "3. The credit is $900 if employed."
    page = f"{AGED}\n\n{other}"
    branches = [
        SourceStructureBranch(("3",), "paragraph", "3", text, page.index(text), end)
        for text, end in ((AGED, len(AGED)), (other, len(page)))
    ]
    assert not _aged_or_blind_paragraph_waits_on_code_section(
        REASON,
        ("3",),
        corpus_citation_path=UNIT,
        source_text=page,
        branches=branches,
    )


@pytest.mark.parametrize(
    "unit",
    [
        "us/guidance/irs/rev-proc-2026-35/section-3.16",
        "us/guidance/irs/rev-proc-2026-35/page-13",
        "us/guidance/irs/rev-proc-2026-35/section-3.15/3",
        "us/guidance/irs/rev-proc-2025-32/section-3.15",
        "us/guidance/irs/notice-2026-35/section-3.15",
        "us/guidance/ssa/rev-proc-2026-35/section-3.15",
        "us-ny/guidance/irs/rev-proc-2026-35/section-3.15",
    ],
)
def test_the_same_text_of_any_other_unit_stays_refused(unit):
    assert not _covered(unit=unit)


@pytest.mark.parametrize("unit", [UNIT, "us/guidance/ssa/ssr-99-1/section-3"])
def test_a_citation_that_prints_its_title_binds_as_before(unit):
    source = DEPENDENT.replace("§ 63(c)(5)", "26 U.S.C. 63(c)(5)")
    assert _reason_dependency_is_source_bound(
        _until("26 U.S.C. 63(c)(5)"), source, corpus_citation_path=unit, path=("2",)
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
      - effective_from: '2027-01-01'
        formula: "{amount}"
"""
        for amount, paragraph in amounts.items()
        if amount not in drop
    )
    records = "".join(
        f"    - output: {_target(UNIT)}{branch}#deferred_amount\n"
        f"      reason: {reason}\n"
        for branch, reason in deferrals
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
            _page(),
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


def test_the_deferred_choice_leaves_no_finding_when_both_amounts_are_held():
    issues = _issues(("/3", REASON))
    assert not [issue for issue in issues if "(3)" in issue or IMPRECISE in issue]


@pytest.mark.parametrize("reason", [_until("§ 151"), _until("§ 63(f)")])
def test_a_refused_reason_leaves_the_condition_without_an_output(reason):
    issues = _issues(("/3", reason))
    assert any(IMPRECISE in issue for issue in issues)
    assert any("formula-output" in issue and "(3)" in issue for issue in issues)


def test_a_deferred_paragraph_still_owes_its_amounts():
    issues = _issues(("/3", REASON), drop=(3600,))
    assert any("numeric-recall" in issue and "3600" in issue for issue in issues)


def test_the_paragraph_with_the_greater_of_two_amounts_cannot_be_deferred():
    issues = _issues(("/3", REASON), ("/2", _until("§ 63(c)(5)")))
    assert [IMPRECISE in issue for issue in issues].count(True) == 1
