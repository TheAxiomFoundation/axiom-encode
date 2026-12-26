"""Document typography of US administrative texts is not a computation.

Production refusals (encoder 0.2.2416) of forms lists, blank state-plan pages,
see-also lists and staff instructions came from the arithmetic recognizer:
`SI 00502.400 - SI 00502.500`, `SSA-4169 - Burial Resource Statement`,
`R1 - R5`, `Deleted Information - 6K -`,
`Jan-95 • Used to`, `USDA/FNS` and `Schedule SE, Computation of ...` were read
as subtraction, division, multiplication or computation language. Each made
an "explicit source computation" that asked for a principal output
(`formula-output/branch-without-output`) or a companion-test witness
(`tests/formula-branch-unwitnessed`).

The new shapes are positive document shapes and only mask; they apply in the
scope of `_us_manual_prose_scope` on US manual, guidance, policy and
regulation paths. US statutes and non-US sources keep the generic reading.
Outside a manual, the word dash and spaced slash reading does not apply to a
text that states money or a percent. A slash directly between two words is prose
in every source since #3181 (`test_word_slash_and_or_more.py`).

The deferral link reader also accepts two clause shapes that only point to
the cited provision: `For <topic>, see section N.` and `the special rules of
section N (...) shall apply`.

All source text here is synthetic.
"""

from __future__ import annotations

import functools
import random

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.source_completeness import (
    analyze_complete_source_unit,
    source_states_explicit_computation,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

COMPUTATION = "[complete-source-unit:formula-output] Explicit source computation"
DEFERRAL = "[complete-source-unit:deferral]"
EMPTY_CANDIDATE = "format: rulespec/v1\nmodule:\n  summary: probe\nrules: []\n"
MANUAL = "us/manual/ssa/poms/si/00502.120/block-5"
GUIDANCE = "us/guidance/ssa/poms/si-01415-058/2026/block-50"
POLICY = "us/policy/cms/chip-spa/mo/mo-15-0009/pdf/page-21"
REGULATION = "us-ma/regulation/106-cmr/364/945"
STATUTE = "us/statute/7/2014"
FOREIGN = "uk-harrow/manual/council-tax-reduction-2026"
SCOPED = (MANUAL, GUIDANCE, POLICY)


def _issues(content: str, source: str, citation: str) -> list[str]:
    return [
        str(issue)
        for issue in analyze_complete_source_unit(
            content,
            source,
            corpus_citation_path=citation,
            test_cases=[],
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text,
                profile="legacy",
            ),
            extract_numeric_grounding_occurrences=functools.partial(
                extract_typed_numeric_occurrences_from_text, profile="legacy"
            ),
            extract_named_scalars=extract_named_scalar_occurrences,
            numeric_value_is_grounded=numeric_value_is_grounded,
        ).issues
    ]


def _computes(source: str, citation: str) -> bool:
    with sc._us_manual_prose_scope(citation):
        return source_states_explicit_computation(source, corpus_citation_path=citation)


# Positive: each shape, in every scoped document kind.
TYPOGRAPHY = (
    # A manual reference range and a reference title.
    "Notices are in SI 00502.400 - SI 00502.500 of the manual.",
    "Use DOORS (See MS 01302.002 – Processing Center Menu) to find the office.",
    # A form designator and its title, and a form range.
    "Obtain a new SSA-4169 - Burial Resource Statement from the individual.",
    "The list covers DCO-74 - DCO-103 of the agency forms.",
    # A field label range in parentheses.
    "Make an entry in the REMARKS field (R1 - R5) of the record.",
    # The state-plan footer page label.
    "This page left intentionally blank.\nStrikethrough Deleted Information - 6K -",
    # A bullet after a revision date in a forms table.
    "DCO-201 Report of Restored Benefits Jan-95 • Used to document approval.",
    # Computation as a title word.
    "The following can help: Schedule SE, Computation of Social Security Tax.",
    "See SI 00501.154 , Determining When Couple Computation Rules Apply.",
)


@pytest.mark.parametrize("source", TYPOGRAPHY)
@pytest.mark.parametrize("citation", SCOPED)
def test_typography_is_not_a_computation(source: str, citation: str) -> None:
    assert not _computes(source, citation)


@pytest.mark.parametrize("source", TYPOGRAPHY)
@pytest.mark.parametrize("citation", (STATUTE, REGULATION, FOREIGN))
def test_statutes_and_foreign_sources_keep_the_generic_reading(
    source: str, citation: str
) -> None:
    assert _computes(source, citation)


# Look-alike negatives: arithmetic next to each shape stays a computation.
ARITHMETIC = (
    # Not a designator: a number, a word with a space, a line reference.
    "The allotment is 100 - 20 for the month.",
    "Line 5 - Deductions is entered on the form.",
    "Enter Line 12 - Line 7 on the worksheet.",
    # A designator before a number is subtraction.
    "The amount is SSA-4169 - 20 after the change.",
    # A formula keeps every dash and slash.
    "Net = SI 00502.400 - Deductions",
    # A fraction or a division.
    "Count 1/2 of the earned income.",
    "The monthly amount is the annual income / 12.",
    # The footer dash shape needs the page label and a closing dash.
    "Deleted Information - 6 to 2 items",
    # A designator glued to a number is not a designator.
    "Enter 2R1 - Rent on the form.",
    "Enter 2DCO-74 - Rent on the form.",
    "Enter Column R1 - R5 on the worksheet.",
    "Enter (R1 - R5 on the worksheet.",
    "Enter R1 - R5) on the worksheet.",
    # A cell label before a title or another cell is subtraction.
    "Column B2 - Column A is entered in Column C.",
    "Enter Column B2 - C3 on the worksheet.",
    "The amount is (B2 - C3) for the month.",
    "The amount is (R5 - R1) for the month.",
    # A formula signal keeps the designator dash.
    "Rent ÷ Members, then DCO-74 - Rent",
    # A bullet after a number that is not a revision date, or before a number.
    "The rate is 12 • Members of the unit.",
    "Revised Jan-95 • 3 units in the row.",
    # Computation outside a title after a designator.
    "Schedule SE, Computation is required.",
    "Use the Computation of Net Income in the case file.",
    # A bullet next to a number is multiplication.
    "The rate is 12 • 3 for each member.",
    # Computation in a sentence that says to compute.
    "Computation: multiply the income by 12.",
    "The computation of the payment is the FBR minus countable income.",
)


@pytest.mark.parametrize("source", ARITHMETIC)
@pytest.mark.parametrize("citation", SCOPED)
def test_arithmetic_look_alikes_stay_computations(source: str, citation: str) -> None:
    assert _computes(source, citation)


def _computes_in_unit(source: str, citation: str, unit: str) -> bool:
    with sc._us_manual_prose_scope(citation, unit_source_text=unit):
        return source_states_explicit_computation(source, corpus_citation_path=citation)


WORD_PROSE = (
    "Effective / Implementation Date: October 1, 2013",
    "GENERAL RULE - A household may ask for a hearing.",
    "The rates are updated by USDA / FNS.",
)


@pytest.mark.parametrize("source", WORD_PROSE)
@pytest.mark.parametrize("citation", (POLICY, GUIDANCE))
def test_word_slash_and_dash_are_prose_in_a_unit_without_money(
    source: str, citation: str
) -> None:
    assert not _computes_in_unit(source, citation, source)
    # Without the unit's text (a caller outside the analysis) the generic
    # reading stays.
    assert _computes(source, citation)


@pytest.mark.parametrize("source", WORD_PROSE)
@pytest.mark.parametrize("citation", (POLICY, GUIDANCE))
def test_unit_that_states_money_keeps_word_slash_and_dash(
    source: str, citation: str
) -> None:
    # The decision is the unit's: a clause without money in a unit with money
    # keeps the generic reading, like a clause with money.
    for unit in (source + " The rate is $4,423,918.", source + " It is 5 percent."):
        assert _computes_in_unit(source, citation, unit)
    budget = "Budget per member - per month rate $4,423,918"
    assert _computes_in_unit(budget, citation, budget)


def test_manual_word_prose_is_unchanged() -> None:
    assert not _computes("Budget per member - per month rate $4,423,918", MANUAL)


def test_word_prose_needs_the_administrative_scope() -> None:
    unit = "The rates are updated by USDA / FNS."
    for citation in (STATUTE, REGULATION, FOREIGN):
        assert _computes_in_unit(unit, citation, unit)


def test_policy_heading_dash_needs_no_output_but_regulation_keeps_it() -> None:
    source = "GENERAL RULE - A household has an opportunity for a fair hearing."
    deferred = EMPTY_CANDIDATE.replace(
        "summary: probe", "summary: probe\n  status: deferred"
    )
    assert not [i for i in _issues(deferred, source, POLICY) if COMPUTATION in i]
    money = source + " The fee is $25."
    assert [i for i in _issues(deferred, money, POLICY) if COMPUTATION in i]
    # Regulations keep the generic reading (#1834's scope decision).
    assert [i for i in _issues(deferred, source, REGULATION) if COMPUTATION in i]


def test_blank_state_plan_page_needs_no_output() -> None:
    source = (
        "Missouri Application for the State Children's Health Insurance Program\n\n"
        "This page left intentionally blank.\n\n"
        "Effective Date: 05/01/2009 Approval Date: Bold Italics Added Information "
        "Prior Approval Date: 09/28/2007 Strikethrough Deleted Information - 6K -"
    )
    deferred = EMPTY_CANDIDATE.replace(
        "summary: probe", "summary: probe\n  status: deferred"
    )

    assert not [i for i in _issues(deferred, source, POLICY) if COMPUTATION in i]
    # The same page as a statute keeps the generic reading.
    assert [i for i in _issues(deferred, source, STATUTE) if COMPUTATION in i]


def test_see_also_list_needs_no_output() -> None:
    source = (
        "• Evidence of Status, GN 00303.440\n\n"
        "• Notices, SI 00502.400 - SI 00502.550\n\n"
        "• Overpayments, SI 02220.001"
    )
    deferred = EMPTY_CANDIDATE.replace(
        "summary: probe", "summary: probe\n  status: deferred"
    )

    assert not [i for i in _issues(deferred, source, MANUAL) if COMPUTATION in i]
    assert [i for i in _issues(deferred, source, STATUTE) if COMPUTATION in i]


# Deferral link syntax.
def _links(clause: str, reference: str) -> bool:
    start = clause.index(reference)
    return sc._source_clause_links_dependency(
        clause, reference_start=start, reference_end=start + len(reference)
    )


@pytest.mark.parametrize(
    "clause",
    (
        "(1) For exclusion of employer contributions to health plans, see section 106.",
        "For rules on the credit, see section 106",
        "the special rules of section 106 (relating to fishing rights) shall apply;",
        "the rules of section 106 shall apply.",
    ),
)
def test_pointer_clauses_link_the_dependency(clause: str) -> None:
    assert _links(clause, "section 106")


@pytest.mark.parametrize(
    "clause",
    (
        # The clause states more than the pointer.
        "(1) For exclusion of contributions, see section 106 and reduce by $50.",
        "For exclusion of contributions, see section 106 unless the plan is new.",
        "(1) For exclusion of contributions, see section 106 or section 107.",
        "Income is excluded; see section 106.",
        "See section 106 for the amount.",
        # A condition before the pointer.
        "If the plan is new, for exclusion of contributions, see section 106.",
        # The rules apply only partly or with a condition.
        "the special rules of section 106 shall apply if the member elects.",
        "the special rules of section 106 shall not apply;",
        "the special rules of section 106 and section 107 shall apply;",
        "the special rules of section 106 shall apply to 50 percent of the income;",
        "For exclusion of contributions, reduce by $50, see section 106.",
        "the rules of section 105 and of section 106 shall apply;",
    ),
)
def test_pointer_look_alikes_do_not_link(clause: str) -> None:
    assert not _links(clause, "section 106")


def test_pointer_deferral_binds_end_to_end() -> None:
    source = (
        "(1) For exclusion from gross income of employer contributions to "
        "health plans, see section 106."
    )
    citation = "us/statute/26/104/d"
    candidate = (
        "format: rulespec/v1\nmodule:\n  summary: probe\n  deferred_outputs:\n"
        "    - output: us:statutes/26/104/d/1#exclusion\n"
        "      reason: Cannot be computed until 26 USC 106 is encoded.\n"
        "rules: []\n"
    )
    assert sc._reason_dependency_is_source_bound(
        "Cannot be computed until 26 USC 106 is encoded.",
        source,
        corpus_citation_path=citation,
        path=("1",),
    )
    # Another provision in the reason does not bind.
    assert not sc._reason_dependency_is_source_bound(
        "Cannot be computed until 26 USC 107 is encoded.",
        source,
        corpus_citation_path=citation,
        path=("1",),
    )
    assert not [
        issue
        for issue in _issues(candidate, source, citation)
        if issue.startswith(DEFERRAL) and "exact missing dependency" in issue
    ]


def test_masks_only_remove_computations_property() -> None:
    """Random texts built from shapes and operators: a scoped reading finds a
    computation only where the generic reading finds one."""

    rng = random.Random(20261208)
    pieces = (
        "SI 00502.400",
        "SSA-4169",
        "R1",
        "R5",
        "09/28/2007",
        "8/22/96",
        "Jan-95",
        "Deleted Information",
        "6K",
        "Burial",
        "Processing",
        "Line 5",
        "100",
        "20",
        "1/2",
        "12",
        "income",
        "USDA/FNS",
        "$40",
        "percent",
        "Computation of",
        "Schedule SE,",
        "-",
        "–",
        "/",
        "•",
        "=",
        "+",
        "minus",
        "of",
        "the",
    )
    for _ in range(600):
        text = " ".join(rng.choice(pieces) for _ in range(rng.randint(2, 9)))
        generic = source_states_explicit_computation(text)
        for citation in SCOPED:
            assert generic or not _computes(text, citation), (text, citation)
