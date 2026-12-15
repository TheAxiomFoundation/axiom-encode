"""The `non_computational` outcome: a unit that states nothing to compute.

A module with no rules and no deferred outputs (an empty claim) is accepted
by the complete-source gate only when the whole unit text is a recognized
structural form. A proven empty claim is its own outcome everywhere it is
counted, and it can never land. An empty claim for a unit that states a rule
is refused.

All source text here is synthetic.
"""

from __future__ import annotations

import functools
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom_encode import cli
from axiom_encode.checks import load_checks
from axiom_encode.harness import encodebench_report as report
from axiom_encode.harness import eval_board
from axiom_encode.harness import evals as ev
from axiom_encode.harness.encodebench_encoder_track import (
    EXCLUDED_STATES,
    Cell,
)
from axiom_encode.harness.encodebench_facts import (
    QUEUE_OUTCOME_CLASSES,
    _first_failed,
)
from axiom_encode.harness.encodebench_stages import stage_for_check
from axiom_encode.harness.non_computational import (
    CHECK_NON_COMPUTATIONAL_ADMISSION,
    CHECK_NON_COMPUTATIONAL_UNPROVEN,
    CHECK_ZERO_RULE_DEFERRED_ONLY_ADMISSION,
    NON_COMPUTATIONAL,
    NON_COMPUTATIONAL_ERROR,
    NON_COMPUTATIONAL_KINDS,
    NON_COMPUTATIONAL_STATUS,
    is_empty_module_claim,
    non_computational_admission_refusal,
    non_computational_record,
    prove_non_computational,
    rescored_outcome,
    unit_outcome,
    zero_rule_admission_refusal,
)
from axiom_encode.harness.source_completeness import analyze_complete_source_unit
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)
from axiom_encode.run_log_export import _apply_event_from_outcome

MANUAL = "us/manual/ssa/poms/si/00502.120/block-5"
POLICY = "us/policy/cms/chip-spa/mo/mo-15-0009/pdf/page-21"
STATE_MANUAL = "us-ga/manual/dfcs/snap/appendix-a-overview/block-1"
FOREIGN = "uk-harrow/manual/council-tax-reduction-2026"

EMPTY = (
    "format: rulespec/v1\nmodule:\n  status: deferred\n  summary: probe\nrules: []\n"
)
EMPTY_NO_STATUS = "format: rulespec/v1\nmodule:\n  summary: probe\nrules: []\n"
DEFERRAL = (
    "format: rulespec/v1\nmodule:\n  status: deferred\n  summary: probe\n"
    "  deferred_outputs:\n  - output: x\n    reason: needs section 7873\n"
    "rules: []\n"
)

HEADER = "Missouri Application for the State Children’s Health Insurance Program"
FOOTER = (
    "Effective Date: 05/01/2009 Approval Date: Bold Italics Added Information "
    "Prior Approval Date: 09/28/2007 Strikethrough Deleted Information - 6K -"
)
BLANK = f"{HEADER}\n\nThis page left intentionally blank.\n\n{FOOTER}"
REFERENCES = (
    "• Basic Eligibility Requirements, SI 00502.100\n\n"
    "• General Development, SI 00502.110\n\n"
    "• Benefits on 8/22/96, SI 00502.150\n\n"
    "• Notice Procedure, SI 00502.400 - SI 00502.500\n\n"
    "• SI 00830.741 - Exclusion of payments from income\n\n"
    "• GN 00301.285 , Statements and Other Documentation\n\n"
    "• A5 Diary, SI 02305.013"
)
GEORGIA_HEADER = (
    "Georgia Division of Family and Children Services SNAP Policy Manual "
    "Policy Title: Financial Standards Overview Effective Date: October 2024 "
    "Chapter: Appendix A Policy Number: Appendix A Previous MT Number(s): "
    "MT-56 Updated or Reviewed in MT: MT-79"
)

AUTHORITY = (
    "Author: Jane Q. Example\n\n"
    "Statutory Authority: Food Stamp Act of 1977, 7 U.S.C. 2011 et seq ; 7 "
    "C.F.R. 271 et seq ; Code of Ala. 1975 , § 38-2-6(17) .\n\n"
    "State regulations are updated quarterly; we currently have two versions "
    "available. Below is a comparison between our most recent version and the "
    "prior quarterly release. More comparison features will be added as we "
    "have more versions to compare."
)


def _analysis(content: str, source: str, citation: str, heading: str | None = None):
    return analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        unit_heading=heading,
    )


def _checks(analysis) -> set[str]:
    return {
        getattr(issue, "check", None) or str(issue)[:60] for issue in analysis.issues
    }


REFS_HEADING = "D. References"
GEORGIA_HEADING = "Appendix A Financial Standards Overview | SNAP"
NOTES = "Notes"
AL_REGULATION = "us-al/regulation/660-4/1/01/block-2"


def _prove(source, citation=MANUAL, heading=None):
    return prove_non_computational(
        source, corpus_citation_path=citation, unit_heading=heading
    )


# -- the structural proof ------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "citation", "heading", "kind", "items"),
    [
        (BLANK, POLICY, None, "blank_page", 1),
        (BLANK, POLICY, "Page 21", "blank_page", 1),
        (
            f"{HEADER} This page intentionally left blank.\n\n{FOOTER}",
            POLICY,
            None,
            "blank_page",
            1,
        ),
        ("This page is intentionally blank.", MANUAL, None, "blank_page", 1),
        (REFERENCES, MANUAL, REFS_HEADING, "reference_list", 7),
        (REFERENCES, MANUAL, "G. REFERENCES", "reference_list", 7),
        (
            "The following is a partial list of references that relate to these "
            "instructions:\n\n• Absence from the U.S., SI 00501.410\n\n"
            "• Development through OIO, GN 00904.000 and GN 00905.000",
            MANUAL,
            "I. References",
            "reference_list",
            2,
        ),
        (
            # Shapes the first grammar missed: no dash, a double dash, an em
            # dash, a touching title, `through`, a code and a quoted word.
            "• DI 11005.016 Forms Used in Disability Claims\n\n"
            "• SI 01140.206--Electronic Financial Institution Verification\n\n"
            "• SI 01110.600 —First-of-the-Month (FOM) Rule\n\n"
            "• SI 00810.410Infrequent or Irregular Income Exclusion\n\n"
            "• SI 00502.400 through SI 00502.500 Notices\n\n"
            "• SI 00830.320 , Form SSA-L1103-U3, Request for Information\n\n"
            "• SI 01130.611 Payments Under ZRBG (“Ghetto Pension” Law)\n\n"
            "• SI 00830.622 Effect of COVID-19 Assistance\n\n"
            "• Presence in the United States, SI 00501.410 .",
            MANUAL,
            REFS_HEADING,
            "reference_list",
            9,
        ),
        (GEORGIA_HEADER, STATE_MANUAL, GEORGIA_HEADING, "document_header", 1),
        (AUTHORITY, AL_REGULATION, NOTES, "authority_note", 1),
        (
            AUTHORITY.split("\n\n", 1)[1],
            "us-al/regulation/660-4/7/15/block-2",
            NOTES,
            "authority_note",
            1,
        ),
        (
            "Statutory Authority: Southeast Region Office, Food and Nutrition "
            "Service Interpretation; Code of Ala. 1975 , § 38-2-6 .",
            AL_REGULATION,
            NOTES,
            "authority_note",
            1,
        ),
        (
            "Statutory Authority: 7 C.F.R. 273.21(K),(K)(i),(K)(ii) ; Code of "
            "Ala. 1975 , § 38-2-6 .",
            AL_REGULATION,
            NOTES,
            "authority_note",
            1,
        ),
    ],
)
def test_each_form_is_a_positive_whole_unit_proof(
    source, citation, heading, kind, items
):
    proof = _prove(source, citation, heading)
    assert proof is not None and (proof.kind, proof.items) == (kind, items)
    assert proof.kind in NON_COMPUTATIONAL_KINDS


@pytest.mark.parametrize(
    ("source", "heading"),
    [
        # Without the corpus heading only a blank page is ever proven.
        (REFERENCES, None),
        (GEORGIA_HEADER, None),
        (AUTHORITY, None),
        # The heading must name the role the text has.
        (REFERENCES, "D. Policy"),
        (REFERENCES, "Page 4"),
        (AUTHORITY, "D. References"),
        (GEORGIA_HEADER, "Appendix B Administrative Disqualification Hearings"),
    ],
)
def test_the_corpus_heading_is_part_of_every_titled_proof(source, heading):
    citation = AL_REGULATION if source is AUTHORITY else MANUAL
    assert _prove(source, citation, heading) is None


# The independent review's inputs, and more in every form. Each states a rule
# with no number, so only the structural proof stands between it and a pass.
_REVIEW_INPUTS = [
    ("• SI 00502.100 - Households that reside in the State are eligible", None),
    (
        "• SI 00502.100 - Benefits are denied to any applicant who refuses to "
        "cooperate",
        None,
    ),
    ("• SI 00502.100 - Notices. Benefits are denied to any applicant.", REFS_HEADING),
    (
        "• SI 00502.100 - Households that reside in the State are eligible. The "
        "household must reapply.",
        REFS_HEADING,
    ),
    (
        "Chapter 11 ............ 2 Households residing in the State are eligible "
        "............ 2 11000 Students are ineligible unless employed .......... 2 "
        "11100 Age ......... 3",
        None,
    ),
    (
        "Chapter 11 ............ 2 11000 Students are ineligible unless employed "
        ".......... 2 11100 Age ......... 3 11200 Residence ...... 3",
        REFS_HEADING,
    ),
    (
        GEORGIA_HEADER.replace(
            "Financial Standards Overview", "Students are ineligible unless they work"
        ),
        GEORGIA_HEADING,
    ),
    (
        GEORGIA_HEADER.replace(
            "Financial Standards Overview", "Students Are Ineligible Unless Employed"
        ),
        GEORGIA_HEADING,
    ),
    (
        "Statutory Authority: Code of Ala. 1975, § 38-2-6; households that include "
        "a striker shall be denied benefits.",
        NOTES,
    ),
    ("Statutory Authority: 7 C.F.R. 273.1 ; the household is eligible .", NOTES),
    ("Statutory Authority: Food Stamp Act of 1977. Students are ineligible.", NOTES),
    ("Author: Jane Q. Example\n\nThe household is eligible.", NOTES),
    # A reference item with trailing text after its designator.
    ("• Notices, SI 00502.400 unless the household refuses", REFS_HEADING),
    (
        "• Notices, SI 00502.400\n\nA child who lives with a parent is eligible.",
        REFS_HEADING,
    ),
    (
        f"{HEADER}\n\nThis page left intentionally blank. The household is "
        f"eligible.\n\n{FOOTER}",
        None,
    ),
    (f"{HEADER}\n\nStudents are ineligible unless employed.\n\n{FOOTER}", None),
]


@pytest.mark.parametrize(("source", "heading"), _REVIEW_INPUTS)
def test_a_rule_without_a_number_has_no_proof(source, heading):
    citation = AL_REGULATION if "Statutory" in source or "Author" in source else MANUAL
    assert _prove(source, citation, heading) is None


@pytest.mark.parametrize(("source", "heading"), _REVIEW_INPUTS)
def test_the_gate_refuses_an_empty_module_for_those_inputs(source, heading):
    citation = AL_REGULATION if "Statutory" in source or "Author" in source else MANUAL
    analysis = _analysis(EMPTY, source, citation, heading)
    assert analysis.non_computational is None
    assert CHECK_NON_COMPUTATIONAL_UNPROVEN.id in _checks(analysis)


@pytest.mark.parametrize(
    "source",
    [
        # One dollar amount and a condition inside the page frame.
        f"{HEADER}\n\nA household with three members receives $500 each month "
        f"if its income is below the limit.\n\n{FOOTER}",
        # A blank-page notice followed by an operative sentence.
        f"{HEADER}\n\nThis page left intentionally blank.\n\nThe agency pays $25 "
        f"to each applicant age 60 or older.\n\n{FOOTER}",
        # A header followed by an operative sentence.
        GEORGIA_HEADER + "\n\nThe gross income limit is 130 percent of poverty.",
        # A definitions-only unit whose definition holds a threshold.
        "Definitions\n\nLow income means household income below 130 percent of "
        "the poverty line.",
        # A reference item whose title states an amount and a count.
        "• Pay $500 if the household has 3 members, SI 00502.100\n\n"
        "• General Development, SI 00502.110",
        # A reference list with one operative sentence among its items.
        "• General Development, SI 00502.110\n\n"
        "• A child who lives with a parent is eligible.",
        # A table of contents has no form at all.
        "11000 General ........ 2 11100 Age ......... 3 11200 Residence .... 4",
        # An authority note followed by an operative sentence, and a label
        # that names no source of law.
        AUTHORITY + "\n\nThe standard deduction is $198 per month.",
        "Statutory Authority: the household receives the full allowance.",
        # Narrative text with nothing to compute still has no structural proof.
        "The purpose of this chapter is to set forth the rules for hearings.",
        "",
    ],
)
@pytest.mark.parametrize("heading", [None, REFS_HEADING, NOTES, GEORGIA_HEADING])
def test_text_outside_the_grammar_has_no_proof(source, heading):
    assert _prove(source, MANUAL, heading) is None
    assert _prove(source, AL_REGULATION, heading) is None


def test_non_us_sources_have_no_proof():
    assert _prove(REFERENCES, FOREIGN, REFS_HEADING) is None
    assert _prove(BLANK, FOREIGN) is None


def test_empty_claim_is_no_rules_and_no_deferred_outputs():
    assert is_empty_module_claim({"format": "rulespec/v1", "rules": []})
    assert is_empty_module_claim({"format": "rulespec/v1", "module": {}})
    assert not is_empty_module_claim(
        {"rules": [], "module": {"deferred_outputs": [{"output": "x"}]}}
    )
    assert not is_empty_module_claim({"rules": [{"name": "x"}]})
    assert unit_outcome(gate_clean=True, content=EMPTY) == NON_COMPUTATIONAL
    assert unit_outcome(gate_clean=True, content=DEFERRAL) == "pass"
    assert unit_outcome(gate_clean=False, content=EMPTY) == "fail"


# -- the gate ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "citation", "heading", "kind"),
    [
        (BLANK, POLICY, None, "blank_page"),
        (REFERENCES, MANUAL, REFS_HEADING, "reference_list"),
        (GEORGIA_HEADER, STATE_MANUAL, GEORGIA_HEADING, "document_header"),
        (AUTHORITY, AL_REGULATION, NOTES, "authority_note"),
    ],
)
@pytest.mark.parametrize("content", [EMPTY, EMPTY_NO_STATUS])
def test_gate_accepts_a_proven_empty_claim_as_non_computational(
    content, source, citation, heading, kind
):
    analysis = _analysis(content, source, citation, heading)
    assert analysis.issues == ()
    assert analysis.non_computational is not None
    assert analysis.non_computational.kind == kind


@pytest.mark.parametrize(
    ("name", "source", "citation", "heading", "expected"),
    [
        (
            "one dollar amount and a condition",
            f"{HEADER}\n\nA household with three members receives $500 each month "
            f"if its income is below the limit.\n\n{FOOTER}",
            POLICY,
            None,
            {
                CHECK_NON_COMPUTATIONAL_UNPROVEN.id,
                "complete-source-unit:numeric-recall/value-unnamed",
            },
        ),
        (
            "a header followed by an operative sentence",
            GEORGIA_HEADER
            + "\n\nThe agency pays each applicant age 60 or older a payment of $25.",
            STATE_MANUAL,
            GEORGIA_HEADING,
            {
                CHECK_NON_COMPUTATIONAL_UNPROVEN.id,
                "complete-source-unit:numeric-recall/value-unnamed",
            },
        ),
        (
            "a definition that holds a threshold",
            "Definitions\n\nLow income means household income below 130 percent "
            "of the poverty line.",
            MANUAL,
            REFS_HEADING,
            {
                CHECK_NON_COMPUTATIONAL_UNPROVEN.id,
                "complete-source-unit:numeric-recall/value-unnamed",
            },
        ),
        (
            "a rule with no number",
            "Eligibility\n\nA child who lives with a parent is eligible for the "
            "program.",
            MANUAL,
            None,
            {CHECK_NON_COMPUTATIONAL_UNPROVEN.id},
        ),
        (
            "a reference item with an amount",
            "• Pay $500 if the household has 3 members, SI 00502.100\n\n"
            "• General Development, SI 00502.110",
            MANUAL,
            REFS_HEADING,
            {
                CHECK_NON_COMPUTATIONAL_UNPROVEN.id,
                "complete-source-unit:numeric-recall/value-unnamed",
            },
        ),
    ],
)
def test_gate_refuses_an_empty_claim_for_a_unit_that_states_a_rule(
    name, source, citation, heading, expected
):
    analysis = _analysis(EMPTY, source, citation, heading)
    assert analysis.non_computational is None, name
    assert expected <= _checks(analysis), (name, _checks(analysis))


def test_a_proof_never_releases_a_value_the_other_checks_demand():
    # A reference title with a number word is inside the title grammar, but
    # numeric recall still demands the amount, so the unit is not clean.
    source = (
        "• Income below one hundred thirty percent of poverty, SI 00502.100\n\n"
        "• Notices, SI 00502.400"
    )
    analysis = _analysis(EMPTY, source, MANUAL, REFS_HEADING)
    assert analysis.issues, "the stated percent must still be demanded"


def test_a_deferral_or_a_rule_is_not_an_empty_claim():
    source = "Eligibility\n\nA child who lives with a parent is eligible."
    deferral = _analysis(DEFERRAL, source, MANUAL)
    assert CHECK_NON_COMPUTATIONAL_UNPROVEN.id not in _checks(deferral)
    assert deferral.non_computational is None


def test_unproven_check_is_declared_blocking_and_staged():
    registry = load_checks()
    check = registry[CHECK_NON_COMPUTATIONAL_UNPROVEN.id]
    assert check.enforcement == "blocking" and check.gate == "ci"
    assert stage_for_check(check.id, gate=check.gate) == "structure"
    admission = registry[CHECK_NON_COMPUTATIONAL_ADMISSION.id]
    assert stage_for_check(admission.id, gate=admission.gate) == "out_of_encoder"


def test_the_pipeline_reads_the_unit_heading_from_the_bound_release():
    from axiom_encode.harness.non_computational import corpus_unit_heading

    assert corpus_unit_heading(MANUAL, None) is None
    assert corpus_unit_heading("", object()) is None


# -- navigation list -----------------------------------------------------------
#
# A unit that only points to its sibling units: a pointer lead-in and bulleted
# titles. The text grammar is one proof; the other is the bound release: every
# item names a sibling unit's corpus heading.

NAV_MANUAL = "us-zz/manual/agency/chapter/shelter-costs/block-4"
NAVIGATION = (
    "See the following for more information on the allowable shelter costs:\n\n"
    "\u25cf Rent\n\n"
    "\u25cf Property Taxes\n\n"
    "\u25cf Fuel and Lights\n\n"
    "\u25cf Repairs\n\n"
    "\u25cf Homeowner Insurance (HOI)"
)
NAV_SIBLINGS = (
    "Shelter Costs",
    "Policy",
    "Rent",
    "Property Taxes",
    "Fuel or Lights",
    "Repairs and Maintenance",
    "Homeowner Insurance (HOI)",
    "Verification",
)


def _nav(source, siblings=NAV_SIBLINGS, citation=NAV_MANUAL):
    return prove_non_computational(
        source,
        corpus_citation_path=citation,
        unit_heading="Allowable Shelter Cost Types",
        sibling_headings=siblings,
    )


@pytest.mark.parametrize(
    "source",
    [
        NAVIGATION,
        NAVIGATION.replace("\u25cf", "\u2022"),
        NAVIGATION.replace("See the following", "See any of the following").replace(
            "more information", "additional information"
        ),
        # A lead-in with no topic.
        "See the following for more information:\n\u25cf Rent\n\u25cf Repairs",
    ],
)
def test_a_navigation_list_of_sibling_titles_is_proven(source):
    proof = _nav(source)
    assert proof is not None and proof.kind == "navigation_list"
    assert proof.kind in NON_COMPUTATIONAL_KINDS
    assert proof.items == len([line for line in source.splitlines() if line][1:])


@pytest.mark.parametrize(
    ("name", "source"),
    [
        (
            "an item that states a rule",
            NAVIGATION.replace("Rent", "Rent is allowable when billed separately"),
        ),
        (
            "an item that states a number",
            NAVIGATION.replace("Repairs", "Repairs up to 50 dollars"),
        ),
        ("an item with an amount", NAVIGATION.replace("Repairs", "Repairs $50")),
        (
            "an item that ends a sentence",
            NAVIGATION.replace("Rent", "Rent is allowed."),
        ),
        (
            "an item that names no sibling unit",
            NAVIGATION.replace("Repairs", "Firewood"),
        ),
        (
            "a rule sentence after the list",
            NAVIGATION + "\n\nThe budgetary unit must verify each cost.",
        ),
        (
            "a rule sentence that is not bulleted",
            NAVIGATION + "\n\nRent",
        ),
        (
            "a list with no pointer lead-in",
            NAVIGATION.split("\n\n", 1)[1],
        ),
        (
            "a lead-in that states a condition",
            NAVIGATION.replace(
                "See the following for more information on the allowable shelter "
                "costs:",
                "The following shelter costs are allowable when billed separately:",
            ),
        ),
        (
            "a lead-in with a number",
            NAVIGATION.replace("allowable shelter costs", "3 shelter costs"),
        ),
        (
            "one item only",
            "See the following for more information:\n\n\u25cf Rent",
        ),
        (
            "a lead-in topic that states a condition",
            NAVIGATION.replace(
                "the allowable shelter costs",
                "households that are ineligible when gross income exceeds the limit",
            ),
        ),
        (
            "a lead-in topic with a date and a year",
            NAVIGATION.replace("the allowable shelter costs", "01/01/2024 2024"),
        ),
        (
            "a lead-in topic word that no heading has",
            NAVIGATION.replace("allowable shelter costs", "excluded shelter costs"),
        ),
        (
            "an item from the middle of a sibling heading",
            NAVIGATION.replace("Repairs", "Maintenance"),
        ),
        (
            "an item that reorders a sibling heading",
            NAVIGATION.replace("Property Taxes", "Taxes Property"),
        ),
        ("a duplicate item", NAVIGATION + "\n\n\u25cf Rent"),
        (
            "two items that name the same sibling",
            NAVIGATION + "\n\n\u25cf Repairs and Maintenance",
        ),
        ("an item that ends on a join", NAVIGATION.replace("Rent", "Rent and")),
        (
            "a conditional topic that ends on a join",
            NAVIGATION.replace(
                "the allowable shelter costs",
                "households ineligible when gross income exceeds the limit and",
            ),
        ),
        (
            "a conditional topic that opens with a join",
            NAVIGATION.replace(
                "the allowable shelter costs",
                "or households that must pay rent within ten days",
            ),
        ),
        (
            "a topic of function words only",
            NAVIGATION.replace("the allowable shelter costs", "the"),
        ),
        ("an item that opens with a join", NAVIGATION.replace("Rent", "or Rent")),
        (
            "a second list that states rules",
            NAVIGATION + "\n\nAny of the following costs are not allowable:\n\n"
            "\u25cf Late fees paid by the participant",
        ),
    ],
)
def test_a_navigation_list_with_rule_text_or_a_number_has_no_proof(name, source):
    assert _nav(source) is None, name


def test_a_navigation_list_needs_the_siblings_of_the_bound_release():
    assert _nav(NAVIGATION, siblings=None) is None
    assert _nav(NAVIGATION, siblings=()) is None
    # The unit's own heading or another parent's units prove nothing.
    assert _nav(NAVIGATION, siblings=("Rent", "Property Taxes")) is None
    assert _nav(NAVIGATION, citation=FOREIGN) is None


def test_an_item_that_is_a_whole_heading_keeps_its_sibling():
    source = (
        "See the following for more information:\n\u25cf Rent\n\u25cf Rent Payments"
    )
    proof = _nav(source, siblings=("Rent Payments", "Rent Deposits"))
    assert proof is not None and proof.items == 2


def test_siblings_are_loaded_only_for_a_navigation_shape():
    calls: list[int] = []

    def load():
        calls.append(1)
        return NAV_SIBLINGS

    assert _nav("Eligibility\n\nA child is eligible.", siblings=load) is None
    assert _nav(REFERENCES, siblings=load) is None
    assert calls == []
    proof = _nav(NAVIGATION, siblings=load)
    assert proof is not None and proof.kind == "navigation_list"
    assert calls == [1]


def test_the_bullet_recognizer_reads_a_black_circle():
    source = REFERENCES.replace("\u2022", "\u25cf")
    assert "\u25cf" in source
    proof = _prove(source, MANUAL, REFS_HEADING)
    assert proof is not None and (proof.kind, proof.items) == ("reference_list", 7)


def _nav_analysis(content, source, siblings=NAV_SIBLINGS):
    return analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=NAV_MANUAL,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        unit_heading="Allowable Shelter Cost Types",
        sibling_headings=siblings,
    )


def test_gate_accepts_a_navigation_list_as_non_computational():
    analysis = _nav_analysis(EMPTY, NAVIGATION)
    assert analysis.issues == ()
    assert analysis.non_computational is not None
    assert analysis.non_computational.kind == "navigation_list"


@pytest.mark.parametrize(
    ("source", "siblings", "expected"),
    [
        (
            NAVIGATION.replace("Rent", "Rent is allowable when billed separately"),
            NAV_SIBLINGS,
            {CHECK_NON_COMPUTATIONAL_UNPROVEN.id},
        ),
        (
            NAVIGATION.replace("Repairs", "Repairs up to 50 dollars"),
            NAV_SIBLINGS,
            {
                CHECK_NON_COMPUTATIONAL_UNPROVEN.id,
                "complete-source-unit:numeric-recall/value-unnamed",
            },
        ),
        (NAVIGATION, None, {CHECK_NON_COMPUTATIONAL_UNPROVEN.id}),
    ],
)
def test_gate_refuses_an_empty_claim_for_a_list_that_is_not_navigation(
    source, siblings, expected
):
    analysis = _nav_analysis(EMPTY, source, siblings)
    assert analysis.non_computational is None
    assert expected <= _checks(analysis), _checks(analysis)


def test_sibling_headings_come_from_the_units_under_the_same_parent(
    tmp_path, monkeypatch
):
    from axiom_encode import corpus_resolver
    from axiom_encode.harness.non_computational import corpus_sibling_headings
    from tests.test_corpus_resolver import _release, _write_rows, _write_selector

    version = "2026-01-01-nav"
    _write_selector(
        tmp_path,
        [{"jurisdiction": "us", "document_class": "manual", "version": version}],
    )
    parent = "us/manual/agency/chapter/shelter-costs"
    other = "us/manual/agency/chapter/medical-costs"
    rows = [
        {"citation_path": parent, "heading": "Shelter Costs", "body": None},
        {"citation_path": f"{parent}/block-1", "heading": "Rent", "body": "a"},
        {"citation_path": f"{parent}/block-2", "heading": "Own unit", "body": "b"},
        {"citation_path": f"{parent}/block-3", "heading": "Repairs", "body": "c"},
        # A container sibling: its heading counts, its child does not.
        {"citation_path": f"{parent}/section-9", "heading": "Utilities", "body": None},
        {
            "citation_path": f"{parent}/section-9/block-1",
            "heading": "Water",
            "body": "e",
        },
        {"citation_path": f"{other}/block-1", "heading": "Dental Care", "body": "d"},
    ]
    _write_rows(
        tmp_path,
        version,
        [{"id": f"row-{index}", **row} for index, row in enumerate(rows)],
        document_class="manual",
    )
    release = _release(tmp_path)
    assert corpus_sibling_headings(f"{parent}/block-2", release) == (
        "Rent",
        "Repairs",
        "Utilities",
    )
    assert corpus_sibling_headings(f"{parent}/block-2", None) == ()
    assert corpus_sibling_headings("", release) == ()

    def unreadable(*args, **kwargs):
        raise corpus_resolver.CorpusResolutionError("unreadable bucket")

    # No siblings for a document-level or a non-canonical path.
    assert corpus_sibling_headings("us/manual/agency", release) == ()
    assert corpus_sibling_headings(f"/{parent}/block-2", release) == ()
    assert corpus_sibling_headings(f"{parent}//block-2", release) == ()

    monkeypatch.setattr(corpus_resolver, "iter_active_local_corpus_rows", unreadable)
    assert corpus_sibling_headings(f"{parent}/block-2", release) == ()


# -- eval result and encode outcome --------------------------------------------


def _metrics(**overrides) -> ev.EvalArtifactMetrics:
    values = dict(
        compile_pass=True,
        compile_issues=[],
        ci_pass=True,
        ci_issues=[],
        embedded_source_present=False,
        grounded_numeric_count=0,
        ungrounded_numeric_count=0,
        grounding=[],
    )
    values.update(overrides)
    return ev.EvalArtifactMetrics(**values)


def test_eval_marks_a_clean_empty_claim_non_computational(tmp_path: Path):
    rulespec = tmp_path / "block-5.yaml"
    rulespec.write_text(EMPTY)
    metrics = _metrics()
    ev._record_non_computational_outcome(
        metrics,
        rulespec_file=rulespec,
        source_text=BLANK,
        source_citation_path=POLICY,
    )
    assert metrics.non_computational == {
        "outcome": NON_COMPUTATIONAL,
        "kind": "blank_page",
        "items": 1,
    }
    assert ev._eval_artifact_validation_error(metrics) == NON_COMPUTATIONAL_ERROR
    refused = _metrics(ci_pass=False, ci_issues=["x"])
    ev._record_non_computational_outcome(
        refused,
        rulespec_file=rulespec,
        source_text=REFERENCES,
        source_citation_path=MANUAL,
    )
    assert refused.non_computational is None
    rules = tmp_path / "rules.yaml"
    rules.write_text("format: rulespec/v1\nrules:\n- name: x\n")
    passed = _metrics()
    ev._record_non_computational_outcome(
        passed, rulespec_file=rules, source_text=REFERENCES, source_citation_path=MANUAL
    )
    assert passed.non_computational is None
    assert ev._eval_artifact_validation_error(passed) is None


def test_record_fails_closed_without_a_proof():
    record = non_computational_record(
        EMPTY, "Some narrative.", corpus_citation_path=MANUAL
    )
    assert record == {"outcome": NON_COMPUTATIONAL, "kind": None, "items": 0}
    assert (
        non_computational_record(DEFERRAL, REFERENCES, corpus_citation_path=MANUAL)
        is None
    )


def _non_computational_result(tmp_path: Path) -> SimpleNamespace:
    rulespec = tmp_path / "block-5.yaml"
    rulespec.write_text(EMPTY)
    return SimpleNamespace(
        success=False,
        error=NON_COMPUTATIONAL_ERROR,
        output_file=str(rulespec),
        metrics=_metrics(
            non_computational={
                "outcome": NON_COMPUTATIONAL,
                "kind": "blank_page",
                "items": 1,
            }
        ),
    )


def test_encode_outcome_is_its_own_status_and_never_retried(tmp_path: Path):
    result = _non_computational_result(tmp_path)
    outcome = cli._initial_encode_outcome(result, apply_requested=False)
    assert outcome["status"] == NON_COMPUTATIONAL_STATUS
    assert outcome["outcome"] == NON_COMPUTATIONAL
    assert outcome["final_success"] is False
    assert outcome["standalone_validation_success"] is True
    assert outcome["non_computational"]["kind"] == "blank_page"
    assert "validation_failure_counts" not in outcome
    # Not a validator rejection: the encode loop does not retry or escalate.
    assert cli._encode_attempt_was_validator_rejected(result, outcome) is False
    assert cli._can_attempt_apply(result) is False
    event = _apply_event_from_outcome(outcome)
    assert event["status"].value == "skipped"
    assert event["reason_code"] == NON_COMPUTATIONAL
    assert event["attrs"]["non_computational"]["kind"] == "blank_page"


def test_a_refusal_is_not_non_computational():
    result = SimpleNamespace(
        success=False,
        error="Generated RuleSpec failed CI validation",
        metrics=_metrics(ci_pass=False),
    )
    assert cli._encode_result_non_computational(result) is None
    passed = SimpleNamespace(success=True, error=None, metrics=_metrics())
    assert cli._encode_result_non_computational(passed) is None


# -- eval board and EncodeBench ------------------------------------------------


def _row(**overrides) -> dict:
    metrics = {
        "compile_pass": True,
        "ci_pass": True,
        "ungrounded_numeric_count": 0,
        "non_computational": {"outcome": NON_COMPUTATIONAL, "kind": "blank_page"},
    }
    row = {
        "success": False,
        "error": NON_COMPUTATIONAL_ERROR,
        "failure_kind": NON_COMPUTATIONAL,
        "timed_out": False,
        "metrics": metrics,
    }
    row.update(overrides)
    return row


def test_board_never_counts_non_computational_as_a_pass_or_a_failure():
    row = _row()
    assert eval_board.result_is_non_computational(row)
    assert eval_board.result_gate_pass(row) is False
    cell = eval_board._cell_for_result(row)
    assert cell.state == NON_COMPUTATIONAL
    passing = _row(success=True, error=None, failure_kind=None)
    passing["metrics"] = {**passing["metrics"], "non_computational": None}
    assert eval_board.result_gate_pass(passing) is True


def test_encodebench_rates_leave_non_computational_rows_out():
    rows = [
        {"unit": "a", "gate_pass": True, "stage_infra": "pass"},
        {"unit": "b", "gate_pass": False, "stage_infra": "pass"},
        {
            "unit": "c",
            "gate_pass": False,
            "non_computational": True,
            "stage_infra": "pass",
        },
    ]
    (cell,) = report.slice_rates(rows, (), "gate_pass", min_n=1)
    assert (cell.successes, cell.n) == (1, 2)
    shares = report.stage_shares(rows, ())
    assert sum(next(iter(shares.values())).values()) == 1
    assert _first_failed({"non_computational": True, "gate_pass": False}) is None
    assert QUEUE_OUTCOME_CLASSES[NON_COMPUTATIONAL] == "attempt"
    assert NON_COMPUTATIONAL in EXCLUDED_STATES
    assert Cell(NON_COMPUTATIONAL).state in EXCLUDED_STATES


def test_queue_fact_row_is_non_computational_not_gate_pass():
    from axiom_encode.harness.encodebench_facts import queue_fact
    from axiom_encode.harness.encodebench_tags import compute_tags

    record = {
        "schema": "axiom-encode-bulk/attempt/v1",
        "run_name": "q1",
        "citation": MANUAL,
        "attempt": 1,
        "outcome": NON_COMPUTATIONAL,
        "status": NON_COMPUTATIONAL_STATUS,
        "compile": "yes",
        "ci": "yes",
        "validation_failure_counts": {},
    }
    row = queue_fact(record, compute_tags(MANUAL, "Notices.", programs=["snap"]))
    assert row["outcome"] == NON_COMPUTATIONAL
    assert row["non_computational"] is True
    assert row["gate_pass"] is False
    assert report.metric_gate_pass(row) is None


# -- admission -----------------------------------------------------------------


def test_admission_refuses_an_empty_module_and_admits_rules_or_deferrals():
    refusal = non_computational_admission_refusal(EMPTY.encode())
    assert refusal is not None and CHECK_NON_COMPUTATIONAL_ADMISSION.id in refusal
    assert non_computational_admission_refusal(EMPTY_NO_STATUS) is not None
    assert non_computational_admission_refusal(DEFERRAL) is None
    assert (
        non_computational_admission_refusal("format: rulespec/v1\nrules:\n- name: x\n")
        is None
    )


def test_promotion_refuses_a_non_computational_unit_before_validation(tmp_path: Path):
    relative = Path("us/manual/ssa/poms/si/00502.120/block-5.yaml")
    with pytest.raises(ValueError, match="non-computational-module"):
        cli._validate_reviewed_candidate_unit(
            repo_path=tmp_path,
            citation=MANUAL,
            rulespec_relative=relative,
            companion_relative=relative.with_name("block-5.test.yaml"),
            before={relative: EMPTY.encode()},
            local_corpus_release=None,
            axiom_rules_path=tmp_path,
            axiom_compose_path=None,
            dependency_roots=(),
        )


def test_review_record_refuses_a_non_computational_unit(tmp_path: Path):
    from axiom_encode.prepare_signed_backfill import citation_rulespec_path

    repo = tmp_path / "rulespec-us"
    relative = Path(citation_rulespec_path(MANUAL))
    module = repo / relative
    module.parent.mkdir(parents=True)
    module.write_text(EMPTY)
    module.with_name(relative.name[: -len(".yaml")] + ".test.yaml").write_text("[]\n")
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
    }
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "c"]):
        subprocess.run(["git", "-C", str(repo), *command], check=True, env=env)
    with pytest.raises(ValueError, match="non-computational-module"):
        cli._review_record_unit_bytes(repo, MANUAL)


# -- zero-rule modules do not land (owner decision 2026-12-09) -----------------

WITH_RULE = "format: rulespec/v1\nrules:\n- name: x\n"


def test_zero_rule_admission_refuses_deferral_only_with_its_own_reason():
    refusal = zero_rule_admission_refusal(DEFERRAL)
    assert refusal is not None
    assert refusal.startswith(f"[{CHECK_ZERO_RULE_DEFERRED_ONLY_ADMISSION.id}] ")
    assert CHECK_NON_COMPUTATIONAL_ADMISSION.id not in refusal
    assert zero_rule_admission_refusal(DEFERRAL.encode()) == refusal
    # An empty claim keeps the non_computational reason.
    empty = zero_rule_admission_refusal(EMPTY.encode())
    assert empty == non_computational_admission_refusal(EMPTY.encode())
    # A module with a rule, with or without deferrals, is admitted.
    assert zero_rule_admission_refusal(WITH_RULE) is None
    assert (
        zero_rule_admission_refusal(
            "format: rulespec/v1\nmodule:\n  deferred_outputs:\n"
            "  - output: y\n    reason: needs section 7873\nrules:\n- name: x\n"
        )
        is None
    )
    # Not RuleSpec, or unreadable: left to the checks that read the module.
    assert zero_rule_admission_refusal("rules: []\n") is None
    deferral_body = DEFERRAL.split("\n", 1)[1]
    assert zero_rule_admission_refusal(deferral_body) is None
    assert zero_rule_admission_refusal("format: rulespec/v2\n" + deferral_body) is None
    assert zero_rule_admission_refusal(b"\xff\xfe") is None
    assert zero_rule_admission_refusal("format: rulespec/v1\nrules: [\n") is None


def test_deferral_only_counts_are_unchanged_by_the_admission_rule():
    # The queue's and EncodeBench's bucket: still deferred_only, not fail.
    assert rescored_outcome(
        DEFERRAL, "", recorded_pass=True, corpus_citation_path=MANUAL
    ) == ("deferred_only", None)


@pytest.mark.parametrize("replacement_baseline", [None, "rules", "deferral"])
def test_promotion_refuses_a_deferral_only_unit_new_or_replacement(
    tmp_path: Path, replacement_baseline
):
    """A new deferral-only module, one that replaces a module with rules, and
    one that replaces another deferral-only module (a new signing of a
    zero-rule module) are all refused before validation."""

    relative = Path("us/manual/ssa/poms/si/00502.120/block-5.yaml")
    baseline_root = None
    if replacement_baseline is not None:
        baseline_root = tmp_path / "base"
        base_module = baseline_root / relative
        base_module.parent.mkdir(parents=True)
        base_module.write_text(
            WITH_RULE if replacement_baseline == "rules" else DEFERRAL
        )
    kwargs = (
        {} if baseline_root is None else {"replacement_baseline_root": baseline_root}
    )
    with pytest.raises(ValueError, match=r"zero-rule-module/deferred-only"):
        cli._validate_reviewed_candidate_unit(
            repo_path=tmp_path,
            citation=MANUAL,
            rulespec_relative=relative,
            companion_relative=relative.with_name("block-5.test.yaml"),
            before={relative: DEFERRAL.encode()},
            local_corpus_release=None,
            axiom_rules_path=tmp_path,
            axiom_compose_path=None,
            dependency_roots=(),
            **kwargs,
        )


def _committed_unit(tmp_path: Path, content: str) -> Path:
    from axiom_encode.prepare_signed_backfill import citation_rulespec_path

    repo = tmp_path / "rulespec-us"
    relative = Path(citation_rulespec_path(MANUAL))
    module = repo / relative
    module.parent.mkdir(parents=True)
    module.write_text(content)
    module.with_name(relative.name[: -len(".yaml")] + ".test.yaml").write_text("[]\n")
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "PATH": "/usr/bin:/bin:/opt/homebrew/bin",
    }
    for command in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "c"]):
        subprocess.run(["git", "-C", str(repo), *command], check=True, env=env)
    return repo


def test_review_record_refuses_a_deferral_only_unit(tmp_path: Path):
    repo = _committed_unit(tmp_path, DEFERRAL)
    with pytest.raises(ValueError, match=r"zero-rule-module/deferred-only"):
        cli._review_record_unit_bytes(repo, MANUAL)


def test_review_record_reads_a_unit_with_a_rule(tmp_path: Path):
    repo = _committed_unit(tmp_path, WITH_RULE)
    citation, _relative, rulespec, _companion, _head = cli._review_record_unit_bytes(
        repo, MANUAL
    )
    assert citation == MANUAL and rulespec == WITH_RULE.encode()


def test_apply_refusal_reads_the_candidate_bytes(tmp_path: Path):
    module = tmp_path / "m.yaml"
    module.write_text(DEFERRAL)
    result = SimpleNamespace(success=True, error=None, output_file=str(module))
    refusal = cli._encode_apply_non_computational_refusal(result)
    assert refusal is not None and "zero-rule-module/deferred-only" in refusal
    module.write_text(WITH_RULE)
    assert cli._encode_apply_non_computational_refusal(result) is None


# -- local A/B attempt records --------------------------------------------------


def _local_non_computational_record(error="non_computational:reference_list"):
    from tests.test_encodebench_local_ab import _record

    record = _record(1, outcome=True)
    record["exit"] = {
        "status": NON_COMPUTATIONAL,
        "code": 1,
        "error": error,
        "infra_kind": None,
    }
    return record


def test_local_record_has_a_typed_non_computational_exit(tmp_path: Path):
    from axiom_encode.harness.encodebench_local_ab import (
        local_attempt_facts,
        local_cell,
        read_local_run,
        unit_cell,
        validate_local_attempt,
    )
    from tests.test_encodebench_local_ab import _tag, _write

    record = _local_non_computational_record()
    validate_local_attempt(record)
    assert local_cell(record).state == NON_COMPUTATIONAL
    assert unit_cell([record], budget=3).state == NON_COMPUTATIONAL
    [row] = local_attempt_facts(
        read_local_run(_write(tmp_path, "r.json", [record])), _tag
    )
    assert row["outcome"] == NON_COMPUTATIONAL and row["non_computational"] is True
    assert row["gate_pass"] is False and row["first_failed_stage"] is None
    for bad in (
        None,
        "non_computational:",
        "non_computational:narrative",
        "blank_page",
    ):
        with pytest.raises(Exception, match="exit.error"):
            validate_local_attempt(_local_non_computational_record(bad))
    unclean = _local_non_computational_record()
    unclean["validation"] = {**unclean["validation"], "ci_pass": False}
    with pytest.raises(Exception, match="non_computational"):
        validate_local_attempt(unclean)


def test_synced_run_is_not_a_run_with_issues():
    from axiom_encode.supabase_sync import _run_has_issues

    run = SimpleNamespace(
        outcome={
            "status": NON_COMPUTATIONAL_STATUS,
            "outcome": NON_COMPUTATIONAL,
            "final_success": False,
        },
        iterations=[],
        review_results=None,
    )
    assert _run_has_issues(run) is False
    run.outcome = {"status": "standalone_failed", "final_success": False}
    assert _run_has_issues(run) is True


def test_board_fold_counts_non_computational_apart_from_every_rate(tmp_path: Path):
    from tests.test_eval_board import (
        CASE_IDENTITIES,
        _payload,
        _result,
        _write_payload,
    )
    from tests.test_eval_board import (
        _metrics as board_metrics,
    )

    metrics = {
        **board_metrics(),
        "non_computational": {"outcome": NON_COMPUTATIONAL, "kind": "blank_page"},
    }
    results = [
        _result("terra", CASE_IDENTITIES[0]),
        _result(
            "terra",
            CASE_IDENTITIES[1],
            success=False,
            error=NON_COMPUTATIONAL_ERROR,
            failure_kind=NON_COMPUTATIONAL,
            metrics=metrics,
        ),
        _result("terra", CASE_IDENTITIES[2]),
    ]
    path = _write_payload(
        tmp_path, "r.json", _payload([("terra", "codex", "gpt-5.6-terra")], results)
    )
    (stats,) = eval_board.fold_eval_board([path]).runners
    assert stats.non_computational_count == 1
    assert (stats.gate_pass_count, stats.cases_run) == (2, 2)
    assert stats.gate_pass_rate == 1.0


def test_a_success_row_with_a_non_computational_record_is_not_a_pass():
    row = _row(success=True, error=None, failure_kind=None)
    assert eval_board.result_gate_pass(row) is False


def test_deferral_only_rows_are_not_rule_passes():
    rows = [
        {"unit": "a", "gate_pass": True, "stage_infra": "pass"},
        {
            "unit": "b",
            "gate_pass": True,
            "deferred_module": True,
            "stage_infra": "pass",
        },
    ]
    (cell,) = report.slice_rates(rows, (), "gate_pass", min_n=1)
    assert (cell.successes, cell.n) == (1, 1)
    ops = report.ops_summary_row(rows, suite="s", arm="a", min_n=1)
    assert (ops["gate_passes"], ops["deferred_only"]) == (1, 1)


@pytest.mark.parametrize(
    ("content", "source", "heading", "recorded", "expected"),
    [
        ("format: rulespec/v1\nrules:\n- name: x\n", "", None, True, ("pass", None)),
        (DEFERRAL, "", None, True, ("deferred_only", None)),
        (EMPTY, BLANK, None, True, (NON_COMPUTATIONAL, "blank_page")),
        (
            EMPTY,
            "A child who lives with a parent is eligible.",
            None,
            True,
            ("fail", None),
        ),
        (EMPTY, BLANK, None, False, ("fail", None)),
    ],
)
def test_rescore_of_stored_results(content, source, heading, recorded, expected):
    from axiom_encode.harness.non_computational import rescored_outcome

    assert (
        rescored_outcome(
            content,
            source,
            recorded_pass=recorded,
            corpus_citation_path=POLICY,
            unit_heading=heading,
        )
        == expected
    )


# -- deferral-only modules: validated, never an encoded rule -------------------


def test_eval_marks_a_clean_deferral_only_module(tmp_path: Path):
    deferral = tmp_path / "d.yaml"
    deferral.write_text(DEFERRAL)
    metrics = _metrics()
    ev._record_deferred_only_outcome(metrics, rulespec_file=deferral)
    assert metrics.deferred_only is True
    # Still a validation success: it may apply through the deferral lane.
    assert ev._eval_artifact_validation_error(metrics) is None
    refused = _metrics(ci_pass=False, ci_issues=["x"])
    ev._record_deferred_only_outcome(refused, rulespec_file=deferral)
    assert refused.deferred_only is False
    rules = tmp_path / "r.yaml"
    rules.write_text("format: rulespec/v1\nrules:\n- name: x\n")
    with_rule = _metrics()
    ev._record_deferred_only_outcome(with_rule, rulespec_file=rules)
    assert with_rule.deferred_only is False


def _deferral_row(**overrides) -> dict:
    row = {
        "success": True,
        "error": None,
        "failure_kind": None,
        "timed_out": False,
        "metrics": {
            "compile_pass": True,
            "ci_pass": True,
            "ungrounded_numeric_count": 0,
            "source_numeric_occurrence_count": 0,
            "missing_source_numeric_occurrence_count": 0,
            "deferred_only": True,
        },
    }
    row.update(overrides)
    return row


def test_board_and_facts_never_count_a_deferral_only_module_as_a_rule_pass():
    from axiom_encode.harness.encodebench_facts import eval_result_fact
    from axiom_encode.harness.encodebench_tags import compute_tags

    row = _deferral_row()
    assert eval_board.result_is_deferred_only(row)
    assert eval_board.result_gate_pass(row) is False
    assert eval_board._cell_for_result(row).state == "deferred_only"
    fact = eval_result_fact(
        {
            **row,
            "citation": MANUAL,
            "runner": "r",
            "backend": "codex",
            "model": "m",
            "output_file": "/eval/r/1.yaml",
            "generated_output_sha256": "d0" * 32,
        },
        lambda citation, result: compute_tags(citation, "Notices.", programs=["snap"]),
        run="run",
        input_name="local",
        encoder_version="v",
        encoder_commit="c",
        corpus_ref="x",
        skip_reviewers=True,
    )
    assert fact["outcome"] == "deferred_only" and fact["deferred_module"] is True
    assert fact["gate_pass"] is False and fact["first_failed_stage"] is None
    assert report.metric_gate_pass(fact) is None
    assert "deferred_only" in EXCLUDED_STATES
    assert QUEUE_OUTCOME_CLASSES["deferred_only"] == "attempt"


def test_board_fold_counts_deferral_only_apart(tmp_path: Path):
    from tests.test_eval_board import (
        CASE_IDENTITIES,
        _payload,
        _result,
        _write_payload,
    )
    from tests.test_eval_board import _metrics as board_metrics

    results = [
        _result("terra", CASE_IDENTITIES[0]),
        _result(
            "terra",
            CASE_IDENTITIES[1],
            metrics={**board_metrics(), "deferred_only": True},
        ),
        _result("terra", CASE_IDENTITIES[2]),
    ]
    path = _write_payload(
        tmp_path, "r.json", _payload([("terra", "codex", "gpt-5.6-terra")], results)
    )
    (stats,) = eval_board.fold_eval_board([path]).runners
    assert stats.deferred_only_count == 1
    assert (stats.gate_pass_count, stats.cases_run) == (2, 2)


def test_encode_outcome_of_a_deferral_only_module(tmp_path: Path):
    result = SimpleNamespace(
        success=True, error=None, metrics=_metrics(deferred_only=True)
    )
    outcome = cli._initial_encode_outcome(result, apply_requested=False)
    assert outcome["status"] == "standalone_deferred_only"
    assert outcome["outcome"] == "deferred_only"
    # Not an error: exit 0, no retry.
    assert outcome["final_success"] is True
    assert cli._encode_attempt_was_validator_rejected(result, outcome) is False
    # The apply attempt starts; the admission refusal on the candidate bytes
    # (zero_rule_admission_refusal) stops it before review and signing.
    assert cli._can_attempt_apply(result) is True
    event = _apply_event_from_outcome(outcome)
    assert event["status"].value == "skipped"
    assert event["reason_code"] == "deferred_only"
    assert event["attrs"]["outcome"] == "deferred_only"
    applied = {**outcome, "status": "apply_applied", "final_success": True}
    applied_event = _apply_event_from_outcome(applied)
    assert applied_event["status"].value == "passed"
    assert applied_event["attrs"]["outcome"] == "deferred_only"


def test_synced_run_carries_the_outcome_bucket():
    from axiom_encode.harness.encoding_db import EncodingRun
    from axiom_encode.supabase_sync import encoding_run_payload

    run = EncodingRun(citation=MANUAL, agent_type="codex:encoder", agent_model="m")
    run.outcome = {
        "status": "standalone_deferred_only",
        "outcome": "deferred_only",
        "final_success": True,
    }
    payload = encoding_run_payload(run, "mock")
    assert payload["outcome"]["outcome"] == "deferred_only"
    assert payload["has_issues"] is False


def test_local_record_has_a_deferral_only_exit(tmp_path: Path):
    from axiom_encode.harness.encodebench_local_ab import (
        local_attempt_facts,
        local_cell,
        read_local_run,
        unit_cell,
        validate_local_attempt,
    )
    from tests.test_encodebench_local_ab import _record, _tag, _write

    record = _record(1, outcome=True)
    record["exit"] = {
        "status": "deferred_only",
        "code": 0,
        "error": None,
        "infra_kind": None,
    }
    validate_local_attempt(record)
    assert local_cell(record).state == "deferred_only"
    assert unit_cell([record], budget=3).state == "deferred_only"
    [row] = local_attempt_facts(
        read_local_run(_write(tmp_path, "r.json", [record])), _tag
    )
    assert row["deferred_module"] is True and row["gate_pass"] is False
    bad = _record(1, outcome=True)
    bad["exit"] = {
        "status": "deferred_only",
        "code": 1,
        "error": None,
        "infra_kind": None,
    }
    with pytest.raises(Exception, match="exit.code"):
        validate_local_attempt(bad)


def test_rescore_never_keeps_an_unreadable_module_as_a_pass():
    from axiom_encode.harness.non_computational import rescored_outcome

    for content in ("rules: [\n", "- not a mapping\n", ""):
        assert rescored_outcome(
            content, BLANK, recorded_pass=True, corpus_citation_path=POLICY
        ) == ("unreadable", None)


def test_the_rescore_script_reads_siblings_by_the_gate_rule():
    import importlib.util

    path = Path(__file__).resolve().parents[1] / "scripts" / "rescore_empty_modules.py"
    spec = importlib.util.spec_from_file_location("rescore_empty_modules", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    headings = {
        "us-zz/manual/agency": {"h": "Agency Manual"},
        "us-zz/manual/other": {"h": "Other Manual"},
        "us-zz/manual/agency/chapter": {"h": "Chapter"},
        f"{NAV_MANUAL.rpartition('/')[0]}/block-1": {"h": "Rent"},
        NAV_MANUAL: {"h": "Allowable Shelter Cost Types"},
        f"{NAV_MANUAL.rpartition('/')[0]}/block-9": {"h": "Repairs"},
    }
    assert module._sibling_headings(NAV_MANUAL, headings) == ("Rent", "Repairs")
    # A document-level path has no siblings, as in the gate.
    assert module._sibling_headings("us-zz/manual/agency", headings) == ()
