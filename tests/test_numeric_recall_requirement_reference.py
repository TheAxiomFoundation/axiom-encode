"""The number of a module-named requirement reference is not a rule value.

"Residents not meeting the seven-year residency requirement" names a status
whose test is stated elsewhere. A module that takes the status as one value
(`resident_not_meeting_seven_year_requirement`) is right, but numeric recall
demanded a named scalar for 7. `requirement_reference_discharges` discharges
the number only when the source phrase is a definite `the N-<word> ...
requirement`, the sentence holds no other number, and the module names the
compound and the head noun. An operative number keeps its demand.

All source text here is synthetic.
"""

from __future__ import annotations

import functools
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.evals import evaluate_artifact
from axiom_encode.harness.numeric_recall_requirement_references import (
    requirement_reference_discharges,
)
from axiom_encode.harness.validator_pipeline import (
    ValidationResult,
    ValidatorPipeline,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)
from tests.scaling import assert_linear_growth, lowest_work
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_provision,
)

MANUAL = "us-zz/manual/agency/handbook/sanctions/block-2"
PROFILES = ("legacy", "en-US")
STATUS = "resident_not_meeting_seven_year_requirement"
REFERENCE = (
    "Income is prorated for a participant with any of the following statuses:"
    "\n\nRefugees\n\nPermanent residents who are not meeting the seven-year "
    "residency requirement\n\nParolees"
)


def module(
    *literals: str,
    scalars: tuple[float, ...] = (),
    extra_rules: tuple[dict, ...] = (),
    input_names: tuple[str, ...] = (),
) -> str:
    condition = " or ".join(f'status == "{literal}"' for literal in literals)
    rules = [
        {
            "name": "income_prorated",
            "kind": "derived",
            "entity": "Person",
            "dtype": "Judgment",
            "period": "Month",
            "versions": [
                {"effective_from": "2026-01-01", "formula": condition or "true"}
            ],
        }
    ]
    rules.extend(
        {"name": f"supplied_{index}", "versions": [{"formula": value}]}
        for index, value in enumerate(scalars)
    )
    rules.extend(extra_rules)
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {},
            "inputs": [
                {
                    "name": name,
                    "entity": "Person",
                    "dtype": "String" if name == "status" else "Judgment",
                    "period": "Month",
                }
                for name in ("status", *input_names)
            ],
            "rules": rules,
        }
    )


def analysis(
    source: str, content: str, profile: str = "legacy", citation: str = MANUAL
):
    return sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )


def demanded(
    source: str, content: str, profile: str = "legacy", citation: str = MANUAL
) -> set[float]:
    prefix = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "
    return {
        float(issue[len(prefix) :].split(" ", 1)[0])
        for issue in analysis(source, content, profile, citation).issues
        if issue.startswith(prefix)
    }


def occurrence_view(source: str, content: str | None) -> list[float]:
    return [
        occurrence.value
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=MANUAL,
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text,
                profile="legacy",
            ),
            rulespec_content=content,
        )
    ]


RELEASED = (
    (REFERENCE, module("refugee", STATUS)),
    # The module keeps the phrase's modifier, or the source's whole label.
    (REFERENCE, module("resident_not_meeting_seven_year_residency_requirement")),
    (
        REFERENCE,
        module(
            "Permanent residents who are not meeting the seven-year residency "
            "requirement"
        ),
    ),
    # A Judgment input that takes the requirement as one value.
    (
        REFERENCE,
        module(input_names=("meets_seven_year_residency_requirement",)),
    ),
    # Digits in the source, a number word in the module, and the reverse.
    (REFERENCE.replace("seven-year", "7-year"), module(STATUS)),
    (REFERENCE, module("resident_not_meeting_7_year_requirement")),
    # A hyphen of another shape, and a plural head noun.
    (REFERENCE.replace("seven-year", "seven‑year"), module(STATUS)),
    (
        REFERENCE.replace("requirement", "requirements"),
        module("resident_not_meeting_seven_year_requirements"),
    ),
)


@pytest.mark.parametrize("profile", PROFILES)
@pytest.mark.parametrize(("source", "content"), RELEASED)
def test_module_named_requirement_reference_is_not_demanded(source, content, profile):
    assert demanded(source, content, profile) == set()
    records = analysis(source, content, profile).numeric_recall_discharges
    if profile == "en-US" and "7-year" not in source:
        # This profile reads no number word: nothing to discharge.
        assert records == ()
        return
    assert [record["rule"] for record in records] == [labels.RULE_REQUIREMENT_REFERENCE]
    (record,) = records
    stripped = source.strip()
    assert record["text"] == stripped[slice(*record["matched"])]
    assert record["text"].lower().startswith("the ")
    assert record["text"].lower().endswith(("requirement", "requirements"))
    assert occurrence_view(source, content) == []


@pytest.mark.parametrize(("source", "content"), RELEASED)
def test_without_the_rule_the_number_is_demanded(source, content):
    # Mutant proof: the discharge alone releases the number.
    with patch.object(sc, "requirement_reference_discharges", return_value=()):
        assert demanded(source, content) == {7.0}
        assert occurrence_view(source, content) == [7.0]
    assert occurrence_view(source, None) == [7.0]


@pytest.mark.parametrize(
    ("source", "content", "values"),
    [
        # Operative numbers: no definite compound requirement phrase.
        ("A resident is prorated within 7 years of entry.", module(STATUS), {7.0}),
        ("A resident is prorated seven years after entry.", module(STATUS), {7.0}),
        (
            "A resident is prorated for the 7-year period after entry.",
            module("resident_in_seven_year_period"),
            {7.0},
        ),
        (
            REFERENCE.replace("the seven-year", "a seven-year"),
            module(STATUS),
            {7.0},
        ),
        (
            REFERENCE.replace("residency requirement", "residency limit"),
            module("resident_not_meeting_seven_year_residency_limit"),
            {7.0},
        ),
        # Another number in the same sentence.
        (
            REFERENCE.replace("requirement\n", "requirement and entered after 1996\n"),
            module(STATUS),
            {7.0, 1996.0},
        ),
        (
            REFERENCE.replace(
                "the seven-year residency requirement",
                "the seven-year residency requirement within 3 months",
            ),
            module(STATUS),
            {7.0, 3.0},
        ),
        # The same value elsewhere keeps its demand.
        (REFERENCE + "\n\nBenefits last 7 months.", module(STATUS), {7.0}),
        # The module does not name the compound and the head noun.
        (REFERENCE, module("resident_not_meeting_required_residency"), {7.0}),
        (REFERENCE, module("resident_not_meeting_residency_requirement"), {7.0}),
        (REFERENCE, module("resident_not_meeting_seven_year_period"), {7.0}),
        (REFERENCE, module("resident_not_meeting_six_year_requirement"), {7.0}),
        (REFERENCE, module("resident_not_meeting_seven_month_requirement"), {7.0}),
        # A word between the compound and the head that the phrase lacks.
        (REFERENCE, module("resident_not_meeting_seven_year_work_requirement"), {7.0}),
        (REFERENCE, module(), {7.0}),
        # A rule that carries the name computes the requirement: its number
        # is operative, so a rule name never names the phrase.
        (
            "Residents who are not meeting the seven-year residency requirement "
            "are ineligible for benefits.",
            module(
                extra_rules=(
                    {
                        "name": "meets_seven_year_residency_requirement",
                        "kind": "derived",
                        "entity": "Person",
                        "dtype": "Judgment",
                        "period": "Month",
                        "versions": [
                            {
                                "effective_from": "2026-01-01",
                                "formula": "years_resident >= required_years",
                            }
                        ],
                    },
                )
            ),
            {7.0},
        ),
        # An abbreviation period does not end the sentence.
        (
            "Residents not meeting the seven-year residency requirement under "
            "Sec. 402 are prorated.",
            module(STATUS),
            {7.0},  # recall reads 402 as a section locator
        ),
        # A function word joins two phrases.
        (
            REFERENCE.replace(
                "the seven-year residency requirement",
                "the seven-year period and requirement",
            ),
            module("seven_year_period_and_requirement"),
            {7.0},
        ),
    ],
)
def test_operative_or_unnamed_numbers_keep_their_demand(source, content, values):
    assert demanded(source, content) == values
    assert 7.0 in occurrence_view(source, content)


def test_a_named_scalar_still_covers_the_number():
    content = module("resident_not_meeting_required_residency", scalars=(7,))
    assert demanded(REFERENCE, content) == set()


def test_discharge_spans_only_the_number():
    (discharge,) = requirement_reference_discharges(
        REFERENCE, module(STATUS), corpus_citation_path=MANUAL
    )
    assert REFERENCE[slice(*discharge.span)] == "seven"
    assert (
        REFERENCE[slice(*discharge.matched)] == "the seven-year residency requirement"
    )


def test_unparsable_module_discharges_nothing():
    assert (
        requirement_reference_discharges(
            REFERENCE, "rules: [", corpus_citation_path=MANUAL
        )
        == ()
    )


def _eval_metrics(tmp_path: Path, source_text: str, literal: str):
    corpus_release = _write_test_corpus_provision(
        tmp_path, citation_path=MANUAL, body=source_text
    )
    rulespec_file = tmp_path / "policies" / "agency" / "handbook" / "block-2.yaml"
    rulespec_file.parent.mkdir(parents=True)
    rulespec_file.write_text(
        f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {MANUAL}
inputs:
  - name: status
    entity: Person
    dtype: String
    period: Month
rules:
  - name: income_prorated
    kind: derived
    entity: Person
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2026-01-01'
        formula: status == "{literal}"
"""
    )
    passed = ValidationResult("compile", True, issues=[])
    with (
        patch.object(ValidatorPipeline, "_run_compile_check", return_value=passed),
        patch.object(
            ValidatorPipeline,
            "_run_ci",
            return_value=ValidationResult("ci", True, issues=[]),
        ),
    ):
        return evaluate_artifact(
            rulespec_file=rulespec_file,
            policy_repo_root=_canonical_rulespec_content_root(tmp_path, "us-zz"),
            axiom_rules_path=Path("/tmp/axiom-rules-engine"),
            source_text=source_text,
            local_corpus_release=corpus_release,
            source_citation_path=MANUAL,
            require_complete_source_unit=True,
            skip_reviewers=True,
        )


def test_eval_occurrence_count_skips_the_named_reference(tmp_path):
    metrics = _eval_metrics(tmp_path, REFERENCE, STATUS)

    assert metrics.numeric_occurrence_issues == []
    assert metrics.source_numeric_occurrence_count == 0


def test_eval_occurrence_count_keeps_an_unnamed_reference(tmp_path):
    metrics = _eval_metrics(
        tmp_path, REFERENCE, "resident_not_meeting_required_residency"
    )

    assert any(
        issue.startswith("Source numeric value 7 appears 1 time(s)")
        for issue in metrics.numeric_occurrence_issues
    )


def test_non_us_units_are_not_read():
    content = module(STATUS)
    citation = "nz/regulation/agency/sanctions/2"
    assert demanded(
        REFERENCE.replace("seven-year", "7-year"), content, citation=citation
    ) == {7.0}
    assert (
        requirement_reference_discharges(
            REFERENCE, content, corpus_citation_path=citation
        )
        == ()
    )


def test_a_percent_compound_keeps_its_demand():
    source = (
        "Households not meeting the 130-percent gross income requirement are refused."
    )
    content = module("household_not_meeting_130_percent_gross_income_requirement")
    assert demanded(source, content) == {1.3}


def _long_source(blocks: int) -> str:
    return (
        "The agency reviews the case. "
        * 250
        + "Residents not meeting the seven-year residency requirement are "
        "prorated. "
    ) * blocks


def test_long_sources_scale_linearly():
    # Work, not seconds: instructions or CPU time of this process, the lowest
    # of several calls, with the collector off. A wait for a core does not
    # count, so a stalled runner does not fail this. Every block adds 251
    # sentence ends and one reference, so a scan of the text for each period
    # or for each reference grows 64-fold over 8-fold input, and linear work
    # grows 8-fold; the bound is 24-fold.
    content = module(STATUS)

    def work(blocks: int):
        source = _long_source(blocks)

        def check(discharges):
            assert len(discharges) == blocks

        return lowest_work(
            lambda: requirement_reference_discharges(
                source, content, corpus_citation_path=MANUAL
            ),
            check,
        )

    # The short step first, so a scan for each period fails within seconds;
    # a scan for each reference needs the longer step to pass the bound.
    assert_linear_growth(work(1), work(8), input_ratio=8)
    assert_linear_growth(work(4), work(32), input_ratio=8)
