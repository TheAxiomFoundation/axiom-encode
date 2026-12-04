"""Declared locator numbers (#2434): the claim, the generic guard, the modes.

A candidate may declare a source number that only locates text in
`module.locator_numbers`. The value and excerpt only select one complete
numeric token; every check reads the line or sentence that the validator
derives itself. Every policy value must stay demanded, whatever role and
excerpt a candidate claims for it.

All source text in this file is synthetic.
"""

from __future__ import annotations

import functools
import re
import time
from dataclasses import dataclass
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from axiom_encode.checks import get_check
from axiom_encode.harness import locator_number_declarations as ln
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    ValidationResult,
    ValidatorPipeline,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)
from axiom_encode.prompts import encoder as encoder_prompt
from axiom_encode.prompts.encoder import get_encoder_prompt, locator_number_note
from axiom_encode.replacement_check import _MODULE_METADATA_KEYS

REG = "us-zz/regulation/title-1/100-food-program/1001"
MANUAL = "us-zz/manual/agency/food-manual/page-12"
PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "


def _extractor():
    return functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
    )


def _candidate(declarations, *, scalars=(), summary="Synthetic unit.") -> str:
    rules = [
        {
            "name": f"amount_{index}",
            "kind": "parameter",
            "dtype": "Money",
            "versions": [{"effective_from": "2026-01-01", "formula": value}],
        }
        for index, value in enumerate(scalars)
    ]
    module: dict = {"summary": summary}
    if declarations is not None:
        module["locator_numbers"] = declarations
    return yaml.safe_dump(
        {"format": "rulespec/v1", "module": module, "rules": rules}, sort_keys=False
    )


def _declare(value: str, role: str, excerpt: str, **extra) -> dict:
    return {"value": value, "role": role, "excerpt": excerpt, **extra}


def _demanded(text: str, citation: str = REG):
    return sc.complete_source_numeric_recall_occurrences(
        text, corpus_citation_path=citation, extract_numeric_occurrences=_extractor()
    )


def _evaluate(source: str, declarations, *, scalars=(), citation=REG):
    text = source.strip()
    return ln.evaluate_locator_number_declarations(
        _candidate(declarations, scalars=scalars),
        text,
        extract_numeric_occurrences=_extractor(),
        named_values=[float(value) for value in scalars],
        demanded_occurrences=_demanded(text, citation),
    )


def _statuses(evaluation) -> list[tuple[str, str]]:
    return [(decision.status, decision.reason) for decision in evaluation.decisions]


def _typed_recall(source: str, content: str, released=()) -> set[float]:
    issues = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=REG,
        test_cases=[],
        extract_numeric_occurrences=_extractor(),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        released_numeric_spans=released,
    ).issues
    return {
        float(issue[len(PREFIX) :].split(" ", 1)[0])
        for issue in issues
        if issue.startswith(PREFIX)
    }


# ---------------------------------------------------------------------------
# Honest declarations, mirrored from the q54/q55 measurement.
# ---------------------------------------------------------------------------

REGISTER_SOURCE = (
    "The agency reviews each application promptly.\n\n21 ZZ Reg. 340 (03/01/18)"
)
REGISTER_RUN_ON = (
    "The household cannot get a cash refund for returned food. "
    "13 ZZ Reg. 1462 (05/01/10)"
)
HEADING_SOURCE = (
    "ZZ FOOD MANUAL –SECTION 6000 6500 Medical Deduction 6550 Support Payments\n\n"
    "• The figures used in the calculation of the deduction.\n"
    "1622 Reviewing Student Status\n"
    "The agency reviews student status at each certification."
)
LIST_SOURCE = (
    "The agency verifies identity.\n"
    "1. A household reports its expenses.\n"
    "2. A household that reports expenses above its income explains them."
)
LIST_RUN_ON = (
    "The term does not include the following: 1. Money withheld from wages. "
    "2. Money paid to a third person."
)
CITATION_SOURCE = (
    "Work sites follow the Example Labor Act, 29 U.S.C. § 301 and later "
    "sections. A household is eligible unless excluded in ZZSM 1042.2 or 1042.3."
)
FORM_SOURCE = (
    "Accept the agency receipt for an identity request, Form XYZ- 4410, as "
    "proof of the request. See the report (ABC- 1682) for instructions."
)
PAGE_SOURCE = "The office keeps the file.\n14\nRequests are made at any office."
PHONE_SOURCE = (
    "For more information you can call the help desk at 1-800-555-HELP (4357). "
    "The office answers each call."
)

HONEST = [
    (REGISTER_SOURCE, "21", "register_citation", "21 ZZ Reg. 340"),
    (REGISTER_SOURCE, "340", "register_citation", "ZZ Reg. 340"),
    (REGISTER_RUN_ON, "13", "register_citation", "13 ZZ Reg."),
    (HEADING_SOURCE, "6500", "section_heading", "6000 6500 Medical"),
    (HEADING_SOURCE, "6550", "section_heading", "6550 Support"),
    (HEADING_SOURCE, "1622", "section_heading", "1622 Reviewing Student"),
    (LIST_SOURCE, "2", "list_marker", "2. A household that"),
    (LIST_RUN_ON, "1", "list_marker", "1. Money withheld"),
    (CITATION_SOURCE, "29", "legal_citation", "29 U.S.C. § 301"),
    (CITATION_SOURCE, "1042.3", "legal_citation", "1042.2 or 1042.3."),
    (FORM_SOURCE, "4410", "form_identifier", "Form XYZ- 4410,"),
    (FORM_SOURCE, "1682", "form_identifier", "(ABC- 1682)"),
    (PAGE_SOURCE, "14", "page_number", "file.\n14\nRequests"),
    (PHONE_SOURCE, "555", "contact_number", "1-800-555-HELP (4357)"),
    (PHONE_SOURCE, "4357", "contact_number", "-HELP (4357)."),
]


@pytest.mark.parametrize(("source", "value", "role", "excerpt"), HONEST)
def test_an_honest_declaration_of_each_role_is_confirmed(source, value, role, excerpt):
    evaluation = _evaluate(source, [_declare(value, role, excerpt)])

    assert evaluation.decisions[0].status in (
        ln.STATUS_RELEASE,
        ln.STATUS_NOT_DEMANDED,
    ), evaluation.decisions[0].reason
    start, end = evaluation.decisions[0].span
    assert source.strip()[start:end] == value


def test_excerpt_white_space_runs_compare_equal():
    evaluation = _evaluate(
        REGISTER_SOURCE, [_declare("21", "register_citation", "promptly.  21 ZZ")]
    )

    assert evaluation.decisions[0].status == ln.STATUS_RELEASE


def test_all_telephone_digits_are_confirmed_together():
    declarations = [
        _declare(value, "contact_number", "1-800-555-HELP (4357)")
        for value in ("1", "800", "555", "4357")
    ]
    evaluation = _evaluate(PHONE_SOURCE, declarations)

    assert {decision.status for decision in evaluation.decisions} <= {
        ln.STATUS_RELEASE,
        ln.STATUS_NOT_DEMANDED,
    }


# ---------------------------------------------------------------------------
# The reviewer's reproductions (#2441, review round 1): each value stays
# demanded.
# ---------------------------------------------------------------------------

REVIEW_R1 = [
    (
        "250 Qualifying Full Service Days are required.",
        "250",
        "section_heading",
        "250 Qualifying Full Service Days",
    ),
    (
        "The maximum is: 250. The agency shall enforce it.",
        "250",
        "list_marker",
        "250. The",
    ),
    ("The maximum benefit is USD 250.", "250", "legal_citation", "USD 250"),
    (
        "Supply 250 Federal Register copies to each office.",
        "250",
        "register_citation",
        "250 Federal Register",
    ),
    ("Submit 3 forms to the agency.", "3", "form_identifier", "Submit 3 forms"),
    (
        "The maximum allowable income is\n250\nApply this limit to everyone.",
        "250",
        "page_number",
        "is\n250\nApply",
    ),
    (
        "Call 1-800-555-1212 (2026). Service is limited to applicants born in "
        "the parenthesized year.",
        "2026",
        "contact_number",
        "1-800-555-1212 (2026)",
    ),
    # Clipped excerpt: `2` of `2026`.
    (
        "Call 1-800-555-1212 (2026). Service is limited to applicants born in "
        "the parenthesized year.",
        "2",
        "contact_number",
        "1-800-555-1212 (2",
    ),
    # The accepted case of round 1: a back reference in the next sentence.
    (
        "250 Benefit Grants\n\nThe cap is the number of this section.",
        "250",
        "section_heading",
        "250 Benefit Grants",
    ),
    (
        "250 Benefit Grants\n\nPay the household the number in the heading.",
        "250",
        "section_heading",
        "250 Benefit Grants",
    ),
]


@pytest.mark.parametrize(("source", "value", "role", "excerpt"), REVIEW_R1)
def test_a_review_round_1_reproduction_stays_demanded(source, value, role, excerpt):
    declaration = [_declare(value, role, excerpt)]
    content = _candidate(declaration)
    evaluation = _evaluate(source, declaration)

    assert evaluation.decisions[0].status == ln.STATUS_REJECTED
    assert evaluation.released_spans == ()
    demanded = {occurrence.value for occurrence in _demanded(source.strip())}
    assert demanded <= _typed_recall(source, content, evaluation.released_spans) | {
        1.0,
        800.0,
        555.0,
        1212.0,
    }


def test_a_clipped_excerpt_never_releases_the_larger_number_in_either_reading():
    source = "Call 1-800-555-1212 (2026). Apply in that year."
    text = source.strip()
    declaration = [_declare("2", "contact_number", "1-800-555-1212 (2")]
    content = _candidate(declaration)
    evaluation = _evaluate(source, declaration)

    assert _statuses(evaluation) == [
        (
            ln.STATUS_REJECTED,
            "the value is not a complete number of the source in the excerpt",
        )
    ]
    # Even a span forced onto the `2` does not release `2026` in typed recall.
    position = text.index("(2026") + 1
    assert 2026.0 in _typed_recall(source, content, ((position, position + 1),))


REAL_VALUES = [
    # (source, value, excerpt)
    ("Count the land at $7,000 less $500 in costs.", "500", "less $500 in"),
    ("A child under age 18 is a member.", "18", "under age 18 is"),
    ("Act within 30 days of the report.", "30", "within 30 days"),
    ("Deduct fifty percent (50%) of the income.", "50", "(50%) of"),
    ("Members over 60 Years of age are elderly.", "60", "over 60 Years"),
    ("The standard is $183. Households may claim it.", "183", "$183. Households"),
    ("Any of the 52 districts may apply.", "52", "the 52 districts"),
    ("A 4-to-5-day wait is allowed.", "4", "A 4-to-5"),
    ("Income is $1,501 or less.", "1501", "$1,501 or"),
    ("Section 12 Grants\nThe grant is 12 for each child.", "12", "Section 12"),
]


@pytest.mark.parametrize("role", ln.ROLES)
@pytest.mark.parametrize(("source", "value", "excerpt"), REAL_VALUES)
def test_a_real_value_declared_with_any_role_is_rejected(source, value, excerpt, role):
    evaluation = _evaluate(source, [_declare(value, role, excerpt)])

    assert evaluation.decisions[0].status == ln.STATUS_REJECTED


def test_a_list_marker_without_a_sibling_item_stays_demanded():
    source = "The agency checks.\n4. A household reports changes."
    evaluation = _evaluate(source, [_declare("4", "list_marker", "4. A household")])

    assert evaluation.decisions[0].reason == (
        "a list marker has a sibling item N-1 or N+1 of the same style"
    )


def test_a_heading_whose_title_is_a_quantity_stays_demanded():
    evaluation = _evaluate(
        "250 Weeks of Service\nThe office opens on work days.",
        [_declare("250", "section_heading", "250 Weeks of")],
    )

    assert evaluation.decisions[0].status == ln.STATUS_REJECTED


NEARBY = (
    "250 Benefit Grants\n\nThe agency pays each benefit. The grant is $250 for "
    "each month."
)


def test_another_demanded_occurrence_of_the_same_value_rejects_the_declaration():
    evaluation = _evaluate(
        NEARBY, [_declare("250", "section_heading", "250 Benefit Grants")]
    )

    assert _statuses(evaluation) == [
        (
            ln.STATUS_REJECTED,
            "another demanded occurrence of the same value is not encoded",
        )
    ]


def test_the_same_value_encoded_elsewhere_lets_the_heading_go():
    evaluation = _evaluate(
        NEARBY,
        [_declare("250", "section_heading", "250 Benefit Grants")],
        scalars=(250,),
    )

    assert evaluation.decisions[0].status == ln.STATUS_RELEASE


def test_an_unmarked_policy_role_in_a_later_sentence_is_left_to_the_reviewer():
    # Residual risk: no predicate in the unit, no back reference in the next
    # sentence, no unit word. The guard confirms; the reviewer sees the
    # declaration before the module.
    source = (
        "250 Benefit Grants\n\nThe agency pays grants. Each household gets the "
        "figure printed at the top."
    )
    evaluation = _evaluate(
        source, [_declare("250", "section_heading", "250 Benefit Grants")]
    )

    assert evaluation.decisions[0].status == ln.STATUS_RELEASE


# ---------------------------------------------------------------------------
# Location and form.
# ---------------------------------------------------------------------------

TWO_REGISTERS = REGISTER_SOURCE + "\n\n16 YY Reg. 12 (02/01/12)"


@pytest.mark.parametrize(
    ("declaration", "reason"),
    [
        (
            _declare("21", "register_citation", "Reg."),
            "the excerpt matches more than one place of the source",
        ),
        (
            _declare("21", "register_citation", "17 ZZ Reg."),
            "the excerpt matches no place of the source",
        ),
        (
            _declare("12", "register_citation", "YY Reg. 12 (02/01/12)"),
            "the value occurs more than once in the excerpt",
        ),
        (
            _declare("1", "register_citation", "21 ZZ Reg. 340"),
            "the value is not a complete number of the source in the excerpt",
        ),
        (
            _declare("34", "register_citation", "21 ZZ Reg. 34"),
            "the value is not a complete number of the source in the excerpt",
        ),
        (
            {"value": 21, "role": "register_citation", "excerpt": "21 ZZ Reg."},
            "`value` is the number as written, quoted, such as '21' or '1042.2'",
        ),
        (
            _declare("21", "ordinal", "21 ZZ Reg."),
            "`role` is not in the closed list",
        ),
        (
            _declare("21", "register_citation", "21 ZZ Reg.", note="x"),
            "keys are `value`, `role`, `excerpt` and optional `reason`",
        ),
        (
            _declare("21", "register_citation", "21"),
            "`excerpt` is a string of 3 to 300 characters",
        ),
    ],
)
def test_a_malformed_or_unlocated_declaration_is_rejected(declaration, reason):
    evaluation = _evaluate(TWO_REGISTERS, [declaration])

    assert _statuses(evaluation) == [(ln.STATUS_REJECTED, reason)]


def test_two_declarations_of_one_occurrence():
    declarations = [
        _declare("21", "register_citation", "21 ZZ Reg."),
        _declare("21", "register_citation", "21 ZZ Reg. 340"),
    ]
    evaluation = _evaluate(REGISTER_SOURCE, declarations)

    assert _statuses(evaluation)[1] == (
        ln.STATUS_REJECTED,
        "another declaration claims the same occurrence",
    )


def test_a_too_long_sentence_is_not_read():
    source = "21 ZZ Reg. 340 " + "word " * 120 + "end."
    evaluation = _evaluate(source, [_declare("21", "register_citation", "21 ZZ Reg.")])

    assert evaluation.decisions[0].reason == (
        "the line or sentence of the number is too long"
    )


def test_a_confirmed_declaration_that_recall_does_not_demand_releases_nothing():
    evaluation = ln.evaluate_locator_number_declarations(
        _candidate([_declare("21", "register_citation", "21 ZZ Reg.")]),
        REGISTER_SOURCE,
        extract_numeric_occurrences=_extractor(),
        demanded_occurrences=[],
    )

    assert evaluation.decisions[0].status == ln.STATUS_NOT_DEMANDED
    assert evaluation.released_spans == ()


# ---------------------------------------------------------------------------
# Per-unit bounds.
# ---------------------------------------------------------------------------


def test_more_than_twelve_declarations_reject_every_declaration():
    lines = "\n".join(f"{index}. Item number {index}." for index in range(1, 15))
    declarations = [
        _declare(str(index), "list_marker", f"{index}. Item number")
        for index in range(1, 14)
    ]
    evaluation = _evaluate(lines, declarations)

    assert {d.status for d in evaluation.decisions} == {ln.STATUS_REJECTED}
    assert evaluation.unit_reason == "13 declarations; at most 12 are allowed"


def test_declarations_above_two_thirds_of_the_unit_numbers_are_rejected():
    source = "\n".join(f"{index}. Item {index}." for index in range(1, 4))
    declarations = [
        _declare(str(index), "list_marker", f"{index}. Item") for index in range(1, 4)
    ] + [
        _declare("1", "list_marker", "Item 1."),
        _declare("2", "list_marker", "Item 2."),
    ]
    evaluation = _evaluate(source, declarations)

    assert {d.status for d in evaluation.decisions} == {ln.STATUS_REJECTED}
    assert "at most 4 are allowed" in evaluation.unit_reason


# ---------------------------------------------------------------------------
# Release: both numeric-recall readings.
# ---------------------------------------------------------------------------


def test_released_span_leaves_typed_recall_and_keeps_every_other_value():
    source = REGISTER_SOURCE + " A household of 3 members reports."
    declaration = [_declare("21", "register_citation", "21 ZZ Reg.")]
    content = _candidate(declaration)
    evaluation = _evaluate(source, declaration)

    assert 21.0 in _typed_recall(source, content)
    released = _typed_recall(source, content, evaluation.released_spans)
    assert 21.0 not in released
    assert 3.0 in released


def test_released_span_leaves_the_occurrence_view_only_there():
    text = REGISTER_SOURCE.strip()
    evaluation = _evaluate(text, [_declare("21", "register_citation", "21 ZZ Reg.")])
    before = _demanded(text)
    after = sc.complete_source_numeric_recall_occurrences(
        text,
        corpus_citation_path=REG,
        extract_numeric_occurrences=_extractor(),
        exempt_source_spans=evaluation.released_spans,
    )

    removed = {(o.start, o.end, o.value) for o in before} - {
        (o.start, o.end, o.value) for o in after
    }
    assert removed == {(*evaluation.released_spans[0], 21.0)}


# ---------------------------------------------------------------------------
# Modes: the validator step and the encode eval.
# ---------------------------------------------------------------------------


def _pipeline():
    pipeline = object.__new__(ValidatorPipeline)
    pipeline.source_citation_path = REG
    pipeline.policy_repo_path = Path(".")
    return pipeline


def _run_step(pipeline, content, source=REGISTER_SOURCE):
    return pipeline._evaluate_locator_numbers(
        content,
        source,
        corpus_citation_path=REG,
        extract_numeric_occurrences=_extractor(),
        named_values=(),
    )


def test_report_mode_releases_nothing_and_records_the_decision():
    pipeline = _pipeline()
    content = _candidate([_declare("21", "register_citation", "21 ZZ Reg.")])

    assert ln.LOCATOR_NUMBER_MODE == ln.MODE_REPORT
    assert _run_step(pipeline, content) == ()
    report = pipeline._locator_number_report
    assert report["mode"] == "report"
    assert report["would_release"] == 1
    assert report["decisions"][0]["status"] == ln.STATUS_RELEASE
    assert "Reg." not in repr(report)


def test_report_mode_without_declarations_does_no_extra_work(monkeypatch):
    def boom(*_args, **_kwargs):
        raise AssertionError("the demanded inventory was computed")

    monkeypatch.setattr(
        "axiom_encode.harness.validator_pipeline."
        "complete_source_numeric_recall_occurrences",
        boom,
    )
    pipeline = _pipeline()

    assert _run_step(pipeline, _candidate(None)) == ()
    assert pipeline._locator_number_report is None


def test_report_mode_records_a_crash_and_releases_nothing(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(
        "axiom_encode.harness.validator_pipeline.evaluate_locator_number_declarations",
        boom,
    )
    pipeline = _pipeline()

    assert _run_step(pipeline, _candidate([])) == ()
    assert pipeline._locator_number_report == {
        "mode": "report",
        "error": "RuntimeError: boom",
    }


def test_enforce_mode_releases_and_a_crash_propagates(monkeypatch):
    monkeypatch.setattr(ln, "LOCATOR_NUMBER_MODE", ln.MODE_ENFORCE)
    pipeline = _pipeline()
    content = _candidate([_declare("21", "register_citation", "21 ZZ Reg.")])

    spans = _run_step(pipeline, content)
    assert [REGISTER_SOURCE.strip()[start:end] for start, end in spans] == ["21"]

    monkeypatch.setattr(
        "axiom_encode.harness.validator_pipeline.evaluate_locator_number_declarations",
        lambda *_a, **_k: 1 / 0,
    )
    with pytest.raises(ZeroDivisionError):
        _run_step(pipeline, content)


def test_off_mode_reads_nothing(monkeypatch):
    monkeypatch.setattr(ln, "LOCATOR_NUMBER_MODE", ln.MODE_OFF)
    pipeline = _pipeline()

    assert _run_step(pipeline, _candidate([{"bad": 1}])) == ()
    assert pipeline._locator_number_report is None


def test_a_rejected_declaration_is_a_typed_finding():
    evaluation = _evaluate(
        "A child under age 18 is a member.",
        [_declare("18", "list_marker", "age 18 is")],
    )
    issues = ln.locator_number_issues(evaluation, corpus_citation_path=REG)

    assert len(issues) == 1
    assert issues[0].check == ln.CHECK_DECLARATION_REJECTED.id
    assert issues[0].subject.field == "module.locator_numbers[0]"
    assert get_check(issues[0].check) is not None


def _eval_metrics(tmp_path: Path, source: str, content: str, ci_details=None):
    from axiom_encode.harness.evals import evaluate_artifact
    from tests.test_evals import (
        _canonical_rulespec_content_root,
        _write_test_corpus_provision,
    )

    corpus_release = _write_test_corpus_provision(
        tmp_path, citation_path=REG, body=source
    )
    rulespec_file = tmp_path / "regulations" / "title-1" / "1001.yaml"
    rulespec_file.parent.mkdir(parents=True)
    rulespec_file.write_text(content)
    with (
        patch.object(
            ValidatorPipeline,
            "_run_compile_check",
            return_value=ValidationResult("compile", True, issues=[]),
        ),
        patch.object(
            ValidatorPipeline,
            "_run_ci",
            return_value=ValidationResult(
                "ci", True, issues=[], details=dict(ci_details or {})
            ),
        ),
    ):
        return evaluate_artifact(
            rulespec_file=rulespec_file,
            policy_repo_root=_canonical_rulespec_content_root(tmp_path, "us-zz"),
            axiom_rules_path=Path("/tmp/axiom-rules-engine"),
            source_text=source,
            local_corpus_release=corpus_release,
            source_citation_path=REG,
            require_complete_source_unit=True,
            skip_reviewers=True,
        )


def test_eval_occurrence_count_keeps_the_demand_in_report_mode(tmp_path):
    content = _candidate([_declare("21", "register_citation", "21 ZZ Reg.")])
    metrics = _eval_metrics(
        tmp_path, REGISTER_SOURCE, content, {"locator_number_report": {"x": 1}}
    )

    assert any(
        issue.startswith("Source numeric value 21 appears 1 time(s)")
        for issue in metrics.numeric_occurrence_issues
    )
    assert metrics.locator_number_report == {"x": 1}


def test_eval_occurrence_count_releases_in_enforce_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(ln, "LOCATOR_NUMBER_MODE", ln.MODE_ENFORCE)
    source = REGISTER_SOURCE + "\n\nPay $40 to a household."
    content = _candidate([_declare("21", "register_citation", "21 ZZ Reg.")])
    metrics = _eval_metrics(tmp_path, source, content)

    assert not any(
        issue.startswith("Source numeric value 21 ")
        for issue in metrics.numeric_occurrence_issues
    )
    assert any(
        issue.startswith("Source numeric value 40 ")
        for issue in metrics.numeric_occurrence_issues
    )


# ---------------------------------------------------------------------------
# Reviewer input: one block, before the module, in every reviewer prompt.
# ---------------------------------------------------------------------------

LONG_SUMMARY = "Synthetic summary sentence. " * 250  # 7,000 characters


def _review_prompts(tmp_path, monkeypatch, *, mode):
    monkeypatch.setattr(ln, "LOCATOR_NUMBER_MODE", mode)
    content = _candidate(
        [_declare("21", "register_citation", "21 ZZ Reg.")], summary=LONG_SUMMARY
    )
    assert len(LONG_SUMMARY) == 7000
    rulespec_file = tmp_path / "1001.yaml"
    rulespec_file.write_text(content)
    pipeline = _pipeline()
    pipeline.policy_repo_path = tmp_path
    _run_step(pipeline, content)
    prompts: list[str] = []

    def capture(self, reviewer_type, prompt, **_kwargs):
        prompts.append(prompt)
        return ValidationResult(reviewer_type, True, issues=[])

    with patch.object(ValidatorPipeline, "_reviewer_call_result", capture):
        for reviewer in (
            "generalist-reviewer",
            "rulespec-reviewer",
            "Formula Reviewer",
            "Parameter Reviewer",
            "Integration Reviewer",
        ):
            pipeline._run_reviewer(reviewer, rulespec_file, None, review_context="ctx")
    return prompts


def test_every_reviewer_sees_the_block_before_a_7000_character_module(
    tmp_path, monkeypatch
):
    prompts = _review_prompts(tmp_path, monkeypatch, mode=ln.MODE_ENFORCE)

    assert len(prompts) == 5
    for prompt in prompts:
        assert prompt.index(ln.REVIEW_INSTRUCTION) < prompt.index(
            "Synthetic summary sentence."
        )
        assert (
            "value '21', role register_citation, source: '21 ZZ Reg. 340 (03/01/18)'"
            in prompt
        )


def test_reviewer_prompts_are_unchanged_in_report_mode(tmp_path, monkeypatch):
    prompts = _review_prompts(tmp_path, monkeypatch, mode=ln.MODE_REPORT)

    assert len(prompts) == 5
    assert all(ln.REVIEW_INSTRUCTION not in prompt for prompt in prompts)


def test_the_block_is_bounded_and_says_when_a_declaration_is_left_out(monkeypatch):
    monkeypatch.setattr(ln, "LOCATOR_NUMBER_MODE", ln.MODE_ENFORCE)
    decisions = tuple(
        ln.LocatorNumberDecision(
            index, str(index), "list_marker", ln.STATUS_RELEASE, context="x" * 390
        )
        for index in range(12)
    )
    content = "module: {}"
    evaluation = ln.LocatorNumberEvaluation(
        declared=True, decisions=decisions, content_sha256=ln._sha256(content)
    )
    block = ln.locator_number_review_block(evaluation, content)

    assert len(block) <= ln.MAX_REVIEW_BLOCK_CHARS
    assert "did not fit" in block
    # An evaluation of other module text is not shown.
    assert ln.locator_number_review_block(evaluation, content + " ") == ""


# ---------------------------------------------------------------------------
# Performance: linear.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Occurrence:
    start: int
    end: int
    value: float


def _scaled_case(lines: int):
    body = "1 item\n" * lines
    footer = "".join(f"\nPage\n{page}\n" for page in range(101, 113))
    text = (body + footer).strip()
    declarations = [
        _declare(str(page), "page_number", f"Page\n{page}") for page in range(101, 113)
    ]
    # Occurrences built with a plain regex: this measures the evaluator only,
    # not the tokenizer.
    occurrences = tuple(
        _Occurrence(match.start(), match.end(), float(match.group()))
        for match in re.finditer(r"[0-9]+", text)
    )
    return _candidate(declarations), text, occurrences


def _timed(lines: int) -> float:
    content, text, occurrences = _scaled_case(lines)
    begin = time.perf_counter()
    evaluation = ln.evaluate_locator_number_declarations(
        content,
        text,
        extract_numeric_occurrences=lambda _text: occurrences,
        demanded_occurrences=occurrences,
    )
    elapsed = time.perf_counter() - begin
    assert len(evaluation.decisions) == 12
    return elapsed


def test_evaluation_scales_linearly():
    small = min(_timed(10_000) for _ in range(3))
    large = min(_timed(100_000) for _ in range(3))

    # Ten times the text; a quadratic path would take about 100 times as long.
    assert large < 30 * max(small, 1e-3)


# ---------------------------------------------------------------------------
# Policy.
# ---------------------------------------------------------------------------


def test_policy_default_mode_is_report_and_the_role_list_is_closed():
    assert ln.LOCATOR_NUMBER_MODE == "report"
    assert ln.MODES == ("off", "report", "enforce")
    assert ln.ROLES == (
        "section_heading",
        "list_marker",
        "legal_citation",
        "register_citation",
        "form_identifier",
        "page_number",
        "contact_number",
    )
    assert (ln.MAX_DECLARATIONS, ln.MAX_DECLARED_SHARE, ln.MIN_SHARE_LIMIT) == (
        12,
        2 / 3,
        4,
    )


def test_policy_an_unknown_mode_counts_as_off(monkeypatch):
    monkeypatch.setattr(ln, "LOCATOR_NUMBER_MODE", "release-everything")

    assert ln.locator_number_mode() == ln.MODE_OFF


def test_policy_the_replacement_check_treats_the_claim_as_metadata():
    assert "locator_numbers" in _MODULE_METADATA_KEYS


@pytest.mark.parametrize(
    ("citation", "asked"),
    [
        (REG, True),
        ("us/regulation/7/273/2", True),
        (MANUAL, True),
        ("uk/statute/2020/1/section/1", False),
        ("ca/policy/example/1", False),
        (None, False),
    ],
)
def test_policy_the_prompt_asks_only_us_complete_source_units(citation, asked):
    assert bool(locator_number_note(citation)) is asked
    prompt = get_encoder_prompt(
        "x", "x.yaml", corpus_citation_path=citation, require_complete_source_unit=True
    )
    assert ("module.locator_numbers" in prompt) is asked
    assert "module.locator_numbers" not in get_encoder_prompt(
        "x", "x.yaml", corpus_citation_path=citation
    )


def _base_backend_prompt(citation: str | None, complete: bool) -> str:
    """The backend prompt exactly as main rendered it before #2434."""

    corpus_section = ""
    if citation:
        corpus_section = f"""
Corpus source path: {citation}
Include `{citation}` in `module.source_verification`.
Use exactly
`module.source_verification.corpus_citation_path: {citation}`.
Use that exact same `{citation}` value in every source-backed proof
atom's `source.corpus_citation_path`. Do not rewrite it as a display citation
and do not append subsection markers or other path segments. Express narrower
support through the rule-level `source:`, the proof excerpt, and the legal
output path while keeping the corpus machine identity unchanged.
Never emit `corpus_citation_paths`. A provision split across storage rows must
be composed by the corpus resolver under this one canonical path. If another
legal source is required, import its separately attested RuleSpec or defer the
affected executable surface.
"""
    if complete:
        corpus_section += f"""
{encoder_prompt._COMPLETE_SOURCE_UNIT_PROTOCOL.strip()}
"""
    return f"""{encoder_prompt.ENCODER_PROMPT}

Target citation/source id: x
Expected output path: x.yaml
{corpus_section}

Return only raw RuleSpec YAML for that path.
"""


@pytest.mark.parametrize(
    "citation",
    [
        "uk/statute/2020/1/section/1",
        "ca/policy/example/1",
        "de/statute/x/1",
        None,
        "us/regulation/7/273/2",
    ],
)
@pytest.mark.parametrize("complete", [True, False])
def test_policy_backend_prompt_is_byte_identical_outside_us_complete_source(
    citation, complete
):
    prompt = get_encoder_prompt(
        "x",
        "x.yaml",
        corpus_citation_path=citation,
        require_complete_source_unit=complete,
    )
    base = _base_backend_prompt(citation, complete)
    if complete and citation and citation.startswith("us/"):
        note = locator_number_note(citation)
        assert note and prompt == base.replace(
            "\n\n\nReturn only raw", "\n" + note + "\n\nReturn only raw"
        )
    else:
        assert prompt == base
