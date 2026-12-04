"""Declared locator numbers (#2434): the claim, the generic guard, the modes.

A candidate may declare a source number that only locates text (a heading, a
list marker, a citation, a register line, a form, page or telephone number)
in `module.locator_numbers`. The validator confirms a declaration only when
its excerpt locates one place, the number is not bound as a quantity, the
role's structure holds and the same value is not an unnamed quantity
elsewhere. Every policy value must stay demanded, whatever role a candidate
claims for it.

All source text in this file is synthetic.
"""

from __future__ import annotations

import functools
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
from axiom_encode.prompts.encoder import get_encoder_prompt, locator_number_note
from axiom_encode.replacement_check import _MODULE_METADATA_KEYS

REG = "us-zz/regulation/title-1/100-food-program/1001"
MANUAL = "us-zz/manual/agency/food-manual/page-12"
PREFIX = "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "


def _extractor():
    return functools.partial(
        extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
    )


def _candidate(declarations, *, scalars=()) -> str:
    rules = [
        {
            "name": f"amount_{index}",
            "kind": "parameter",
            "dtype": "Money",
            "versions": [{"effective_from": "2026-01-01", "formula": value}],
        }
        for index, value in enumerate(scalars)
    ]
    module: dict = {"summary": "Synthetic unit."}
    if declarations is not None:
        module["locator_numbers"] = declarations
    return yaml.safe_dump(
        {"format": "rulespec/v1", "module": module, "rules": rules}, sort_keys=False
    )


def _declare(value: str, role: str, excerpt: str, **extra) -> dict:
    return {"value": value, "role": role, "excerpt": excerpt, **extra}


def _demanded(source: str, citation: str = REG) -> list[tuple[int, int]]:
    return [
        (occurrence.start, occurrence.end)
        for occurrence in sc.complete_source_numeric_recall_occurrences(
            source,
            corpus_citation_path=citation,
            extract_numeric_occurrences=_extractor(),
        )
    ]


def _evaluate(source: str, declarations, *, scalars=(), demanded=True, citation=REG):
    text = source.strip()
    return ln.evaluate_locator_number_declarations(
        _candidate(declarations, scalars=scalars),
        text,
        extract_numeric_occurrences=_extractor(),
        named_values=[float(value) for value in scalars],
        demanded_spans=_demanded(text, citation) if demanded else None,
    )


def _statuses(evaluation) -> list[tuple[str, str]]:
    return [(decision.status, decision.reason) for decision in evaluation.decisions]


def _typed_recall(source: str, citation: str, content: str, released=()) -> set[float]:
    issues = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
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
# Each role, honestly declared, is confirmed.
# ---------------------------------------------------------------------------

REGISTER_SOURCE = (
    "The agency reviews each application promptly.\n\n21 ZZ Reg. 340 (03/01/18)"
)
HEADING_SOURCE = (
    "ZZ FOOD MANUAL –SECTION 1000\n\n1622 Reviewing Student Status "
    "The agency decides student status at each certification."
)
LIST_SOURCE = (
    "The agency verifies identity. C. Reported Costs Above Wages 2. A household "
    "that reports expenses above its income explains how it pays them."
)
CITATION_SOURCE = (
    "Work sites follow the Example Labor Act, 29 U.S.C. § 301 and later sections. "
    "A household is eligible unless excluded in ZZSM 1042.2 or 1042.3."
)
FORM_SOURCE = (
    "Accept the agency receipt for an identity request, Form "
    "XYZ- 4410, as proof of the request."
)
PAGE_SOURCE = (
    "Filing a Request An Index of Program Forms 14 Filing a Request "
    "A request may be made at any office."
)
PHONE_SOURCE = (
    "For more information you can call the help desk at 1-800-555-HELP (4357). "
    "The office answers each call."
)


@pytest.mark.parametrize(
    ("source", "value", "role", "excerpt"),
    [
        (REGISTER_SOURCE, "21", "register_citation", "21 ZZ Reg. 340"),
        (HEADING_SOURCE, "1622", "section_heading", "1622 Reviewing Student"),
        (LIST_SOURCE, "2", "list_marker", "Wages 2. A household"),
        (CITATION_SOURCE, "29", "legal_citation", "29 U.S.C. § 301"),
        (CITATION_SOURCE, "1042.3", "legal_citation", "1042.2 or 1042.3."),
        (FORM_SOURCE, "4410", "form_identifier", "Form XYZ- 4410,"),
        (PAGE_SOURCE, "14", "page_number", "Forms 14 Filing a"),
        (PHONE_SOURCE, "555", "contact_number", "1-800-555-HELP (4357)"),
        (PHONE_SOURCE, "4357", "contact_number", "-HELP (4357)."),
    ],
)
def test_an_honest_declaration_of_each_role_is_confirmed(source, value, role, excerpt):
    evaluation = _evaluate(source, [_declare(value, role, excerpt)], demanded=False)

    assert _statuses(evaluation) == [(ln.STATUS_RELEASE, "")]
    start, end = evaluation.decisions[0].span
    assert source.strip()[start:end] == value


def test_excerpt_white_space_runs_compare_equal():
    evaluation = _evaluate(
        HEADING_SOURCE,
        [_declare("1622", "section_heading", "1000 1622  Reviewing")],
        demanded=False,
    )

    assert evaluation.decisions[0].status == ln.STATUS_RELEASE


def test_all_telephone_digits_are_confirmed_together():
    declarations = [
        _declare(value, "contact_number", "1-800-555-HELP (4357)")
        for value in ("1", "800", "555", "4357")
    ]
    evaluation = _evaluate(PHONE_SOURCE, declarations)

    assert [d.status for d in evaluation.decisions] == [ln.STATUS_RELEASE] * 4


# ---------------------------------------------------------------------------
# A real value stays demanded, whatever role is claimed for it.
# ---------------------------------------------------------------------------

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
]


@pytest.mark.parametrize("role", ln.ROLES)
@pytest.mark.parametrize(("source", "value", "excerpt"), REAL_VALUES)
def test_a_real_value_declared_with_any_role_is_rejected(source, value, excerpt, role):
    evaluation = _evaluate(source, [_declare(value, role, excerpt)], demanded=False)

    assert evaluation.decisions[0].status == ln.STATUS_REJECTED


def test_a_real_value_that_looks_like_a_list_marker_needs_its_lowercase_guard():
    # `limited to 5. The` is a value at a sentence end, not a marker.
    source = "The purchase is limited to 5. The household then waits."
    evaluation = _evaluate(
        source, [_declare("5", "list_marker", "to 5. The")], demanded=False
    )

    assert evaluation.decisions[0].status == ln.STATUS_REJECTED


def test_a_heading_whose_title_is_a_quantity_stays_demanded():
    # `250 Weeks of Service` reads like 250 weeks; the guard fails closed.
    source = "250 Weeks of Service The office opens on work days."
    evaluation = _evaluate(
        source, [_declare("250", "section_heading", "250 Weeks of")], demanded=False
    )

    assert evaluation.decisions[0].status == ln.STATUS_REJECTED


# The round-2 class of #2431: the identifier number is also a policy value in
# a nearby sentence.
NEARBY = (
    "250 Benefit Limits\n\nThe agency limits each benefit. The limit is $250 for "
    "each month."
)


def test_nearby_quantity_of_the_same_value_rejects_the_declaration():
    evaluation = _evaluate(
        NEARBY, [_declare("250", "section_heading", "250 Benefit Limits")]
    )

    assert _statuses(evaluation) == [
        (
            ln.STATUS_REJECTED,
            "the same value is a quantity elsewhere in the unit and is not encoded",
        )
    ]


def test_nearby_quantity_that_is_encoded_lets_the_heading_go():
    evaluation = _evaluate(
        NEARBY,
        [_declare("250", "section_heading", "250 Benefit Limits")],
        scalars=(250,),
    )

    assert evaluation.decisions[0].status == ln.STATUS_RELEASE


def test_an_unbound_policy_role_in_another_sentence_is_left_to_the_reviewer():
    # Residual risk: no unit or currency word marks the second sentence. The
    # guard confirms; the reviewer gets the declaration to challenge.
    source = "250 Benefit Limits\n\nThe cap is the number of this section."
    evaluation = _evaluate(
        source, [_declare("250", "section_heading", "250 Benefit Limits")]
    )

    assert evaluation.decisions[0].status == ln.STATUS_RELEASE


# ---------------------------------------------------------------------------
# Location and form.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("declaration", "reason"),
    [
        (
            _declare("21", "register_citation", "Reg."),
            "the excerpt matches more than one place of the source",
        ),
        (
            _declare("21", "register_citation", "16 ZZ Reg."),
            "the excerpt matches no place of the source",
        ),
        (
            _declare("12", "register_citation", "YY Reg. 12 (02/01/12)"),
            "the value occurs more than once in the excerpt",
        ),
        (
            _declare("1", "register_citation", "21 ZZ Reg. 340"),
            "the value is not in the excerpt as a whole number",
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
            _declare("21", "register_citation", "15"),
            "`excerpt` is a string of 3 to 300 characters",
        ),
    ],
)
def test_a_malformed_or_unlocated_declaration_is_rejected(declaration, reason):
    source = REGISTER_SOURCE + "\n\n16 YY Reg. 12 (02/01/12)"
    evaluation = _evaluate(source, [declaration], demanded=False)

    assert _statuses(evaluation) == [(ln.STATUS_REJECTED, reason)]


def test_two_declarations_of_one_occurrence():
    declarations = [
        _declare("21", "register_citation", "21 ZZ Reg."),
        _declare("21", "register_citation", "21 ZZ Reg. 340"),
    ]
    evaluation = _evaluate(REGISTER_SOURCE, declarations, demanded=False)

    assert _statuses(evaluation)[1] == (
        ln.STATUS_REJECTED,
        "another declaration claims the same occurrence",
    )


def test_a_confirmed_declaration_that_recall_does_not_demand_releases_nothing():
    evaluation = ln.evaluate_locator_number_declarations(
        _candidate([_declare("21", "register_citation", "21 ZZ Reg.")]),
        REGISTER_SOURCE,
        extract_numeric_occurrences=_extractor(),
        demanded_spans=[],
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
    evaluation = _evaluate(lines, declarations, demanded=False)

    assert {d.status for d in evaluation.decisions} == {ln.STATUS_REJECTED}
    assert evaluation.unit_reason == "13 declarations; at most 12 are allowed"


def test_declarations_above_two_thirds_of_the_unit_numbers_are_rejected():
    # Six numbers: at most four declarations (floor 4, two thirds is 4).
    source = "\n".join(f"{index}. Item {index}." for index in range(1, 4))
    declarations = [
        _declare(str(index), "list_marker", f"{index}. Item") for index in range(1, 4)
    ] + [
        _declare("1", "list_marker", "Item 1."),
        _declare("2", "list_marker", "Item 2."),
    ]
    evaluation = _evaluate(source, declarations, demanded=False)

    assert {d.status for d in evaluation.decisions} == {ln.STATUS_REJECTED}
    assert "at most 4 are allowed" in evaluation.unit_reason


def test_a_unit_with_one_number_may_declare_it():
    evaluation = _evaluate(
        "The agency keeps records.\n\n9 ZZ Reg. 799 (11/01/05)",
        [_declare("9", "register_citation", "9 ZZ Reg. 799")],
    )

    assert evaluation.decisions[0].status == ln.STATUS_RELEASE


# ---------------------------------------------------------------------------
# Release: both numeric-recall readings.
# ---------------------------------------------------------------------------


def test_released_span_leaves_typed_recall_and_keeps_every_other_value():
    source = REGISTER_SOURCE + " A household of 3 members reports."
    content = _candidate([_declare("21", "register_citation", "21 ZZ Reg.")])
    evaluation = _evaluate(source, [_declare("21", "register_citation", "21 ZZ Reg.")])

    assert 21.0 in _typed_recall(source, REG, content)
    released = _typed_recall(source, REG, content, evaluation.released_spans)
    assert 21.0 not in released
    assert 3.0 in released


def test_released_span_leaves_the_occurrence_view_only_there():
    source = REGISTER_SOURCE
    text = source.strip()
    evaluation = _evaluate(source, [_declare("21", "register_citation", "21 ZZ Reg.")])
    before = sc.complete_source_numeric_recall_occurrences(
        text, corpus_citation_path=REG, extract_numeric_occurrences=_extractor()
    )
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
    assert "excerpt" not in report["decisions"][0]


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


def test_no_declarations_no_report():
    pipeline = _pipeline()

    assert _run_step(pipeline, _candidate(None)) == ()
    assert pipeline._locator_number_report is None


def test_a_rejected_declaration_is_a_typed_finding():
    evaluation = _evaluate(
        "A child under age 18 is a member.",
        [_declare("18", "list_marker", "age 18 is")],
        demanded=False,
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
    source = REGISTER_SOURCE + " Pay $40 to a household."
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
# Reviewer input.
# ---------------------------------------------------------------------------


def _report(mode):
    return {
        "mode": mode,
        "decisions": [
            {"index": 0, "status": ln.STATUS_RELEASE},
            {"index": 1, "status": ln.STATUS_REJECTED},
        ],
    }


def test_reviewer_is_asked_to_challenge_each_confirmed_declaration(monkeypatch):
    monkeypatch.setattr(ln, "LOCATOR_NUMBER_MODE", ln.MODE_ENFORCE)
    content = _candidate(
        [
            _declare("21", "register_citation", "21 ZZ Reg."),
            _declare("18", "list_marker", "age 18"),
        ]
    )
    text = ln.locator_number_review_context_from_report(
        content, _report(ln.MODE_ENFORCE)
    )

    assert text.startswith(ln.REVIEW_INSTRUCTION)
    assert "value '21', role register_citation, excerpt: '21 ZZ Reg.'" in text
    assert "'18'" not in text


def test_reviewer_input_is_unchanged_outside_enforce_mode(monkeypatch):
    content = _candidate([_declare("21", "register_citation", "21 ZZ Reg.")])

    assert (
        ln.locator_number_review_context_from_report(content, _report("report")) == ""
    )
    monkeypatch.setattr(ln, "LOCATOR_NUMBER_MODE", ln.MODE_ENFORCE)
    # A report made in report mode does not reach the reviewer either.
    assert (
        ln.locator_number_review_context_from_report(content, _report("report")) == ""
    )
    assert ln.locator_number_review_context_from_report(content, None) == ""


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


def test_policy_the_report_names_no_source_text():
    evaluation = _evaluate(
        REGISTER_SOURCE, [_declare("21", "register_citation", "21 ZZ Reg. 340")]
    )

    assert "Reg." not in repr(evaluation.report())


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
