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
    NON_COMPUTATIONAL,
    NON_COMPUTATIONAL_ERROR,
    NON_COMPUTATIONAL_KINDS,
    NON_COMPUTATIONAL_STATUS,
    is_empty_module_claim,
    non_computational_admission_refusal,
    non_computational_record,
    prove_non_computational,
    unit_outcome,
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
CONTENTS = (
    "Chapter 11 ........................ 2 Requirements Other Than Need"
    "............ 2 11000 General .............. 2 11100 Age ............ 2 "
    "11200 Residence .............. 3 11204 Where to Apply ........ 3 1"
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


def _analysis(content: str, source: str, citation: str):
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
    )


def _checks(analysis) -> set[str]:
    return {
        getattr(issue, "check", None) or str(issue)[:60] for issue in analysis.issues
    }


# -- the structural proof ------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "citation", "kind", "items"),
    [
        (BLANK, POLICY, "blank_page", 1),
        (
            f"{HEADER} This page intentionally left blank.\n\n{FOOTER}",
            POLICY,
            "blank_page",
            1,
        ),
        ("This page is intentionally blank.", MANUAL, "blank_page", 1),
        (REFERENCES, MANUAL, "reference_list", 7),
        (
            "The following is a partial list of references that relate to these "
            "instructions:\n\n• Absence from the U.S., SI 00501.410\n\n"
            "• Development through OIO, GN 00904.000 and GN 00905.000",
            MANUAL,
            "reference_list",
            2,
        ),
        (CONTENTS, "us-al/policy/dhr/manual/appendix-n/page-86", "contents_list", 6),
        (GEORGIA_HEADER, STATE_MANUAL, "document_header", 1),
        (AUTHORITY, "us-al/regulation/660-4/1/01/block-2", "authority_note", 1),
        (
            AUTHORITY.split("\n\n", 1)[1],
            "us-al/regulation/660-4/7/15/block-2",
            "authority_note",
            1,
        ),
    ],
)
def test_each_form_is_a_positive_whole_unit_proof(source, citation, kind, items):
    proof = prove_non_computational(source, corpus_citation_path=citation)
    assert proof is not None and (proof.kind, proof.items) == (kind, items)
    assert proof.kind in NON_COMPUTATIONAL_KINDS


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
        # A contents entry with an amount, and a contents list then a sentence.
        "11000 General ........ 2 11100 Payment of $500 to each applicant ....... 3"
        " 11200 Age ...... 4",
        CONTENTS + " The benefit is $25.",
        # Two entries are not a table of contents.
        "11000 General ........ 2 11100 Age ......... 3",
        # An authority note followed by an operative sentence, and a label
        # that names no source of law.
        AUTHORITY + "\n\nThe standard deduction is $198 per month.",
        "Statutory Authority: the household receives the full allowance.",
        # Narrative text with nothing to compute still has no structural proof.
        "The purpose of this chapter is to set forth the rules for hearings.",
        "",
    ],
)
def test_text_outside_the_grammar_has_no_proof(source):
    assert prove_non_computational(source, corpus_citation_path=MANUAL) is None


def test_non_us_sources_have_no_proof():
    assert prove_non_computational(REFERENCES, corpus_citation_path=FOREIGN) is None
    assert prove_non_computational(BLANK, corpus_citation_path=FOREIGN) is None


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
    ("source", "citation", "kind"),
    [
        (BLANK, POLICY, "blank_page"),
        (REFERENCES, MANUAL, "reference_list"),
        (GEORGIA_HEADER, STATE_MANUAL, "document_header"),
    ],
)
@pytest.mark.parametrize("content", [EMPTY, EMPTY_NO_STATUS])
def test_gate_accepts_a_proven_empty_claim_as_non_computational(
    content, source, citation, kind
):
    analysis = _analysis(content, source, citation)
    assert analysis.issues == ()
    assert analysis.non_computational is not None
    assert analysis.non_computational.kind == kind


@pytest.mark.parametrize(
    ("name", "source", "citation", "expected"),
    [
        (
            "one dollar amount and a condition",
            f"{HEADER}\n\nA household with three members receives $500 each month "
            f"if its income is below the limit.\n\n{FOOTER}",
            POLICY,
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
            {CHECK_NON_COMPUTATIONAL_UNPROVEN.id},
        ),
        (
            "a reference item with an amount",
            "• Pay $500 if the household has 3 members, SI 00502.100\n\n"
            "• General Development, SI 00502.110",
            MANUAL,
            {
                CHECK_NON_COMPUTATIONAL_UNPROVEN.id,
                "complete-source-unit:numeric-recall/value-unnamed",
            },
        ),
    ],
)
def test_gate_refuses_an_empty_claim_for_a_unit_that_states_a_rule(
    name, source, citation, expected
):
    analysis = _analysis(EMPTY, source, citation)
    assert analysis.non_computational is None, name
    assert expected <= _checks(analysis), (name, _checks(analysis))


def test_a_proof_never_releases_a_value_the_other_checks_demand():
    # A reference title with a number word is inside the title grammar, but
    # numeric recall still demands the amount, so the unit is not clean.
    source = (
        "• Income below one hundred thirty percent of poverty, SI 00502.100\n\n"
        "• Notices, SI 00502.400"
    )
    analysis = _analysis(EMPTY, source, MANUAL)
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
        source_text=REFERENCES,
        source_citation_path=MANUAL,
    )
    assert metrics.non_computational == {
        "outcome": NON_COMPUTATIONAL,
        "kind": "reference_list",
        "items": 7,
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
