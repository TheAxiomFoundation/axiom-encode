"""A reason in a new rule file rests on the law (axiom-encode#3203)."""

from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.checks import get_check
from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as completeness
from axiom_encode.harness.reason_sources import (
    REASON_NOT_FROM_LAW,
    reason_source_issues,
)
from axiom_encode.harness.validator_pipeline import ValidationResult
from axiom_encode.prompts.encoder import INTERPRETATIONS_PROTOCOL, get_encoder_prompt
from tests import test_check_enforcement as pipeline_case
from tests import test_complete_source_generation_guidance as prompt_case
from tests import test_source_completeness as deferral_case

LAW = "A household pays the fee of $5 when its income is above $100."
FINDING = "The review finding specifies a zero fee at the lower boundary."


def module(place, text):
    """A small module that has ``text`` in one place."""

    fields = {
        "summary": LAW,
        "reading": "The fee starts above $100.",
        "basis": "The paragraph says above.",
        "alternative": "The fee starts at $100.",
        "reason": "Cannot be computed until 7 CFR 273.10 is encoded.",
        "description": "The fee of a household with income above $100.",
        place: text,
    }
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": fields["summary"],
                "interpretations": [
                    {
                        "id": "fee-at-the-bound",
                        "reading": fields["reading"],
                        "alternatives": [
                            {"id": "at", "reading": fields["alternative"]}
                        ],
                        "basis": fields["basis"],
                    }
                ],
                "deferred_outputs": [
                    {"output": "us:statutes/1/1/b#fee", "reason": fields["reason"]}
                ],
            },
            "rules": [{"name": "fee", "description": fields["description"]}],
        }
    )


def found(place, text, source=LAW, **options):
    issues = reason_source_issues(module(place, text), source_text=source, **options)
    assert len(issues) <= 1
    return issues[0].found if issues else None


@pytest.mark.parametrize(
    "place,named",
    [
        ("summary", "module.summary"),
        ("reading", "module.interpretations[0].reading"),
        ("alternative", "module.interpretations[0].alternatives[0].reading"),
        ("basis", "module.interpretations[0].basis"),
        ("reason", "module.deferred_outputs[0].reason"),
        ("description", "rules[0].description"),
    ],
)
def test_each_field_that_gives_a_reason_is_read(place, named):
    (issue,) = reason_source_issues(module(place, FINDING), source_text=LAW)

    assert issue.check == REASON_NOT_FROM_LAW.id
    assert issue.subject.field == named
    assert issue.startswith(f"[reason-not-from-law] `{named}` says `review finding`. ")
    assert reason_source_issues(module(place, LAW), source_text=LAW) == []


@pytest.mark.parametrize(
    "text,words,printed",
    [
        (FINDING, "review finding", "Review findings go to the office."),
        ("The automatic review requests it.", "automatic review", "Automatic review."),
        ("The reviewer asks for it.", "The reviewer", "A reviewer reads the case."),
        ("The fee is zero per the note.", "per the note", "NOTE: The fee is $5."),
        ("The encoder note says so.", "encoder note", "Encoder note 1."),
        ("The encoding note says so.", "encoding note", "Encoding notes."),
        ("The operator note says so.", "operator note", "Operator note."),
        ("Left open as instructed.", "as instructed", "As instructed in section 2."),
        ("An encoder instruction asks.", "encoder instruction", "Encoder instructions"),
        ("Encoding instructions ask.", "Encoding instructions", "Encoding instruction"),
        ("The prompt names no rule.", "The prompt", "The office gives prompt notice."),
        ("Not in the available context.", "available context", "Available context."),
        ("Not in copied context.", "copied context", "Copied context."),
        ("Not in the provided context.", "provided context", "The provided context."),
        ("Not in the supplied context.", "supplied context", "The supplied context."),
        ("The supplied corpus ends here.", "supplied corpus", "A supplied corpus."),
        ("The supplied source ends here.", "supplied source", "A supplied source."),
        ("The supplied text ends here.", "supplied text", "A supplied text."),
        ("An earlier attempt had it.", "earlier attempt", "Any earlier attempt."),
        ("A previous attempt had it.", "previous attempt", "Any previous attempt."),
        ("A prior attempt had it.", "prior attempt", "Any prior attempt."),
        ("The rejected attempt had it.", "rejected attempt", "A rejected attempt."),
        ("An earlier draft had it.", "earlier draft", "An earlier draft."),
        ("A previous draft had it.", "previous draft", "A previous draft."),
        ("The rejected draft had it.", "rejected draft", "A rejected draft."),
        ("The validator refuses it.", "The validator", "A ticket validator."),
        ("Validation feedback asks.", "Validation feedback", "Validation feedback"),
        ("A validation finding asks.", "validation finding", "Validation findings"),
    ],
)
def test_each_phrase_counts_unless_the_source_prints_its_words(text, words, printed):
    assert found("basis", text) == words
    assert found("basis", text, source=f"{LAW} {printed}") is None


@pytest.mark.parametrize(
    "text",
    [
        "The fee is zero because the paragraph starts it above $100.",
        "Cannot be computed until 7 CFR 273.10 is encoded.",
        "No executable RuleSpec output for those corporation rates is encoded.",
        "The preview finding is no review of findings.",
        "The household supplied the context of its claim.",
        "The findings of the hearing officer decide.",
        "The office follows the instructions on the form.",
    ],
)
def test_other_words_are_free(text):
    assert found("basis", text) is None


def test_a_manual_that_prints_the_words_may_be_summarized():
    page = "Potential sources include Quality Control\nreview findings."

    assert found("summary", page) == "review findings"
    assert found("summary", page, source=page) is None
    assert found("basis", "The review finding is a source.", source=page) is None


def test_a_line_break_does_not_hide_a_phrase():
    content = "module:\n  summary: |\n    Not in the supplied\n    context.\n"

    (issue,) = reason_source_issues(content, source_text=LAW)
    assert issue.found == "supplied context"


def test_only_the_text_that_a_run_writes_is_read():
    signed = module("reason", "Section 5 is not in copied context.")

    assert reason_source_issues(signed, source_text=LAW, replaced=signed) == []
    assert (
        found("reason", "Section 6 is not in copied context.", replaced=signed)
        == "copied context"
    )
    assert found("basis", FINDING, replaced=signed) == "review finding"
    assert found("basis", FINDING, replaced="a: [1") == "review finding"


def test_one_finding_names_ten_places_and_counts_the_rest():
    rules = [{"name": f"r{number}", "description": FINDING} for number in range(12)]
    (issue,) = reason_source_issues(yaml.safe_dump({"rules": rules}), source_text=LAW)

    assert "`rules[9].description` says" in issue
    assert "`rules[10].description`" not in issue
    assert "; and 2 more. " in issue


@pytest.mark.parametrize(
    "content",
    [
        "",
        "a: [1",
        "[1]",
        "module: 1\nrules: 2\n",
        "module: {summary: 1, interpretations: [1], deferred_outputs: {a: 1}}\n",
        "rules: [{description: [the reviewer]}]\n",
    ],
)
def test_a_file_in_another_shape_is_left_to_the_other_checks(content):
    assert reason_source_issues(content, source_text=LAW) == []


def with_reason(monkeypatch, text="The provision is not in the supplied context."):
    signed = pipeline_case.CONTENT
    changed = signed.replace("An explicitly deferred source unit.", text)
    assert changed != signed
    monkeypatch.setattr(pipeline_case, "CONTENT", changed)


def test_a_new_file_is_refused_and_the_next_try_is_told(tmp_path, monkeypatch):
    with_reason(monkeypatch)
    prompts = []
    metrics = pipeline_case._evaluate(
        tmp_path,
        monkeypatch,
        ValidationResult("ci", False, issues=["other finding"], error="other finding"),
        prompts=prompts,
        reviewers_require_deterministic_pass=True,
    )

    assert not metrics.ci_pass
    other, issue = metrics.ci_issues
    assert other == "other finding"
    assert issue.check == REASON_NOT_FROM_LAW.id
    assert get_check(issue.check).enforcement == "blocking"
    assert prompts == []


def test_the_finding_alone_refuses_a_new_file(tmp_path, monkeypatch):
    with_reason(monkeypatch)
    prompts = []
    metrics = pipeline_case._evaluate(
        tmp_path,
        monkeypatch,
        ValidationResult("ci", True),
        prompts=prompts,
        reviewers_require_deterministic_pass=True,
    )

    assert not metrics.ci_pass
    (issue,) = metrics.ci_issues
    assert prompts == []
    feedback = cli._encode_validation_retry_feedback(
        [
            cli._FailedEncodeAttempt(
                result=SimpleNamespace(metrics=metrics),
                error=evals._eval_artifact_validation_error(metrics),
                validation_issues=cli._finite_validation_retry_issue_snapshot(
                    metrics.ci_issues
                ),
            )
        ]
    )
    assert feedback[-1] == issue


def test_a_signed_file_keeps_its_result(tmp_path, monkeypatch):
    """The CI step, which `validate` runs, never makes this finding."""

    with_reason(monkeypatch)
    _, _, result = pipeline_case._ci(tmp_path, monkeypatch, [])

    assert result.passed
    assert result.issues == []
    assert result.advisory_issues == []


def test_the_replaced_file_is_read_at_its_place(tmp_path):
    repository = tmp_path / "rulespec-us" / "us"
    signed = repository / "statutes/1/1.yaml"
    new = tmp_path / "out" / "statutes/1/1.yaml"
    for path in (signed, new):
        path.parent.mkdir(parents=True)
        path.write_text(path.parts[-4])

    assert evals._eval_existing_target_text(new, repository) == "us"
    # A file at that place replaces nothing, also when it is reached by a link.
    assert evals._eval_existing_target_text(signed, repository) is None
    link = tmp_path / "link"
    link.symlink_to(repository)
    assert (
        evals._eval_existing_target_text(link / "statutes/1/1.yaml", repository) is None
    )
    signed.unlink()
    assert evals._eval_existing_target_text(new, repository) is None
    assert evals._eval_existing_target_text(tmp_path / "a.yaml", repository) is None


def louisiana_texts(tmp_path):
    unit = "us-la/statute/47:32"
    return {
        "eval prompt": prompt_case._prompt(
            tmp_path,
            complete=True,
            source_text="A. The tax is $5.",
            corpus_citation_path=unit,
        ),
        "encoder prompt": get_encoder_prompt(
            "La. R.S. 47:32",
            "us-la/statutes/47/32.yaml",
            corpus_citation_path=unit,
            require_complete_source_unit=True,
        ),
        "finding": completeness._imprecise_deferral_retry_shape(
            corpus_citation_path=unit, path=("a",), reason=""
        ),
    }


def test_the_clause_for_a_louisiana_rate_meets_both_checks(tmp_path):
    clause = (
        "no executable RuleSpec output for those <source-stated modifiers> "
        "rates is encoded"
    )
    for name, text in louisiana_texts(tmp_path).items():
        text = " ".join(text.split())
        assert f"`{clause}`" in text, name
        assert "is supplied in the available context" not in text, name

    reason = "R.S. 47:287.12, but " + clause.replace(
        "<source-stated modifiers>", "corporation"
    )
    result = deferral_case._louisiana_47_32_c_deferral(f"{reason}.")
    assert not deferral_case._has_issue(result, "source branch c", "neither encoded")
    assert not deferral_case._has_issue(result, "deferred_outputs[0]", "deferral")
    assert found("reason", f"{reason}.") is None


def test_both_prompts_say_what_a_reason_rests_on(tmp_path):
    rule = (
        "- A `reading`, a `basis`, a deferral's `reason`, `module.summary` and a "
        "rule's `description` rest on the law's own words and never name a review "
        "finding, a note, an instruction, an earlier attempt, a validator or the "
        "supplied context."
    )

    assert rule in " ".join(INTERPRETATIONS_PROTOCOL.split())
    texts = louisiana_texts(tmp_path)
    for name in ("eval prompt", "encoder prompt"):
        assert " ".join(texts[name].split()).count(rule) == 1, name
