"""What a reviewed entry leaves to a reviewer reaches the module's reviewer, whole."""

import json
import re
import types
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode.generalist_review_chunks import REVIEW_INCOMPLETE
from axiom_encode.harness import evals, validator_pipeline
from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness.validator_pipeline import (
    ValidatorPipeline,
    run_generalist_review,
)
from tests.test_evals import _canonical_rulespec_content_root
from tests.test_generalist_review_chunks import PASS, _large_candidate, _write_candidate
from tests.test_surrounding_context import (
    CHILD,
    CHILD_PATH,
    _release,
    _reviewer,
    _rows,
)

BEGIN = "=== BEGIN REVIEWED ENTRIES ===\n"
END = "\n=== END REVIEWED ENTRIES ==="


def _entry(kind="names_a_class", **changes):
    own = rr.EXTRA[kind]
    return {
        "citation_path": CHILD_PATH,
        "source_text_sha256": rr.text_sha256(CHILD),
        "physical_start": 4,
        "text": "Moneys withheld",
        "reading": kind,
        **({own: ["its own field"]} if own else {}),
        "reason": "“Moneys withheld” is a class.",
        "not_examined": ["The payment."],
        "reviewer_must_verify": ["Is it a class?", "Does {the rule} read it?"],
        **changes,
    }


def _install(monkeypatch, *entries):
    monkeypatch.setattr(rr, "load", lambda: entries)


def _places(text):
    return [json.loads(line) for line in text.split(BEGIN)[1].split(END)[0].split("\n")]


@pytest.mark.parametrize("kind", rr.EXTRA)
def test_an_entry_of_every_kind_is_shown_with_its_questions(monkeypatch, kind):
    _install(monkeypatch, _entry(kind))
    text = rr.for_the_reviewer(CHILD_PATH, f"\n{CHILD}\n")
    own = {rr.EXTRA[kind]: ["its own field"]} if rr.EXTRA[kind] else {}
    assert _places(text) == [
        {
            "words": "Moneys withheld",
            "reading": kind,
            **own,
            "reason": "“Moneys withheld” is a class.",
            "reviewer_must_verify": ["Is it a class?", "Does {the rule} read it?"],
            "not_examined": ["The payment."],
        }
    ]


def test_only_the_entries_of_this_text_are_shown(monkeypatch):
    first, second = _entry(), _entry("no_amount", physical_start=28, text="assistance")
    _install(
        monkeypatch,
        first,
        _entry(citation_path=f"{CHILD_PATH}/i"),
        _entry(source_text_sha256="0" * 64),
        _entry(text="Money lent"),
        second,
    )
    assert rr.applying(CHILD_PATH, CHILD) == (first, second)
    places = _places(rr.for_the_reviewer(CHILD_PATH, CHILD))
    assert [place["words"] for place in places] == ["Moneys withheld", "assistance"]
    assert rr.for_the_reviewer(CHILD_PATH, CHILD + " And more.") == ""
    assert rr.for_the_reviewer(None, CHILD) == ""


def test_a_list_that_is_not_valid_shows_nothing(monkeypatch):
    monkeypatch.setattr(rr, "load", lambda: rr.parse("{}"))
    assert rr.for_the_reviewer(CHILD_PATH, CHILD) == ""
    assert rr.matching(CHILD_PATH, CHILD) == ()


def _prompts(monkeypatch, tmp_path, candidate, entries):
    prompts = []

    def reviewer(prompt, **_kwargs):
        prompts.append(prompt)
        return PASS, 0

    monkeypatch.setattr(validator_pipeline, "run_claude_code", reviewer)
    module, companion, source = candidate
    result = run_generalist_review(
        _write_candidate(tmp_path, module, companion),
        review_source=evals.generalist_review_source(
            source, advisory_context="ADVISORY", reviewed_entries=entries
        ),
        cwd=tmp_path,
    )
    return result, prompts


SMALL = ("format: rulespec/v1\nrules: []\n", "[]\n", CHILD)


@pytest.mark.parametrize("large", [False, True])
def test_every_call_shows_the_entries_and_is_main_s_without_them(
    monkeypatch, tmp_path, large
):
    candidate = _large_candidate() if large else SMALL
    _install(monkeypatch, _entry())
    entries = rr.for_the_reviewer(CHILD_PATH, CHILD)
    _result, before = _prompts(monkeypatch, tmp_path, candidate, "")
    result, prompts = _prompts(monkeypatch, tmp_path, candidate, entries)
    assert result.passed is True
    assert (len(prompts) > 1) is large
    assert [prompt.count(entries) for prompt in prompts] == [1] * len(before)
    assert [prompt.replace(entries, "") for prompt in prompts] == before


@pytest.mark.parametrize("large", [False, True])
def test_entries_that_do_not_fit_leave_no_review(monkeypatch, tmp_path, large):
    candidate = _large_candidate() if large else SMALL
    _install(monkeypatch, _entry(not_examined=["é" * 500]))
    entries = rr.for_the_reviewer(CHILD_PATH, CHILD)
    _result, prompts = _prompts(monkeypatch, tmp_path, candidate, entries)
    most = max(len(prompt.encode("utf-8")) for prompt in prompts)

    monkeypatch.setattr(validator_pipeline, "MAX_PROMPT_BYTES", most)
    result, sent = _prompts(monkeypatch, tmp_path, candidate, entries)
    assert result.passed is True and sent == prompts

    monkeypatch.setattr(validator_pipeline, "MAX_PROMPT_BYTES", most - 1)
    result, sent = _prompts(monkeypatch, tmp_path, candidate, entries)
    assert sent == []
    assert (result.passed, result.score) == (False, None)
    assert result.error.startswith(f"{REVIEW_INCOMPLETE}: ")


def test_a_single_call_without_entries_has_no_new_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(validator_pipeline, "MAX_PROMPT_BYTES", 10)
    result, sent = _prompts(monkeypatch, tmp_path, SMALL, "")
    assert result.passed is True and len(sent) == 1


# -- every route to the reviewer ----------------------------------------------


def _evaluate(tmp_path, monkeypatch, release, **options):
    ok = types.SimpleNamespace(passed=True, issues=[], error=None, details={})
    monkeypatch.setattr(ValidatorPipeline, "_run_compile_check", lambda *_a, **_k: ok)
    monkeypatch.setattr(ValidatorPipeline, "_run_ci", lambda *_a, **_k: ok)
    root = _canonical_rulespec_content_root(tmp_path / "policy", "us")
    module = root / "regulations" / "7-cfr" / "900" / "9" / "c" / "9.yaml"
    module.parent.mkdir(parents=True)
    module.write_text("format: rulespec/v1\nrules: []\n")
    evals.evaluate_artifact(
        rulespec_file=module,
        policy_repo_root=root,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        source_text=CHILD,
        local_corpus_release=release,
        source_citation_path=CHILD_PATH,
        **options,
    )


@pytest.mark.parametrize("listed", [False, True])
def test_the_review_of_an_encode_gets_the_entries(tmp_path, monkeypatch, listed):
    _install(monkeypatch, *([_entry()] if listed else []))
    seen = _reviewer(monkeypatch, tmp_path)
    _evaluate(tmp_path, monkeypatch, _release(tmp_path, _rows()))
    [source] = seen
    assert source.reviewed_entries == rr.for_the_reviewer(CHILD_PATH, CHILD)
    assert bool(source.reviewed_entries) is listed


def test_the_other_reviews_get_the_same_text(tmp_path, monkeypatch):
    _install(monkeypatch, _entry())
    release = _release(tmp_path, _rows())
    unit = evals.resolve_corpus_source_unit(CHILD_PATH, release)
    entries = cli._review_entries(unit.source_attestation, release)
    assert entries == rr.for_the_reviewer(CHILD_PATH, CHILD) != ""

    seen = _reviewer(monkeypatch, tmp_path)
    relative = Path("us/regulations/7-cfr/900/9/c/9.yaml")
    cli._promotion_generalist_review_record(
        source_text=CHILD,
        cwd=tmp_path,
        applied={
            relative: b"format: rulespec/v1\n",
            cli._rulespec_test_path(relative): b"",
        },
        rulespec_relative=relative,
        reviewed_entries=entries,
    )
    [source] = seen
    assert source.reviewed_entries == entries


def test_every_review_call_passes_the_entries():
    package = Path(cli.__file__).parent
    text = "\n".join(
        path.read_text(encoding="utf-8") for path in sorted(package.rglob("*.py"))
    )
    for call in (
        "= generalist_review_source(",
        "review_source=generalist_review_source(",
        "= _promotion_generalist_review(",
        "= _promotion_generalist_review_record(",
        "= _review_validated_apply_pair(",
        "= _review_staged_rulespec_pair(",
    ):
        assert text.count(call) >= 1, call
        for tail in text.split(call)[1:]:
            depth, end = 1, 0
            while depth:
                depth += {"(": 1, ")": -1}.get(tail[end], 0)
                end += 1
            assert re.search(
                r"reviewed_entries=(?:reviewed_entries,|_review_entries\("
                r"|\(\s*reviewed_entries_for_the_reviewer\()",
                tail[:end],
            ), call
