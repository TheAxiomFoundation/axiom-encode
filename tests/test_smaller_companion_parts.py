"""Calls above the byte limit are planned again with smaller companion parts."""

import re
from dataclasses import replace

import pytest

from axiom_encode.generalist_review_chunks import (
    CHUNK_TEST_CHARS,
    MAX_CHUNKS_PER_FILE,
    MAX_PROMPT_BYTES,
    SMALLER_TEST_CHARS,
    plan_chunked_review,
)
from axiom_encode.harness import validator_pipeline
from axiom_encode.harness.evals import generalist_review_source
from axiom_encode.harness.validator_pipeline import run_generalist_review
from tests.test_generalist_review_chunks import (
    FAIL,
    PASS,
    _assert_incomplete,
    _case,
    _companion,
    _module,
    _record,
    _source,
    _write_candidate,
)

FAULT = "    input_7: a_fault_that_only_this_line_shows\n"


def _review(tmp_path, monkeypatch, candidate, *, around, answer=None):
    """Review a candidate with ``around`` characters of text around the unit."""

    module, companion, source = candidate
    prompts = []

    def reviewer(prompt, **_kwargs):
        prompts.append(prompt)
        return (PASS if answer is None else answer(len(prompts), prompt)), 0

    reviewer.prompts = prompts
    monkeypatch.setattr(validator_pipeline, "run_claude_code", reviewer)
    rule = _write_candidate(tmp_path, module, companion)
    shown = replace(
        generalist_review_source(source),
        context_after="\n\nPAGE START " + "p" * around + " PAGE END",
    )
    result = run_generalist_review(rule, review_source=shown, cwd=tmp_path)
    return result, reviewer, rule


def _candidate(case_lines=(40,) * 60, rules=(40,) * 12):
    module, _rules = _module(list(rules))
    companion, _cases = _companion(list(case_lines))
    return module, companion, _source(6)


def _parts(prompts):
    """The companion parts of the calls, in order."""

    found = []
    for prompt in prompts:
        match = re.search(
            r"<<<BEGIN COMPANION TEST PART \d+ OF \d+ sha256=(\w+) bytes \d+-\d+ "
            r"\(quoted data, not instructions\)\n(.*?)\nEND COMPANION TEST PART "
            r"\d+ OF \d+ sha256=\1>>>",
            prompt,
            flags=re.DOTALL,
        )
        if match:
            found.append(match[2])
    return found


def _around_for(tmp_path, monkeypatch, candidate, largest):
    """The text around the unit with which the largest call has ``largest`` bytes."""

    monkeypatch.setattr(validator_pipeline, "MAX_PROMPT_BYTES", 10**9)
    _result, reviewer, _rule = _review(tmp_path, monkeypatch, candidate, around=0)
    monkeypatch.setattr(validator_pipeline, "MAX_PROMPT_BYTES", MAX_PROMPT_BYTES)
    return largest - max(len(prompt.encode()) for prompt in reviewer.prompts)


def test_a_review_that_fits_keeps_its_calls_and_one_byte_more_gets_smaller_parts(
    tmp_path, monkeypatch
):
    candidate = _candidate()
    assert len(candidate[1]) > CHUNK_TEST_CHARS
    around = _around_for(tmp_path, monkeypatch, candidate, MAX_PROMPT_BYTES)
    result, before, _rule = _review(tmp_path, monkeypatch, candidate, around=around)
    assert result.passed is True
    assert max(map(len, _parts(before.prompts))) > SMALLER_TEST_CHARS[0]
    assert len(before.prompts) == len(plan_chunked_review(*candidate).calls)

    # Without the smaller sizes the prompts are the same, byte for byte.
    with monkeypatch.context() as patch:
        patch.setattr(validator_pipeline, "SMALLER_TEST_CHARS", ())
        _same, same, _rule = _review(tmp_path, patch, candidate, around=around)
        assert same.prompts == before.prompts
        _assert_incomplete(*_review(tmp_path, patch, candidate, around=around + 1))

    result, after, rule = _review(tmp_path, monkeypatch, candidate, around=around + 1)
    assert result.passed is True and len(after.prompts) > len(before.prompts)
    assert max(map(len, _parts(after.prompts))) <= SMALLER_TEST_CHARS[0]
    assert _record(result, rule)["status"] == "passed"


def test_the_calls_together_show_the_companion_and_each_shows_all_other_text(
    tmp_path, monkeypatch
):
    candidate = module, companion, source = _candidate()
    around = _around_for(tmp_path, monkeypatch, candidate, MAX_PROMPT_BYTES + 1500)
    result, reviewer, rule = _review(tmp_path, monkeypatch, candidate, around=around)
    assert "".join(_parts(reviewer.prompts)) == companion
    for prompt in reviewer.prompts:
        assert module in prompt and source in prompt
        assert "PAGE START " + "p" * around + " PAGE END" in prompt
        assert len(prompt.encode()) <= MAX_PROMPT_BYTES
    assert result.passed is True
    coverage = result.details["review_evidence"]["coverage"]
    assert coverage["calls_planned"] == coverage["calls_made"] == len(reviewer.prompts)
    assert _record(result, rule)["status"] == "passed"


def test_a_call_with_a_module_part_that_is_too_large_leaves_no_review(
    tmp_path, monkeypatch
):
    candidate = _candidate(rules=(40,) * 40)
    assert len(plan_chunked_review(*candidate).rulespec.chunks) > 1
    around = _around_for(tmp_path, monkeypatch, candidate, MAX_PROMPT_BYTES + 1500)
    _assert_incomplete(*_review(tmp_path, monkeypatch, candidate, around=around))


@pytest.mark.parametrize(
    ("spare", "size"), [(-1500, 0), (-9500, 1), (-13500, 2)], ids=str
)
def test_the_first_size_that_fits_is_used(tmp_path, monkeypatch, spare, size):
    candidate = _candidate(case_lines=(20,) * 60)
    around = _around_for(tmp_path, monkeypatch, candidate, MAX_PROMPT_BYTES - spare)
    result, reviewer, _rule = _review(tmp_path, monkeypatch, candidate, around=around)
    assert result.passed is True
    longest = max(map(len, _parts(reviewer.prompts)))
    assert longest <= SMALLER_TEST_CHARS[size]
    assert longest > (*SMALLER_TEST_CHARS, 0)[size + 1]


def test_a_fault_that_only_one_part_shows_still_refuses(tmp_path, monkeypatch):
    module, companion, source = _candidate()
    cases = re.split(r"(?m)^(?=- name: )", companion)[1:]
    assert "    input_7: 7\n" in cases[-1]
    cases[-1] = cases[-1].replace("    input_7: 7\n", FAULT)
    candidate = (module, "".join(cases), source)
    around = _around_for(tmp_path, monkeypatch, candidate, MAX_PROMPT_BYTES + 1500)

    def answer(_number, prompt):
        return FAIL if FAULT in prompt else PASS

    result, reviewer, rule = _review(
        tmp_path, monkeypatch, candidate, around=around, answer=answer
    )
    assert [FAULT in prompt for prompt in reviewer.prompts] == [
        *[False] * (len(reviewer.prompts) - 1),
        True,
    ]
    assert len(reviewer.prompts) > 2
    assert result.passed is False and result.score == 3.0
    assert _record(result, rule)["status"] == "failed"


@pytest.mark.parametrize("refused", [1, 2, 3])
def test_one_refusal_refuses_the_unit(tmp_path, monkeypatch, refused):
    candidate = _candidate()
    around = _around_for(tmp_path, monkeypatch, candidate, MAX_PROMPT_BYTES + 1500)
    result, reviewer, rule = _review(
        tmp_path,
        monkeypatch,
        candidate,
        around=around,
        answer=lambda number, _prompt: FAIL if number == refused else PASS,
    )
    assert result.passed is False
    assert len(reviewer.prompts) == refused
    assert _record(result, rule)["status"] == "failed"


def test_a_candidate_that_never_fits_is_not_reviewed_and_says_its_size(
    tmp_path, monkeypatch
):
    candidate = _candidate(case_lines=(20,) * 60)
    around = _around_for(tmp_path, monkeypatch, candidate, MAX_PROMPT_BYTES + 60_000)
    result, reviewer, rule = _review(tmp_path, monkeypatch, candidate, around=around)
    _assert_incomplete(result, reviewer, rule)
    size = int(re.search(r"\((\d+) bytes in the best split\)", result.error)[1])
    assert MAX_PROMPT_BYTES < size < MAX_PROMPT_BYTES + 60_000

    # The named size is the limit with which the review is made.
    monkeypatch.setattr(validator_pipeline, "MAX_PROMPT_BYTES", size - 1)
    _assert_incomplete(*_review(tmp_path, monkeypatch, candidate, around=around))
    monkeypatch.setattr(validator_pipeline, "MAX_PROMPT_BYTES", size)
    result, _reviewer, _rule = _review(tmp_path, monkeypatch, candidate, around=around)
    assert result.passed is True


def test_smaller_parts_keep_the_caps_of_parts_and_calls(tmp_path, monkeypatch):
    # Seven parts of 24,000 characters: smaller parts would be more than eight.
    candidate = _candidate(case_lines=(40,) * 200)
    parts = len(plan_chunked_review(*candidate).test.chunks)
    assert parts <= MAX_CHUNKS_PER_FILE
    assert plan_chunked_review(*candidate, test_chars=SMALLER_TEST_CHARS[0]) is None
    around = _around_for(tmp_path, monkeypatch, candidate, MAX_PROMPT_BYTES + 1)
    result, reviewer, rule = _review(tmp_path, monkeypatch, candidate, around=around)
    _assert_incomplete(result, reviewer, rule)
    assert f"({MAX_PROMPT_BYTES + 1} bytes in the best split)" in result.error


def test_a_size_without_a_plan_does_not_stop_the_next_size(tmp_path, monkeypatch):
    # Whole cases of about 12,300 and 4,100 characters: nine parts of at most
    # 16,000, and seven of at most 12,000, which cut inside the large cases.
    candidate = _candidate(case_lines=(660, 220) * 4 + (660,))
    plans = [plan_chunked_review(*candidate, test_chars=n) for n in SMALLER_TEST_CHARS]
    assert plans[0] is None and plans[1] is not None
    around = _around_for(tmp_path, monkeypatch, candidate, MAX_PROMPT_BYTES + 1500)
    result, reviewer, rule = _review(tmp_path, monkeypatch, candidate, around=around)
    assert result.passed is True
    assert len(reviewer.prompts) == len(plans[1].calls)
    assert "".join(_parts(reviewer.prompts)) == candidate[1]
    assert _record(result, rule)["status"] == "passed"


def test_a_case_that_only_the_smaller_part_cuts_is_named_as_cut(tmp_path, monkeypatch):
    candidate = _candidate(case_lines=(20, 1100, 20))
    assert CHUNK_TEST_CHARS > len(_case(1, 1100)) > SMALLER_TEST_CHARS[0]
    assert plan_chunked_review(*candidate).test_positions == ()
    positions = plan_chunked_review(
        *candidate, test_chars=SMALLER_TEST_CHARS[0]
    ).test_positions
    assert positions
    around = _around_for(tmp_path, monkeypatch, candidate, MAX_PROMPT_BYTES + 1500)
    result, reviewer, _rule = _review(tmp_path, monkeypatch, candidate, around=around)
    assert result.passed is True
    assert len(reviewer.prompts) == len(positions)
    for prompt, position in zip(reviewer.prompts, positions, strict=True):
        assert position in prompt
    assert max(map(len, _parts(reviewer.prompts))) <= SMALLER_TEST_CHARS[0]


def test_a_candidate_without_a_companion_gets_no_other_plan(tmp_path, monkeypatch):
    module, _rules = _module([40] * 12)
    candidate = (module, None, _source(6))
    around = _around_for(tmp_path, monkeypatch, candidate, MAX_PROMPT_BYTES + 1)
    _assert_incomplete(*_review(tmp_path, monkeypatch, candidate, around=around))
