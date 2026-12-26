"""What a reviewer is shown and asked about amounts that a page repeats (#3182)."""

import json
from unittest.mock import patch

import pytest

from axiom_encode import cli
from axiom_encode.candidate_review_record import (
    build_candidate_review_record,
    findings_from_issues,
)
from axiom_encode.harness import validator_pipeline as vp
from tests.test_restated_amounts import (
    BOTH_YEARS,
    DATED,
    DEDUCTION,
    DEDUCTION_KEYS,
    DEDUCTION_ROWS,
    GRANT,
    OWN,
    SHELTER,
    THIS_YEAR,
    entry,
    module,
    pointer,
    write_rules,
)

VERDICT = {
    "score": 9,
    "passed": True,
    "blocking_issues": [],
    "non_blocking_issues": ["A name is long."],
    "reasoning": "It follows the letter.",
}


@pytest.fixture
def review(tmp_path):
    """Review a module of a State's page; give the prompts and the result."""

    checkout = write_rules(tmp_path / "rulespec-us")
    (checkout / "us-ca").mkdir()

    def run(content, text, reply=VERDICT, companion=b"[]\n"):
        prompts = []

        def call(prompt, **_options):
            prompts.append(prompt)
            return (json.dumps(reply) if isinstance(reply, dict) else reply), 0

        with patch.object(vp, "run_claude_code", side_effect=call):
            result = cli._review_staged_rulespec_pair(
                cli.Path("guidance/example/letter.yaml"),
                content.encode(),
                companion,
                source_text=text,
                cwd=checkout / "us-ca",
            )
        return prompts, result

    return run


def _lines(result):
    mark = f"[non-blocking] {vp.RESTATED_PAIR}"
    return [
        issue.removeprefix(mark) for issue in result.issues if issue.startswith(mark)
    ]


def test_the_reviewer_sees_the_place_the_rule_its_value_and_its_start(review):
    record = pointer("maximum_shelter_deduction", entry(SHELTER))
    table = pointer("standard_deduction_table", entry(DEDUCTION_ROWS, DEDUCTION_KEYS))
    prompts, result = review(
        module(OWN, record, table), f"{DATED}{DEDUCTION}\n{SHELTER}"
    )
    first, second = _lines(result)
    assert first == (
        f'"{SHELTER}" is "us:{THIS_YEAR}#maximum_shelter_deduction": '
        "769 from 2026-10-01."
    )
    assert "217 for 1, 217 for 2, 217 for 3, 229 for 4" in second
    assert 'with `keys` "[[1, 2, 3], 4, 5, 6]"' in second
    [prompt] = prompts
    assert vp.RESTATED_PAIRS_QUESTION in prompt and first in prompt and second in prompt
    assert "this is yours to decide" in vp.RESTATED_PAIRS_QUESTION
    # The lines are findings that don't change the verdict.
    assert result.passed is True and result.score == 9
    assert "[non-blocking] A name is long." in result.issues


@pytest.mark.parametrize(
    ("text", "record", "shown"),
    [
        (
            f"{DATED}{SHELTER} for renters",
            pointer("maximum_shelter_deduction", entry(SHELTER)),
            '769 from 2026-10-01. The check doesn\'t confirm it: "for" behind the',
        ),
        (
            f"{DATED}Maximum shelter deduction $780",
            pointer(
                "maximum_shelter_deduction", entry("Maximum shelter deduction $780")
            ),
            "The check doesn't confirm it: the page prints $780 there",
        ),
        (
            SHELTER,
            pointer("maximum_shelter_deduction", entry(SHELTER)),
            "(the source doesn't print this start; compare its date).",
        ),
        (
            f"{DATED}{SHELTER}\nChanges of FFY 2028",
            pointer("maximum_shelter_deduction", entry(SHELTER)),
            "(the source also prints fiscal year 2028).",
        ),
        (
            DATED + GRANT,
            pointer("rent_grant", entry(GRANT, ["former", "this"]), file=BOTH_YEARS),
            "Before that: 744, from 2025-10-01. It counts only if the source isn't "
            "dated before 2026-10-01.",
        ),
        (
            DATED + SHELTER,
            pointer("missing", entry(SHELTER)),
            "but the rule can't be compared",
        ),
    ],
)
def test_the_reviewer_is_told_what_the_check_does_not_confirm(
    review, text, record, shown
):
    _prompts, result = review(module(OWN, record), text)
    [line] = _lines(result)
    assert shown in line


def test_a_review_without_such_places_stays_as_it_was(review):
    record = pointer("maximum_shelter_deduction")
    del record["verification"]
    [prompt], result = review(module(OWN, record), DATED + SHELTER)
    assert "Repeated amount" not in prompt
    assert result.issues == ["[non-blocking] A name is long."]


def test_a_review_without_a_verdict_gets_no_findings(review):
    record = pointer("maximum_shelter_deduction", entry(SHELTER))
    _prompts, result = review(module(OWN, record), DATED + SHELTER, reply="no JSON")
    assert result.score is None and _lines(result) == []


def test_every_call_of_a_long_review_shows_the_places(review):
    record = pointer("maximum_shelter_deduction", entry(SHELTER))
    text = f"{DATED}{SHELTER}\n\n" + "A sentence of the page.\n\n" * 1500
    prompts, result = review(module(OWN, record), text)
    assert len(prompts) > 1 and all(vp.RESTATED_PAIRS_QUESTION in p for p in prompts)
    assert len(_lines(result)) == 1


def test_many_places_stay_within_the_bound_of_a_record(review):
    lines = [f"Shelter deduction {word}x $769" for word in map(chr, range(97, 123))]
    lines += [f"Shelter deduction x{word} $769" for word in map(chr, range(97, 122))]
    record = pointer("maximum_shelter_deduction", *map(entry, lines))
    _prompts, result = review(module(OWN, record), DATED + "\n\n".join(lines))
    shown = _lines(result)
    assert len(shown) == 41
    assert shown[-1].startswith("11 more places stand in the `printed` entries")


def test_the_published_record_keeps_the_places(review):
    record = pointer("maximum_shelter_deduction", entry(SHELTER))
    content = module(OWN, record)
    _prompts, result = review(content, DATED + SHELTER)
    path = cli.Path("us-ca/guidance/example/letter.yaml")
    applied = {path: content.encode(), cli._rulespec_test_path(path): b"[]\n"}
    published = build_candidate_review_record(
        citation="us-ca/guidance/example/letter",
        rulespec_path=path.as_posix(),
        rulespec=applied[path],
        companion=b"[]\n",
        reviewed_commit=None,
        encoder_version=cli.__version__,
        encoder_commit=None,
        generalist_review=cli._reviewed_unit_record(result, applied, path),
        issues=result.issues,
        run_id=None,
        attempt=1,
    )
    [finding] = [f for f in published["findings"] if "Repeated amount" in f["text"]]
    assert finding["severity"] == "non_blocking"
    assert "769 from 2026-10-01" in finding["text"]
    assert published["findings"] == findings_from_issues(result.issues)
