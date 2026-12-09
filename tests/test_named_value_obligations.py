"""The named value checklist of the complete-source encoder prompt.

Numeric recall counts the numbers of the source and fails for a value that
no named scalar holds. The checklist shows the encoder the counted numbers
before it writes. These tests pin that the list is the reading of the check
(on the public replay fixtures), that a unit with no counted number gets no
text, and that nothing changes outside complete-source mode or outside the
United States. The synthetic sources are invented sentences.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from pathlib import Path

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.evals import EvalWorkspace
from axiom_encode.harness.named_value_obligations import (
    _MAX_VALUES,
    format_counted_value,
    format_named_value_checklist,
    source_counted_values,
)

FIXTURES = Path(__file__).parent / "fixtures" / "us_replay_benchmark"
OPENING = "=== BEGIN NAMED VALUE CHECKLIST ==="
CLOSING = "=== END NAMED VALUE CHECKLIST ==="

REGULATION = "us/regulation/7/273/999"
LIMIT_SOURCE = (
    "(a) General rule. A household is eligible for the example benefit if its "
    "countable income does not exceed the limit in paragraph (b).\n"
    "(b) Limit. The limit is $1,000 per month, increased by $250 for each "
    "additional member.\n"
    "(c) Exception. Paragraph (a) does not apply to a household that the "
    "State agency determines is ineligible under section 9.\n"
)
RATE_SOURCE = "The example rate is 5 percent.\n"
NO_NUMBER_SOURCE = (
    "(a) A household is eligible for the example benefit if it lives in the State.\n"
)


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _checklist(source: str, citation: str | None, *, complete: bool = True) -> str:
    return format_named_value_checklist(source, citation, complete_source_unit=complete)


def _workspace(tmp_path, source: str, citation: str) -> EvalWorkspace:
    source_file = tmp_path / "source.txt"
    source_file.write_text(source, encoding="utf-8")
    return EvalWorkspace(
        root=tmp_path,
        source_text_file=source_file,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {
                "requested_corpus_citation_path": citation,
                "resolved_text_sha256": hashlib.sha256(
                    source.encode("utf-8")
                ).hexdigest(),
            }
        },
    )


def _prompt(tmp_path, source: str, citation: str, *, complete: bool = True) -> str:
    return evals._build_eval_prompt(
        citation=citation,
        mode="cold",
        workspace=_workspace(tmp_path, source, citation),
        context_files=[],
        target_file_name="999.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=complete,
    )


# --- The list -----------------------------------------------------------------


def test_counted_numbers_are_listed_with_their_place():
    checklist = _checklist(LIMIT_SOURCE, REGULATION)

    assert checklist.startswith(f"\n{OPENING}\n")
    assert checklist.endswith(f"{CLOSING}\n")
    rows = [line for line in checklist.splitlines() if line.startswith("  - N")]
    assert rows == [
        "  - N1 value 250: `(b) Limit. The limit is $1,000 per month, increased "
        "by $250 for each additional member.`",
        "  - N2 value 1000: `(b) Limit. The limit is $1,000 per month, "
        "increased by $250 for each additional member.`",
    ]
    assert "Numbers that the validator counts (2):" in checklist
    text = _normalized(checklist)
    assert "a value that no named scalar holds fails" in text
    assert "a key or a cell of an indexed parameter's `values:`" in text
    # The count rule does not replace the rule on distinct legal roles.
    assert "different legal roles still applies" in text
    assert "A number that is not in the list needs no parameter for this check" in text
    # The guard against naming a label for the sake of the check.
    assert "Do not write a parameter for a label" in text
    assert "an age, a count, a duration, a period) needs its named scalar" in text


def test_a_locator_number_is_not_listed():
    """`section 9` and the paragraph letters are not counted, so not listed."""
    values = [item.value for item in source_counted_values(LIMIT_SOURCE, REGULATION)]

    assert values == [250.0, 1000.0]


def test_a_percentage_is_listed_in_the_form_that_the_check_reads():
    counted = source_counted_values(RATE_SOURCE, "us/statute/26/9995/rate")

    assert [item.value for item in counted] == [0.05]
    assert "  - N1 value 0.05: `The example rate is 5 percent.`" in _checklist(
        RATE_SOURCE, "us/statute/26/9995/rate"
    )


def test_a_repeated_value_is_one_row_with_its_count():
    source = (
        "(a) The fee is $40 for a first application.\n"
        "(b) The fee is $40 for a renewal.\n"
        "(c) The fee is $40 for a replacement card.\n"
    )
    (counted,) = source_counted_values(source, REGULATION)

    assert (counted.value, counted.count, len(counted.spans)) == (40.0, 3, 3)
    row = next(
        line
        for line in _checklist(source, REGULATION).splitlines()
        if line.startswith("  - N1 ")
    )
    assert row.startswith("  - N1 value 40, 3 times: `")
    assert row.endswith("; and 1 more")
    stripped = source.strip()
    assert all(stripped[start:end] == "40" for start, end in counted.spans)


def test_the_list_is_the_reading_of_the_occurrence_count():
    """The values and counts of the function that the encode eval calls."""
    profile = vp._numeric_profile_for_citation_path(REGULATION)
    occurrences = sc.complete_source_numeric_recall_occurrences(
        LIMIT_SOURCE,
        corpus_citation_path=REGULATION,
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
    )
    expected: dict[float, int] = {}
    for occurrence in occurrences:
        expected[float(occurrence.value)] = expected.get(float(occurrence.value), 0) + 1

    assert {
        item.value: item.count
        for item in source_counted_values(LIMIT_SOURCE, REGULATION)
    } == expected
    assert expected


# --- Fidelity on the public replay fixtures ------------------------------------


def test_every_stored_numeric_recall_finding_names_a_listed_value():
    """Numeric recall never fails for a value that the list does not show."""
    snapshot = json.loads((FIXTURES / "snapshot.json").read_text(encoding="utf-8"))
    checked = 0
    for run_id, case in sorted(snapshot["cases"].items()):
        missing = {
            float(match.group(1))
            for finding in case["findings"]
            if (
                match := re.search(
                    r"numeric value (\S+) has no named scalar representation",
                    finding,
                )
            )
        }
        if not missing:
            continue
        source = (FIXTURES / run_id / "source.txt").read_text(encoding="utf-8")
        # A finding prints its value with `:g`, as a row of the list does.
        listed = {
            f"{item.value:g}"
            for item in source_counted_values(source, case["citation"])
        }
        for value in sorted(missing):
            assert f"{value:g}" in listed, (run_id, value)
            checked += 1
    assert checked >= 100


# --- No text where nothing is counted ------------------------------------------


@pytest.mark.parametrize(
    ("source", "citation", "complete"),
    [
        (NO_NUMBER_SOURCE, REGULATION, True),
        (LIMIT_SOURCE, REGULATION, False),
        (LIMIT_SOURCE, "", True),
        (LIMIT_SOURCE, None, True),
        ("", REGULATION, True),
        ("  \n", REGULATION, True),
        # Not a United States path: the list is not measured there.
        (LIMIT_SOURCE, "uk/statute/2020/1/section/1", True),
        (LIMIT_SOURCE, "de/statute/beispielg/1", True),
        (LIMIT_SOURCE, "ca/policy/example/schedule-1", True),
        (LIMIT_SOURCE, "usa/regulation/7/273/999", True),
    ],
)
def test_no_checklist_without_a_counted_number_or_outside_scope(
    source, citation, complete
):
    assert _checklist(source, citation, complete=complete) == ""


def test_a_state_path_gets_the_checklist():
    checklist = _checklist(LIMIT_SOURCE, "us-ny/regulation/18/387/14")

    assert checklist.startswith(f"\n{OPENING}\n")
    assert "value 1000" in checklist


def test_long_lists_are_bounded_and_say_so():
    source = "".join(
        f"({index}) The fee for group {index} is ${1000 + index}.\n"
        for index in range(1, 81)
    )
    counted = source_counted_values(source, REGULATION)
    checklist = _checklist(source, REGULATION)

    assert len(counted) > _MAX_VALUES
    rows = [line for line in checklist.splitlines() if line.startswith("  - N")]
    assert len(rows) == _MAX_VALUES
    assert f"Numbers that the validator counts ({len(counted)}):" in checklist
    assert (
        f"  - ({len(counted) - _MAX_VALUES} more values are counted and not "
        "listed here; the full source remains authoritative.)"
    ) in checklist
    # A cut list must not say that an unlisted number is not counted.
    text = _normalized(checklist)
    assert "This list is cut. Every other amount, rate and threshold" in text
    assert "is not in the list needs no parameter" not in text


def test_a_backtick_in_the_source_does_not_close_the_excerpt():
    source = "(a) The `example` fee is $40 for each application.\n"
    row = next(
        line
        for line in _checklist(source, REGULATION).splitlines()
        if line.startswith("  - N1 ")
    )

    body = row.split(": `", 1)[1][:-1]
    assert "\\`example\\`" in body
    assert "`" not in body.replace("\\`", "")


def test_places_are_those_of_the_stripped_source():
    padded = "\n\n   " + LIMIT_SOURCE
    plain = source_counted_values(LIMIT_SOURCE, REGULATION)
    shifted = source_counted_values(padded, REGULATION)

    assert shifted == plain
    assert _checklist(padded, REGULATION) == _checklist(LIMIT_SOURCE, REGULATION)


# --- The prompt ---------------------------------------------------------------


def test_the_checklist_is_in_the_prompt_once_after_the_source(tmp_path):
    prompt = _prompt(tmp_path, LIMIT_SOURCE, REGULATION)

    assert prompt.count(OPENING) == 1
    assert prompt.count(CLOSING) == 1
    assert prompt.index("=== END SOURCE.TXT ===") < prompt.index(OPENING)
    assert prompt.index(CLOSING) < prompt.index("RuleSpec requirements:")
    assert _checklist(LIMIT_SOURCE, REGULATION) in prompt


@pytest.mark.parametrize(
    ("source", "citation", "complete"),
    [
        (NO_NUMBER_SOURCE, REGULATION, True),
        (LIMIT_SOURCE, REGULATION, False),
    ],
)
def test_the_prompt_has_no_checklist_without_counted_numbers(
    tmp_path, source, citation, complete
):
    prompt = _prompt(tmp_path, source, citation, complete=complete)

    assert "NAMED VALUE CHECKLIST" not in prompt


def test_a_retry_prompt_holds_the_same_block_once(tmp_path):
    """The block depends on the source only, so retries keep the prefix."""
    first = _prompt(tmp_path, LIMIT_SOURCE, REGULATION)
    block = _checklist(LIMIT_SOURCE, REGULATION)
    retry = evals._build_rulespec_eval_prompt(
        citation=REGULATION,
        mode="cold",
        workspace=_workspace(tmp_path, LIMIT_SOURCE, REGULATION),
        context_files=[],
        target_file_name="999.yaml",
        target_ref_prefix=None,
        include_tests=True,
        runner_backend="codex",
        policyengine_rule_hint=None,
        require_complete_source_unit=True,
        validation_retry_feedback=[
            "[complete-source-unit:numeric-recall] example finding"
        ],
        validation_retry_candidate=evals.ValidationRetryCandidate(
            rulespec="format: rulespec/v1\nrules: []\n",
            tests="[]\n",
        ),
    )

    assert first.count(block) == 1
    assert retry.count(block) == 1
    assert retry[: retry.index(block)] == first[: first.index(block)]


# --- Values are printed in a form that passes the checks -----------------------


@pytest.mark.parametrize(
    ("value", "text"),
    [
        (1234567.0, "1234567"),
        (1000000.0, "1000000"),
        (12345.67, "12345.67"),
        (0.05, "0.05"),
        (0.0000125, "0.0000125"),
        (40.0, "40"),
        (1e15, "1000000000000000"),
        (1e17, "100000000000000000"),
    ],
)
def test_a_value_is_printed_with_every_digit_and_no_exponent(value, text):
    assert format_counted_value(value) == text
    assert float(text) == value


def test_a_fraction_is_printed_within_the_tolerance_of_the_checks():
    text = format_counted_value(1 / 3)

    assert "e" not in text
    assert abs(float(text) - 1 / 3) < 1e-9


def test_large_and_fractional_amounts_keep_their_digits_in_the_row():
    source = "(a) The cap is $1,234,567 and the fee is $12,345.67 for a year.\n"
    checklist = _checklist(source, REGULATION)

    assert "  - N1 value 12345.67: `" in checklist
    assert "  - N2 value 1234567: `" in checklist
    assert "e+" not in checklist


# --- The list against the check itself -----------------------------------------


def _numeric_recall_values(module: str, source: str) -> set[str]:
    profile = vp._numeric_profile_for_citation_path(REGULATION)
    analysis = sc.analyze_complete_source_unit(
        module,
        source,
        corpus_citation_path=REGULATION,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return {
        match.group(1)
        for issue in analysis.issues
        if (
            match := re.search(
                r"numeric value (\S+) has no named scalar representation", str(issue)
            )
        )
    }


def _module(values: dict[str, float]) -> str:
    rules = "".join(
        f"""  - name: {name}
    kind: parameter
    dtype: Money
    unit: USD
    source: {REGULATION}
    versions:
      - effective_from: '0001-01-01'
        formula: {value}
"""
        for name, value in values.items()
    )
    return f"""format: rulespec/v1
module:
  summary: Example benefit.
  source_verification:
    corpus_citation_path: {REGULATION}
rules:
{rules}"""


def test_a_candidate_that_names_the_listed_values_has_no_numeric_recall_finding():
    listed = [item.value for item in source_counted_values(LIMIT_SOURCE, REGULATION)]
    named = {
        f"example_value_{index}": float(format_counted_value(value))
        for index, value in enumerate(listed)
    }

    assert _numeric_recall_values(_module(named), LIMIT_SOURCE) == set()


def test_a_candidate_that_leaves_one_listed_value_out_fails_on_that_value():
    assert _numeric_recall_values(_module({"income_limit": 1000}), LIMIT_SOURCE) == {
        "250"
    }
    # A number that the list does not hold is never demanded.
    assert "9" not in _numeric_recall_values(_module({"unrelated": 7}), LIMIT_SOURCE)


def test_a_failure_of_the_reading_gives_no_block_and_does_not_raise(
    monkeypatch, capsys
):
    def broken(*_args, **_kwargs):
        raise RuntimeError("reader failure")

    monkeypatch.setattr(
        "axiom_encode.harness.named_value_obligations.source_counted_values", broken
    )

    assert _checklist(LIMIT_SOURCE, REGULATION) == ""
    assert "named_value_checklist=skipped:RuntimeError" in capsys.readouterr().out


def test_a_number_inside_a_reference_gets_a_row_without_a_place():
    """Fixture rows whose place the source tokenizer reads as one reference."""
    snapshot = json.loads((FIXTURES / "snapshot.json").read_text(encoding="utf-8"))
    without_place = 0
    for run_id, case in sorted(snapshot["cases"].items()):
        source = (FIXTURES / run_id / "source.txt").read_text(encoding="utf-8")
        citation = case["citation"]
        if sc._US_CORPUS_CITATION_PATH.match(citation) is None:
            continue
        counted = source_counted_values(source, citation)
        block = _checklist(source, citation)
        for item in counted[:_MAX_VALUES]:
            if not item.spans:
                without_place += 1
                assert (
                    f"value {format_counted_value(item.value)}"
                    + ("" if item.count == 1 else f", {item.count} times")
                    + " (inside a reference or citation of the source; place not shown)"
                ) in block
    assert without_place >= 1


def test_a_tiny_value_has_no_exponent_and_no_trailing_dot():
    text = format_counted_value(1.25e-11)

    assert "e" not in text
    assert not text.endswith(".")
    assert float(text) == 1.25e-11


def test_a_digit_run_with_no_finite_value_does_not_stop_the_prompt():
    source = "(a) The fee is $" + "1" * 400 + " and the charge is $40.\n"

    checklist = _checklist(source, REGULATION)

    assert "value inf" not in checklist
    assert "value 40: `" in checklist


def test_a_failure_while_a_row_is_rendered_gives_no_block(monkeypatch, capsys):
    def broken(*_args, **_kwargs):
        raise OverflowError("row failure")

    monkeypatch.setattr("axiom_encode.harness.named_value_obligations._row", broken)

    assert _checklist(LIMIT_SOURCE, REGULATION) == ""
    assert "named_value_checklist=skipped:OverflowError" in capsys.readouterr().out
