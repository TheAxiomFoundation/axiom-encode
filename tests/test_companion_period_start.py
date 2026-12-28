"""A companion period that begins before the start of its rule (#2940).

The modules here are made up.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import date, datetime

import pytest
import yaml

from axiom_encode.harness.companion_period_start import (
    CHECK_PERIOD_BEFORE_START,
    first_month_from,
    period_before_start,
)
from axiom_encode.harness.eval_prompt_surface import render_start_basis_guidance
from axiom_encode.harness.validator_pipeline import ValidatorPipeline
from axiom_encode.rules_engine_compat import run_rulespec_compile

MODULE = "us:policies/example/rules"


def versions(*spans):
    return [
        {"effective_from": start, **({"effective_to": end} if end else {})}
        for start, end in spans
    ]


REFUSED = "Test case `one` execution failed: derived `eligible` has no formula version"


def advice(written, *spans, parameters=()):
    period = ValidatorPipeline._coerce_rulespec_period(None, written)
    return period_before_start(
        case_name="one",
        written=written,
        period=period,
        derived=[{"name": "eligible", "versions": versions(*spans)}],
        parameters=[
            {"name": f"limit_{index}", "versions": versions(span)}
            for index, span in enumerate(parameters)
        ],
    )


def finding(written, *spans, parameters=()):
    found = advice(written, *spans, parameters=parameters)
    return found and found.typed(f"{REFUSED} at {found.start}")


def mapping(kind, start, end, **more):
    return {"period_kind": kind, **more, "start": start, "end": end}


@pytest.mark.parametrize(
    ("written", "start", "expected"),
    [
        ("2026-04", "2026-04-02", "2026-05"),
        ("2017-05", "2017-05-08", "2017-06"),
        ("2020-07", "2020-07-14", "2020-08"),
        ("2026-11", "2026-12-09", "2027-01"),
        # A start on a first day is itself the period to use.
        ("2026-03", "2026-05-01", "2026-05"),
        (date(2026, 4, 1), "2026-04-02", "2026-04-02"),
        (date(1980, 4, 1), "2026-04-02", "2026-04-02"),
        (
            mapping("month", "2026-04-01", "2026-04-30"),
            "2026-04-02",
            "{period_kind: month, start: 2026-05-01, end: 2026-05-31}",
        ),
        (
            mapping("tax_year", "2026-01-01", "2026-12-31"),
            "2026-04-02",
            "{period_kind: tax_year, start: 2027-01-01, end: 2027-12-31}",
        ),
        (
            mapping("tax_year", "2025-04-06", "2026-04-05"),
            "2026-04-07",
            "{period_kind: tax_year, start: 2027-04-06, end: 2028-04-05}",
        ),
        (
            mapping("benefit_week", "2026-03-29", "2026-04-04"),
            "2026-04-02",
            "{period_kind: benefit_week, start: 2026-04-05, end: 2026-04-11}",
        ),
        (
            mapping("benefit_week", "2026-03-22", "2026-03-28"),
            "2026-04-05",
            "{period_kind: benefit_week, start: 2026-04-05, end: 2026-04-11}",
        ),
        (
            mapping("custom", "2026-04-01", "2026-06-30", name="quarter"),
            "2026-04-02",
            "{period_kind: custom, name: quarter, start: 2026-07-01, end: 2026-09-30}",
        ),
        # No rhythm to follow: no period is named.
        (
            mapping("custom", "2026-04-01", "2026-04-20", name="spell"),
            "2026-04-02",
            None,
        ),
        (
            mapping("custom", "2025-04-10", "2026-04-19", name="spell"),
            "2026-04-02",
            None,
        ),
        (
            mapping("custom", "2026-04-06", "2026-05-05", name="spell"),
            "2026-04-07",
            None,
        ),
        (mapping("month", "2026-04-01", "2026-03-31"), "2026-04-02", None),
        ("9999-11", "9999-11-02", "9999-12"),
        (date(1960, 1, 1), "2026-04-08", "2026-04-08"),
        # The end of the calendar has no later period.
        ("9999-12", "9999-12-09", None),
    ],
)
def test_the_advice_names_the_first_full_period(written, start, expected):
    issue = finding(written, (start, None))

    assert issue.check == CHECK_PERIOD_BEFORE_START.id
    assert f"before the start {start}" in issue.found
    assert issue.expected == (
        expected
        or f"a period that begins on or after {start}, while every asserted "
        "output is in force"
    )


def test_the_text_stays_and_the_advice_travels_beside_it():
    issue = finding("2026-04", ("2026-04-02", None))
    assert issue == f"{REFUSED} at 2026-04-01"
    assert issue.expected == "2026-05"
    assert issue.found == (
        "2026-04, which begins on 2026-04-01, before the start 2026-04-02: "
        "derived `eligible` has no formula version at 2026-04-01"
    )


@pytest.mark.parametrize(
    "message",
    [
        f"{REFUSED} at 2026-04-03",
        f"{REFUSED} at 2026-04-01 or later",
        "Test case `one` execution failed: dataset input `x` must be a number",
        "Test case `two` execution failed: derived `eligible` has no formula "
        "version at 2026-04-01",
        "Test case `one` returned no results.",
    ],
)
def test_another_failure_of_the_run_gets_no_advice(message):
    issue = advice("2026-04", ("2026-04-02", None)).of_refusal(message)
    assert issue == message
    assert getattr(issue, "check", None) is None


@pytest.mark.parametrize(
    ("written", "spans"),
    [
        ("2026-05", [("2026-04-02", None)]),
        ("2026-04", [("2026-04-01", None)]),
        # An earlier version covers the day.
        ("2026-04", [("2020-01-01", "2026-04-01"), ("2026-04-02", None)]),
        # A gap, and a day after the last version, stay with the engine.
        ("2026-04", [("2020-01-01", "2020-12-31"), ("2026-04-02", None)]),
        ("2026-04", [("2020-01-01", "2020-12-31")]),
        # Without readable versions nothing is known.
        ("2026-04", []),
        ("2026-04", [("unknown", None)]),
    ],
)
def test_no_finding_where_the_engine_decides(written, spans):
    assert advice(written, *spans) is None


def test_the_period_fits_every_asserted_output():
    issue = finding("2026-04", ("2026-04-02", None), parameters=[("2026-06-15", None)])
    assert issue.expected == "2026-07"
    assert "parameter `limit_0` has no version at 2026-04-01" in issue.found


def test_the_latest_start_is_the_one_that_is_named():
    issue = finding("2026-04", ("2026-06-15", None), parameters=[("2026-04-02", None)])
    assert issue.expected == "2026-07"
    assert (
        "before the start 2026-06-15: derived `eligible` has no formula version "
        "and parameter `limit_0` has no version at 2026-04-01"
    ) in issue.found


def test_a_period_after_the_end_of_a_version_is_not_named():
    # 2026-05-01 lies between the two versions.
    issue = finding("2026-04", ("2026-04-02", "2026-04-20"), ("2026-05-10", None))
    assert issue.expected == "2026-06"
    assert advice("2026-04", ("2026-04-02", "2026-04-20")).named is None


def program(start):
    return {
        "program": {
            "derived": [
                {
                    "name": "eligible",
                    "id": f"{MODULE}#eligible",
                    "entity": "Household",
                    "versions": versions((start, None)),
                }
            ],
            "parameters": [
                {
                    "name": "limit",
                    "id": f"{MODULE}#limit",
                    "versions": [
                        {
                            "effective_from": start,
                            "values": {"0": {"kind": "integer", "value": "5"}},
                        }
                    ],
                }
            ],
        }
    }


def run_cases(tmp_path, cases, payload, **kwargs):
    root = tmp_path / "repos" / "rulespec-us" / "us"
    root.mkdir(parents=True)
    pipeline = ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path / "missing-rules-engine",
        enable_oracles=False,
        local_corpus_release=None,
    )
    pipeline._axiom_rules_binary = lambda: tmp_path / "missing-rules-engine"
    pipeline._rulespec_companion_input_entities = lambda *_args: {}
    return pipeline._run_rulespec_test_cases(
        rules_file=root / "policies/example/rules.yaml",
        compiled_path=tmp_path / "compiled.json",
        compiled_payload=payload,
        cases=cases,
        **kwargs,
    )


@pytest.fixture
def engine_says(monkeypatch):
    """The engine's answer to a case, without an engine."""

    from axiom_encode.harness import local_case_custody

    def say(error):
        monkeypatch.setattr(
            local_case_custody,
            "run_observed_case",
            lambda command, **_kwargs: subprocess.CompletedProcess(
                command, 1, "", error + "\n"
            ),
        )

    return say


NO_VERSION = "derived `eligible` has no formula version at 2026-04-01"


def test_a_late_case_keeps_the_findings_that_waivers_hold(tmp_path, engine_says):
    # Letter for letter the findings of encoder 0.2.2500: their text is part of
    # the fingerprint of the waivers in the rules repositories.
    engine_says(NO_VERSION)
    outputs = {f"{MODULE}#eligible": "holds", f"{MODULE}#limit": 5}
    case = {"name": "early", "period": "2026-04", "input": {}, "output": outputs}
    issues = run_cases(tmp_path, [case], program("2026-04-02"))
    assert issues == [
        f"Test case `early` execution failed: {NO_VERSION}",
        "Test case `early` parameter failed: parameter `limit` has no version at "
        "2026-04-01",
        f"Test case `early` output `{MODULE}#eligible` missing from execution "
        "response.",
        f"Test case `early` output `{MODULE}#limit` missing from execution response.",
    ]
    assert {issue.check for issue in issues} == {CHECK_PERIOD_BEFORE_START.id}
    assert {issue.expected for issue in issues} == {"2026-05"}


def test_the_next_try_reads_the_advice_once(tmp_path, engine_says):
    from axiom_encode.harness.evals import _format_validation_retry_feedback

    engine_says(NO_VERSION)
    outputs = {f"{MODULE}#eligible": "holds"}
    case = {"name": "early", "period": "2026-04", "input": {}, "output": outputs}
    issues = run_cases(tmp_path, [case], program("2026-04-02"))
    feedback = _format_validation_retry_feedback(issues)
    assert f"execution failed: {NO_VERSION}" in feedback
    assert (
        "  - test:early; expected 2026-05; found 2026-04, which begins on "
        "2026-04-01, before the start 2026-04-02: derived `eligible` has no "
        "formula version at 2026-04-01\n"
    ) in feedback
    assert feedback.count("expected 2026-05") == 1
    assert f"Fix: {CHECK_PERIOD_BEFORE_START.fix}" in feedback


def test_a_case_on_time_still_reaches_the_engine(tmp_path):
    outputs = {f"{MODULE}#eligible": "holds"}
    case = {"name": "on_time", "period": "2026-05", "input": {}, "output": outputs}
    issues = run_cases(tmp_path, [case], program("2026-04-02"))
    assert "Test case `on_time` execution failed" in issues[0]
    assert all(getattr(issue, "check", None) is None for issue in issues)


def test_a_parameter_case_gets_the_advice(tmp_path):
    case = {
        "name": "early",
        "period": "2026-04",
        "input": {},
        "output": {f"{MODULE}#limit": 5},
    }
    failed, missing = run_cases(tmp_path, [case], program("2026-04-02"))
    assert failed.check == missing.check == CHECK_PERIOD_BEFORE_START.id
    assert "parameter `limit` has no version at 2026-04-01" in failed.found
    assert (
        run_cases(
            tmp_path / "b", [{**case, "period": "2026-05"}], program("2026-04-02")
        )
        == []
    )


def test_a_timestamp_period_is_left_to_the_run(tmp_path):
    case = {
        "name": "stamp",
        "period": datetime(2026, 4, 1),
        "input": {},
        "output": {f"{MODULE}#limit": 5},
    }
    issue, _missing = run_cases(tmp_path, [case], program("2026-01-01"))
    assert "parameter failed: Invalid isoformat string" in issue
    assert getattr(issue, "check", None) is None


def test_a_parameter_in_force_is_still_compared(tmp_path, engine_says):
    engine_says(NO_VERSION)
    payload = program("2026-04-02")
    payload["program"]["parameters"][0]["versions"][0]["effective_from"] = "2020-01-01"
    outputs = {f"{MODULE}#eligible": "holds", f"{MODULE}#limit": 99}
    case = {"name": "early", "period": "2026-04", "input": {}, "output": outputs}
    first, missing, wrong = run_cases(tmp_path, [case], payload)
    assert first.check == missing.check == CHECK_PERIOD_BEFORE_START.id
    assert "expected integer 99, got integer 5" in wrong


def test_a_derived_output_in_force_still_runs(tmp_path):
    payload = program("2026-04-02")
    payload["program"]["derived"][0]["versions"] = versions(("2020-01-01", None))
    outputs = {f"{MODULE}#eligible": "holds", f"{MODULE}#limit": 5}
    case = {"name": "early", "period": "2026-04", "input": {}, "output": outputs}
    first, second, *_missing = run_cases(tmp_path, [case], payload)
    assert "Test case `early` execution failed" in first
    assert getattr(first, "check", None) is None
    assert "Test case `early` parameter failed" in second
    assert second.check == CHECK_PERIOD_BEFORE_START.id


def test_another_defect_of_the_case_is_reported_too(tmp_path):
    outputs = {f"{MODULE}#eligible": "holds"}
    case = {"name": "early", "period": "2026-04", "input": [], "output": outputs}
    issues = run_cases(tmp_path, [case], program("2026-04-02"))
    assert len(issues) == 2
    assert "input invalid" in issues[0]
    assert issues[1].check == CHECK_PERIOD_BEFORE_START.id


RULES = """format: rulespec/v1
rules:
  - name: limit
    kind: parameter
    dtype: Integer
    versions:
      - effective_from: '2026-04-02'
        formula: '5'
  - name: over_limit
    kind: derived
    entity: Household
    dtype: Integer
    period: Month
    versions:
      - effective_from: '2026-04-02'
        formula: limit + 1
"""


def test_real_engine_refuses_the_period_and_runs_the_named_one(real_engine, tmp_path):
    root = tmp_path / "rulespec-us"
    module = root / "us" / "policies/example/rules.yaml"
    module.parent.mkdir(parents=True)
    module.write_text(RULES)
    artifact = tmp_path / "compiled.json"
    compiled = run_rulespec_compile(
        binary=real_engine.binary,
        program=module,
        rulespec_roots=[root],
        output=artifact,
        cwd=real_engine.root,
        env={"PATH": os.environ.get("PATH", "")},
    )
    assert compiled.returncode == 0, compiled.stderr or compiled.stdout
    payload = json.loads(artifact.read_text())
    pipeline = ValidatorPipeline(
        policy_repo_path=root / "us",
        axiom_rules_path=real_engine.root,
        enable_oracles=False,
        local_corpus_release=None,
        enforce_repository_layout=False,
    )

    def run(period):
        text = yaml.safe_dump(
            [
                {
                    "name": "one",
                    "period": period,
                    "input": {},
                    "output": {f"{MODULE}#over_limit": 6},
                }
            ]
        )
        return pipeline._run_rulespec_test_cases(
            rules_file=module,
            compiled_path=artifact,
            compiled_payload=payload,
            cases=yaml.safe_load(text),
        )

    refused, missing = run("2026-04")
    assert refused == (
        "Test case `one` execution failed: derived `over_limit` has no formula "
        "version at 2026-04-01"
    )
    assert refused.check == missing.check == CHECK_PERIOD_BEFORE_START.id
    assert run(refused.expected) == []


def test_the_readers_of_the_failure_know_the_finding():
    from axiom_encode.harness.admission import issue_category
    from scripts.local_encode_runner.runner import DEFAULT_FEEDBACK_ALLOW

    issue = finding("2026-04", ("2026-04-02", None))
    assert issue.check in DEFAULT_FEEDBACK_ALLOW
    assert issue_category(issue) == "ci_temporal_formula_missing"


def test_independent_missing_output(tmp_path, monkeypatch):
    monkeypatch.setattr(
        ValidatorPipeline,
        "_run_rulespec_derived_test_case",
        lambda self, **kwargs: ({}, []),
    )
    payload = program("2026-04-02")
    payload["program"]["derived"][0]["versions"] = versions(("2020-01-01", None))
    outputs = {f"{MODULE}#eligible": "holds", f"{MODULE}#limit": 5}
    case = {"name": "early", "period": "2026-04", "input": {}, "output": outputs}
    failed, missing, late = run_cases(tmp_path, [case], payload)
    assert failed.check == late.check == CHECK_PERIOD_BEFORE_START.id
    assert f"output `{MODULE}#eligible` missing from execution response" in missing
    assert getattr(missing, "check", None) is None


def test_expected_refusal_reaches_execution(tmp_path, monkeypatch):
    from unittest.mock import Mock

    from axiom_encode.harness import scoped_execution

    monkeypatch.setattr(
        scoped_execution, "refusal_target", lambda *_: f"{MODULE}#eligible"
    )
    case = {"name": "early", "period": "2026-04", "input": {}, "expected_refusal": {}}
    [issue] = run_cases(
        tmp_path, [case], program("2026-04-02"), execution_capture=Mock()
    )
    assert "execution failed" in issue
    assert getattr(issue, "check", None) is None


@pytest.mark.parametrize("name", ["a: b", "yes", "week, trial", "a" * 90, "two\nlines"])
def test_custom_name_round_trips(name):
    written = mapping("custom", "2026-04-01", "2026-04-07", name=name)
    suggestion = finding(written, ("2026-04-02", None)).expected
    assert len(suggestion.splitlines()) == 1
    assert ValidatorPipeline._coerce_rulespec_period(
        None, yaml.safe_load(suggestion)
    ) == {**written, "start": "2026-04-08", "end": "2026-04-14"}


def test_early_year_round_trips():
    suggestion = finding("0999-01", ("0999-01-02", None)).expected
    assert (
        ValidatorPipeline._coerce_rulespec_period(None, suggestion)["start"]
        == "0999-02-01"
    )


@pytest.mark.parametrize(
    ("message", "rule"),
    [
        ("Test case `before the start` output must be a mapping.", "other"),
        ("YAML parse failed: before the start", "tests:yaml-parse"),
    ],
)
def test_unrelated_replay_messages(message, rule):
    from scripts.replay_us_failure_bundles import recorded_issue_rule

    assert recorded_issue_rule(message) == rule


# A finding as encoders 0.2.2541 to 0.2.2543 recorded it.
RECORDED = (
    "Test case `early`: the period `2026-04` begins on 2026-04-01, before the start "
    "2026-04-02: parameter `limit` has no version at 2026-04-01. In this case, use "
    "`2026-05`, the first full period after the start."
)


def test_replay_requires_the_whole_finding():
    from scripts.replay_us_failure_bundles import recorded_issue_rule

    message = RECORDED
    assert recorded_issue_rule(message) == "tests:execution-failed"
    assert recorded_issue_rule("prefix " + message) == "other"
    assert recorded_issue_rule(message + " suffix") == "other"


def test_version_end_is_inclusive():
    assert finding("2026-04", ("2026-04-02", "2026-05-01")).expected == "2026-05"


def test_unreadable_output_withholds_period():
    issue = finding("2026-04", ("2026-04-02", None), parameters=[("unknown", None)])
    assert "derived `eligible`" in issue.found
    assert "on or after 2026-04-02" in issue.expected


def test_repair_covers_both_cases():
    assert "If the expected value names a period" in CHECK_PERIOD_BEFORE_START.fix
    assert "Otherwise" in CHECK_PERIOD_BEFORE_START.fix


def test_replay_checks_each_output_in_a_fallback():
    from scripts.replay_us_failure_bundles import recorded_issue_rule

    issue = (
        "Test case `one`: the period `2026-04` begins on 2026-04-01, before the "
        "start 2026-04-12: derived `eligible` has no formula version and parameter "
        "`limit_0` has no version and parameter `limit_1` has no version at "
        "2026-04-01. In this case, use a period that begins on or after "
        "`2026-04-12`, while every asserted output is in force."
    )
    assert recorded_issue_rule(issue) == "tests:execution-failed"
    assert (
        recorded_issue_rule(issue.replace("has no version", "has no value", 1))
        == "other"
    )


def test_a_name_that_yaml_12_reads_as_a_number_keeps_its_quotes():
    written = mapping("custom", "2026-04-01", "2026-04-30", name="1e5")
    assert 'name: "1e5"' in finding(written, ("2026-04-02", None)).expected


@pytest.mark.parametrize(
    ("day", "month"),
    [
        ("2026-04-01", "2026-04"),
        ("2026-04-02", "2026-05"),
        ("2026-04-30", "2026-05"),
        ("2026-12-05", "2027-01"),
    ],
)
def test_the_first_month_from_a_day_is_the_month_that_the_check_names(day, month):
    assert first_month_from(date.fromisoformat(day)) == month
    found = advice(day[:7], (day, None))
    assert (found.named if found else day[:7]) == month


TEST_MONTHS = "The first test period of a `period: Month` rule is "


@pytest.mark.parametrize(
    ("offered", "months"),
    [
        (
            {"metadata_dates": [(date(2026, 4, 5), ["regulation_effective_date"])]},
            "`2026-05` for `2026-04-05`.",
        ),
        ({"heading_start": date(2026, 12, 5)}, "`2027-01` for `2026-12-05`."),
        ({"unchanged_since": date(2025, 2, 28)}, "`2025-03` for `2025-02-28`."),
        (
            {
                "heading_start": date(2026, 3, 9),
                "metadata_dates": [
                    (date(2026, 4, 5), ["effective_date"]),
                    (date(2026, 1, 1), ["effective_start"]),
                    (date(2026, 3, 9), ["manual_effective_date"]),
                ],
            },
            "`2026-04` for `2026-03-09`, `2026-05` for `2026-04-05`.",
        ),
    ],
)
def test_the_first_prompt_names_the_test_month_of_an_offered_start(offered, months):
    text = render_start_basis_guidance(
        source_as_of=None,
        evidence_floor=None,
        publisher_heading="A heading" if "heading_start" in offered else None,
        **offered,
    )
    assert text.endswith(f"{TEST_MONTHS}{months}\n")


@pytest.mark.parametrize(
    "offered",
    [
        {},
        {"metadata_dates": [(date(2026, 4, 1), ["effective_date"])]},
        {"unchanged_since": date(2025, 3, 1)},
        # The snapshot day is inside a month, and the floor beside it is not.
        {"preferred_start": date(2026, 5, 1)},
        # No month follows the last one of the calendar.
        {"metadata_dates": [(date(9999, 12, 5), ["effective_date"])]},
    ],
)
def test_no_other_prompt_gets_the_line(offered):
    text = render_start_basis_guidance(
        source_as_of=date(2026, 4, 12), evidence_floor=date(2026, 5, 1), **offered
    )
    assert "first test period" not in text
    assert text.endswith("on or after the start date you choose.\n")
