"""Each dated version of a derived rule in new output needs its own case.

Every module here is made up. The engine evaluates a case with the version in
force on the first day of the case's period.
"""

import ast
import inspect
import textwrap
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import yaml

import axiom_encode.cli as cli
from axiom_encode.harness import evals
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.prompts import encoder
from tests import test_cli
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_provision,
)

TARGET = "us-co:regulations/example#fee"
ISSUE = "[tests:version-coverage]"


def _module(versions: str) -> str:
    return (
        "format: rulespec/v1\nrules:\n  - name: fee\n    kind: derived\n"
        "    entity: Person\n    dtype: Integer\n    period: Day\n    versions:\n"
        + textwrap.indent(textwrap.dedent(versions).strip(), "      ")
        + "\n"
    )


TWO_VERSIONS = _module(
    """
    - effective_from: '2025-01-01'
      effective_to: '2025-12-31'
      formula: 1
    - effective_from: '2026-01-01'
      formula: 2
    """
)


def _case(start, end=None, output=TARGET, **extra):
    period = {"period_kind": "custom", "name": "spell", "start": start}
    return {
        "name": f"case_{start}",
        "period": {**period, "end": end or start},
        "input": {},
        "output": {output: 1},
        **extra,
    }


def _issues(tmp_path, module, cases):
    repo = _canonical_rulespec_content_root(tmp_path / "rulespec-us", "us-co")
    return vp.find_untested_derived_version_issues(
        module,
        cases,
        rules_file=repo / "regulations" / "example.yaml",
        policy_repo_path=repo,
    )


def test_each_version_without_a_case_is_named(tmp_path):
    [issue] = _issues(tmp_path, TWO_VERSIONS, [_case("2025-03-01")])

    assert issue.startswith(ISSUE)
    assert f"`{TARGET}` version 2 (from 2026-01-01)" in issue
    assert issue.check == "tests:version-coverage/untested"
    assert evals.classify_validation_issue(issue) == "companion_coverage"

    [issue] = _issues(tmp_path, TWO_VERSIONS, [_case("2026-03-01")])
    assert "version 1 (2025-01-01 through 2025-12-31)" in issue


@pytest.mark.parametrize(
    "period",
    [
        "2026-02",
        {"period_kind": "tax_year", "start": "2026-01-01", "end": "2026-12-31"},
    ],
)
def test_a_case_in_each_version_is_enough(tmp_path, period):
    later = {**_case("2026-01-01"), "period": period}
    assert _issues(tmp_path, TWO_VERSIONS, [_case("2025-12-31"), later]) == []


@pytest.mark.parametrize(
    "other",
    [
        # The engine reads the first day only: this period still runs version 1.
        _case("2025-12-31", "2026-12-31"),
        # Before every version, or no date at all.
        _case("2024-12-31"),
        {**_case("2026-01-01"), "period": "2026"},
        {**_case("2026-01-01"), "period": None},
        # Another rule on a date in version 2.
        _case("2026-03-01", output="us-co:regulations/example#other"),
        # A refusal case asserts no value.
        _case("2026-03-01", expected_refusal={}),
        "not a case",
    ],
)
def test_a_case_that_does_not_run_the_version_does_not_count(tmp_path, other):
    [issue] = _issues(tmp_path, TWO_VERSIONS, [_case("2025-03-01"), other])
    assert "version 2" in issue


def test_a_case_after_a_version_ended_does_not_count_for_it(tmp_path):
    gap = TWO_VERSIONS.replace("2026-01-01", "2027-01-01")
    issues = _issues(tmp_path, gap, [_case("2026-06-01"), _case("2027-06-01")])
    assert [issue.subject.field for issue in issues] == ["versions[0]"]


def test_a_later_version_replaces_one_without_an_end(tmp_path):
    module = TWO_VERSIONS.replace("        effective_to: '2025-12-31'\n", "")
    assert "effective_to" not in module
    both = [_case("2025-06-01"), _case("2026-06-01")]
    assert _issues(tmp_path, module, both) == []


def test_the_short_date_names_are_read(tmp_path):
    module = TWO_VERSIONS.replace("effective_from", "from")
    module = module.replace("effective_to", "to")
    both = [_case("2025-03-01"), _case("2026-03-01")]

    assert _issues(tmp_path, module, both) == []
    [issue] = _issues(tmp_path, module, both[:1])
    assert "version 2 (from 2026-01-01)" in issue


def test_a_version_with_an_unreadable_date_is_not_passed_over(tmp_path):
    module = TWO_VERSIONS.replace("'2026-01-01'", "soon")
    [issue] = _issues(tmp_path, module, [_case("2025-03-01"), _case("2026-03-01")])
    assert "version 2 (from soon)" in issue


def test_one_version_or_an_unasserted_rule_is_left_to_the_other_check(tmp_path):
    single = _module("- effective_from: '2025-01-01'\n  formula: 1")
    assert _issues(tmp_path, single, [_case("2025-03-01")]) == []
    assert _issues(tmp_path, TWO_VERSIONS, []) == []


@pytest.mark.parametrize("new_output", [True, False])
def test_only_new_output_is_checked(tmp_path, new_output):
    repo = _canonical_rulespec_content_root(tmp_path / "rulespec-us", "us-co")
    flag = {"require_version_coverage": True} if new_output else {}
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=repo,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        enable_oracles=False,
        local_corpus_release=_write_test_corpus_provision(tmp_path / "release"),
        **flag,
    )
    issues = pipeline._companion_test_payload_issues(
        TWO_VERSIONS,
        [_case("2025-03-01")],
        rules_file=repo / "regulations" / "example.yaml",
        strict_layout_checks=True,
    )
    assert any(str(issue).startswith(ISSUE) for issue in issues) is new_output


def _version_coverage_arguments(function) -> list[str | None]:
    """The flag of each ValidatorPipeline that a function builds, in order."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "ValidatorPipeline"
    ]
    return [
        next(
            (
                ast.unparse(keyword.value)
                for keyword in call.keywords
                if keyword.arg == "require_version_coverage"
            ),
            None,
        )
        for call in sorted(calls, key=lambda call: call.lineno)
    ]


def test_generation_and_apply_ask_for_the_check_and_dependents_do_not():
    assert _version_coverage_arguments(evals._eval_validator_pipeline) == ["True"]
    # The generated target, then the overlay and base copies of its dependents.
    assert _version_coverage_arguments(
        cli._validate_generated_encoding_candidate_in_policy_overlay_with_release
    ) == ["vars(result).get(_MANIFEST_ONLY_REFRESH_ATTR) is not True", None, None]


def test_short_date_names_give_the_same_intervals():
    long_names = yaml.safe_load(TWO_VERSIONS)["rules"][0]
    short_names = {
        **long_names,
        "versions": [
            {key.removeprefix("effective_"): value for key, value in version.items()}
            for version in long_names["versions"]
        ],
    }

    def intervals(rule):
        return [
            (i, start, end) for i, _v, start, end in vp._rule_effective_intervals(rule)
        ]

    assert len(intervals(long_names)) == 2
    assert intervals(short_names) == intervals(long_names)


def test_the_temporal_check_reads_the_short_date_names():
    module = """\
format: rulespec/v1
rules:
  - name: rate
    kind: parameter
    versions:
      - from: '2025-01-01'
        to: '2025-12-31'
        formula: 1
  - name: fee
    kind: derived
    versions:
      - from: '2025-01-01'
        formula: rate
"""
    [issue] = vp.find_local_dependency_temporal_coverage_issues(module)
    assert "2025-01-01 through 2025-12-31" in issue


def _flat(text: str) -> str:
    return " ".join(text.split())


def test_the_prompts_and_the_coverage_feedback_agree():
    fixture = Path(__file__).parent / "fixtures" / "openai-prompt-b314efc8.txt"
    # The fixture is the text of the eval prompt, byte for byte.
    for text in (encoder._FORMULA_PROTOCOL, fixture.read_text()):
        flat = _flat(text)
        assert "does not yet support" not in flat
        assert (
            "its dense mode refuses a derived rule with more than one version" in flat
        )
        assert "replaces the whole computation from a stated date" in flat
        assert "a companion case for each version" in flat
    [issue] = vp.find_local_dependency_temporal_coverage_issues(
        "format: rulespec/v1\nrules:\n"
        "  - {name: rate, kind: parameter, versions: [{effective_from: '2025-01-01',"
        " effective_to: '2025-12-31', formula: 1}]}\n"
        "  - {name: fee, kind: derived, versions: [{effective_from: '2025-01-01',"
        " formula: rate}]}\n"
    )
    # The text of the finding is part of a waiver's fingerprint, so it stays letter
    # for letter. The better words go to the next try beside it.
    assert issue == (
        "[temporal-dependency-coverage] Derived rule `fee` version 1 covers "
        "2025-01-01 through unbounded but directly references local rule `rate`, "
        "whose version intervals (2025-01-01 through 2025-12-31) do not cover that "
        "entire period. Align the derived interval, extend the dependency with "
        "authoritative coverage, or add a later derived version."
    )
    feedback = evals._format_validation_retry_feedback([issue])
    assert issue in feedback
    assert (
        "Add another version to the derived rule only when a law replaces the whole "
        "computation from a stated date"
    ) in feedback


def test_the_engine_runs_the_version_that_the_check_names(tmp_path, real_engine):
    """Explain mode picks the version by the first day of the period."""
    repo = _canonical_rulespec_content_root(tmp_path / "rulespec-us", "us-co")
    rules_file = repo / "regulations" / "example.yaml"
    rules_file.parent.mkdir(parents=True)
    rules_file.write_text(TWO_VERSIONS.replace("effective_", ""))
    cases = [_case("2025-12-31", "2026-12-31"), _case("2026-01-01")]
    cases[1]["output"] = {TARGET: 2}
    rules_file.with_name("example.test.yaml").write_text(yaml.safe_dump(cases))
    failures = cli._rulespec_companion_test_failures(
        rules_file.with_name("example.test.yaml"),
        root=repo,
        axiom_rules_path=real_engine.root,
    )
    assert failures == []


def test_a_manifest_refresh_does_not_ask_for_the_check(tmp_path):
    """A refresh may not change the module or its cases, so it can't add one."""

    class Built(Exception):
        pass

    repo, _rule, _companion, _manifest = test_cli._manifest_refresh_repo(tmp_path)
    args = test_cli._manifest_refresh_command_args(tmp_path, repo)
    with pytest.MonkeyPatch.context() as patch:
        signer = mock.MagicMock()
        signer.return_value.__enter__.return_value = test_cli.TEST_APPLY_SIGNING_BROKER
        pipeline = mock.Mock(side_effect=Built)
        for name, value in {
            "_recover_apply_transaction": mock.Mock(),
            "_isolated_apply_manifest_signer": signer,
            "load_rulespec_local_corpus_release": mock.Mock(),
            "_manifest_primary_source_verifications": mock.Mock(
                return_value=([], "rulespec-us/us")
            ),
            "resolve_corpus_source_unit": mock.Mock(
                return_value=test_cli._manifest_refresh_source_unit()
            ),
            "_pinned_apply_engine_binding": mock.Mock(return_value=None),
            "_stamp_generated_source_attestation_for_apply": mock.Mock(),
            "_generated_result_source_metadata": mock.Mock(return_value={}),
            "ValidatorPipeline": pipeline,
        }.items():
            patch.setattr(cli, name, value)
        with pytest.raises(Built):
            cli.cmd_refresh_applied_manifest(args)
    assert pipeline.call_args.kwargs["require_version_coverage"] is False


def test_the_earliest_date_reads_both_date_names():
    rule = {"versions": [{"from": "2025-01-01"}, {"effective_from": "2026-01-01"}]}
    assert cli._earliest_rule_effective_date(rule) == date(2025, 1, 1)


# --- dates and version choice, as the engine reads them -----------------------

OPEN_THEN_BOUNDED = _module(
    """
    - effective_from: '2025-01-01'
      formula: 1
    - effective_from: '2026-01-01'
      effective_to: '2026-12-31'
      formula: 2
    """
)


def _intervals(module: str) -> list[tuple[int, date, date | None]]:
    rule = yaml.safe_load(module)["rules"][0]
    return [
        (index, start, end)
        for index, _version, start, end in vp._rule_effective_intervals(rule)
    ]


def _engine_failures(tmp_path, real_engine, module, values):
    """Run one case per (start day, expected value) through the engine."""
    repo = _canonical_rulespec_content_root(tmp_path / "rulespec-us", "us-co")
    rules_file = repo / "regulations" / "example.yaml"
    rules_file.parent.mkdir(parents=True)
    rules_file.write_text(module)
    cases = [{**_case(day), "output": {TARGET: value}} for day, value in values]
    test_file = rules_file.with_name("example.test.yaml")
    test_file.write_text(yaml.safe_dump(cases))
    return cli._rulespec_companion_test_failures(
        test_file, root=repo, axiom_rules_path=real_engine.root
    )


def test_an_open_version_resumes_after_a_bounded_one():
    assert _intervals(OPEN_THEN_BOUNDED) == [
        (0, date(2025, 1, 1), date(2025, 12, 31)),
        (1, date(2026, 1, 1), date(2026, 12, 31)),
        (0, date(2027, 1, 1), None),
    ]
    versions = yaml.safe_load(OPEN_THEN_BOUNDED)["rules"][0]["versions"]
    days = [date(2024, 12, 31), date(2025, 1, 1), date(2026, 12, 31), date(2027, 1, 1)]
    dated = vp._dated_versions(versions)
    assert [vp._version_index_in_force(dated, day) for day in days] == [
        None,
        0,
        1,
        0,
    ]


def test_a_version_that_only_starts_earlier_does_not_split_a_later_one():
    module = OPEN_THEN_BOUNDED.replace("2026-01-01", "2024-01-01")
    assert _intervals(module.replace("2026-12-31", "2025-06-30")) == [
        (1, date(2024, 1, 1), date(2024, 12, 31)),
        (0, date(2025, 1, 1), None),
    ]


def test_a_date_under_both_names_is_not_read():
    # The engine refuses the duplicate field.
    both = TWO_VERSIONS.replace(
        "      - effective_from: '2026",
        "      - from: '2026-01-01'\n        effective_from: '2026",
    )
    assert "        effective_from: '2026-01-01'" in both
    assert [index for index, *_dates in _intervals(both)] == [0]


@pytest.mark.parametrize(
    ("end", "reason"),
    [
        ("'2025-02-29'", "2025-02-29"),
        ("false", "False"),
        ("'2025-12-31'\n        to: '2025-12-31'", "duplicate effective_to/to fields"),
    ],
)
def test_an_unreadable_end_does_not_make_a_version_open(tmp_path, end, reason):
    module = TWO_VERSIONS.replace("'2025-12-31'", end)
    assert _intervals(module) == [(1, date(2026, 1, 1), None)]
    [issue] = _issues(tmp_path, module, [_case("2025-03-01"), _case("2026-03-01")])
    assert f"version 1 (2025-01-01 through {reason})" in issue


def test_a_timestamp_end_uses_its_calendar_day():
    module = TWO_VERSIONS.replace("'2025-12-31'", "2025-12-30T23:30:00-05:00")
    assert _intervals(module)[0] == (0, date(2025, 1, 1), date(2025, 12, 30))


def test_the_last_calendar_day_is_a_bounded_end():
    module = OPEN_THEN_BOUNDED.replace("2026-12-31", "9999-12-31")
    assert _intervals(module) == [
        (0, date(2025, 1, 1), date(2025, 12, 31)),
        (1, date(2026, 1, 1), date.max),
    ]


def test_the_engine_resumes_an_open_version(tmp_path, real_engine):
    values = [("2025-06-01", 1), ("2026-12-31", 2), ("2027-01-01", 1)]
    assert _engine_failures(tmp_path, real_engine, OPEN_THEN_BOUNDED, values) == []


def test_a_dependency_that_resumes_covers_the_rule_that_uses_it():
    versions = yaml.safe_load(OPEN_THEN_BOUNDED)["rules"][0]["versions"]
    module = {
        "format": "rulespec/v1",
        "rules": [
            {"name": "rate", "kind": "parameter", "versions": versions},
            {
                "name": "fee",
                "kind": "derived",
                "versions": [{"effective_from": "2025-01-01", "formula": "rate"}],
            },
        ],
    }
    assert vp.find_local_dependency_temporal_coverage_issues(yaml.dump(module)) == []


UNPADDED = TWO_VERSIONS.replace("2026-01-01", "2026-1-1").replace(
    "2025-12-31", "2025-12-31 "
)


def test_unpadded_dates_are_read(tmp_path):
    both = [_case("2025-01-01"), _case("2026-01-01")]
    assert _issues(tmp_path, UNPADDED, both) == []
    assert len(_issues(tmp_path, UNPADDED, both[:1])) == 1
    assert _intervals(UNPADDED) == _intervals(TWO_VERSIONS)
    rule = {"versions": [{"from": "2026-1-1"}, {"effective_from": "2026-02-01"}]}
    assert cli._earliest_rule_effective_date(rule) == date(2026, 1, 1)
    assert cli._latest_earliest_parameter_effective_date(
        scalar_output_keys={"fee"}, scalar_parameter_rules={"fee": rule}
    ) == date(2026, 1, 1)


def test_the_engine_reads_an_unpadded_date(tmp_path, real_engine):
    module = UNPADDED.replace("2025-12-31 ", "2025-12-31")
    values = [("2025-12-31", 1), ("2026-01-01", 2)]
    assert _engine_failures(tmp_path, real_engine, module, values) == []


@pytest.mark.parametrize("names", [("effective_from", "effective_to"), ("from", "to")])
@pytest.mark.parametrize("bounded_first", [True, False])
def test_two_versions_with_one_start_do_not_crash(tmp_path, names, bounded_first):
    start, end = names
    versions = [
        {start: "2025-01-01", end: "2025-12-31", "formula": "rate"},
        {start: "2025-01-01", "formula": "rate"},
    ]
    if not bounded_first:
        versions.reverse()
    module = yaml.dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {"name": "rate", "kind": "parameter", "versions": versions},
                {"name": "fee", "kind": "derived", "versions": versions},
            ],
        }
    )
    assert vp.find_local_dependency_temporal_coverage_issues(module) == []
    _issues(tmp_path, module, [_case("2025-03-01"), _case("2026-03-01")])


def test_a_name_in_a_comment_is_no_use_of_a_rule():
    versions = "versions: [{effective_from: '2025-01-01', formula: '%s'%s}]"
    module = (
        "format: rulespec/v1\nrules:\n"
        "  - {name: rate, kind: parameter, "
        + versions % ("1", ", effective_to: '2025-12-31'")
        + "}\n  - {name: fee, kind: derived, "
        + versions % ("%s", "")
        + "}\n"
    )
    assert len(list(vp.local_rule_uses(module % "rate + 1 # half"))) == 1
    assert list(vp.local_rule_uses(module % "77 # rate")) == []


# --- what the check leaves alone ----------------------------------------------


def test_a_rule_of_another_kind_is_not_checked(tmp_path):
    parameter = TWO_VERSIONS.replace("kind: derived", "kind: parameter")
    assert _issues(tmp_path, parameter, [_case("2025-03-01")]) == []


def test_a_single_version_is_not_checked(tmp_path):
    single = _module("- effective_from: '2025-01-01'\n  formula: 1")
    assert _issues(tmp_path, single, [_case("2024-03-01")]) == []


@pytest.mark.parametrize("output", [None, [TARGET], TARGET])
def test_an_output_that_is_no_mapping_asserts_nothing(tmp_path, output):
    malformed = {**_case("2026-03-01"), "output": output}
    [issue] = _issues(tmp_path, TWO_VERSIONS, [_case("2025-03-01"), malformed])
    assert "version 2" in issue


# --- through generation and apply ---------------------------------------------


@pytest.fixture
def generated(tmp_path):
    """A generated module with two versions, and a function to write its cases."""
    policy_repo = _canonical_rulespec_content_root(tmp_path / "rulespec-us", "us-co")
    rules_file = tmp_path / "out" / "codex-test-model" / "regulations" / "example.yaml"
    rules_file.parent.mkdir(parents=True)
    rules_file.write_text(TWO_VERSIONS)

    def write(*cases):
        rules_file.with_name("example.test.yaml").write_text(yaml.safe_dump([*cases]))

    return policy_repo, rules_file, write


FIRST, SECOND = _case("2025-03-01"), {**_case("2026-03-01"), "output": {TARGET: 2}}


def test_generation_refuses_an_untested_version(tmp_path, generated, real_engine):
    policy_repo, rules_file, write = generated
    release = _write_test_corpus_provision(tmp_path / "release")

    def found():
        metrics = evals.evaluate_artifact(
            rulespec_file=rules_file,
            policy_repo_root=policy_repo,
            axiom_rules_path=real_engine.root,
            source_text="The fee is 1, then 2.",
            local_corpus_release=release,
            skip_reviewers=True,
        )
        assert metrics.compile_pass, metrics.compile_issues
        return [issue for issue in metrics.ci_issues if issue.startswith(ISSUE)]

    write(FIRST)
    assert len(found()) == 1
    write(FIRST, SECOND)
    assert found() == []


def test_two_versions_with_one_start_keep_the_compilers_message(
    tmp_path, generated, real_engine
):
    policy_repo, rules_file, write = generated
    rules_file.write_text(TWO_VERSIONS.replace("2026-01-01", "2025-01-01"))
    write(FIRST)
    metrics = evals.evaluate_artifact(
        rulespec_file=rules_file,
        policy_repo_root=policy_repo,
        axiom_rules_path=real_engine.root,
        source_text="The fee is 1, then 2.",
        local_corpus_release=_write_test_corpus_provision(tmp_path / "release"),
        skip_reviewers=True,
    )
    [issue] = metrics.compile_issues
    assert "declares more than one version effective from 2025-01-01" in issue


def test_apply_refuses_an_untested_version(
    tmp_path, generated, real_engine, monkeypatch
):
    policy_repo, rules_file, write = generated
    # The made-up module has no resolver attestation to stamp.
    monkeypatch.setattr(cli, "_generated_result_source_metadata", lambda *_a, **_k: {})
    monkeypatch.setattr(
        cli, "_stamp_generated_source_attestation_for_apply", lambda *_a, **_k: None
    )
    release = test_cli._bind_test_corpus_release(policy_repo, tmp_path / "corpus")

    def found():
        _ok, issues, _files = cli._validate_generated_encoding_in_policy_overlay(
            SimpleNamespace(
                output_file=str(rules_file), runner="codex-test-model", backend="codex"
            ),
            output_root=tmp_path / "out",
            policy_repo_path=policy_repo,
            axiom_rules_path=real_engine.root,
            local_corpus_release=release,
        )
        return [issue for issue in issues if ISSUE in issue]

    write(FIRST)
    assert len(found()) == 1
    write(FIRST, SECOND)
    assert found() == []
