"""Importer interface of a replaced module: computation, carrier and check.

All fixtures are synthetic: a small RuleSpec tree with a federal table
module, a direct importer, a composition module, a State module that reads
through the composition module, a program spec, and an unrelated module.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from axiom_encode.checks import load_checks
from axiom_encode.harness import evals
from axiom_encode.harness import importer_interface as ii
from axiom_encode.harness.evals import (
    _existing_target_importer_interface,
    _format_importer_interface_guidance,
    parse_runner_spec,
    prepare_eval_workspace,
)
from axiom_encode.harness.importer_interface import (
    RemovalRecord,
    build_importer_interface,
    find_importer_interface_issues,
    load_removal_record,
    render_importer_interface_text,
    run_importer_interface_check,
)

OLD = "us/policies/agency/table.yaml"

OLD_MODULE = """\
format: rulespec/v1
module:
  summary: Synthetic table.
inputs:
  - name: household_size
    dtype: Integer
    entity: Household
    period: Month
  - name: filled_flag
    dtype: Judgment
    entity: Household
    period: Month
rules:
  - name: base_amount
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    versions:
      - effective_from: '2025-10-01'
        formula: 'if filled_flag: household_size * 10 else: 0'
  - name: extra_amount
    kind: parameter
    dtype: Money
    versions:
      - effective_from: '2025-10-01'
        formula: '5'
  - name: unread_amount
    kind: parameter
    dtype: Money
    versions:
      - effective_from: '2025-10-01'
        formula: '7'
"""


def _write(root: Path, relative: str, text: str) -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _tree(tmp_path: Path) -> Path:
    repo = tmp_path / "rulespec-us"
    _write(repo, OLD, OLD_MODULE)
    _write(
        repo,
        "us/regulations/direct.yaml",
        """\
format: rulespec/v1
imports:
  - us:policies/agency/table#base_amount
rules:
  - name: direct_total
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    versions:
      - effective_from: '2025-10-01'
        formula: base_amount + 1
""",
    )
    _write(
        repo,
        "us/policies/agency/composition.yaml",
        """\
format: rulespec/v1
module:
  kind: composition
imports:
  - us:policies/agency/table
rules: []
""",
    )
    _write(
        repo,
        "us-zz/policies/state.yaml",
        """\
format: rulespec/v1
imports:
  - us:policies/agency/composition
rules:
  - name: state_total
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    versions:
      - effective_from: '2025-10-01'
        formula: extra_amount * 2
  - name: filled_flag
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2025-10-01'
        formula: 'true'
""",
    )
    _write(
        repo,
        "us-zz/policies/unrelated.yaml",
        """\
format: rulespec/v1
rules:
  - name: other_amount
    kind: parameter
    dtype: Money
    versions:
      - effective_from: '2025-10-01'
        formula: '1'
""",
    )
    _write(
        repo,
        "programs/us-zz/benefit.yaml",
        """\
program: us-zz/benefit
scope:
  federal:
    - policies/agency/table
outputs:
  - base_amount
""",
    )
    return repo


def test_interface_lists_read_names_with_direct_and_transitive_readers(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), OLD)

    assert interface.unavailable is None
    assert interface.target == "us:policies/agency/table"
    names = {item.name: item for item in interface.names}
    assert set(names) == {"base_amount", "extra_amount"}
    assert names["base_amount"].readers == (
        "programs/us-zz/benefit.yaml",
        "us/regulations/direct.yaml",
    )
    # The State module reads extra_amount only through the composition module.
    assert names["extra_amount"].readers == (
        "us-zz/policies/state.yaml (imports the target through other modules)",
    )
    assert json.loads(names["base_amount"].interface) == {
        "dtype": "Money",
        "entity": "Household",
        "kind": "derived",
        "period": "Month",
    }
    # A State rule fills the federal input by name.
    assert [(item.name, item.binders) for item in interface.bound] == [
        (
            "filled_flag",
            ("us-zz/policies/state.yaml (imports the target through other modules)",),
        )
    ]
    assert interface.readers == (
        "us-zz/policies/state.yaml",
        "us/policies/agency/composition.yaml",
        "us/regulations/direct.yaml",
    )


def test_a_module_that_defines_the_name_itself_is_still_a_reader(tmp_path):
    repo = _tree(tmp_path)
    _write(
        repo,
        "us-zz/policies/own.yaml",
        """\
format: rulespec/v1
imports:
  - us:policies/agency/table
rules:
  - name: extra_amount
    kind: parameter
    dtype: Money
    versions:
      - effective_from: '2025-10-01'
        formula: '3'
  - name: own_total
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    versions:
      - effective_from: '2025-10-01'
        formula: extra_amount + 1
""",
    )
    interface = build_importer_interface(repo, OLD)
    readers = {item.name: item.readers for item in interface.names}
    # Review r3: no local-name subtraction; the over-count is accepted.
    assert "us-zz/policies/own.yaml" in readers["extra_amount"]


def test_kept_names_give_no_finding(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace("household_size * 10", "household_size * 11")
    candidate = candidate.replace("  - name: unread_amount", "  - name: renamed_unread")
    assert find_importer_interface_issues(candidate, interface) == []


def test_renamed_read_name_is_name_removed_with_its_readers(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace("name: base_amount", "name: amount_for_household")

    issues = find_importer_interface_issues(candidate, interface)

    assert [(issue.check, issue.subject.rule) for issue in issues] == [
        ("importer-interface/name-removed", "base_amount")
    ]
    assert "us/regulations/direct.yaml" in issues[0]
    assert "programs/us-zz/benefit.yaml" in issues[0]
    assert "do not invent it" in issues[0]


def test_changed_entity_is_name_changed(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace(
        "  - name: base_amount\n    kind: derived\n    entity: Household",
        "  - name: base_amount\n    kind: derived\n    entity: Person",
    )

    issues = find_importer_interface_issues(candidate, interface)

    assert [issue.check for issue in issues] == ["importer-interface/name-changed"]
    assert issues[0].found.startswith("kind=derived; entity=Person")
    assert "changed entity" in issues[0]


def test_parameter_to_derived_is_name_changed(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace(
        "  - name: extra_amount\n    kind: parameter\n    dtype: Money",
        "  - name: extra_amount\n    kind: derived\n    entity: Household\n"
        "    dtype: Money\n    period: Month",
    )
    issues = find_importer_interface_issues(candidate, interface)
    assert [(issue.check, issue.subject.rule) for issue in issues] == [
        ("importer-interface/name-changed", "extra_amount")
    ]


def test_dropped_filled_input_is_binding_dropped(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace(
        "  - name: filled_flag\n    dtype: Judgment\n    entity: Household\n"
        "    period: Month\n",
        "",
    ).replace("'if filled_flag: household_size * 10 else: 0'", "household_size * 10")

    issues = find_importer_interface_issues(candidate, interface)

    assert [(issue.check, issue.subject.rule) for issue in issues] == [
        ("importer-interface/binding-dropped", "filled_flag")
    ]


def test_reviewed_record_waives_a_removal_and_an_interface_change(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace("name: base_amount", "name: other").replace(
        "  - name: extra_amount\n    kind: parameter\n    dtype: Money",
        "  - name: extra_amount\n    kind: parameter\n    dtype: Rate",
    )
    record = load_removal_record(
        {
            "schema": "axiom-encode/replacement-behavior-change/v1",
            "replaced": OLD,
            "removed_exports": [{"name": "base_amount", "reason": "not stated"}],
            "interface_changes": [{"name": "extra_amount", "reason": "a rate"}],
        },
        OLD,
    )
    assert find_importer_interface_issues(candidate, interface, record=record) == []
    # Without the record both are findings.
    assert len(find_importer_interface_issues(candidate, interface)) == 2


@pytest.mark.parametrize(
    "record",
    [
        {"schema": "other", "replaced": OLD},
        {"schema": "axiom-encode/replacement-behavior-change/v1", "replaced": "x"},
        {
            "schema": "axiom-encode/replacement-behavior-change/v1",
            "replaced": OLD,
            "removed_exports": [{"name": "base_amount"}],
        },
        {
            "schema": "axiom-encode/replacement-behavior-change/v1",
            "replaced": OLD,
            "removed_exports": [{"name": "base_amount", "reason": " "}],
        },
    ],
)
def test_removal_record_is_refused_when_malformed(record):
    with pytest.raises(ValueError):
        load_removal_record(record, OLD)


def test_record_for_unrelated_name_does_not_waive(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace("name: base_amount", "name: other")
    record = RemovalRecord(removed=frozenset({"extra_amount"}))
    issues = find_importer_interface_issues(candidate, interface, record=record)
    assert [issue.subject.rule for issue in issues] == ["base_amount"]


def test_unparseable_candidate_gives_no_finding_here(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    assert find_importer_interface_issues("rules: [", interface) == []
    assert find_importer_interface_issues("format: rulespec/v1\n", interface) == []


def test_module_with_no_reader_has_an_empty_interface(tmp_path):
    repo = _tree(tmp_path)
    interface = build_importer_interface(repo, "us-zz/policies/unrelated.yaml")
    assert interface.empty
    assert render_importer_interface_text(interface) == ""
    assert find_importer_interface_issues("anything", interface) == []


def test_missing_target_has_an_empty_interface(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), "us/policies/none.yaml")
    assert interface.empty


def test_unreadable_module_that_names_the_target_makes_it_unavailable(tmp_path):
    repo = _tree(tmp_path)
    _write(
        repo,
        "us-zz/policies/broken.yaml",
        "format: rulespec/v1\nimports:\n  - us:policies/agency/table\n"
        "rules:\n  - name: a\n  - name: a\n",
    )
    interface = build_importer_interface(repo, OLD)

    assert interface.unavailable is not None
    assert "us-zz/policies/broken.yaml" in interface.unavailable
    issues = find_importer_interface_issues(OLD_MODULE, interface)
    assert [issue.check for issue in issues] == ["importer-interface/unavailable"]
    assert render_importer_interface_text(interface) == ""


def test_any_unreadable_module_makes_the_interface_unavailable(tmp_path):
    # Review r1 finding 3: membership is decided on decoded structure only.
    repo = _tree(tmp_path)
    _write(
        repo,
        "us-zz/policies/broken.yaml",
        "format: rulespec/v1\nrules:\n  - name: a\n  - name: a\n",
    )
    interface = build_importer_interface(repo, OLD)
    assert interface.unavailable is not None
    assert "us-zz/policies/broken.yaml" in interface.unavailable
    assert interface.names == ()


def test_program_with_unknown_key_makes_it_unavailable(tmp_path):
    repo = _tree(tmp_path)
    _write(
        repo,
        "programs/us-zz/odd.yaml",
        "program: us-zz/odd\nscope:\n  federal: [policies/agency/table]\nnew_key: 1\n",
    )
    assert build_importer_interface(repo, OLD).unavailable is not None


def test_non_canonical_target_path_is_unavailable(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), "./us/policies/x.yaml")
    assert interface.unavailable is not None


def test_context_text_lists_names_interfaces_readers_and_filled_inputs(tmp_path):
    text = render_importer_interface_text(
        build_importer_interface(_tree(tmp_path), OLD)
    )
    assert text.startswith("Importer interface of `us:policies/agency/table`")
    assert (
        "- `base_amount` (kind=derived; entity=Household; dtype=Money; "
        "period=Month); read by 2: programs/us-zz/benefit.yaml, "
        "us/regulations/direct.yaml"
    ) in text
    assert "- `extra_amount` (kind=parameter; dtype=Money); read by 1" in text
    assert "- `filled_flag`; filled by 1" in text
    assert "unread_amount" not in text
    assert "Do not invent a rule" in text


def test_context_text_bounds_the_reader_list(tmp_path, monkeypatch):
    monkeypatch.setattr(ii, "MAX_READERS_SHOWN", 1)
    text = render_importer_interface_text(
        build_importer_interface(_tree(tmp_path), OLD)
    )
    assert "read by 2: programs/us-zz/benefit.yaml, and 1 more" in text


def test_report_mode_records_without_blocking(tmp_path):
    assert ii.IMPORTER_INTERFACE_MODE == "report"
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace("name: base_amount", "name: other")

    blocking, report = run_importer_interface_check(candidate, interface)

    assert blocking == []
    assert [(item["check"], item["rule"]) for item in report] == [
        ("importer-interface/name-removed", "base_amount")
    ]


def test_refuse_mode_blocks(tmp_path, monkeypatch):
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "refuse")
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace("name: base_amount", "name: other")

    blocking, report = run_importer_interface_check(candidate, interface)

    assert [issue.check for issue in blocking] == ["importer-interface/name-removed"]
    assert len(report) == 1


def test_off_mode_does_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "off")
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace("name: base_amount", "name: other")
    assert run_importer_interface_check(candidate, interface) == ([], [])


def test_unknown_mode_raises(monkeypatch):
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "warn")
    with pytest.raises(ValueError, match="IMPORTER_INTERFACE_MODE"):
        run_importer_interface_check("", None)


def test_report_mode_records_a_check_error_and_refuse_mode_raises(monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(ii, "find_importer_interface_issues", boom)
    blocking, report = run_importer_interface_check("", None)
    assert blocking == []
    assert report == [
        {
            "check": "importer-interface/unavailable",
            "message": "check error (RuntimeError)",
        }
    ]
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "refuse")
    with pytest.raises(RuntimeError):
        run_importer_interface_check("", None)


def test_report_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setattr(ii, "MAX_REPORT_RECORDS", 1)
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace("name: base_amount", "name: a").replace(
        "name: extra_amount", "name: b"
    )
    _blocking, report = run_importer_interface_check(candidate, interface)
    assert report[-1] == {"truncated": 1, "check": "importer-interface"}
    assert len(report) == 2


def test_checks_are_declared_and_blocking_when_refused():
    checks = load_checks()
    for check_id in (
        "importer-interface/name-removed",
        "importer-interface/name-changed",
        "importer-interface/binding-dropped",
        "importer-interface/unavailable",
    ):
        assert checks[check_id].enforcement == "blocking"
        assert checks[check_id].gate == "ci"


# --- Encoder wiring -------------------------------------------------------


def test_guidance_is_empty_without_an_interface():
    assert _format_importer_interface_guidance(None) == ""
    assert _format_importer_interface_guidance("") == ""


def test_guidance_includes_the_file_and_overrides_the_advisory_note():
    section = _format_importer_interface_guidance("Importer interface of x\n- `a`\n")
    assert "=== BEGIN importer-interface.txt ===" in section
    assert "- `a`" in section
    assert "does not apply to it" in section
    assert "Never write a rule that the" in section


def test_existing_target_interface_is_none_when_off(tmp_path, monkeypatch):
    repo = _tree(tmp_path)
    relative = Path("policies/agency/table.yaml")
    assert _existing_target_importer_interface(repo / "us", relative) is not None
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "off")
    assert _existing_target_importer_interface(repo / "us", relative) is None


def test_existing_target_interface_is_none_without_readers(tmp_path):
    repo = _tree(tmp_path)
    assert (
        _existing_target_importer_interface(
            repo / "us-zz", Path("policies/unrelated.yaml")
        )
        is None
    )
    assert (
        _existing_target_importer_interface(repo / "us", Path("policies/none.yaml"))
        is None
    )


def _workspace(tmp_path: Path, citation: str):
    repo = _tree(tmp_path / "repos")
    return prepare_eval_workspace(
        citation=citation,
        runner=parse_runner_spec("openai:gpt-5.4"),
        output_root=tmp_path / "out",
        source_text="Synthetic table text.",
        axiom_rules_path=repo / "us",
        mode="repo-augmented",
        extra_context_paths=[],
        target_relative_output="policies/agency/table.yaml",
    )


def test_workspace_writes_the_interface_file_for_a_replacement(tmp_path):
    workspace = _workspace(tmp_path, "us/guidance/agency/table")

    path = workspace.root / "importer-interface.txt"
    assert path.read_text() == workspace.importer_interface_text
    assert "`base_amount`" in workspace.importer_interface_text
    manifest = json.loads(workspace.manifest_file.read_text())
    assert manifest["importer_interface_file"] == "importer-interface.txt"
    roles = {path: role for path, _chars, role in workspace.input_accounting}
    assert roles["importer-interface.txt"] == "required"


def test_workspace_has_no_interface_file_when_off(tmp_path, monkeypatch):
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "off")
    workspace = _workspace(tmp_path, "us/guidance/agency/table")
    assert workspace.importer_interface_text is None
    assert not (workspace.root / "importer-interface.txt").exists()
    manifest = json.loads(workspace.manifest_file.read_text())
    assert "importer_interface_file" not in manifest


def test_metrics_report_is_left_out_of_the_revalidation_projection():
    metrics = evals.EvalArtifactMetrics(
        compile_pass=True,
        compile_issues=[],
        ci_pass=True,
        ci_issues=[],
        embedded_source_present=False,
        grounded_numeric_count=0,
        ungrounded_numeric_count=0,
        grounding=[],
        importer_interface_report=[{"check": "importer-interface/name-removed"}],
    )
    assert "importer_interface_report" in evals._ADVISORY_METRIC_FIELDS
    projected = evals._reviewer_independent_metrics(metrics)
    assert "importer_interface_report" not in projected


# --- Validator CI step ----------------------------------------------------

PIPELINE_CITATION = "us-or/manual/odhs/open/page-644"
PIPELINE_CONTENT = f"""format: rulespec/v1
module:
  status: deferred
  summary: An explicitly deferred source unit.
  source_verification:
    corpus_citation_path: {PIPELINE_CITATION}
rules: []
"""


def _ci_result(tmp_path, monkeypatch, interface, record=None):
    import subprocess

    from axiom_encode.harness import validator_pipeline
    from axiom_encode.harness.validator_pipeline import ValidatorPipeline

    policy_repo = tmp_path / "ci" / "rulespec-us" / "us-or"
    policy_repo.mkdir(parents=True, exist_ok=True)
    pipeline = ValidatorPipeline(
        policy_repo_path=policy_repo,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        source_citation_path=PIPELINE_CITATION,
        enable_oracles=False,
        enforce_repository_layout=False,
        importer_interface=interface,
        importer_interface_record=record,
    )
    rules_file = policy_repo / "policies/guidance/candidate.yaml"
    rules_file.parent.mkdir(parents=True, exist_ok=True)
    rules_file.write_text(PIPELINE_CONTENT)
    source = "Households are eligible unless a member is disqualified."
    monkeypatch.setattr(
        validator_pipeline, "_fetch_corpus_source_text", lambda _citation: source
    )
    monkeypatch.setattr(
        pipeline,
        "_source_texts_for_rulespec_content",
        lambda _content: {PIPELINE_CITATION: source},
    )
    monkeypatch.setattr(
        pipeline,
        "_compile_rulespec_to_artifact",
        lambda _path, _output: (
            subprocess.CompletedProcess(["test-engine"], 0, "", ""),
            {"program": {"parameters": [], "derived": [], "relations": []}},
        ),
    )
    return pipeline._run_rulespec_ci(rules_file)


def test_ci_step_report_mode_changes_no_verdict(tmp_path, monkeypatch):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    baseline = _ci_result(tmp_path / "a", monkeypatch, None)
    reported = _ci_result(tmp_path / "b", monkeypatch, interface)

    assert reported.passed == baseline.passed
    assert reported.issues == baseline.issues
    assert reported.error == baseline.error
    assert "importer_interface_report" not in baseline.details
    assert [item["rule"] for item in reported.details["importer_interface_report"]] == [
        "base_amount",
        "extra_amount",
        "filled_flag",
    ]


def test_ci_step_refuse_mode_blocks(tmp_path, monkeypatch):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "refuse")
    result = _ci_result(tmp_path / "b", monkeypatch, interface)

    assert result.passed is False
    checks = [getattr(issue, "check", None) for issue in result.issues]
    assert checks.count("importer-interface/name-removed") == 2
    assert checks.count("importer-interface/binding-dropped") == 1


def test_pipeline_refuses_a_wrong_interface_type(tmp_path):
    from axiom_encode.harness.validator_pipeline import ValidatorPipeline

    with pytest.raises(TypeError, match="ImporterInterface"):
        ValidatorPipeline(
            policy_repo_path=tmp_path,
            axiom_rules_path=tmp_path,
            local_corpus_release=None,
            enable_oracles=False,
            enforce_repository_layout=False,
            importer_interface={"names": []},
        )


def test_co_scoped_module_is_one_reader_however_many_programs_compose_it(tmp_path):
    repo = _tree(tmp_path)
    _write(
        repo,
        "us/regulations/coscoped.yaml",
        """\
format: rulespec/v1
rules:
  - name: coscoped_total
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    versions:
      - effective_from: '2025-10-01'
        formula: extra_amount + 3
""",
    )
    for state in ("us-aa", "us-bb"):
        _write(
            repo,
            f"programs/{state}/benefit.yaml",
            f"""\
program: {state}/benefit
scope:
  federal:
    - policies/agency/table
    - regulations/coscoped
""",
        )
    interface = build_importer_interface(repo, OLD)
    readers = {item.name: item.readers for item in interface.names}
    assert (
        "us/regulations/coscoped.yaml (runs with the target in "
        "programs/us-aa/benefit.yaml)"
    ) in readers["extra_amount"]
    assert len(readers["extra_amount"]) == 2


# --- Review r1 regressions --------------------------------------------------

READER_RULE = """\
rules:
  - name: total
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    versions:
      - effective_from: '2025-10-01'
        formula: base_amount + 1
"""


def _renamed_base():
    return OLD_MODULE.replace("name: base_amount", "name: renamed_amount")


def _refuse(monkeypatch, interface, candidate, record=None):
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "refuse")
    blocking, _report = run_importer_interface_check(
        candidate, interface, record=record
    )
    return [(issue.check, issue.subject.rule) for issue in blocking]


def _bare_tree(tmp_path: Path) -> Path:
    repo = tmp_path / "rulespec-us"
    _write(repo, OLD, OLD_MODULE)
    return repo


def test_r1_declared_input_does_not_hide_a_reader(tmp_path, monkeypatch):
    repo = _bare_tree(tmp_path)
    _write(
        repo,
        "us-zz/policies/reader.yaml",
        "format: rulespec/v1\nimports:\n  - us:policies/agency/table\n"
        "inputs:\n  - name: base_amount\n    dtype: Money\n    entity: Household\n"
        "    period: Month\n" + READER_RULE,
    )
    interface = build_importer_interface(repo, OLD)
    assert [item.name for item in interface.names] == ["base_amount"]
    assert _refuse(monkeypatch, interface, _renamed_base()) == [
        ("importer-interface/name-removed", "base_amount")
    ]


def test_r1_sibling_imported_next_to_the_target_is_a_reader(tmp_path, monkeypatch):
    repo = _bare_tree(tmp_path)
    _write(repo, "us/regulations/reader.yaml", "format: rulespec/v1\n" + READER_RULE)
    _write(
        repo,
        "us/regulations/composition.yaml",
        "format: rulespec/v1\nimports:\n  - us:policies/agency/table\n"
        "  - us:regulations/reader\nrules: []\n",
    )
    interface = build_importer_interface(repo, OLD)
    readers = {item.name: item.readers for item in interface.names}
    assert readers["base_amount"] == (
        "us/regulations/reader.yaml (runs with the target in "
        "us/regulations/composition.yaml)",
    )
    assert _refuse(monkeypatch, interface, _renamed_base()) == [
        ("importer-interface/name-removed", "base_amount")
    ]


def test_r1_program_scoping_target_and_composition_reaches_its_imports(
    tmp_path, monkeypatch
):
    repo = _bare_tree(tmp_path)
    _write(repo, "us/regulations/reader.yaml", "format: rulespec/v1\n" + READER_RULE)
    _write(
        repo,
        "us/regulations/composition.yaml",
        "format: rulespec/v1\nimports:\n  - us:regulations/reader\nrules: []\n",
    )
    _write(
        repo,
        "programs/us-zz/p.yaml",
        "program: us-zz/p\nscope:\n  federal:\n    - policies/agency/table\n"
        "    - regulations/composition\n",
    )
    interface = build_importer_interface(repo, OLD)
    readers = {item.name: item.readers for item in interface.names}
    assert readers["base_amount"] == (
        "us/regulations/reader.yaml (runs with the target in programs/us-zz/p.yaml)",
    )
    assert _refuse(monkeypatch, interface, _renamed_base()) == [
        ("importer-interface/name-removed", "base_amount")
    ]


def test_r1_module_in_no_group_with_the_target_is_not_a_reader(tmp_path):
    repo = _bare_tree(tmp_path)
    _write(repo, "us/regulations/reader.yaml", "format: rulespec/v1\n" + READER_RULE)
    assert build_importer_interface(repo, OLD).empty


def test_r1_oversized_reader_with_escaped_import_is_unavailable(tmp_path, monkeypatch):
    repo = _bare_tree(tmp_path)
    _write(
        repo,
        "us-zz/policies/reader.yaml",
        'format: rulespec/v1\nimports:\n  - "us:policies/agency/ta\\u0062le"\n'
        + READER_RULE
        + "# "
        + "padding " * 1_400_000
        + "\n",
    )
    interface = build_importer_interface(repo, OLD)
    assert interface.unavailable is not None
    assert "us-zz/policies/reader.yaml" in interface.unavailable
    assert _refuse(monkeypatch, interface, _renamed_base()) == [
        ("importer-interface/unavailable", None)
    ]


def test_r1_escaped_import_is_decoded(tmp_path):
    repo = _bare_tree(tmp_path)
    _write(
        repo,
        "us-zz/policies/reader.yaml",
        'format: rulespec/v1\nimports:\n  - "us:policies/agency/ta\\u0062le"\n'
        + READER_RULE,
    )
    interface = build_importer_interface(repo, OLD)
    assert [item.readers for item in interface.names] == [
        ("us-zz/policies/reader.yaml",)
    ]


def test_r1_co_scoped_reader_with_duplicate_key_is_unavailable(tmp_path):
    repo = _bare_tree(tmp_path)
    _write(
        repo,
        "us/regulations/reader.yaml",
        "format: rulespec/v1\nformat: rulespec/v1\n" + READER_RULE,
    )
    _write(
        repo,
        "programs/us-zz/p.yaml",
        "program: us-zz/p\nscope:\n  federal:\n    - policies/agency/table\n"
        "    - regulations/reader\n",
    )
    interface = build_importer_interface(repo, OLD)
    assert interface.unavailable is not None
    assert "us/regulations/reader.yaml" in interface.unavailable


def test_r1_non_mapping_module_is_unavailable(tmp_path):
    repo = _bare_tree(tmp_path)
    _write(repo, "us-zz/policies/list.yaml", "- a\n- b\n")
    assert build_importer_interface(repo, OLD).unavailable is not None


def test_r1_declared_but_unused_filled_input_is_binding_dropped(tmp_path, monkeypatch):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace(
        "'if filled_flag: household_size * 10 else: 0'", "'10'"
    )
    assert "name: filled_flag" in candidate
    assert _refuse(monkeypatch, interface, candidate) == [
        ("importer-interface/binding-dropped", "filled_flag")
    ]


def test_r1_scan_order_does_not_change_the_interface(tmp_path, monkeypatch):
    repo = _tree(tmp_path)
    first = build_importer_interface(repo, OLD)
    original = ii._module_files

    def reversed_files(root):
        return list(reversed(list(original(root))))

    monkeypatch.setattr(ii, "_module_files", reversed_files)
    assert build_importer_interface(repo, OLD) == first
    assert render_importer_interface_text(first) == render_importer_interface_text(
        build_importer_interface(repo, OLD)
    )


def test_r1_record_reaches_the_pipeline_in_refuse_mode(tmp_path, monkeypatch):
    from axiom_encode.harness.importer_interface import RemovalRecord

    interface = build_importer_interface(_tree(tmp_path), OLD)
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "refuse")
    without = _ci_result(tmp_path / "a", monkeypatch, interface)
    record = load_removal_record(
        {
            "schema": "axiom-encode/replacement-behavior-change/v1",
            "replaced": OLD,
            "removed_exports": [
                {"name": "base_amount", "reason": "not stated"},
                {"name": "extra_amount", "reason": "not stated"},
                {"name": "filled_flag", "reason": "not stated"},
            ],
        },
        OLD,
    )
    assert isinstance(record, RemovalRecord)
    waived = _ci_result(tmp_path / "b", monkeypatch, interface, record=record)

    checks = lambda result: [getattr(i, "check", None) for i in result.issues]  # noqa: E731
    assert "importer-interface/name-removed" in checks(without)
    assert "importer-interface/binding-dropped" in checks(without)
    assert not any(str(c).startswith("importer-interface/") for c in checks(waived))
    assert "importer_interface_report" not in waived.details


def test_r1_pipeline_refuses_a_wrong_record_type(tmp_path):
    from axiom_encode.harness.validator_pipeline import ValidatorPipeline

    with pytest.raises(TypeError, match="RemovalRecord"):
        ValidatorPipeline(
            policy_repo_path=tmp_path,
            axiom_rules_path=tmp_path,
            local_corpus_release=None,
            enable_oracles=False,
            enforce_repository_layout=False,
            importer_interface_record={"removed": ["x"]},
        )


# --- Composed prompt and budget ---------------------------------------------


def _prompt(workspace):
    from axiom_encode.harness.evals import _build_eval_prompt

    return _build_eval_prompt(
        citation="us/guidance/agency/table",
        mode="repo-augmented",
        workspace=workspace,
        context_files=workspace.context_files,
        target_file_name="table.yaml",
    )


PLAIN_BULLET = (
    "except for surfaces explicitly listed above under "
    "`Exact-oracle replacement contract`.\n"
)


def test_r1_composed_prompt_is_consistent_for_a_replacement_with_readers(tmp_path):
    prompt = _prompt(_workspace(tmp_path, "us/guidance/agency/table"))

    assert "=== BEGIN importer-interface.txt ===" in prompt
    assert "- `base_amount` (kind=derived" in prompt
    # The later compatibility bullet names the importer interface too; the
    # unqualified form (drop or rename anything not oracle-mapped) is gone.
    assert PLAIN_BULLET not in prompt
    assert (
        "`Exact-oracle replacement contract` and the names listed in "
        "`importer-interface.txt` under `Importer interface`."
    ) in prompt
    assert prompt.count("do not invent a rule for it") == 1


def test_r1_prompt_is_byte_identical_without_readers(tmp_path, monkeypatch):
    repo = _tree(tmp_path / "repos")

    def render(mode):
        monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", mode)
        workspace = prepare_eval_workspace(
            citation="us-zz/guidance/unrelated",
            runner=parse_runner_spec("openai:gpt-5.4"),
            output_root=tmp_path / "out",
            source_text="Synthetic text.",
            axiom_rules_path=repo / "us-zz",
            mode="repo-augmented",
            extra_context_paths=[repo / "us-zz/policies/unrelated.yaml"],
            target_relative_output="policies/unrelated.yaml",
        )
        assert workspace.importer_interface_text is None
        return _prompt(workspace)

    off, report = render("off"), render("report")
    assert off == report
    assert PLAIN_BULLET in report
    assert "importer-interface" not in report


def test_r1_prompt_with_readers_differs_from_off_only_by_the_interface(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "off")
    off = _prompt(_workspace(tmp_path, "us/guidance/agency/table"))
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "report")
    report = _prompt(_workspace(tmp_path, "us/guidance/agency/table"))

    assert PLAIN_BULLET in off
    assert "importer-interface" not in off
    section = report[
        report.index("\nImporter interface (") : report.index(
            "=== END importer-interface.txt ===\n"
        )
        + len("=== END importer-interface.txt ===\n")
    ]
    restored = report.replace(section, "").replace(
        PLAIN_BULLET.removesuffix(".\n")
        + " and the names listed in `importer-interface.txt` under "
        "`Importer interface`. Keep each of those names with its listed interface "
        "when the source text states it, except that its entity follows the source "
        "text; when the source text does not state one, leave it out and do not "
        "invent a rule for it.\n",
        PLAIN_BULLET,
    )
    assert restored == off


def test_the_listed_entity_does_not_bind_against_the_source(tmp_path, monkeypatch):
    """The three places state one rule, word for word.

    Known bad: a module on Person whose source states a household test. The
    interface asked for Person, and the scope check refuses Person there.
    """

    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "report")
    workspace = _workspace(tmp_path, "us/guidance/agency/table")
    prompt = " ".join(_prompt(workspace).split())
    [listed] = [
        line
        for line in (workspace.root / "importer-interface.txt").read_text().splitlines()
        if line.startswith("Other modules and programs read these names")
    ]
    assert listed == (
        "Other modules and programs read these names from this module. Keep each "
        "name with the same interface, but let its entity follow the source text: "
        "when the source states the rule for a household or a unit and the list says "
        "entity=Person, or the other way round, keep the name and use the entity of "
        "the source. Keep the listed entity when the source only names the same group "
        "in other words. Do not invent a rule that the source text does not state to "
        "keep a name; leave it out. In both cases the harness lists the readers to fix."
    )
    assert (
        "Keep each listed name with its listed interface when the source text states "
        "it. The entity is the exception: it follows the source text. When the source "
        "states the rule for a household or a unit and the list says `entity=Person`, "
        "or the other way round, keep the name and write the entity of the source. "
        "Keep the listed entity when the source only names the same group in other "
        "words, and for a name of the `Exact-oracle replacement contract`. Never write "
        "a rule that the source text does not state to keep a name: leave the name "
        "out. In both cases the harness reports the readers to fix. "
        "=== BEGIN importer-interface.txt ==="
    ) in prompt


def test_r1_interface_file_takes_its_share_of_the_context_budget(tmp_path, monkeypatch):
    repo_root = tmp_path / "repos"
    repo = _tree(repo_root)
    _write(repo, "us/policies/agency/table.test.yaml", "- name: case\n" + "#" * 10_000)

    def build(text):
        monkeypatch.setattr(
            evals, "render_importer_interface_text", lambda _interface: text
        )
        return prepare_eval_workspace(
            citation="us/guidance/agency/table",
            runner=parse_runner_spec("openai:gpt-5.4"),
            output_root=tmp_path / "out",
            source_text="Synthetic table text.",
            axiom_rules_path=repo / "us",
            mode="repo-augmented",
            extra_context_paths=[repo / OLD],
            target_relative_output="policies/agency/table.yaml",
        )

    from axiom_encode.harness.context_budget import MAX_EVAL_CONTEXT_TOTAL_CHARS

    small = build("Importer interface of x\n")
    assert not small.withheld_context_files
    filler = MAX_EVAL_CONTEXT_TOTAL_CHARS - 8_000
    large = build("Importer interface of x\n" + "y" * filler + "\n")
    withheld = [item.workspace_path for item in large.withheld_context_files]
    assert withheld == ["context/policies/agency/table.test.yaml"]
    manifest = json.loads(large.manifest_file.read_text())
    assert manifest["context_budget"]["required_input_chars"] >= filler


# --- Review r2 regressions --------------------------------------------------

TARGET_R2 = """\
format: rulespec/v1
rules:
  - name: amount
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    unit: USD
    versions:
      - effective_from: '2025-10-01'
        formula: '0'
  - name: delegation
    kind: source_relation
    source_relation:
      type: delegates
      target: us:policies/target#amount
"""


def test_r2_qualified_source_relation_reference_is_a_read(tmp_path, monkeypatch):
    repo = tmp_path / "rulespec-us"
    _write(repo, "us/policies/target.yaml", TARGET_R2)
    _write(
        repo,
        "us/policies/reader.yaml",
        """\
format: rulespec/v1
rules:
  - name: local_amount
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    unit: USD
    versions:
      - effective_from: '2025-10-01'
        formula: '7'
  - name: amount
    kind: source_relation
    source_relation:
      type: sets
      target: us:policies/target#amount
      value: us:policies/reader#local_amount
      basis:
        delegation: us:policies/target#delegation
""",
    )
    _write(
        repo,
        "us/policies/bundle.yaml",
        "format: rulespec/v1\nimports:\n  - us:policies/reader\n"
        "  - us:policies/target\nrules: []\n",
    )
    interface = build_importer_interface(repo, "us/policies/target.yaml")
    assert [item.name for item in interface.names] == ["amount", "delegation"]
    candidate = TARGET_R2.replace("  - name: amount\n", "  - name: other\n", 1)
    assert _refuse(monkeypatch, interface, candidate) == [
        ("importer-interface/name-removed", "amount")
    ]


@pytest.mark.parametrize(
    "where",
    [
        "metadata:\n      proof:\n        atoms:\n          - kind: import\n"
        "            import:\n              target: us:policies/agency/table#base_amount\n",
        "summary: reads policies/agency/table#base_amount\n",
    ],
)
def test_r2_qualified_reference_in_any_field_is_a_read(tmp_path, where):
    repo = _bare_tree(tmp_path)
    _write(
        repo,
        "us-zz/policies/reader.yaml",
        "format: rulespec/v1\nimports:\n  - us:policies/agency/table\nrules:\n"
        "  - name: base_amount\n    kind: parameter\n    dtype: Money\n    "
        + where
        + "    versions:\n      - effective_from: '2025-10-01'\n        formula: '1'\n",
    )
    interface = build_importer_interface(repo, OLD)
    assert [item.name for item in interface.names] == ["base_amount"]


def test_r2_qualified_reference_in_a_program_is_a_read(tmp_path):
    repo = _bare_tree(tmp_path)
    _write(
        repo,
        "programs/us-zz/p.yaml",
        "program: us-zz/p\nscope:\n  federal:\n    - policies/agency/table\n"
        "transformations:\n  - name: copy\n"
        "    formula: us:policies/agency/table#extra_amount\n",
    )
    names = {item.name for item in build_importer_interface(repo, OLD).names}
    assert "extra_amount" in names


def test_r2_any_occurrence_of_the_token_is_a_read(tmp_path):
    repo = _bare_tree(tmp_path)
    _write(
        repo,
        "us-zz/policies/reader.yaml",
        "format: rulespec/v1\nimports:\n  - us:policies/agency/table\n"
        "rules: []\nnote: us-zz:policies/agency/table#base_amount and "
        "us:policies/agency/tables#base_amount\n",
    )
    # Review r3: discovery over-approximates; any token occurrence counts.
    names = build_importer_interface(repo, OLD).names
    assert [item.name for item in names] == ["base_amount"]


def test_r2_comment_apostrophes_do_not_hide_a_read(tmp_path, monkeypatch):
    repo = _bare_tree(tmp_path)
    _write(
        repo,
        "us-zz/policies/reader.yaml",
        """\
format: rulespec/v1
imports:
  - us:policies/agency/table
rules:
  - name: total
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    versions:
      - effective_from: '2025-10-01'
        formula: |-
          # reader's explanation
          base_amount + 1
          # taxpayer's output
""",
    )
    interface = build_importer_interface(repo, OLD)
    assert [item.name for item in interface.names] == ["base_amount"]
    assert _refuse(monkeypatch, interface, _renamed_base()) == [
        ("importer-interface/name-removed", "base_amount")
    ]


def test_r2_binding_used_only_in_a_comment_is_dropped(tmp_path, monkeypatch):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace(
        "formula: 'if filled_flag: household_size * 10 else: 0'",
        "formula: |-\n          # filled_flag\n          10",
    )
    assert _refuse(monkeypatch, interface, candidate) == [
        ("importer-interface/binding-dropped", "filled_flag")
    ]


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("a + b", {"a", "b"}),
        ("# a's note\nb + 1\n# c's", {"b"}),
        ("x + 'it''s # not a comment' + y", {"x", "y"}),
        ('"a\\"b" + c', {"c"}),
        ('"""doc with d"""\ne', {"e"}),
        ("f # g\nh", {"f", "h"}),
        ("2025-10-01 + i_2 + 3.5", {"i_2"}),
        ("'unterminated j", {"unterminated", "j"}),
        ("k#l", {"k"}),
    ],
)
def test_r2_formula_identifiers_follow_the_engine_lexer(formula, expected):
    assert ii.formula_identifiers(formula) == expected


def test_r2_unlistable_target_directory_is_unavailable(tmp_path, monkeypatch):
    repo = _tree(tmp_path)
    real = ii.os.listdir
    blocked = (repo / "us/policies/agency").resolve()

    def listdir(path):
        if Path(path).resolve() == blocked:
            raise PermissionError("no list permission")
        return real(path)

    monkeypatch.setattr(ii.os, "listdir", listdir)
    interface = build_importer_interface(repo, OLD)
    assert interface.unavailable is not None
    assert _refuse(monkeypatch, interface, _renamed_base()) == [
        ("importer-interface/unavailable", None)
    ]


def test_r2_unlistable_module_directory_is_unavailable(tmp_path, monkeypatch):
    repo = _tree(tmp_path)
    real = ii.os.listdir
    blocked = (repo / "us-zz/policies").resolve()

    def listdir(path="."):
        if Path(path).resolve() == blocked:
            raise PermissionError("no list permission")
        return real(path)

    monkeypatch.setattr(ii.os, "listdir", listdir)
    assert build_importer_interface(repo, OLD).unavailable is not None


def test_r2_failed_lookup_is_unavailable_but_absence_is_empty(tmp_path, monkeypatch):
    repo = _tree(tmp_path)
    assert build_importer_interface(repo, "us/policies/agency/none.yaml").empty
    assert build_importer_interface(repo, "us/policies/none/table.yaml").empty
    real = ii.os.lstat

    def lstat(path, *args, **kwargs):
        if str(path).endswith("table.yaml"):
            raise PermissionError("denied")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(ii.os, "lstat", lstat)
    assert build_importer_interface(repo, OLD).unavailable is not None


def test_r2_symlinked_target_is_unavailable(tmp_path):
    repo = _tree(tmp_path)
    (repo / "us/policies/agency/link.yaml").symlink_to(repo / OLD)
    interface = build_importer_interface(repo, "us/policies/agency/link.yaml")
    assert interface.unavailable is not None


def test_r2_existing_target_interface_reports_unlistable_directory(
    tmp_path, monkeypatch
):
    repo = _tree(tmp_path)
    real = ii.os.listdir
    blocked = (repo / "us/policies/agency").resolve()
    monkeypatch.setattr(
        ii.os,
        "listdir",
        lambda path: (
            (_ for _ in ()).throw(PermissionError("x"))
            if Path(path).resolve() == blocked
            else real(path)
        ),
    )
    interface = _existing_target_importer_interface(
        repo / "us", Path("policies/agency/table.yaml")
    )
    assert interface is not None and interface.unavailable is not None


def _record_file(directory: Path, removed=("base_amount", "extra_amount")) -> Path:
    path = directory / "record.yaml"
    directory.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "schema: axiom-encode/replacement-behavior-change/v1\n"
        f"replaced: {OLD}\n"
        "removed_exports:\n"
        + "".join(f"  - name: {name}\n    reason: not stated\n" for name in removed)
    )
    return path


class _StopAtPipeline(Exception):
    pass


def _evaluate_until_pipeline(tmp_path, monkeypatch, record_path):
    repo = _tree(tmp_path / "repos")
    candidate = _write(tmp_path / "gen", "policies/agency/table.yaml", _renamed_base())
    seen: dict[str, object] = {}

    def spy(**kwargs):
        seen.update(kwargs)
        raise _StopAtPipeline

    monkeypatch.setattr(evals, "_eval_validator_pipeline", spy)
    monkeypatch.setattr(evals, "_eval_execution_git_origin", lambda **_k: None)
    with pytest.raises(_StopAtPipeline):
        evals._evaluate_artifact_in_scope(
            rulespec_file=candidate,
            policy_repo_root=repo / "us",
            axiom_rules_path=tmp_path / "engine",
            source_text="Synthetic.",
            local_corpus_release=None,
            importer_interface_record_path=record_path,
        )
    return seen


def test_r2_record_reaches_the_pipeline_from_the_evaluation_entry(
    tmp_path, monkeypatch
):
    record_path = _record_file(tmp_path / "harness")
    seen = _evaluate_until_pipeline(tmp_path, monkeypatch, record_path)
    record = seen["importer_interface_record"]
    assert record.removed == frozenset({"base_amount", "extra_amount"})
    assert seen["importer_interface"].path == OLD
    without = _evaluate_until_pipeline(tmp_path / "b", monkeypatch, None)
    assert without["importer_interface_record"] is None


def test_r2_evaluate_artifact_forwards_the_record_path(tmp_path, monkeypatch):
    import inspect

    assert (
        "importer_interface_record_path"
        in inspect.signature(evals.evaluate_artifact).parameters
    )
    seen: dict[str, object] = {}
    monkeypatch.setattr(
        evals, "_evaluate_artifact_in_scope", lambda **kwargs: seen.update(kwargs)
    )
    monkeypatch.setattr(evals, "_authoritative_corpus_scope", _null_scope)
    monkeypatch.setattr(evals, "_authoritative_rulespec_dependency_scope", _null_scope)
    evals.evaluate_artifact(
        rulespec_file=tmp_path / "x.yaml",
        policy_repo_root=tmp_path,
        axiom_rules_path=tmp_path,
        source_text="",
        local_corpus_release=None,
        importer_interface_record_path=tmp_path / "record.yaml",
    )
    assert seen["importer_interface_record_path"] == tmp_path / "record.yaml"


def _null_scope(*_args, **_kwargs):
    import contextlib

    return contextlib.nullcontext()


@pytest.mark.parametrize(
    ("where", "reason"),
    [
        ("checkout", "harness-owned"),
        ("candidate", "harness-owned"),
        ("other-module", "names"),
        ("bad-schema", "schema"),
    ],
)
def test_r3_unusable_record_never_raises_and_waives_nothing(
    tmp_path, monkeypatch, where, reason
):
    directory = {
        "checkout": tmp_path / "repos" / "rulespec-us" / "records",
        "candidate": tmp_path / "gen" / "policies" / "agency",
    }.get(where, tmp_path / "harness")
    record_path = _record_file(directory)
    if where == "other-module":
        record_path.write_text(
            record_path.read_text().replace(OLD, "us/policies/agency/other.yaml")
        )
    if where == "bad-schema":
        record_path.write_text("schema: wrong\n")
    seen = _evaluate_until_pipeline(tmp_path, monkeypatch, record_path)
    assert seen["importer_interface_record"] is None
    assert reason in seen["importer_interface_record_error"]
    assert str(tmp_path) not in seen["importer_interface_record_error"]


# Composed prompts of units the importer interface must not affect. The
# property is relative: for each unit, the prompt in every mode equals a
# reference prompt composed with every prompt-path helper that the importer
# interface added (#2432) bypassed, and with the pre-feature compatibility
# bullet kept below as a constant. So a change that the feature's code makes
# to an unaffected prompt fails here (including a change inside one of those
# helpers), while a change elsewhere in the prompt reaches both sides and
# passes. No prompt bytes are pinned, so a pull request that changes the
# prompt for its own reasons does not need to edit this test. "The prompt
# changed" is owned by the pinned prompt fixture (test_claude_api_context.py,
# tests/fixtures/openai-prompt-b314efc8.txt) and the prompt differential
# (scripts/prompt_differential.py).

# The compatibility bullet exactly as it was before #2432 (8caaacb47).
LEGACY_COMPATIBILITY_LINE = (
    "- Treat copied current target files as context, not as general backward "
    "compatibility contracts. You may drop, rename, rebuild, or defer existing "
    "executable rules, tests, imports, and local factual inputs when the source "
    "text, schema, canonical imports, or validation guardrails require a cleaner "
    "encoding, except for surfaces explicitly listed above under "
    "`Exact-oracle replacement contract`."
)


def _bypass_importer_interface_prompt_helpers(patch) -> None:
    """Take the importer interface out of the prompt path entirely.

    These are the prompt-path helpers #2432 added to ``harness/evals.py``:
    the workspace's interface lookup, the interface section, and the
    compatibility bullet (replaced by its pre-feature text).
    """

    patch.setattr(
        evals, "_existing_target_importer_interface", lambda *_args, **_kw: None
    )
    patch.setattr(evals, "_format_importer_interface_guidance", lambda _text: "")
    patch.setattr(
        evals,
        "_existing_target_compatibility_line",
        lambda _text: LEGACY_COMPATIBILITY_LINE,
    )


def _unaffected_prompts(base: Path) -> dict[str, str]:
    from axiom_encode.harness.evals import (
        _build_eval_prompt,
        parse_runner_spec,
        prepare_eval_workspace,
    )

    base = base.resolve()
    repo = base / "repos" / "rulespec-us"
    module = (
        "format: rulespec/v1\n"
        "module:\n  summary: Synthetic.\n"
        "rules:\n"
        "  - name: amount\n    kind: parameter\n    dtype: Money\n"
        "    versions:\n      - effective_from: '2025-10-01'\n        formula: '5'\n"
    )
    for relative in (
        "us/policies/agency/lone.yaml",
        "us/policies/agency/other/precedent.yaml",
    ):
        path = repo / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(module)
    cases = {
        "new-target": dict(
            citation="us/guidance/agency/new",
            extra_context_paths=[],
            target_relative_output="policies/agency/new.yaml",
        ),
        "replacement-without-readers": dict(
            citation="us/guidance/agency/lone",
            extra_context_paths=[repo / "us/policies/agency/lone.yaml"],
            target_relative_output="policies/agency/lone.yaml",
        ),
        "precedent-context": dict(
            citation="us/guidance/agency/fresh",
            extra_context_paths=[repo / "us/policies/agency/other/precedent.yaml"],
            target_relative_output="policies/agency/fresh.yaml",
        ),
    }
    prompts = {}
    for name, case in cases.items():
        workspace = prepare_eval_workspace(
            runner=parse_runner_spec("openai:gpt-5.4"),
            output_root=base / "out",
            source_text="Synthetic source text for one unit.",
            axiom_rules_path=repo / "us",
            mode="repo-augmented",
            **case,
        )
        assert workspace.importer_interface_text is None
        prompts[name] = _build_eval_prompt(
            citation=case["citation"],
            mode="repo-augmented",
            workspace=workspace,
            context_files=workspace.context_files,
            target_file_name=Path(case["target_relative_output"]).name,
        )
    return prompts


def test_r2_unaffected_prompts_do_not_depend_on_the_importer_interface(
    tmp_path, monkeypatch
):
    with monkeypatch.context() as patch:
        _bypass_importer_interface_prompt_helpers(patch)
        reference = _unaffected_prompts(tmp_path)
    assert set(reference) == {
        "new-target",
        "replacement-without-readers",
        "precedent-context",
    }
    for prompt in reference.values():
        assert "importer-interface" not in prompt
        assert LEGACY_COMPATIBILITY_LINE + "\n" in prompt
    for mode in ("off", "report", "refuse"):
        monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", mode)
        assert _unaffected_prompts(tmp_path) == reference, mode


def test_r2_legacy_bullet_is_the_pre_feature_text():
    assert LEGACY_COMPATIBILITY_LINE == evals._EXISTING_TARGET_COMPATIBILITY_LINE


def test_r2_bypass_really_removes_the_interface_from_a_replacement(
    tmp_path, monkeypatch
):
    # Guards the reference above: with readers, the same bypass must remove
    # the interface section and restore the legacy bullet, so the comparison
    # cannot pass by never reaching the feature's code.
    with_readers = _prompt(_workspace(tmp_path / "a", "us/guidance/agency/table"))
    assert "=== BEGIN importer-interface.txt ===" in with_readers
    assert LEGACY_COMPATIBILITY_LINE + "\n" not in with_readers
    _bypass_importer_interface_prompt_helpers(monkeypatch)
    without = _prompt(_workspace(tmp_path / "b", "us/guidance/agency/table"))
    assert "importer-interface" not in without
    assert LEGACY_COMPATIBILITY_LINE + "\n" in without


# --- Review r3 regressions --------------------------------------------------


def _reader_tree(tmp_path: Path, target: str, reader: str) -> Path:
    repo = tmp_path / "rulespec-us"
    _write(repo, "us/policies/target.yaml", target)
    _write(repo, "us/policies/reader.yaml", reader)
    return repo


def test_r3_relation_fragment_reference_is_a_read(tmp_path, monkeypatch):
    target = (
        "format: rulespec/v1\nrules:\n  - name: member_of_household\n"
        "    kind: data_relation\n    data_relation:\n      arity: 2\n"
    )
    reader = (
        "format: rulespec/v1\nimports:\n  - us:policies/target\nrules:\n"
        "  - name: members\n    kind: derived_relation\n    derived_relation:\n"
        "      source_relation: us:policies/target#relation.member_of_household\n"
    )
    repo = _reader_tree(tmp_path, target, reader)
    interface = build_importer_interface(repo, "us/policies/target.yaml")
    assert [item.name for item in interface.names] == ["member_of_household"]
    candidate = target.replace("member_of_household", "other_relation")
    assert _refuse(monkeypatch, interface, candidate) == [
        ("importer-interface/name-removed", "member_of_household")
    ]


@pytest.mark.parametrize("word", ["on", "off", "yes", "no"])
def test_r3_yaml_coerced_scalar_is_a_read(tmp_path, monkeypatch, word):
    target = (
        f"format: rulespec/v1\nrules:\n  - name: '{word}'\n    kind: parameter\n"
        "    dtype: Judgment\n    versions:\n      - effective_from: '2025-10-01'\n"
        "        formula: 'true'\n"
    )
    reader = (
        "format: rulespec/v1\nimports:\n  - us:policies/target\nrules:\n"
        "  - name: flag\n    kind: derived\n    entity: Household\n"
        "    dtype: Judgment\n    period: Month\n    versions:\n"
        f"      - effective_from: '2025-10-01'\n        formula: {word}\n"
    )
    repo = _reader_tree(tmp_path, target, reader)
    interface = build_importer_interface(repo, "us/policies/target.yaml")
    assert [item.name for item in interface.names] == [word]


def test_r3_local_source_relation_does_not_hide_a_bare_read(tmp_path, monkeypatch):
    target = (
        "format: rulespec/v1\nrules:\n  - name: amount\n    kind: parameter\n"
        "    dtype: Money\n    versions:\n      - effective_from: '2025-10-01'\n"
        "        formula: '3'\n"
    )
    reader = (
        "format: rulespec/v1\nimports:\n  - us:policies/target\nrules:\n"
        "  - name: amount\n    kind: source_relation\n    source_relation:\n"
        "      type: cites\n      target: us:policies/reader#result\n"
        "  - name: result\n    kind: derived\n    entity: Household\n"
        "    dtype: Money\n    period: Month\n    versions:\n"
        "      - effective_from: '2025-10-01'\n        formula: amount + 1\n"
    )
    repo = _reader_tree(tmp_path, target, reader)
    interface = build_importer_interface(repo, "us/policies/target.yaml")
    assert [item.name for item in interface.names] == ["amount"]
    assert _refuse(
        monkeypatch, interface, target.replace("name: amount", "name: other")
    ) == [("importer-interface/name-removed", "amount")]


def test_r3_failing_direntry_is_dir_cannot_hide_a_reader(tmp_path, monkeypatch):
    # os.walk swallows an error from DirEntry.is_dir and treats the entry as
    # a file. The walk here classifies entries with os.lstat, so a scandir
    # whose entries fail cannot hide the reader directory.
    repo = _bare_tree(tmp_path)
    _write(
        repo,
        "us/readers/real.yaml",
        "format: rulespec/v1\nimports:\n  - us:policies/agency/table\n" + READER_RULE,
    )

    class _Entry:
        def __init__(self, entry):
            self._entry = entry
            self.name = entry.name
            self.path = entry.path

        def is_dir(self, *args, **kwargs):
            raise PermissionError("is_dir failed")

        def is_file(self, *args, **kwargs):
            raise PermissionError("is_file failed")

        def is_symlink(self):
            raise PermissionError("is_symlink failed")

    real = ii.os.scandir

    class _Scandir:
        def __init__(self, path="."):
            self._inner = real(path)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self._inner.close()

        def __iter__(self):
            return (_Entry(entry) for entry in self._inner)

        def close(self):
            self._inner.close()

    monkeypatch.setattr(ii.os, "scandir", _Scandir)
    interface = build_importer_interface(repo, OLD)
    assert interface.unavailable is None
    assert [item.readers for item in interface.names] == [("us/readers/real.yaml",)]


def test_r3_lstat_error_on_any_entry_is_unavailable(tmp_path, monkeypatch):
    repo = _bare_tree(tmp_path)
    _write(repo, "us/readers/real.yaml", "format: rulespec/v1\nrules: []\n")
    real = ii.os.lstat

    def lstat(path, *args, **kwargs):
        if Path(path).name == "readers":
            raise PermissionError("denied")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(ii.os, "lstat", lstat)
    interface = build_importer_interface(repo, OLD)
    assert interface.unavailable is not None
    assert _refuse(monkeypatch, interface, _renamed_base()) == [
        ("importer-interface/unavailable", None)
    ]


def test_r3_entry_vanishing_after_listing_is_unavailable(tmp_path, monkeypatch):
    repo = _bare_tree(tmp_path)
    real = ii.os.listdir

    def listdir(path="."):
        names = real(path)
        return names + ["ghost.yaml"] if Path(path).name == "agency" else names

    monkeypatch.setattr(ii.os, "listdir", listdir)
    assert build_importer_interface(repo, OLD).unavailable is not None


@pytest.mark.parametrize(
    "keep",
    [
        "    description: filled_flag is caller supplied\n",
        "    metadata:\n      note: filled_flag\n",
        "    verification:\n      filled_flag: true\n",
    ],
)
def test_r3_text_or_keys_do_not_keep_a_binding(tmp_path, monkeypatch, keep):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace(
        "'if filled_flag: household_size * 10 else: 0'", "'0'"
    ).replace(
        "  - name: base_amount\n    kind: derived\n",
        "  - name: base_amount\n    kind: derived\n" + keep,
    )
    found = _refuse(monkeypatch, interface, candidate)
    assert ("importer-interface/binding-dropped", "filled_flag") in found


def test_r3_binding_named_like_a_key_is_not_kept_by_the_key(tmp_path, monkeypatch):
    from axiom_encode.harness.importer_interface import BoundName

    interface = ii.ImporterInterface(
        target="us:policies/agency/table",
        path=OLD,
        sha256="0",
        bound=(BoundName(name="period", binders=("programs/x.yaml",)),),
    )
    assert _refuse(monkeypatch, interface, OLD_MODULE) == [
        ("importer-interface/binding-dropped", "period")
    ]


@pytest.mark.parametrize(
    ("field", "kept"),
    [
        # Review r4: with versions, the rule-level formula is not evaluated.
        ("    formula: filled_flag\n", False),
        ("    indexed_by: filled_flag\n", True),
        ("    default: filled_flag\n", False),
        ("    label: filled_flag\n", False),
    ],
)
def test_r3_only_evaluated_fields_keep_a_binding(tmp_path, monkeypatch, field, kept):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace(
        "'if filled_flag: household_size * 10 else: 0'", "'0'"
    ).replace(
        "  - name: extra_amount\n    kind: parameter\n",
        "  - name: extra_amount\n    kind: parameter\n" + field,
    )
    found = [
        item
        for item in _refuse(monkeypatch, interface, candidate)
        if item[0] == "importer-interface/binding-dropped"
    ]
    expected = [] if kept else [("importer-interface/binding-dropped", "filled_flag")]
    assert found == expected


@pytest.mark.parametrize("mode", ["off", "report", "refuse"])
def test_r3_bad_record_through_evaluate_artifact(tmp_path, monkeypatch, mode):
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", mode)
    record_path = _record_file(tmp_path / "harness")
    record_path.write_text("schema: wrong\n")
    repo = _tree(tmp_path / "repos")
    candidate = _write(tmp_path / "gen", "policies/agency/table.yaml", _renamed_base())
    seen: dict[str, object] = {}

    def spy(**kwargs):
        seen.update(kwargs)
        raise _StopAtPipeline

    monkeypatch.setattr(evals, "_eval_validator_pipeline", spy)
    monkeypatch.setattr(evals, "_eval_execution_git_origin", lambda **_k: None)
    monkeypatch.setattr(evals, "_authoritative_corpus_scope", _null_scope)
    monkeypatch.setattr(evals, "_authoritative_rulespec_dependency_scope", _null_scope)
    with pytest.raises(_StopAtPipeline):
        evals.evaluate_artifact(
            rulespec_file=candidate,
            policy_repo_root=repo / "us",
            axiom_rules_path=tmp_path / "engine",
            source_text="Synthetic.",
            local_corpus_release=None,
            importer_interface_record_path=record_path,
        )
    assert seen["importer_interface_record"] is None
    if mode == "off":
        assert seen["importer_interface_record_error"] is None
        assert seen["importer_interface"] is None
        return
    error = seen["importer_interface_record_error"]
    assert "schema" in error
    blocking, report = run_importer_interface_check(
        _renamed_base(),
        seen["importer_interface"],
        record=seen["importer_interface_record"],
        record_error=error,
    )
    checks = [item["check"] for item in report]
    assert checks[0] == "importer-interface/record-invalid"
    assert "importer-interface/name-removed" in checks
    if mode == "report":
        assert blocking == []
    else:
        assert [issue.check for issue in blocking][0] == (
            "importer-interface/record-invalid"
        )


def test_r3_bad_record_in_the_ci_step(tmp_path, monkeypatch):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    from axiom_encode.harness import validator_pipeline

    original = validator_pipeline.ValidatorPipeline.__init__

    def with_error(self, *args, **kwargs):
        kwargs["importer_interface_record_error"] = "removal record schema must be x"
        original(self, *args, **kwargs)

    monkeypatch.setattr(validator_pipeline.ValidatorPipeline, "__init__", with_error)
    reported = _ci_result(tmp_path / "a", monkeypatch, interface)
    assert reported.details["importer_interface_report"][0]["check"] == (
        "importer-interface/record-invalid"
    )
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", "refuse")
    refused = _ci_result(tmp_path / "b", monkeypatch, interface)
    assert "importer-interface/record-invalid" in [
        getattr(issue, "check", None) for issue in refused.issues
    ]


def _walk_steps(size: int) -> int:
    """Edge lookups of the reverse walk plus the labelling on a chain."""

    edges = {OLD: set()}
    previous = OLD
    for index in range(size):
        path = f"us/chain/m{index:05d}.yaml"
        edges[path] = {previous}
        previous = path
    visits = 0

    class _Counting(dict):
        def get(self, key, default=None):
            nonlocal visits
            visits += 1
            return super().get(key, default)

    reaching = ii._reaching(_Counting(ii._reverse(edges)), OLD)
    labels: dict[str, str] = {}
    ii._label_closures(
        _Counting(edges), [(path, (path,)) for path in sorted(reaching)], labels
    )
    assert len(labels) == size + 1
    return visits


def test_r3_closure_labelling_is_linear_not_quadratic():
    # Every module of a chain is a root whose closure is the rest of the
    # chain: materialised closures cost n^2/2 visits, the shared walk n.
    small, large = _walk_steps(1_000), _walk_steps(4_000)
    assert large <= 5 * small
    assert large < 4_000 * 4_000 // 100


# --- Review r4 regressions --------------------------------------------------

GATE_TARGET = """\
format: rulespec/v1
rules:
  - name: snap_income_eligible
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2025-01-01'
        formula: 'false'
  - name: seed_flag
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2025-01-01'
        formula: 'true'
"""


def _base_tree(tmp_path: Path, program: str | None = None) -> Path:
    repo = tmp_path / "rulespec-us"
    _write(repo, "us/policies/base.yaml", GATE_TARGET)
    if program is not None:
        _write(repo, "programs/us/snap.yaml", program)
    return repo


def test_r4_generating_program_reads_every_export(tmp_path, monkeypatch):
    repo = _base_tree(
        tmp_path,
        "program: us/snap\nperiod: '2025'\nscope: {federal: [policies/base]}\n"
        "outputs: [snap_eligible]\nauto_gate_outputs: [snap_eligible]\n"
        "transformations:\n- {pattern: all_of, name: snap_eligible, "
        "conditions: [seed_flag], entity: Household, period: Month, "
        "effective_from: '2025-01-01'}\n",
    )
    interface = build_importer_interface(repo, "us/policies/base.yaml")
    readers = {item.name: item.readers for item in interface.names}
    assert readers == {
        "seed_flag": ("programs/us/snap.yaml",),
        "snap_income_eligible": ("programs/us/snap.yaml",),
    }
    candidate = GATE_TARGET.replace("snap_income_eligible", "other_gate")
    assert _refuse(monkeypatch, interface, candidate) == [
        ("importer-interface/name-removed", "snap_income_eligible")
    ]


@pytest.mark.parametrize("key", ["transformations", "auto_gate_outputs"])
def test_r4_each_generating_key_alone_reads_every_export(tmp_path, key):
    body = {
        "transformations": "transformations:\n- {pattern: all_of, name: x, "
        "conditions: [y], entity: Household, period: Month, "
        "effective_from: '2025-01-01'}\n",
        "auto_gate_outputs": "auto_gate_outputs: [x]\n",
    }[key]
    repo = _base_tree(
        tmp_path,
        "program: us/snap\nperiod: '2025'\nscope: {federal: [policies/base]}\n"
        "outputs: [x]\n" + body,
    )
    names = build_importer_interface(repo, "us/policies/base.yaml").names
    assert [item.name for item in names] == ["seed_flag", "snap_income_eligible"]


def test_r4_scoped_program_without_generating_keys_reads_only_its_names(tmp_path):
    repo = _base_tree(
        tmp_path,
        "program: us/snap\nperiod: '2025'\nscope: {federal: [policies/base]}\n"
        "outputs: [seed_flag]\n",
    )
    names = build_importer_interface(repo, "us/policies/base.yaml").names
    assert [item.name for item in names] == ["seed_flag"]


def test_r4_program_without_scope_reads_every_export(tmp_path, monkeypatch):
    repo = _base_tree(
        tmp_path, "program: us/benefit\nperiod: '2025'\noutputs: [anything_else]\n"
    )
    interface = build_importer_interface(repo, "us/policies/base.yaml")
    assert [item.name for item in interface.names] == [
        "seed_flag",
        "snap_income_eligible",
    ]
    assert _refuse(
        monkeypatch, interface, GATE_TARGET.replace("seed_flag", "renamed")
    ) == [("importer-interface/name-removed", "seed_flag")]


def test_r4_composer_inference_pulls_the_target_into_a_program(tmp_path):
    # The scoped module uses `seed_flag` without importing the target; the
    # composer's corpus index resolves the producer and composes it.
    repo = _base_tree(
        tmp_path,
        "program: us/snap\nperiod: '2025'\nscope: {federal: [regulations/user]}\n"
        "outputs: [total]\n",
    )
    _write(
        repo,
        "us/regulations/user.yaml",
        "format: rulespec/v1\nrules:\n  - name: total\n    kind: derived\n"
        "    entity: Household\n    dtype: Judgment\n    period: Month\n"
        "    versions:\n      - effective_from: '2025-01-01'\n"
        "        formula: seed_flag\n",
    )
    interface = build_importer_interface(repo, "us/policies/base.yaml")
    readers = {item.name: item.readers for item in interface.names}
    assert readers == {
        "seed_flag": (
            "us/regulations/user.yaml (runs with the target in programs/us/snap.yaml)",
        )
    }


def test_r4_path_shaped_name_is_discovered(tmp_path, monkeypatch):
    target = (
        "format: rulespec/v1\nrules:\n  - name: foo/bar\n    kind: parameter\n"
        "    dtype: Money\n    versions:\n      - effective_from: '2025-01-01'\n"
        "        formula: '1'\n"
    )
    reader = (
        "format: rulespec/v1\nimports:\n  - us:policies/target\nrules:\n"
        "  - name: total\n    kind: derived\n    entity: Household\n"
        "    dtype: Money\n    period: Month\n    versions:\n"
        "      - effective_from: '2025-01-01'\n        formula: foo/bar + 1\n"
    )
    repo = _reader_tree(tmp_path, target, reader)
    interface = build_importer_interface(repo, "us/policies/target.yaml")
    assert [item.name for item in interface.names] == ["foo/bar"]
    assert _refuse(monkeypatch, interface, target.replace("foo/bar", "foo/baz")) == [
        ("importer-interface/name-removed", "foo/bar")
    ]


@pytest.mark.parametrize(
    ("text", "found"),
    [
        ("x = foo/bar + 1", True),
        ("x = a/foo/bar", True),  # over-approximation: bounded substring
        ("x = foo/bars", False),
        ("x = myfoo/bar", False),
        ("'foo/bar'", True),
    ],
)
def test_r4_bounded_matching_of_path_names(text, found):
    matcher = ii._NameMatcher({"foo/bar"})
    assert (matcher.found(text.encode(), {"t": text}) == {"foo/bar"}) is found


@pytest.mark.parametrize(
    ("formula", "expected"),
    [
        ("foo/filled_flag + 1", {"foo/filled_flag"}),
        ("a/b/c * d", {"a/b/c", "d"}),
        ("x / y", {"x", "y"}),
        ("x/ 2", {"x"}),
        ("x/_y", {"x/_y"}),
    ],
)
def test_r4_formula_paths_are_whole_tokens(formula, expected):
    assert ii.formula_identifiers(formula) == expected


def test_r4_path_containing_the_bound_name_does_not_keep_it(tmp_path, monkeypatch):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    candidate = OLD_MODULE.replace(
        "'if filled_flag: household_size * 10 else: 0'", "'foo/filled_flag + 0'"
    )
    found = _refuse(monkeypatch, interface, candidate)
    assert ("importer-interface/binding-dropped", "filled_flag") in found


def test_r4_rule_level_formula_counts_only_without_versions(tmp_path, monkeypatch):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    with_versions = OLD_MODULE.replace(
        "'if filled_flag: household_size * 10 else: 0'", "'0'"
    ).replace(
        "  - name: base_amount\n    kind: derived\n",
        "  - name: base_amount\n    kind: derived\n    formula: filled_flag\n",
    )
    assert ("importer-interface/binding-dropped", "filled_flag") in _refuse(
        monkeypatch, interface, with_versions
    )
    assert ii._consumed_names(
        {"r": {"name": "r", "formula": "filled_flag", "versions": []}}
    ) == {"filled_flag"}
    assert (
        ii._consumed_names(
            {"r": {"formula": "filled_flag", "versions": [{"formula": "0"}]}}
        )
        == set()
    )


@pytest.mark.parametrize(
    "bad",
    [
        {"removed_exports": 1},
        {"interface_changes": 1},
        {"removed_exports": "base_amount"},
        {"removed_exports": [1]},
        {"interface_changes": {"name": "x", "reason": "y"}},
    ],
)
def test_r4_malformed_record_collections_are_value_errors(bad):
    record = {
        "schema": "axiom-encode/replacement-behavior-change/v1",
        "replaced": OLD,
        **bad,
    }
    with pytest.raises(ValueError):
        load_removal_record(record, OLD)


@pytest.mark.parametrize("mode", ["report", "refuse"])
@pytest.mark.parametrize(
    "body", ["removed_exports: 1\n", "interface_changes: 1\n", "- not a mapping\n"]
)
def test_r4_malformed_record_never_raises_from_evaluate_artifact(
    tmp_path, monkeypatch, mode, body
):
    monkeypatch.setattr(ii, "IMPORTER_INTERFACE_MODE", mode)
    record_path = tmp_path / "harness" / "record.yaml"
    record_path.parent.mkdir(parents=True)
    if body.startswith("-"):
        record_path.write_text(body)
    else:
        record_path.write_text(
            "schema: axiom-encode/replacement-behavior-change/v1\n"
            f"replaced: {OLD}\n" + body
        )
    seen = _evaluate_artifact_until_pipeline(tmp_path, monkeypatch, record_path)
    assert seen["importer_interface_record"] is None
    assert seen["importer_interface_record_error"]


def test_r4_unexpected_record_error_never_raises(tmp_path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("unexpected")

    monkeypatch.setattr(evals, "load_removal_record", boom)
    seen = _evaluate_artifact_until_pipeline(
        tmp_path, monkeypatch, _record_file(tmp_path / "harness")
    )
    assert seen["importer_interface_record_error"] == "unexpected"


def _evaluate_artifact_until_pipeline(tmp_path, monkeypatch, record_path):
    repo = _tree(tmp_path / "repos")
    candidate = _write(tmp_path / "gen", "policies/agency/table.yaml", _renamed_base())
    seen: dict[str, object] = {}

    def spy(**kwargs):
        seen.update(kwargs)
        raise _StopAtPipeline

    monkeypatch.setattr(evals, "_eval_validator_pipeline", spy)
    monkeypatch.setattr(evals, "_eval_execution_git_origin", lambda **_k: None)
    monkeypatch.setattr(evals, "_authoritative_corpus_scope", _null_scope)
    monkeypatch.setattr(evals, "_authoritative_rulespec_dependency_scope", _null_scope)
    with pytest.raises(_StopAtPipeline):
        evals.evaluate_artifact(
            rulespec_file=candidate,
            policy_repo_root=repo / "us",
            axiom_rules_path=tmp_path / "engine",
            source_text="Synthetic.",
            local_corpus_release=None,
            importer_interface_record_path=record_path,
        )
    return seen


def test_r4_short_suffix_jurisdiction_is_scanned(tmp_path, monkeypatch):
    repo = _bare_tree(tmp_path)
    _write(
        repo,
        "us-x/policies/reader.yaml",
        "format: rulespec/v1\nimports:\n  - us:policies/agency/table\n" + READER_RULE,
    )
    interface = build_importer_interface(repo, OLD)
    assert [item.readers for item in interface.names] == [
        ("us-x/policies/reader.yaml",)
    ]


@pytest.mark.parametrize(
    ("name", "accepted"),
    [
        ("us", True),
        ("us-x", True),
        ("us-ny", True),
        ("us-1", True),
        ("us-ny-nyc", True),
        ("usa", False),
        ("u", False),
        ("us-", False),
        ("us--x", False),
        ("US", False),
        ("us-X", False),
        ("programs", False),
        ("tests", False),
    ],
)
def test_r4_repo_prefix_follows_the_engine(name, accepted):
    assert ii.is_repo_prefix(name) is accepted


# --- Review r5 regressions --------------------------------------------------


@pytest.fixture(autouse=True)
def _fresh_interface_cache():
    ii._INTERFACE_CACHE.clear()
    yield
    ii._INTERFACE_CACHE.clear()


def _alias_bomb(levels: int = 8, width: int = 8) -> str:
    lines = [
        "format: rulespec/v1",
        "rules:",
        "  - name: unrelated_bomb",
        "    kind: parameter",
        "    dtype: Money",
        "    metadata:",
        "      level0: &a0 [leaf]",
    ]
    for level in range(1, levels + 1):
        refs = ", ".join(f"*a{level - 1}" for _ in range(width))
        lines.append(f"      level{level}: &a{level} [{refs}]")
    lines += [
        "    versions:",
        "      - effective_from: '2025-01-01'",
        "        formula: '1'",
    ]
    return "\n".join(lines) + "\n"


def test_r5_alias_bomb_module_is_scanned_in_linear_work(tmp_path, monkeypatch):
    bomb = _alias_bomb()
    assert len(bomb.encode()) < 700
    repo = _tree(tmp_path)
    _write(repo, "us-zz/policies/bomb.yaml", bomb)
    visited: list[int] = []
    original = ii.walk_strings

    def counting(value):
        found = original(value)
        visited.append(len(found))
        return found

    monkeypatch.setattr(ii, "walk_strings", counting)
    interface = build_importer_interface(repo, OLD)
    assert interface.unavailable is None
    assert {item.name for item in interface.names} == {"base_amount", "extra_amount"}
    # 8**8 = 16,777,216 leaves when expanded; the walk sees each node once.
    assert max(visited) < 200


def test_r5_alias_bomb_in_the_target_is_unavailable(tmp_path):
    repo = _tree(tmp_path)
    _write(repo, "us/policies/agency/bomb.yaml", _alias_bomb())
    interface = build_importer_interface(repo, "us/policies/agency/bomb.yaml")
    assert interface.unavailable is not None
    assert "aliases" in interface.unavailable


def test_r5_alias_bomb_candidate_gets_no_finding_here(tmp_path):
    interface = build_importer_interface(_tree(tmp_path), OLD)
    assert find_importer_interface_issues(_alias_bomb(), interface) == []


def test_r5_expanded_size_is_bounded_and_memoised():
    import yaml as _yaml

    payload = _yaml.safe_load(_alias_bomb())
    assert ii.expanded_size(payload) > ii.MAX_EXPANDED_NODES
    assert ii.expanded_size({"a": [1, 2]}) == 5  # mapping, key, list, 2 items
    cyclic: list = []
    cyclic.append(cyclic)
    assert ii.expanded_size(cyclic) > ii.MAX_EXPANDED_NODES


def _one_name_graph_steps(size: int) -> int:
    paths = [f"us/m/m{index:05d}.yaml" for index in range(size)]
    imports = {path: set() for path in paths}
    uses = {path: {"income"} for path in paths}
    producers = {"income": set(paths)}
    graph = ii._ComposerGraph(imports, uses, producers)
    reached = graph.reaching(paths[0])
    assert len(reached) == size
    labels: dict[str, str] = {}
    graph.label([(path, (path,)) for path in paths], labels)
    assert len(labels) == size
    return graph.steps


def test_r5_composer_graph_is_linear_when_every_module_defines_one_name():
    small, large = _one_name_graph_steps(1_000), _one_name_graph_steps(4_000)
    assert large <= 5 * small
    assert large < 4_000 * 4_000 // 100


def test_r5_composer_graph_on_files_stays_small(tmp_path):
    repo = _bare_tree(tmp_path)
    for index in range(300):
        _write(
            repo,
            f"us/many/m{index:03d}.yaml",
            "format: rulespec/v1\nrules:\n  - name: income\n    kind: parameter\n"
            "    dtype: Money\n    versions:\n      - effective_from: '2025-01-01'\n"
            "        formula: '1'\n",
        )
    interface = build_importer_interface(repo, OLD)
    assert interface.unavailable is None


def test_r5_one_scan_per_base_snapshot(tmp_path, monkeypatch):
    repo = _tree(tmp_path)
    calls: list[str] = []
    original = ii._build

    def counting(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(ii, "_build", counting)
    relative = Path("policies/agency/table.yaml")
    first = _existing_target_importer_interface(repo / "us", relative)
    for _ in range(5):
        assert _existing_target_importer_interface(repo / "us", relative) == first
    assert calls == [OLD]
    # A change to any scanned file is a new snapshot.
    reader = repo / "us/regulations/direct.yaml"
    reader.write_text(reader.read_text() + "# changed\n")
    _existing_target_importer_interface(repo / "us", relative)
    assert calls == [OLD, OLD]


def test_r5_repeated_evaluations_scan_once(tmp_path, monkeypatch):
    calls: list[str] = []
    original = ii._build

    def counting(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(ii, "_build", counting)
    repo = _tree(tmp_path / "repos")
    candidate = _write(tmp_path / "gen", "policies/agency/table.yaml", _renamed_base())

    def spy(**_kwargs):
        raise _StopAtPipeline

    monkeypatch.setattr(evals, "_eval_validator_pipeline", spy)
    monkeypatch.setattr(evals, "_eval_execution_git_origin", lambda **_k: None)
    for round_index in range(4):
        candidate.write_text(_renamed_base() + f"# repair {round_index}\n")
        with pytest.raises(_StopAtPipeline):
            evals._evaluate_artifact_in_scope(
                rulespec_file=candidate,
                policy_repo_root=repo / "us",
                axiom_rules_path=tmp_path / "engine",
                source_text="Synthetic.",
                local_corpus_release=None,
            )
    assert calls == [OLD]


def test_r5_cache_is_bounded():
    assert ii.MAX_CACHED_INTERFACES >= 1


@pytest.mark.parametrize("kind", ["yml", "symlink"])
def test_r5_unscanned_program_file_is_unavailable(tmp_path, monkeypatch, kind):
    repo = _base_tree(tmp_path)
    spec = "program: us/snap\nperiod: '2025'\nscope: {federal: [policies/base]}\n"
    spec += "outputs: [seed_flag]\n"
    if kind == "yml":
        _write(repo, "programs/us/p.yml", spec)
    else:
        real = _write(tmp_path / "elsewhere", "p.yaml", spec)
        (repo / "programs/us").mkdir(parents=True)
        (repo / "programs/us/p.yaml").symlink_to(real)
    interface = build_importer_interface(repo, "us/policies/base.yaml")
    assert interface.unavailable is not None
    assert _refuse(
        monkeypatch, interface, GATE_TARGET.replace("seed_flag", "renamed")
    ) == [("importer-interface/unavailable", None)]


def test_r5_escaped_input_spelling_is_found_for_program_bindings(tmp_path):
    target = (
        'format: rulespec/v1\ninputs:\n  - name: "filled_\\u0066lag"\n'
        "    dtype: Judgment\n    entity: Household\n    period: Month\n"
        "rules:\n  - name: amount\n    kind: derived\n    entity: Household\n"
        "    dtype: Money\n    period: Month\n    versions:\n"
        "      - effective_from: '2025-01-01'\n"
        '        formula: "if filled_\\u0066lag: 1 else: 0"\n'
    )
    repo = tmp_path / "rulespec-us"
    _write(repo, "us/policies/target.yaml", target)
    _write(
        repo,
        "programs/us/p.yaml",
        "program: us/p\nperiod: '2025'\nscope: {federal: [policies/target]}\n"
        "outputs: [amount]\ntransformations:\n- {pattern: all_of, name: filled_flag, "
        "conditions: [x], entity: Household, period: Month, "
        "effective_from: '2025-01-01'}\n",
    )
    interface = build_importer_interface(repo, "us/policies/target.yaml")
    assert [item.name for item in interface.bound] == ["filled_flag"]


def test_r6_equal_length_edit_with_restored_mtime_is_a_new_snapshot(
    tmp_path, monkeypatch
):
    # Review r6: the cache key must follow content, not metadata.
    repo = _bare_tree(tmp_path)
    reader = _write(
        repo,
        "us-zz/policies/reader.yaml",
        "format: rulespec/v1\nimports:\n  - us:policies/agency/table\nrules:\n"
        "  - name: total\n    kind: derived\n    entity: Household\n"
        "    dtype: Money\n    period: Month\n    versions:\n"
        "      - effective_from: '2025-10-01'\n        formula: '11111111111'\n",
    )
    relative = Path("policies/agency/table.yaml")
    warm = _existing_target_importer_interface(repo / "us", relative)
    assert warm is None  # no export is read yet
    before = os.stat(reader)
    edited = reader.read_text().replace("'11111111111'", "'base_amount'")
    assert len(edited) == len(reader.read_text())
    with open(reader, "r+", encoding="utf-8") as handle:  # in place: same inode
        handle.write(edited)
    os.utime(reader, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = os.stat(reader)
    assert (after.st_size, after.st_mtime_ns, after.st_ino) == (
        before.st_size,
        before.st_mtime_ns,
        before.st_ino,
    )
    interface = _existing_target_importer_interface(repo / "us", relative)
    assert interface is not None
    assert [item.name for item in interface.names] == ["base_amount"]
    assert _refuse(monkeypatch, interface, _renamed_base()) == [
        ("importer-interface/name-removed", "base_amount")
    ]
