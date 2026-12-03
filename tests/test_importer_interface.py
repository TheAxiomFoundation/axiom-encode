"""Importer interface of a replaced module: computation, carrier and check.

All fixtures are synthetic: a small RuleSpec tree with a federal table
module, a direct importer, a composition module, a State module that reads
through the composition module, a program spec, and an unrelated module.
"""

from __future__ import annotations

import json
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
  - name: unread_amount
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


def test_a_module_that_defines_the_name_itself_is_not_a_reader(tmp_path):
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
    assert "us-zz/policies/own.yaml" not in readers["extra_amount"]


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
    monkeypatch.setattr(ii, "_load_yaml", _small_cap_loader(64))
    _write(
        repo,
        "us-zz/policies/reader.yaml",
        'format: rulespec/v1\nimports:\n  - "us:policies/agency/ta\\u0062le"\n'
        + READER_RULE
        + "# "
        + "padding " * 20
        + "\n",
    )
    interface = build_importer_interface(repo, OLD)
    assert interface.unavailable is not None
    assert "us-zz/policies/reader.yaml" in interface.unavailable
    assert _refuse(monkeypatch, interface, _renamed_base()) == [
        ("importer-interface/unavailable", None)
    ]


def _small_cap_loader(limit):
    from axiom_encode.replacement_check import ReplacementCheckError, _load_yaml

    def load(path, label):
        if label == "module" and path.stat().st_size > limit:
            raise ReplacementCheckError(f"{label} exceeds the size limit")
        return _load_yaml(path, label)

    return load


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
    original = ii._rulespec_files

    def reversed_files(root):
        return list(reversed(list(original(root))))

    monkeypatch.setattr(ii, "_rulespec_files", reversed_files)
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
        "when the source text states it; when the source text does not state one, "
        "leave it out and do not invent a rule for it.\n",
        PLAIN_BULLET,
    )
    assert restored == off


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
