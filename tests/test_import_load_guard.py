"""The import guard: ancestor-unit imports and imports of modules that do not load."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom_encode import cli
from axiom_encode.checks import ValidationIssue, load_checks
from axiom_encode.harness import evals
from axiom_encode.harness import import_load_guard as guard
from axiom_encode.harness.validator_pipeline import ValidatorPipeline

PARENT = """format: rulespec/v1
module:
  summary: Parent section.
rules:
  - name: base_amount
    kind: parameter
    dtype: Money
    unit: USD
    versions:
      - effective_from: '2025-01-01'
        formula: '100'
"""

# The engine refuses the removed plural field when it loads the module.
UNLOADABLE = """format: rulespec/v1
module:
  summary: Section that does not load.
  source_verification:
    corpus_citation_paths:
    - us/regulation/1/1/2
    - us/regulation/1/1/3
rules:
  - name: broken_amount
    kind: parameter
    dtype: Money
    unit: USD
    versions:
      - effective_from: '2025-01-01'
        formula: '100'
"""


def _child(import_item: str, name: str) -> str:
    return f"""format: rulespec/v1
module:
  summary: Paragraph.
imports:
  - {import_item}
rules:
  - name: doubled_amount
    kind: derived
    entity: Person
    dtype: Money
    unit: USD
    period: Year
    versions:
      - effective_from: '2025-01-01'
        formula: {name} * 2
"""


def _tree(tmp_path: Path) -> Path:
    root = tmp_path / "rulespec-us" / "us"
    section = root / "regulations" / "1-cfr" / "1"
    (section / "1").mkdir(parents=True)
    (section / "1.yaml").write_text(PARENT)
    (section / "2.yaml").write_text(UNLOADABLE)
    (section / "1" / "a.yaml").write_text(
        _child("us:regulations/1-cfr/1/1#base_amount", "base_amount")
    )
    (section / "1" / "b.yaml").write_text(
        _child("us:regulations/1-cfr/1/2#broken_amount", "broken_amount")
    )
    (section / "3.yaml").write_text(
        _child("us:regulations/1-cfr/1/1#base_amount", "base_amount")
    )
    return root


@pytest.fixture(autouse=True)
def _fresh_probe_cache():
    guard.clear_probe_cache()
    yield
    guard.clear_probe_cache()


def test_checks_are_declared_in_the_compile_gate():
    checks = load_checks()
    for check_id in (
        "compile:import/ancestor-module",
        "compile:import/target-does-not-load",
    ):
        assert checks[check_id].gate == "compile"
        assert checks[check_id].cause == "encoder_output"


def test_ancestor_bases_are_the_strict_path_prefixes():
    bases = guard.ancestor_module_bases(Path("regulations/7-cfr/273/7/a/1.yaml"), "us")
    assert "us:regulations/7-cfr/273/7" in bases
    assert "us:regulations/7-cfr/273/7/a" in bases
    assert "us:regulations/7-cfr/273/7/a/1" not in bases
    assert "us:regulations/7-cfr/273/5" not in bases
    assert guard.ancestor_module_bases(Path("a.yaml"), "us") == set()
    assert guard.ancestor_module_bases(Path("a/b.yaml"), "") == set()


def test_ancestor_import_is_a_typed_issue_with_the_named_input_hint():
    payload = {
        "imports": [
            "us:regulations/7-cfr/273/7#exempt",
            "us:regulations/7-cfr/273/7#limit",
            "us:regulations/7-cfr/273/5#student_eligible",
        ]
    }
    issues = guard.ancestor_import_issues(
        payload,
        target_rel=Path("regulations/7-cfr/273/7/b/1.yaml"),
        prefix="us",
        module="us:regulations/7-cfr/273/7/b/1",
    )
    assert len(issues) == 1
    issue = issues[0]
    assert isinstance(issue, ValidationIssue)
    assert issue.check == "compile:import/ancestor-module"
    assert issue.found == "us:regulations/7-cfr/273/7"
    assert "`exempt`, `limit`" in issue
    assert "input whose name equals the imported name" in issue


def test_sibling_and_cross_section_imports_are_not_ancestors():
    payload = {"imports": ["us:regulations/7-cfr/273/7/b/1#exempt"]}
    assert (
        guard.ancestor_import_issues(
            payload,
            target_rel=Path("regulations/7-cfr/273/7/a/1.yaml"),
            prefix="us",
            module="m",
        )
        == []
    )


def test_unloadable_import_issue_uses_the_probe_and_skips_resolved_refusals():
    payload = {"imports": ["us:a#x", "us:b#y", "us:c#z", "us:d#w"]}
    files = {"us:a": Path("a.yaml"), "us:b": Path("b.yaml"), "us:d": Path("d.yaml")}
    verdicts = {
        Path("a.yaml"): guard.LoadProbe(True),
        Path("b.yaml"): guard.LoadProbe(False, "bad field"),
        Path("d.yaml"): guard.LoadProbe(False, "bad too"),
    }
    issues = guard.unloadable_import_issues(
        payload,
        module="us:e/f",
        resolve=files.get,
        probe=verdicts.__getitem__,
        skip_bases={"us:d"},
    )
    assert [issue.found for issue in issues] == ["us:b"]
    assert issues[0].check == "compile:import/target-does-not-load"
    assert "Engine: bad field" in issues[0]
    assert "`y`" in issues[0]


def test_probe_is_cached_by_content_and_engine(tmp_path):
    module = tmp_path / "m.yaml"
    module.write_text(PARENT)
    calls: list[Path] = []

    def compile_module(path):
        calls.append(path)
        return 1, f"failed to load {tmp_path}/m.yaml"

    for _ in range(3):
        verdict = guard.probe_module_loads(
            module,
            engine_identity="e1",
            roots=(tmp_path,),
            compile_module=compile_module,
        )
    assert len(calls) == 1
    assert verdict == guard.LoadProbe(False, "failed to load <path>")
    guard.probe_module_loads(
        module, engine_identity="e2", roots=(tmp_path,), compile_module=compile_module
    )
    module.write_text(PARENT + "\n")
    guard.probe_module_loads(
        module, engine_identity="e1", roots=(tmp_path,), compile_module=compile_module
    )
    assert len(calls) == 3


def test_engine_detail_is_bounded_and_has_no_machine_paths():
    detail = "failed to load `/Users/someone/x/y.yaml`:\n" + "z" * 2000
    text = guard.sanitize_engine_detail(detail)
    assert "/Users" not in text and "<path>" in text
    assert "\n" not in text
    assert len(text) <= guard.MAX_ENGINE_DETAIL_CHARS
    assert guard.sanitize_paths({"a": ["/tmp/q/r s"]}) == {"a": ["<path> s"]}


def test_excluded_import_note_lists_reasons_and_names():
    note = guard.format_excluded_import_note(
        {"us:x/y": ("does not load", ["alpha", "beta"])}
    )
    assert "`us:x/y`: does not load." in note
    assert "`alpha`, `beta`" in note
    assert guard.format_excluded_import_note({}) == ""
    assert evals._format_excluded_import_guidance(None) == ""
    assert evals._format_excluded_import_guidance(note).count(note.rstrip()) == 1


class _FakePipeline:
    def __init__(self, root: Path):
        self.policy_repo_path = root
        self.rulespec_dependency_roots = ()


def test_eval_guard_refuses_an_ancestor_import_even_when_it_compiles(
    tmp_path, monkeypatch
):
    root = _tree(tmp_path)

    probed: list[Path] = []

    def recording_probe(_pipeline):
        def probe(path):
            probed.append(path)
            return guard.LoadProbe(False, "would refuse")

        return probe

    monkeypatch.setattr(evals, "_pipeline_module_load_probe", recording_probe)
    issues = evals._eval_import_guard_issues(
        root / "regulations/1-cfr/1/1/a.yaml", _FakePipeline(root), compile_passed=True
    )
    assert [issue.check for issue in issues] == ["compile:import/ancestor-module"]
    # A sibling import is not refused, and a compiling one is not probed.
    assert (
        evals._eval_import_guard_issues(
            root / "regulations/1-cfr/1/3.yaml",
            _FakePipeline(root),
            compile_passed=True,
        )
        == []
    )
    assert probed == []


def test_eval_guard_probes_imports_only_after_a_compile_failure(tmp_path, monkeypatch):
    root = _tree(tmp_path)
    probed: list[Path] = []

    def fake_probe(_pipeline):
        def probe(path):
            probed.append(path)
            return guard.LoadProbe(path.name != "2.yaml", "plural field")

        return probe

    monkeypatch.setattr(evals, "_pipeline_module_load_probe", fake_probe)
    issues = evals._eval_import_guard_issues(
        root / "regulations/1-cfr/1/1/b.yaml",
        _FakePipeline(root),
        compile_passed=False,
    )
    assert [issue.check for issue in issues] == ["compile:import/target-does-not-load"]
    assert [path.name for path in probed] == ["2.yaml"]


def test_eval_guard_keeps_the_engine_reason_when_the_probe_cannot_run(
    tmp_path, monkeypatch
):
    root = _tree(tmp_path)

    def broken_probe(_pipeline):
        def probe(_path):
            raise OSError("engine missing")

        return probe

    monkeypatch.setattr(evals, "_pipeline_module_load_probe", broken_probe)
    assert (
        evals._eval_import_guard_issues(
            root / "regulations/1-cfr/1/1/b.yaml",
            _FakePipeline(root),
            compile_passed=False,
        )
        == []
    )


def test_context_exclusions_leave_out_ancestors_and_unloadable_modules(tmp_path):
    root = _tree(tmp_path)
    section = root / "regulations/1-cfr/1"
    (section / "2.test.yaml").write_text("[]\n")
    expanded = [
        (section / "1.yaml", "implementation_precedent"),
        (section / "2.yaml", "implementation_dependency"),
        (section / "2.test.yaml", "implementation_test_context"),
        (section / "3.yaml", "implementation_precedent"),
    ]
    kept, excluded = evals._context_import_exclusions(
        expanded,
        root,
        Path("regulations/1-cfr/1/1/a.yaml"),
        probe=lambda path: guard.LoadProbe(path.name != "2.yaml", "plural field"),
    )
    assert [path.name for path, _kind in kept] == ["3.yaml"]
    assert excluded["us:regulations/1-cfr/1/1"][0].startswith("the module of a unit")
    assert excluded["us:regulations/1-cfr/1/1"][1] == ["base_amount"]
    assert "does not load" in excluded["us:regulations/1-cfr/1/2"][0]


def test_context_guard_is_off_by_default(monkeypatch, tmp_path):
    monkeypatch.delenv(evals.CONTEXT_IMPORT_GUARD_ENV, raising=False)
    assert not evals.context_import_guard_enabled()
    assert (
        evals._context_import_probe(
            tmp_path, tmp_path / "engine", local_corpus_release=None
        )
        is None
    )
    monkeypatch.setenv(evals.CONTEXT_IMPORT_GUARD_ENV, "1")
    assert evals.context_import_guard_enabled()


def _failed_result(issues: list[str]) -> SimpleNamespace:
    metrics = SimpleNamespace(
        compile_pass=False,
        compile_issues=issues,
        ci_pass=False,
        grounded_numeric_count=0,
        ungrounded_numeric_count=0,
        embedded_source_present=True,
        generalist_review_score=None,
        generalist_review_pass=None,
        generalist_review_issues=[],
        policyengine_score=None,
        grounding=[],
    )
    return SimpleNamespace(metrics=metrics)


def test_compile_failure_reason_is_printed_and_kept_in_the_repair_manifest(
    tmp_path, capsys
):
    issue = guard.ancestor_import_issues(
        {"imports": ["us:a/b#x"]},
        target_rel=Path("a/b/c.yaml"),
        prefix="us",
        module="us:a/b/c",
    )[0]
    engine = "Axiom rules engine compile failed: failed to load `/Users/me/r/a.yaml`"
    result = _failed_result([issue, engine])
    cli._print_eval_metrics(result)
    out = capsys.readouterr().out
    assert "compile_issue=[compile:import]" in out
    assert "/Users/me" not in out and "<path>" in out

    record = cli._eval_compile_failure_record(result)
    assert record["compile_issues"][0].startswith("[compile:import]")
    document = record["compile_issue_document"]
    assert document["issues"][0]["kind"] == "compile:import/ancestor-module"
    assert "/Users/me" not in json.dumps(document)

    passed = _failed_result([])
    passed.metrics.compile_pass = True
    assert cli._eval_compile_failure_record(passed) == {}
    assert cli._eval_compile_issue_lines(passed) == []


def test_repair_manifest_carries_the_compile_reason(tmp_path):
    issue = "Axiom rules engine compile failed: module `us:x` does not load"
    result = _failed_result([issue])
    result.success = False
    result.output_file = str(tmp_path / "out" / "m.yaml")
    result.error = "Generated RuleSpec failed compile validation"
    run = SimpleNamespace(id="r1", session_id="s1", citation="us/x")
    path = cli._write_eval_repair_manifest(result, run)
    manifest = json.loads(path.read_text())
    assert manifest["schema_version"] == "axiom-encode/repair-manifest/v1"
    assert manifest["compile_issues"] == [issue]


def test_guard_issues_fail_the_compile_and_come_first():
    from axiom_encode.harness.validator_pipeline import ValidationResult

    result = ValidationResult(
        validator_name="compile", passed=True, issues=["engine says"]
    )
    evals._apply_import_guard_issues(result, [])
    assert result.passed and result.issues == ["engine says"]
    evals._apply_import_guard_issues(result, ["guard says"])
    assert not result.passed
    assert result.issues == ["guard says", "engine says"]
    assert result.error == "guard says"


def _real_pipeline(root: Path, engine) -> ValidatorPipeline:
    return ValidatorPipeline(
        root,
        engine.root,
        local_corpus_release=None,
        enable_oracles=False,
    )


def test_real_engine_refusals(tmp_path, real_engine):
    root = _tree(tmp_path)
    pipeline = _real_pipeline(root, real_engine)
    section = root / "regulations/1-cfr/1"

    # An ancestor import compiles, and is still refused.
    ancestor = section / "1/a.yaml"
    assert pipeline._run_compile_check(ancestor).passed
    issues = evals._eval_import_guard_issues(ancestor, pipeline, compile_passed=True)
    assert [issue.check for issue in issues] == ["compile:import/ancestor-module"]

    # An import of a module that does not load: the engine names the module,
    # the guard says what to do instead.
    unloadable = section / "1/b.yaml"
    result = pipeline._run_compile_check(unloadable)
    assert not result.passed
    assert "corpus_citation_paths" in result.issues[0]
    issues = evals._eval_import_guard_issues(unloadable, pipeline, compile_passed=False)
    assert [issue.check for issue in issues] == ["compile:import/target-does-not-load"]
    assert issues[0].found == "us:regulations/1-cfr/1/2"
    assert "corpus_citation_paths" in issues[0]
    assert str(tmp_path) not in issues[0]

    # The context probe agrees, and a loadable cross-section import stays.
    probe = evals._pipeline_module_load_probe(pipeline)
    assert probe(section / "1.yaml").loads
    assert not probe(section / "2.yaml").loads
    assert (
        evals._eval_import_guard_issues(
            section / "3.yaml", pipeline, compile_passed=True
        )
        == []
    )


def test_evaluation_applies_the_guard_between_compile_and_ci():
    import ast
    import inspect

    tree = ast.parse(inspect.getsource(evals._evaluate_artifact_in_scope))
    calls = [
        node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, (ast.Attribute, ast.Name))
    ]
    order = [
        name
        for name in calls
        if name
        in {
            "_run_compile_check",
            "_eval_import_guard_issues",
            "_apply_import_guard_issues",
            "_run_ci",
        }
    ]
    assert order == [
        "_run_compile_check",
        "_eval_import_guard_issues",
        "_apply_import_guard_issues",
        "_run_ci",
    ]
