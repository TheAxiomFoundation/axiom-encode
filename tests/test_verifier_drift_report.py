"""The report-only verifier drift job (scripts/verifier_drift_report.py)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import textwrap
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/verifier_drift_report.py"
_SPEC = importlib.util.spec_from_file_location("verifier_drift_report", SCRIPT)
drift = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(drift)

PIPELINE = """\
import re

from .helpers import shared_pattern

_UNIT = re.compile(r"households?")


def _mask(text):
    return text.replace("TANF", "")


def find_scope_issues(content):
    if _UNIT.search(_mask(content)):
        return ["Scope mismatch: `rule_a` is declared on `Person`."]
    return []


def find_name_issues(content, rules_file, policy_repo_path=None):
    return [f"Name: `rule_a` in {rules_file.name}"] if shared_pattern() in content else []


def find_conditional_issues(content):
    return []


class ValidatorPipeline:
    def _source_issues(self, content):
        return []

    def _run_rulespec_ci_impl(self, rules_file):
        content = rules_file.read_text()
        issues = []
        issues.extend(find_scope_issues(content))
        issues.extend(
            find_name_issues(
                content, rules_file, policy_repo_path=self.policy_repo_path
            )
        )
        issues.extend(self._source_issues(content))
        if self.strict:
            issues.extend(find_conditional_issues(content))
        return issues
"""

HELPERS = """\
def shared_pattern():
    return "zzz"
"""

WAIVERS = """\
import hashlib


def _normalize(text):
    return text


def canonicalize_outcome(validate, companion, *, replacements=None):
    return _normalize(repr((validate, companion))).encode()


def fingerprint_outcome(validate, companion, *, replacements=None):
    return hashlib.sha256(canonicalize_outcome(validate, companion)).hexdigest()
"""


def _package(
    tmp_path: Path, name: str, edits: dict[str, tuple[str, str]] | None = None
) -> Path:
    files = {
        "harness/validator_pipeline.py": PIPELINE,
        "harness/helpers.py": HELPERS,
        "validation_waivers.py": WAIVERS,
        "cli.py": "def main():\n    return 0\n",
    }
    for path, (old, new) in (edits or {}).items():
        assert old in files[path], (path, old)
        files[path] = files[path].replace(old, new)
    package = tmp_path / name / "src" / "axiom_encode"
    for path, text in {**files, "__init__.py": "", "harness/__init__.py": ""}.items():
        target = package / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(text, encoding="utf-8")
    return package


def _select(tmp_path: Path, edits: dict[str, tuple[str, str]]) -> dict:
    base = _package(tmp_path, "base")
    head = _package(tmp_path, "head", edits)
    return drift.select(base, head)


def test_the_ci_entry_list_splits_measurable_from_unmeasurable_checks(tmp_path):
    entries = drift.ci_entries(_package(tmp_path, "base"))
    assert set(entries["measurable"]) == {"find_scope_issues", "find_name_issues"}
    # A pipeline method and a check under a condition are not measured.
    assert entries["unmeasurable"] == ["find_conditional_issues", "self._source_issues"]


def test_a_helper_change_selects_the_checks_that_reach_it(tmp_path):
    plan = _select(
        tmp_path,
        {"harness/validator_pipeline.py": ('r"households?"', 'r"households?|units?"')},
    )
    assert plan["run_scan"] is True
    assert plan["measurable_checks"] == ["find_scope_issues"]
    assert plan["changed_definitions"] == [
        "axiom_encode.harness.validator_pipeline:_UNIT"
    ]


def test_a_change_in_another_module_is_followed_through_its_import(tmp_path):
    plan = _select(tmp_path, {"harness/helpers.py": ('"zzz"', '"yyy"')})
    assert plan["measurable_checks"] == ["find_name_issues"]


def test_a_comment_or_format_change_skips_with_a_reason(tmp_path):
    plan = _select(
        tmp_path,
        {
            "harness/validator_pipeline.py": (
                "def _mask(text):\n",
                "def _mask(text):  # strip\n\n",
            )
        },
    )
    assert plan["run_scan"] is False
    assert plan["changed_definitions"] == []
    assert "no RuleSpec CI check" in plan["reason"]


def test_a_change_outside_the_verifier_skips(tmp_path):
    plan = _select(tmp_path, {"cli.py": ("return 0", "return 1")})
    assert plan["run_scan"] is False
    assert plan["unmeasurable_checks"] == []
    assert plan["fingerprint_code_reached"] == []


def test_a_change_to_unmeasurable_code_is_named_not_hidden(tmp_path):
    plan = _select(
        tmp_path,
        {
            "harness/validator_pipeline.py": (
                "    def _source_issues(self, content):\n        return []",
                "    def _source_issues(self, content):\n        return ['x']",
            )
        },
    )
    assert plan["run_scan"] is False
    assert plan["unmeasurable_checks"] == ["self._source_issues"]
    assert "cannot measure" in plan["reason"]


def test_a_fingerprint_code_change_is_named(tmp_path):
    plan = _select(
        tmp_path, {"validation_waivers.py": ("return text", "return text.lower()")}
    )
    assert plan["fingerprint_code_reached"] == [
        "axiom_encode.validation_waivers:_normalize"
    ]
    rendered = drift.render(plan, None, {"base": "b"})
    assert "the waiver fingerprint code" in rendered


def _rulespec(tmp_path: Path) -> Path:
    root = tmp_path / "rulespec-us"
    modules = {
        "us-ma/regulations/a.yaml": "household",
        "us-ma/regulations/b.yaml": "zzz",
        "us-pa/policies/c.yaml": "nothing",
        "us-pa/policies/c.test.yaml": "household",
        "us-pa/programs/policies/d.yaml": "household",
        "docs/policies/e.yaml": "household",
    }
    for rel, word in modules.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"format: rulespec/v1\nrules:\n- name: rule_a\n  note: {word}\n",
            encoding="utf-8",
        )
    (root / "known-validation-gaps.yaml").write_text(
        "validate_failures:\n"
        "  us-ma/regulations/b.yaml:\n    active:\n      fingerprint: sha256:bb\n",
        encoding="utf-8",
    )
    return root


def test_the_file_selection_is_the_shared_validator_auto_roots(tmp_path):
    assert drift.stored_modules(_rulespec(tmp_path)) == [
        "us-ma/regulations/a.yaml",
        "us-ma/regulations/b.yaml",
        "us-pa/policies/c.yaml",
    ]


def _scan(tmp_path: Path, side: str, plan: dict, root: Path) -> Path:
    plan_path = tmp_path / f"plan-{side}.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    out = tmp_path / f"{side}.jsonl"
    subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            "scan",
            "--side",
            side,
            "--src",
            str(tmp_path / side / "src"),
            "--root",
            str(root),
            "--plan",
            str(plan_path),
            "--out",
            str(out),
            "--workers",
            "1",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return out


def _end_to_end(tmp_path: Path, edits: dict[str, tuple[str, str]]) -> dict:
    root = _rulespec(tmp_path)
    plan = _select(tmp_path, edits)
    base = _scan(tmp_path, "base", plan, root)
    head = _scan(tmp_path, "head", plan, root)
    return drift.compare(
        base, head, root, plan, root / "known-validation-gaps.yaml", None
    )


def test_a_new_finding_is_named_with_its_waiver_state(tmp_path):
    result = _end_to_end(
        tmp_path,
        {"harness/helpers.py": ('"zzz"', '"nothing"')},
    )
    gained = [(g["file"], g["check"], g["rule"], g["waived"]) for g in result["gained"]]
    assert gained == [("us-pa/policies/c.yaml", "find_name_issues", "rule_a", False)]
    # The waived module lost its only measured finding: the waiver may go stale.
    assert [c["file"] for c in result["cleared"]] == ["us-ma/regulations/b.yaml"]
    assert result["moved"] == [
        {
            "file": "us-ma/regulations/b.yaml",
            "kind": "finding set changed",
            "fingerprint": "sha256:bb",
        }
    ]
    assert result["counts"]["files_gaining_unwaived"] == 1


def test_a_wording_change_is_text_only(tmp_path):
    result = _end_to_end(
        tmp_path,
        {
            "harness/validator_pipeline.py": (
                'f"Name: `rule_a` in',
                'f"Rule name: `rule_a` in',
            )
        },
    )
    assert result["gained"] == [] and result["lost"] == []
    assert result["moved"] == [
        {
            "file": "us-ma/regulations/b.yaml",
            "kind": "text only",
            "fingerprint": "sha256:bb",
        }
    ]
    assert result["counts"]["moved_text_only"] == 1


def test_no_change_reports_no_drift(tmp_path):
    root = _rulespec(tmp_path)
    plan = _select(
        tmp_path,
        {"harness/validator_pipeline.py": ('r"households?"', 'r"households?|units?"')},
    )
    base = _scan(tmp_path, "base", plan, root)
    head = _scan(tmp_path, "head", plan, root)
    result = drift.compare(
        base, head, root, plan, root / "known-validation-gaps.yaml", None
    )
    assert result["counts"]["files_with_any_change"] == 0
    assert "**No drift**" in drift.render(plan, result, {})


def test_the_scan_refuses_a_tree_it_did_not_load(tmp_path):
    root = _rulespec(tmp_path)
    plan = _select(tmp_path, {"harness/helpers.py": ('"zzz"', '"yyy"')})
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    # A src directory without the package: the import resolves elsewhere or fails.
    empty = tmp_path / "empty"
    empty.mkdir()
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            "scan",
            "--side",
            "head",
            "--src",
            str(empty),
            "--root",
            str(root),
            "--plan",
            str(plan_path),
            "--out",
            str(tmp_path / "x.jsonl"),
            "--workers",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode != 0


def test_the_workflow_is_report_only_and_holds_no_token():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/verifier-drift.yml").read_text()
    )
    triggers = workflow[True]
    assert set(triggers) == {"pull_request", "workflow_dispatch"}
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["report"]
    assert "continue-on-error" not in job
    text = (ROOT / ".github/workflows/verifier-drift.yml").read_text()
    assert (
        "secrets." not in text and "GH_TOKEN" not in text and "GITHUB_TOKEN" not in text
    )
    for step in job["steps"]:
        if "actions/checkout" in step.get("uses", ""):
            assert step["with"]["persist-credentials"] is False


def test_the_report_states_its_inputs_and_the_report_only_rule(tmp_path):
    plan = _select(tmp_path, {"cli.py": ("return 0", "return 1")})
    rendered = drift.render(plan, None, {"rulespec-us": "abc"})
    assert "never fails the pull request" in rendered
    assert "- rulespec-us: `abc`" in rendered
    assert "**Skipped:**" in rendered
    assert textwrap.dedent(rendered).startswith("## Verifier drift")
