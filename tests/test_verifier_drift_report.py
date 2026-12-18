"""The report-only verifier drift job (scripts/verifier_drift_report.py)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/verifier_drift_report.py"
_SPEC = importlib.util.spec_from_file_location("verifier_drift_report", SCRIPT)
drift = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(drift)

PIPELINE = """\
import re

from .reexport import shared_pattern
from .helpers import Formatter

try:
    from .optional import OPTION
except ImportError:
    OPTION = "x"

_UNIT = re.compile(r"households?")


def _mask(text):
    return text.replace("TANF", "")


def find_scope_issues(content):
    if _UNIT.search(_mask(content)) and OPTION:
        return [Formatter().wrap("Scope mismatch: `rule_a` is declared on `Person`.")]
    return []


def find_name_issues(content, rules_file, policy_repo_path=None):
    return [f"Name: `rule_a` in {rules_file.name}"] if shared_pattern() in content else []


def find_conditional_issues(content):
    return []


def find_extra_issues(content):
    return []


class ValidatorPipeline:
    def validate(self, rules_file):
        return self._run_rulespec_ci(rules_file)

    def _run_rulespec_ci(self, rules_file):
        return [issue for issue in self._run_rulespec_ci_impl(rules_file) if issue]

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
        extra = find_extra_issues(content)
        issues.extend(extra)
        if self.strict:
            issues.extend(find_conditional_issues(content))
        return issues
"""

FILES = {
    "harness/validator_pipeline.py": PIPELINE,
    "harness/helpers.py": (
        "def shared_pattern():\n"
        '    return "zzz"\n\n\n'
        "class Formatter:\n"
        "    def wrap(self, text):\n"
        "        return text\n"
    ),
    "harness/reexport.py": "from .helpers import shared_pattern  # noqa: F401\n",
    "harness/optional.py": 'OPTION = "on"\n',
    "validation_waivers.py": (
        "import hashlib\n\n\n"
        "def _normalize(text):\n    return text\n\n\n"
        "def canonicalize_outcome(validate, companion, *, replacements=None):\n"
        "    return _normalize(repr((validate, companion))).encode()\n\n\n"
        "def fingerprint_outcome(validate, companion, *, replacements=None):\n"
        "    return hashlib.sha256(canonicalize_outcome(validate, companion)).hexdigest()\n"
    ),
    "cli.py": "def main():\n    return 0\n",
}


def _package(
    tmp_path: Path, name: str, edits: dict[str, tuple[str, str]] | None = None
) -> Path:
    files = dict(FILES)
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


PIPE = "harness/validator_pipeline.py"
VP = "axiom_encode.harness.validator_pipeline"


def test_the_ci_entry_list_splits_measurable_from_unmeasurable_checks(tmp_path):
    entries = drift.ci_entries(_package(tmp_path, "base"))
    assert set(entries["measurable"]) == {"find_scope_issues", "find_name_issues"}
    # A pipeline method, a check under a condition and a check whose result
    # passes through a variable are not measured.
    assert "self._source_issues" in entries["unmeasurable"]
    assert "find_conditional_issues" in entries["unmeasurable"]


def test_a_helper_change_selects_the_checks_that_reach_it(tmp_path):
    plan = _select(tmp_path, {PIPE: ('r"households?"', 'r"households?|units?"')})
    assert plan["run_scan"] is True
    assert plan["measurable_checks"] == ["find_scope_issues"]
    assert plan["changed_definitions"] == [f"{VP}:_UNIT"]


def test_a_change_behind_a_reexport_is_followed(tmp_path):
    plan = _select(tmp_path, {"harness/helpers.py": ('"zzz"', '"yyy"')})
    assert plan["measurable_checks"] == ["find_name_issues"]


def test_a_method_used_through_an_instance_is_followed(tmp_path):
    plan = _select(
        tmp_path, {"harness/helpers.py": ("return text", "return text.upper()")}
    )
    assert plan["measurable_checks"] == ["find_scope_issues"]


def test_an_import_inside_a_try_block_is_followed(tmp_path):
    plan = _select(tmp_path, {"harness/optional.py": ('"on"', '""')})
    # The try block is a module-level statement of the pipeline module, so
    # every check of that module reaches it (over-selection, the strict side).
    assert "find_scope_issues" in plan["measurable_checks"]


def test_a_comment_or_format_change_skips_with_a_reason(tmp_path):
    plan = _select(
        tmp_path,
        {PIPE: ("def _mask(text):\n", "def _mask(text):  # strip\n\n")},
    )
    assert plan["run_scan"] is False
    assert plan["changed_definitions"] == []
    assert "not reachable" in plan["reason"]


def test_a_change_outside_the_verifier_skips(tmp_path):
    plan = _select(tmp_path, {"cli.py": ("return 0", "return 1")})
    assert plan["run_scan"] is False
    assert plan["unmeasured_reach"] == []
    assert plan["fingerprint_code_reached"] == []


def test_a_pipeline_method_change_is_named_not_hidden(tmp_path):
    plan = _select(
        tmp_path,
        {
            PIPE: (
                "    def _source_issues(self, content):\n        return []",
                "    def _source_issues(self, content):\n        return ['x']",
            )
        },
    )
    assert plan["run_scan"] is False
    assert f"{VP}:ValidatorPipeline._source_issues" in plan["unmeasured_reach"]
    assert "cannot measure" in plan["reason"]


def test_a_check_passed_through_a_variable_is_named_not_hidden(tmp_path):
    plan = _select(
        tmp_path,
        {
            PIPE: (
                "def find_extra_issues(content):\n    return []",
                "def find_extra_issues(content):\n    return ['y']",
            )
        },
    )
    assert plan["run_scan"] is False
    assert plan["unmeasured_reach"] == [f"{VP}:find_extra_issues"]


def test_a_wrapper_of_the_ci_method_is_named_not_hidden(tmp_path):
    plan = _select(tmp_path, {PIPE: ("if issue]", "if issue and len(issue) > 3]")})
    assert plan["run_scan"] is False
    assert f"{VP}:ValidatorPipeline._run_rulespec_ci" in plan["unmeasured_reach"]


def test_a_fingerprint_code_change_is_named(tmp_path):
    plan = _select(
        tmp_path, {"validation_waivers.py": ("return text", "return text.lower()")}
    )
    assert plan["fingerprint_code_reached"] == [
        "axiom_encode.validation_waivers:_normalize"
    ]
    rendered = drift.render(plan, None, {"base": "b"})
    assert "the waiver fingerprint code" in rendered


def test_a_data_file_change_is_named(tmp_path):
    base = _package(tmp_path, "base")
    head = _package(tmp_path, "head")
    (base / "data").mkdir()
    (head / "data").mkdir()
    (base / "data/keys.json").write_text("[1]")
    (head / "data/keys.json").write_text("[2]")
    plan = drift.select(base, head)
    assert plan["file_changes"] == ["src/axiom_encode/data/keys.json"]
    assert plan["run_scan"] is False
    assert "data or dependency files" in drift.render(plan, None, {})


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
    (root / "pending.json").write_text(
        json.dumps(
            {"modules": {"us-pa/policies/c.yaml": {"fingerprint": "sha256:cc"}}}
        ),
        encoding="utf-8",
    )
    return root


def test_the_file_selection_is_the_shared_validator_auto_roots(tmp_path):
    assert drift.stored_modules(_rulespec(tmp_path)) == [
        "us-ma/regulations/a.yaml",
        "us-ma/regulations/b.yaml",
        "us-pa/policies/c.yaml",
    ]


def _run_scan(tmp_path: Path, side: str, src: Path, plan: dict, root: Path):
    plan_path = tmp_path / f"plan-{side}.json"
    plan_path.write_text(json.dumps(plan), encoding="utf-8")
    out = tmp_path / f"{side}.jsonl"
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(SCRIPT),
            "scan",
            "--side",
            side,
            "--src",
            str(src),
            "--root",
            str(root),
            "--plan",
            str(plan_path),
            "--out",
            str(out),
            "--workers",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    return completed, out


def _scan(tmp_path: Path, side: str, plan: dict, root: Path) -> Path:
    completed, out = _run_scan(tmp_path, side, tmp_path / side / "src", plan, root)
    assert completed.returncode == 0, completed.stderr
    return out


def _end_to_end(tmp_path: Path, edits: dict[str, tuple[str, str]]) -> dict:
    root = _rulespec(tmp_path)
    plan = _select(tmp_path, edits)
    base = _scan(tmp_path, "base", plan, root)
    head = _scan(tmp_path, "head", plan, root)
    return drift.compare(
        base,
        head,
        root,
        plan,
        root / "known-validation-gaps.yaml",
        root / "pending.json",
    )


def test_a_new_finding_is_named_with_its_waiver_state(tmp_path):
    result = _end_to_end(tmp_path, {"harness/helpers.py": ('"zzz"', '"nothing"')})
    gained = [(g["file"], g["check"], g["rule"], g["waiver"]) for g in result["gained"]]
    assert gained == [
        ("us-pa/policies/c.yaml", "find_name_issues", "rule_a", "pending only")
    ]
    # The waived module lost its only measured finding: the waiver may go stale.
    assert [c["file"] for c in result["cleared"]] == ["us-ma/regulations/b.yaml"]
    assert result["moved"] == [
        {
            "file": "us-ma/regulations/b.yaml",
            "record": "ledger",
            "kind": "finding set changed",
            "fingerprint": "sha256:bb",
        },
        {
            "file": "us-pa/policies/c.yaml",
            "record": "pending",
            "kind": "finding set changed",
            "fingerprint": "sha256:cc",
        },
    ]
    assert result["counts"]["files_gaining_unwaived"] == 1
    assert result["counts"]["pending_fingerprints_moved"] == 1


def test_a_wording_change_is_text_only(tmp_path):
    result = _end_to_end(
        tmp_path, {PIPE: ('f"Name: `rule_a` in', 'f"Rule name: `rule_a` in')}
    )
    assert result["gained"] == [] and result["lost"] == []
    assert result["moved"] == [
        {
            "file": "us-ma/regulations/b.yaml",
            "record": "ledger",
            "kind": "text only",
            "fingerprint": "sha256:bb",
        }
    ]
    assert result["counts"]["moved_text_only"] == 1


def test_no_change_reports_no_drift(tmp_path):
    root = _rulespec(tmp_path)
    plan = _select(tmp_path, {PIPE: ('r"households?"', 'r"households?|units?"')})
    base = _scan(tmp_path, "base", plan, root)
    head = _scan(tmp_path, "head", plan, root)
    result = drift.compare(base, head, root, plan, None, None)
    assert result["counts"]["files_with_any_change"] == 0
    assert "**No drift**" in drift.render(plan, result, {})


def _scan_file(path: Path, rows: list[dict]) -> Path:
    summary = {"side": "x", "files": 1, "jurisdictions": 1, "checks": [], "seconds": 0}
    path.write_text(
        "\n".join(json.dumps(r) for r in [{"summary": summary}, *rows]) + "\n"
    )
    return path


def _compare_rows(tmp_path: Path, before: list[str], after: list[str]) -> dict:
    root = _rulespec(tmp_path)
    rel = "us-ma/regulations/b.yaml"
    base = _scan_file(
        tmp_path / "b.jsonl", [{"file": rel, "check": "c", "issues": before}]
    )
    head = _scan_file(
        tmp_path / "h.jsonl", [{"file": rel, "check": "c", "issues": after}]
    )
    plan = {"measurable_checks": ["c"]}
    return drift.compare(
        base, head, root, plan, root / "known-validation-gaps.yaml", None
    )


def test_an_order_change_is_reported(tmp_path):
    result = _compare_rows(tmp_path, ["one `x`", "two `y`"], ["two `y`", "one `x`"])
    assert result["counts"]["files_with_any_change"] == 1
    assert [m["kind"] for m in result["moved"]] == ["text only (order)"]
    assert "**No drift**" not in drift.render(
        {**_select(tmp_path, {}), "run_scan": True}, result, {}
    )


def test_two_unrelated_findings_without_a_rule_are_not_text_only(tmp_path):
    result = _compare_rows(
        tmp_path, ["Alpha problem in the table."], ["Beta defect of another kind."]
    )
    assert [m["kind"] for m in result["moved"]] == ["finding set changed"]
    assert len(result["gained"]) == 1 and len(result["lost"]) == 1


def test_the_scan_refuses_a_tree_it_did_not_load(tmp_path):
    root = _rulespec(tmp_path)
    plan = _select(tmp_path, {"harness/helpers.py": ('"zzz"', '"yyy"')})
    empty = tmp_path / "empty"
    empty.mkdir()
    completed, _ = _run_scan(tmp_path, "head", empty, plan, root)
    assert completed.returncode != 0


def test_the_scan_refuses_a_selected_check_that_does_not_load(tmp_path):
    root = _rulespec(tmp_path)
    plan = _select(tmp_path, {"harness/helpers.py": ('"zzz"', '"yyy"')})
    plan["measurable_checks"] = ["find_missing_issues"]
    plan["head_measurable"] = {
        "find_missing_issues": {"args": ["content"], "kwargs": []}
    }
    completed, _ = _run_scan(tmp_path, "head", tmp_path / "head" / "src", plan, root)
    assert completed.returncode != 0
    assert "find_missing_issues" in completed.stderr


def test_the_workflow_is_report_only_and_holds_no_token():
    text = (ROOT / ".github/workflows/verifier-drift.yml").read_text()
    workflow = yaml.safe_load(text)
    triggers = workflow[True]
    assert set(triggers) == {"pull_request", "workflow_dispatch"}
    assert "uv.lock" in triggers["pull_request"]["paths"]
    assert workflow["permissions"] == {"contents": "read"}
    job = workflow["jobs"]["report"]
    assert "continue-on-error" not in job
    assert "secrets." not in text and "GH_TOKEN" not in text
    assert "GITHUB_TOKEN" not in text
    for step in job["steps"]:
        if "actions/checkout" in step.get("uses", ""):
            assert step["with"]["persist-credentials"] is False


def test_the_report_states_its_inputs_and_the_report_only_rule(tmp_path):
    plan = _select(tmp_path, {"cli.py": ("return 0", "return 1")})
    rendered = drift.render(plan, None, {"rulespec-us": "abc"})
    assert rendered.startswith("## Verifier drift")
    assert "never fails the pull request" in rendered
    assert "- rulespec-us: `abc`" in rendered
    assert "**Skipped:**" in rendered
    unfinished = drift.render({**plan, "run_scan": True}, None, {})
    assert "The scan did not finish" in unfinished


# --- review round 2 ---------------------------------------------------------


def test_a_function_wired_by_a_module_level_call_is_followed(tmp_path):
    edits = {
        "harness/helpers.py": (
            "class Formatter:",
            "def _hook(text):\n    return text\n\n\n"
            "HOOKS = []\nHOOKS.append(_hook)\n\n\nclass Formatter:",
        )
    }
    base = _package(tmp_path, "base", edits)
    head = _package(
        tmp_path,
        "head",
        {
            "harness/helpers.py": (
                edits["harness/helpers.py"][0],
                edits["harness/helpers.py"][1].replace(
                    "return text\n", "return text + '!'\n", 1
                ),
            )
        },
    )
    plan = drift.select(base, head)
    assert plan["changed_definitions"] == ["axiom_encode.harness.helpers:_hook"]
    assert plan["run_scan"] is True


def test_a_check_that_reads_the_corpus_binding_is_not_measured(tmp_path):
    binding = "_AUTHORITATIVE_CORPUS_RELEASE = None\n\n\ndef find_scope_issues(content):\n    _AUTHORITATIVE_CORPUS_RELEASE\n"
    edits = {PIPE: ("def find_scope_issues(content):\n", binding)}
    base = _package(tmp_path, "base", edits)
    head = _package(
        tmp_path, "head", {PIPE: (edits[PIPE][0], binding.replace("None", "0"))}
    )
    plan = drift.select(base, head)
    assert plan["measurable_checks"] == []
    assert plan["unmeasured_checks"] == ["find_scope_issues"]


def test_a_check_measurable_on_one_side_only_is_not_measured(tmp_path):
    plan = _select(
        tmp_path,
        {
            PIPE: (
                "issues.extend(find_scope_issues(content))",
                "issues.extend(find_scope_issues(content, self.source_text))",
            )
        },
    )
    assert "find_scope_issues" not in plan["measurable_checks"]
    assert "find_scope_issues" in plan["unmeasured_checks"]


def test_a_raising_check_is_counted_and_never_reads_as_no_drift(tmp_path):
    root = _rulespec(tmp_path)
    rel = "us-ma/regulations/b.yaml"
    mark = f"{drift.UNMEASURED_MARK} raised ValueError: x>"
    base = _scan_file(
        tmp_path / "b.jsonl", [{"file": rel, "check": "c", "issues": [mark]}]
    )
    head = _scan_file(
        tmp_path / "h.jsonl", [{"file": rel, "check": "c", "issues": [mark]}]
    )
    result = drift.compare(base, head, root, {"measurable_checks": ["c"]}, None, None)
    assert result["counts"]["module_checks_not_measured"] == 1
    rendered = drift.render({**_select(tmp_path, {}), "run_scan": True}, result, {})
    assert "**No drift**" not in rendered
    assert "Not measured on 1 module" in rendered


def test_a_replaced_typed_finding_on_one_rule_is_not_text_only(tmp_path):
    root = _rulespec(tmp_path)
    rel = "us-ma/regulations/b.yaml"
    base = _scan_file(
        tmp_path / "b.jsonl",
        [
            {
                "file": rel,
                "check": "c",
                "issues": ["`rule_a` is on Person"],
                "typed": ["scope:a"],
            }
        ],
    )
    head = _scan_file(
        tmp_path / "h.jsonl",
        [
            {
                "file": rel,
                "check": "c",
                "issues": ["`rule_a` has no test"],
                "typed": ["tests:b"],
            }
        ],
    )
    result = drift.compare(
        base,
        head,
        root,
        {"measurable_checks": ["c"]},
        root / "known-validation-gaps.yaml",
        None,
    )
    assert [m["kind"] for m in result["moved"]] == ["finding set changed"]


def test_the_scan_refuses_a_checkout_not_named_like_the_country_repo(tmp_path):
    root = _rulespec(tmp_path)
    other = root.rename(tmp_path / "rulespec-us-copy")
    plan = _select(tmp_path, {"harness/helpers.py": ('"zzz"', '"yyy"')})
    completed, _ = _run_scan(tmp_path, "head", tmp_path / "head" / "src", plan, other)
    assert completed.returncode != 0
    assert "rulespec-<country>" in completed.stderr


# --- review round 3 ---------------------------------------------------------


def test_an_overrun_swallowed_by_a_broad_handler_is_not_measured(tmp_path):
    slow = (
        "def find_scope_issues(content):\n"
        "    import time\n"
        "    try:\n"
        "        time.sleep(2)\n"
        "    except:  # noqa: E722 - swallows the alarm too\n"
        "        pass\n"
        "    return []\n\n\n"
        "def _unused(content):\n"
    )
    edits = {PIPE: ("def find_scope_issues(content):\n", slow)}
    root = _rulespec(tmp_path)
    base = _package(tmp_path, "base", edits)
    _package(tmp_path, "head", edits)
    plan = drift.select(base, base)
    plan.update(
        measurable_checks=["find_scope_issues"],
        head_measurable={"find_scope_issues": {"args": ["content"], "kwargs": []}},
    )
    script = tmp_path / "drift_fast.py"
    script.write_text(
        SCRIPT.read_text().replace("CHECK_SECONDS = 20", "CHECK_SECONDS = 1")
    )
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps(plan))
    out = tmp_path / "head.jsonl"
    completed = subprocess.run(
        [
            sys.executable,
            "-I",
            str(script),
            "scan",
            "--side",
            "head",
            "--src",
            str(tmp_path / "head" / "src"),
            "--root",
            str(root),
            "--plan",
            str(plan_path),
            "--out",
            str(out),
            "--workers",
            "1",
        ],
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    rows = [json.loads(line) for line in out.read_text().splitlines()[1:]]
    assert len(rows) == 3
    assert all(r["issues"][0].startswith(drift.UNMEASURED_MARK) for r in rows)


def test_a_check_moved_behind_a_helper_is_not_scanned_one_sided(tmp_path):
    plan = _select(
        tmp_path,
        {
            PIPE: (
                "issues.extend(find_scope_issues(content))",
                "issues.extend(self._source_issues(find_scope_issues(content)))",
            )
        },
    )
    assert "find_scope_issues" not in plan["measurable_checks"]
    assert "find_scope_issues" in plan["unmeasured_checks"]


def test_a_pair_measured_on_one_side_only_is_no_drift_row(tmp_path):
    root = _rulespec(tmp_path)
    rel = "us-ma/regulations/b.yaml"
    mark = f"{drift.UNMEASURED_MARK} exceeded 20 s>"
    base = _scan_file(
        tmp_path / "b.jsonl", [{"file": rel, "check": "c", "issues": ["`rule_a` x"]}]
    )
    head = _scan_file(
        tmp_path / "h.jsonl", [{"file": rel, "check": "c", "issues": [mark]}]
    )
    result = drift.compare(
        base,
        head,
        root,
        {"measurable_checks": ["c"]},
        root / "known-validation-gaps.yaml",
        None,
    )
    assert result["lost"] == [] and result["cleared"] == [] and result["moved"] == []
    assert result["counts"]["module_checks_not_measured"] == 1
