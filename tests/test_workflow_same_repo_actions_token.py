"""Same-repository Actions calls in workflows use the workflow token.

A step that calls this repository's Actions API (runs, jobs, artifacts,
workflow dispatches) must authenticate with ``${{ github.token }}``. That
token has its own budget for each repository. A personal token (for example
``AXIOM_REPO_TOKEN``) shares the owner's hourly budget with every other tool
of that person; when that budget is spent, the call fails with 403. A step
with no token at all fails in every run, because ``gh`` reads no credential
by default on a runner.

The rule is strict on purpose: the step itself must set ``GH_TOKEN`` to the
exact text ``${{ github.token }}``. A job- or workflow-level ``GH_TOKEN``,
another spelling, or ``secrets.GITHUB_TOKEN`` is refused, so one form is
reviewed everywhere. A step that writes (a dispatch, or a POST, PUT, PATCH or
DELETE, ``gh run rerun|cancel|delete``, ``gh workflow run|enable|disable``,
``gh cache delete``, or fields sent to an Actions path) needs ``actions: write``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / ".github" / "workflows"
WORKFLOW_TOKEN = "${{ github.token }}"

# A call of this repository's Actions API: repos/$GITHUB_REPOSITORY/actions/...
# in the quoting forms that workflow shell steps use, gh's {owner}/{repo}
# placeholder, and any `gh run`, `gh workflow` or `gh cache` subcommand (they
# act on the current repository or on --repo "$GITHUB_REPOSITORY").
# `gh` in command position (line start, after a shell separator or inside
# $(...)), so prose such as an echo message that names a gh command is not
# taken for a call.
_GH = r"(?:^|[;&|(]|\$\()\s*gh\s+"
SAME_REPO_ACTIONS_CALL = re.compile(
    r"repos/(?:\"?\$GITHUB_REPOSITORY\"?|\"?\$\{GITHUB_REPOSITORY\}\"?"
    r"|\$\{\{\s*github\.repository\s*\}\}|\{owner\}/\{repo\})/actions/"
    r"|" + _GH + r"(?:run|workflow|cache)\s+[a-z]",
    re.MULTILINE,
)
ACTIONS_WRITE = re.compile(
    r"/dispatches\b"
    r"|(?:--method|-X)[\s=]+[\"']?(?:POST|PUT|PATCH|DELETE)\b"
    r"|" + _GH + r"run\s+(?:rerun|cancel|delete)\b"
    r"|" + _GH + r"workflow\s+(?:run|enable|disable)\b"
    r"|" + _GH + r"cache\s+delete\b"
    r"|/actions/[^\n]*\s(?:-f|-F|--field|--raw-field|--input)\s",
    re.MULTILINE,
)


def _actions_permission(permissions: object) -> str | None:
    if permissions == "read-all":
        return "read"
    if permissions == "write-all":
        return "write"
    if isinstance(permissions, dict):
        return permissions.get("actions")
    return None


def violations(workflow: dict) -> list[str]:
    """Return one message for each same-repository Actions call without the
    workflow token, or without the Actions permission that call needs."""

    found: list[str] = []
    top_permissions = workflow.get("permissions")
    for job_name, job in (workflow.get("jobs") or {}).items():
        permissions = job.get("permissions", top_permissions)
        for index, step in enumerate(job.get("steps") or []):
            run = step.get("run") or ""
            if not SAME_REPO_ACTIONS_CALL.search(run):
                continue
            label = f"{job_name}: {step.get('name') or f'step {index}'}"
            token = (step.get("env") or {}).get("GH_TOKEN")
            if token != WORKFLOW_TOKEN:
                found.append(f"{label}: GH_TOKEN is {token!r}, not {WORKFLOW_TOKEN}")
            granted = _actions_permission(permissions)
            if ACTIONS_WRITE.search(run):
                if granted != "write":
                    found.append(f"{label}: the job token has no actions: write")
            elif granted not in {"read", "write"}:
                found.append(f"{label}: the job token has no actions permission")
    return found


def _workflow_files() -> list[Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])


@pytest.mark.parametrize("path", _workflow_files(), ids=lambda path: path.name)
def test_same_repository_actions_calls_use_the_workflow_token(path: Path) -> None:
    workflow = yaml.safe_load(path.read_text())
    assert violations(workflow) == []


def test_the_rule_sees_the_signing_workflow_reads() -> None:
    # The rule must not pass because it matches nothing: the queue-routing
    # step of the signing workflow reads the dispatcher run of this repo.
    workflow = yaml.safe_load((WORKFLOWS / "targeted-signed-reencode.yml").read_text())
    steps = workflow["jobs"]["encode"]["steps"]
    routing = next(
        step for step in steps if step.get("name") == "Validate country routing input"
    )
    assert SAME_REPO_ACTIONS_CALL.search(routing["run"])
    assert routing["env"]["GH_TOKEN"] == WORKFLOW_TOKEN


def _one_step_workflow(env: dict | None, permissions: object) -> dict:
    step: dict = {
        "name": "Read run",
        "run": 'gh api "repos/$GITHUB_REPOSITORY/actions/runs/$RUN_ID"',
    }
    if env is not None:
        step["env"] = env
    return {"permissions": permissions, "jobs": {"job": {"steps": [step]}}}


@pytest.mark.parametrize(
    "env",
    [
        None,
        {},
        {"GH_TOKEN": "${{ secrets.AXIOM_REPO_TOKEN }}"},
        {"GH_TOKEN": "${{ secrets.AXIOM_REPO_TOKEN || secrets.GITHUB_TOKEN }}"},
    ],
    ids=["no-env", "no-token", "personal-token", "personal-token-fallback"],
)
def test_the_rule_fails_without_the_workflow_token(env: dict | None) -> None:
    found = violations(_one_step_workflow(env, {"actions": "read"}))
    assert len(found) == 1
    assert "GH_TOKEN" in found[0]


@pytest.mark.parametrize("permissions", [{"contents": "read"}, None, {}])
def test_the_rule_fails_without_an_actions_permission(permissions: object) -> None:
    found = violations(_one_step_workflow({"GH_TOKEN": WORKFLOW_TOKEN}, permissions))
    assert found == ["job: Read run: the job token has no actions permission"]


def test_the_rule_accepts_the_workflow_token_with_actions_read() -> None:
    workflow = _one_step_workflow({"GH_TOKEN": WORKFLOW_TOKEN}, {"actions": "read"})
    assert violations(workflow) == []


def test_the_rule_reads_job_permissions_before_workflow_permissions() -> None:
    workflow = _one_step_workflow({"GH_TOKEN": WORKFLOW_TOKEN}, {"actions": "read"})
    workflow["jobs"]["job"]["permissions"] = {"contents": "read"}
    assert violations(workflow) == [
        "job: Read run: the job token has no actions permission"
    ]


def test_the_rule_ignores_reads_of_other_repositories() -> None:
    workflow = {
        "permissions": {"contents": "read"},
        "jobs": {
            "job": {
                "steps": [
                    {
                        "name": "Read corpus run",
                        "env": {"GH_TOKEN": "${{ secrets.AXIOM_REPO_TOKEN }}"},
                        "run": (
                            'gh api "repos/TheAxiomFoundation/axiom-corpus/'
                            'actions/runs/$RUN"'
                        ),
                    }
                ]
            }
        },
    }
    assert violations(workflow) == []


@pytest.mark.parametrize(
    "run",
    [
        'gh api "repos/{owner}/{repo}/actions/runs/$RUN"',
        'gh api repos/"$GITHUB_REPOSITORY"/actions/runs/"$RUN"',
        'gh api "repos/${{ github.repository }}/actions/runs/$RUN"',
        'gh run download "$RUN" --repo "$GITHUB_REPOSITORY" --name out',
        'gh run view "$RUN" --json status',
        'gh api "repos/${GITHUB_REPOSITORY}/actions/runs/$RUN"',
        "gh workflow view w.yml",
        "gh cache list",
    ],
    ids=[
        "placeholder",
        "split-quotes",
        "expression",
        "run-download",
        "run-view",
        "braced-variable",
        "workflow-view",
        "cache-list",
    ],
)
def test_the_rule_sees_every_same_repository_call_form(run: str) -> None:
    workflow = _one_step_workflow(None, {"actions": "read"})
    workflow["jobs"]["job"]["steps"][0]["run"] = run
    assert violations(workflow) == [
        f"job: Read run: GH_TOKEN is None, not {WORKFLOW_TOKEN}"
    ]


@pytest.mark.parametrize(
    "run",
    [
        'gh api --method POST "repos/$GITHUB_REPOSITORY/actions/workflows/w.yml/dispatches"',
        'gh api -X DELETE "repos/$GITHUB_REPOSITORY/actions/runs/$RUN"',
        'gh run rerun "$RUN"',
        'gh run cancel "$RUN"',
        'gh api --method=POST "repos/$GITHUB_REPOSITORY/actions/runs/$RUN/rerun"',
        'gh run delete "$RUN"',
        "gh workflow run w.yml --ref main",
        "gh cache delete key",
        'gh api "repos/$GITHUB_REPOSITORY/actions/variables" -f name=X -f value=1',
    ],
    ids=[
        "dispatch",
        "delete",
        "rerun",
        "cancel",
        "method-equals",
        "run-delete",
        "workflow-run",
        "cache-delete",
        "implicit-post",
    ],
)
def test_the_rule_requires_actions_write_for_writes(run: str) -> None:
    workflow = _one_step_workflow({"GH_TOKEN": WORKFLOW_TOKEN}, {"actions": "read"})
    workflow["jobs"]["job"]["steps"][0]["run"] = run
    assert violations(workflow) == [
        "job: Read run: the job token has no actions: write"
    ]
    workflow["permissions"] = {"actions": "write"}
    assert violations(workflow) == []


@pytest.mark.parametrize(
    ("permissions", "expected"),
    [
        ("read-all", []),
        ("write-all", []),
    ],
)
def test_the_rule_reads_shorthand_permissions(permissions: str, expected: list) -> None:
    workflow = _one_step_workflow({"GH_TOKEN": WORKFLOW_TOKEN}, permissions)
    assert violations(workflow) == expected
    workflow["jobs"]["job"]["steps"][0]["run"] = 'gh run cancel "$RUN"'
    if permissions == "read-all":
        assert violations(workflow) == [
            "job: Read run: the job token has no actions: write"
        ]
    else:
        assert violations(workflow) == []


def test_the_rule_ignores_prose_that_names_a_gh_command() -> None:
    workflow = _one_step_workflow(None, {"contents": "read"})
    workflow["jobs"]["job"]["steps"][0]["run"] = (
        'echo "::error::draft PR (or dispatch CI: gh workflow run CI --ref <b>)"'
    )
    assert violations(workflow) == []
