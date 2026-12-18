"""Same-repository Actions reads in workflows use the workflow token.

A step that reads this repository's Actions API (runs, jobs, artifacts) must
authenticate with ``${{ github.token }}``. That token has its own budget for
each repository. A personal token (for example ``AXIOM_REPO_TOKEN``) shares
the owner's hourly budget with every other tool of that person; when that
budget is spent, the read fails with 403. A step with no token at all fails
in every run, because ``gh`` reads no credential by default on a runner.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO / ".github" / "workflows"
WORKFLOW_TOKEN = "${{ github.token }}"

# A read of this repository's Actions API: repos/$GITHUB_REPOSITORY/actions/...
# in the quoting forms that workflow shell steps use.
SAME_REPO_ACTIONS_READ = re.compile(
    r"repos/(?:\$GITHUB_REPOSITORY|\$\{GITHUB_REPOSITORY\}"
    r"|\$\{\{\s*github\.repository\s*\}\})/actions/"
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
    """Return one message for each same-repository Actions read without the
    workflow token, or without an Actions permission for that token."""

    found: list[str] = []
    top_permissions = workflow.get("permissions")
    for job_name, job in (workflow.get("jobs") or {}).items():
        permissions = job.get("permissions", top_permissions)
        for index, step in enumerate(job.get("steps") or []):
            run = step.get("run") or ""
            if not SAME_REPO_ACTIONS_READ.search(run):
                continue
            label = f"{job_name}: {step.get('name') or f'step {index}'}"
            token = (step.get("env") or {}).get("GH_TOKEN")
            if token != WORKFLOW_TOKEN:
                found.append(f"{label}: GH_TOKEN is {token!r}, not {WORKFLOW_TOKEN}")
            if _actions_permission(permissions) not in {"read", "write"}:
                found.append(f"{label}: the job token has no actions permission")
    return found


def _workflow_files() -> list[Path]:
    return sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])


@pytest.mark.parametrize("path", _workflow_files(), ids=lambda path: path.name)
def test_same_repository_actions_reads_use_the_workflow_token(path: Path) -> None:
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
    assert SAME_REPO_ACTIONS_READ.search(routing["run"])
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
