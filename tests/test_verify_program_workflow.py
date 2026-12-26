"""The workflow that runs the program check takes nothing from the pull request."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

from axiom_encode.program_check.__main__ import KEY

PATH = Path(__file__).parents[1] / ".github" / "workflows" / "verify-program.yml"


@pytest.fixture(scope="module")
def workflow() -> dict:
    return yaml.safe_load(PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def steps(workflow) -> list[dict]:
    return workflow["jobs"]["program-files"]["steps"]


def test_it_runs_on_pull_requests_and_merge_groups(workflow) -> None:
    # PyYAML reads the key ``on`` as True. A required workflow needs these events.
    assert set(workflow[True]) == {"workflow_call", "merge_group", "pull_request"}


def test_it_may_only_read(workflow) -> None:
    job = workflow["jobs"]["program-files"]
    assert list(workflow["jobs"]) == ["program-files"]
    assert workflow["permissions"] == {"contents": "read"}
    assert "permissions" not in job and "secrets" not in PATH.read_text()


def test_no_other_repository_skips_it(workflow) -> None:
    """A skipped job counts as passed."""
    condition = workflow["jobs"]["program-files"]["if"]
    assert condition == "github.repository != 'TheAxiomFoundation/axiom-encode'"


def test_the_ordinary_and_the_required_run_dont_cancel_each_other(workflow) -> None:
    assert "concurrency" not in workflow
    assert "concurrency" not in workflow["jobs"]["program-files"]


def test_the_check_is_the_workflows_own_commit(steps) -> None:
    first, checkout = steps[:2]
    assert (
        "TheAxiomFoundation/axiom-encode" in first["run"] and "exit 1" in first["run"]
    )
    assert checkout["with"]["repository"] == "${{ job.workflow_repository }}"
    assert checkout["with"]["ref"] == "${{ job.workflow_sha }}"


def test_the_pull_request_comes_last_and_is_only_data(steps) -> None:
    fetched = [s for s in steps if s.get("with", {}).get("path") == "rules"]
    assert fetched == [steps[-2]]
    assert fetched[0]["with"]["fetch-depth"] == 0
    last = steps[-1]
    assert last["working-directory"] == "check"
    assert ".venv/bin/python -I -m axiom_encode.program_check" in last["run"]
    assert KEY in last["env"]


def test_actions_are_pinned_and_keep_no_token(steps) -> None:
    for step in steps:
        if "uses" in step:
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step["uses"])
        if "checkout" in step.get("uses", ""):
            assert step["with"]["persist-credentials"] is False


def test_no_command_holds_an_expression(steps) -> None:
    """A branch name in a command would be run."""
    assert not [step for step in steps if "${{" in step.get("run", "")]
