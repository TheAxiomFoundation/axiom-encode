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


def test_the_pull_request_comes_after_the_check_and_is_only_data(steps) -> None:
    [rules] = [s for s in steps if s.get("with", {}).get("path") == "rules"]
    installed = [step["name"] for step in steps].index("Install locked dependencies")
    assert steps[installed + 1] is rules and rules["with"]["fetch-depth"] == 0
    # Later steps name it only to the check itself, which reads it as Git objects.
    for step in steps[installed + 2 :]:
        assert step.get("working-directory") != "rules"
        if "/rules" in step.get("run", ""):
            assert step["working-directory"] == "check"
            assert ".venv/bin/python -I -m axiom_encode.program_check" in step["run"]
    assert "/rules" in steps[-1]["run"] and KEY in steps[-1]["env"]


@pytest.mark.parametrize(
    ("folder", "repository"),
    [
        ("composer", "axiom-compose"),
        ("engine", "axiom-rules-engine"),
    ],
)
def test_main_names_the_commit_of_each_tool(steps, folder, repository) -> None:
    [fetched] = [s for s in steps if s.get("with", {}).get("path") == folder]
    assert fetched["with"]["repository"] == f"TheAxiomFoundation/{repository}"
    assert fetched["with"]["ref"] == f"${{{{ steps.pins.outputs.{folder} }}}}"


def test_the_tools_are_there_only_for_a_program_that_needs_them(steps) -> None:
    ids = [step.get("id") for step in steps]
    for step in steps[ids.index("pins") + 1 : -1]:
        assert step["if"] == "steps.pins.outputs.composer != ''"
    assert "if" not in steps[-1]


def test_actions_are_pinned_and_keep_no_token(steps) -> None:
    for step in steps:
        if "uses" in step:
            assert re.fullmatch(r"[\w./-]+@[0-9a-f]{40}", step["uses"])
        if "checkout" in step.get("uses", ""):
            assert step["with"]["persist-credentials"] is False


def test_no_command_holds_an_expression(steps) -> None:
    """A branch name in a command would be run."""
    assert not [step for step in steps if "${{" in step.get("run", "")]
