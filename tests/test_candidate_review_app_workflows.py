"""The two workflows of the review status App, read as text and as YAML.

A tripwire for the environment ``candidate-review-status``: the jobs that can
select it, and the steps that name its key, stay a fixed list. The control is
the environment's branch rule together with the review of ``.github/``.
"""

from __future__ import annotations

import copy
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github" / "workflows"
PUBLISH = "candidate-review-publish.yml"
CHECK = "candidate-review-app-check.yml"
ENVIRONMENT = "candidate-review-status"
KEY = "AXIOM_CANDIDATE_REVIEW_APP_KEY"
CLIENT_ID = "AXIOM_CANDIDATE_REVIEW_APP_CLIENT_ID"
PROGRAM = "exec /usr/bin/python3 -I -S scripts/candidate_review_app.py"
# (workflow, job, command) of the only steps that hold the key.
OUTSIDE = "KEY_OUTSIDE_ENVIRONMENT"
# The first job of both workflows, whole. It selects no environment, so it can
# read the key only when the key is saved in the wrong place, and it gets the
# answer true or false, never the value.
SETTINGS_JOB = {
    "name": "The key is kept to main (no key)",
    "runs-on": "ubuntu-latest",
    "timeout-minutes": 5,
    "permissions": {"actions": "read", "contents": "read"},
    "steps": [
        {
            "name": "Refuse any ref other than main",
            "run": 'if [ "$GITHUB_REF" != "refs/heads/main" ]; then\n'
            '  echo "::error::dispatch this workflow on main"\n'
            "  exit 1\n"
            "fi\n",
        },
        {
            "name": "Checkout axiom-encode",
            "uses": "actions/checkout@de0fac2e4500dabe0009e67214ff5f5447ce83dd",
            "with": {"persist-credentials": False},
        },
        {
            "name": "Refuse a key outside the environment",
            "env": {
                OUTSIDE: "${{ secrets." + KEY + " != '' }}",
                "AXIOM_ADMISSION_READ_TOKEN": "${{ github.token }}",
            },
            "run": f"{PROGRAM} settings",
        },
    ],
}
KEY_STEPS = {(PUBLISH, "publish", "publish"), (CHECK, "check", "check")}


def _texts() -> dict[str, str]:
    paths = sorted([*WORKFLOWS.glob("*.yml"), *WORKFLOWS.glob("*.yaml")])
    return {path.name: path.read_text(encoding="utf-8") for path in paths}


def _load(name: str) -> dict:
    return yaml.safe_load((WORKFLOWS / name).read_text(encoding="utf-8"))


def _environment(job: dict) -> str:
    value = job.get("environment")
    value = value.get("name") if isinstance(value, dict) else value
    return str(value or "").strip().casefold()


def problems(name: str, workflow: dict) -> list[str]:
    """Every way in which one App workflow is not the reviewed form."""

    found: list[str] = []
    # PyYAML reads the bare key ``on`` as the boolean True.
    triggers = workflow.get("on", workflow.get(True))
    if not isinstance(triggers, dict) or set(triggers) != {"workflow_dispatch"}:
        found.append("a trigger other than workflow_dispatch")
    if workflow.get("permissions") != {"contents": "read"}:
        found.append("the workflow permissions are not contents: read alone")
    if set(workflow) - {"name", True, "on", "permissions", "concurrency", "jobs"}:
        found.append("an unexpected top-level key")
    if workflow.get("concurrency", {}).get("cancel-in-progress") is not False:
        found.append("a running publication can be cancelled by the next")
    jobs = workflow["jobs"]
    if next(iter(jobs)) != "settings" or jobs["settings"] != SETTINGS_JOB:
        found.append("the settings job is not the reviewed first job")
    held = set()
    for job_id, job in jobs.items():
        if job_id == "settings":
            continue
        # A failed or skipped settings job stops every other job.
        needs = job.get("needs")
        if "settings" not in ([needs] if isinstance(needs, str) else needs or []):
            found.append(f"{job_id}: does not wait for the settings job")
        steps = job["steps"]
        if set(job) & {"permissions", "env", "if", "container", "services", "uses"}:
            found.append(f"{job_id}: an unexpected job key")
        if job["runs-on"] != "ubuntu-latest":
            found.append(f"{job_id}: another runner")
        # Only the first two tries of the uv install may fail and go on
        # (tests/test_workflow_toolchain_pins.py, three tries).
        if "continue-on-error" in str(
            {key: value for key, value in job.items() if key != "steps"}
        ) or any(
            "continue-on-error" in str(step)
            and not (
                step.get("id") in {"uv-try-1", "uv-try-2"}
                and step.get("uses", "").startswith("astral-sh/setup-uv@")
                and set(step)
                == {"name", "id", "if", "continue-on-error", "uses", "with"}
                - ({"if"} if step.get("id") == "uv-try-1" else set())
            )
            for step in steps
        ):
            found.append(f"{job_id}: continue-on-error")
        for step in steps:
            action = step.get("uses")
            if action is not None and not re.fullmatch(
                r"[\w.-]+/[\w.-]+@[0-9a-f]{40}", action
            ):
                found.append(f"{job_id}: an action is not pinned by commit")
            if (action or "").startswith("actions/checkout@") and step["with"] != {
                "persist-credentials": False
            }:
                found.append(f"{job_id}: the checkout keeps its token or a ref")
            if "${{" in step.get("run", ""):
                found.append(f"{job_id}: an expression in a run text")
            if "secrets" in str(step) or KEY in str(step):
                command = step.get("run", "").removeprefix(PROGRAM + " ")
                held.add((name, job_id, command))
                if step["run"] != f"{PROGRAM} {command}":
                    found.append(f"{job_id}: the key step runs something else")
                if set(step) != {"name", "env", "run"}:
                    found.append(f"{job_id}: an unexpected key of the key step")
                if step["env"].get(KEY) != "${{ secrets." + KEY + " }}":
                    found.append(f"{job_id}: the key has another source")
                if len(re.findall("secrets", str(step))) != 1:
                    found.append(f"{job_id}: another secret beside the key")
        selects = _environment(job) == ENVIRONMENT
        if selects != any(job_id == item[1] for item in held):
            found.append(f"{job_id}: the environment and the key step differ")
        if selects:
            # The key job runs the checkout and the one program, no more.
            others = [step for step in steps if KEY not in str(step)]
            if [
                step
                for step in others
                if not str(step.get("uses")).startswith("actions/checkout@")
            ]:
                found.append(f"{job_id}: the key job runs other code")
    if held != {item for item in KEY_STEPS if item[0] == name}:
        found.append("the key steps are not the listed ones")
    return found


@pytest.mark.parametrize("name", [PUBLISH, CHECK])
def test_the_app_workflows_have_the_reviewed_form(name: str) -> None:
    assert problems(name, _load(name)) == []


def _key_step(workflow: dict) -> dict:
    return list(workflow["jobs"].values())[-1]["steps"][-1]


def _last_job(workflow: dict) -> dict:
    return list(workflow["jobs"].values())[-1]


CHANGES = {
    "another trigger": lambda w: w[True].update(push=None),
    "callable": lambda w: w[True].update(workflow_call=None),
    "schedule only": lambda w: w.update({True: {"schedule": []}}),
    "a write permission": lambda w: w["permissions"].update(statuses="write"),
    "job permissions": lambda w: _last_job(w).update(permissions="write-all"),
    "continue on error": lambda w: _key_step(w).update({"continue-on-error": True}),
    "always": lambda w: _key_step(w).update({"if": "always()"}),
    "no environment": lambda w: _last_job(w).pop("environment"),
    "key in the job environment": lambda w: _last_job(w).update(env={KEY: "x"}),
    "a second secret": lambda w: _key_step(w)["env"].update(
        X="${{ secrets.GITHUB_TOKEN }}"
    ),
    "all secrets": lambda w: _key_step(w)["env"].update(
        {KEY: "${{ toJSON(secrets) }}"}
    ),
    "key in the run text": lambda w: _key_step(w).update(
        run="echo ${{ secrets." + KEY + " }}"
    ),
    "more commands": lambda w: _key_step(w).update(
        run=_key_step(w)["run"] + "\necho done"
    ),
    "not isolated": lambda w: _key_step(w).update(
        run=_key_step(w)["run"].replace(" -I -S", "")
    ),
    "an action by tag": lambda w: _last_job(w)["steps"][-2].update(
        uses="actions/checkout@v6"
    ),
    "a checkout of another ref": lambda w: _last_job(w)["steps"][-2]["with"].update(
        ref="${{ inputs.head }}"
    ),
    "code before the key": lambda w: _last_job(w)["steps"].insert(
        1, {"run": "pip install x"}
    ),
    "code after the key": lambda w: _last_job(w)["steps"].append({"run": "true"}),
    "no ref check": lambda w: next(iter(w["jobs"].values()))["steps"].pop(0),
    "no settings job": lambda w: w["jobs"].pop("settings"),
    "settings not waited for": lambda w: _last_job(w).pop("needs"),
    "settings in the environment": lambda w: w["jobs"]["settings"].update(
        environment=ENVIRONMENT
    ),
    "the key itself in the settings job": lambda w: _key_step(
        {"jobs": {"settings": w["jobs"]["settings"]}}
    )["env"].update({OUTSIDE: "${{ secrets." + KEY + " }}"}),
    "settings may fail": lambda w: w["jobs"]["settings"].update(
        {"continue-on-error": True}
    ),
    "cancelled by the next": lambda w: w["concurrency"].update(
        {"cancel-in-progress": True}
    ),
}


@pytest.mark.parametrize("name", [PUBLISH, CHECK])
@pytest.mark.parametrize("change", sorted(CHANGES))
def test_each_weaker_form_is_reported(name: str, change: str) -> None:
    workflow = copy.deepcopy(_load(name))
    CHANGES[change](workflow)
    assert problems(name, workflow) != []


def test_no_other_workflow_names_the_environment_or_its_key() -> None:
    texts = _texts()
    assert {PUBLISH, CHECK} <= set(texts)
    for name, text in texts.items():
        if name in (PUBLISH, CHECK):
            continue
        lowered = text.casefold()
        assert ENVIRONMENT not in lowered, name
        assert "axiom_candidate_review_app" not in lowered, name
        # Neither App workflow is callable; no other workflow names them.
        assert PUBLISH not in text and CHECK not in text, name


def test_the_plan_job_has_no_key_and_the_key_job_waits_for_it() -> None:
    jobs = _load(PUBLISH)["jobs"]
    assert list(jobs) == ["settings", "plan", "publish"]
    assert "environment" not in jobs["plan"]
    assert "secrets" not in str(jobs["plan"])
    assert jobs["plan"]["needs"] == "settings"
    assert jobs["publish"]["needs"] == ["settings", "plan"]
    # Without a plan there is no output, and the key job does not start.
    assert "if" not in jobs["publish"]
    assert jobs["plan"]["outputs"] == {
        "publication": "${{ steps.plan.outputs.publication }}"
    }
    plan = jobs["plan"]["steps"][-1]
    assert plan["id"] == "plan"
    assert plan["env"]["AXIOM_ADMISSION_READ_TOKEN"] == "${{ github.token }}"
    assert "scripts/plan_app_review_status.py" in plan["run"]
    # Both jobs get the dispatch's own values; the key job does not take them
    # from the plan job.
    dispatched = {
        "HEAD_SHA": "${{ inputs.head }}",
        "EXPECTED_STATE": "${{ inputs.expected_state }}",
        "EXPECTED_DESCRIPTION": "${{ inputs.expected_description }}",
    }
    assert dispatched.items() <= plan["env"].items()
    key = jobs["publish"]["steps"][-1]
    assert (
        key["env"]
        == {
            KEY: "${{ secrets." + KEY + " }}",
            CLIENT_ID: "${{ vars." + CLIENT_ID + " }}",
            "PUBLICATION_JSON": "${{ needs.plan.outputs.publication }}",
        }
        | dispatched
    )


def test_the_plan_job_restores_no_shared_cache() -> None:
    tries = [
        step
        for step in _load(PUBLISH)["jobs"]["plan"]["steps"]
        if step.get("uses", "").startswith("astral-sh/setup-uv@")
    ]
    assert len(tries) == 3
    for setup in tries:
        assert setup["with"] == {"version": "0.11.7", "enable-cache": "false"}


def test_the_dispatch_inputs_are_the_ones_that_the_review_machine_sends() -> None:
    """The names are in ``_plan_and_dispatch``; GitHub refuses an unknown one."""

    inputs = _load(PUBLISH)[True]["workflow_dispatch"]["inputs"]
    script = (ROOT / "scripts" / "publish_candidate_review.py").read_text("utf-8")
    assert set(re.findall(r'"inputs\[(\w+)\]"', script)) == set(inputs)
    assert f"/actions/workflows/{PUBLISH}/dispatches" in script.replace('"\n    "', "")
    required = {name for name, spec in inputs.items() if spec["required"]}
    assert required == set(inputs) - {"replacement_binding"}


def test_two_publications_of_one_head_do_not_run_at_once() -> None:
    assert _load(PUBLISH)["concurrency"]["group"].endswith("${{ inputs.head }}")


def test_the_proof_has_the_name_and_the_input_of_the_owners_steps() -> None:
    workflow = _load(CHECK)
    assert workflow["name"] == "Candidate review App check"
    inputs = workflow[True]["workflow_dispatch"]["inputs"]
    assert list(inputs) == ["pull_request"]
    assert inputs["pull_request"]["required"] is True
