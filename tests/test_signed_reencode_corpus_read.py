"""The signed re-encode reads R2-stored corpus scopes with the corpus read credentials.

Corpus scopes ingested after the storage switch exist only in R2, so the
provision-fetch step needs credentials. Those credentials are the organization's
corpus read pair (R2_CORPUS_READ_*, meant to be read-only; these tests pin the
secret names, not the key's scope). They reach exactly one step of the encode job
and the same step of the unprotected candidate_validation job. An ad hoc run
missing either value stops before the production-signing gate rather than after
it; queue dispatches skip that check, and the fetch step itself fails closed for
a lock-pinned corpus without both values.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from tests.environment_assertions import Names, hides_environment

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ".github/workflows/targeted-signed-reencode.yml"
FETCH_STEP = "Fetch pinned corpus provision objects"
CANDIDATE_FETCH_STEP = "Fetch the pinned corpus provisions for candidate validation"
PREFLIGHT_STEP = "Require corpus read credentials before the signing gate"
READ_ID = "${{ secrets.R2_CORPUS_READ_ACCESS_KEY_ID }}"
READ_SECRET = "${{ secrets.R2_CORPUS_READ_SECRET_ACCESS_KEY }}"
R2_SECRET = re.compile(r"secrets\s*\.\s*R2_", re.IGNORECASE)


def _workflow() -> dict:
    return yaml.safe_load((ROOT / WORKFLOW).read_text(encoding="utf-8"))


def _steps(workflow: dict):
    for job_id, job in workflow["jobs"].items():
        for index, step in enumerate(job.get("steps", [])):
            yield job_id, index, step


def _step(workflow: dict, name: str) -> tuple[str, int, dict]:
    matches = [(j, i, s) for j, i, s in _steps(workflow) if s.get("name") == name]
    assert len(matches) == 1, f"expected exactly one step named {name!r}"
    return matches[0]


def test_fetch_step_uses_the_read_only_corpus_secrets():
    _, _, step = _step(_workflow(), FETCH_STEP)
    env = step["env"]
    assert env["R2_ACCESS_KEY_ID"] == READ_ID
    assert env["R2_SECRET_ACCESS_KEY"] == READ_SECRET


PRESENCE = (
    "${{ secrets.R2_CORPUS_READ_ACCESS_KEY_ID != '' "
    "&& secrets.R2_CORPUS_READ_SECRET_ACCESS_KEY != '' }}"
)
# Any spelling of a reference to an R2 secret: dot or bracket access, any case.
R2_REFERENCE = re.compile(r"\bsecrets\s*(?:\.\s*R2_|\[\s*['\"]R2_)", re.IGNORECASE)


def _strings(value: object, path: tuple = ()):
    if isinstance(value, dict):
        for key, child in value.items():
            yield from _strings(child, (*path, key))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _strings(child, (*path, index))
    elif isinstance(value, str):
        yield path, value


def test_r2_secrets_appear_only_at_the_sanctioned_places():
    """Walk the whole workflow: R2 secret values reach only the two env entries of
    the encode job's fetch step and of the candidate validation's, and the
    preflight's single env entry tests presence only."""
    workflow = _workflow()
    _, fetch_index, _ = _step(workflow, FETCH_STEP)
    _, preflight_index, _ = _step(workflow, PREFLIGHT_STEP)
    candidate_job, candidate_index, _ = _step(workflow, CANDIDATE_FETCH_STEP)
    assert candidate_job == "candidate_validation"
    candidate_env = ("jobs", candidate_job, "steps", candidate_index, "env")
    expected = {
        (*candidate_env, "R2_ACCESS_KEY_ID"): READ_ID,
        (*candidate_env, "R2_SECRET_ACCESS_KEY"): READ_SECRET,
        ("jobs", "encode", "steps", fetch_index, "env", "R2_ACCESS_KEY_ID"): READ_ID,
        (
            "jobs",
            "encode",
            "steps",
            fetch_index,
            "env",
            "R2_SECRET_ACCESS_KEY",
        ): READ_SECRET,
        (
            "jobs",
            "attempt_budget",
            "steps",
            preflight_index,
            "env",
            "HAS_CORPUS_READ",
        ): PRESENCE,
    }
    found = {
        path: value for path, value in _strings(workflow) if R2_REFERENCE.search(value)
    }
    assert found == expected


def test_the_preflight_env_is_exactly_the_presence_check_and_cannot_be_skipped():
    workflow = _workflow()
    _, _, step = _step(workflow, PREFLIGHT_STEP)
    assert step["env"] == {"HAS_CORPUS_READ": PRESENCE}
    assert "continue-on-error" not in step
    assert "if" not in step
    assert "continue-on-error" not in workflow["jobs"]["attempt_budget"]


def test_encode_is_admitted_only_after_a_successful_or_skipped_preflight():
    condition = _workflow()["jobs"]["encode"]["if"]
    results = re.findall(
        r"needs\.attempt_budget\.result\s*(==|!=)\s*'([a-z]+)'", condition
    )
    # The first two admit the budget job's result. The third is part of the
    # candidate validation's rule: a queue run skips both jobs
    # (tests/test_candidate_prevalidation.py checks the whole condition).
    assert results == [("==", "success"), ("==", "skipped"), ("==", "skipped")]
    assert "always()" not in condition


def test_the_preflight_runs_before_the_gate_and_before_the_budget():
    workflow = _workflow()
    job_id, index, step = _step(workflow, PREFLIGHT_STEP)
    assert job_id == "attempt_budget"
    assert "environment" not in workflow["jobs"][job_id]
    names = [s.get("name") for s in workflow["jobs"][job_id]["steps"]]
    assert index < names.index("Enforce failed-attempt budget")
    assert "attempt_budget" in workflow["jobs"]["encode"]["needs"]
    expression = step["env"]["HAS_CORPUS_READ"]
    assert "secrets.R2_CORPUS_READ_ACCESS_KEY_ID != ''" in expression
    assert "secrets.R2_CORPUS_READ_SECRET_ACCESS_KEY != ''" in expression


@hides_environment
def _run(script: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["bash", "-c", script],
        env=Names({"PATH": "/usr/bin:/bin", **env}),
        capture_output=True,
        text=True,
    )


def test_the_preflight_fails_unless_both_secrets_are_set():
    _, _, step = _step(_workflow(), PREFLIGHT_STEP)
    script = step["run"]
    assert _run(script, {"HAS_CORPUS_READ": "true"}).returncode == 0
    for value in ("false", "", "True"):
        result = _run(script, {"HAS_CORPUS_READ": value})
        assert result.returncode == 1
        assert "R2_CORPUS_READ_ACCESS_KEY_ID" in result.stderr


def _fetch_sandbox(tmp_path, *, locks: bool, provisions: bool):
    """A working directory for the fetch step, with a stub `uv` that records any fetch."""
    corpus = tmp_path / "axiom-corpus"
    if locks:
        (corpus / ".axiom" / "corpus-locks").mkdir(parents=True)
    if provisions:
        (corpus / "data" / "corpus" / "provisions").mkdir(parents=True)
    release = tmp_path / "release.json"
    release.write_text(
        '{"content": {"artifacts": [{"artifact_class": "provisions",'
        ' "path": "data/corpus/provisions/us/statute/x.jsonl"}]}}'
    )
    stub = tmp_path / "bin"
    stub.mkdir()
    marker = tmp_path / "fetched"
    (stub / "uv").write_text(f'#!/bin/sh\necho "$@" > "{marker}"\n')
    (stub / "uv").chmod(0o755)
    jq = shutil.which("jq")
    assert jq, "jq is required to run the fetch step"
    path = f"{stub}:{Path(jq).parent}:/usr/bin:/bin"
    return release, marker, path


def _bash4() -> str | None:
    """A bash with mapfile (4+). CI's Ubuntu runners have one; macOS /bin/bash is 3.2."""
    for candidate in (
        shutil.which("bash"),
        "/opt/homebrew/bin/bash",
        "/usr/local/bin/bash",
    ):
        if candidate and Path(candidate).exists():
            out = subprocess.run(
                [candidate, "-c", "echo ${BASH_VERSINFO[0]}"],
                capture_output=True,
                text=True,
            ).stdout.strip()
            if out.isdigit() and int(out) >= 4:
                return candidate
    return None


@hides_environment
def _run_fetch(step, tmp_path, release, path, env, bash="bash"):
    return subprocess.run(
        [bash, "-c", step["run"]],
        env=Names({"PATH": path, "RELEASE_OBJECT": str(release), **env}),
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )


def test_a_locked_pin_stops_before_fetching_without_credentials(tmp_path):
    _, _, step = _step(_workflow(), FETCH_STEP)
    release, marker, path = _fetch_sandbox(tmp_path, locks=True, provisions=False)
    for env in ({}, {"R2_ACCESS_KEY_ID": "id"}, {"R2_SECRET_ACCESS_KEY": "s"}):
        result = _run_fetch(step, tmp_path, release, path, env)
        assert result.returncode == 1
        assert "R2 corpus read credentials" in result.stderr
        assert not marker.exists()


def test_a_locked_pin_with_credentials_fetches_its_provisions(tmp_path):
    bash = _bash4()
    if bash is None:
        pytest.skip("the fetch step needs bash 4+ (mapfile); CI runs it on Ubuntu")
    _, _, step = _step(_workflow(), FETCH_STEP)
    release, marker, path = _fetch_sandbox(tmp_path, locks=True, provisions=False)
    result = _run_fetch(
        step,
        tmp_path,
        release,
        path,
        {"R2_ACCESS_KEY_ID": "id", "R2_SECRET_ACCESS_KEY": "s"},
        bash=bash,
    )
    assert result.returncode == 0, result.stderr
    assert "--path data/corpus/provisions/us/statute/x.jsonl" in marker.read_text()


def test_a_lockless_pin_needs_no_credentials(tmp_path):
    # A git-history pin carries its provisions in the checkout and never reads R2.
    _, _, step = _step(_workflow(), FETCH_STEP)
    release, marker, path = _fetch_sandbox(tmp_path, locks=False, provisions=True)
    result = _run_fetch(step, tmp_path, release, path, {})
    assert result.returncode == 0, result.stderr
    assert "R2 corpus read credentials" not in result.stderr
    assert not marker.exists()


def test_a_pin_with_neither_locks_nor_provisions_fails(tmp_path):
    _, _, step = _step(_workflow(), FETCH_STEP)
    release, marker, path = _fetch_sandbox(tmp_path, locks=False, provisions=False)
    result = _run_fetch(step, tmp_path, release, path, {})
    assert result.returncode == 1
    assert "neither locks nor provisions" in result.stderr
    assert not marker.exists()


def _stub_python(directory: Path, record: Path) -> None:
    """A stub `python` that appends each argument it receives to `record`, NUL-terminated."""
    script = directory / "python"
    script.write_text(f'#!/bin/sh\nprintf \'%s\\0\' "$@" >> "{record}"\n')
    script.chmod(0o755)


def _recorded_args(record: Path) -> list[str]:
    return record.read_text().split("\0")[:-1]


def test_the_preflight_records_the_message_it_prints(tmp_path):
    # The step records exactly the line it prints, and that line names the credentials.
    _, _, step = _step(_workflow(), PREFLIGHT_STEP)
    stub = tmp_path / "bin"
    stub.mkdir()
    record = tmp_path / "python-args"
    _stub_python(stub, record)
    result = _run(
        step["run"], {"PATH": f"{stub}:/usr/bin:/bin", "HAS_CORPUS_READ": "false"}
    )
    assert result.returncode == 1
    assert record.exists(), result.stderr
    args = _recorded_args(record)
    assert args[:3] == [
        "axiom-encode/scripts/infra_issue.py",
        "record",
        "infra:require-corpus-read-credentials",
    ]
    assert len(args) == 4
    assert result.stderr == args[3] + "\n"
    assert "R2_CORPUS_READ_ACCESS_KEY_ID" in args[3]
    assert "R2_CORPUS_READ_SECRET_ACCESS_KEY" in args[3]


def test_the_fetch_refusal_records_the_message_it_prints(tmp_path):
    # The step records exactly the line it prints, and that line names the credentials.
    _, _, step = _step(_workflow(), FETCH_STEP)
    release, marker, path = _fetch_sandbox(tmp_path, locks=True, provisions=False)
    stub = tmp_path / "bin"
    assert path.split(":")[0] == str(stub)
    record = tmp_path / "python-args"
    _stub_python(stub, record)
    result = _run_fetch(step, tmp_path, release, path, {})
    assert result.returncode == 1
    assert record.exists(), result.stderr
    args = _recorded_args(record)
    assert args[:3] == [
        "axiom-encode/scripts/infra_issue.py",
        "record",
        "infra:fetch-pinned-corpus-provision-objects",
    ]
    assert len(args) == 4
    assert result.stderr == args[3] + "\n"
    assert "R2_CORPUS_READ_ACCESS_KEY_ID" in args[3]
    assert "R2_CORPUS_READ_SECRET_ACCESS_KEY" in args[3]
    assert not marker.exists()
