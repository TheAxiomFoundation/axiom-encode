"""The workflow passes selectors, not caller-provided review authority."""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import prepare_signed_backfill as helper
from axiom_encode import reviewed_pr_admission as admission
from tests.environment_assertions import Names, hides_environment, unset_variable


def test_workflow_preflight_uses_locked_runtime_before_identity_checks():
    root = Path(__file__).resolve().parents[1]
    workflow = yaml.safe_load(
        (root / ".github/workflows/targeted-signed-reencode.yml").read_text()
    )
    steps = workflow["jobs"]["encode"]["steps"]
    names = [step.get("name") for step in steps]
    setup = names.index("Install locked preflight runtime")
    preflight = names.index("Preflight live reviewed PR promotion")
    identities = names.index("Verify immutable checkout identities")
    assert names.index("Install uv") < names.index("Set up Python") < setup
    assert setup < preflight < identities < names.index("Build Axiom rules engine")
    assert steps[setup]["working-directory"] == "axiom-encode"
    assert (
        'test "$(git rev-parse HEAD)" = "$AXIOM_ENCODER_COMMIT"'
        in (steps[setup]["run"])
    )
    assert (
        "uv sync --no-config --locked --python 3.13 --extra api --no-dev"
        in steps[setup]["run"]
    )
    assert (
        "axiom-encode/.venv/bin/python "
        "axiom-encode/scripts/prepare_reviewed_pr_promotion.py prepare"
    ) in steps[preflight]["run"]
    assert steps[preflight]["id"] == "reviewed_pr_admission"


def test_preflight_helper_resolves_canonical_path_in_installed_runtime(tmp_path):
    root = Path(__file__).resolve().parents[1]
    script_path = root / "scripts/prepare_reviewed_pr_promotion.py"
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import runpy, sys; "
            "script = runpy.run_path(sys.argv[1]); "
            "helper = script['load']('prepare_signed_backfill'); "
            "print(helper.citation_rulespec_path("
            "'us-az/manual/des/faa5/na-utility-expenses-and-allowances/block-13'))",
            str(script_path),
        ],
        cwd=tmp_path,
        env=Names(env),
        text=True,
        capture_output=True,
        check=True,
    )
    assert result.stdout.strip() == (
        "us-az/policies/des/faa5/na-utility-expenses-and-allowances/block-13.yaml"
    )


@pytest.fixture
def script(monkeypatch, tmp_path):
    path = (
        Path(__file__).resolve().parents[1] / "scripts/prepare_reviewed_pr_promotion.py"
    )
    spec = importlib.util.spec_from_file_location("promotion_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setenv("GITHUB_OUTPUT", str(tmp_path / "output"))
    monkeypatch.setenv("GITHUB_REPOSITORY", "TheAxiomFoundation/axiom-encode")
    monkeypatch.setenv("GITHUB_REF", "refs/heads/main")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "workflow_dispatch")
    monkeypatch.setenv("GITHUB_RUN_ID", "12345")
    monkeypatch.setenv("DISPATCH_ACTOR", "PavelMakarchuk")
    monkeypatch.setattr(
        "sys.argv",
        [
            str(path),
            "prepare",
            "--repo",
            str(tmp_path),
            "--selector",
            str(tmp_path / "selector.json"),
        ],
    )
    return module


def dispatch():
    return {
        "country": "us",
        "citation": "us/statute/7/2015/f",
        "rulespec_ref": "a" * 40,
        "replace_rulespec_path": "us/statutes/7/2015/f.yaml",
        "pr_base_branch": "codex/candidate",
        "open_pr": True,
        "source_bundle_json": json.dumps(
            {
                "schema": "axiom-encode/reviewed-pr-promotion/v1",
                "rulespec_pr": 42,
                "transaction": {
                    "schema": "axiom-encode/atomic-source-transaction/v5",
                    "source_bundle": [],
                    "canonical_refresh_bundle": [],
                    "primary_required_test_cases": [],
                    "require_complete_source_unit": True,
                    "manifest_only_refresh": False,
                    "reviewed_candidate_promotion": True,
                },
            }
        ),
    }


TOKEN = "ghs_" + "T" * 36


@pytest.mark.parametrize("token", ["", TOKEN], ids=["no-token", "job-token"])
@pytest.mark.parametrize("records", [False, True])
def test_prepare_derives_only_selector(script, monkeypatch, tmp_path, records, token):
    calls, switches = [], []

    @hides_environment
    def verify(selector, **switch):
        calls.append(selector)
        switches.append(switch)

    verifier = SimpleNamespace(
        PromotionSelector=admission.PromotionSelector,
        BatchPromotionSelector=admission.BatchPromotionSelector,
        reads_after_preflight=admission.reads_after_preflight,
        verify_reviewed_pr=verify,
    )
    monkeypatch.setattr(
        script,
        "load",
        lambda name: verifier if name == "reviewed_pr_admission" else helper,
    )
    monkeypatch.setattr(
        script.subprocess, "check_output", hides_environment(lambda *a, **kw: "a" * 40)
    )
    inputs = dispatch()
    if records:
        wrapper = json.loads(inputs["source_bundle_json"])
        wrapper["require_review_record"] = True
        inputs["source_bundle_json"] = json.dumps(wrapper)
    monkeypatch.setenv("DISPATCH_JSON", json.dumps(inputs))
    if token:
        monkeypatch.setenv("AXIOM_ADMISSION_READ_TOKEN", token)
    else:
        if "AXIOM_ADMISSION_READ_TOKEN" in os.environ:
            unset_variable(monkeypatch, "AXIOM_ADMISSION_READ_TOKEN")
    script.main()
    selector = json.loads((tmp_path / "selector.json").read_text())
    assert set(selector) == set(admission.PromotionSelector.__dataclass_fields__)
    assert selector["pr"] == 42 and selector["run_id"] == "12345"
    assert calls == [admission.selector_from_payload(selector)]
    # The preflight is the one process of the job that may wait for the
    # reset. It reserves the reads the rest of a one-unit job takes: 25, and
    # 26 when the run reads its review records.
    # It passes the step's read token as it is; with none, an empty value
    # (an anonymous read, as before).
    assert switches == [
        {
            "may_wait_for_reset": True,
            "reserve_reads": 26 if records else 25,
            "read_token": token,
        }
    ]
    assert (tmp_path / "output").read_text() == "enabled=true\n"


@pytest.mark.parametrize(
    "raw",
    [
        "[]",
        '{"schema":"axiom-encode/atomic-source-transaction/v5","reviewed_candidate_promotion":true}',
    ],
)
def test_old_route_has_no_network_preflight(script, monkeypatch, tmp_path, raw):
    def forbidden(*args):
        pytest.fail("legacy route must not query live authority")

    monkeypatch.setattr(
        script,
        "load",
        lambda name: (
            SimpleNamespace(verify_reviewed_pr=forbidden)
            if name == "reviewed_pr_admission"
            else helper
        ),
    )
    monkeypatch.setenv("DISPATCH_JSON", json.dumps({"source_bundle_json": raw}))
    script.main()
    assert not (tmp_path / "selector.json").exists()
    assert (tmp_path / "output").read_text() == "enabled=false\n"


@pytest.mark.parametrize("change", ["repair", "path", "head", "publish", "branch"])
def test_preflight_refuses_mixed_or_unbound_inputs(
    script, monkeypatch, tmp_path, change
):
    payload = dispatch()
    if change == "repair":
        payload["repair_mode"] = "full_artifact"
    elif change == "path":
        payload["replace_rulespec_path"] = "us/statutes/7/2015/other.yaml"
    elif change == "publish":
        payload["open_pr"] = False
    elif change == "branch":
        monkeypatch.setenv("GITHUB_REF", "refs/heads/untrusted")
    monkeypatch.setattr(
        script,
        "load",
        lambda name: admission if name == "reviewed_pr_admission" else helper,
    )
    monkeypatch.setattr(
        script.subprocess,
        "check_output",
        hides_environment(lambda *a, **kw: "b" * 40 if change == "head" else "a" * 40),
    )
    monkeypatch.setenv("DISPATCH_JSON", json.dumps(payload))
    with pytest.raises(ValueError):
        script.main()
    assert not (tmp_path / "selector.json").exists()


def test_publication_rechecks_provisioned_not_dispatch_evidence(
    script, monkeypatch, tmp_path
):
    evidence = {"selector": {"run_id": "12345"}}
    attestation = tmp_path / "runtime-attestation.json"
    attestation.write_text(json.dumps({"reviewed_pr_admission": evidence}))
    calls = []
    monkeypatch.setattr(
        script,
        "load",
        lambda name: SimpleNamespace(
            revalidate_admission=lambda value: calls.append(value)
        ),
    )
    monkeypatch.setattr(
        "sys.argv", ["prepare", "verify-publication", "--attestation", str(attestation)]
    )
    script.main()
    assert calls == [evidence]


@pytest.mark.parametrize(
    "change",
    [
        {"admission_basis": "owner_waiver"},
        {"admission_basis": None},
        {"admission_basis": "owner_dispatch", "approvals": []},
    ],
    ids=["unknown", "null", "empty-approvals-as-dispatch"],
)
def test_publication_reader_refuses_an_unknown_admission_basis(
    script, monkeypatch, tmp_path, change
):
    """The real reader, loaded as the workflow loads it; no GitHub read."""

    def no_network(*_args, **_kwargs):
        raise AssertionError("a refused admission must not reach GitHub")

    monkeypatch.setattr("urllib.request.build_opener", no_network)
    evidence = {
        "schema": admission.SCHEMA,
        "workflow_commit": "e" * 40,
        "selector": {},
        "record": {},
        **change,
    }
    attestation = tmp_path / "runtime-attestation.json"
    attestation.write_text(json.dumps({"reviewed_pr_admission": evidence}))
    monkeypatch.setattr(
        "sys.argv", ["prepare", "verify-publication", "--attestation", str(attestation)]
    )
    with pytest.raises(ValueError, match="admission") as refusal:
        script.main()
    assert type(refusal.value).__name__ == "AdmissionError"


def test_the_publication_recheck_never_reads_the_token(script, monkeypatch, tmp_path):
    """verify-publication revalidates with the default anonymous reader, also
    when the step variable is set in its environment."""
    calls = []

    @hides_environment
    def revalidate(payload, **switch):
        calls.append((payload, switch))

    monkeypatch.setattr(
        script,
        "load",
        lambda name: SimpleNamespace(revalidate_admission=revalidate),
    )
    attestation = tmp_path / "attestation.json"
    attestation.write_text(json.dumps({"reviewed_pr_admission": {"k": 1}}))
    monkeypatch.setenv("AXIOM_ADMISSION_READ_TOKEN", TOKEN)
    monkeypatch.setattr(
        sys,
        "argv",
        ["prepare", "verify-publication", "--attestation", str(attestation)],
    )
    script.main()
    assert calls == [({"k": 1}, {})]


def test_only_the_preflight_and_the_reader_steps_hold_the_read_token():
    """The variable is set in exactly two steps, to the job's own token, both
    before the supervisor is provisioned and before the signing key enters;
    no job or workflow level sets it."""
    root = Path(__file__).resolve().parents[1]
    text = (root / ".github/workflows/targeted-signed-reencode.yml").read_text()
    workflow = yaml.safe_load(text)
    assert "AXIOM_ADMISSION_READ_TOKEN" not in json.dumps(workflow.get("env") or {})
    holders = []
    for job_name, job in workflow["jobs"].items():
        assert "AXIOM_ADMISSION_READ_TOKEN" not in json.dumps(job.get("env") or {})
        for index, step in enumerate(job.get("steps") or []):
            # Any spelling, in any field (env, run, if, with).
            if "axiom_admission_read_token" in json.dumps(step).lower():
                holders.append((job_name, index, step))
    assert [(job, step["name"]) for job, _index, step in holders] == [
        ("encode", "Preflight live reviewed PR promotion"),
        ("encode", "Read candidate review records"),
    ]
    for _job, _index, step in holders:
        assert step["env"]["AXIOM_ADMISSION_READ_TOKEN"] == "${{ github.token }}"
    steps = workflow["jobs"]["encode"]["steps"]
    names = [step.get("name") for step in steps]
    key_steps = [
        index
        for index, step in enumerate(steps)
        if "AXIOM_ENCODE_APPLY_SIGNING_KEY" in json.dumps(step)
    ]
    provision = names.index("Provision protected signing supervisor")
    recheck = names.index("Recheck live reviewed PR authorization before publication")
    assert key_steps and provision < min(key_steps)
    assert all(index < provision for _job, index, _step in holders)
    for _job, _index, step in holders:
        # The holder's script does not hand the token on (no re-export, no
        # GITHUB_ENV, no second reference to the job token).
        run = step["run"].lower()
        for word in ("axiom_admission_read_token", "github_env", "github.token"):
            assert word not in run
    # The root provisioner, the publication recheck and every step that holds
    # the signing key hold no GitHub token in any spelling.
    for index in (provision, recheck, *key_steps):
        text = json.dumps(steps[index]).lower()
        for word in ("github.token", "github_token", "gh_token", "github['token']"):
            assert word not in text, (names[index], word)
    # The workflow token is read-only in the job that holds it.
    assert workflow["permissions"] == {"actions": "read", "contents": "read"}
    assert "permissions" not in workflow["jobs"]["encode"]


def test_git_in_the_preflight_does_not_get_the_read_token(
    script, monkeypatch, tmp_path
):
    """The step's token is for the admission reads only: the child git
    process that checks the checkout runs without the variable."""
    seen = []

    @hides_environment
    def check_output(*args, env, **kwargs):
        seen.append("AXIOM_ADMISSION_READ_TOKEN" in env)
        return "a" * 40

    verifier = SimpleNamespace(
        PromotionSelector=admission.PromotionSelector,
        BatchPromotionSelector=admission.BatchPromotionSelector,
        reads_after_preflight=admission.reads_after_preflight,
        verify_reviewed_pr=hides_environment(lambda selector, **switch: None),
    )
    monkeypatch.setattr(
        script,
        "load",
        lambda name: verifier if name == "reviewed_pr_admission" else helper,
    )
    monkeypatch.setattr(script.subprocess, "check_output", check_output)
    monkeypatch.setenv("DISPATCH_JSON", json.dumps(dispatch()))
    monkeypatch.setenv("AXIOM_ADMISSION_READ_TOKEN", TOKEN)
    script.main()
    assert seen == [False]
