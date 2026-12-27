"""Exercise the planned signing key change with synthetic public keys and bytes."""

import base64
import functools
import hashlib
import json
import os
import re
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import yaml

from scripts import install_retired_apply_inventory as installer
from scripts.provision_verification_supervisor import _load_retired_apply_inventory
from tests.test_provision_verification_supervisor import _owner_frozen_inventory

WORKFLOWS = {
    "targeted-signed-reencode": "encode",
    "golden-regeneration": "drift",
    "bulk-encode": "preclassify",
}
ROOT = Path(__file__).resolve().parents[1]
ACTIVE, FIRST, SECOND = (base64.b64encode(bytes([n]) * 32).decode() for n in range(3))
COMMIT = "c" * 40
DATA = (json.dumps(_owner_frozen_inventory()) + "\n").encode()
DIGEST = hashlib.sha256(DATA).hexdigest()
PINS = {
    "retired_apply_commit": COMMIT,
    "retired_apply_sha256": DIGEST,
    "retired_apply_roots": f"{FIRST} {SECOND}",
}
EMPTY = dict.fromkeys(PINS, "")
FLAGS = [
    "--retired-apply-root",
    FIRST,
    "--retired-apply-root",
    SECOND,
    "--retired-apply-inventory",
    "/etc/axiom-retired-apply-inventory.json",
]


@functools.cache
def _steps(name):
    workflow = yaml.safe_load((ROOT / ".github/workflows" / f"{name}.yml").read_text())
    inputs = workflow[True]["workflow_dispatch"].get("inputs", {})
    assert not {key.lower().replace("-", "_") for key in inputs} & PINS.keys()
    steps = workflow["jobs"][WORKFLOWS[name]]["steps"]
    (pins,) = (step for step in steps if step.get("id") == "retired_apply")
    (provision,) = (
        step
        for step in steps
        if "scripts/provision_verification_supervisor.py" in step.get("run", "")
    )
    assert steps.index(pins) < steps.index(provision)
    assert provision.get("working-directory", ".") == (
        "." if name == "bulk-encode" else "axiom-encode"
    )
    for key in PINS:
        assert (
            provision["env"][key.upper()]
            == "${{ steps.retired_apply.outputs." + key + " }}"
        )
    return pins["run"], provision["run"]


def _literals(source):
    assert "${{" not in source
    values = re.findall(r"'(retired_apply_\w+)=([A-Za-z0-9+/= ]*)'", source)
    assert [key for key, _ in values] == list(PINS)
    return dict(values)


def _consistent(sources):
    assert len({tuple(_literals(source).items()) for source in sources}) == 1


def test_workflows_pin_the_same_literal_trust():
    _consistent([_steps(name)[0] for name in WORKFLOWS])


@pytest.mark.parametrize("key", PINS)
def test_one_different_workflow_pin_is_rejected(key):
    sources = [_steps(name)[0] for name in WORKFLOWS]
    old = _literals(sources[1])[key]
    sources[1] = sources[1].replace(f"'{key}={old}'", f"'{key}={old}a'")
    with pytest.raises(AssertionError):
        _consistent(sources)


def test_golden_reads_complete_history_only_when_pinned():
    workflow = yaml.safe_load(
        (ROOT / ".github/workflows/golden-regeneration.yml").read_text()
    )
    steps = workflow["jobs"]["drift"]["steps"]
    (checkout,) = (
        s
        for s in steps
        if s.get("with", {}).get("repository") == "TheAxiomFoundation/rulespec-us"
    )
    assert steps.index(
        next(s for s in steps if s.get("id") == "retired_apply")
    ) < steps.index(checkout)
    assert (
        checkout["with"]["fetch-depth"]
        == "${{ steps.retired_apply.outputs.retired_apply_commit && '0' || '1' }}"
    )


def _probe(name, pins, tmp_path, *, fail=False):
    # Run the literal pin step and model the exact Actions bindings checked above.
    source, setup = _steps(name)
    for key, value in _literals(source).items():
        source = source.replace(f"'{key}={value}'", f"'{key}={pins[key]}'")
    env = {
        "PATH": os.defpath,
        "GITHUB_OUTPUT": str(tmp_path / "outputs"),
        "TRUST_APPLY_ROOT": ACTIVE,
        "TRUST_EVAL_ROOT": "eval",
        "TRUST_CORPUS_RELEASE_ROOT": "corpus",
        "TRUST_RETIRED_CORPUS_RELEASE_ROOT": "old",
        "RUNNER_TEMP": "/runner temp",
        "GITHUB_WORKSPACE": "/workspace",
        "AXIOM_ENCODER_COMMIT": "encoder",
        "GITHUB_SHA": "workflow",
        "LIVE_PR_ADMISSION": "true",
        "PROGRAM_ENGINE_ENABLED": "true",
        "PROGRAM_ENGINE_REF": "engine",
        "retired_apply_flags": "--unexpected",
        "retired_apply_args": "--unexpected",
    }
    for key in pins:
        for alias in (key, key.upper(), "INPUT_" + key.upper()):
            env[alias] = "untrusted"
    subprocess.run(["bash", "-e", "-c", source], env=env, check=True)
    outputs = dict(
        line.split("=", 1) for line in (tmp_path / "outputs").read_text().splitlines()
    )
    assert outputs == pins
    env.update({key.upper(): value for key, value in outputs.items()})

    # Replace privileged commands with recorders before handing the excerpt to bash.
    start = (
        "reviewed_pr_args=()"
        if name == "targeted-signed-reencode"
        else "retired_apply_flags="
    )
    snippet = "\nsudo ".join(setup[setup.index(start) :].split("\nsudo ", 2)[:2])
    install = "sudo .venv/bin/python -I scripts/install_retired_apply_inventory.py"
    provision = "sudo .venv/bin/python scripts/provision_verification_supervisor.py"
    assert snippet.count(install) == snippet.count(provision) == 1
    snippet = snippet.replace(install, "record_install").replace(
        provision, "record_provision"
    )
    recorders = r"""
record_install() {
    printf '%s\n' "$@" >&2
    printf '%s' "$FLAGS"
    return "$STATUS"
}
record_provision() { printf '%s\n' "$@"; }
"""
    env.update(
        FLAGS=" ".join(FLAGS) if pins == PINS else "", STATUS="1" if fail else "0"
    )
    result = subprocess.run(
        ["bash", "-e", "-c", recorders + snippet],
        env=env,
        text=True,
        capture_output=True,
    )
    assert result.stderr.splitlines() == [*pins.values(), ACTIVE]
    return result


@pytest.mark.parametrize("name", WORKFLOWS)
@pytest.mark.parametrize("pins", [EMPTY, PINS], ids=["empty", "pinned"])
def test_provision_argv_ignores_input_and_environment(name, pins, tmp_path):
    result = _probe(name, pins, tmp_path)
    expected = [
        "--destination",
        "/opt/axiom-verification",
        "--supervisor",
        "/runner temp/axiom-encode-signing-supervisor",
        "--site-packages",
        "/runner temp/axiom-verification-site-packages",
        "--apply-root",
        ACTIVE,
        "--eval-root",
        "eval",
        "--corpus-release-root",
        "corpus",
        "--retired-corpus-release-root",
        "old",
        *(FLAGS if pins == PINS else []),
        "--git",
        "/usr/bin/git",
    ]
    if name == "targeted-signed-reencode":
        expected += [
            "--encoder-git-root",
            "/workspace/axiom-encode",
            "--encoder-commit",
            "encoder",
            "--workflow-commit",
            "workflow",
            "--encoder-origin-repository",
            "github.com/TheAxiomFoundation/axiom-encode",
            "--program-rules-engine-binary",
            "/workspace/axiom-program-rules-engine/target/release/axiom-rules-engine",
            "--program-rules-engine-commit",
            "engine",
            "--reviewed-pr-selector",
            "/runner temp/reviewed-pr-selector.json",
        ]
    assert result.returncode == 0
    assert result.stdout.splitlines() == expected


@pytest.mark.parametrize("name", WORKFLOWS)
def test_install_failure_stops_before_provision(name, tmp_path):
    result = _probe(name, {**PINS, "retired_apply_commit": ""}, tmp_path, fail=True)
    assert result.returncode != 0
    assert result.stdout == ""


@pytest.fixture
def https(monkeypatch):
    # Never attempt an installation on the host, even if a check regresses.
    monkeypatch.setattr(
        installer, "_install", lambda _: pytest.fail("unexpected installation")
    )
    connection = MagicMock()
    response = connection.return_value.getresponse.return_value.__enter__.return_value
    response.status = 200
    response.read.return_value = DATA
    monkeypatch.setattr(installer.http.client, "HTTPSConnection", connection)
    return connection, response


def test_empty_is_silent_even_with_inherited_pins(https, monkeypatch, capsys):
    for name, value in PINS.items():
        monkeypatch.setenv(name.upper(), value)
    installer.main(*EMPTY.values(), "")
    https[0].assert_not_called()
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize("missing", PINS)
def test_incomplete_pins_fail_before_fetch(https, missing):
    with pytest.raises(SystemExit, match="together"):
        installer.main(*{**PINS, missing: ""}.values(), ACTIVE)
    https[0].assert_not_called()


@pytest.mark.parametrize("commit,digest", [("main", DIGEST), (COMMIT, "0" * 63)])
def test_malformed_pin_fails_before_fetch(https, commit, digest):
    with pytest.raises(SystemExit, match="together"):
        installer.main(commit, digest, FIRST, ACTIVE)
    https[0].assert_not_called()


@pytest.mark.parametrize("key", ["raw", "pem", "escaped"])
def test_retired_root_cannot_be_active(https, key):
    der = bytes.fromhex("302a300506032b6570032100") + base64.b64decode(SECOND)
    pem = (
        "-----BEGIN PUBLIC KEY-----\n"
        + base64.b64encode(der).decode()
        + "\n-----END PUBLIC KEY-----"
    )
    active = {"raw": SECOND, "pem": pem, "escaped": pem.replace("\n", "\\n")}[key]
    with pytest.raises(SystemExit, match="matches the active"):
        installer.main(*PINS.values(), active)
    https[0].assert_not_called()


@pytest.mark.parametrize("root", [FIRST[:-2] + "B=", "AAAA", FIRST + "  " + SECOND])
def test_only_canonical_raw_public_roots(https, root):
    with pytest.raises(SystemExit, match="Invalid retired"):
        installer.main(COMMIT, DIGEST, root, ACTIVE)
    https[0].assert_not_called()


def test_wrong_digest_rejected_before_json_or_install(https):
    https[1].read.return_value = b"not JSON"
    with pytest.raises(SystemExit, match="SHA-256 mismatch"):
        installer.main(*PINS.values(), ACTIVE)


def test_oversize_fails_even_with_matching_digest(https):
    data = b" " * (16 * 1024 * 1024 + 1)
    https[1].read.return_value = data
    with pytest.raises(SystemExit, match="size"):
        installer._fetch(COMMIT, hashlib.sha256(data).hexdigest())
    https[1].read.assert_called_once_with(len(data))


def test_redirect_is_not_followed(https):
    https[1].status = 302
    with pytest.raises(SystemExit, match="HTTP 302"):
        installer._fetch(COMMIT, DIGEST)
    https[1].read.assert_not_called()


def test_exact_fetch_bytes_and_arguments(https, monkeypatch, capsys):
    install = MagicMock()
    monkeypatch.setattr(installer, "_install", install)
    installer.main(*PINS.values(), ACTIVE)
    https[0].assert_called_once_with("raw.githubusercontent.com", timeout=180)
    https[0].return_value.request.assert_called_once_with(
        "GET",
        f"/TheAxiomFoundation/.github/{COMMIT}/.github/retired-apply-inventory.json",
    )
    install.assert_called_once_with(DATA)
    assert capsys.readouterr().out == " ".join(FLAGS) + "\n"


@pytest.fixture
def destination(tmp_path, monkeypatch):
    path = tmp_path / "inventory.json"
    monkeypatch.setattr(installer, "INVENTORY", path)

    def protected_metadata(component):
        mode = component.stat().st_mode if component == path else stat.S_IFDIR | 0o755
        return SimpleNamespace(st_uid=0, st_mode=mode)

    monkeypatch.setattr(Path, "lstat", protected_metadata)
    fstat = os.fstat
    monkeypatch.setattr(
        os, "fstat", lambda fd: SimpleNamespace(st_uid=0, st_mode=fstat(fd).st_mode)
    )
    return path


def test_install_read_only_bytes(destination):
    installer._install(DATA)
    assert stat.S_IMODE(destination.stat().st_mode) == 0o444
    assert destination.read_bytes() == DATA
    assert _load_retired_apply_inventory(destination) == _owner_frozen_inventory()


@pytest.mark.parametrize("kind", ["symlink", "writable"])
def test_never_reuse_a_destination(destination, kind):
    target = destination.with_name("target")
    if kind == "symlink":
        destination.symlink_to(target)
    else:
        destination.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        installer._install(DATA)
    assert not target.exists()
    if kind == "writable":
        assert destination.read_bytes() == b"existing"


@pytest.mark.parametrize(
    "uid,mode",
    [(1, stat.S_IFDIR | 0o755), (0, stat.S_IFDIR | 0o775), (0, stat.S_IFLNK | 0o755)],
)
def test_refuse_unprotected_ancestor(destination, monkeypatch, uid, mode):
    safe = Path.lstat
    monkeypatch.setattr(
        Path,
        "lstat",
        lambda p: (
            SimpleNamespace(st_uid=uid, st_mode=mode)
            if p == destination.parent.parent
            else safe(p)
        ),
    )
    with pytest.raises(SystemExit, match="Unprotected"):
        installer._install(DATA)
    assert not destination.exists()


def test_refuse_non_root_file(destination, monkeypatch):
    monkeypatch.setattr(
        os, "fstat", lambda _: SimpleNamespace(st_uid=1, st_mode=stat.S_IFREG)
    )
    with pytest.raises(SystemExit, match="root-owned"):
        installer._install(DATA)
