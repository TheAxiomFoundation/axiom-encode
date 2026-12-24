"""The program engine of the signing runtime.

Covers the provisioner's install and attestation of the engine at the
RuleSpec pin ``axiom_artifact_rules_engine_ref``, the encoder's reader
(``axiom_encode.program_engine``), and the workflow wiring: on only for a lane
that declares the pin, the pin an ancestor of an allowed engine branch before
the checkout, and every lane without the pin unchanged.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import stat
import sys
from collections.abc import Mapping
from pathlib import Path

import pytest
import yaml

from axiom_encode import cli, program_engine
from tests.environment_assertions import Names, hides_environment, unset_variable

_SPEC = importlib.util.spec_from_file_location(
    "provision_verification_supervisor_program_engine",
    Path(__file__).resolve().parent.parent
    / "scripts"
    / "provision_verification_supervisor.py",
)
provisioner = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = provisioner
_SPEC.loader.exec_module(provisioner)

WORKFLOW = (
    Path(__file__).resolve().parent.parent
    / ".github"
    / "workflows"
    / "targeted-signed-reencode.yml"
)
COMMIT = "9a" * 20
OFFICIAL = "github.com/TheAxiomFoundation/axiom-encode"


def _bound_engine(
    directory: Path, *, commit: str = COMMIT, body: bytes = b"\x7fELF engine"
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    binary = directory / "axiom-rules-engine"
    binary.write_bytes(body)
    binary.chmod(0o755)
    receipt = directory / "axiom-rules-engine.provenance.json"
    receipt.write_text(
        json.dumps(
            {
                "engine_commit": commit,
                "binary_sha256": hashlib.sha256(body).hexdigest(),
                "cargo_profile": "release",
            }
        )
    )
    return binary


# --- Provisioner: install -------------------------------------------------------


def install(runtime: Path, binary: Path, commit: str) -> dict:
    """What provision() does: verify first, then install the verified bytes."""
    raw, digest = provisioner._verify_program_rules_engine(binary, commit)
    return provisioner._install_program_rules_engine(runtime, raw, digest, commit)


def test_install_copies_exact_bytes_read_only_and_reports_them(tmp_path):
    binary = _bound_engine(tmp_path / "engine")
    destination = tmp_path / "opt"
    destination.mkdir()
    member = install(destination, binary, COMMIT)
    installed = destination / "program-rules-engine" / "axiom-rules-engine"
    assert member == {
        "commit": COMMIT,
        "sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "path": str(installed),
    }
    assert installed.read_bytes() == binary.read_bytes()
    assert not installed.is_symlink()
    assert stat.S_IMODE(installed.stat().st_mode) == 0o555


@pytest.mark.parametrize("commit", ["9" * 39, "9" * 41, "G" * 40, "A" * 40, ""])
def test_install_refuses_a_malformed_commit(tmp_path, commit):
    binary = _bound_engine(tmp_path / "engine")
    with pytest.raises(SystemExit, match="full lowercase 40-hex"):
        install(tmp_path, binary, commit)


def test_install_refuses_a_receipt_for_another_commit(tmp_path):
    binary = _bound_engine(tmp_path / "engine", commit="8" * 40)
    with pytest.raises(SystemExit, match="does not bind"):
        install(tmp_path, binary, COMMIT)


def test_install_refuses_a_receipt_for_other_bytes(tmp_path):
    binary = _bound_engine(tmp_path / "engine")
    binary.write_bytes(b"\x7fELF swapped after binding")
    with pytest.raises(SystemExit, match="does not bind"):
        install(tmp_path, binary, COMMIT)


def test_install_refuses_a_missing_receipt(tmp_path):
    binary = _bound_engine(tmp_path / "engine")
    (tmp_path / "engine" / "axiom-rules-engine.provenance.json").unlink()
    with pytest.raises(SystemExit, match="program engine receipt"):
        install(tmp_path, binary, COMMIT)


def test_install_refuses_a_receipt_that_is_not_json(tmp_path):
    binary = _bound_engine(tmp_path / "engine")
    (tmp_path / "engine" / "axiom-rules-engine.provenance.json").write_text("{")
    with pytest.raises(SystemExit, match="not JSON"):
        install(tmp_path, binary, COMMIT)


def test_install_refuses_a_symlinked_binary(tmp_path):
    real = _bound_engine(tmp_path / "engine")
    link_dir = tmp_path / "linked"
    link_dir.mkdir()
    link = link_dir / "axiom-rules-engine"
    link.symlink_to(real)
    (link_dir / "axiom-rules-engine.provenance.json").write_bytes(
        (tmp_path / "engine" / "axiom-rules-engine.provenance.json").read_bytes()
    )
    with pytest.raises(SystemExit, match="cannot open program engine"):
        install(tmp_path, link, COMMIT)


def test_install_refuses_a_symlinked_receipt(tmp_path):
    binary = _bound_engine(tmp_path / "engine")
    receipt = tmp_path / "engine" / "axiom-rules-engine.provenance.json"
    moved = tmp_path / "receipt.json"
    receipt.rename(moved)
    receipt.symlink_to(moved)
    with pytest.raises(SystemExit, match="cannot open program engine receipt"):
        install(tmp_path, binary, COMMIT)


def test_install_refuses_a_directory_in_place_of_the_binary(tmp_path):
    binary = tmp_path / "engine" / "axiom-rules-engine"
    binary.mkdir(parents=True)
    with pytest.raises(SystemExit, match="not a regular file"):
        install(tmp_path, binary, COMMIT)


def test_reader_refuses_a_directory_in_place_of_the_toolchain(tmp_path):
    (tmp_path / ".axiom" / "workflow-toolchain.toml").mkdir(parents=True)
    with pytest.raises(program_engine.ProgramEngineError, match="not a regular file"):
        program_engine.declared_program_engine_ref(tmp_path)


@pytest.mark.parametrize("kind", ["directory", "symlink"])
def test_install_refuses_a_preexisting_install_directory(tmp_path, kind):
    binary = _bound_engine(tmp_path / "engine")
    destination = tmp_path / "opt"
    destination.mkdir()
    target = destination / "program-rules-engine"
    if kind == "directory":
        target.mkdir()
    else:
        target.symlink_to(tmp_path)
    with pytest.raises(SystemExit, match="already exists"):
        install(destination, binary, COMMIT)


def test_install_refuses_an_oversized_binary(tmp_path, monkeypatch):
    binary = _bound_engine(tmp_path / "engine")
    monkeypatch.setattr(provisioner, "_MAX_PROGRAM_ENGINE_BYTES", 4)
    with pytest.raises(SystemExit, match="byte bound"):
        install(tmp_path, binary, COMMIT)


# --- Provisioner: attestation and arguments ------------------------------------


def test_attestation_without_a_program_engine_keeps_its_shape(tmp_path):
    runtime = tmp_path / "python"
    runtime.mkdir()
    out = provisioner._publish_runtime_attestation(
        runtime, OFFICIAL, "a" * 40, "9.9.9", "b" * 64
    )
    payload = json.loads(out.read_text())
    assert set(payload) == {"schema", "provisioned_at", "axiom_encode"}


def test_attestation_records_the_program_engine(tmp_path):
    runtime = tmp_path / "python"
    runtime.mkdir()
    member = {"commit": COMMIT, "sha256": "c" * 64, "path": "/opt/x"}
    out = provisioner._publish_runtime_attestation(
        runtime, OFFICIAL, "a" * 40, "9.9.9", "b" * 64, program_rules_engine=member
    )
    assert json.loads(out.read_text())["program_rules_engine"] == member


@pytest.mark.parametrize(
    "binary,commit",
    [(Path("/tmp/engine"), None), (None, COMMIT)],
)
def test_provision_requires_both_program_engine_arguments(tmp_path, binary, commit):
    with pytest.raises(SystemExit, match="supplied together"):
        provisioner.provision(
            tmp_path / "destination",
            tmp_path / "supervisor",
            tmp_path / "site",
            "apply",
            "eval",
            "corpus",
            Path("/usr/bin/git"),
            program_rules_engine_binary=binary,
            program_rules_engine_commit=commit,
        )


def test_provision_requires_an_attested_encoder_for_the_program_engine(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(provisioner, "_signing_trust_roots_payload", lambda *args: {})
    with pytest.raises(SystemExit, match="requires an attested encoder snapshot"):
        provisioner.provision(
            tmp_path / "destination",
            tmp_path / "supervisor",
            tmp_path / "site",
            "apply",
            "eval",
            "corpus",
            Path("/usr/bin/git"),
            program_rules_engine_binary=tmp_path / "engine",
            program_rules_engine_commit=COMMIT,
        )


def test_argument_parser_reads_the_program_engine_unresolved():
    base = [
        "--destination", "/tmp/runtime",
        "--supervisor", "/tmp/supervisor",
        "--site-packages", "/tmp/packages",
        "--apply-root", "a",
        "--eval-root", "e",
        "--corpus-release-root", "c",
        "--git", "/tmp/git",
    ]  # fmt: skip
    parsed = provisioner._argument_parser().parse_args(base)
    assert parsed.program_rules_engine_binary is None
    assert parsed.program_rules_engine_commit is None
    parsed = provisioner._argument_parser().parse_args(
        [
            *base,
            "--program-rules-engine-binary",
            "/tmp/e/axiom-rules-engine",
            "--program-rules-engine-commit",
            COMMIT,
        ]  # fmt: skip
    )
    assert parsed.program_rules_engine_binary == Path("/tmp/e/axiom-rules-engine")
    assert parsed.program_rules_engine_commit == COMMIT
    # __main__ must not resolve the path: a symlink has to reach the
    # no-follow open and refuse there.
    source = Path(provisioner.__file__).read_text()
    main = source[source.index('if __name__ == "__main__":') :]
    assert "args.program_rules_engine_binary.absolute()" in main
    assert "args.program_rules_engine_binary.resolve()" not in main


# --- Encoder reader -------------------------------------------------------------


def _toolchain(checkout: Path, text: str) -> Path:
    (checkout / ".axiom").mkdir(parents=True, exist_ok=True)
    (checkout / ".axiom" / "workflow-toolchain.toml").write_text(text)
    return checkout


def test_declared_program_engine_ref_reads_the_rulespec_pin(tmp_path):
    checkout = _toolchain(
        tmp_path,
        f'[workflow_toolchain]\naxiom_rules_engine_ref = "{"1" * 40}"\n'
        f'axiom_artifact_rules_engine_ref = "{COMMIT}"\n',
    )
    assert program_engine.declared_program_engine_ref(checkout) == COMMIT


@pytest.mark.parametrize(
    "text",
    [
        "",
        "[workflow_toolchain]\n",
        f'[workflow_toolchain]\naxiom_rules_engine_ref = "{COMMIT}"\n',
        '[workflow_toolchain]\naxiom_artifact_rules_engine_ref = "main"\n',
        f'[workflow_toolchain]\naxiom_artifact_rules_engine_ref = "{COMMIT.upper()}"\n',
        f'axiom_artifact_rules_engine_ref = "{COMMIT}"\n',
        "not toml [",
    ],
)
def test_declared_program_engine_ref_has_no_default(tmp_path, text):
    with pytest.raises(program_engine.ProgramEngineError):
        program_engine.declared_program_engine_ref(_toolchain(tmp_path, text))


def test_declared_program_engine_ref_refuses_a_symlinked_toolchain(tmp_path):
    real = tmp_path / "real.toml"
    real.write_text(
        f'[workflow_toolchain]\naxiom_artifact_rules_engine_ref = "{COMMIT}"\n'
    )
    (tmp_path / "checkout" / ".axiom").mkdir(parents=True)
    (tmp_path / "checkout" / ".axiom" / "workflow-toolchain.toml").symlink_to(real)
    with pytest.raises(program_engine.ProgramEngineError, match="cannot open"):
        program_engine.declared_program_engine_ref(tmp_path / "checkout")


@pytest.fixture
def provisioned(tmp_path, monkeypatch):
    """A provisioned layout: <opt>/python/runtime-attestation.json and the engine."""
    opt = tmp_path / "opt"
    runtime = opt / "python"
    runtime.mkdir(parents=True)
    binary = _bound_engine(tmp_path / "engine")
    member = install(runtime, binary, COMMIT)
    attestation = provisioner._publish_runtime_attestation(
        runtime, OFFICIAL, "a" * 40, "9.9.9", "b" * 64, program_rules_engine=member
    )
    # The real reader reads the real file: <sys.base_prefix>/runtime-attestation.json.
    monkeypatch.setattr(sys, "base_prefix", str(runtime))
    monkeypatch.setenv(cli._TRUSTED_RUNTIME_ENV, "1")
    return opt, attestation, member


def _rewrite(attestation: Path, change) -> None:
    payload = json.loads(attestation.read_text())
    change(payload)
    attestation.chmod(0o644)
    attestation.write_text(json.dumps(payload))


def test_reader_returns_the_attested_engine(provisioned):
    opt, _attestation, member = provisioned
    path = program_engine.trusted_program_rules_engine(COMMIT)
    assert path == opt / "python" / "program-rules-engine" / "axiom-rules-engine"
    assert str(path) == member["path"]


def test_reader_requires_the_trusted_runtime(provisioned, monkeypatch):
    unset_variable(monkeypatch, cli._TRUSTED_RUNTIME_ENV)
    with pytest.raises(program_engine.ProgramEngineError, match="trusted runtime"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_another_commit(provisioned):
    with pytest.raises(program_engine.ProgramEngineError, match="not the RuleSpec pin"):
        program_engine.trusted_program_rules_engine("8" * 40)


def test_reader_refuses_a_malformed_expected_commit(provisioned):
    with pytest.raises(program_engine.ProgramEngineError, match="full SHA"):
        program_engine.trusted_program_rules_engine("main")


def test_reader_refuses_an_attestation_without_the_member(provisioned):
    _opt, attestation, _member = provisioned
    _rewrite(attestation, lambda payload: payload.pop("program_rules_engine"))
    with pytest.raises(program_engine.ProgramEngineError, match="records no program"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_an_extra_member_key(provisioned):
    _opt, attestation, _member = provisioned
    _rewrite(attestation, lambda p: p["program_rules_engine"].update(extra=1))
    with pytest.raises(program_engine.ProgramEngineError, match="records no program"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_a_path_outside_the_fixed_install(provisioned, tmp_path):
    _opt, attestation, _member = provisioned
    elsewhere = _bound_engine(tmp_path / "elsewhere")
    _rewrite(
        attestation,
        lambda p: p["program_rules_engine"].update(path=str(elsewhere)),
    )
    with pytest.raises(program_engine.ProgramEngineError, match="fixed install path"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_a_malformed_digest(provisioned):
    _opt, attestation, _member = provisioned
    _rewrite(attestation, lambda p: p["program_rules_engine"].update(sha256="x"))
    with pytest.raises(program_engine.ProgramEngineError, match="malformed"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_changed_engine_bytes(provisioned):
    opt, _attestation, _member = provisioned
    installed = opt / "python" / "program-rules-engine" / "axiom-rules-engine"
    installed.chmod(0o755)
    installed.write_bytes(b"\x7fELF replaced")
    installed.chmod(0o555)
    with pytest.raises(program_engine.ProgramEngineError, match="attested digest"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_a_group_writable_engine(provisioned):
    opt, _attestation, _member = provisioned
    (opt / "python" / "program-rules-engine" / "axiom-rules-engine").chmod(0o575)
    with pytest.raises(program_engine.ProgramEngineError, match="writable"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_a_symlinked_engine(provisioned, tmp_path):
    opt, _attestation, _member = provisioned
    installed = opt / "python" / "program-rules-engine" / "axiom-rules-engine"
    target = tmp_path / "copy"
    target.write_bytes(installed.read_bytes())
    installed.unlink()
    installed.symlink_to(target)
    with pytest.raises(program_engine.ProgramEngineError, match="symlink"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_only_the_replacement_writer_imports_the_reader():
    import re

    src = Path(program_engine.__file__).resolve().parent
    pattern = re.compile(
        r"(from \. import program_engine|import program_engine|from \.program_engine)"
    )
    importers = [
        path.relative_to(src).as_posix()
        for path in src.rglob("*.py")
        if path.name != "program_engine.py" and pattern.search(path.read_text())
    ]
    assert importers == ["cli.py"]
    text = (src / "cli.py").read_text()
    start = text.index("def _reviewed_replacement_universe_tools(")
    end = text.index("\ndef ", start + 1)
    assert text.count("program_engine as _program_engine") == 1
    assert "program_engine as _program_engine" in text[start:end]


# --- The single bounded attestation reader ----------------------------------------


def test_reader_reads_the_attestation_through_one_descriptor(provisioned, monkeypatch):
    """One open of the attestation, by the shared reader; nothing reopens it."""
    from axiom_encode import runtime_attestation

    opened: list[str] = []
    real_open = os.open

    def spy(path, flags, *args, **kwargs):
        if str(path).endswith("runtime-attestation.json"):
            opened.append(str(path))
            assert flags & os.O_NOFOLLOW and flags & os.O_NONBLOCK
        return real_open(path, flags, *args, **kwargs)

    reads: list[object] = []
    real_reader = runtime_attestation.load_trusted_runtime_attestation_document

    def counted(*args, **kwargs):
        reads.append(args or kwargs)
        return real_reader(*args, **kwargs)

    monkeypatch.setattr(os, "open", spy)
    monkeypatch.setattr(
        runtime_attestation, "load_trusted_runtime_attestation_document", counted
    )
    monkeypatch.setattr(
        Path,
        "read_text",
        lambda self, *a, **k: pytest.fail(f"reopened by path: {self}"),
    )
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self, *a, **k: pytest.fail(f"reopened by path: {self}"),
    )
    program_engine.trusted_program_rules_engine(COMMIT)
    assert len(opened) == 1
    assert len(reads) == 1


def test_reader_refuses_an_oversized_attestation(provisioned):
    _opt, attestation, _member = provisioned
    _rewrite(
        attestation,
        lambda payload: payload.update(padding="x" * (1024 * 1024)),
    )
    with pytest.raises(program_engine.ProgramEngineError, match="maximum size"):
        program_engine.trusted_program_rules_engine(COMMIT)


@pytest.mark.parametrize(
    "document,match",
    [
        ("[]", "not a JSON object"),
        ('"x"', "not a JSON object"),
        ("{", "not valid JSON"),
        ('{"schema": "other"}', "schema"),
        (b"\xff\xfe", "unreadable"),
    ],
)
def test_reader_refuses_an_attestation_of_the_wrong_shape(provisioned, document, match):
    _opt, attestation, _member = provisioned
    attestation.chmod(0o644)
    if isinstance(document, bytes):
        attestation.write_bytes(document)
    else:
        attestation.write_text(document)
    with pytest.raises(program_engine.ProgramEngineError, match=match):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_an_attestation_without_a_valid_identity(provisioned):
    _opt, attestation, _member = provisioned
    _rewrite(attestation, lambda payload: payload["axiom_encode"].pop("commit"))
    with pytest.raises(program_engine.ProgramEngineError, match="40-hex"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_a_missing_attestation(provisioned):
    _opt, attestation, _member = provisioned
    attestation.unlink()
    with pytest.raises(program_engine.ProgramEngineError, match="unreadable"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_a_symlinked_attestation(provisioned, tmp_path):
    _opt, attestation, _member = provisioned
    target = tmp_path / "elsewhere.json"
    target.write_bytes(attestation.read_bytes())
    attestation.unlink()
    attestation.symlink_to(target)
    with pytest.raises(program_engine.ProgramEngineError, match="unreadable"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_a_fifo_attestation_without_blocking(provisioned):
    _opt, attestation, _member = provisioned
    attestation.unlink()
    os.mkfifo(attestation)
    outcome = _bounded(lambda: program_engine.trusted_program_rules_engine(COMMIT))
    assert isinstance(outcome, program_engine.ProgramEngineError)
    assert "not a regular file" in str(outcome)


def test_no_package_consumer_reopens_the_attestation_by_path():
    """Every package consumer reads the attestation through the bounded reader.

    ``runtime_attestation`` is the only package module that opens the file;
    the consumers that need a sibling member take the parsed document from the
    same read instead of opening ``runtime["path"]`` again. This scans the
    package only: the readers outside it (``scripts/`` and workflow ``cp``
    steps) are listed in ``docs/trusted-signing-supervisor.md``.
    """
    src = Path(program_engine.__file__).resolve().parent
    cli_text = (src / "cli.py").read_text()
    assert 'Path(runtime["path"]).read_text' not in cli_text
    assert 'Path(attestation["path"]).read_text' not in cli_text
    assert "_load_trusted_runtime_attestation_document()" in cli_text
    engine_text = (src / "program_engine.py").read_text()
    assert "load_trusted_runtime_attestation_document()" in engine_text
    assert "json.loads" not in engine_text
    openers = sorted(
        path.relative_to(src).as_posix()
        for path in src.rglob("*.py")
        if '"runtime-attestation.json"' in path.read_text()
    )
    # ``reviewed_replacement_universe`` names the same file name for another
    # file: the composer's own attestation (schema
    # ``axiom-encode/trusted-axiom-compose/v1``) beside the composer launcher,
    # not this interpreter's runtime attestation.
    assert openers == ["reviewed_replacement_universe.py", "runtime_attestation.py"]
    universe_text = (src / "reviewed_replacement_universe.py").read_text()
    assert universe_text.count('"runtime-attestation.json"') == 1
    assert 'COMPOSER_ATTESTATION: Final = "runtime-attestation.json"' in universe_text
    assert "launcher.parent / COMPOSER_ATTESTATION" in universe_text


# --- Workflow wiring --------------------------------------------------------------

GATE = "${{ steps.program_engine_request.outputs.enabled == 'true' }}"
PARSE = "Parse RuleSpec-pinned program engine reference"
FETCH = "Fetch RuleSpec-pinned program engine"
CHECKOUT = "Checkout RuleSpec-pinned program engine"
# The signing App's token for FETCH (tests/test_signing_app_token.py): gated by
# the App switch and the same parse output.
FETCH_TOKEN = "Create App token for fetch RuleSpec-pinned program engine"
BIND = "Build and bind the program engine to its RuleSpec pin"
PROVISION = "Provision protected signing supervisor"
VERIFY = "Verify the attested program engine"


def _encode_job() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["encode"]


def _steps() -> dict:
    return {step.get("name"): step for step in _encode_job()["steps"]}


@hides_environment
def _run_step(
    script: str,
    tmp_path: Path,
    env: Mapping[str, str],
    stubs: dict[str, str] | None = None,
):
    """Run one step's script under bash -e, as Actions does, with stub tools."""
    import subprocess

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    python = bin_dir / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    for name, body in (stubs or {}).items():
        stub = bin_dir / name
        stub.write_text("#!/bin/bash\n" + body)
        stub.chmod(0o755)
    output = tmp_path / "github_output"
    output.write_text("")
    result = subprocess.run(
        ["bash", "-e", "-c", script],
        cwd=tmp_path,
        env=Names(
            {
                "PATH": f"{bin_dir}:/usr/bin:/bin",
                "GITHUB_OUTPUT": str(output),
                "HOME": str(tmp_path),
                **env,
            }
        ),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    outputs = dict(
        line.split("=", 1) for line in output.read_text().splitlines() if "=" in line
    )
    return result, outputs


def _parse(tmp_path: Path, switch: str, toolchain: str | None):
    checkout = tmp_path / "rulespec-us"
    checkout.mkdir()
    if toolchain is not None:
        _toolchain(checkout, toolchain)
    return _run_step(
        _steps()[PARSE]["run"],
        tmp_path,
        {
            "AXIOM_PROGRAM_ENGINE_PROVISIONING": switch,
            "RULESPEC_CHECKOUT": "rulespec-us",
        },
    )


def test_program_engine_provisioning_is_on():
    assert _encode_job()["env"]["AXIOM_PROGRAM_ENGINE_PROVISIONING"] == "on"


def test_the_switch_is_read_once_and_every_step_reads_the_parse_output():
    """Condition 2: one normalized reading; Actions and Bash cannot disagree."""
    steps = _steps()
    assert "if" not in steps[PARSE]
    for name, step in steps.items():
        if name == PARSE:
            continue
        assert "AXIOM_PROGRAM_ENGINE_PROVISIONING" not in json.dumps(step), name
    for name in (FETCH, CHECKOUT, BIND, VERIFY):
        assert steps[name]["if"] == GATE, name
    provision = steps[PROVISION]
    assert provision["env"]["PROGRAM_ENGINE_ENABLED"] == (
        "${{ steps.program_engine_request.outputs.enabled }}"
    )
    assert "if" not in provision
    assert steps[FETCH_TOKEN]["if"] == (
        "${{ vars.AXIOM_SIGNING_APP_CLIENT_ID != '' && "
        "(steps.program_engine_request.outputs.enabled == 'true') }}"
    )
    gated = {PARSE, FETCH_TOKEN, FETCH, CHECKOUT, BIND, PROVISION, VERIFY}
    for name, step in steps.items():
        if name in gated:
            continue
        text = json.dumps(step)
        assert "program-rules-engine" not in text, name
        assert "program_engine" not in text, name


def test_the_provisioner_gets_the_program_engine_only_when_enabled():
    script = _steps()[PROVISION]["run"]
    check = (
        'test "$PROGRAM_ENGINE_ENABLED" = "true" || '
        'test "$PROGRAM_ENGINE_ENABLED" = "false"'
    )
    guard = 'if [ "$PROGRAM_ENGINE_ENABLED" = "true" ]; then'
    assert check in script
    assert script.index(check) < script.index("program_engine_args=()")
    assert guard in script
    assert script.index("--program-rules-engine-binary") > script.index(guard)
    words = script.split()
    assert words.count('"${program_engine_args[@]}"') == 1
    position = words.index('"${program_engine_args[@]}"')
    assert words[position + 1 : position + 3] == ["\\", '"${reviewed_pr_args[@]}"']


def _program_engine_block_start(lines: list[str]) -> int:
    """The switch-value check that opens the program-engine block.

    An earlier line may name the switch too (the reviewed replacement
    selector requires it on), so the block starts at its own check.
    """
    check = 'test "$PROGRAM_ENGINE_ENABLED" = "true" || test'
    starts = [i for i, line in enumerate(lines) if line.strip().startswith(check)]
    assert len(starts) == 1, starts
    return starts[0]


@pytest.mark.parametrize("value", ["", "on", "ON", "True", "yes", "1"])
def test_the_provision_step_refuses_an_enabled_value_that_is_not_exact(tmp_path, value):
    script = _steps()[PROVISION]["run"]
    lines = script.splitlines()
    start = _program_engine_block_start(lines)
    end = next(i for i, line in enumerate(lines) if line.strip() == "fi" and i > start)
    fragment = "\n".join(lines[start : end + 1]) + (
        '\nprintf "%s\\n" "${#program_engine_args[@]}"\n'
    )
    result, _ = _run_step(
        fragment,
        tmp_path,
        {"PROGRAM_ENGINE_ENABLED": value, "PROGRAM_ENGINE_REF": COMMIT},
    )
    assert result.returncode != 0


@pytest.mark.parametrize("value,count", [("false", "0"), ("true", "4")])
def test_the_provision_array_is_empty_unless_enabled(tmp_path, value, count):
    script = _steps()[PROVISION]["run"]
    lines = script.splitlines()
    start = _program_engine_block_start(lines)
    end = next(i for i, line in enumerate(lines) if line.strip() == "fi" and i > start)
    fragment = "\n".join(lines[start : end + 1]) + (
        '\nprintf "%s\\n" "${#program_engine_args[@]}"\n'
    )
    result, _ = _run_step(
        fragment,
        tmp_path,
        {
            "PROGRAM_ENGINE_ENABLED": value,
            "PROGRAM_ENGINE_REF": COMMIT,
            "GITHUB_WORKSPACE": str(tmp_path),
        },
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == count


# Condition 2: a lane that does not declare the pin runs as before.


@pytest.mark.parametrize(
    "toolchain",
    [
        None,
        "",
        "[workflow_toolchain]\n",
        f'[workflow_toolchain]\naxiom_rules_engine_ref = "{COMMIT}"\n',
        f'[other]\naxiom_artifact_rules_engine_ref = "{COMMIT}"\n',
    ],
)
def test_a_lane_without_the_pin_is_not_enabled(tmp_path, toolchain):
    result, outputs = _parse(tmp_path, "on", toolchain)
    assert result.returncode == 0, result.stderr
    assert outputs == {"enabled": "false", "ref": ""}


def test_a_lane_without_the_axiom_directory_is_not_enabled(tmp_path):
    result, outputs = _run_step(
        _steps()[PARSE]["run"],
        tmp_path,
        {"AXIOM_PROGRAM_ENGINE_PROVISIONING": "on", "RULESPEC_CHECKOUT": "absent"},
    )
    assert result.returncode == 0, result.stderr
    assert outputs == {"enabled": "false", "ref": ""}


def test_a_lane_without_the_pin_accepts_what_the_compose_step_accepts(tmp_path):
    """A symlinked toolchain without the pin: the compose step reads it, so must this."""
    checkout = tmp_path / "rulespec-us"
    (checkout / ".axiom").mkdir(parents=True)
    real = tmp_path / "real.toml"
    real.write_text(f'[workflow_toolchain]\naxiom_rules_engine_ref = "{COMMIT}"\n')
    (checkout / ".axiom" / "workflow-toolchain.toml").symlink_to(real)
    result, outputs = _run_step(
        _steps()[PARSE]["run"],
        tmp_path,
        {"AXIOM_PROGRAM_ENGINE_PROVISIONING": "on", "RULESPEC_CHECKOUT": "rulespec-us"},
    )
    assert result.returncode == 0, result.stderr
    assert outputs == {"enabled": "false", "ref": ""}


@pytest.mark.parametrize(
    "toolchain",
    [
        f'[workflow_toolchain]\naxiom_artifact_rules_engine_ref = "{COMMIT}"\n',
        "not toml [",
    ],
)
def test_switch_off_enables_no_lane_and_reads_nothing(tmp_path, toolchain):
    result, outputs = _parse(tmp_path, "off", toolchain)
    assert result.returncode == 0, result.stderr
    assert outputs == {"enabled": "false", "ref": ""}


@pytest.mark.parametrize("switch", ["", "ON", "On", "true", "1", "on "])
def test_a_switch_that_is_not_exactly_on_or_off_fails(tmp_path, switch):
    result, outputs = _parse(
        tmp_path,
        switch,
        f'[workflow_toolchain]\naxiom_artifact_rules_engine_ref = "{COMMIT}"\n',
    )
    assert result.returncode != 0
    assert "enabled" not in outputs


def test_a_lane_that_declares_the_pin_is_enabled(tmp_path):
    result, outputs = _parse(
        tmp_path,
        "on",
        f'[workflow_toolchain]\naxiom_rules_engine_ref = "{"1" * 40}"\n'
        f'axiom_artifact_rules_engine_ref = "{COMMIT}"\n',
    )
    assert result.returncode == 0, result.stderr
    assert outputs == {"enabled": "true", "ref": COMMIT}


@pytest.mark.parametrize(
    "value",
    ['"main"', f'"{COMMIT.upper()}"', f'"{COMMIT[:39]}"', '""', "7", "[]"],
)
def test_a_declared_malformed_pin_fails_closed(tmp_path, value):
    result, outputs = _parse(
        tmp_path,
        "on",
        f"[workflow_toolchain]\naxiom_artifact_rules_engine_ref = {value}\n",
    )
    assert result.returncode != 0
    assert "enabled" not in outputs


def test_a_declared_pin_in_a_symlinked_toolchain_fails_closed(tmp_path):
    checkout = tmp_path / "rulespec-us"
    (checkout / ".axiom").mkdir(parents=True)
    real = tmp_path / "real.toml"
    real.write_text(
        f'[workflow_toolchain]\naxiom_artifact_rules_engine_ref = "{COMMIT}"\n'
    )
    (checkout / ".axiom" / "workflow-toolchain.toml").symlink_to(real)
    result, outputs = _run_step(
        _steps()[PARSE]["run"],
        tmp_path,
        {"AXIOM_PROGRAM_ENGINE_PROVISIONING": "on", "RULESPEC_CHECKOUT": "rulespec-us"},
    )
    assert result.returncode != 0
    assert "enabled" not in outputs


# Condition 1: the ancestor check runs before the detached checkout.

_GIT_STUB = """\
echo "git $*" >> "$CALLS"
case "$*" in
  *"remote get-url origin"*)
    echo "https://github.com/TheAxiomFoundation/axiom-rules-engine.git"
    exit "${ORIGIN_STATUS:-0}" ;;
  *"fetch --no-tags origin"*) exit "${FETCH_STATUS:-0}" ;;
  *"merge-base --is-ancestor"*"refs/remotes/origin/main"*)
    exit "${MAIN_ANCESTOR:-1}" ;;
  *"merge-base --is-ancestor"*"refs/remotes/origin/release/v0.1"*)
    exit "${RELEASE_ANCESTOR:-1}" ;;
  *"rev-parse HEAD"*) echo "$PROGRAM_ENGINE_REF"; exit "${HEAD_STATUS:-0}" ;;
  *"status --porcelain"*) exit "${PORCELAIN_STATUS:-0}" ;;
esac
exit 0
"""
_GH_STUB = 'echo "gh $*" >> "$CALLS"\nexit 0\n'


def _checkout(tmp_path: Path, **ancestors: str):
    """Run the fetch step, then (as Actions does) the checkout step if it passed."""
    calls = tmp_path / "calls"
    calls.write_text("")
    steps = _steps()
    env = {"PROGRAM_ENGINE_REF": COMMIT, "CALLS": str(calls), **ancestors}
    stubs = {"git": _GIT_STUB, "gh": _GH_STUB}
    result, outputs = _run_step(steps[FETCH]["run"], tmp_path, env, stubs=stubs)
    if result.returncode == 0:
        result, outputs = _run_step(steps[CHECKOUT]["run"], tmp_path, env, stubs=stubs)
    return result, outputs, calls.read_text().splitlines()


@pytest.mark.parametrize("failing", ["ORIGIN_STATUS", "FETCH_STATUS"])
def test_a_failing_fetch_never_reaches_the_checkout_step(tmp_path, failing):
    result, outputs, calls = _checkout(tmp_path, MAIN_ANCESTOR="0", **{failing: "128"})
    assert result.returncode != 0
    assert "ref" not in outputs
    assert not any("merge-base" in call for call in calls)
    assert not any("checkout --detach" in call for call in calls)


def test_only_the_fetch_step_holds_the_repository_token():
    """The checkout step reads git exit statuses, so it must run without it."""
    steps = _steps()
    names = [step.get("name") for step in _encode_job()["steps"]]
    assert names.index(CHECKOUT) == names.index(FETCH) + 1
    assert "AXIOM_REPO_TOKEN" in steps[FETCH]["env"]["GH_TOKEN"]
    assert "GH_TOKEN" not in steps[CHECKOUT]["env"]
    assert "secrets." not in json.dumps(steps[CHECKOUT])
    fetch = steps[FETCH]["run"]
    checkout = steps[CHECKOUT]["run"]
    commands = "\n".join(
        line for line in checkout.splitlines() if not line.strip().startswith("#")
    )
    for network in ("gh ", " fetch", "clone"):
        assert network not in commands, network
    assert "merge-base" not in fetch and "checkout --detach" not in fetch


def test_a_pin_on_neither_branch_is_never_checked_out(tmp_path):
    result, outputs, calls = _checkout(tmp_path)
    assert result.returncode != 0
    assert not any("checkout" in call and "clone" not in call for call in calls)
    assert not any("rev-parse HEAD" in call for call in calls)
    assert "ref" not in outputs
    assert any("merge-base --is-ancestor" in call for call in calls)


@pytest.mark.parametrize(
    "ancestors",
    [{"MAIN_ANCESTOR": "0"}, {"RELEASE_ANCESTOR": "0"}],
)
def test_the_ancestor_check_precedes_the_detached_checkout(tmp_path, ancestors):
    result, outputs, calls = _checkout(tmp_path, **ancestors)
    assert result.returncode == 0, result.stderr
    assert outputs == {"ref": COMMIT}
    order = [
        next(i for i, call in enumerate(calls) if needle in call)
        for needle in (
            "gh repo clone",
            "remote get-url origin",
            "fetch --no-tags origin",
            "merge-base --is-ancestor",
            f"checkout --detach {COMMIT}",
            "rev-parse HEAD",
        )
    ]
    assert order == sorted(order)
    detach = order[4]
    passed = [i for i, call in enumerate(calls) if "merge-base --is-ancestor" in call]
    assert max(passed) < detach
    assert "--no-checkout" in calls[0]


@pytest.mark.parametrize(
    "ancestors",
    [
        # A git error on main fails even when release/v0.1 holds the pin.
        {"MAIN_ANCESTOR": "128", "RELEASE_ANCESTOR": "0"},
        {"MAIN_ANCESTOR": "128"},
        {"MAIN_ANCESTOR": "1", "RELEASE_ANCESTOR": "128"},
        {"MAIN_ANCESTOR": "2", "RELEASE_ANCESTOR": "0"},
        {"MAIN_ANCESTOR": "1", "RELEASE_ANCESTOR": "129"},
    ],
)
def test_a_git_error_in_the_ancestor_check_fails_closed(tmp_path, ancestors):
    """Only status 1 means "not an ancestor"; any other failure stops the step."""
    result, outputs, calls = _checkout(tmp_path, **ancestors)
    assert result.returncode != 0
    assert "ref" not in outputs
    assert not any("checkout --detach" in call for call in calls)
    assert not any("rev-parse HEAD" in call for call in calls)
    assert "failed for refs/remotes/origin/" in result.stderr


@pytest.mark.parametrize("failing", ["HEAD_STATUS", "PORCELAIN_STATUS"])
def test_a_git_error_after_the_checkout_fails_closed(tmp_path, failing):
    """A failing `rev-parse` or `status` is not read as a match or a clean tree."""
    result, outputs, _calls = _checkout(tmp_path, MAIN_ANCESTOR="0", **{failing: "128"})
    assert result.returncode != 0
    assert "ref" not in outputs


def test_program_engine_checkout_is_pinned_and_branch_bounded():
    fetch = _steps()[FETCH]["run"]
    assert fetch.lstrip().startswith("set -euo pipefail")
    assert "-- --no-checkout" in fetch
    assert '"+refs/heads/main:refs/remotes/origin/main"' in fetch
    assert '"+refs/heads/release/v0.1:refs/remotes/origin/release/v0.1"' in fetch
    assert fetch.index("remote get-url origin") < fetch.index("fetch --no-tags")
    assert 'test "$(' not in fetch
    assert (
        'origin_url="$(git -C axiom-program-rules-engine remote get-url origin)"'
        in fetch
    )
    script = _steps()[CHECKOUT]["run"]
    assert (
        script.count("git -C axiom-program-rules-engine merge-base --is-ancestor") == 1
    )
    assert "if pin_on_branch refs/remotes/origin/main; then" in script
    assert "elif pin_on_branch refs/remotes/origin/release/v0.1; then" in script
    # Status 1 alone means "not an ancestor"; every other status exits.
    lines = [line.strip() for line in script.splitlines()]
    assert "0) return 0 ;;" in lines
    assert "1) return 1 ;;" in lines
    assert "*)" in lines
    assert script.lstrip().startswith("set -euo pipefail")
    assert script.count("checkout --detach") == 1
    assert script.rindex("merge-base --is-ancestor") < script.index("checkout --detach")
    # No git call sits inside `test "$(...)"`, where its status is lost.
    assert 'test "$(' not in script
    assert 'head="$(git -C axiom-program-rules-engine rev-parse HEAD)"' in script
    assert 'test "$head" = "$PROGRAM_ENGINE_REF"' in script
    parse = _steps()[PARSE]["run"]
    assert "axiom_artifact_rules_engine_ref" in parse
    bind = _steps()[BIND]["run"]
    assert "engine-bind" in bind and '--pin "$PROGRAM_ENGINE_REF"' in bind


def test_bind_runs_after_the_encoder_is_installed_and_before_provisioning():
    names = [step.get("name") for step in _encode_job()["steps"]]
    bind = names.index(BIND)
    assert names.index("Install encoder") < bind
    assert bind < names.index(PROVISION)
    assert names.index(CHECKOUT) < bind
    assert names.index(PARSE) < names.index(FETCH) < names.index(CHECKOUT)
    assert names.index("Parse RuleSpec-pinned axiom-compose reference") < names.index(
        PARSE
    )


def test_the_first_activation_is_checked_by_the_runtime_reader():
    names = [step.get("name") for step in _encode_job()["steps"]]
    assert names.index(VERIFY) == names.index(PROVISION) + 1
    script = _steps()[VERIFY]["run"]
    assert script.lstrip().startswith("set -euo pipefail")
    assert "AXIOM_ENCODE_TRUSTED_RUNTIME=1" in script
    assert "/opt/axiom-verification/python/bin/python -I" in script
    assert "trusted_program_rules_engine" in script
    assert '"$PROGRAM_ENGINE_REF"' in script


def test_provisioning_leaves_the_existing_engine_steps_unchanged():
    steps = _steps()
    assert steps["Checkout axiom-rules-engine"]["with"]["ref"] == (
        "${{ inputs.rules_engine_ref }}"
    )
    assert "program" not in steps["Build Axiom rules engine"]["run"]
    assert os.path.basename(str(WORKFLOW)) == "targeted-signed-reencode.yml"


@pytest.mark.parametrize("payload", ["[]", '"x"', "null", "7"])
def test_install_refuses_a_receipt_that_is_not_an_object(tmp_path, payload):
    binary = _bound_engine(tmp_path / "engine")
    (tmp_path / "engine" / "axiom-rules-engine.provenance.json").write_text(payload)
    with pytest.raises(SystemExit, match="does not bind"):
        install(tmp_path, binary, COMMIT)


def test_install_refuses_when_the_installed_copy_reads_back_differently(
    tmp_path, monkeypatch
):
    binary = _bound_engine(tmp_path / "engine")
    destination = tmp_path / "opt"
    destination.mkdir()
    real = provisioner._read_regular_file

    def read(path, *, max_bytes, label):
        raw = real(path, max_bytes=max_bytes, label=label)
        return raw + b"!" if label == "installed program engine" else raw

    monkeypatch.setattr(provisioner, "_read_regular_file", read)
    with pytest.raises(SystemExit, match="installed program engine differs"):
        install(destination, binary, COMMIT)


# --- Review round 1 of #2423 ------------------------------------------------------


def _bounded(call, seconds: float = 10.0) -> BaseException | object:
    """Run ``call`` in a daemon thread; a call that blocks fails the test."""
    import threading

    result: list = []

    def run():
        try:
            result.append(call())
        except BaseException as exc:  # noqa: BLE001 - the outcome is the result
            result.append(exc)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    thread.join(seconds)
    if thread.is_alive():
        pytest.fail("the call blocked on a FIFO")
    return result[0]


@pytest.mark.parametrize("which", ["binary", "receipt"])
def test_install_refuses_a_fifo_without_blocking(tmp_path, which):
    binary = _bound_engine(tmp_path / "engine")
    target = (
        binary
        if which == "binary"
        else binary.with_name(binary.name + ".provenance.json")
    )
    target.unlink()
    os.mkfifo(target)
    outcome = _bounded(lambda: install(tmp_path, binary, COMMIT))
    assert isinstance(outcome, SystemExit) and "not a regular file" in str(outcome)


def test_reader_refuses_a_fifo_toolchain_without_blocking(tmp_path):
    (tmp_path / ".axiom").mkdir()
    os.mkfifo(tmp_path / ".axiom" / "workflow-toolchain.toml")
    outcome = _bounded(lambda: program_engine.declared_program_engine_ref(tmp_path))
    assert isinstance(outcome, program_engine.ProgramEngineError)
    assert "not a regular file" in str(outcome)


def test_a_failed_install_leaves_no_engine_directory(tmp_path, monkeypatch):
    binary = _bound_engine(tmp_path / "engine")
    raw, digest = provisioner._verify_program_rules_engine(binary, COMMIT)
    runtime = tmp_path / "python"
    runtime.mkdir()
    with pytest.raises(SystemExit, match="differs"):
        provisioner._install_program_rules_engine(runtime, raw, "0" * 64, COMMIT)
    assert not (runtime / "program-rules-engine").exists()


def test_invalid_engine_arguments_refuse_before_anything_is_staged(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(provisioner, "_signing_trust_roots_payload", lambda *args: {})
    monkeypatch.setattr(provisioner, "_resolve_trusted_git", lambda git: git)
    monkeypatch.setattr(provisioner, "_assert_sane_source_prefix", lambda *a: None)
    monkeypatch.setattr(
        provisioner,
        "_verify_and_export_encoder_snapshot",
        lambda *a, **k: pytest.fail("staged before verifying the engine"),
    )
    binary = _bound_engine(tmp_path / "engine")
    destination = tmp_path / "destination"
    for commit in ("bad", "8" * 40):
        with pytest.raises(SystemExit, match="commit|does not bind"):
            provisioner.provision(
                destination,
                tmp_path / "supervisor",
                tmp_path / "site",
                "apply",
                "eval",
                "corpus",
                Path("/usr/bin/git"),
                encoder_origin_repository=OFFICIAL,
                encoder_commit="c" * 40,
                encoder_git_root=tmp_path,
                program_rules_engine_binary=binary,
                program_rules_engine_commit=commit,
            )
        assert not destination.exists()


def test_reader_refuses_a_symlinked_engine_directory(provisioned, tmp_path):
    opt, _attestation, _member = provisioned
    directory = opt / "python" / "program-rules-engine"
    moved = tmp_path / "elsewhere"
    directory.rename(moved)
    directory.symlink_to(moved)
    with pytest.raises(program_engine.ProgramEngineError, match="symlink"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_an_engine_of_another_owner(provisioned, monkeypatch):
    opt, _attestation, _member = provisioned
    engine = opt / "python" / "program-rules-engine" / "axiom-rules-engine"
    real = os.lstat

    def lstat(path, *args, **kwargs):
        status = real(path, *args, **kwargs)
        if Path(path) == engine:
            values = list(status)
            values[stat.ST_UID] = status.st_uid + 1
            return os.stat_result(values)
        return status

    monkeypatch.setattr(program_engine.os, "lstat", lstat)
    with pytest.raises(program_engine.ProgramEngineError, match="not owned"):
        program_engine.trusted_program_rules_engine(COMMIT)


@pytest.mark.parametrize("mode", [0o4555, 0o2555, 0o1555])
def test_reader_refuses_setid_and_sticky_bits(provisioned, mode):
    opt, _attestation, _member = provisioned
    engine = opt / "python" / "program-rules-engine" / "axiom-rules-engine"
    try:
        engine.chmod(mode)
    except PermissionError:
        pytest.skip("the file system does not allow this mode")
    if not os.stat(engine).st_mode & (stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX):
        pytest.skip("the file system dropped the bit")
    with pytest.raises(program_engine.ProgramEngineError, match="setuid"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_reader_refuses_a_group_writable_engine_directory(provisioned):
    opt, _attestation, _member = provisioned
    (opt / "python" / "program-rules-engine").chmod(0o775)
    with pytest.raises(program_engine.ProgramEngineError, match="writable"):
        program_engine.trusted_program_rules_engine(COMMIT)


def test_the_engine_is_installed_inside_the_supervised_runtime_tree(provisioned):
    opt, attestation, member = provisioned
    assert Path(member["path"]).parent.parent == attestation.parent


def test_provision_installs_the_engine_inside_the_runtime_prefix(tmp_path, monkeypatch):
    """provision() hands the runtime prefix, not the destination, to the installer."""
    destination = tmp_path / "destination"
    destination.mkdir()
    staging = tmp_path / "staging"
    (staging / provisioner._REVIEWED_RULESPEC_REFS_EXPORT).mkdir(parents=True)
    package = tmp_path / "package"
    package.mkdir()
    monkeypatch.setattr(provisioner, "_signing_trust_roots_payload", lambda *a: {})
    monkeypatch.setattr(provisioner, "_resolve_trusted_git", lambda git: git)
    monkeypatch.setattr(provisioner, "_assert_sane_source_prefix", lambda *a: None)
    monkeypatch.setattr(
        provisioner,
        "_verify_and_export_encoder_snapshot",
        lambda *a, **k: ("9.9.9", package),
    )
    monkeypatch.setattr(provisioner.tempfile, "mkdtemp", lambda prefix="": str(staging))
    monkeypatch.setattr(
        provisioner,
        "_stage_runtime_tree",
        lambda source, runtime, site: runtime.mkdir(),
    )
    for name in (
        "_purge_interpreter_directory",
        "_assert_self_contained",
        "_install_trusted_git_wrapper",
        "_relocate_elf_rpaths",
    ):
        monkeypatch.setattr(provisioner, name, lambda *a, **k: None)
    monkeypatch.setattr(
        provisioner, "_overlay_encoder_package", lambda runtime, pkg: pkg
    )
    monkeypatch.setattr(
        provisioner, "_deterministic_package_tree_sha256", lambda p: "b" * 64
    )
    seen = []

    def spy(runtime, raw, digest, commit):
        seen.append(runtime)
        raise SystemExit("stop after the engine installation")

    monkeypatch.setattr(provisioner, "_install_program_rules_engine", spy)
    binary = _bound_engine(tmp_path / "engine")
    with pytest.raises(SystemExit, match="stop after the engine installation"):
        provisioner.provision(
            destination,
            tmp_path / "supervisor",
            tmp_path / "site",
            "apply",
            "eval",
            "corpus",
            Path("/usr/bin/git"),
            patchelf="patchelf",
            encoder_origin_repository=OFFICIAL,
            encoder_commit="c" * 40,
            encoder_git_root=tmp_path,
            program_rules_engine_binary=binary,
            program_rules_engine_commit=COMMIT,
        )
    assert seen == [destination / "python"]
