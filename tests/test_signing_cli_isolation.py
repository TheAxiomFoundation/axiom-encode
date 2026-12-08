"""Isolation and fail-closed tests for ``entrypoint``, ``runtime_attestation``, and ``signing_cli``."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from axiom_encode import entrypoint, runtime_attestation, signing_broker, signing_cli
from tests.signing_lane_patch import setattr_cli_and_lane

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"


def _subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC}{os.pathsep}{existing}" if existing else str(SRC)
    return env


def _write_valid_attestation(
    path: Path, *, extra: dict[str, object] | None = None
) -> Path:
    payload: dict[str, object] = {
        "schema": runtime_attestation.RUNTIME_ATTESTATION_SCHEMA,
        "provisioned_at": "2026-12-04T00:00:00Z",
        "axiom_encode": {
            "origin_repository": runtime_attestation.APPLIED_ENCODING_OFFICIAL_REPOSITORY,
            "commit": "a" * 40,
            "version": "0.2.2417",
            "package_tree_sha256": "b" * 64,
        },
    }
    if extra:
        payload.update(extra)
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return path


def test_runtime_attestation_loads_without_importing_cli(tmp_path: Path) -> None:
    att = _write_valid_attestation(
        tmp_path / "runtime-attestation.json", extra={"marker": 7}
    )
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from axiom_encode.runtime_attestation import load_trusted_runtime_attestation_document\n"
        f"summary, doc = load_trusted_runtime_attestation_document(Path({str(att)!r}))\n"
        "assert 'axiom_encode.cli' not in sys.modules\n"
        "assert summary['commit'] == 'a' * 40\n"
        "assert doc['marker'] == 7\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_runtime_attestation_rejects_symlink_and_oversized_file(tmp_path: Path) -> None:
    real = _write_valid_attestation(tmp_path / "real.json")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(RuntimeError, match="unreadable"):
        runtime_attestation.load_trusted_runtime_attestation(path=link)

    huge = tmp_path / "huge.json"
    huge.write_bytes(
        b"{" + b" " * (runtime_attestation._MAX_ATTESTATION_BYTES + 16) + b"}"
    )
    with pytest.raises(RuntimeError, match="exceeds maximum size"):
        runtime_attestation.load_trusted_runtime_attestation(path=huge)


def test_runtime_attestation_rejects_directory_and_fifo(tmp_path: Path) -> None:
    directory = tmp_path / "dir.json"
    directory.mkdir()
    with pytest.raises(RuntimeError, match="unreadable"):
        runtime_attestation.load_trusted_runtime_attestation(path=directory)

    fifo = tmp_path / "fifo.json"
    os.mkfifo(fifo)
    with pytest.raises(RuntimeError, match="not a regular file"):
        runtime_attestation.load_trusted_runtime_attestation(path=fifo)


@pytest.mark.parametrize(
    "argv",
    [
        ["engine-bind", "--help"],
        ["stage-signed-backfill", "--help"],
        ["admission-registry", "--help"],
        ["--", "engine-bind", "--help"],
        ["--", "stage-signed-backfill", "--help"],
        ["--", "admission-registry", "--help"],
    ],
)
def test_entrypoint_dispatches_signing_commands_without_importing_cli(
    argv: list[str],
) -> None:
    script = (
        "import sys\n"
        "from axiom_encode import entrypoint\n"
        f"sys.argv = ['axiom-encode', *{argv!r}]\n"
        "try:\n"
        "    entrypoint.main()\n"
        "except SystemExit as exc:\n"
        "    assert exc.code == 0, f'unexpected exit {exc.code}'\n"
        "assert 'axiom_encode.cli' not in sys.modules, 'axiom_encode.cli was imported'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_entrypoint_executes_engine_bind_and_admission_registry_without_importing_cli(
    tmp_path: Path,
) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    for argv in (
        [
            "engine-bind",
            "--axiom-rules-engine-path",
            str(empty_dir),
            "--pin",
            "a" * 40,
            "--no-build",
        ],
        ["admission-registry", "check", "--repo", str(empty_dir)],
    ):
        script = (
            "import sys\n"
            "from axiom_encode import entrypoint\n"
            f"sys.argv = ['axiom-encode', *{argv!r}]\n"
            "code = None\n"
            "try:\n"
            "    code = entrypoint.main()\n"
            "except SystemExit as exc:\n"
            "    code = exc.code\n"
            "assert code == 1, f'expected exit 1, got {code}'\n"
            "assert 'axiom_encode.cli' not in sys.modules, 'axiom_encode.cli was imported'\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=_subprocess_env(),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_cli_engine_bind_preserves_resolve_pinned_engine_binary_monkeypatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from axiom_encode import cli

    engine_dir = tmp_path / "axiom-rules-engine"
    engine_dir.mkdir()
    fake_bin = engine_dir / "axiom-rules-engine"
    fake_bin.write_bytes(b"")
    called: list[tuple[Path, str, bool]] = []

    def _fake_resolve(root: Path, pin, *, allow_build: bool = True) -> Path:
        called.append((root, pin.sha, allow_build))
        return fake_bin

    setattr_cli_and_lane(monkeypatch, "resolve_pinned_engine_binary", _fake_resolve)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "axiom-encode",
            "engine-bind",
            "--axiom-rules-engine-path",
            str(engine_dir),
            "--pin",
            "a" * 40,
            "--no-build",
        ],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 0
    assert called == [(engine_dir.resolve(), "a" * 40, False)]
    payload = json.loads(capsys.readouterr().out)
    assert payload["binary"] == str(fake_bin)


def test_entrypoint_runs_broker_checks_before_signing_cli_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    monkeypatch.setattr(
        signing_broker,
        "reject_direct_private_signing_environment",
        lambda: events.append("reject"),
    )
    monkeypatch.setattr(
        signing_broker,
        "attach_signing_broker_from_environment",
        lambda: events.append("attach"),
    )
    monkeypatch.setattr(
        signing_cli,
        "dispatch_signing_command",
        lambda argv: (events.append(f"dispatch:{argv[0]}"), (True, 17))[1],
    )
    monkeypatch.setattr(sys, "argv", ["axiom-encode", "engine-bind", "--pin", "a" * 40])

    assert entrypoint.main() == 17
    assert events == ["reject", "attach", "dispatch:engine-bind"]


def test_entrypoint_executes_stage_signed_backfill_and_invokes_stager(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from axiom_encode import prepare_signed_backfill

    repo = tmp_path / "rulespec-us"
    (repo / "us").mkdir(parents=True)
    corpus = tmp_path / "axiom-corpus"
    corpus.mkdir()
    calls: list[tuple[Path, Path]] = []

    def _fake_stage(repo_path: Path, *, corpus_root: Path) -> None:
        calls.append((repo_path, corpus_root))

    monkeypatch.setattr(
        prepare_signed_backfill, "stage_authorized_changes", _fake_stage
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "axiom-encode",
            "stage-signed-backfill",
            "--repo",
            str(repo),
            "--corpus-path",
            str(corpus),
        ],
    )

    assert entrypoint.main() == 0
    assert calls == [(repo.resolve(), corpus)]


def test_entrypoint_executes_stage_signed_backfill_without_importing_cli(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "rulespec-us"
    (repo / "us").mkdir(parents=True)
    corpus = tmp_path / "axiom-corpus"
    corpus.mkdir()
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        "from axiom_encode import entrypoint, prepare_signed_backfill\n"
        "calls = []\n"
        "prepare_signed_backfill.stage_authorized_changes = "
        "lambda r, *, corpus_root: calls.append((r, corpus_root))\n"
        f"sys.argv = ['axiom-encode', 'stage-signed-backfill', '--repo', {str(repo)!r}, '--corpus-path', {str(corpus)!r}]\n"
        "assert entrypoint.main() == 0\n"
        f"assert calls == [(Path({str(repo.resolve())!r}), Path({str(corpus)!r}))]\n"
        "assert 'axiom_encode.cli' not in sys.modules, 'axiom_encode.cli was imported'\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=_subprocess_env(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_entrypoint_signing_cli_set_matches_signing_cli_registry() -> None:
    assert set(signing_cli.SIGNING_CLI_COMMANDS) == {
        "admission-registry",
        "apply-reviewed-repair",
        "bind-source-verification",
        "checks",
        "engine-bind",
        "eval",
        "eval-source",
        "eval-suite",
        "eval-suite-archive",
        "eval-suite-report",
        "eval-suite-revalidate",
        "guard-generated",
        "manifest-census",
        "migrate-retired-source-metadata",
        "migrate-rulespec-paths",
        "migration-cascade-proof-hashes",
        "migration-inventory",
        "normalize-proof-atom-kinds",
        "oracle-coverage",
        "promote-reviewed-candidate",
        "proof-validate",
        "refresh-applied-manifest",
        "retire",
        "review-record",
        "signed-import-inventory",
        "stage-signed-backfill",
        "test",
        "validate",
        "validation-waivers",
        "verifier-identity",
    }
