"""Attestation reads on the reviewed replacement path (#2472).

Two readers, both from one bounded descriptor:

- ``reviewed_replacement_universe.composer_identity`` reads the composer's
  ``runtime-attestation.json`` beside the launcher;
- ``cli._trusted_reviewed_replacement_admission`` takes the run-scoped
  admission from the trusted runtime attestation, through the real loader.

Nothing here stubs a loader: each test writes the file the reader opens.
"""

from __future__ import annotations

import builtins
import json
import os
import threading
from pathlib import Path

import pytest

import axiom_encode.cli as cli
from axiom_encode import reviewed_replacement_universe as universe
from axiom_encode import runtime_attestation
from tests.environment_assertions import unset_variable

COMPOSE_COMMIT = "c" * 40
WORKFLOW_COMMIT = "e" * 40


@pytest.fixture(autouse=True)
def _universe_switch_on(monkeypatch):
    # The identity readers refuse while the switch is off; these tests are
    # about the read, not the switch.
    monkeypatch.setattr(universe, "UNIVERSE_VALIDATION_ENABLED", True)


def _bounded(call, seconds: float = 10.0):
    """Run ``call`` in a thread; fail instead of hanging on a blocking read."""

    outcome: list = []

    def run():
        try:
            outcome.append(call())
        except BaseException as exc:  # noqa: BLE001 - reported to the test
            outcome.append(exc)

    worker = threading.Thread(target=run, daemon=True)
    worker.start()
    worker.join(seconds)
    assert not worker.is_alive(), "the read blocked"
    return outcome[0]


# --- The composer attestation ---------------------------------------------------


def _composer(tmp_path: Path) -> tuple[Path, Path]:
    launcher = tmp_path / "axiom-compose"
    launcher.write_text("#!/bin/sh\n")
    attestation = tmp_path / universe.COMPOSER_ATTESTATION
    attestation.write_text(
        json.dumps(
            {
                "schema": universe.COMPOSER_ATTESTATION_SCHEMA,
                "commit": COMPOSE_COMMIT,
                "package_tree_sha256": "d" * 64,
            }
        )
    )
    return launcher, attestation


def test_composer_attestation_is_opened_once_without_following_a_link(
    tmp_path, monkeypatch
):
    launcher, attestation = _composer(tmp_path)
    opened: list[int] = []
    real_open = os.open

    def recording_open(path, flags, *args, **kwargs):
        if Path(path) == attestation:
            opened.append(flags)
        return real_open(path, flags, *args, **kwargs)

    def no_path_read(self, *args, **kwargs):
        if self == attestation:
            raise AssertionError("the attestation was read by path")
        return real_read_text(self, *args, **kwargs)

    real_read_text = Path.read_text
    monkeypatch.setattr(os, "open", recording_open)
    monkeypatch.setattr(Path, "read_text", no_path_read)
    identity = universe.composer_identity(launcher, COMPOSE_COMMIT)
    assert identity["commit"] == COMPOSE_COMMIT
    assert len(opened) == 1
    assert opened[0] & os.O_NOFOLLOW
    assert opened[0] & os.O_NONBLOCK


def test_composer_attestation_over_the_size_cap_refuses(tmp_path):
    launcher, attestation = _composer(tmp_path)
    attestation.write_text(
        json.dumps(
            {
                "schema": universe.COMPOSER_ATTESTATION_SCHEMA,
                "commit": COMPOSE_COMMIT,
                "package_tree_sha256": "d" * 64,
                "padding": "x" * universe.COMPOSER_ATTESTATION_MAX_BYTES,
            }
        )
    )
    with pytest.raises(universe.UniverseError, match="no runtime attestation"):
        universe.composer_identity(launcher, COMPOSE_COMMIT)


def test_composer_attestation_at_the_size_cap_is_read(tmp_path):
    launcher, attestation = _composer(tmp_path)
    payload = {
        "schema": universe.COMPOSER_ATTESTATION_SCHEMA,
        "commit": COMPOSE_COMMIT,
        "package_tree_sha256": "d" * 64,
        "padding": "",
    }
    room = universe.COMPOSER_ATTESTATION_MAX_BYTES - len(json.dumps(payload))
    payload["padding"] = "x" * room
    attestation.write_text(json.dumps(payload))
    assert attestation.stat().st_size == universe.COMPOSER_ATTESTATION_MAX_BYTES
    assert universe.composer_identity(launcher, COMPOSE_COMMIT)["commit"] == (
        COMPOSE_COMMIT
    )


def test_composer_attestation_fifo_refuses_without_blocking(tmp_path):
    launcher, attestation = _composer(tmp_path)
    attestation.unlink()
    os.mkfifo(attestation)
    outcome = _bounded(lambda: universe.composer_identity(launcher, COMPOSE_COMMIT))
    assert isinstance(outcome, universe.UniverseError)
    assert "no runtime attestation" in str(outcome)


def test_composer_attestation_directory_refuses(tmp_path):
    launcher, attestation = _composer(tmp_path)
    attestation.unlink()
    attestation.mkdir()
    with pytest.raises(universe.UniverseError, match="no runtime attestation"):
        universe.composer_identity(launcher, COMPOSE_COMMIT)


def test_composer_attestation_read_error_is_a_universe_error(tmp_path, monkeypatch):
    launcher, attestation = _composer(tmp_path)
    real_open = os.open

    def failing_open(path, flags, *args, **kwargs):
        if Path(path) == attestation:
            raise PermissionError(13, "denied")
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", failing_open)
    with pytest.raises(universe.UniverseError, match="no runtime attestation"):
        universe.composer_identity(launcher, COMPOSE_COMMIT)


def test_composer_attestation_that_is_not_utf8_refuses(tmp_path):
    launcher, attestation = _composer(tmp_path)
    attestation.write_bytes(b"\xff\xfe{}")
    with pytest.raises(universe.UniverseError, match="no runtime attestation"):
        universe.composer_identity(launcher, COMPOSE_COMMIT)


# --- The run-scoped admission, through the real loader ----------------------------

ADMISSION = {
    "workflow_commit": WORKFLOW_COMMIT,
    "selector": {"country": "us", "pr": 42, "run_id": "12345"},
    "record": {"schema": "record"},
    "generator": {"backend": "codex"},
    "behavior_change_record": None,
}


def _runtime_document(**members) -> dict:
    document = {
        "schema": runtime_attestation.RUNTIME_ATTESTATION_SCHEMA,
        "provisioned_at": "2026-12-11T00:00:00Z",
        "axiom_encode": {
            "origin_repository": runtime_attestation.APPLIED_ENCODING_OFFICIAL_REPOSITORY,
            "commit": WORKFLOW_COMMIT,
            "version": "0.2.0",
            "package_tree_sha256": "a" * 64,
        },
        "reviewed_replacement_admission": dict(ADMISSION),
    }
    document.update(members)
    return document


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    path = tmp_path / "runtime-attestation.json"
    path.write_text(json.dumps(_runtime_document()))
    monkeypatch.setattr(cli, "_runtime_attestation_path", lambda: path)
    monkeypatch.setenv(cli._TRUSTED_RUNTIME_ENV, "1")
    return path


def test_admission_comes_from_the_real_loader(runtime):
    assert cli._trusted_reviewed_replacement_admission() == ADMISSION


@pytest.mark.parametrize("value", [None, "", "0", "true", "1 "])
def test_admission_needs_the_trusted_runtime_marker(runtime, monkeypatch, value):
    if value is None:
        unset_variable(monkeypatch, cli._TRUSTED_RUNTIME_ENV)
    else:
        monkeypatch.setenv(cli._TRUSTED_RUNTIME_ENV, value)
    with pytest.raises(ValueError, match="run-scoped trusted admission"):
        cli._trusted_reviewed_replacement_admission()


def test_admission_is_read_from_one_descriptor_only(runtime, monkeypatch):
    """A second read by path (``open``, ``read_text``, ``read_bytes``) fails."""

    opened: list[str] = []
    real_os_open = os.open
    real_open = builtins.open
    real_read_text = Path.read_text
    real_read_bytes = Path.read_bytes

    def recording_os_open(path, flags, *args, **kwargs):
        if not isinstance(path, int) and Path(path) == runtime:
            opened.append("os.open")
        return real_os_open(path, flags, *args, **kwargs)

    def guarded_open(file, *args, **kwargs):
        if isinstance(file, (str, os.PathLike)) and Path(file) == runtime:
            raise AssertionError("the attestation was reopened by path")
        return real_open(file, *args, **kwargs)

    def guarded_read_text(self, *args, **kwargs):
        if self == runtime:
            raise AssertionError("the attestation was reopened by path")
        return real_read_text(self, *args, **kwargs)

    def guarded_read_bytes(self, *args, **kwargs):
        if self == runtime:
            raise AssertionError("the attestation was reopened by path")
        return real_read_bytes(self, *args, **kwargs)

    monkeypatch.setattr(os, "open", recording_os_open)
    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "read_text", guarded_read_text)
    monkeypatch.setattr(Path, "read_bytes", guarded_read_bytes)
    assert cli._trusted_reviewed_replacement_admission() == ADMISSION
    assert opened == ["os.open"]


def test_admission_refuses_an_attestation_the_real_loader_refuses(runtime):
    document = _runtime_document()
    del document["schema"]
    runtime.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match="runtime attestation schema"):
        cli._trusted_reviewed_replacement_admission()


def test_admission_refuses_a_document_without_the_encoder_identity(runtime):
    document = _runtime_document()
    del document["axiom_encode"]
    runtime.write_text(json.dumps(document))
    with pytest.raises(RuntimeError, match="axiom_encode identity"):
        cli._trusted_reviewed_replacement_admission()


def test_admission_refuses_a_symlinked_attestation(runtime, tmp_path):
    real = tmp_path / "real.json"
    runtime.rename(real)
    runtime.symlink_to(real)
    with pytest.raises(RuntimeError, match="unreadable"):
        cli._trusted_reviewed_replacement_admission()


def test_admission_fifo_refuses_without_blocking(runtime):
    runtime.unlink()
    os.mkfifo(runtime)
    outcome = _bounded(cli._trusted_reviewed_replacement_admission)
    assert isinstance(outcome, RuntimeError)
    assert "unreadable" in str(outcome)


@pytest.mark.parametrize(
    "member",
    [
        None,
        [],
        {},
        {key: value for key, value in ADMISSION.items() if key != "generator"},
        {**ADMISSION, "extra": 1},
    ],
)
def test_admission_member_must_have_the_exact_keys(runtime, member):
    document = _runtime_document()
    if member is None:
        del document["reviewed_replacement_admission"]
    else:
        document["reviewed_replacement_admission"] = member
    runtime.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="holds no reviewed replacement admission"):
        cli._trusted_reviewed_replacement_admission()


def test_admission_for_another_workflow_commit_refuses(runtime):
    document = _runtime_document()
    document["reviewed_replacement_admission"]["workflow_commit"] = "f" * 40
    runtime.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="another workflow commit"):
        cli._trusted_reviewed_replacement_admission()


def test_admission_binds_the_attested_workflow_commit_when_present(runtime):
    document = _runtime_document(workflow_commit="f" * 40)
    runtime.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="another workflow commit"):
        cli._trusted_reviewed_replacement_admission()
    document["reviewed_replacement_admission"]["workflow_commit"] = "f" * 40
    runtime.write_text(json.dumps(document))
    assert cli._trusted_reviewed_replacement_admission()["workflow_commit"] == "f" * 40
