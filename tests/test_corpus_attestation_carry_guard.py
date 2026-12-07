"""Tests for the guard wiring of the corpus attestation carry (C1b).

The carry is off unless the protected base of the RuleSpec repository sets
``[workflow_toolchain] corpus_attestation_carry = "verified-carry"``. When it
is on, a manifest attested to the base pin is admitted only with the verdict
``carried`` (resolved in both releases); every other verdict keeps today's
five release-identity issues.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode import corpus_attestation_carry as carry_module
from axiom_encode.corpus_attestation_carry import (
    GUARD_SWITCH_ON,
    CarryStatus,
    active_guard_carry,
    guard_carry_accepts,
    guard_carry_report_text,
    guard_carry_switch_on,
    open_guard_carry,
)
from axiom_encode.corpus_resolver import LocalCorpusRelease
from axiom_encode.harness.evals import resolve_corpus_source_unit
from tests.release_object_fixtures import (
    TEST_RELEASE_PUBLIC_KEY,
    write_test_release_object,
)

UNIT = ("us", "statute", "2026-01-01-unit")
SIBLING = ("us", "statute", "2026-01-02-sibling")
ADDED = ("us", "statute", "2026-01-04-added")
CITATION = "us/statute/7/2014/e"
OLD = "2026-07-01T00:00:00Z"
NEW = "2026-07-10T00:00:00Z"
TOOLCHAIN = ".axiom/toolchain.toml"
WORKFLOW = ".axiom/workflow-toolchain.toml"
SWITCH = f'[workflow_toolchain]\ncorpus_attestation_carry = "{GUARD_SWITCH_ON}"\n'


def _write(root: Path, scope, rows: list[dict]) -> None:
    jurisdiction, document_class, version = scope
    path = root / "data/corpus/provisions" / jurisdiction / document_class
    path.mkdir(parents=True, exist_ok=True)
    lines = []
    for index, row in enumerate(rows):
        record = {
            "id": f"{version}-{index}",
            "jurisdiction": jurisdiction,
            "document_class": document_class,
            "version": version,
            "source_path": f"sources/{jurisdiction}/{document_class}/{version}/s.xml",
            "source_as_of": "2026-01-02",
            "expression_date": "2026-01-01",
        }
        record.update(row)
        lines.append(json.dumps(record))
    (path / f"{version}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _release(root: Path, name: str, scopes, created_at: str) -> LocalCorpusRelease:
    digest = write_test_release_object(root, name, scopes, created_at=created_at)
    return LocalCorpusRelease(root, name, digest, TEST_RELEASE_PUBLIC_KEY)


def _toolchain(release) -> bytes:
    return (
        "[toolchain]\n"
        f'axiom_corpus_release = "{release.name}"\n'
        f'axiom_corpus_release_content_sha256 = "{release.content_sha256}"\n'
        f'validation_waiver_set_sha256 = "{"0" * 64}"\n'
    ).encode()


def _attestation(release: LocalCorpusRelease) -> dict:
    unit = resolve_corpus_source_unit(CITATION, release)
    attestation = dict(unit.source_attestation)
    attestation["generation_input_sha256"] = hashlib.sha256(
        unit.body.encode("utf-8")
    ).hexdigest()
    attestation["rulespec_root"] = "rulespec-us/us"
    return attestation


def _module(repo: Path, citations=(CITATION,)) -> dict:
    lines = ["format: rulespec/v1", "module:", "  source_verification:"]
    lines.append(f"    corpus_citation_path: {citations[0]}")
    raw = ("\n".join(lines) + "\n").encode()
    path = repo / "us" / "statutes" / "7" / "2014.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    return {
        "path": "us/statutes/7/2014.yaml",
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


@pytest.fixture()
def world(tmp_path: Path):
    """A corpus with A (older) and B (newer, adds a scope) and a checkout."""

    corpus = tmp_path / "axiom-corpus"
    _write(corpus, UNIT, [{"citation_path": CITATION, "body": "unit words"}])
    _write(corpus, SIBLING, [{"citation_path": "us/statute/7/2015", "body": "s"}])
    _write(corpus, ADDED, [{"citation_path": "us/statute/7/2016", "body": "added"}])
    old = _release(corpus, "rel-a", [UNIT, SIBLING], OLD)
    new = _release(corpus, "rel-b", [UNIT, SIBLING, ADDED], NEW)
    repo = tmp_path / "rulespec-us"
    (repo / "us").mkdir(parents=True)
    holder = {"source_attestation": _attestation(old), "applied_files": [_module(repo)]}
    return corpus, old, new, repo, holder


def _git_show(files: dict[str, bytes | None]):
    def show(_repo: Path, ref: str, path: str) -> bytes | None:
        assert ref == "base"
        return files.get(path)

    return show


def _open(world, *, switch=SWITCH.encode(), base_pin=None, changed=(TOOLCHAIN,)):
    corpus, old, new, repo, _holder = world
    files = {WORKFLOW: switch, TOOLCHAIN: _toolchain(base_pin or old)}
    return open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=new,
        changed=list(changed),
        git_show=_git_show(files),
    )


def _accepts(carry, holder, label="m.json") -> bool:
    with active_guard_carry(carry):
        return guard_carry_accepts(
            holder["source_attestation"], holder, manifest_label=label
        )


# --- the switch ------------------------------------------------------------


@pytest.mark.parametrize(
    "raw",
    [
        None,
        b"",
        b"[workflow_toolchain]\naxiom_encode_ref = 'x'\n",
        b'[workflow_toolchain]\ncorpus_attestation_carry = "on"\n',
        b'[workflow_toolchain]\ncorpus_attestation_carry = "Verified-Carry"\n',
        b"[workflow_toolchain]\ncorpus_attestation_carry = true\n",
        b'corpus_attestation_carry = "verified-carry"\n',
        b"[workflow_toolchain\n",
        b"\xff\xfe",
    ],
)
def test_switch_is_off_unless_declared_exactly(raw):
    assert guard_carry_switch_on(raw) is False


def test_switch_on():
    assert guard_carry_switch_on(SWITCH.encode()) is True


def test_switch_off_opens_nothing(world):
    assert _open(world, switch=None) == (None, None)
    assert _open(world, switch=b"[workflow_toolchain]\n") == (None, None)


def test_no_active_carry_accepts_nothing(world):
    *_rest, holder = world
    assert _accepts(None, holder) is False
    assert (
        guard_carry_accepts(
            holder["source_attestation"], holder, manifest_label="m.json"
        )
        is False
    )


# --- carried is accepted ------------------------------------------------------


def test_carried_manifest_is_accepted_and_reported(world):
    *_rest, holder = world
    carry, report = _open(world)
    assert carry is not None and report["active"] is True
    assert _accepts(carry, holder, "us/a.json") is True
    assert report["carried"] == ["us/a.json"]
    assert report["refused"] == {}
    assert report["attested_release"] == "rel-a"
    assert report["target_release"] == "rel-b"
    text = guard_carry_report_text(report)
    assert "Carried from rel-a to rel-b: 1; not carried: 0" in text
    assert "- carried us/a.json" in text


def test_workflow_toolchain_may_change_with_the_pin(world):
    carry, _report = _open(world, changed=(TOOLCHAIN, WORKFLOW))
    assert carry is not None


# --- every other verdict keeps the refusal -----------------------------------


def test_changed_unit_is_refused(world):
    corpus, old, _new, repo, holder = world
    _write(corpus, UNIT, [{"citation_path": CITATION, "body": "other words"}])
    new = _release(corpus, "rel-c", [UNIT, SIBLING], NEW)
    carry, report = open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=new,
        changed=[TOOLCHAIN],
        git_show=_git_show({WORKFLOW: SWITCH.encode(), TOOLCHAIN: _toolchain(old)}),
    )
    # A's release object still names the old bytes, so A cannot resolve.
    assert _accepts(carry, holder) is False
    assert report["carried"] == []
    assert report["refused"]["m.json"] in {
        CarryStatus.UNIT_CHANGED.value,
        CarryStatus.NOT_VERIFIABLE.value,
        CarryStatus.NOT_IN_LINEAGE.value,
    }


def _carry_to(world, new_scopes, name="rel-c"):
    corpus, old, _new, repo, _holder = world
    new = _release(corpus, name, new_scopes, NEW)
    return open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=new,
        changed=[TOOLCHAIN],
        git_show=_git_show({WORKFLOW: SWITCH.encode(), TOOLCHAIN: _toolchain(old)}),
    )


def test_dropped_unit_scope_is_refused(world):
    *_rest, holder = world
    carry, report = _carry_to(world, [SIBLING, ADDED])
    assert _accepts(carry, holder) is False
    assert report["refused"]["m.json"] == CarryStatus.UNIT_MISSING.value


def test_dropped_sibling_scope_is_refused(world):
    *_rest, holder = world
    carry, report = _carry_to(world, [UNIT, ADDED])
    assert _accepts(carry, holder) is False
    assert report["refused"]["m.json"] == CarryStatus.CONTEXT_CHANGED.value


def test_added_scope_that_shadows_the_unit_is_refused(world):
    corpus, *_rest, holder = world
    shadow = ("us", "statute", "2026-01-05-shadow")
    _write(corpus, shadow, [{"citation_path": CITATION, "body": "shadow words"}])
    carry, report = _carry_to(world, [UNIT, SIBLING, shadow])
    assert _accepts(carry, holder) is False
    assert report["refused"]["m.json"] in {
        CarryStatus.UNIT_MISSING.value,
        CarryStatus.UNIT_CHANGED.value,
        CarryStatus.CONTEXT_CHANGED.value,
    }


def test_tampered_attestation_is_refused(world):
    *_rest, holder = world
    carry, report = _open(world)
    attestation = holder["source_attestation"]
    attestation["source_sha256"] = "9" * 64
    attestation["row"] = {**attestation["row"], "body_sha256": "9" * 64}
    assert _accepts(carry, holder) is False
    assert report["refused"]["m.json"] == CarryStatus.NOT_IN_LINEAGE.value


def test_structurally_invalid_attestation_is_refused(world):
    *_rest, holder = world
    carry, report = _open(world)
    holder["source_attestation"]["source_sha256"] = "9" * 64  # row disagrees
    assert _accepts(carry, holder) is False
    assert report["refused"]["m.json"] == CarryStatus.MALFORMED.value


def test_attestation_to_another_release_is_refused(world):
    corpus, *_rest, holder = world
    other = _release(corpus, "rel-older", [UNIT, SIBLING], "2026-06-01T00:00:00Z")
    holder["source_attestation"] = _attestation(other)
    carry, report = _open(world)
    assert _accepts(carry, holder) is False
    assert report["refused"]["m.json"] == CarryStatus.NOT_IN_LINEAGE.value


def test_bound_file_that_differs_is_refused(world):
    *_rest, repo, holder = world
    (repo / "us/statutes/7/2014.yaml").write_text("format: rulespec/v1\n")
    carry, report = _open(world)
    assert _accepts(carry, holder) is False
    assert report["refused"]["m.json"] == CarryStatus.MALFORMED.value


def test_cited_path_that_does_not_resolve_is_refused(world):
    *_rest, repo, holder = world
    holder["applied_files"] = [_module(repo, citations=("us/statute/9/9",))]
    carry, report = _open(world)
    assert _accepts(carry, holder) is False
    assert report["refused"]["m.json"] == CarryStatus.CONTEXT_CHANGED.value


def test_current_attestation_is_not_a_carry(world):
    _corpus, _old, new, _repo, holder = world
    holder["source_attestation"] = _attestation(new)
    carry, report = _open(world)
    assert _accepts(carry, holder) is False
    assert report["refused"]["m.json"] == CarryStatus.NOT_IN_LINEAGE.value


def test_a_crash_in_the_classifier_refuses(world, monkeypatch):
    *_rest, holder = world
    carry, report = _open(world)

    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(carry_module, "classify_attestation_carry", boom)
    assert _accepts(carry, holder) is False
    assert report["refused"]["m.json"] == CarryStatus.NOT_VERIFIABLE.value


def test_carried_without_resolution_is_not_enough(world, monkeypatch):
    *_rest, holder = world
    carry, _report = _open(world)
    monkeypatch.setattr(
        carry_module,
        "classify_attestation_carry",
        lambda *_a, **_k: carry_module.CarryVerdict(CarryStatus.CARRIED),
    )
    assert _accepts(carry, holder) is False


# --- conditions on the change and the lineage --------------------------------


def _reason(world, **kwargs) -> str:
    carry, report = _open(world, **kwargs)
    assert carry is None
    assert report["active"] is False
    return report["reason"]


@pytest.mark.parametrize(
    "changed",
    [(), ("us/statutes/7/2014.yaml",), (TOOLCHAIN, "known-validation-gaps.yaml")],
)
def test_change_must_touch_only_the_pin(world, changed):
    reason = _reason(world, changed=changed)
    assert "change" in reason


def test_pin_that_does_not_move_is_not_a_carry(world):
    _corpus, _old, new, _repo, _holder = world
    assert "does not move" in _reason(world, base_pin=new)


def test_invalid_base_toolchain_is_not_a_carry(world):
    corpus, old, new, repo, _holder = world
    carry, report = open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=new,
        changed=[TOOLCHAIN],
        git_show=_git_show({WORKFLOW: SWITCH.encode(), TOOLCHAIN: b"[toolchain]\n"}),
    )
    assert carry is None and "invalid" in report["reason"]
    carry, report = open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=new,
        changed=[TOOLCHAIN],
        git_show=_git_show({WORKFLOW: SWITCH.encode()}),
    )
    assert carry is None and "no .axiom/toolchain.toml" in report["reason"]


def test_missing_base_release_object_is_not_a_carry(world):
    corpus, old, *_rest = world
    (corpus / "releases" / old.name / f"{old.content_sha256}.json").unlink()
    assert "no release object" in _reason(world, base_pin=old)


def _resign(path: Path, mutate) -> None:
    """Rewrite a release object with the fixture key (a validly signed forgery)."""

    from base64 import b64encode

    from axiom_encode.corpus_release import canonical_release_object_bytes
    from tests import release_object_fixtures as fixtures

    payload = json.loads(path.read_text())
    mutate(payload["content"])
    payload["content_sha256"] = fixtures._canonical_sha256(payload["content"])
    payload["signature"]["value"] = b64encode(
        fixtures._PRIVATE_KEY.sign(canonical_release_object_bytes(payload))
    ).decode()
    path.write_text(json.dumps(payload))


def test_base_release_signed_by_another_key_is_refused(world):
    from base64 import b64encode

    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from axiom_encode.corpus_release import canonical_release_object_bytes

    corpus, old, *_rest = world
    path = corpus / "releases" / old.name / f"{old.content_sha256}.json"
    payload = json.loads(path.read_text())
    payload["signature"]["value"] = b64encode(
        Ed25519PrivateKey.from_private_bytes(b"\x01" * 32).sign(
            canonical_release_object_bytes(payload)
        )
    ).decode()
    path.write_text(json.dumps(payload))
    assert "cannot verify" in _reason(world)


def test_base_release_object_with_edited_content_is_refused(world):
    corpus, old, *_rest = world
    path = corpus / "releases" / old.name / f"{old.content_sha256}.json"
    payload = json.loads(path.read_text())
    payload["content"]["created_at"] = "2026-01-01T00:00:00Z"
    path.write_text(json.dumps(payload))
    assert "cannot verify" in _reason(world)


def test_file_at_the_base_pin_path_naming_another_release_is_refused(world):
    corpus, old, new, *_rest = world
    path = corpus / "releases" / old.name / f"{old.content_sha256}.json"
    path.write_bytes(
        (corpus / "releases" / new.name / f"{new.content_sha256}.json").read_bytes()
    )
    assert "names another release" in _reason(world)


@pytest.mark.parametrize("created_at", [NEW, "2026-08-01T00:00:00Z"])
def test_base_release_not_signed_before_the_new_pin_is_refused(world, created_at):
    corpus, old, new, repo, _holder = world
    later = _release(corpus, "rel-later", [UNIT, SIBLING], created_at)
    carry, report = open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=new,
        changed=[TOOLCHAIN],
        git_show=_git_show({WORKFLOW: SWITCH.encode(), TOOLCHAIN: _toolchain(later)}),
    )
    assert carry is None and "signed before" in report["reason"]


@pytest.mark.parametrize("created_at", ["2026-07-01", "2026-07-01T00:00:00", 20260701])
def test_base_release_without_utc_time_is_refused(world, created_at):
    corpus, old, *_rest = world
    path = corpus / "releases" / old.name / f"{old.content_sha256}.json"
    _resign(path, lambda content: content.update(created_at=created_at))
    digest = json.loads(path.read_text())["content_sha256"]
    path.rename(path.with_name(f"{digest}.json"))
    forged = LocalCorpusRelease.__new__(LocalCorpusRelease)
    object.__setattr__(forged, "name", old.name)
    object.__setattr__(forged, "content_sha256", digest)
    assert "cannot verify" in _reason(world, base_pin=forged)


def test_pinned_release_object_must_still_name_the_pin(world):
    from types import SimpleNamespace

    corpus, old, new, repo, _holder = world
    target = SimpleNamespace(
        **{
            field: getattr(new, field)
            for field in ("name", "content_sha256", "root", "public_key")
        },
        release_object_path=old.release_object_path,
    )
    carry, report = open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=target,
        changed=[TOOLCHAIN],
        git_show=_git_show({WORKFLOW: SWITCH.encode(), TOOLCHAIN: _toolchain(old)}),
    )
    assert carry is None and "changed while loading" in report["reason"]


# --- the CLI site and the guard wrapper ---------------------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_CONFIG_GLOBAL": os.devnull},
    ).stdout.strip()


def test_wrapper_without_switch_calls_the_guard_unchanged(tmp_path, monkeypatch):
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(
        repo,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@e",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "base",
    )
    calls = []

    def inner(repo_path, **kwargs):
        calls.append((repo_path, kwargs, carry_module._ACTIVE_GUARD_CARRY.get()))
        return ["issue"]

    monkeypatch.setattr(cli, "_guard_generated_change_issues", inner)
    report: dict = {}
    for base_ref in (None, "HEAD"):
        assert cli.guard_generated_change_issues(
            repo,
            corpus_path=tmp_path,
            base_ref=base_ref,
            attestation_carry_report=report,
        ) == ["issue"]
    assert report == {}
    assert [call[2] for call in calls] == [None, None]
    assert calls[0][1] == {
        "corpus_path": tmp_path,
        "base_ref": None,
        "head_ref": "HEAD",
        "roots": tuple(sorted(cli.RULESPEC_ATOMIC_MODULE_ROOTS)),
        "changed_files": None,
        "all_files": False,
        "retrospective": False,
        "expected_encoder_checkout": None,
        "producer_guidance_request": None,
        "producer_guidance_records": None,
    }


def test_wrapper_ignores_a_switch_set_only_at_head(tmp_path, monkeypatch):
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(
        repo,
        "-c",
        "user.name=t",
        "-c",
        "user.email=t@e",
        "commit",
        "-q",
        "--allow-empty",
        "-m",
        "base",
    )
    base = _git(repo, "rev-parse", "HEAD")
    (repo / ".axiom").mkdir()
    (repo / WORKFLOW).write_text(SWITCH)
    _git(repo, "add", "-A")
    _git(
        repo, "-c", "user.name=t", "-c", "user.email=t@e", "commit", "-q", "-m", "head"
    )
    seen = []
    monkeypatch.setattr(
        cli,
        "_guard_generated_change_issues",
        lambda repo_path, **kwargs: (
            seen.append(carry_module._ACTIVE_GUARD_CARRY.get()) or []
        ),
    )
    report: dict = {}
    cli.guard_generated_change_issues(
        repo, corpus_path=tmp_path, base_ref=base, attestation_carry_report=report
    )
    assert seen == [None] and report == {}


def test_wrapper_with_base_switch_activates_the_carry(world, monkeypatch):
    corpus, old, new, repo, holder = world
    seen = []
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_a: new)
    monkeypatch.setattr(
        cli, "_resolve_guard_git_refs", lambda *_a, **_k: ("base", "HEAD")
    )
    monkeypatch.setattr(cli, "_carry_change_paths", lambda *_a, **_k: [TOOLCHAIN])
    monkeypatch.setattr(
        cli,
        "_carry_protected_blob",
        _git_show({WORKFLOW: SWITCH.encode(), TOOLCHAIN: _toolchain(old)}),
    )

    def inner(repo_path, **kwargs):
        seen.append(
            guard_carry_accepts(
                holder["source_attestation"], holder, manifest_label="us/m.json"
            )
        )
        return []

    monkeypatch.setattr(cli, "_guard_generated_change_issues", inner)
    report: dict = {}
    assert (
        cli.guard_generated_change_issues(
            repo, corpus_path=corpus, base_ref="base", attestation_carry_report=report
        )
        == []
    )
    assert seen == [True]
    assert report["active"] is True and report["carried"] == ["us/m.json"]
    # The context ends with the guard call.
    assert carry_module._ACTIVE_GUARD_CARRY.get() is None


def test_wrapper_reports_an_inactive_carry(world, monkeypatch):
    corpus, old, new, repo, _holder = world
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_a: new)
    monkeypatch.setattr(
        cli, "_resolve_guard_git_refs", lambda *_a, **_k: ("base", "HEAD")
    )
    monkeypatch.setattr(
        cli, "_carry_change_paths", lambda *_a, **_k: [TOOLCHAIN, "us/x.yaml"]
    )
    monkeypatch.setattr(
        cli,
        "_carry_protected_blob",
        _git_show({WORKFLOW: SWITCH.encode(), TOOLCHAIN: _toolchain(old)}),
    )
    seen = []
    monkeypatch.setattr(
        cli,
        "_guard_generated_change_issues",
        lambda repo_path, **kwargs: (
            seen.append(carry_module._ACTIVE_GUARD_CARRY.get()) or ["x"]
        ),
    )
    report: dict = {}
    assert cli.guard_generated_change_issues(
        repo, corpus_path=corpus, base_ref="base", attestation_carry_report=report
    ) == ["x"]
    assert seen == [None]
    assert report["active"] is False
    assert "other than the corpus pin" in report["reason"]
    assert "inactive" in guard_carry_report_text(report)


def test_retrospective_and_guidance_runs_never_open_the_carry(world, monkeypatch):
    corpus, *_rest = world
    opened = []
    monkeypatch.setattr(
        cli, "_open_guard_attestation_carry", lambda *a, **k: opened.append(1)
    )
    monkeypatch.setattr(cli, "_guard_generated_change_issues", lambda *a, **k: [])
    cli.guard_generated_change_issues(
        corpus, corpus_path=corpus, base_ref="base", retrospective=True
    )
    assert opened == []


def test_site_condition_is_present_once_in_the_manifest_loader():
    import inspect

    source = inspect.getsource(cli._load_verified_applied_encoding_manifest_payload)
    assert source.count("_attestation_carry.guard_carry_accepts(") == 1
    assert inspect.getsource(cli).count("_attestation_carry.guard_carry_accepts(") == 1


class TestGuardEndToEnd:
    """A real signed manifest, a real Git base and head, the real guard."""

    SCOPE = ("us", "statute", "2026-rulespec-test")

    @pytest.fixture(autouse=True)
    def _keys(self, monkeypatch):
        from tests.eval_evidence_fixtures import (
            TEST_APPLY_PRIVATE_KEY_B64,
            TEST_APPLY_PUBLIC_KEY_B64,
            install_test_eval_evidence_keys,
        )

        install_test_eval_evidence_keys(
            monkeypatch,
            apply_private_key=TEST_APPLY_PRIVATE_KEY_B64,
            apply_public_key=TEST_APPLY_PUBLIC_KEY_B64,
        )
        monkeypatch.setenv(
            "AXIOM_ENCODE_APPLY_SIGNING_PUBLIC_KEY", TEST_APPLY_PUBLIC_KEY_B64
        )
        monkeypatch.setattr(
            "axiom_encode.cli.canonical_rulespec_root_identity",
            lambda path: (
                f"rulespec-{Path(path).name.split('-', 1)[0]}/{Path(path).name}"
            ),
        )

    def _commit(self, repo: Path, message: str) -> str:
        _git(repo, "add", "-A")
        _git(
            repo,
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@e",
            "commit",
            "-q",
            "-m",
            message,
        )
        return _git(repo, "rev-parse", "HEAD")

    def _build(
        self,
        tmp_path: Path,
        *,
        switch: bool,
        new_body: str = "words",
        workflow_extra: str = "",
        before_base=None,
        with_pin=None,
    ):
        from tests.test_cli import TEST_VALIDATION_WAIVER_TEXT, _signed_manifest_payload

        corpus = tmp_path / "axiom-corpus"
        citation = "us/statute/26/1"
        _write(corpus, self.SCOPE, [{"citation_path": citation, "body": "words"}])
        old = _release(corpus, "rel-a", [self.SCOPE], OLD)
        repo = tmp_path / "rulespec-us"
        (repo / ".axiom").mkdir(parents=True)
        _git(repo, "init", "-q")
        (repo / "known-validation-gaps.yaml").write_text(TEST_VALIDATION_WAIVER_TEXT)
        waiver = hashlib.sha256(TEST_VALIDATION_WAIVER_TEXT.encode()).hexdigest()

        def toolchain(release) -> str:
            return (
                "[toolchain]\n"
                f'axiom_corpus_release = "{release.name}"\n'
                f'axiom_corpus_release_content_sha256 = "{release.content_sha256}"\n'
                f'validation_waiver_set_sha256 = "{waiver}"\n'
            )

        (repo / TOOLCHAIN).write_text(toolchain(old))
        workflow = '[workflow_toolchain]\naxiom_encode_ref = "' + "a" * 40 + '"\n'
        if switch:
            workflow += f'corpus_attestation_carry = "{GUARD_SWITCH_ON}"\n'
        (repo / WORKFLOW).write_text(workflow + workflow_extra)
        unit = resolve_corpus_source_unit(citation, old)
        attestation = dict(unit.source_attestation)
        attestation["generation_input_sha256"] = attestation["resolved_text_sha256"]
        attestation["rulespec_root"] = "rulespec-us/us"
        rule = repo / "us/statutes/26/1.yaml"
        rule.parent.mkdir(parents=True)
        rule.write_text(
            "format: rulespec/v1\nmodule:\n  source_verification:\n"
            f"    corpus_citation_path: {citation}\n"
            f"    source_sha256: {attestation['source_sha256']}\nrules: []\n"
        )
        manifest = repo / ".axiom/encoding-manifests/us/statutes/26/1.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text(
            json.dumps(
                _signed_manifest_payload(
                    {
                        "schema_version": cli.APPLIED_ENCODING_MANIFEST_SCHEMA,
                        "backend": "codex",
                        "source_attestation": attestation,
                        "applied_files": [
                            {
                                "path": "us/statutes/26/1.yaml",
                                "sha256": hashlib.sha256(rule.read_bytes()).hexdigest(),
                            }
                        ],
                    }
                )
            )
            + "\n"
        )
        if before_base is not None:
            before_base(repo)
        base = self._commit(repo, "base")
        if new_body != "words":
            _write(corpus, self.SCOPE, [{"citation_path": citation, "body": new_body}])
        new = _release(corpus, "rel-b", [self.SCOPE], NEW)
        (repo / TOOLCHAIN).write_text(toolchain(new))
        if with_pin is not None:
            with_pin(repo)
        self._commit(repo, "re-pin")
        return repo, corpus, base

    def _guard(self, repo, corpus, base, report=None):
        return cli.guard_generated_change_issues(
            repo,
            corpus_path=corpus,
            base_ref=base,
            all_files=True,
            attestation_carry_report=report,
        )

    def _identity(self, issues):
        return [
            issue
            for issue in issues
            if "corpus_release" in issue and "does not match" in issue
        ]

    def test_switch_off_keeps_the_five_identity_issues(self, tmp_path):
        repo, corpus, base = self._build(tmp_path, switch=False)
        report: dict = {}
        issues = self._guard(repo, corpus, base, report)
        assert len(self._identity(issues)) == 5
        assert report == {}
        # Byte-identical to the unwrapped guard.
        assert issues == cli._guard_generated_change_issues(
            repo, corpus_path=corpus, base_ref=base, all_files=True
        )

    def test_switch_on_carries_the_unchanged_manifest(self, tmp_path):
        repo, corpus, base = self._build(tmp_path, switch=True)
        report: dict = {}
        issues = self._guard(repo, corpus, base, report)
        unwrapped = cli._guard_generated_change_issues(
            repo, corpus_path=corpus, base_ref=base, all_files=True
        )
        assert len(self._identity(unwrapped)) == 5
        assert self._identity(issues) == []
        assert [i for i in unwrapped if i not in issues] == self._identity(unwrapped)
        assert report["active"] is True
        assert report["carried"] == [".axiom/encoding-manifests/us/statutes/26/1.json"]

    def test_switch_on_refuses_a_changed_unit(self, tmp_path):
        repo, corpus, base = self._build(tmp_path, switch=True, new_body="changed")
        report: dict = {}
        issues = self._guard(repo, corpus, base, report)
        assert report["active"] is True and report["carried"] == []
        assert self._identity(issues)
        assert issues == cli._guard_generated_change_issues(
            repo, corpus_path=corpus, base_ref=base, all_files=True
        )

    def test_change_beyond_the_pin_keeps_today_s_refusal(self, tmp_path):
        repo, corpus, base = self._build(tmp_path, switch=True)
        (repo / "notes.txt").write_text("x\n")
        self._commit(repo, "extra")
        report: dict = {}
        issues = self._guard(repo, corpus, base, report)
        assert report["active"] is False
        assert len(self._identity(issues)) == 5


@pytest.mark.parametrize("as_json", [True, False])
@pytest.mark.parametrize("filled", [True, False])
def test_command_prints_the_carry_report_only_when_the_switch_is_on(
    tmp_path, monkeypatch, capsys, as_json, filled
):
    from types import SimpleNamespace

    report = {
        "switch": GUARD_SWITCH_ON,
        "active": True,
        "carried": ["a.json"],
        "refused": {"b.json": "unit-changed"},
        "attested_release": "rel-a",
        "target_release": "rel-b",
    }

    def guard(repo_path, *, attestation_carry_report, **kwargs):
        if filled:
            attestation_carry_report.update(report)
        return []

    monkeypatch.setattr(
        cli, "_resolve_canonical_rulespec_checkout", lambda *a, **k: tmp_path
    )
    monkeypatch.setattr(cli, "guard_generated_change_issues", guard)
    args = SimpleNamespace(
        repo=tmp_path,
        corpus_path=tmp_path,
        base_ref="base",
        head_ref="HEAD",
        json=as_json,
        all=True,
    )
    with pytest.raises(SystemExit) as exit_info:
        cli.cmd_guard_generated(args)
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    if as_json:
        payload = json.loads(out)
        assert ("attestation_carry" in payload) is filled
        if filled:
            assert payload["attestation_carry"] == report
    else:
        assert ("Corpus attestation carry" in out) is filled
        if filled:
            assert "- carried a.json" in out
            assert "- not carried (unit-changed) b.json" in out


GITLINK_A = "1" * 40
GITLINK_B = "2" * 40


def _gitlink(sha):
    def add(repo):
        (repo / ".gitmodules").write_text(
            '[submodule "fixture"]\n\tpath = vendor/fixture\n'
            "\turl = https://example.invalid/fixture.git\n\tignore = all\n"
        )
        _git(
            repo, "update-index", "--add", "--cacheinfo", f"160000,{sha},vendor/fixture"
        )

    return add


class TestReviewR1(TestGuardEndToEnd):
    """Review of #2452 at 2b4db5259 (P1-1, P1-2, P2-3)."""

    # Do not re-run the inherited end-to-end tests here.
    test_switch_off_keeps_the_five_identity_issues = None
    test_switch_on_carries_the_unchanged_manifest = None
    test_switch_on_refuses_a_changed_unit = None
    test_change_beyond_the_pin_keeps_today_s_refusal = None

    def _commit(self, repo, message):
        # ``git add -A`` would stage the gitlink path as a directory; keep the index.
        _git(repo, "add", "--all", "--", ".", ":(exclude)vendor/fixture")
        _git(
            repo,
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@e",
            "commit",
            "-q",
            "-m",
            message,
        )
        return _git(repo, "rev-parse", "HEAD")

    # P1-1 ------------------------------------------------------------------

    def test_p1_1_ignored_submodule_update_beside_the_pin_refuses_the_carry(
        self, tmp_path
    ):
        repo, corpus, base = self._build(
            tmp_path,
            switch=True,
            before_base=_gitlink(GITLINK_A),
            with_pin=_gitlink(GITLINK_B),
        )
        _git(repo, "config", "diff.ignoreSubmodules", "all")
        # The guard's own changed-file listing does not see the gitlink.
        assert "vendor/fixture" not in cli._git_changed_files(
            repo, base_ref=base, head_ref="HEAD"
        )
        with pytest.raises(ValueError, match="vendor/fixture"):
            cli._carry_change_paths(repo, base, _git(repo, "rev-parse", "HEAD"))
        report: dict = {}
        issues = self._guard(repo, corpus, base, report)
        assert report["active"] is False
        assert "vendor/fixture" in report["reason"]
        assert len(self._identity(issues)) == 5

    @pytest.mark.parametrize(
        "change", ["mode", "symlink", "untracked", "dirty", "attributes"]
    )
    def test_p1_1_change_proof_is_independent_of_config_and_attributes(
        self, tmp_path, change
    ):
        repo, corpus, base = self._build(tmp_path, switch=True)
        head = _git(repo, "rev-parse", "HEAD")
        if change == "mode":
            (repo / TOOLCHAIN).chmod(0o755)
            self._commit(repo, "mode")
        elif change == "symlink":
            (repo / "link").symlink_to(TOOLCHAIN)
            self._commit(repo, "link")
        elif change == "untracked":
            (repo / "stray.yaml").write_text("x: 1\n")
        elif change == "dirty":
            (repo / "known-validation-gaps.yaml").write_text("changed: 1\n")
        else:
            (repo / ".gitattributes").write_text("* -diff\n")
            self._commit(repo, "attributes")
        head = _git(repo, "rev-parse", "HEAD")
        try:
            paths = cli._carry_change_paths(repo, base, head)
        except ValueError:
            return
        assert not set(paths) <= {TOOLCHAIN, WORKFLOW}, paths

    def test_p1_1_switch_is_read_from_the_tree_object_only(self, tmp_path):
        repo, _corpus, base = self._build(tmp_path, switch=True)
        _git(repo, "config", "core.attributesFile", str(tmp_path / "attrs"))
        (tmp_path / "attrs").write_text("*.toml filter=evil\n")
        _git(repo, "config", "filter.evil.smudge", "false")
        raw = cli._carry_protected_blob(repo, base, WORKFLOW)
        assert _attestation_switch(raw) == "on"
        assert cli._carry_protected_blob(repo, base, "absent.toml") is None

    # P1-2 ------------------------------------------------------------------

    @staticmethod
    def _outcome(function, *args, **kwargs):
        try:
            return ("result", function(*args, **kwargs))
        except BaseException as exc:  # noqa: BLE001 - compared, not swallowed
            return ("raised", type(exc).__name__, str(exc))

    @pytest.mark.parametrize(
        ("base_ref", "head_ref", "extra"),
        [
            ("bad\x00ref", "HEAD", {}),
            ("-x", "HEAD", {}),
            ("", "HEAD", {}),
            ("no-such-ref", "HEAD", {}),
            (None, "bad\x00ref", {}),
            ("BASE", "no-such-ref", {}),
            ("BASE", "HEAD", {"retrospective": True}),
            ("BASE", "HEAD", {"producer_guidance_records": []}),
            ("BASE", "HEAD", {"all_files": True}),
        ],
    )
    @pytest.mark.parametrize(
        "workflow_extra",
        [
            "",
            "unused = " + "[" * 1000 + "]" * 1000 + "\n",
            "unused = 'x'\n" + "# padding\n" * 7000,
        ],
    )
    def test_p1_2_switch_absent_is_identical_to_main(
        self, tmp_path, base_ref, head_ref, extra, workflow_extra
    ):
        repo, corpus, base = self._build(
            tmp_path, switch=False, workflow_extra=workflow_extra
        )
        base_ref = base if base_ref == "BASE" else base_ref
        kwargs = {
            "corpus_path": corpus,
            "base_ref": base_ref,
            "head_ref": head_ref,
            **extra,
        }
        report: dict = {}
        wrapped = self._outcome(
            cli.guard_generated_change_issues,
            repo,
            attestation_carry_report=report,
            **kwargs,
        )
        unwrapped = self._outcome(cli._guard_generated_change_issues, repo, **kwargs)
        assert wrapped == unwrapped
        assert report == {}

    def test_p1_2_unreadable_switch_refuses_the_carry_not_the_guard(self, tmp_path):
        nested = "[" * 1000 + "]" * 1000
        repo, corpus, base = self._build(
            tmp_path,
            switch=False,
            workflow_extra=f'corpus_attestation_carry = "{GUARD_SWITCH_ON}"\n'
            f"unused = {nested}\n",
        )
        report: dict = {}
        issues = self._guard(repo, corpus, base, report)
        assert report["active"] is False
        assert "unreadable" in report["reason"]
        assert issues == cli._guard_generated_change_issues(
            repo, corpus_path=corpus, base_ref=base, all_files=True
        )

    # P2-3 ------------------------------------------------------------------

    def test_p2_3_manifest_that_nests_an_attestation_is_never_carried(self, world):
        *_rest, holder = world
        carry, report = _open(world)
        nested = {
            **holder,
            "retired_manifest": {
                "source_attestation": holder["source_attestation"],
                "applied_files": holder["applied_files"],
            },
        }
        assert _accepts(carry, nested, "r.json") is False
        assert report["refused"]["r.json"] == carry_module.EMBEDDED_ATTESTATION
        assert "r.json" not in report["carried"]

    def test_p2_3_carried_manifest_with_another_issue_is_not_listed_as_carried(self):
        report = {"carried": ["a.json", "b.json"], "refused": {}}
        carry_module.settle_guard_carry_report(
            report, ["a.json validation_waiver_set_sha256 does not match", "ab.json x"]
        )
        assert report["carried"] == ["b.json"]
        assert report["carried_with_other_issues"] == ["a.json"]


def _attestation_switch(raw):
    return carry_module.guard_carry_switch_state(raw)


@pytest.mark.parametrize(
    ("raw", "state"),
    [
        (None, "off"),
        (b"unused = " + b"[" * 1000 + b"]" * 1000, "off"),
        (b"[workflow_toolchain]\nunused = 'x'\n" + b"#" * 70000, "off"),
        (b"\xff corpus_attestation_carry", "unreadable"),
        (b"corpus_attestation_carry = " + b"[" * 1000 + b"]" * 1000, "unreadable"),
        (
            b"[workflow_toolchain]\ncorpus_attestation_carry = 'verified-carry'\n"
            + b"#" * 70000,
            "unreadable",
        ),
        (SWITCH.encode(), "on"),
    ],
)
def test_p1_2_switch_state_never_raises(raw, state):
    assert carry_module.guard_carry_switch_state(raw) == state


def test_p2_3_wrapper_moves_a_carried_manifest_with_another_issue(world, monkeypatch):
    corpus, old, new, repo, holder = world
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_a: new)
    monkeypatch.setattr(
        cli, "_resolve_guard_git_refs", lambda *_a, **_k: ("base", "HEAD")
    )
    monkeypatch.setattr(cli, "_carry_change_paths", lambda *_a, **_k: [TOOLCHAIN])
    monkeypatch.setattr(
        cli,
        "_carry_protected_blob",
        _git_show({WORKFLOW: SWITCH.encode(), TOOLCHAIN: _toolchain(old)}),
    )

    def inner(repo_path, **kwargs):
        for label in ("us/a.json", "us/b.json"):
            assert guard_carry_accepts(
                holder["source_attestation"], holder, manifest_label=label
            )
        return ["us/a.json validation_waiver_set_sha256 does not match"]

    monkeypatch.setattr(cli, "_guard_generated_change_issues", inner)
    report: dict = {}
    cli.guard_generated_change_issues(
        repo, corpus_path=corpus, base_ref="base", attestation_carry_report=report
    )
    assert report["carried"] == ["us/b.json"]
    assert report["carried_with_other_issues"] == ["us/a.json"]


def test_p1_1_switch_file_that_is_not_a_regular_blob_is_refused(tmp_path):
    repo = tmp_path / "rulespec-us"
    (repo / ".axiom").mkdir(parents=True)
    _git(repo, "init", "-q")
    (repo / ".axiom" / "target.toml").write_text(SWITCH)
    (repo / WORKFLOW).symlink_to("target.toml")
    _git(repo, "add", "-A")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@e", "commit", "-q", "-m", "b")
    with pytest.raises(ValueError, match="not a regular blob"):
        cli._carry_protected_blob(repo, "HEAD", WORKFLOW)
