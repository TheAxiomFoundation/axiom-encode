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
from datetime import date, timedelta
from pathlib import Path

import pytest

from axiom_encode import cli, repin_allowance
from axiom_encode import corpus_attestation_carry as carry_module
from axiom_encode.corpus_attestation_carry import (
    GUARD_SWITCH_ON,
    CarryStatus,
    active_guard_carry,
    guard_carry_accepts,
    guard_carry_report_text,
    guard_carry_switch_on,
    guard_pin_move_issues,
    open_guard_carry,
)
from axiom_encode.corpus_resolver import LocalCorpusRelease
from axiom_encode.harness.evals import resolve_corpus_source_unit
from axiom_encode.toolchain import local_corpus_release_verification
from axiom_encode.validation_waivers import DEFAULT_WAIVER_PATH
from tests.environment_assertions import Names, raising
from tests.release_object_fixtures import (
    TEST_RELEASE_PUBLIC_KEY,
    write_test_release_object,
)
from tests.test_repin_allowance import file as allowance_file
from tests.test_repin_allowance import record as allowance_record
from tests.test_repin_allowance import toolchain as allowance_toolchain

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


def _toolchain(release, ledger: bytes | None = None) -> bytes:
    waiver_digest = "0" * 64 if ledger is None else hashlib.sha256(ledger).hexdigest()
    return (
        "[toolchain]\n"
        f'axiom_corpus_release = "{release.name}"\n'
        f'axiom_corpus_release_content_sha256 = "{release.content_sha256}"\n'
        f'validation_waiver_set_sha256 = "{waiver_digest}"\n'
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


def _carry_guard(*args, **kwargs):
    """The guard as guard-generated calls it: the carry may be opened."""

    return cli.guard_generated_change_issues(
        *args, allow_attestation_carry=True, **kwargs
    )


def _filesystem_head(repo: Path):
    """A head-tree reader for synthetic checkouts: the files as they are."""

    def read(path: str):
        file = repo / path
        return file.read_bytes() if file.is_file() else None

    return read


def _open(world, *, switch=SWITCH.encode(), base_pin=None, changed=(TOOLCHAIN,)):
    corpus, old, new, repo, _holder = world
    files = {WORKFLOW: switch, TOOLCHAIN: _toolchain(base_pin or old)}
    carry, report = open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=new,
        changed=list(changed),
        git_show=_git_show(files),
    )
    if carry is not None:
        carry.head_blob = _filesystem_head(carry.repo_root)
    if carry is not None:
        carry.head_blob = _filesystem_head(repo)
    return carry, report


def _accepts(carry, holder, label="m.json") -> bool:
    if carry is not None:
        manifest = carry.repo_root / label
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps(holder))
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
    if carry is not None:
        carry.head_blob = _filesystem_head(carry.repo_root)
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
    carry, report = open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=new,
        changed=[TOOLCHAIN],
        git_show=_git_show({WORKFLOW: SWITCH.encode(), TOOLCHAIN: _toolchain(old)}),
    )
    if carry is not None:
        carry.head_blob = _filesystem_head(repo)
    return carry, report


def test_dropped_unit_scope_is_refused(world):
    *_rest, holder = world
    carry, report = _carry_to(world, [SIBLING, ADDED])
    assert _accepts(carry, holder) is False
    assert report["refused"]["m.json"] == CarryStatus.UNIT_MISSING.value


def test_dropped_scope_with_another_section_of_the_title_carries(world):
    # The dropped scope holds us/statute/7/2015 only: no reference, ancestor
    # or descendant of anything the unit, the module or validation reads.
    *_rest, holder = world
    carry, report = _carry_to(world, [UNIT, ADDED])
    assert _accepts(carry, holder) is True
    assert "m.json" not in report["refused"]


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
    assert report["refused"]["m.json"] == carry_module.HEAD_TREE_MISMATCH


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
    if carry is not None:
        carry.head_blob = _filesystem_head(carry.repo_root)
    assert carry is None and "invalid" in report["reason"]
    carry, report = open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=new,
        changed=[TOOLCHAIN],
        git_show=_git_show({WORKFLOW: SWITCH.encode()}),
    )
    if carry is not None:
        carry.head_blob = _filesystem_head(carry.repo_root)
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
    if carry is not None:
        carry.head_blob = _filesystem_head(carry.repo_root)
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
    if carry is not None:
        carry.head_blob = _filesystem_head(carry.repo_root)
    assert carry is None and "changed while loading" in report["reason"]


# --- the CLI site and the guard wrapper ---------------------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
        env=Names(
            {
                "PATH": os.environ.get("PATH", os.defpath),
                "GIT_CONFIG_GLOBAL": os.devnull,
            }
        ),
    ).stdout.strip()


@pytest.mark.parametrize(
    ("case", "refusal"),
    [
        ("activate", None),
        ("add-entry", "validation-waivers:corpus-release-repin/new-entry"),
        ("edit-field", "validation-waivers:corpus-release-repin/invalid-consumption"),
        ("keep-pending", "validation-waivers:corpus-release-repin/invalid-consumption"),
        ("remove-pending", "validation-waivers:corpus-release-repin/invalid-removal"),
        ("same-release", "validation-waivers:corpus-release-repin/release-not-moved"),
        ("rulespec-rider", "the change touches files other than the corpus pin"),
        ("manifest-rider", "the change touches files other than the corpus pin"),
        ("ledger-only", "sha256 does not match"),
        ("disk-mismatch", f"{DEFAULT_WAIVER_PATH} differs from the head commit"),
    ],
    ids=[
        "activate",
        "add-entry",
        "edit-field",
        "keep-pending",
        "remove-pending",
        "same-release",
        "rulespec-rider",
        "manifest-rider",
        "ledger-only",
        "disk-mismatch",
    ],
)
def test_wrapper_waiver_ledger_transition(world, monkeypatch, case, refusal):
    corpus, old, new, repo, holder = world
    module_path = holder["applied_files"][0]["path"]
    other_path = Path(module_path).with_name("2015.yaml").as_posix()
    record = (
        f'      fingerprint: "sha256:{"a" * 64}"\n'
        '      owner: "@reviewer"\n'
        '      issue: "https://github.com/TheAxiomFoundation/rulespec-us/issues/1"\n'
        f'      expires: "{date.today() + timedelta(days=30)}"\n'
    )
    base_entry = f"  {module_path}:\n    pending:\n{record}"
    active_entry = base_entry.replace("pending:", "active:")
    header = "validate_failures:"
    base_ledger = f"{header}\n{base_entry}".encode()
    head_ledger = {
        "add-entry": f"{header}\n{active_entry}{active_entry.replace(module_path, other_path)}",
        "edit-field": f"{header}\n{active_entry.replace('@reviewer', '@another')}",
        "keep-pending": f"{header}\n{active_entry}    pending:\n{record}",
        "remove-pending": f"{header} {{}}\n",
    }.get(case, f"{header}\n{active_entry}").encode()

    def commit(message):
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

    _git(repo, "init", "-q")
    (repo / ".axiom").mkdir()
    (repo / WORKFLOW).write_text(SWITCH)
    (repo / TOOLCHAIN).write_bytes(_toolchain(old, base_ledger))
    ledger = repo / DEFAULT_WAIVER_PATH
    ledger.write_bytes(base_ledger)
    base = commit("base")

    ledger.write_bytes(head_ledger)
    if case != "ledger-only":
        target = old if case == "same-release" else new
        (repo / TOOLCHAIN).write_bytes(_toolchain(target, head_ledger))
    if case == "rulespec-rider":
        (repo / module_path).write_bytes((repo / module_path).read_bytes() + b"\n")
    if case == "manifest-rider":
        manifest = repo / ".axiom/encoding-manifests/us/statutes/7/2014.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text("{}\n")
    commit("head")
    if case == "disk-mismatch":
        change_paths = cli._carry_change_paths

        def change_paths_then_edit(*args):
            changed = change_paths(*args)
            # A concurrent edit can land after the clean-checkout check.
            ledger.write_bytes(head_ledger + b"\n")
            return changed

        monkeypatch.setattr(cli, "_carry_change_paths", change_paths_then_edit)

    with local_corpus_release_verification(TEST_RELEASE_PUBLIC_KEY):
        carry, report = cli._open_guard_attestation_carry(
            repo, corpus_path=corpus, base_ref=base, head_ref="HEAD"
        )

    if refusal is None:
        assert carry is not None and report["active"] is True, report
        assert report["ledger_transition"] == "admitted"
        assert "Waiver ledger transition: admitted" in guard_carry_report_text(report)
    else:
        assert carry is None and report["active"] is False, report
        assert refusal in report["reason"], report
        assert report.get("ledger_transition") == report["reason"], report
        assert (
            f"Waiver ledger transition: {report['reason']}"
            in guard_carry_report_text(report)
        )


def _staged_ledgers(module_path: str) -> tuple[bytes, bytes]:
    """A base ledger with one pending record and the head that activates it.

    Matches the ``activate`` case of ``test_wrapper_waiver_ledger_transition``.
    """

    record = (
        f'      fingerprint: "sha256:{"a" * 64}"\n'
        '      owner: "@reviewer"\n'
        '      issue: "https://github.com/TheAxiomFoundation/rulespec-us/issues/1"\n'
        f'      expires: "{date.today() + timedelta(days=30)}"\n'
    )
    base = f"validate_failures:\n  {module_path}:\n    pending:\n{record}"
    return base.encode(), base.replace("pending:", "active:").encode()


def _commit_all(repo: Path, message: str) -> str:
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


def _ledger_repin_checkout(world):
    """A committed re-pin that activates the staged waiver, checked out clean.

    Returns ``(repo, corpus, base, head_ledger)``. Opened unchanged, the
    wrapper admits it (the ``activate`` case of the parametrized test).
    """

    corpus, old, new, repo, holder = world
    base_ledger, head_ledger = _staged_ledgers(holder["applied_files"][0]["path"])
    _git(repo, "init", "-q")
    (repo / ".axiom").mkdir()
    (repo / WORKFLOW).write_text(SWITCH)
    (repo / TOOLCHAIN).write_bytes(_toolchain(old, base_ledger))
    (repo / DEFAULT_WAIVER_PATH).write_bytes(base_ledger)
    base = _commit_all(repo, "base")
    (repo / DEFAULT_WAIVER_PATH).write_bytes(head_ledger)
    (repo / TOOLCHAIN).write_bytes(_toolchain(new, head_ledger))
    _commit_all(repo, "head")
    return repo, corpus, base, head_ledger


def _bounded(call, seconds: float = 60.0):
    """Run ``call`` in a daemon thread; a call that blocks fails the test.

    The shape of ``tests/test_program_engine.py::_bounded``. The bound is long
    because the call starts about twenty Git subprocesses before the read; it
    is only reached when the read blocks.
    """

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
        pytest.fail("the carry blocked on a file that is not regular")
    return result[0]


def _release_blocked_reader(path: Path) -> None:
    """Release a reader waiting in ``open()`` on the test FIFO."""

    import stat

    try:
        if not stat.S_ISFIFO(os.lstat(path).st_mode):
            return
        writer = os.open(path, os.O_WRONLY | os.O_NONBLOCK)
    except OSError:
        return  # ENXIO: no reader is waiting, which is the passing case
    os.close(writer)


# --- P3-1: the bounded checkout read -----------------------------------------
#
# Kills, one statement:
#     live_blob = read_bounded_regular_file(
#         repo_path, on_disk, label=relative, max_bytes=len(blob)
#     )
#  -> live_blob = on_disk.read_bytes()
# fifo-*: the mutant blocks in open(); _bounded fails the test after 60 s.
# directory-ledger: the mutant raises IsADirectoryError, which the opener
# reports as "cannot inspect the change: ...", so the reason assertion fails
# at once (no timeout involved).


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="needs named pipes")
@pytest.mark.parametrize(
    ("kind", "relative"),
    [
        ("fifo", DEFAULT_WAIVER_PATH),
        ("fifo", TOOLCHAIN),
        ("directory", DEFAULT_WAIVER_PATH),
    ],
    ids=["fifo-ledger", "fifo-toolchain", "directory-ledger"],
)
def test_wrapper_refuses_a_protected_path_that_is_not_regular_without_blocking(
    world, monkeypatch, kind, relative
):
    repo, corpus, base, _head_ledger = _ledger_repin_checkout(world)
    target = repo / relative
    change_paths = cli._carry_change_paths

    def change_paths_then_swap(*args):
        changed = change_paths(*args)
        # A swap can land after the clean-checkout check.
        target.unlink()
        if kind == "fifo":
            os.mkfifo(target)
        else:
            target.mkdir()
        return changed

    monkeypatch.setattr(cli, "_carry_change_paths", change_paths_then_swap)

    def call():
        # The trust roots are ContextVars; a new thread starts without them.
        with local_corpus_release_verification(TEST_RELEASE_PUBLIC_KEY):
            return cli._open_guard_attestation_carry(
                repo, corpus_path=corpus, base_ref=base, head_ref="HEAD"
            )

    try:
        outcome = _bounded(call)
    finally:
        _release_blocked_reader(target)
    assert isinstance(outcome, tuple), outcome
    carry, report = outcome
    assert carry is None and report["active"] is False, report
    assert report["reason"] == f"{relative} differs from the head commit"


# Kills both of these (each alone):
#   the checkout read -> live_blob = on_disk.read_bytes()
#       (no bounded read is recorded)
#   max_bytes=len(blob) -> max_bytes=_CARRY_MAX_BLOB_BYTES
#       (the recorded bound is 16 MiB, not the head blob's length)
# It pins the argument, not an outcome: a longer read of a longer file is
# refused either way, so only a recorder can see the bound.


def test_wrapper_bounds_each_checkout_read_by_the_head_blob(world, monkeypatch):
    repo, corpus, base, head_ledger = _ledger_repin_checkout(world)
    protected = (TOOLCHAIN, WORKFLOW, DEFAULT_WAIVER_PATH)
    # The checkout is clean here, so each file's length is its head blob's.
    head_sizes = [
        (relative, len((repo / relative).read_bytes())) for relative in protected
    ]
    change_paths = cli._carry_change_paths

    def change_paths_then_grow(*args):
        changed = change_paths(*args)
        # The checkout ledger grows after the clean-checkout check.
        (repo / DEFAULT_WAIVER_PATH).write_bytes(head_ledger + b"#" * 65536)
        return changed

    monkeypatch.setattr(cli, "_carry_change_paths", change_paths_then_grow)
    reads: list[tuple[str, int]] = []
    bounded_read = cli.read_bounded_regular_file

    def recording_read(root, candidate, *, label, max_bytes, **kwargs):
        reads.append((label, max_bytes))
        return bounded_read(root, candidate, label=label, max_bytes=max_bytes, **kwargs)

    monkeypatch.setattr(cli, "read_bounded_regular_file", recording_read)

    with local_corpus_release_verification(TEST_RELEASE_PUBLIC_KEY):
        carry, report = cli._open_guard_attestation_carry(
            repo, corpus_path=corpus, base_ref=base, head_ref="HEAD"
        )

    assert carry is None and report["active"] is False, report
    assert report["reason"] == f"{DEFAULT_WAIVER_PATH} differs from the head commit"
    # Each protected file goes through the bounded reader, capped at the head
    # blob's length: the oversized ledger is refused by size, not read.
    assert [read for read in reads if read[0] in protected] == head_sizes


# --- P3-2 and P3-3: open_guard_carry called directly ---------------------------


def _open_ledger_repin(world, *, changed):
    """``open_guard_carry`` over the blobs of a valid ledger re-pin.

    The base has the old pin and one pending record. The head has the
    new pin and that record active.
    """

    _corpus, old, new, repo, holder = world
    base_ledger, head_ledger = _staged_ledgers(holder["applied_files"][0]["path"])
    trees = {
        "base": {
            WORKFLOW: SWITCH.encode(),
            TOOLCHAIN: _toolchain(old, base_ledger),
            DEFAULT_WAIVER_PATH: base_ledger,
        },
        "head": {
            WORKFLOW: SWITCH.encode(),
            TOOLCHAIN: _toolchain(new, head_ledger),
            DEFAULT_WAIVER_PATH: head_ledger,
        },
    }
    return open_guard_carry(
        repo,
        base_ref="base",
        head_ref="head",
        local_corpus_release=new,
        changed=list(changed),
        git_show=lambda _repo, ref, path: trees[ref].get(path),
    )


# P3-2. Kills:
#     if not pin_changes <= _GUARD_PIN_PATHS or (
#         ledger_changed and _GUARD_TOOLCHAIN_PATH not in pin_changes
#     ):
#  -> if not pin_changes <= _GUARD_PIN_PATHS or (False):
# With the mutant the two refused cases reach the predicate, which approves
# these blobs, and the carry opens: ``carry is None`` fails. The blobs are a
# valid re-pin on purpose, so the scope rule is the only thing that refuses.
# (The wrapper cannot produce this: Git lists the toolchain whenever its blob
# moves. With consistent blobs the mutant is still refused, as
# release-not-moved, and only the reason assertion would catch it.)


@pytest.mark.parametrize(
    ("changed", "admitted"),
    [
        ((TOOLCHAIN, DEFAULT_WAIVER_PATH), True),
        ((TOOLCHAIN, WORKFLOW, DEFAULT_WAIVER_PATH), True),
        ((DEFAULT_WAIVER_PATH,), False),
        ((WORKFLOW, DEFAULT_WAIVER_PATH), False),
    ],
    ids=["pin-and-ledger", "pin-switch-and-ledger", "ledger-only", "switch-and-ledger"],
)
def test_ledger_change_is_in_scope_only_beside_the_toolchain_pin(
    world, changed, admitted
):
    carry, report = _open_ledger_repin(world, changed=changed)
    if admitted:
        assert carry is not None and report["active"] is True, report
        assert report["ledger_transition"] == "admitted"
    else:
        assert carry is None and report["active"] is False, report
        assert report["reason"] == "the change touches files other than the corpus pin"


# P3-3. Kills:
#     report.setdefault("ledger_transition", reason)
#  -> report["ledger_transition"] = reason
# With the mutant the later refusal overwrites "admitted", and the text drops
# the reason from the "inactive" line.


def test_refusal_after_the_ledger_was_admitted_reports_both(world):
    corpus, old, *_rest = world
    (corpus / "releases" / old.name / f"{old.content_sha256}.json").unlink()
    carry, report = _open_ledger_repin(world, changed=(TOOLCHAIN, DEFAULT_WAIVER_PATH))
    assert carry is None and report["active"] is False, report
    assert report["reason"] == f"no release object for the base pin {old.name}"
    assert report["ledger_transition"] == "admitted"
    text = guard_carry_report_text(report)
    assert f"Corpus attestation carry: inactive ({report['reason']})" in text
    assert "Waiver ledger transition: admitted" in text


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
        assert _carry_guard(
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
    _carry_guard(
        repo, corpus_path=tmp_path, base_ref=base, attestation_carry_report=report
    )
    assert seen == [None] and report == {}


def _switch_on_repository(tmp_path):
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / ".axiom").mkdir()
    (repo / WORKFLOW).write_text(SWITCH)
    _git(repo, "add", "-A")
    _git(
        repo, "-c", "user.name=t", "-c", "user.email=t@e", "commit", "-q", "-m", "base"
    )
    return repo, _git(repo, "rev-parse", "HEAD")


def _guard_runs(monkeypatch):
    seen = []
    monkeypatch.setattr(
        cli,
        "_guard_generated_change_issues",
        lambda repo_path, **kwargs: (
            seen.append(carry_module._ACTIVE_GUARD_CARRY.get()) or []
        ),
    )
    return seen


def test_a_switch_that_cannot_be_read_fails_the_guard(tmp_path, monkeypatch):
    # A refused Git read of the switch (the trusted git wrapper refuses a
    # read shape) must look neither like an absent switch nor like an off one.
    repo, base = _switch_on_repository(tmp_path)

    real_git_bytes = cli._rulespec_migration_git_bytes

    def refuse_ls_tree(repo_path, *arguments):
        if "ls-tree" in arguments:
            raise RuntimeError("Cannot inspect RuleSpec Git identity: refused")
        return real_git_bytes(repo_path, *arguments)

    monkeypatch.setattr(cli, "_rulespec_migration_git_bytes", refuse_ls_tree)
    seen = _guard_runs(monkeypatch)
    report: dict = {}
    issues = _carry_guard(
        repo, corpus_path=tmp_path, base_ref=base, attestation_carry_report=report
    )
    assert len(issues) == 1
    assert issues[0].startswith("Attestation carry cannot inspect the checkout:")
    assert "cannot read the switch at the protected base" in issues[0]
    assert seen == []
    assert report["active"] is False and report["switch"] == "unreadable"
    assert report["cannot_inspect"] is True
    assert "inactive" in guard_carry_report_text(report)


def test_a_refused_read_under_an_enabled_switch_fails_the_guard(tmp_path, monkeypatch):
    # The switch reads as on; a later Git read of the change is refused.
    # Before, the carry reported "inactive" and the guard ran without it.
    repo, base = _switch_on_repository(tmp_path)
    real_git_bytes = cli._rulespec_migration_git_bytes

    def refuse_diff_tree(repo_path, *arguments):
        if "diff-tree" in arguments:
            raise RuntimeError("trusted git wrapper refused command: diff-tree")
        return real_git_bytes(repo_path, *arguments)

    monkeypatch.setattr(cli, "_rulespec_migration_git_bytes", refuse_diff_tree)
    seen = _guard_runs(monkeypatch)
    report: dict = {}
    issues = _carry_guard(
        repo, corpus_path=tmp_path, base_ref=base, attestation_carry_report=report
    )
    assert len(issues) == 1
    assert "cannot inspect the change" in issues[0]
    assert "diff-tree" in issues[0]
    assert seen == []
    assert report["switch"] == carry_module.GUARD_SWITCH_ON
    assert report["active"] is False and report["cannot_inspect"] is True


def test_git_that_cannot_start_under_an_enabled_switch_fails_the_guard(
    tmp_path, monkeypatch
):
    repo, base = _switch_on_repository(tmp_path)
    real_git_bytes = cli._rulespec_migration_git_bytes

    def no_git_after_the_switch(repo_path, *arguments):
        if "diff-tree" in arguments:
            raise FileNotFoundError("git")
        return real_git_bytes(repo_path, *arguments)

    monkeypatch.setattr(cli, "_rulespec_migration_git_bytes", no_git_after_the_switch)
    seen = _guard_runs(monkeypatch)
    report: dict = {}
    issues = _carry_guard(
        repo, corpus_path=tmp_path, base_ref=base, attestation_carry_report=report
    )
    assert len(issues) == 1 and "FileNotFoundError" in issues[0]
    assert seen == [] and report["cannot_inspect"] is True


def test_an_error_that_is_not_from_git_leaves_the_carry_inactive(tmp_path, monkeypatch):
    # A RuntimeError subclass from parsing (RecursionError) is no Git
    # refusal: the carry stays inactive and the stricter guard runs.
    repo, base = _switch_on_repository(tmp_path)

    monkeypatch.setattr(
        cli,
        "_carry_change_paths",
        raising(RecursionError("maximum recursion depth exceeded")),
    )
    seen = _guard_runs(monkeypatch)
    report: dict = {}
    assert (
        _carry_guard(
            repo, corpus_path=tmp_path, base_ref=base, attestation_carry_report=report
        )
        == []
    )
    assert seen == [None]
    assert report["active"] is False and "cannot_inspect" not in report


def test_a_repository_config_work_tree_redirect_fails_the_guard(tmp_path):
    # The trusted git wrapper accepts no work-tree option, and -c core.worktree
    # does not override the repository's own value. The defense is the
    # guard's own work-tree check, which refuses before the carry opens; the
    # carry's --show-toplevel check is a second one.
    repo, base = _switch_on_repository(tmp_path)
    elsewhere = tmp_path / "elsewhere"
    _git(repo, "worktree", "add", "-q", "--detach", str(elsewhere), "HEAD")
    _git(repo, "config", "core.worktree", str(elsewhere))
    report: dict = {}
    issues = _carry_guard(
        repo, corpus_path=tmp_path, base_ref=base, attestation_carry_report=report
    )
    assert any("Guard requires a Git working tree" in issue for issue in issues)
    assert report == {}


def test_a_checkout_that_does_not_qualify_still_leaves_the_carry_inactive(
    tmp_path, monkeypatch
):
    # Not a refusal: the checkout differs from the head commit. The carry
    # stays inactive and the guard runs without it, as before.
    repo, base = _switch_on_repository(tmp_path)
    (repo / "untracked.yaml").write_text("x: 1\n")
    seen = _guard_runs(monkeypatch)
    report: dict = {}
    assert (
        _carry_guard(
            repo, corpus_path=tmp_path, base_ref=base, attestation_carry_report=report
        )
        == []
    )
    assert seen == [None]
    assert report["active"] is False and "cannot_inspect" not in report


def test_wrapper_with_base_switch_activates_the_carry(world, monkeypatch):
    corpus, old, new, repo, holder = world
    seen = []
    prepared = _open(world)
    monkeypatch.setattr(
        cli, "_open_guard_attestation_carry", lambda *_a, **_k: prepared
    )
    (repo / "us/m.json").parent.mkdir(parents=True, exist_ok=True)
    for label in ("us/m.json", "us/a.json", "us/b.json"):
        (repo / label).write_text(json.dumps(holder))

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
        _carry_guard(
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
    monkeypatch.setattr(
        cli,
        "_open_guard_attestation_carry",
        lambda *_a, **_k: _open(world, changed=(TOOLCHAIN, "us/x.yaml")),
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
    assert _carry_guard(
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
    _carry_guard(corpus, corpus_path=corpus, base_ref="base", retrospective=True)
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
        base_ledger: bytes | None = None,
        head_ledger: bytes | None = None,
    ):
        from tests.test_cli import TEST_VALIDATION_WAIVER_TEXT, _signed_manifest_payload

        if base_ledger is None:
            base_ledger = TEST_VALIDATION_WAIVER_TEXT.encode()
        corpus = tmp_path / "axiom-corpus"
        citation = "us/statute/26/1"
        _write(corpus, self.SCOPE, [{"citation_path": citation, "body": "words"}])
        old = _release(corpus, "rel-a", [self.SCOPE], OLD)
        repo = tmp_path / "rulespec-us"
        (repo / ".axiom").mkdir(parents=True)
        _git(repo, "init", "-q")
        (repo / DEFAULT_WAIVER_PATH).write_bytes(base_ledger)
        base_waiver = hashlib.sha256(base_ledger).hexdigest()

        def toolchain(release, waiver: str = base_waiver) -> str:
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
                        # Signed under the protected-base ledger: on a re-pin
                        # that changes the ledger the guard keeps that identity
                        # for manifests.
                        "validation_waiver_set_sha256": base_waiver,
                    }
                )
            )
            + "\n"
        )
        manifest.chmod(0o644)
        if before_base is not None:
            before_base(repo)
        base = self._commit(repo, "base")
        if new_body != "words":
            _write(corpus, self.SCOPE, [{"citation_path": citation, "body": new_body}])
        new = _release(corpus, "rel-b", [self.SCOPE], NEW)
        if head_ledger is None:
            (repo / TOOLCHAIN).write_text(toolchain(new))
        else:
            (repo / DEFAULT_WAIVER_PATH).write_bytes(head_ledger)
            (repo / TOOLCHAIN).write_text(
                toolchain(new, hashlib.sha256(head_ledger).hexdigest())
            )
        if with_pin is not None:
            with_pin(repo)
        self._commit(repo, "re-pin")
        return repo, corpus, base

    def _guard(self, repo, corpus, base, report=None):
        return _carry_guard(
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

    # What `--all` says about the file of a manifest that it refuses.
    UNVERIFIED = (
        ".axiom/encoding-manifests/us/statutes/26/1.json could not be verified, "
        "so us/statutes/26/1.yaml has no verified manifest"
    )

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
        assert [i for i in unwrapped if i not in issues] == [
            *self._identity(unwrapped),
            self.UNVERIFIED,
        ]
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

    @pytest.mark.parametrize(
        "second",
        [
            None,
            "{}",
            '{"applied_files": [{"path": "us/statutes/26/2.yaml"}]}',
            "signed-old-schema",
        ],
        ids=[
            "one-file",
            "empty-second-manifest",
            "claiming-second-manifest",
            "signed-old-schema-second-manifest",
        ],
    )
    def test_a_staged_re_pin_allowance_can_name_every_issue(self, tmp_path, second):
        """`--all` names the files of the stale manifest; a record can list them.

        With ``second`` the manifest covers a second file, and a broken
        manifest stands at the position of that file.
        """

        from tests.test_cli import (
            TEST_APPLY_SIGNING_BROKER,
            _signed_manifest_payload,
        )

        path = ".axiom/encoding-manifests/us/statutes/26/1.json"

        def cover_second(repo):
            if second is None:
                return
            rule = repo / "us/statutes/26/2.yaml"
            rule.write_bytes((repo / "us/statutes/26/1.yaml").read_bytes())
            payload = json.loads((repo / path).read_bytes())
            del payload["signature"]
            payload["applied_files"].append(
                {
                    "path": "us/statutes/26/2.yaml",
                    "sha256": hashlib.sha256(rule.read_bytes()).hexdigest(),
                }
            )
            (repo / path).write_text(json.dumps(_signed_manifest_payload(payload)))
            broken = repo / path.replace("1.json", "2.json")
            text = second
            if second == "signed-old-schema":
                old = {"schema_version": "axiom-encode/applied-rulespec/v1"}
                old["applied_files"] = [
                    {"path": "us/statutes/26/2.yaml", "sha256": "0" * 64}
                ]
                cli._sign_applied_encoding_manifest(old, TEST_APPLY_SIGNING_BROKER)
                text = json.dumps(old)
            broken.write_text(text)
            broken.chmod(0o644)

        repo, corpus, base = self._build(
            tmp_path, switch=False, new_body="changed", before_base=cover_second
        )
        issues = [str(issue) for issue in self._guard(repo, corpus, base)]
        # The broken manifest stands at the base too: its issue is not new.
        issues = [i for i in issues if "2.json is not an encoder apply" not in i]
        assert self.UNVERIFIED in issues
        raw = (repo / path).read_bytes()
        records = allowance_file(
            allowance_record(
                module="us/statutes/26/1.yaml",
                manifest=path,
                manifest_sha256=hashlib.sha256(raw).hexdigest(),
                issue_fingerprints=[
                    repin_allowance.guard_issue_fingerprint(i) for i in issues
                ],
            )
        )
        admission = repin_allowance.admit(
            base_allowances=records,
            head_allowances=records,
            base_toolchain=allowance_toolchain(("release-a", "a" * 64)),
            head_toolchain=allowance_toolchain(("release-b", "b" * 64)),
            changed_files=sorted(repin_allowance.REPIN_PATHS),
            added_issues=issues,
            today=date(2026, 12, 11),
            head_manifests={path: raw},
            allowed_record_sha256s=[hashlib.sha256(records).hexdigest()],
        )
        assert admission.refused == () and set(admission.admitted) == set(issues)

    def test_change_beyond_the_pin_keeps_today_s_refusal(self, tmp_path):
        repo, corpus, base = self._build(tmp_path, switch=True)
        (repo / "notes.txt").write_text("x\n")
        self._commit(repo, "extra")
        report: dict = {}
        issues = self._guard(repo, corpus, base, report)
        assert report["active"] is False
        assert len(self._identity(issues)) == 5

    # The unwrapped guard tests cover the digest mutations, and the wrapper's
    # activate case covers deleting the admitted label. This fixture runs the
    # guard's ledger transition with the carry active.
    def test_ledger_consumption_beside_the_pin_is_carried(self, tmp_path):
        base_ledger, head_ledger = _staged_ledgers("us/statutes/26/1.yaml")
        repo, corpus, base = self._build(
            tmp_path, switch=True, base_ledger=base_ledger, head_ledger=head_ledger
        )
        report: dict = {}
        issues = self._guard(repo, corpus, base, report)
        unwrapped = cli._guard_generated_change_issues(
            repo, corpus_path=corpus, base_ref=base, all_files=True
        )
        # Without the carry only release identity refuses: the guard's re-pin
        # branch accepts the transition, and the manifest carries the
        # protected-base ledger digest it was signed under.
        assert len(self._identity(unwrapped)) == 5
        assert unwrapped == [*self._identity(unwrapped), self.UNVERIFIED]
        assert issues == []
        assert report["active"] is True and report["guard_passed"] is True
        assert report["ledger_transition"] == "admitted"
        assert report["carried"] == [".axiom/encoding-manifests/us/statutes/26/1.json"]
        assert "Waiver ledger transition: admitted" in guard_carry_report_text(report)

    def test_invalid_ledger_beside_the_pin_keeps_the_refusal(self, tmp_path):
        from axiom_encode.checks import ValidationIssue

        base_ledger, head_ledger = _staged_ledgers("us/statutes/26/1.yaml")
        repo, corpus, base = self._build(
            tmp_path,
            switch=True,
            base_ledger=base_ledger,
            # Activated, but with another owner: not the exact pending record.
            head_ledger=head_ledger.replace(b"@reviewer", b"@another"),
        )
        report: dict = {}
        issues = self._guard(repo, corpus, base, report)
        check = "validation-waivers:corpus-release-repin/invalid-consumption"
        (issue,) = issues
        assert isinstance(issue, ValidationIssue)
        assert issue.check == check
        assert issue.startswith("RuleSpec corpus release re-pin is invalid: ")
        # The same single issue with or without the carry.
        assert issues == cli._guard_generated_change_issues(
            repo, corpus_path=corpus, base_ref=base, all_files=True
        )
        assert report["active"] is False
        assert check in report["reason"]
        assert report["ledger_transition"] == report["reason"]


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
    test_ledger_consumption_beside_the_pin_is_carried = None
    test_invalid_ledger_beside_the_pin_keeps_the_refusal = None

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

    def test_p1_2_unparseable_switch_is_off_and_the_guard_unchanged(self, tmp_path):
        nested = "[" * 1000 + "]" * 1000
        repo, corpus, base = self._build(
            tmp_path,
            switch=False,
            workflow_extra=f'corpus_attestation_carry = "{GUARD_SWITCH_ON}"\n'
            f"unused = {nested}\n",
        )
        report: dict = {}
        issues = self._guard(repo, corpus, base, report)
        assert report == {}  # P3-1: only a parsed switch counts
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
        (b"\xff corpus_attestation_carry", "off"),
        (b"corpus_attestation_carry = " + b"[" * 1000 + b"]" * 1000, "off"),
        (
            b"[workflow_toolchain]\ncorpus_attestation_carry = 'verified-carry'\n"
            + b"#" * 70000,
            "off",
        ),
        (SWITCH.encode(), "on"),
    ],
)
def test_p1_2_switch_state_never_raises(raw, state):
    assert carry_module.guard_carry_switch_state(raw) == state


def test_p2_3_wrapper_moves_a_carried_manifest_with_another_issue(world, monkeypatch):
    corpus, old, new, repo, holder = world
    prepared = _open(world)
    monkeypatch.setattr(
        cli, "_open_guard_attestation_carry", lambda *_a, **_k: prepared
    )
    (repo / "us/m.json").parent.mkdir(parents=True, exist_ok=True)
    for label in ("us/m.json", "us/a.json", "us/b.json"):
        (repo / label).write_text(json.dumps(holder))

    def inner(repo_path, **kwargs):
        for label in ("us/a.json", "us/b.json"):
            assert guard_carry_accepts(
                holder["source_attestation"], holder, manifest_label=label
            )
        return ["us/a.json validation_waiver_set_sha256 does not match"]

    monkeypatch.setattr(cli, "_guard_generated_change_issues", inner)
    report: dict = {}
    _carry_guard(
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


class TestReviewR2(TestGuardEndToEnd):
    """Re-review of #2452 at 4d2be2d6f: the proof is about Git objects, the
    guard reads the filesystem; nothing outside the proven change may carry."""

    test_switch_off_keeps_the_five_identity_issues = None
    test_switch_on_carries_the_unchanged_manifest = None
    test_switch_on_refuses_a_changed_unit = None
    test_change_beyond_the_pin_keeps_today_s_refusal = None
    test_ledger_consumption_beside_the_pin_is_carried = None
    test_invalid_ledger_beside_the_pin_keeps_the_refusal = None

    def _manifest(self, repo, old, citation, rel):
        from tests.test_cli import _signed_manifest_payload

        unit = resolve_corpus_source_unit(citation, old)
        att = dict(unit.source_attestation)
        att["generation_input_sha256"] = att["resolved_text_sha256"]
        att["rulespec_root"] = "rulespec-us/us"
        rule = repo / f"us/statutes/26/{rel}.yaml"
        rule.parent.mkdir(parents=True, exist_ok=True)
        rule.write_text(
            "format: rulespec/v1\nmodule:\n  source_verification:\n"
            f"    corpus_citation_path: {citation}\n"
            f"    source_sha256: {att['source_sha256']}\nrules: []\n"
        )
        m = repo / f".axiom/encoding-manifests/us/statutes/26/{rel}.json"
        m.parent.mkdir(parents=True, exist_ok=True)
        m.write_text(
            json.dumps(
                _signed_manifest_payload(
                    {
                        "schema_version": cli.APPLIED_ENCODING_MANIFEST_SCHEMA,
                        "backend": "codex",
                        "source_attestation": att,
                        "applied_files": [
                            {
                                "path": f"us/statutes/26/{rel}.yaml",
                                "sha256": hashlib.sha256(rule.read_bytes()).hexdigest(),
                            }
                        ],
                    }
                )
            )
            + "\n"
        )
        return m

    def _world(self, tmp_path):
        from tests.test_cli import TEST_VALIDATION_WAIVER_TEXT

        corpus = tmp_path / "axiom-corpus"
        rows = [
            {"citation_path": "us/statute/26/1", "body": "words"},
            {"citation_path": "us/statute/26/2", "body": "more"},
        ]
        _write(corpus, self.SCOPE, rows)
        old = _release(corpus, "rel-a", [self.SCOPE], OLD)
        repo = tmp_path / "rulespec-us"
        (repo / ".axiom").mkdir(parents=True)
        _git(repo, "init", "-q")
        (repo / "known-validation-gaps.yaml").write_text(TEST_VALIDATION_WAIVER_TEXT)
        waiver = hashlib.sha256(TEST_VALIDATION_WAIVER_TEXT.encode()).hexdigest()

        def tc(r):
            return (
                "[toolchain]\n"
                f'axiom_corpus_release = "{r.name}"\n'
                f'axiom_corpus_release_content_sha256 = "{r.content_sha256}"\n'
                f'validation_waiver_set_sha256 = "{waiver}"\n'
            )

        (repo / TOOLCHAIN).write_text(tc(old))
        (repo / WORKFLOW).write_text(
            '[workflow_toolchain]\naxiom_encode_ref = "'
            + "a" * 40
            + f'"\ncorpus_attestation_carry = "{GUARD_SWITCH_ON}"\n'
        )
        self._manifest(repo, old, "us/statute/26/1", "1")
        base = self._commit(repo, "base")
        new = _release(corpus, "rel-b", [self.SCOPE], NEW)
        (repo / TOOLCHAIN).write_text(tc(new))
        h2 = self._commit(repo, "re-pin")
        return repo, corpus, base, h2, old

    def _both(self, repo, corpus, base, head_ref="HEAD"):
        report: dict = {}
        wrapped = _carry_guard(
            repo,
            corpus_path=corpus,
            base_ref=base,
            head_ref=head_ref,
            all_files=True,
            attestation_carry_report=report,
        )
        unwrapped = cli._guard_generated_change_issues(
            repo, corpus_path=corpus, base_ref=base, head_ref=head_ref, all_files=True
        )
        return wrapped, unwrapped, report

    def _second_identity(self, issues):
        return [
            i for i in issues if "us/statutes/26/2.json" in i and "does not match" in i
        ]

    def test_control_the_pinned_manifest_carries(self, tmp_path):
        repo, corpus, base, _h2, _old = self._world(tmp_path)
        wrapped, unwrapped, report = self._both(repo, corpus, base)
        assert report["active"] is True
        assert report["carried"] == [".axiom/encoding-manifests/us/statutes/26/1.json"]
        assert len(self._identity(unwrapped)) == 5 and self._identity(wrapped) == []

    def test_p1_a_head_ref_other_than_head_refuses_the_carry(self, tmp_path):
        repo, corpus, base, h2, old = self._world(tmp_path)
        self._manifest(repo, old, "us/statute/26/2", "2")
        self._commit(repo, "extra manifest attested to A")
        wrapped, unwrapped, report = self._both(repo, corpus, base, head_ref=h2)
        assert report["active"] is False
        assert "not the checked-out HEAD" in report["reason"]
        assert wrapped == unwrapped

    def test_p1_b_ignored_untracked_manifest_refuses_the_carry(self, tmp_path):
        repo, corpus, base, _h2, old = self._world(tmp_path)
        self._manifest(repo, old, "us/statute/26/2", "2")
        (repo / ".git/info/exclude").write_text(
            "us/statutes/26/2.yaml\n.axiom/encoding-manifests/us/statutes/26/2.json\n"
        )
        assert _git(repo, "status", "--porcelain") == ""
        wrapped, unwrapped, report = self._both(repo, corpus, base)
        assert report["active"] is False
        assert "untracked or ignored" in report["reason"]
        assert wrapped == unwrapped

    def test_p1_b_gitignored_manifest_refuses_the_carry(self, tmp_path):
        repo, corpus, base, _h2, old = self._world(tmp_path)
        self._manifest(repo, old, "us/statute/26/2", "2")
        (repo / ".gitignore").write_text("2.yaml\n2.json\n.gitignore\n")
        wrapped, unwrapped, report = self._both(repo, corpus, base)
        assert report["active"] is False
        assert wrapped == unwrapped

    def test_p1_b_ignored_nested_repository_refuses_the_carry(self, tmp_path):
        # Git lists a nested repository as "vendor/" and none of its files.
        repo, corpus, base, _h2, _old = self._world(tmp_path)
        nested = repo / "vendor"
        nested.mkdir()
        _git(nested, "init", "-q")
        (nested / "2.json").write_text("{}\n")
        (repo / ".gitignore").write_text("vendor/\n.gitignore\n")
        wrapped, unwrapped, report = self._both(repo, corpus, base)
        assert report["active"] is False
        assert "vendor/" in report["reason"]
        assert wrapped == unwrapped

    def test_p1_b_core_worktree_redirect_refuses_the_carry(self, tmp_path):
        repo, corpus, base, _h2, old = self._world(tmp_path)
        clean = tmp_path / "clean"
        _git(repo, "worktree", "add", "-q", "--detach", str(clean), "HEAD")
        self._manifest(repo, old, "us/statute/26/2", "2")
        _git(repo, "config", "core.worktree", str(clean))
        wrapped, unwrapped, report = self._both(repo, corpus, base)
        assert not report.get("active")
        assert self._second_identity(wrapped) == self._second_identity(unwrapped)
        assert ".axiom/encoding-manifests/us/statutes/26/2.json" not in report.get(
            "carried", []
        )

    def test_p1_b_replace_ref_does_not_hide_a_change(self, tmp_path):
        repo, corpus, base, h2, old = self._world(tmp_path)
        self._manifest(repo, old, "us/statute/26/2", "2")
        h3 = self._commit(repo, "extra")
        _git(repo, "replace", h3, h2)
        wrapped, unwrapped, report = self._both(repo, corpus, base)
        assert report["active"] is False
        assert wrapped == unwrapped

    def test_include_if_config_cannot_weaken_the_reader(self, tmp_path):
        repo, corpus, base, _h2, old = self._world(tmp_path)
        evil = tmp_path / "evil.gitconfig"
        evil.write_text(
            "[diff]\n\tignoreSubmodules = all\n[status]\n\tshowUntrackedFiles = no\n"
            f"[core]\n\tworktree = {tmp_path / 'elsewhere'}\n\texcludesFile = {tmp_path / 'ex'}\n"
        )
        (tmp_path / "ex").write_text("*\n")
        (tmp_path / "elsewhere").mkdir()
        _git(repo, "config", f"includeIf.gitdir:{repo}/.git.path", str(evil))
        self._manifest(repo, old, "us/statute/26/2", "2")
        head = _git(repo, "rev-parse", "HEAD")
        with pytest.raises(ValueError):
            cli._carry_change_paths(repo, base, head)
        wrapped, unwrapped, report = self._both(repo, corpus, base)
        assert report["active"] is False
        assert wrapped == unwrapped

    def test_head_tree_binding_refuses_a_manifest_that_is_not_the_head_blob(
        self, tmp_path
    ):
        repo, corpus, base, _h2, _old = self._world(tmp_path)
        carry, report = None, None
        prepared = cli._open_guard_attestation_carry(
            repo, corpus_path=corpus, base_ref=base, head_ref="HEAD"
        )
        carry, report = prepared
        assert carry is not None
        label = ".axiom/encoding-manifests/us/statutes/26/1.json"
        holder = json.loads((repo / label).read_text())
        real = carry.head_blob
        carry.head_blob = lambda path: b"other" if path == label else real(path)
        with active_guard_carry(carry):
            assert not guard_carry_accepts(
                holder["source_attestation"], holder, manifest_label=label
            )
        assert report["refused"][label] == carry_module.HEAD_TREE_MISMATCH
        carry.head_blob = lambda path: None if path.endswith(".yaml") else real(path)
        with active_guard_carry(carry):
            assert not guard_carry_accepts(
                holder["source_attestation"], holder, manifest_label=label
            )

    # P3 --------------------------------------------------------------------

    def test_p3_2_oversize_switch_blob_is_not_read(self, tmp_path, monkeypatch):
        repo, corpus, base, _h2, _old = self._world(tmp_path)
        _git(repo, "checkout", "-q", base)
        (repo / WORKFLOW).write_text((repo / WORKFLOW).read_text() + "# pad\n" * 20000)
        big_base = self._commit(repo, "big switch")
        calls = []
        real = cli._carry_git
        monkeypatch.setattr(
            cli, "_carry_git", lambda r, *a: calls.append(a) or real(r, *a)
        )
        report: dict = {}
        _carry_guard(
            repo, corpus_path=corpus, base_ref=big_base, attestation_carry_report=report
        )
        assert report == {}
        assert not any(call[0] == "cat-file" for call in calls)

    def test_p3_4_other_callers_never_open_the_carry(self, tmp_path, monkeypatch):
        repo, corpus, base, _h2, _old = self._world(tmp_path)

        opened = []
        monkeypatch.setattr(
            cli,
            "_open_guard_attestation_carry",
            lambda *_a, **_k: opened.append(1) or (None, None),
        )
        cli.guard_generated_change_issues(repo, corpus_path=corpus, base_ref=base)
        assert opened == []
        _carry_guard(repo, corpus_path=corpus, base_ref=base)
        assert opened == [1]
        source = __import__("inspect").getsource(
            cli._ensure_no_unmanifested_preexisting_rulespec_changes
        )
        assert "allow_attestation_carry" not in source

    # Switch-off differential: the reviewer's 17 cases ----------------------

    @pytest.mark.parametrize(
        "case",
        [
            "bare",
            "shallow",
            "detached",
            "toolchain_dir",
            "toolchain_symlink",
            "toolchain_missing",
            "workflow_non_utf8",
            "workflow_dir",
            "tree_ref",
            "tag_ref",
            "msg_ref",
            "reflog_ref",
            "big_comment_key",
            "nonutf8_key",
            "worktree_missing",
            "head_none",
            "replace_ref",
        ],
    )
    def test_switch_off_differential_more_cases(self, tmp_path, case):
        import subprocess

        repo, corpus, base, h2, old = self._world(tmp_path)
        _git(repo, "checkout", "-q", base)
        (repo / WORKFLOW).write_text(
            '[workflow_toolchain]\naxiom_encode_ref = "' + "a" * 40 + '"\n'
        )
        base = self._commit(repo, "base-off")
        _git(repo, "checkout", "-q", h2, "--", TOOLCHAIN)
        h2 = self._commit(repo, "pin")
        head_ref = "HEAD"
        base_ref = base
        target = repo
        if case == "bare":
            target = tmp_path / "bare.git"
            _git(tmp_path, "clone", "-q", "--bare", str(repo), str(target))
        elif case == "shallow":
            target = tmp_path / "shallow"
            subprocess.run(
                ["git", "clone", "-q", "--depth", "1", f"file://{repo}", str(target)],
                check=True,
            )
        elif case == "detached":
            _git(repo, "checkout", "-q", "--detach", "HEAD")
        elif case == "toolchain_dir":
            (repo / TOOLCHAIN).unlink()
            (repo / TOOLCHAIN).mkdir()
        elif case == "toolchain_symlink":
            (repo / TOOLCHAIN).rename(repo / ".axiom/t2.toml")
            (repo / TOOLCHAIN).symlink_to("t2.toml")
        elif case == "toolchain_missing":
            (repo / TOOLCHAIN).unlink()
        elif case in (
            "workflow_non_utf8",
            "big_comment_key",
            "nonutf8_key",
            "workflow_dir",
        ):
            _git(repo, "checkout", "-q", base)
            if case == "workflow_non_utf8":
                (repo / WORKFLOW).write_bytes(b"\xff\xfe junk")
            elif case == "big_comment_key":
                (repo / WORKFLOW).write_text(
                    '[workflow_toolchain]\naxiom_encode_ref = "'
                    + "a" * 40
                    + '"\n# corpus_attestation_carry is not used here\n'
                    + "#" * 70000
                    + "\n"
                )
            elif case == "nonutf8_key":
                (repo / WORKFLOW).write_bytes(
                    b"[workflow_toolchain]\n# corpus_attestation_carry \xff\n"
                )
            else:
                (repo / WORKFLOW).unlink()
                (repo / WORKFLOW).mkdir()
                (repo / WORKFLOW / "x").write_text("x")
            base_ref = self._commit(repo, "base-variant")
            _git(repo, "checkout", "-q", h2, "--", TOOLCHAIN)
            self._commit(repo, "pin2")
        elif case == "tree_ref":
            base_ref = base + "^{tree}"
        elif case == "tag_ref":
            _git(
                repo,
                "-c",
                "user.name=t",
                "-c",
                "user.email=t@e",
                "tag",
                "-a",
                "-m",
                "t",
                "basetag",
                base,
            )
            base_ref = "basetag"
        elif case == "msg_ref":
            base_ref = ":/base-off"
        elif case == "reflog_ref":
            base_ref = "HEAD@{1}"
        elif case == "worktree_missing":
            target = tmp_path / "nope"
        elif case == "head_none":
            head_ref = None
        elif case == "replace_ref":
            _git(repo, "replace", h2, base)
        report: dict = {}
        wrapped = TestReviewR1._outcome(
            _carry_guard,
            target,
            corpus_path=corpus,
            base_ref=base_ref,
            head_ref=head_ref,
            all_files=True,
            attestation_carry_report=report,
        )
        unwrapped = TestReviewR1._outcome(
            cli._guard_generated_change_issues,
            target,
            corpus_path=corpus,
            base_ref=base_ref,
            head_ref=head_ref,
            all_files=True,
        )
        assert wrapped == unwrapped
        assert report == {}


def test_p3_3_issue_about_an_applied_file_moves_the_manifest():
    report = {"carried": ["m.json", "n.json"], "refused": {}}
    carry_module.settle_guard_carry_report(
        report,
        ["us/a.yaml is not bound by a signed manifest", "us/ab.yaml x"],
        {"m.json": ("us/a.yaml",), "n.json": ("us/b.yaml",)},
    )
    assert report["carried"] == ["n.json"]
    assert report["carried_with_other_issues"] == ["m.json"]
    assert report["guard_passed"] is False


def test_deeply_nested_manifest_is_refused_not_a_crash(world):
    *_rest, holder = world
    carry, report = _open(world)
    deep: dict = {}
    node = deep
    for _ in range(500):
        node["x"] = {}
        node = node["x"]
    nested = {**holder, "notes": deep}
    assert _accepts(carry, nested, "deep.json") is False
    assert report["refused"]["deep.json"] == carry_module.EMBEDDED_ATTESTATION


class TestSkipWorktree(TestReviewR2):
    """skip-worktree hides a changed tracked file from git status."""

    test_control_the_pinned_manifest_carries = None
    test_p1_a_head_ref_other_than_head_refuses_the_carry = None
    test_p1_b_ignored_untracked_manifest_refuses_the_carry = None
    test_p1_b_gitignored_manifest_refuses_the_carry = None
    test_p1_b_core_worktree_redirect_refuses_the_carry = None
    test_p1_b_ignored_nested_repository_refuses_the_carry = None
    test_p1_b_replace_ref_does_not_hide_a_change = None
    test_include_if_config_cannot_weaken_the_reader = None
    test_head_tree_binding_refuses_a_manifest_that_is_not_the_head_blob = None
    test_p3_2_oversize_switch_blob_is_not_read = None
    test_p3_4_other_callers_never_open_the_carry = None
    test_switch_off_differential_more_cases = None

    def test_manifest_hidden_by_skip_worktree_is_not_carried(self, tmp_path):
        repo, corpus, base, _h2, old = self._world(tmp_path)
        label = ".axiom/encoding-manifests/us/statutes/26/1.json"
        # Re-sign the manifest on disk for another module text, hidden from status.
        _git(repo, "update-index", "--skip-worktree", label, "us/statutes/26/1.yaml")
        self._manifest(repo, old, "us/statute/26/2", "1")
        assert _git(repo, "status", "--porcelain") == ""
        wrapped, unwrapped, report = self._both(repo, corpus, base)
        assert report["active"] is False
        assert "index flag hides a file" in report["reason"]
        assert wrapped == unwrapped

    def test_toolchain_hidden_by_skip_worktree_refuses_the_carry(self, tmp_path):
        repo, corpus, base, _h2, _old = self._world(tmp_path)
        _git(repo, "update-index", "--skip-worktree", WORKFLOW)
        (repo / WORKFLOW).write_text((repo / WORKFLOW).read_text() + "# local\n")
        assert _git(repo, "status", "--porcelain") == ""
        wrapped, unwrapped, report = self._both(repo, corpus, base)
        assert report["active"] is False
        assert "index flag hides a file" in report["reason"]
        assert wrapped == unwrapped

    def test_p3_1_assume_unchanged_refuses_the_carry(self, tmp_path):
        repo, corpus, base, _h2, _old = self._world(tmp_path)
        _git(repo, "update-index", "--assume-unchanged", "us/statutes/26/1.yaml")
        wrapped, unwrapped, report = self._both(repo, corpus, base)
        assert report["active"] is False
        assert "index flag hides a file" in report["reason"]
        assert wrapped == unwrapped

    def test_p3_1_sparse_checkout_refuses_the_carry(self, tmp_path):
        repo, corpus, base, _h2, _old = self._world(tmp_path)
        _git(repo, "config", "core.sparseCheckout", "true")
        wrapped, unwrapped, report = self._both(repo, corpus, base)
        assert report["active"] is False
        assert "sparse checkout" in report["reason"]
        assert wrapped == unwrapped

    def test_p3_4_text_says_what_carried_means(self, tmp_path):
        repo, corpus, base, _h2, _old = self._world(tmp_path)
        _wrapped, _unwrapped, report = self._both(repo, corpus, base)
        assert report["carried_meaning"] == carry_module.CARRIED_MEANING
        text = guard_carry_report_text(report)
        expected = "yes" if report["guard_passed"] else "no"
        assert f"Guard passed: {expected}" in text
        failed = dict(report, guard_passed=False)
        assert "Guard passed: no" in guard_carry_report_text(failed)
        assert "not a statement that the manifest is valid" in text


def test_deleted_entry_present_in_the_head_tree_is_refused(world):
    *_rest, repo, holder = world
    carry, report = _open(world)
    (repo / "us/statutes/7/old.yaml").write_text("format: rulespec/v1\n")
    holder = {
        **holder,
        "applied_files": [
            *holder["applied_files"],
            {"path": "us/statutes/7/old.yaml", "deleted": True},
        ],
    }
    assert _accepts(carry, holder, "d.json") is False
    assert report["refused"]["d.json"] == carry_module.HEAD_TREE_MISMATCH


def test_p3_3_binding_uses_the_hash_of_the_parsed_bytes(world):
    *_rest, holder = world
    carry, report = _open(world)
    raw = json.dumps(holder).encode()
    (carry.repo_root / "p.json").write_bytes(raw)
    with active_guard_carry(carry):
        assert guard_carry_accepts(
            holder["source_attestation"],
            holder,
            manifest_label="p.json",
            manifest_sha256=hashlib.sha256(raw).hexdigest(),
        )
        # The guard parsed other bytes than the head blob: refused, even
        # though the file on disk equals the head blob.
        assert not guard_carry_accepts(
            holder["source_attestation"],
            holder,
            manifest_label="p.json",
            manifest_sha256="0" * 64,
        )
    assert report["refused"]["p.json"] == carry_module.HEAD_TREE_MISMATCH


def test_p3_2_imported_module_that_is_not_the_head_blob_is_refused(world):
    *_rest, repo, holder = world
    imported = repo / "us/statutes/9/1.yaml"
    imported.parent.mkdir(parents=True, exist_ok=True)
    imported.write_text("format: rulespec/v1\nmodule:\n  summary: x\nrules: []\n")
    module = repo / holder["applied_files"][0]["path"]
    raw = module.read_bytes().replace(
        b"format: rulespec/v1\n",
        b"format: rulespec/v1\nimports:\n- statutes/9/1#x\n",
        1,
    )
    module.write_bytes(raw)
    holder["applied_files"][0]["sha256"] = hashlib.sha256(raw).hexdigest()
    carry, report = _open(world)
    assert _accepts(carry, holder, "i.json") is True  # control: head = disk
    real = carry.head_blob
    carry.head_blob = lambda path: (
        b"other" if path == "us/statutes/9/1.yaml" else real(path)
    )
    assert _accepts(carry, holder, "j.json") is False
    assert report["refused"]["j.json"] == carry_module.HEAD_TREE_MISMATCH


def test_guard_passes_the_derived_probe_paths(world, monkeypatch):
    *_rest, holder = world
    carry, report = _open(world)
    # B adds a row at this path; A has none: the probe must refuse the carry.
    monkeypatch.setattr(
        carry_module,
        "_derived_requested_paths",
        lambda citations, rules_file: {"us/statute/7/2016"},
    )
    assert _accepts(carry, holder, "probe.json") is False
    assert report["refused"]["probe.json"] == CarryStatus.CONTEXT_CHANGED.value


def test_guard_site_passes_the_parsed_manifest_hash():
    import inspect

    source = inspect.getsource(cli._load_verified_applied_encoding_manifest_payload)
    call = source[source.index("_attestation_carry.guard_carry_accepts(") :]
    call = call[: call.index("):")]
    assert "manifest_sha256=manifest_sha256" in call


def test_the_guard_names_an_added_act_that_it_left_out(world):
    corpus, _old, new, repo, holder = world
    title = ("us", "statute", "2026-01-03-title-7")
    other = {"citation_path": "us/statute/7/2015", "body": "s"}
    _write(corpus, title, [{"citation_path": CITATION, "body": "unit words"}, other])
    old = _release(corpus, "rel-title", [title], OLD)
    holder["source_attestation"] = _attestation(old)
    world = (corpus, old, new, repo, holder)
    act = ("us", "statute", "2026-02-03-act-section-2")
    citation = "us/statute/public-law/119-99-section-2"
    metadata = {
        "document_type": "amendment_act",
        "amendment_target": "us/statute/7/2015",
    }
    body = "Section 6 of the Example Act (7 U.S.C. 2015) is repealed."
    row = {"citation_path": citation, "body": body, "metadata": metadata}
    _write(corpus, act, [row])
    carry, report = _carry_to(world, [title])
    assert _accepts(carry, holder) is True, report
    assert "left_out_added_acts" not in report
    carry, report = _carry_to(world, [title, act])
    assert _accepts(carry, holder) is True, report
    assert report["left_out_added_acts"] == {"m.json": [citation]}
    line = f"- added act left out of the comparison {citation}: m.json"
    assert line in guard_carry_report_text(report).splitlines()
    # A manifest that names neither pin is not carried, only compared.
    older = {**holder["source_attestation"], "corpus_release": "rel-older"}
    with active_guard_carry(carry):
        assert guard_pin_move_issues(older, holder, manifest_label="n.json") == []
    assert report["left_out_added_acts"]["n.json"] == [citation]
    assert report["carried"] == ["m.json"]
    line = f"- added act left out of the comparison {citation}: n.json"
    assert line in guard_carry_report_text(report).splitlines()
