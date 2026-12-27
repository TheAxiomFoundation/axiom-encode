"""Guard carry of an attestation to an earlier release of the base pin's line.

A manifest that was carried across an earlier pin move still names the
release it was signed on. The guard admits it only with a signed object of
that release, signed before the base pin, a selector lineage proven from the
commit the base pin signs, and a manifest the protected base already holds
byte for byte. Each refusal below keeps today's issues.
"""

from __future__ import annotations

import hashlib
import json
from base64 import b64encode
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode import corpus_attestation_carry as carry_module
from axiom_encode.corpus_attestation_carry import (
    GUARD_CARRY_PINS_DIFFER,
    GUARD_SWITCH_ON,
    MAX_EARLIER_RELEASES,
    CarryStatus,
    active_guard_carry,
    guard_carry_accepts,
    guard_carry_report_text,
    open_guard_carry,
)
from axiom_encode.corpus_resolver import LocalCorpusRelease
from axiom_encode.corpus_selector_lineage import (
    MAX_EDGES,
    LineageError,
    prove_earlier_release,
    selector_sha256,
)
from axiom_encode.harness.evals import resolve_corpus_source_unit
from axiom_encode.validation_waivers import DEFAULT_WAIVER_PATH
from tests import release_object_fixtures as fixtures
from tests.release_object_fixtures import (
    TEST_RELEASE_PUBLIC_KEY,
    write_test_release_object,
)
from tests.test_corpus_attestation_carry_guard import (
    SWITCH,
    TOOLCHAIN,
    WORKFLOW,
    _attestation,
    _carry_guard,
    _filesystem_head,
    _git,
    _module,
    _toolchain,
    _write,
)

UNIT = ("us", "statute", "2026-01-01-unit")
CITATION = "us/statute/7/2014/e"
EARLIER, OLD, NEW = (
    "2026-06-01T00:00:00Z",
    "2026-07-01T00:00:00Z",
    "2026-07-10T00:00:00Z",
)
COMMIT = "c" * 40
LABEL = ".axiom/encoding-manifests/us/statutes/7/2014.json"


def _selector(name: str, scopes, description: str = "") -> bytes:
    return json.dumps(
        {
            "name": name,
            "description": description,
            "scopes": [
                {"jurisdiction": j, "document_class": d, "version": v}
                for j, d, v in scopes
            ],
        }
    ).encode()


def _local(corpus: Path, name: str, scopes, created_at: str, commit: str = COMMIT):
    digest = write_test_release_object(
        corpus, name, list(scopes), created_at=created_at, git_commit=commit
    )
    return LocalCorpusRelease(corpus, name, digest, TEST_RELEASE_PUBLIC_KEY)


# --- the lineage proof ------------------------------------------------------


def _chain(*names: str, extra: dict[str, bytes] | None = None):
    """Selector files where each name declares the next as its predecessor."""

    files = {}
    for index, name in enumerate(names):
        nxt = names[index + 1] if index + 1 < len(names) else None
        text = f"Successor to {nxt} on the pin line." if nxt else "First cut."
        files[f"manifests/releases/{name}.json"] = _selector(name, [UNIT], text)
    files.update(extra or {})
    return files


def _prove(files, base="rel-a", earlier="rel-r", commit=COMMIT, **override):
    digest = lambda name: selector_sha256(  # noqa: E731
        json.loads(files[f"manifests/releases/{name}.json"])
    )
    arguments = {
        "read": lambda c, path: files.get(path) if c == COMMIT else None,
        "names": lambda c: [path.rsplit("/", 1)[1] for path in files],
        "base_name": base,
        "base_selector_sha256": digest(base),
        "base_commit": commit,
        "earlier_name": earlier,
        "earlier_selector_sha256": digest(earlier),
    }
    arguments.update(override)
    return prove_earlier_release(**arguments)


def test_selector_digest_is_the_digest_a_release_object_signs(tmp_path):
    _write(tmp_path, UNIT, [{"citation_path": CITATION, "body": "unit words"}])
    release = _local(tmp_path, "rel-a", [UNIT], OLD)
    payload = json.loads(Path(release.release_object_path).read_text())
    selector = json.loads(_selector("rel-a", [UNIT], "any prose"))
    assert selector_sha256(selector) == payload["content"]["selector_sha256"]
    with_profile = {**selector, "quality_profile": "complete-expression-dates-v1"}
    assert selector_sha256(with_profile) != selector_sha256(selector)


def test_lineage_is_proven_through_intermediate_selectors():
    files = _chain("rel-a", "rel-m", "rel-r", "rel-first")
    assert _prove(files) == ("rel-a", "rel-m", "rel-r")


@pytest.mark.parametrize(
    ("mutate", "message"),
    [
        (lambda f: f.pop("manifests/releases/rel-m.json"), "ends at rel-a"),
        (
            lambda f: f.update(
                {"manifests/releases/rel-m.json": _selector("rel-m", [UNIT], "no name")}
            ),
            "ends at rel-m",
        ),
        (
            lambda f: f.update(
                {
                    "manifests/releases/rel-m.json": _selector(
                        "rel-m", [UNIT], "Successor to rel-a."
                    )
                }
            ),
            "has a cycle",
        ),
        (
            lambda f: f.update(
                {"manifests/releases/rel-m.json": _selector("rel-x", [UNIT], "rel-r")}
            ),
            "names another selector",
        ),
        (
            lambda f: f.update({"manifests/releases/rel-m.json": b"{not json"}),
            "is not JSON",
        ),
    ],
    ids=["missing-file", "no-predecessor", "cycle", "wrong-name", "not-json"],
)
def test_a_broken_chain_is_no_proof(mutate, message):
    files = _chain("rel-a", "rel-m", "rel-r")
    digests = {
        "base_selector_sha256": selector_sha256(
            json.loads(files["manifests/releases/rel-a.json"])
        ),
        "earlier_selector_sha256": selector_sha256(
            json.loads(files["manifests/releases/rel-r.json"])
        ),
    }
    mutate(files)
    with pytest.raises(LineageError, match=message):
        _prove(files, **digests)


def test_an_earlier_release_that_leads_back_into_the_chain_is_no_proof():
    files = _chain("rel-a", "rel-r")
    files["manifests/releases/rel-r.json"] = _selector(
        "rel-r", [UNIT], "Successor to rel-a."
    )
    with pytest.raises(LineageError, match="has a cycle"):
        _prove(files)
    files = _chain("rel-a", "rel-m", "rel-r")
    files["manifests/releases/rel-r.json"] = _selector(
        "rel-r", [UNIT], "Successor to rel-m."
    )
    with pytest.raises(LineageError, match="has a cycle"):
        _prove(files)


def test_a_malformed_intermediate_selector_is_no_proof():
    for scope, profile in (
        (("../outside", "statute", "v1"), None),
        (("us", "Not A Class", "v1"), None),
        (("us", "statute", ""), None),
        (UNIT, "unsupported"),
    ):
        files = _chain("rel-a", "rel-m", "rel-r")
        middle = json.loads(_selector("rel-m", [scope], "Successor to rel-r."))
        if profile is not None:
            middle["quality_profile"] = profile
        files["manifests/releases/rel-m.json"] = json.dumps(middle).encode()
        with pytest.raises(LineageError, match="plain primary scope|known profile"):
            _prove(files)


def test_a_release_of_another_line_is_no_proof():
    other = {"manifests/releases/rel-x.json": _selector("rel-x", [UNIT], "First cut.")}
    files = _chain("rel-a", "rel-r", extra=other)
    with pytest.raises(LineageError, match="ends at rel-r"):
        _prove(files, earlier="rel-x")


def test_selector_files_must_have_the_signed_digests():
    files = _chain("rel-a", "rel-r")
    with pytest.raises(LineageError, match="base pin's selector file"):
        _prove(files, base_selector_sha256="0" * 64)
    with pytest.raises(LineageError, match="earlier release's selector file"):
        _prove(files, earlier_selector_sha256="0" * 64)


def test_unreadable_commit_layers_and_unknown_fields_are_no_proof():
    files = _chain("rel-a", "rel-r")
    with pytest.raises(LineageError, match="no full corpus commit"):
        _prove(files, commit="c" * 39)
    with pytest.raises(LineageError, match="no selector file for rel-a"):
        _prove(files, commit="d" * 40)

    def boom(_commit):
        raise OSError("git failed")

    with pytest.raises(LineageError, match="cannot read the selector lineage"):
        _prove(files, names=boom)
    selector = json.loads(files["manifests/releases/rel-a.json"])
    layered = {**selector, "scopes": [{**selector["scopes"][0], "layer": "base"}]}
    with pytest.raises(LineageError, match="plain primary scope"):
        selector_sha256(layered)
    with pytest.raises(LineageError, match="unknown field"):
        selector_sha256({**selector, "predecessor": "rel-r"})


def test_the_chain_length_is_bounded():
    names = [f"rel-{index}" for index in range(MAX_EDGES + 3)]
    files = _chain(*names)
    assert len(_prove(files, base=names[0], earlier=names[MAX_EDGES])) == MAX_EDGES + 1
    with pytest.raises(LineageError, match="not within"):
        _prove(files, base=names[0], earlier=names[MAX_EDGES + 1])


# --- the guard rule, with injected readers ----------------------------------


@pytest.fixture()
def world(tmp_path: Path):
    """R (earliest), A (base pin) and B (new pin) hold the same unit bytes."""

    corpus = tmp_path / "axiom-corpus"
    _write(corpus, UNIT, [{"citation_path": CITATION, "body": "unit words"}])
    earlier = _local(corpus, "rel-r", [UNIT], EARLIER)
    old = _local(corpus, "rel-a", [UNIT], OLD)
    new = _local(corpus, "rel-b", [UNIT], NEW)
    repo = tmp_path / "rulespec-us"
    (repo / "us").mkdir(parents=True)
    holder = {
        "source_attestation": _attestation(earlier),
        "applied_files": [_module(repo)],
    }
    manifest = repo / LABEL
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps(holder))
    selectors = _chain("rel-a", "rel-r")
    base_files = {
        WORKFLOW: SWITCH.encode(),
        TOOLCHAIN: _toolchain(old),
        LABEL: manifest.read_bytes(),
    }
    return {
        "corpus": corpus,
        "earlier": earlier,
        "old": old,
        "new": new,
        "repo": repo,
        "holder": holder,
        "selectors": selectors,
        "base_files": base_files,
    }


def _open(world, *, with_list=True, target=None):
    corpus, repo = world["corpus"], world["repo"]

    def show(root: Path, ref: str, path: str):
        if Path(root) == corpus:
            return world["selectors"].get(path) if ref == COMMIT else None
        assert Path(root) == repo and ref == "base"
        return world["base_files"].get(path)

    def names(root: Path, commit: str, directory: str):
        assert Path(root) == corpus and directory == "manifests/releases"
        if commit != COMMIT:
            raise ValueError("unknown commit")
        return [path.rsplit("/", 1)[1] for path in world["selectors"]]

    carry, report = open_guard_carry(
        repo,
        base_ref="base",
        local_corpus_release=target or world["new"],
        changed=[TOOLCHAIN],
        git_show=show,
        git_list=names if with_list else None,
    )
    assert carry is not None
    carry.head_blob = _filesystem_head(repo)
    return carry, report


def _accepts(carry, world, holder=None) -> bool:
    holder = holder or world["holder"]
    with active_guard_carry(carry):
        return guard_carry_accepts(
            holder["source_attestation"], holder, manifest_label=LABEL
        )


def _only(mapping: dict):
    """The one entry of a report mapping keyed by release@digest."""

    assert len(mapping) == 1, mapping
    return next(iter(mapping.values()))


def _refusal(world, **kwargs) -> tuple[dict, str]:
    carry, report = _open(world, **kwargs)
    assert _accepts(carry, world) is False
    assert report["carried"] == []
    assert report["refused"][LABEL] == CarryStatus.NOT_IN_LINEAGE.value
    assert "carried_from_earlier_release" not in report
    return report, _only(report.get("earlier_refused", {}))


def test_attestation_to_a_proven_earlier_release_is_carried(world):
    carry, report = _open(world)
    assert _accepts(carry, world) is True
    assert report["carried"] == [LABEL]
    assert report["carried_from_earlier_release"] == {LABEL: "rel-r"}
    assert _only(report["earlier_releases"]) == {
        "release": "rel-r",
        "content_sha256": world["earlier"].content_sha256,
        "lineage": ["rel-a", "rel-r"],
    }
    text = guard_carry_report_text(report)
    assert f"- carried from earlier release rel-r: {LABEL}" in text
    label = "rel-r@" + world["earlier"].content_sha256[:12]
    assert f"- earlier release {label}: lineage rel-a -> rel-r" in text


def test_without_the_tree_reader_the_rule_admits_nothing(world):
    _report, why = _refusal(world, with_list=False)
    assert why == "no reader for the selector lineage of the base pin"


def test_release_that_is_not_an_ancestor_is_refused(world):
    world["selectors"] = _chain("rel-a") | {
        "manifests/releases/rel-r.json": world["selectors"][
            "manifests/releases/rel-r.json"
        ]
    }
    _report, why = _refusal(world)
    assert why.startswith("not in the selector lineage of the base pin")
    assert "ends at rel-a" in why


def test_wrong_selector_digest_is_refused(world):
    other = ("us", "statute", "2026-01-02-other")
    world["selectors"]["manifests/releases/rel-r.json"] = _selector(
        "rel-r", [UNIT, other], "First cut."
    )
    _report, why = _refusal(world)
    assert "earlier release's selector file does not have the signed digest" in why


def test_missing_release_object_is_refused(world):
    earlier = world["earlier"]
    Path(earlier.release_object_path).unlink()
    _report, why = _refusal(world)
    assert why == "no release object for the earlier release rel-r"


def test_release_object_signed_by_another_key_is_refused(world):
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    from axiom_encode.corpus_release import canonical_release_object_bytes

    path = Path(world["earlier"].release_object_path)
    payload = json.loads(path.read_text())
    payload["signature"]["value"] = b64encode(
        Ed25519PrivateKey.from_private_bytes(b"\x01" * 32).sign(
            canonical_release_object_bytes(payload)
        )
    ).decode()
    path.write_text(json.dumps(payload))
    _report, why = _refusal(world)
    assert why.startswith("cannot verify the earlier release")


def test_release_object_without_a_signature_is_refused(world):
    path = Path(world["earlier"].release_object_path)
    payload = json.loads(path.read_text())
    del payload["signature"]
    path.write_text(json.dumps(payload))
    _report, why = _refusal(world)
    assert why.startswith("cannot verify the earlier release")


def test_release_signed_after_the_base_pin_is_refused(tmp_path, world):
    corpus = world["corpus"]
    late = _local(corpus, "rel-r", [UNIT], "2026-07-05T00:00:00Z")
    world["holder"]["source_attestation"] = _attestation(late)
    (world["repo"] / LABEL).write_text(json.dumps(world["holder"]))
    world["base_files"][LABEL] = (world["repo"] / LABEL).read_bytes()
    carry, report = _open(world)
    assert _accepts(carry, world) is False
    assert _only(report["earlier_refused"]) == (
        "the earlier release was not signed before the base pin"
    )


def test_changed_row_between_the_earlier_release_and_the_new_pin_is_refused(world):
    corpus = world["corpus"]
    changed = ("us", "statute", "2026-01-05-changed")
    _write(corpus, changed, [{"citation_path": CITATION, "body": "other words"}])
    target = _local(corpus, "rel-c", [changed], NEW)
    carry, report = _open(world, target=target)
    assert _accepts(carry, world) is False
    assert report["carried"] == []
    assert report["refused"][LABEL] != CarryStatus.CARRIED.value
    assert "carried_from_earlier_release" not in report
    # The release itself was proven; the unit comparison refused the manifest.
    assert _only(report["earlier_releases"])["release"] == "rel-r"


def test_manifest_that_differs_from_the_protected_base_is_refused(world):
    world["base_files"][LABEL] = world["base_files"][LABEL] + b"\n"
    carry, report = _open(world)
    assert _accepts(carry, world) is False
    assert report["refused"][LABEL] == CarryStatus.NOT_IN_LINEAGE.value
    del world["base_files"][LABEL]
    carry, report = _open(world)
    assert _accepts(carry, world) is False


def test_attestation_that_is_not_the_base_manifest_s_is_refused(world):
    holder = json.loads(json.dumps(world["holder"]))
    holder["source_attestation"]["rulespec_root"] = "rulespec-us/other"
    carry, report = _open(world)
    assert _accepts(carry, world, holder) is False
    assert report["refused"][LABEL] == CarryStatus.NOT_IN_LINEAGE.value


def test_attestation_with_another_selector_digest_is_refused(world):
    world["holder"]["source_attestation"]["corpus_release_selector_sha256"] = "0" * 64
    (world["repo"] / LABEL).write_text(json.dumps(world["holder"]))
    world["base_files"][LABEL] = (world["repo"] / LABEL).read_bytes()
    carry, report = _open(world)
    assert _accepts(carry, world) is False
    assert report["carried"] == []


def test_attestation_naming_the_new_pin_or_no_release_is_refused(world):
    new_pin = "the attestation names the new pin"
    no_identity = "the attestation names no release identity"
    for mutate, reason in (
        (
            lambda a: a.update(
                corpus_release="rel-b",
                corpus_release_content_sha256=world["new"].content_sha256,
            ),
            new_pin,
        ),
        (lambda a: a.update(corpus_release="../rel-r"), no_identity),
        (lambda a: a.update(corpus_release_content_sha256="xyz"), no_identity),
        (lambda a: a.pop("corpus_release"), no_identity),
    ):
        holder = json.loads(json.dumps(world["holder"]))
        mutate(holder["source_attestation"])
        carry, report = _open(world)
        assert _accepts(carry, world, holder) is False
        assert report["carried"] == []
        assert report["refused_reason"][LABEL] == reason
        if reason == new_pin:
            assert _only(report["earlier_refused"]) == new_pin


def _attest(world, release) -> None:
    world["holder"]["source_attestation"] = _attestation(release)
    (world["repo"] / LABEL).write_text(json.dumps(world["holder"]))
    world["base_files"][LABEL] = (world["repo"] / LABEL).read_bytes()


def test_a_validly_signed_object_stored_at_another_object_s_path_is_refused(world):
    """Same name and scopes, another signed time: another digest, R's file name."""
    corpus, original = world["corpus"], world["earlier"]
    other = _local(corpus, "rel-r", [UNIT], "2026-05-01T00:00:00Z")
    assert other.content_sha256 != original.content_sha256
    Path(original.release_object_path).write_bytes(
        Path(other.release_object_path).read_bytes()
    )
    _report, why = _refusal(world)
    assert why == "the earlier release object names another release"


def test_an_attestation_to_the_base_pin_s_name_with_another_digest_is_refused(world):
    """A second signed object named like the base pin is not an earlier release."""
    twin = _local(world["corpus"], "rel-a", [UNIT], EARLIER)
    assert twin.content_sha256 != world["old"].content_sha256
    _attest(world, twin)
    carry, report = _open(world)
    assert _accepts(carry, world) is False
    assert report["carried"] == []
    assert _only(report["earlier_refused"]) == (
        "not in the selector lineage of the base pin: the earlier release is "
        "the base pin"
    )


def test_a_provisions_file_that_is_not_the_signed_bytes_is_refused(world):
    """The resolver checks each provisions file against the signed inventory."""
    corpus = world["corpus"]
    file = corpus / "data/corpus/provisions" / UNIT[0] / UNIT[1] / f"{UNIT[2]}.jsonl"
    file.write_bytes(file.read_bytes().replace(b"unit words", b"unit w0rds"))
    carry, report = _open(world)
    assert _accepts(carry, world) is False
    assert report["carried"] == []


def test_the_reason_is_kept_when_the_base_manifest_check_refuses(world):
    world["base_files"][LABEL] = world["base_files"][LABEL] + b"\n"
    carry, report = _open(world)
    assert _accepts(carry, world) is False
    assert (
        report["refused_reason"][LABEL]
        == "the manifest differs from the protected base"
    )
    # The release itself was proven; only this manifest is refused.
    assert _only(report["earlier_releases"])["release"] == "rel-r"


def test_the_number_of_earlier_releases_in_one_run_is_bounded(world):
    carry, report = _open(world)
    for index in range(MAX_EARLIER_RELEASES):
        carry.earlier[(f"rel-x{index}", "0" * 64)] = "refused"
    assert _accepts(carry, world) is False
    assert report["carried"] == []


def test_a_crash_while_verifying_the_earlier_release_refuses(world, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("boom")

    monkeypatch.setattr(carry_module, "prove_earlier_release", boom)
    _report, why = _refusal(world)
    assert why == "cannot verify the earlier release: boom"


def test_a_release_is_verified_once_whether_admitted_or_refused(world, monkeypatch):
    calls = []
    real = carry_module.prove_earlier_release

    def counted(**kwargs):
        calls.append(kwargs["earlier_name"])
        return real(**kwargs)

    monkeypatch.setattr(carry_module, "prove_earlier_release", counted)
    carry, _report = _open(world)
    assert _accepts(carry, world) is True and _accepts(carry, world) is True
    assert calls == ["rel-r"]

    world["selectors"] = _chain("rel-a") | {
        "manifests/releases/rel-r.json": world["selectors"][
            "manifests/releases/rel-r.json"
        ]
    }
    calls.clear()
    carry, report = _open(world)
    assert _accepts(carry, world) is False and _accepts(carry, world) is False
    assert calls == ["rel-r"] and len(report["earlier_refused"]) == 1


def test_the_bound_on_earlier_releases_is_reported(world):
    carry, report = _open(world)
    for index in range(MAX_EARLIER_RELEASES):
        carry.earlier[(f"rel-x{index}", "0" * 64)] = "refused"
    assert _accepts(carry, world) is False
    assert (
        _only(report["earlier_refused"]) == "too many earlier releases in one guard run"
    )


# --- the real guard, real Git objects ---------------------------------------


class TestEarlierReleaseEndToEnd:
    """A signed manifest attested to R, a base pinned to A, a head pinned to B."""

    SCOPE = ("us", "statute", "2026-rulespec-test")
    MANIFEST = ".axiom/encoding-manifests/us/statutes/26/1.json"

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
        a_description: str = "Successor to rel-r on the pin line.",
        new_body: str = "words",
        head_edit=None,
        corpus_is_git: bool = True,
    ):
        from tests.test_cli import TEST_VALIDATION_WAIVER_TEXT, _signed_manifest_payload

        ledger = TEST_VALIDATION_WAIVER_TEXT.encode()
        waiver = hashlib.sha256(ledger).hexdigest()
        corpus = tmp_path / "axiom-corpus"
        citation = "us/statute/26/1"
        _write(corpus, self.SCOPE, [{"citation_path": citation, "body": "words"}])
        selectors = corpus / "manifests/releases"
        selectors.mkdir(parents=True)
        (selectors / "rel-r.json").write_bytes(
            _selector("rel-r", [self.SCOPE], "First cut.")
        )
        (selectors / "rel-a.json").write_bytes(
            _selector("rel-a", [self.SCOPE], a_description)
        )
        commit = COMMIT
        if corpus_is_git:
            _git(corpus, "init", "-q")
            (corpus / ".gitignore").write_text("/data/\n/releases/\n")
            commit = self._commit(corpus, "selectors")
        earlier = _local(corpus, "rel-r", [self.SCOPE], EARLIER, commit)
        old = _local(corpus, "rel-a", [self.SCOPE], OLD, commit)
        repo = tmp_path / "rulespec-us"
        (repo / ".axiom").mkdir(parents=True)
        _git(repo, "init", "-q")
        (repo / DEFAULT_WAIVER_PATH).write_bytes(ledger)

        def toolchain(release) -> str:
            return (
                "[toolchain]\n"
                f'axiom_corpus_release = "{release.name}"\n'
                f'axiom_corpus_release_content_sha256 = "{release.content_sha256}"\n'
                f'validation_waiver_set_sha256 = "{waiver}"\n'
            )

        (repo / TOOLCHAIN).write_text(toolchain(old))
        (repo / WORKFLOW).write_text(
            '[workflow_toolchain]\naxiom_encode_ref = "' + "a" * 40 + '"\n'
            f'corpus_attestation_carry = "{GUARD_SWITCH_ON}"\n'
        )
        unit = resolve_corpus_source_unit(citation, earlier)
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
        manifest = repo / self.MANIFEST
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
                        "validation_waiver_set_sha256": waiver,
                    }
                )
            )
            + "\n"
        )
        manifest.chmod(0o644)
        base = self._commit(repo, "base")
        if new_body != "words":
            # R keeps its own file; B selects a successor scope with other text.
            changed = ("us", "statute", "2026-rulespec-test-r2")
            _write(corpus, changed, [{"citation_path": citation, "body": new_body}])
            new = _local(corpus, "rel-b", [changed], NEW, commit)
        else:
            new = _local(corpus, "rel-b", [self.SCOPE], NEW, commit)
        (repo / TOOLCHAIN).write_text(toolchain(new))
        if head_edit is not None:
            head_edit(repo)
        self._commit(repo, "re-pin")
        return repo, corpus, base, earlier

    def _run(self, repo, corpus, base):
        report: dict = {}
        issues = _carry_guard(
            repo,
            corpus_path=corpus,
            base_ref=base,
            all_files=True,
            attestation_carry_report=report,
        )
        unwrapped = cli._guard_generated_change_issues(
            repo, corpus_path=corpus, base_ref=base, all_files=True
        )
        return issues, unwrapped, report

    @staticmethod
    def _identity(issues):
        return [
            i for i in issues if "source_attestation" in i and "does not match" in i
        ]

    @staticmethod
    def _without_the_pin_finding(issues):
        found = [
            issue
            for issue in issues
            if getattr(issue, "check", None) == GUARD_CARRY_PINS_DIFFER.id
        ]
        assert len(found) == 1
        return [issue for issue in issues if issue not in found]

    def _assert_refused(self, issues, unwrapped, report):
        assert issues == unwrapped and self._identity(issues)
        assert report.get("carried", []) == []
        assert "carried_from_earlier_release" not in report

    def test_the_guard_carries_the_manifest_and_removes_only_identity_issues(
        self, tmp_path
    ):
        repo, corpus, base, _earlier = self._build(tmp_path)
        issues, unwrapped, report = self._run(repo, corpus, base)
        assert self._identity(unwrapped) and self._identity(issues) == []
        # Every other issue of the manifest (producer, waiver set, signature)
        # is untouched: the rule removes attestation-identity issues only.
        # Without the carry the guard also names the file of the refused manifest.
        assert [i for i in unwrapped if i not in issues] == [
            *self._identity(unwrapped),
            f"{self.MANIFEST} could not be verified, so us/statutes/26/1.yaml "
            "has no verified manifest",
        ]
        assert [i for i in issues if i not in unwrapped] == []
        assert report["carried_from_earlier_release"] == {self.MANIFEST: "rel-r"}
        assert _only(report["earlier_releases"])["lineage"] == ["rel-a", "rel-r"]

    def test_release_that_the_base_pin_does_not_descend_from_is_refused(self, tmp_path):
        repo, corpus, base, _earlier = self._build(tmp_path, a_description="First cut.")
        issues, unwrapped, report = self._run(repo, corpus, base)
        self._assert_refused(issues, unwrapped, report)
        assert "ends at rel-a" in _only(report["earlier_refused"])

    def test_changed_row_is_refused(self, tmp_path):
        repo, corpus, base, _earlier = self._build(tmp_path, new_body="changed")
        issues, unwrapped, report = self._run(repo, corpus, base)
        self._assert_refused(self._without_the_pin_finding(issues), unwrapped, report)

    def test_manifest_changed_on_the_head_is_refused(self, tmp_path):
        def edit(repo: Path) -> None:
            manifest = repo / self.MANIFEST
            manifest.write_text(manifest.read_text() + "\n")

        repo, corpus, base, _earlier = self._build(tmp_path, head_edit=edit)
        issues, unwrapped, report = self._run(repo, corpus, base)
        assert self._without_the_pin_finding(issues) == unwrapped
        assert self._identity(issues) and report["active"] is False
        assert report["reason"] == "the change touches files other than the corpus pin"

    def test_missing_release_object_is_refused(self, tmp_path):
        repo, corpus, base, earlier = self._build(tmp_path)
        Path(earlier.release_object_path).unlink()
        issues, unwrapped, report = self._run(repo, corpus, base)
        self._assert_refused(issues, unwrapped, report)
        assert _only(report["earlier_refused"]).startswith("no release object")

    def test_corpus_without_the_signed_commit_is_refused(self, tmp_path):
        repo, corpus, base, _earlier = self._build(tmp_path, corpus_is_git=False)
        issues, unwrapped, report = self._run(repo, corpus, base)
        self._assert_refused(issues, unwrapped, report)
        assert _only(report["earlier_refused"]).startswith(
            "not in the selector lineage of the base pin: cannot read"
        )

    def test_forged_release_object_signed_by_the_test_key_with_other_scopes(
        self, tmp_path
    ):
        """A validly signed object whose selector is not the committed one."""

        repo, corpus, base, earlier = self._build(tmp_path)
        other = ("us", "statute", "2026-other")
        _write(corpus, other, [{"citation_path": "us/statute/26/2", "body": "x"}])
        path = Path(earlier.release_object_path)
        payload = json.loads(path.read_text())
        forged_digest = write_test_release_object(
            corpus,
            "rel-r",
            [self.SCOPE, other],
            created_at=EARLIER,
            git_commit=payload["content"]["git"]["commit"],
        )
        # The manifest still names the first object; replace its file content
        # by the forged one: the name and digest check must refuse it.
        forged = corpus / "releases" / "rel-r" / f"{forged_digest}.json"
        path.write_bytes(forged.read_bytes())
        issues, unwrapped, report = self._run(repo, corpus, base)
        self._assert_refused(issues, unwrapped, report)
        assert fixtures.TEST_RELEASE_PUBLIC_KEY
