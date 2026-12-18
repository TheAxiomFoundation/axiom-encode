"""Build from commit objects and consume the result through the historical readers."""

import hashlib
import json
from base64 import b64encode
from collections import Counter
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from axiom_encode import cli, retired_apply
from tests import test_retired_apply_paths as readers
from tests.test_cli import TEST_APPLY_SIGNING_BROKER
from tests.test_retired_apply_paths import _commit, _git, _RotatedBroker

frozen_repo = readers.frozen_repo
ROOT = b64encode(TEST_APPLY_SIGNING_BROKER.apply_public_key_raw).decode()
MANIFEST = cli.APPLIED_ENCODING_MANIFEST_DIR / "one.json"


@pytest.fixture
def builder():
    from scripts import build_retired_apply_inventory

    return build_retired_apply_inventory


def _origin(repo, cutoff):
    # Use a different default branch to catch hard-coded main and local HEAD.
    ref = "refs/remotes/origin/trunk"
    _git(repo, "update-ref", ref, cutoff)
    _git(repo, "symbolic-ref", "refs/remotes/origin/HEAD", ref)


def _signed(**fields):
    cli._sign_applied_encoding_manifest(fields, TEST_APPLY_SIGNING_BROKER)
    return fields


def _write(repo, path, payload):
    file = repo / path
    file.parent.mkdir(exist_ok=True, parents=True)
    file.write_text(json.dumps(payload, indent=2) + "\n")
    file.chmod(0o644)
    return file


def _checkout(tmp_path, name="rulespec-us"):
    repo = tmp_path / name
    repo.mkdir()
    _git(repo, "init", "-b", "main")
    _git(
        repo, "remote", "add", "origin", f"git@github.com:TheAxiomFoundation/{name}.git"
    )
    _write(repo, MANIFEST, _signed(applied_files=[]))
    cutoff = _commit(repo, "first manifest")
    _origin(repo, cutoff)
    return repo, cutoff


def _args(output, *inputs):
    args = ["--retired-apply-root", ROOT, "--output", str(output)]
    for repo, cutoff in inputs:
        args.extend(["--repo", str(repo), cutoff])
    return args


def _verify(repo, path, broker):
    raw = (repo / path).read_bytes()
    return cli._historical_artifact_signature_issue(
        json.loads(raw), broker, repo, path, raw
    )


def test_reader_round_trip(builder, frozen_repo, monkeypatch, tmp_path):
    fixture = frozen_repo
    repo = fixture.repo
    cutoff = fixture.cutoff
    _origin(repo, cutoff)
    output = tmp_path / "inventory.json"
    assert builder.main(_args(output, (repo, cutoff))) == 0
    inventory = json.loads(output.read_bytes())
    fixture.broker = _RotatedBroker(inventory)
    monkeypatch.setattr(
        cli, "_applied_encoding_manifest_verifier", lambda: fixture.broker
    )
    monkeypatch.setattr(cli, "get_signing_broker", lambda **kw: fixture.broker)
    for reader in readers.READERS:
        assert readers._reader_accepts(fixture, reader), reader
    # Omit the real path but retain a nonempty, well-formed inventory.
    omitted = json.loads(output.read_bytes())
    omitted["repositories"][0]["artifacts"][0]["path"] = str(MANIFEST)
    assert "not frozen" in _verify(
        repo, fixture.manifest_relative, _RotatedBroker(omitted)
    )

    fixture.manifest.write_bytes(fixture.manifest_bytes[:-1] + b" ")
    assert "not exactly frozen" in _verify(
        repo, fixture.manifest_relative, fixture.broker
    )
    fixture.manifest.write_bytes(fixture.manifest_bytes)
    moved = MANIFEST.with_name("moved.json")
    (repo / moved.parent).mkdir(exist_ok=True)
    fixture.manifest.rename(repo / moved)
    added = MANIFEST.with_name("new.json")
    _write(repo, added, _signed(label="signed after cutoff"))
    _commit(repo, "move and add")
    for path in (moved, added):
        assert "not frozen" in _verify(repo, path, fixture.broker)


def test_receipts_nested_history_and_determinism(builder, tmp_path, capsys):
    repo, _ = _checkout(tmp_path)
    other = _checkout(tmp_path, "rulespec-uk")
    paths = [
        cli.APPLIED_ENCODING_PATH_MIGRATION_RECEIPT_DIR / "migration.json",
        cli.APPLIED_ENCODING_LEGACY_REPLACEMENT_RECEIPT_DIR / "replacement.json",
        Path(cli.RETIRED_SOURCE_METADATA_RECEIPT_DIR) / "retirement.json",
    ]
    changed = repo / "changed"
    deleted = repo / "deleted"
    changed.write_bytes(b"before")
    deleted.write_bytes(b"deleted")
    old = _commit(repo, "original bytes")
    changed.write_bytes(b"after")
    deleted.unlink()
    before = {"path": "changed", "sha256": hashlib.sha256(b"before").hexdigest()}
    after = {"path": "changed", "sha256": hashlib.sha256(b"after").hexdigest()}
    gone = {"path": "deleted", "sha256": hashlib.sha256(b"deleted").hexdigest()}
    nested = _signed(applied_files=[before, gone])
    outer = _signed(
        applied_files=[after, dict(gone, deleted=True)],
        evidence=[{"prior": nested}, nested],
    )
    for path in paths:
        _write(repo, path, outer)
    prefixed = Path("us-ak") / MANIFEST
    _write(repo, prefixed, _signed(applied_files=[after]))
    (repo / "us-ak/changed").write_bytes(b"after")
    cutoff = _commit(repo, "freeze")
    _origin(repo, cutoff)
    output = tmp_path / "inventory.json"
    args = _args(output, other, (repo, cutoff))
    assert builder.main(args) == 0
    raw = output.read_bytes()
    summary = capsys.readouterr().out
    assert hashlib.sha256(raw).hexdigest() in summary
    assert "rulespec-us" in summary and "rulespec-uk" in summary
    inventory = retired_apply.validate_retired_apply_inventory(json.loads(raw))
    uk, us = inventory["repositories"]
    assert uk["repository"].endswith("/rulespec-uk")
    artifacts = {item["path"]: item for item in us["artifacts"]}
    assert set(artifacts) == {str(path) for path in [*paths, MANIFEST, prefixed]}
    assert artifacts[str(prefixed)]["covered_files"] == [
        dict(after, path="us-ak/changed")
    ]
    broker = _RotatedBroker(inventory)
    for name in artifacts:
        assert _verify(repo, name, broker) is None
    for path in paths:
        entry = artifacts[str(path)]
        assert len(entry["covered_files"]) == 3
        assert after in entry["covered_files"]
        assert dict(before, source_commit=old) in entry["covered_files"]
        assert dict(gone, source_commit=old) in entry["covered_files"]
        verifier = cli._historical_apply_verifier(
            broker, repo, path, (repo / path).read_bytes(), outer
        )
        assert cli._historical_nested_signature_issue(nested, verifier) is None

    (repo / MANIFEST).unlink()
    changed.write_bytes(b"newer")
    head = _commit(repo, "default branch advanced")
    _origin(repo, head)
    (repo / paths[0]).write_bytes(b"dirty")
    _write(repo, MANIFEST.with_name("untracked.json"), {})
    assert builder.main(_args(output, (repo, cutoff), other)) == 0
    assert output.read_bytes() == raw


def test_unlisted_requires_each_exact_path(builder, tmp_path, capsys):
    repo, _ = _checkout(tmp_path)
    wrong = {}
    cli._sign_applied_encoding_manifest(wrong, _RotatedBroker(None))
    invalid = _signed(value=1)
    invalid["value"] = 2
    absent = _signed(prior={"applied_files": [{"path": "missing", "sha256": "0" * 64}]})
    for name, payload in (
        ("other", wrong),
        ("invalid", invalid),
        ("unsigned", {}),
        ("absent", absent),
    ):
        _write(repo, MANIFEST.with_name(f"{name}.json"), payload)
    (repo / MANIFEST.with_name("bad.json")).write_bytes(b"{")
    (repo / MANIFEST.with_name("link.json")).symlink_to("one.json")
    unusual = MANIFEST.with_name("untrusted\nname.json")
    _write(repo, unusual, {})
    cutoff = _commit(repo, "mixed signatures")
    _origin(repo, cutoff)
    output = tmp_path / "inventory.json"
    args = _args(output, (repo, cutoff))
    assert builder.main(args) != 0
    assert not output.exists()
    errors = capsys.readouterr().err
    assert r"untrusted\nname.json" in errors and str(unusual) not in errors
    args.extend(["--allow-unlisted", str(unusual)])
    for name, reason in (
        ("other", "unknown"),
        ("invalid", "invalid"),
        ("unsigned", "missing"),
        ("bad", "JSON"),
        ("absent", "missing"),
        ("link", "regular"),
    ):
        path = str(MANIFEST.with_name(f"{name}.json"))
        assert any(path in line and reason in line for line in errors.splitlines())
        args.extend(["--allow-unlisted", path])
    assert builder.main(args[:-2]) != 0
    capsys.readouterr()
    assert builder.main(args) == 0
    assert "bad.json" in capsys.readouterr().err
    artifacts = json.loads(output.read_bytes())["repositories"][0]["artifacts"]
    assert [item["path"] for item in artifacts] == [str(MANIFEST)]


def test_unlisted_reason_counts(builder, tmp_path, capsys):
    repo, _ = _checkout(tmp_path)
    legacy = {
        "signature": {
            "algorithm": "hmac-sha256",
            "key_id": "axiom-encode-apply-v1",
            "value": "historical",
        }
    }
    for name in ("a.json", "b.json"):
        _write(repo, MANIFEST.with_name(name), legacy)
    _write(repo, MANIFEST.with_name("c.json"), {})
    cutoff = _commit(repo, "legacy and unsigned manifests")
    _origin(repo, cutoff)
    args = _args(tmp_path / "inventory.json", (repo, cutoff))
    args.extend(["--allow-unlisted", str(MANIFEST.with_name("a.json"))])
    assert builder.main(args) == 1
    lines = capsys.readouterr().err.splitlines()
    assert lines[0].startswith("allowed ")
    assert lines[1].startswith("unlisted ")
    assert lines[2].startswith("unlisted ")
    assert sorted(lines[3:-1]) == [
        "1 is missing an encoder apply manifest signature",
        "2 uses an unsupported encoder apply manifest signature algorithm",
    ]
    assert "2 unlisted artifact(s) require review" in lines[-1]


def _review_args(builder, monkeypatch, tmp_path, issues):
    # Vary the exclusions without building a Git history for every example.
    def scan(repo, cutoff, key):
        artifact = {"path": str(MANIFEST), "sha256": "0" * 64, "covered_files": []}
        return {
            "repository": f"TheAxiomFoundation/{repo.name}",
            "cutoff_commit": cutoff,
            "artifacts": [artifact],
        }, issues

    monkeypatch.setattr(builder, "_scan", scan)
    return _args(tmp_path / "inventory.json", (tmp_path / "rulespec-us", "a" * 40))


def test_allow_unlisted_files(builder, tmp_path, monkeypatch, capsys):
    paths = [str(MANIFEST.with_name(name)) for name in ("a.json", "b.json", "c.json")]
    args = _review_args(builder, monkeypatch, tmp_path, dict.fromkeys(paths, "missing"))
    a, b, c = [f"TheAxiomFoundation/rulespec-us:{path}" for path in paths]
    first = tmp_path / "first.txt"
    second = tmp_path / "second.txt"
    args.extend(["--allow-unlisted-file", str(first)])
    first.write_text(f"# reviewed\n\n{a}\n{b}\tcomment\n{c}\n")
    assert builder.main(args) == 0
    output = tmp_path / "inventory.json"
    original = output.read_bytes()
    capsys.readouterr()
    for entries, problem in (
        ([a, b], "1 unlisted artifact(s) require review"),
        ([a, b, c, c.replace("c.json", "stale.json")], "stale.json"),
        ([a, b, c.replace("c.json", "d.json")], "d.json"),
        ([a, b, paths[2]], paths[2]),
        ([a, b, c + " "], "c.json"),
    ):
        first.write_text("\n".join(entries))
        assert builder.main(args) == 1
        assert problem in capsys.readouterr().err.splitlines()[-1]
        assert output.read_bytes() == original

    first.write_text(a)
    second.write_text(b)
    args.extend(["--allow-unlisted-file", str(second), "--allow-unlisted", c])
    assert builder.main(args) == 0


def test_write_unlisted_preserves_inputs_on_refusal(builder, tmp_path, monkeypatch):
    args = _review_args(builder, monkeypatch, tmp_path, {"new.json": "missing"})
    reviewed = tmp_path / "reviewed.txt"
    reviewed.write_text("# previously reviewed\n")
    args.extend(["--allow-unlisted-file", str(reviewed)])
    for path in (tmp_path / "inventory.json", reviewed):
        if not path.exists():
            path.write_text("previous inventory")
        original = path.read_bytes()
        assert builder.main([*args, "--write-unlisted", str(path)]) == 1
        assert path.read_bytes() == original


def test_write_unlisted_round_trip(builder, tmp_path, monkeypatch, capsys):
    issues = {}
    args = _review_args(builder, monkeypatch, tmp_path, issues)
    args.extend(["--repo", str(tmp_path / "rulespec-ca"), "b" * 40])
    report = tmp_path / "review.txt"

    names = st.sampled_from(["z", "a", "a # b", "a:b", "a\tb", "a\nb", "é"])
    reasons = st.sampled_from(["missing", "invalid"])

    @settings(max_examples=25, deadline=None)
    @given(st.dictionaries(names, reasons, min_size=1))
    def check(exclusions):
        issues.clear()
        for name, reason in exclusions.items():
            issues[f".axiom/{name}.json"] = reason
        assert builder.main([*args, "--write-unlisted", str(report)]) == 1
        lines = capsys.readouterr().err.splitlines()
        rows = report.read_text().splitlines()
        assert rows == sorted(rows)
        assert len(rows) == 2 * len(issues)
        for row in rows:
            label, reason = row.split("\t")
            assert f"unlisted {label}: {reason}" in lines
        counts = Counter(issues.values())
        assert sorted(lines[len(rows) : -1]) == sorted(
            f"{2 * count} {reason}" for reason, count in counts.items()
        )
        assert builder.main([*args, "--allow-unlisted-file", str(report)]) == 0
        capsys.readouterr()

    check()


@pytest.mark.parametrize(
    "case",
    [
        "short",
        "shallow",
        "graft",
        "replace",
        "origin",
        "mismatch",
        "branch",
        "no-default",
    ],
)
def test_rejects_untrusted_history(builder, case, tmp_path):
    repo, cutoff = _checkout(tmp_path)
    (repo / "note").write_text("second commit")
    head = _commit(repo, "local only")
    if case == "short":
        cutoff = cutoff[:12]
    elif case == "shallow":
        (repo / ".git/shallow").write_text(cutoff + "\n")
    elif case == "graft":
        (repo / ".git/info").mkdir(exist_ok=True)
        (repo / ".git/info/grafts").write_text(head + "\n")
    elif case == "replace":
        _git(repo, "replace", head, cutoff)
    elif case in {"origin", "mismatch"}:
        slug = (
            "Other/rulespec-us"
            if case == "origin"
            else "TheAxiomFoundation/rulespec-uk"
        )
        _git(repo, "remote", "set-url", "origin", f"https://github.com/{slug}")
    elif case == "branch":
        cutoff = head
    else:
        _git(repo, "symbolic-ref", "--delete", "refs/remotes/origin/HEAD")
    output = tmp_path / "inventory.json"
    assert builder.main(_args(output, (repo, cutoff))) != 0
    assert not output.exists()


def test_output_bound_and_duplicates(builder, tmp_path, monkeypatch):
    checkout = _checkout(tmp_path)
    output = tmp_path / "inventory.json"
    args = _args(output, checkout)
    args[1] = "not-base64"
    assert builder.main(args) != 0
    assert builder.main(_args(output, checkout, checkout)) != 0
    assert builder.MAX_INVENTORY_BYTES == 16 * 1024 * 1024
    monkeypatch.setattr(builder, "MAX_INVENTORY_BYTES", 128)
    assert builder.main(_args(output, checkout)) != 0
    assert not output.exists()
