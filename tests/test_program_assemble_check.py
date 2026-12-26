"""`programs assemble --check`: the regeneration check fails closed.

Each known-bad case changes one input of a passing tree and must fail with a
message that names the cause.
"""

from __future__ import annotations

import base64
import datetime
import hashlib
import json
from pathlib import Path

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from axiom_encode import cli
from axiom_encode import program_assemble as pa
from tests.eval_evidence_fixtures import (
    TEST_APPLY_PRIVATE_KEY_B64,
    TEST_APPLY_PUBLIC_KEY_B64,
)
from tests.signing_broker_fixtures import SigningBrokerFixture
from tests.test_program_assemble import (
    STATE,
    _assemble,
    _module,
    _rule,
    _slot_map,
    _tree,
    _write,
)

PROGRAM_FILE = "programs/us-xx/snap/fy-2026.yaml"
KEY = ("--apply-public-key", TEST_APPLY_PUBLIC_KEY_B64)
SLOT_MAP_FILE = "programs/us-xx/snap/fy-2026.slot-map.yaml"
#: sha256 of the fixture's generated file (slot map digest masked) under
#: GENERATOR_VERSION 2.
GOLDEN_V2 = "e7ab9cec21094759a85764490b0504be35d5e6dd391aae0de7f21593ea559f36"
BROKER = SigningBrokerFixture(
    apply_private_key=TEST_APPLY_PRIVATE_KEY_B64,
    apply_public_key=TEST_APPLY_PUBLIC_KEY_B64,
)


def _other_broker() -> SigningBrokerFixture:
    private = Ed25519PrivateKey.generate()
    raw = private.private_bytes(
        serialization.Encoding.Raw,
        serialization.PrivateFormat.Raw,
        serialization.NoEncryption(),
    )
    public = private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    )
    return SigningBrokerFixture(
        apply_private_key=base64.b64encode(raw).decode(),
        apply_public_key=base64.b64encode(public).decode(),
    )


def _manifest(root: Path, applied, **extra) -> dict:
    payload = {
        "schema_version": cli.APPLIED_ENCODING_MANIFEST_SCHEMA,
        "tool": "axiom-encode promote-reviewed-candidate",
        "applied_files": applied,
        **extra,
    }
    return payload


def _sign(
    root: Path,
    skip: tuple[str, ...] = (),
    *,
    name: str = "all.json",
    broker=BROKER,
    **extra,
) -> dict:
    """Write one signed v5 root manifest listing every module file's sha256.

    Also pins the running encoder in the checkout's workflow toolchain.
    """

    _pin(root)

    applied = []
    for path in sorted(root.glob("us*/**/*.yaml")):
        rel = path.relative_to(root).as_posix()
        if rel in skip or rel.endswith(".test.yaml"):
            continue
        applied.append(
            {"path": rel, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        )
    payload = _manifest(root, applied, **extra)
    if broker is not None:
        cli._sign_applied_encoding_manifest(payload, broker)
    manifest = root / ".axiom" / "encoding-manifests" / name
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(payload))
    return payload


def _pin(root: Path, version: str | None = None) -> None:
    path = root / ".axiom" / "workflow-toolchain.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "[workflow_toolchain]\n"
        f'axiom_encode_version = "{version or pa._encoder_version()}"\n'
    )


def _commit_generated(root: Path, slots: Path) -> bytes:
    text = _assemble(root, slots).text
    (root / PROGRAM_FILE).write_bytes(text)
    return text


def _check(root: Path, slots: Path, key: str | None = TEST_APPLY_PUBLIC_KEY_B64):
    verifier = pa._apply_verifier(key) if key is not None else None
    failures, _ = pa.check_one(root, slots, verifier)
    return failures


@pytest.fixture
def passing(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "rulespec-us"
    _tree(root)
    _sign(root)
    slots = _slot_map(tmp_path / "slots.yaml")
    _commit_generated(root, slots)
    return root, slots


def _only(failures: list[str], needle: str) -> str:
    matching = [failure for failure in failures if needle in failure]
    assert matching, failures
    return matching[0]


def test_the_generated_file_passes(passing) -> None:
    root, slots = passing
    assert _check(root, slots) == []
    text = (root / PROGRAM_FILE).read_text()
    assert pa.GENERATOR_LINE in text.splitlines()[:4]


def test_any_byte_difference_fails(passing) -> None:
    root, slots = passing
    path = root / PROGRAM_FILE
    path.write_bytes(path.read_bytes() + b"\n")
    failure = _only(_check(root, slots), "committed bytes differ")
    assert "generated" in failure


def test_a_changed_value_fails_with_a_diff(passing) -> None:
    root, slots = passing
    path = root / PROGRAM_FILE
    path.write_text(path.read_text().replace("2026-01", "2026-02", 1))
    failure = _only(_check(root, slots), "committed bytes differ")
    assert "-period: 2026-02" in failure or "2026-02" in failure


def test_a_hand_written_file_fails(passing) -> None:
    root, slots = passing
    path = root / PROGRAM_FILE
    body = "\n".join(
        line for line in path.read_text().splitlines() if not line.startswith("#")
    )
    path.write_text(body + "\n")
    failures = _check(root, slots)
    _only(failures, "is not a generated program file")
    _only(failures, "generator pin mismatch")


def test_a_generator_pin_mismatch_fails(passing) -> None:
    root, slots = passing
    path = root / PROGRAM_FILE
    path.write_text(
        path.read_text().replace(pa.GENERATOR_LINE, "# Generator: programs-assemble/v0")
    )
    failure = _only(_check(root, slots), "generator pin mismatch")
    assert "v0" in failure and pa.GENERATOR_LINE in failure


def test_a_changed_slot_map_fails(passing, tmp_path: Path) -> None:
    root, slots = passing
    slots.write_text(slots.read_text() + "# reviewed again\n")
    _only(_check(root, slots), "not generated from this slot map")


def test_an_unsigned_input_module_fails(passing) -> None:
    root, slots = passing
    _sign(root, skip=("us-xx/policies/agency/manual/eligibility.yaml",))
    failure = _only(_check(root, slots), "is not signed")
    assert "eligibility" in failure


def test_an_input_module_edited_after_signing_fails(passing) -> None:
    root, slots = passing
    path = root / "us/regulations/7-cfr/999/1.yaml"
    path.write_text(path.read_text() + "# edited\n")
    failure = _only(_check(root, slots), "is not signed")
    assert "us:regulations/7-cfr/999/1 (" in failure


def test_an_input_module_that_is_not_rulespec_fails(passing) -> None:
    root, slots = passing
    path = root / "us-xx/policies/agency/manual/eligibility.yaml"
    data = yaml.safe_load(path.read_text())
    del data["format"]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    _sign(root)
    _only(_check(root, slots), "does not load as RuleSpec")


def test_an_input_module_that_is_not_yaml_fails_the_cli(passing, tmp_path) -> None:
    root, slots = passing
    (root / "us-xx/policies/agency/manual/eligibility.yaml").write_text("rules: [\n")
    argv = ["assemble", "--root", str(root), "--slot-map", str(slots), "--check", *KEY]
    out = tmp_path / "check.json"
    assert pa.run_programs([*argv, "--json", str(out)]) == 1
    payload = json.loads(out.read_text())
    assert payload["check"] == "fail"
    assert "inputs do not load" in payload["failures"][0]


def test_a_hand_node_not_in_the_slot_map_fails(passing) -> None:
    root, slots = passing
    path = root / PROGRAM_FILE
    spec = yaml.safe_load(path.read_text())
    spec.setdefault("transformations", []).append(
        {"pattern": "all_of", "name": "hand_gate", "conditions": ["a", "b"]}
    )
    header = "".join(
        line + "\n" for line in path.read_text().splitlines() if line.startswith("#")
    )
    path.write_text(header + yaml.safe_dump(spec, sort_keys=False))
    failure = _only(_check(root, slots), "hand node 'hand_gate'")
    assert "not a listed exception" in failure


def test_a_fill_without_stated_by_fails(tmp_path: Path) -> None:
    root = tmp_path / "rulespec-us"
    _tree(root)
    _sign(root)
    slots = _slot_map(
        tmp_path / "slots.yaml",
        fills=[
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/eligibility#xx_unit_passes_test",
            }
        ],
    )
    _commit_generated(root, slots)
    _only(_check(root, slots), "fill state_eligible has no stated_by")


def test_a_refusal_fails(tmp_path: Path) -> None:
    root = tmp_path / "rulespec-us"
    _tree(root)
    _write(
        root,
        "us-xx/policies/agency/manual/daily.yaml",
        {
            "format": "rulespec/v1",
            "module": {
                "source_verification": {
                    "corpus_citation_path": "us-xx/manual/agency/daily"
                }
            },
            "rules": [
                _rule("xx_daily_test", "Household", "Judgment", "x", period="Day")
            ],
        },
    )
    _sign(root)
    slots = _slot_map(
        tmp_path / "slots.yaml",
        fills=[
            {
                "slot": "state_eligible",
                "op": "alias",
                "from": "us-xx:policies/agency/manual/daily#xx_daily_test",
                "stated_by": "us-xx/manual/agency/daily",
            }
        ],
    )
    _commit_generated(root, slots)
    _only(_check(root, slots), "refused alias state_eligible")


def test_an_import_outside_the_pool_fails(tmp_path: Path) -> None:
    root = tmp_path / "rulespec-us"
    _tree(root)
    path = root / "us-xx/policies/agency/manual/root.yaml"
    data = yaml.safe_load(path.read_text())
    data["imports"].append("us:statutes/7/9999")
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    _write(root, "us/statutes/7/9999.yaml", {"format": "rulespec/v1", "rules": []})
    _sign(root)
    slots = _slot_map(tmp_path / "slots.yaml")
    _commit_generated(root, slots)
    failure = _only(_check(root, slots), "us:statutes/7/9999 is not indexed")
    assert "signature cannot be checked" in failure


def test_a_missing_committed_file_fails(passing) -> None:
    root, slots = passing
    (root / PROGRAM_FILE).unlink()
    _only(_check(root, slots), "unreadable")


def test_cli_check_passes_and_never_writes(passing, tmp_path: Path, capsys) -> None:
    root, slots = passing
    before = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    argv = ["assemble", "--root", str(root), "--slot-map", str(slots), "--check", *KEY]
    assert pa.run_programs(argv) == 0
    assert "--check: pass" in capsys.readouterr().out
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert pa.run_programs([*argv, "--emit", str(tmp_path / "x.yaml")]) == 2
    assert pa.run_programs([*argv, "--json", str(root / "x.json")]) == 2


def test_cli_check_fails_closed_on_a_difference(passing, capsys) -> None:
    root, slots = passing
    path = root / PROGRAM_FILE
    path.write_bytes(path.read_bytes().replace(b"program_benefit", b"other", 1))
    argv = ["assemble", "--root", str(root), "--slot-map", str(slots), "--check", *KEY]
    assert pa.run_programs(argv) == 1
    assert "FAIL" in capsys.readouterr().err


def test_a_federal_manifest_of_the_earlier_layout_signs(passing) -> None:
    root, slots = passing
    federal = "us/regulations/7-cfr/999/1.yaml"
    _sign(root, skip=(federal,))
    digest = hashlib.sha256((root / federal).read_bytes()).hexdigest()
    payload = _manifest(
        root, [{"path": "regulations/7-cfr/999/1.yaml", "sha256": digest}]
    )
    cli._sign_applied_encoding_manifest(payload, BROKER)
    legacy = root / ".axiom" / "encoding-manifests" / "regulations" / "999.json"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    legacy.write_text(json.dumps(payload))
    assert _check(root, slots) == []


def _weak_reason(root: Path, slots: Path, **sign) -> str:
    _sign(root, skip=("us-xx/policies/agency/manual/eligibility.yaml",))
    rel = "us-xx/policies/agency/manual/eligibility.yaml"
    digest = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    broker = sign.pop("broker", BROKER)
    payload = _manifest(root, [{"path": rel, "sha256": digest}], **sign)
    if broker is not None:
        cli._sign_applied_encoding_manifest(payload, broker)
    (root / ".axiom" / "encoding-manifests" / "weak.json").write_text(
        json.dumps(payload)
    )
    return _only(_check(root, slots), "eligibility.yaml) is not signed")


def test_an_unsigned_manifest_does_not_sign(passing) -> None:
    root, slots = passing
    assert "no ed25519 signature" in _weak_reason(root, slots, broker=None)


def test_a_manifest_signed_by_another_key_does_not_sign(passing) -> None:
    root, slots = passing
    reason = _weak_reason(root, slots, broker=_other_broker())
    assert "unknown encoder apply manifest signing key" in reason


def test_a_manifest_with_a_bad_signature_does_not_sign(passing) -> None:
    root, slots = passing
    rel = "us-xx/policies/agency/manual/eligibility.yaml"
    _sign(root, skip=(rel,))
    digest = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    payload = _manifest(root, [{"path": "x.yaml", "sha256": "0" * 64}])
    cli._sign_applied_encoding_manifest(payload, BROKER)
    payload["applied_files"] = [{"path": rel, "sha256": digest}]  # after signing
    (root / ".axiom" / "encoding-manifests" / "forged.json").write_text(
        json.dumps(payload)
    )
    failure = _only(_check(root, slots), "eligibility.yaml) is not signed")
    assert "invalid encoder apply manifest signature" in failure


def test_a_manual_exception_manifest_does_not_sign(passing) -> None:
    root, slots = passing
    reason = _weak_reason(root, slots, manual_exception="hand edit")
    assert "manual_exception" in reason


def test_an_earlier_schema_manifest_does_not_sign(passing) -> None:
    root, slots = passing
    reason = _weak_reason(
        root, slots, broker=None, schema_version="axiom-encode/applied-rulespec/v1"
    )
    assert "applied-rulespec/v1" in reason


def test_a_jurisdiction_local_manifest_does_not_sign(passing) -> None:
    root, slots = passing
    rel = "us-xx/policies/agency/manual/eligibility.yaml"
    _sign(root, skip=(rel,))
    digest = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    payload = _manifest(root, [{"path": rel.removeprefix("us-xx/"), "sha256": digest}])
    cli._sign_applied_encoding_manifest(payload, BROKER)
    local = root / "us-xx" / ".axiom" / "encoding-manifests" / "local.json"
    local.parent.mkdir(parents=True)
    local.write_text(json.dumps(payload))
    failure = _only(_check(root, slots), "eligibility.yaml) is not signed")
    assert "no root encoding manifest" in failure


def test_without_a_trust_root_nothing_is_signed(passing) -> None:
    root, slots = passing
    failures = _check(root, slots, key=None)
    _only(failures, "no apply-manifest trust root")
    _only(failures, "is not signed")


def test_a_module_found_only_by_name_must_be_signed(passing) -> None:
    root, slots = passing
    # allowance.yaml fills its slot by name, with no slot-map entry.
    _sign(root, skip=("us-xx/policies/agency/manual/allowance.yaml",))
    _only(_check(root, slots), "manual/allowance (")


def test_a_manifest_that_does_not_parse_fails(passing) -> None:
    root, slots = passing
    (root / ".axiom" / "encoding-manifests" / "list.json").write_text("[1, 2]")
    (root / ".axiom" / "encoding-manifests" / "broken.json").write_text("{")
    failures = _check(root, slots)
    _only(failures, "list.json is not an apply manifest")
    _only(failures, "broken.json does not parse")


@pytest.mark.parametrize(
    "program_file",
    [
        "../decoy.yaml",
        "/tmp/decoy.yaml",
        "programs/us-xx/other/fy-2026.yaml",
        "programs/us-xx/snap/../snap/fy-2026.yaml",
        "programs/us-xx/snap/fy.json",
    ],
)
def test_program_file_must_be_the_programs_own_path(
    passing, tmp_path: Path, program_file: str
) -> None:
    root, slots = passing
    data = yaml.safe_load(slots.read_text())
    data["program_file"] = program_file
    slots.write_text(yaml.safe_dump(data, sort_keys=False))
    _only(_check(root, slots), "program_file")


def test_malformed_module_shapes_fail_closed(passing) -> None:
    root, slots = passing
    path = root / "us-xx/policies/agency/manual/root.yaml"
    data = yaml.safe_load(path.read_text())
    data["imports"] = 5
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    _only(_check(root, slots), "inputs do not load")
    data["imports"] = ["us:regulations/7-cfr/999/1", 7]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    _only(_check(root, slots), "imports must be a list of strings")
    data["imports"] = ["us:regulations/7-cfr/999/1"]
    data["rules"][0]["versions"] = 5
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    _only(_check(root, slots), "versions must be a list")


def test_the_generated_bytes_are_pinned_to_the_generator_version(passing) -> None:
    root, slots = passing
    text = (root / PROGRAM_FILE).read_bytes()
    # Changing the generated bytes for the same inputs needs a new
    # GENERATOR_VERSION; update both together.
    assert pa.GENERATOR_VERSION == 2
    assert (
        hashlib.sha256(
            text.replace(pa.load_slot_map(slots).sha256.encode(), b"<slot-map>")
        ).hexdigest()
        == GOLDEN_V2
    )


def _check_all_tree(tmp_path: Path) -> Path:
    root = tmp_path / "rulespec-us"
    _tree(root)
    _sign(root)
    slots = _slot_map(root / SLOT_MAP_FILE)
    _commit_generated(root, slots)
    return root


def test_check_all_passes_and_checks_each_slot_map(tmp_path: Path, capsys) -> None:
    root = _check_all_tree(tmp_path)
    argv = ["assemble", "--root", str(root), "--check-all", *KEY]
    assert pa.run_programs(argv) == 0
    assert "1 checked" in capsys.readouterr().out


def test_check_all_fails_on_a_generated_file_without_a_slot_map(tmp_path) -> None:
    root = _check_all_tree(tmp_path)
    (root / SLOT_MAP_FILE).unlink()
    results = pa.check_all(root, pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64))
    assert "without its slot map" in results[PROGRAM_FILE][0]


def test_check_all_fails_when_a_slot_map_names_another_file(tmp_path) -> None:
    root = _check_all_tree(tmp_path)
    other = root / "programs/us-xx/snap/fy-2027.slot-map.yaml"
    other.write_bytes((root / SLOT_MAP_FILE).read_bytes())
    results = pa.check_all(root, pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64))
    assert (
        "it must be 'programs/us-xx/snap/fy-2027.yaml'"
        in results["programs/us-xx/snap/fy-2027.slot-map.yaml"][0]
    )


def test_check_all_fails_on_a_hand_edit(tmp_path) -> None:
    root = _check_all_tree(tmp_path)
    path = root / PROGRAM_FILE
    path.write_text(path.read_text() + "# reviewed\n")
    results = pa.check_all(root, pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64))
    _only(results[SLOT_MAP_FILE], "committed bytes differ")


def test_check_command_line_is_strict(passing, tmp_path: Path) -> None:
    root, slots = passing
    base = ["assemble", "--root", str(root)]
    assert pa.run_programs([*base, "--check", *KEY]) == 2
    assert pa.run_programs([*base, "--check-all", "--slot-map", str(slots)]) == 2
    assert pa.run_programs([*base, "--check", "--check-all", *KEY]) == 2
    assert (
        pa.run_programs(
            [*base, "--slot-map", str(slots), "--check", "--base-ref", "x", *KEY]
        )
        == 2
    )
    bad = ["--apply-public-key", "not base64"]
    assert pa.run_programs([*base, "--slot-map", str(slots), "--check", *bad]) == 2


def test_a_tool_pin_mismatch_fails(passing) -> None:
    root, slots = passing
    _pin(root, "0.0.1")
    failure = _only(_check(root, slots), "tool pin mismatch")
    assert "'0.0.1'" in failure and pa._encoder_version() in failure


def test_a_missing_tool_pin_fails(passing) -> None:
    root, slots = passing
    (root / ".axiom" / "workflow-toolchain.toml").unlink()
    _only(_check(root, slots), "tool pin cannot be read")


def test_yaml_aliases_in_the_committed_file_are_refused(passing) -> None:
    root, slots = passing
    path = root / PROGRAM_FILE
    path.write_text(path.read_text() + "x: &a [1]\ny: *a\n")
    failures = _check(root, slots)
    _only(failures, "aliases are refused")
    _only(failures, "committed bytes differ")


def test_a_symlinked_program_file_fails(passing, tmp_path: Path) -> None:
    root, slots = passing
    path = root / PROGRAM_FILE
    outside = tmp_path / "outside.yaml"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    _only(_check(root, slots), "is a symlink or under one")


def test_a_symlinked_input_module_fails(passing, tmp_path: Path) -> None:
    root, slots = passing
    path = root / "us-xx/policies/agency/manual/eligibility.yaml"
    outside = tmp_path / "eligibility.yaml"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
    _only(_check(root, slots), "eligibility.yaml) is a symlink or under one")


def test_check_all_refuses_a_root_that_is_not_a_checkout(tmp_path: Path) -> None:
    results = pa.check_all(tmp_path / "missing", None)
    assert "not a RuleSpec checkout" in next(iter(results.values()))[0]
    argv = ["assemble", "--root", str(tmp_path), "--check-all", *KEY]
    assert pa.run_programs(argv) == 1


def test_check_all_fails_on_a_slot_map_that_does_not_load(tmp_path: Path) -> None:
    root = _check_all_tree(tmp_path)
    (root / SLOT_MAP_FILE).write_text("schema: other\n")
    results = pa.check_all(root, pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64))
    _only(results[SLOT_MAP_FILE], "slot map does not load")


def _git(root: Path, *args: str) -> str:
    import os
    import subprocess

    # A minimal environment: no GIT_* variable, no global or system config.
    env = {
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(root),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
    }
    return subprocess.run(
        [
            "git",
            "-C",
            str(root),
            "-c",
            "user.name=t",
            "-c",
            "user.email=t@t",
            "-c",
            "commit.gpgsign=false",
            "-c",
            "core.hooksPath=/dev/null",
            *args,
        ],
        env=env,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def test_check_all_keeps_a_slot_map_of_the_base(tmp_path: Path) -> None:
    root = _check_all_tree(tmp_path)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--no-verify", "-m", "base")
    base = _git(root, "rev-parse", "HEAD")
    verifier = pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64)
    assert not any(pa.check_all(root, verifier, base).values())
    # Hand-edit, drop the header and the slot map in one change.
    path = root / PROGRAM_FILE
    body = [line for line in path.read_text().splitlines() if not line.startswith("#")]
    path.write_text("\n".join(body) + "\nextra: 1\n")
    (root / SLOT_MAP_FILE).unlink()
    assert not any(pa.check_all(root, verifier).values())  # no base: unseen
    results = pa.check_all(root, verifier, base)
    assert "slot map removed" in results[SLOT_MAP_FILE][0]
    # A rename of the program file in the same change is refused too.
    path.rename(root / "programs/us-xx/snap/fy-2026b.yaml")
    results = pa.check_all(root, verifier, base)
    assert "fy-2026b.yaml stay" in results[SLOT_MAP_FILE][0]
    path.write_bytes((root / "programs/us-xx/snap/fy-2026b.yaml").read_bytes())
    (root / "programs/us-xx/snap/fy-2026b.yaml").unlink()
    for ref in ("no-such-ref", "--output=x", f"{base}:programs"):
        bad = pa.check_all(root, verifier, ref)
        assert any("is not a commit" in items[0] for items in bad.values()), ref


def test_check_all_refuses_a_tool_pin_mismatch_without_slot_maps(tmp_path) -> None:
    root = _check_all_tree(tmp_path)
    (root / SLOT_MAP_FILE).unlink()
    (root / PROGRAM_FILE).unlink()
    _pin(root, "0.0.1")
    results = pa.check_all(root, None)
    assert "tool pin mismatch" in results[str(root)][0]


def test_check_all_refuses_a_symlinked_directory_under_programs(tmp_path) -> None:
    root = _check_all_tree(tmp_path)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--no-verify", "-m", "base")
    base = _git(root, "rev-parse", "HEAD")
    hidden = root / "docs" / "hidden"
    hidden.parent.mkdir()
    (root / "programs/us-xx/snap").rename(hidden)
    (root / "programs/us-xx/snap").symlink_to(hidden, target_is_directory=True)
    path = hidden / "fy-2026.yaml"
    path.write_text(path.read_text() + "# hand edit\n")
    verifier = pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64)
    for ref in (None, base):
        results = pa.check_all(root, verifier, ref)
        assert "is a symlink" in results["programs/us-xx/snap"][0]
    argv = ["assemble", "--root", str(root), "--check-all", *KEY]
    assert pa.run_programs(argv) == 1


def test_check_all_refuses_a_symlinked_slot_map(tmp_path: Path) -> None:
    root = _check_all_tree(tmp_path)
    outside = tmp_path / "outside.slot-map.yaml"
    (root / SLOT_MAP_FILE).rename(outside)
    (root / SLOT_MAP_FILE).symlink_to(outside)
    results = pa.check_all(root, pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64))
    _only(results[SLOT_MAP_FILE], "is a symlink")
    argv = ["assemble", "--root", str(root), "--check-all", *KEY]
    assert pa.run_programs(argv) == 1


def test_check_all_allows_a_period_rename_of_both_files(tmp_path: Path) -> None:
    root = _check_all_tree(tmp_path)
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--no-verify", "-m", "base")
    base = _git(root, "rev-parse", "HEAD")
    (root / PROGRAM_FILE).unlink()
    data = yaml.safe_load((root / SLOT_MAP_FILE).read_text())
    (root / SLOT_MAP_FILE).unlink()
    data["program_file"] = "programs/us-xx/snap/fy-2027.yaml"
    slots = root / "programs/us-xx/snap/fy-2027.slot-map.yaml"
    slots.write_text(yaml.safe_dump(data, sort_keys=False))
    (root / data["program_file"]).write_bytes(_assemble(root, slots).text)
    verifier = pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64)
    assert not any(pa.check_all(root, verifier, base).values())


def test_an_input_module_under_a_symlinked_directory_fails(
    passing, tmp_path: Path
) -> None:
    root, slots = passing
    outside = tmp_path / "policies"
    (root / "us-xx/policies").rename(outside)
    (root / "us-xx/policies").symlink_to(outside, target_is_directory=True)
    _only(_check(root, slots), "is a symlink or under one")


ACKNOWLEDGED = {
    "slot": "program_benefit",
    "reason": "no encoded unit states the eligibility gate yet",
    "since": "2026-12-19",
    "unit": "us/statute/7/2014/a",
}


def _acknowledge(slots: Path, entries) -> Path:
    payload = yaml.safe_load(slots.read_text())
    payload["acknowledged_incomplete"] = entries
    slots.write_text(yaml.safe_dump(payload, sort_keys=False))
    return slots


def test_an_acknowledged_output_is_reported_and_passes(
    passing, tmp_path: Path, capsys
) -> None:
    root, slots = passing
    _acknowledge(slots, [ACKNOWLEDGED])
    text = _commit_generated(root, slots).decode()
    assert (
        "# Acknowledged incomplete: program_benefit since 2026-12-19, until "
        "us/statute/7/2014/a lands: no encoded unit states the eligibility gate yet"
    ) in text.splitlines()[:8]
    spec = yaml.safe_load(text)
    assert spec["acknowledged_incomplete"] == ["program_benefit"]
    assert _check(root, slots) == []

    out = tmp_path / "check.json"
    argv = ["assemble", "--root", str(root), "--slot-map", str(slots), "--check", *KEY]
    assert pa.run_programs([*argv, "--json", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "acknowledged incomplete in" in printed
    assert "program_benefit since 2026-12-19" in printed
    assert "1 acknowledged incomplete" in printed
    payload = json.loads(out.read_text())
    assert payload["acknowledged_incomplete"] == {str(slots): [ACKNOWLEDGED]}
    assert payload["report"]["acknowledged_incomplete"] == [ACKNOWLEDGED]


def test_removing_the_reason_line_from_the_committed_file_fails(passing) -> None:
    root, slots = passing
    _acknowledge(slots, [ACKNOWLEDGED])
    text = _commit_generated(root, slots).decode()
    kept = [line for line in text.splitlines(True) if "Acknowledged" not in line]
    (root / PROGRAM_FILE).write_text("".join(kept))
    _only(_check(root, slots), "committed bytes differ from the generated bytes")


@pytest.mark.parametrize(
    ("entry", "needle"),
    [
        ("program_benefit", "exactly slot, reason, since and unit"),
        ({**ACKNOWLEDGED, "reason": ""}, "reason must be a non-empty string"),
        ({**ACKNOWLEDGED, "since": "19 Dec 2026"}, "since must be a date"),
        ({**ACKNOWLEDGED, "slot": "not_an_output"}, "is not an output"),
        ({**ACKNOWLEDGED, "reason": "two\nlines"}, "one line of plain text"),
        ({**ACKNOWLEDGED, "reason": "x\u2028outputs: [a]"}, "one line of plain text"),
        ({**ACKNOWLEDGED, "reason": "x\x85auto_gate_outputs: [a]"}, "one line"),
        ({**ACKNOWLEDGED, "reason": "x\u2029y"}, "one line of plain text"),
        ({**ACKNOWLEDGED, "reason": "looks \u202eright"}, "one line of plain text"),
        ({**ACKNOWLEDGED, "since": "2026-02-31"}, "since must be a date"),
        ({k: v for k, v in ACKNOWLEDGED.items() if k != "unit"}, "exactly slot"),
        ({**ACKNOWLEDGED, "owner": "x"}, "exactly slot"),
        ({**ACKNOWLEDGED, "unit": 7}, "unit must be a non-empty string"),
        (
            {**ACKNOWLEDGED, "since": datetime.datetime(2026, 12, 19, 10)},
            "since must be a date",
        ),
    ],
)
def test_an_acknowledged_entry_without_reason_date_or_unit_fails(
    passing, entry, needle
) -> None:
    root, slots = passing
    _acknowledge(slots, [entry])
    failure = _only(_check(root, slots), "inputs do not load")
    assert needle in failure


def test_a_failing_check_still_prints_the_acknowledged_outputs(passing, capsys) -> None:
    root, slots = passing
    _acknowledge(slots, [ACKNOWLEDGED])
    text = _commit_generated(root, slots).decode()
    kept = [line for line in text.splitlines(True) if "Acknowledged" not in line]
    (root / PROGRAM_FILE).write_text("".join(kept))
    argv = ["assemble", "--root", str(root), "--slot-map", str(slots), "--check", *KEY]
    assert pa.run_programs(argv) != 0
    printed = capsys.readouterr().out
    assert "acknowledged incomplete in" in printed
    assert "program_benefit since 2026-12-19" in printed


def test_an_output_listed_twice_fails(passing) -> None:
    root, slots = passing
    _acknowledge(slots, [ACKNOWLEDGED, ACKNOWLEDGED])
    _only(_check(root, slots), "listed twice")


def test_check_all_prints_the_acknowledged_outputs(tmp_path: Path, capsys) -> None:
    root = tmp_path / "rulespec-us"
    _tree(root)
    _sign(root)
    slots = _acknowledge(_slot_map(root / SLOT_MAP_FILE), [ACKNOWLEDGED])
    _commit_generated(root, slots)
    argv = ["assemble", "--root", str(root), "--check-all", *KEY]
    assert pa.run_programs(argv) == 0
    printed = capsys.readouterr().out
    assert f"acknowledged incomplete in {SLOT_MAP_FILE}: program_benefit" in printed
    assert "1 acknowledged incomplete" in printed


def test_an_unquoted_date_is_accepted(passing) -> None:
    root, slots = passing
    text = slots.read_text()
    payload = yaml.safe_load(text)
    payload["acknowledged_incomplete"] = [ACKNOWLEDGED]
    dumped = yaml.safe_dump(payload, sort_keys=False).replace(
        "since: '2026-12-19'", "since: 2026-12-19"
    )
    assert "since: 2026-12-19" in dumped
    slots.write_text(dumped)
    assert pa.load_slot_map(slots).acknowledged_incomplete[0].since == "2026-12-19"


def _twin(root: Path) -> None:
    """A second pool module that defines the same slot on the same entity."""

    _write(
        root,
        f"{STATE}/allowance-twin.yaml",
        _module(
            "us-xx/manual/agency/allowance-twin",
            [_rule("state_allowance", "Household", "Money", "rent_owed", unit="USD")],
        ),
    )


def test_two_producers_of_one_slot_fail_even_when_signed_and_regenerated(
    passing, tmp_path: Path
) -> None:
    # Known-bad case from the route-N probe (R2, variant V4): a new module at a
    # new path defines a slot that an older module already defines on the same
    # entity. The walk leaves the slot unfilled without a refusal; the binding
    # check must fail on it, also when every input is signed and the committed
    # file is the generated bytes.
    root, slots = passing
    _twin(root)
    _sign(root)
    _commit_generated(root, slots)
    failures = _check(root, slots)
    assert len(failures) == 1, failures
    failure = _only(failures, "more than one producer")
    assert "state_allowance" in failure
    assert "us-xx:policies/agency/manual/allowance-twin" in failure


def test_a_select_fill_resolves_two_producers(passing, tmp_path: Path) -> None:
    root, _ = passing
    _twin(root)
    fills = [
        {
            "slot": "state_allowance",
            "op": "select",
            "from": "us-xx:policies/agency/manual/allowance-twin#state_allowance",
            "stated_by": "us-xx/manual/agency/allowance-twin",
        }
    ]
    slots = _slot_map(tmp_path / "slots-select.yaml", fills=fills)
    _sign(root)
    _commit_generated(root, slots)
    assert _check(root, slots) == []
