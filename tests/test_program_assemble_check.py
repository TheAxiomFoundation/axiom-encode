"""`programs assemble --check`: the regeneration check fails closed.

Each known-bad case changes one input of a passing tree and must fail with a
message that names the cause.
"""

from __future__ import annotations

import base64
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
    FACTS,
    FEDERAL,
    STATE,
    _assemble,
    _module,
    _rule,
    _second_base_amount,
    _slot_map,
    _tree,
    _write,
    write_facts,
)

PROGRAM_FILE = "programs/us-xx/snap/fy-2026.yaml"
KEY = ("--apply-public-key", TEST_APPLY_PUBLIC_KEY_B64)
SLOT_MAP_FILE = ".axiom/composer/us-xx/snap/fy-2026.slot-map.yaml"
#: sha256 of the fixture's generated file (slot map digest masked) under
#: GENERATOR_VERSION 3.
GOLDEN_V3 = "9d7f8510907b4b44cea43ecb81da9af42c8d3c7f78469e2f11d5522f3264c83f"
#: The commit that the tests run as, and that the checkouts pin.
COMMIT = "c" * 40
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
        "run_id": "1",
        "generated_at": "2026-01-02T00:00:00+00:00",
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

    Also pins the running commit as the checkout's composer, and lists the
    facts that the made-up program asks for.
    """

    _pin(root)
    if not (root / ".axiom" / "composer").exists():
        write_facts(root, FACTS)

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


def _pin(root: Path, commit: str = COMMIT) -> None:
    path = root / ".axiom" / "workflow-toolchain.toml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "[workflow_toolchain]\n"
        # The encoder's own pin names another version: it plays no part here.
        'axiom_encode_version = "0.0.1"\n'
        f'composer_ref = "{commit}"\n'
    )


@pytest.fixture(autouse=True)
def _running(monkeypatch) -> None:
    monkeypatch.setattr(pa, "running_commit", lambda: COMMIT)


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


@pytest.mark.parametrize("command", ["--check", "--check-all"])
def test_inputs_that_do_not_load_are_a_refusal_in_the_report(
    tmp_path: Path, capsys, command: str
) -> None:
    root = _check_all_tree(tmp_path)
    (root / STATE / "eligibility.yaml").write_text("rules: [\n")
    argv = ["assemble", "--root", str(root), command, *KEY]
    if command == "--check":
        argv += ["--slot-map", str(root / SLOT_MAP_FILE)]
    assert pa.run_programs(argv) == 1
    assert "manual/eligibility.yaml: not YAML" in capsys.readouterr().err

    [failure], report = pa.check_one(root, root / SLOT_MAP_FILE, None)
    [refusal] = report["refusals"]
    assert refusal == {
        "slot": "fy-2026.slot-map.yaml",
        "op": "inputs",
        "reason": failure,
    }


def test_a_rule_in_the_program_file_fails(passing) -> None:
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
    failure = _only(_check(root, slots), "a rule of its own, 'hand_gate'")
    assert "only an encoded page states a rule" in failure


def test_a_refusal_fails(passing) -> None:
    root, slots = passing
    _second_base_amount(root)
    _sign(root)
    _commit_generated(root, slots)
    _only(_check(root, slots), "refused scope base_amount")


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


@pytest.mark.parametrize(
    "record",
    [
        {"run_id": None},
        {"tool": cli.APPLIED_ENCODING_REVIEWED_REPAIR_TOOL},
        {"tool": cli.APPLIED_ENCODING_LEGACY_EXACT_DEPENDENT_TOOL},
    ],
)
def test_only_a_signature_that_names_an_encoder_run_counts(passing, record) -> None:
    root, slots = passing
    _sign(root, **record)
    failures = _check(root, slots)
    assert len(failures) == 4
    assert all("it names no encoder run" in failure for failure in failures)


def test_the_newest_record_of_a_file_is_the_one_that_counts(passing) -> None:
    root, slots = passing
    path = root / STATE / "allowance.yaml"
    before = path.read_bytes()
    path.write_bytes(before + b"# another version\n")
    _sign(root, name="later.json", generated_at="2026-01-03T00:00:00Z")
    path.write_bytes(before)
    [failure] = _check(root, slots)
    assert "later.json is newer and lists another version of the file" in failure
    # A later record of the same bytes changes nothing.
    _sign(root, name="later.json", generated_at="2026-01-03T00:00:00Z")
    assert _check(root, slots) == []
    _sign(root, name="later.json", generated_at="soon")
    (root / ".axiom/encoding-manifests/all.json").unlink()
    _only(_check(root, slots), "it states no time")


def test_the_base_may_hold_a_newer_record(tmp_path: Path, capsys) -> None:
    root = _check_all_tree(tmp_path)
    path = root / STATE / "allowance.yaml"
    manifest = root / ".axiom/encoding-manifests/all.json"
    before, record = path.read_bytes(), manifest.read_bytes()
    path.write_bytes(before + b"# another version\n")
    _sign(root, generated_at="2026-01-03T00:00:00Z")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--no-verify", "-m", "base")
    path.write_bytes(before)
    manifest.write_bytes(record)

    argv = ["assemble", "--root", str(root), *KEY]
    one = ["--check", "--slot-map", str(root / SLOT_MAP_FILE)]
    assert pa.run_programs([*argv, "--check-all"]) == 0
    assert pa.run_programs([*argv, *one]) == 0
    capsys.readouterr()
    for command in (["--check-all"], one):
        assert pa.run_programs([*argv, *command, "--base-ref", "HEAD"]) == 1
        said = capsys.readouterr().err
        assert "all.json at HEAD is newer and lists another version" in said


def test_check_all_names_every_file_that_it_does_not_check(
    tmp_path: Path, capsys
) -> None:
    root = _check_all_tree(tmp_path)
    folder = root / "programs/us-xx/snap"
    (folder / "by-hand.yaml").write_text("program: us-xx/snap\n")
    (folder / "fy-2026.yml").write_bytes((root / PROGRAM_FILE).read_bytes())
    argv = ["assemble", "--root", str(root), "--check-all", *KEY]
    assert pa.run_programs(argv) == 0
    said = capsys.readouterr().out.splitlines()
    assert [line for line in said if line.startswith("not checked: ")] == [
        "not checked: programs/us-xx/snap/by-hand.yaml",
        "not checked: programs/us-xx/snap/fy-2026.yml",
    ]


def test_check_all_prints_the_notes_of_each_program(tmp_path: Path, capsys) -> None:
    root = _check_all_tree(tmp_path)
    away = root / "us-xx/regulations/part.yaml"
    away.parent.mkdir(parents=True)
    away.write_text("rules:\n  - name: rent_paid\n")
    argv = ["assemble", "--root", str(root), "--check-all", *KEY]
    assert pa.run_programs(argv) == 0
    assert (
        f"{SLOT_MAP_FILE}: note: rent_paid is asked as a fact, and outside the slot "
        "map's pool us-xx:regulations/part works it out"
    ) in capsys.readouterr().out.splitlines()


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
    assert pa.GENERATOR_VERSION == 3
    assert (
        hashlib.sha256(
            text.replace(pa.load_slot_map(slots).sha256.encode(), b"<slot-map>")
        ).hexdigest()
        == GOLDEN_V3
    )


def _check_all_tree(tmp_path: Path) -> Path:
    root = tmp_path / "rulespec-us"
    _tree(root)
    _sign(root)
    (root / SLOT_MAP_FILE).parent.mkdir(parents=True)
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
    name = SLOT_MAP_FILE.replace("2026", "2027")
    (root / name).write_bytes((root / SLOT_MAP_FILE).read_bytes())
    results = pa.check_all(root, pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64))
    assert "it must be 'programs/us-xx/snap/fy-2027.yaml'" in results[name][0]


CHECK_ALL = ["assemble", "--check-all", *KEY]
PAGES = "us-xx/policies/agency/manual"


def _request(root: Path, file: str = PROGRAM_FILE, **change) -> Path:
    """The slot map of ``file``: the first one's, with ``change``. ``None`` drops a key."""

    data = yaml.safe_load((root / SLOT_MAP_FILE).read_text())
    data = {**data, "program_file": file, "pending": True} | change
    path = root / pa.slot_map_of(file)
    kept = {key: value for key, value in data.items() if value is not None}
    path.write_text(yaml.safe_dump(kept, sort_keys=False))
    return path


def _pending(tmp_path: Path) -> Path:
    """A checkout whose only program is asked for and not built yet."""

    root = _check_all_tree(tmp_path)
    (root / PROGRAM_FILE).unlink()
    _request(root)
    return root


def _base(root: Path) -> list[str]:
    """Commit the checkout, and give the command that compares with that base."""

    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "--no-verify", "-m", "base")
    return [*CHECK_ALL, "--root", str(root), "--base-ref", "HEAD"]


def test_a_program_that_is_asked_for_passes_before_it_is_built(tmp_path, capsys):
    root = _check_all_tree(tmp_path)
    argv = _base(root)
    later = PROGRAM_FILE.replace("fy-2026", "from-march")
    slots = _request(root, later, period="2026-03")
    label = slots.relative_to(root).as_posix()
    for command in (argv, argv[:-2]):
        assert pa.run_programs(command) == 0
        said = capsys.readouterr().out
        assert f"{label}: asked for, not built yet" in said
        assert f"{SLOT_MAP_FILE}: asked for" not in said
        assert "pass (1 checked" in said
    one = ["assemble", "--root", str(root), "--check", "--slot-map", str(slots), *KEY]
    assert pa.run_programs(one) == 0
    said = capsys.readouterr().out
    assert "asked for, not built yet" in said and "pass (0 checked" in said
    # Whoever builds it takes the line out first.
    slots = _request(root, later, period="2026-03", pending=None)
    (root / later).write_bytes(_assemble(root, slots).text)
    assert pa.run_programs(argv) == 0
    said = capsys.readouterr().out
    assert "asked for" not in said and "pass (2 checked" in said


def test_a_missing_program_that_is_not_pending_fails(tmp_path, capsys) -> None:
    root = _pending(tmp_path)
    _request(root, pending=None)
    assert pa.run_programs([*CHECK_ALL, "--root", str(root)]) == 1
    said = capsys.readouterr()
    assert f"{PROGRAM_FILE} unreadable: [Errno 2]" in said.err
    assert "asked for" not in said.out


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"pending": False}, "pending can only be true"),
        ({"pending": "true"}, "pending can only be true"),
        ({"more": 1}, "slot map does not load"),
        ({"program": "us-xx/tanf"}, "directly under programs/us-xx/tanf/"),
        ({"period": "winter"}, "is no year, month or day"),
        ({"period": "2028-13"}, "is no year, month or day"),
        ({"period": "2028-02-30"}, "is no year, month or day"),
        ({"roots": ["us-xx:policies/agency/manual/none"]}, "agency/manual/none"),
        ({"outputs": ["no_such_output"]}, "no_such_output"),
    ],
)
def test_a_pending_request_is_checked_like_any_other(
    tmp_path, capsys, change: dict, why: str
) -> None:
    root = _pending(tmp_path)
    assert pa.run_programs([*CHECK_ALL, "--root", str(root)]) == 0
    _request(root, **change)
    capsys.readouterr()
    assert pa.run_programs([*CHECK_ALL, "--root", str(root)]) == 1
    said = capsys.readouterr()
    assert why in said.err
    assert "asked for" not in said.out


@pytest.mark.parametrize("period", ["2028-13", "2028-02-30"])
def test_a_period_is_a_real_day_for_every_request(passing, period: str) -> None:
    root, slots = passing
    slots.write_text(slots.read_text().replace("2026-01", f"'{period}'"))
    _only(_check(root, slots), "is no year, month or day")


def test_a_program_file_has_no_name_of_a_slot_map(passing) -> None:
    root, slots = passing
    slots.write_text(slots.read_text().replace("fy-2026.yaml", "fy.slot-map.yaml"))
    _only(_check(root, slots), "under programs/us-xx/snap/, and no .slot-map.yaml")


def _forged(root: Path, monkeypatch) -> None:
    """A manifest that was changed after it was signed."""

    rel = f"{PAGES}/eligibility.yaml"
    _sign(root, skip=(rel,))
    digest = hashlib.sha256((root / rel).read_bytes()).hexdigest()
    payload = _manifest(root, [{"path": "x.yaml", "sha256": "0" * 64}])
    cli._sign_applied_encoding_manifest(payload, BROKER)
    payload["applied_files"] = [{"path": rel, "sha256": digest}]
    path = root / ".axiom" / "encoding-manifests" / "forged.json"
    path.write_text(json.dumps(payload))


def _import_of_nothing(root: Path, monkeypatch) -> None:
    path = root / PAGES / "root.yaml"
    data = yaml.safe_load(path.read_text())
    data["imports"].append("us:regulations/7-cfr/999/404")
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    _sign(root)


def _broken_assembler(root: Path, monkeypatch) -> None:
    def broken(*_args, **_options):
        raise RuntimeError("nobody expected this")

    monkeypatch.setattr(pa, "assemble", broken)


@pytest.mark.parametrize(
    ("harm", "why"),
    [
        (_forged, "invalid encoder apply manifest signature"),
        (_import_of_nothing, "us:regulations/7-cfr/999/404"),
        (_broken_assembler, "RuntimeError: nobody expected this"),
    ],
)
def test_a_pending_request_passes_nothing_else(
    tmp_path, capsys, monkeypatch, harm, why: str
) -> None:
    root = _pending(tmp_path)
    harm(root, monkeypatch)
    assert pa.run_programs([*CHECK_ALL, "--root", str(root)]) == 1
    said = capsys.readouterr()
    assert why in said.err
    assert "asked for" not in said.out


def test_only_a_missing_file_is_pending(tmp_path) -> None:
    root = _pending(tmp_path)
    verifier = pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64)
    file = root / PROGRAM_FILE
    file.write_bytes(_assemble(root, root / SLOT_MAP_FILE).text)
    [why] = pa.check_all(root, verifier)[SLOT_MAP_FILE]
    assert why == f"{PROGRAM_FILE} is there, so it isn't pending"
    file.unlink()
    file.mkdir()
    _only(pa.check_all(root, verifier)[SLOT_MAP_FILE], "unreadable: [Errno 21]")
    file.rmdir()
    file.parent.rmdir()
    assert pa.check_all(root, verifier) == {SLOT_MAP_FILE: []}
    file.parent.write_text("in the way")
    _only(pa.check_all(root, verifier)[SLOT_MAP_FILE], "unreadable: [Errno 20]")


def test_a_request_of_the_base_does_not_become_pending(tmp_path, capsys) -> None:
    root = _check_all_tree(tmp_path)
    argv = _base(root)
    (root / PROGRAM_FILE).unlink()
    slots = _request(root)
    one = ["assemble", "--root", str(root), "--check", "--slot-map", str(slots), *KEY]
    for command in (argv, [*one, "--base-ref", "HEAD"]):
        assert pa.run_programs(command) == 1
        said = capsys.readouterr()
        assert f"{SLOT_MAP_FILE} at HEAD isn't pending" in said.err
        assert "asked for" not in said.out
    # It was pending at the base already.
    _git(root, "commit", "-q", "--no-verify", "-a", "-m", "pending")
    assert pa.run_programs(argv) == 0


@pytest.mark.parametrize("text", ["", "- 1", "pending: [", "pending: 1"])
def test_a_request_of_the_base_in_another_form_was_not_pending(tmp_path, text) -> None:
    root = _pending(tmp_path)
    slots = root / SLOT_MAP_FILE
    good = slots.read_text()
    slots.write_text(text)
    argv = _base(root)
    slots.write_text(good)
    assert pa.run_programs(argv) == 1


@pytest.mark.parametrize("fails", ["ls-tree", "cat-file"])
def test_a_base_that_can_not_be_read_fails_a_pending_request(
    tmp_path, capsys, monkeypatch, fails: str
) -> None:
    root = _pending(tmp_path)
    argv, git = _base(root), pa._git

    def broken(root, *args, **options):
        # The manifests and the list of all slot maps are read as before.
        ours = args[-1] == SLOT_MAP_FILE or args[:2] == ("cat-file", "blob")
        return None if ours and args[0] == fails else git(root, *args, **options)

    monkeypatch.setattr(pa, "_git", broken)
    assert pa.run_programs(argv) == 1
    assert "at HEAD" in capsys.readouterr().err


def test_without_a_pending_request_the_base_is_read_as_before(
    tmp_path, monkeypatch
) -> None:
    root = _check_all_tree(tmp_path)
    argv, listed, asked = _base(root), pa._base_files, []

    def files(root, base_ref, folder):
        asked.append(folder)
        return listed(root, base_ref, folder)

    monkeypatch.setattr(pa, "_base_files", files)
    assert pa.run_programs(argv) == 0
    assert asked == [".axiom/encoding-manifests", pa.SLOT_MAPS_ROOT]


def test_a_slot_map_stands_at_the_path_of_its_program() -> None:
    assert pa.slot_map_of(PROGRAM_FILE) == SLOT_MAP_FILE
    for name in ("x/programs/a.yaml", "programs/a.json", SLOT_MAP_FILE):
        with pytest.raises(pa.AssembleError, match="is no .yaml file under programs/"):
            pa.slot_map_of(name)


def test_check_all_refuses_a_slot_map_beside_its_program(tmp_path, capsys) -> None:
    root = _check_all_tree(tmp_path)
    beside = PROGRAM_FILE.replace(".yaml", ".slot-map.yaml")
    (root / beside).write_bytes((root / SLOT_MAP_FILE).read_bytes())
    verifier = pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64)
    results = pa.check_all(root, verifier)
    assert results[SLOT_MAP_FILE] == []
    assert "a slot map stands under .axiom/composer/" in results[beside][0]
    assert pa.not_checked(root) == []
    (root / SLOT_MAP_FILE).unlink()
    results = pa.check_all(root, verifier)
    assert "without its slot map .axiom/composer/" in results[PROGRAM_FILE][0]


@pytest.mark.parametrize(
    "folder", [".axiom", ".axiom/composer", ".axiom/composer/us-xx"]
)
def test_check_all_refuses_a_symlinked_folder_of_slot_maps(tmp_path, folder) -> None:
    root = _check_all_tree(tmp_path)
    (root / folder).rename(tmp_path / "elsewhere")
    (root / folder).symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    results = pa.check_all(root, pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64))
    _only(results[folder], "is a symlink")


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
    _pin(root, "d" * 40)
    failure = _only(_check(root, slots), "tool pin mismatch")
    assert "d" * 40 in failure and COMMIT in failure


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
    _pin(root, "d" * 40)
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
    slots = root / pa.slot_map_of(data["program_file"])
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
    # entity. The walk leaves the slot unfilled; the binding check must fail on
    # it, also when every input is signed and the committed file is the generated
    # bytes.
    root, slots = passing
    _twin(root)
    _sign(root)
    _commit_generated(root, slots)
    failures = _check(root, slots)
    assert len(failures) == 1, failures
    failure = _only(failures, "refused open state_allowance")
    assert "both work it out" in failure
    assert "us-xx:policies/agency/manual/allowance-twin" in failure


def test_the_import_of_the_reader_resolves_two_producers(passing) -> None:
    root, slots = passing
    _twin(root)
    path = root / FEDERAL
    data = yaml.safe_load(path.read_text())
    data["imports"] = ["us-xx:policies/agency/manual/allowance"]
    path.write_text(yaml.safe_dump(data, sort_keys=False))
    _sign(root)
    _commit_generated(root, slots)
    assert _check(root, slots) == []
