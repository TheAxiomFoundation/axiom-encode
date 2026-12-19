"""`programs assemble --check`: the regeneration check fails closed.

Each known-bad case changes one input of a passing tree and must fail with a
message that names the cause.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
import yaml

from axiom_encode import program_assemble as pa
from tests.test_program_assemble import _assemble, _rule, _slot_map, _tree, _write

PROGRAM_FILE = "programs/us-xx/snap/fy-2026.yaml"


def _sign(root: Path, skip: tuple[str, ...] = ()) -> None:
    """Write one encoding manifest listing every module file's sha256."""

    applied = []
    for path in sorted(root.glob("us*/**/*.yaml")):
        rel = path.relative_to(root).as_posix()
        if rel in skip:
            continue
        applied.append(
            {"path": rel, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
        )
    manifest = root / ".axiom" / "encoding-manifests" / "all.json"
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps({"applied_files": applied}))


def _commit_generated(root: Path, slots: Path) -> bytes:
    text = _assemble(root, slots).text
    (root / PROGRAM_FILE).write_bytes(text)
    return text


def _check(root: Path, slots: Path) -> list[str]:
    loaded = pa.load_slot_map(slots)
    prefixes = sorted({*loaded.pool, *loaded.roots, *loaded.report_unread})
    modules = pa.index_modules(root, prefixes)
    assembly = pa.assemble(loaded, modules)
    return pa.check_generated(loaded, modules, assembly, root / loaded.program_file)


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
    _only(_check(root, slots), "us:regulations/7-cfr/999/1 (")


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
    argv = ["assemble", "--root", str(root), "--slot-map", str(slots), "--check"]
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
    argv = ["assemble", "--root", str(root), "--slot-map", str(slots), "--check"]
    assert pa.run_programs(argv) == 0
    assert "--check: pass" in capsys.readouterr().out
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == before
    assert pa.run_programs([*argv, "--emit", str(tmp_path / "x.yaml")]) == 2
    assert pa.run_programs([*argv, "--json", str(root / "x.json")]) == 2


def test_cli_check_fails_closed_on_a_difference(passing, capsys) -> None:
    root, slots = passing
    path = root / PROGRAM_FILE
    path.write_bytes(path.read_bytes().replace(b"program_benefit", b"other", 1))
    argv = ["assemble", "--root", str(root), "--slot-map", str(slots), "--check"]
    assert pa.run_programs(argv) == 1
    assert "FAIL" in capsys.readouterr().err


def test_a_federal_manifest_of_the_earlier_layout_signs(passing) -> None:
    root, slots = passing
    federal = "us/regulations/7-cfr/999/1.yaml"
    _sign(root, skip=(federal,))
    legacy = root / ".axiom" / "encoding-manifests" / "regulations" / "999.json"
    legacy.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256((root / federal).read_bytes()).hexdigest()
    legacy.write_text(
        json.dumps(
            {
                "applied_files": [
                    {"path": "regulations/7-cfr/999/1.yaml", "sha256": digest}
                ]
            }
        )
    )
    assert _check(root, slots) == []
