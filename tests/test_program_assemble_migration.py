"""`programs assemble --check`: when a metadata migration goes back to a run.

A migration signs a file that no run signed in this form. It counts if its receipt
replays, if the contents before and after are the signed ones, and if the record
before it goes back to a run. Each test but the first ones breaks one of these.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from axiom_encode import cli
from axiom_encode import program_assemble as pa
from axiom_encode import retired_source_metadata as metadata
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64
from tests.test_program_assemble import STATE, _slot_map, _tree
from tests.test_program_assemble_check import (
    BROKER,
    _check,
    _commit_generated,
    _git,
    _manifest,
    _other_broker,
    _running,  # noqa: F401  (every test runs as the pinned commit)
    _sign,
)

FILE, OTHER = f"{STATE}/allowance.yaml", f"{STATE}/eligibility.yaml"
RUN = {"tool": "axiom-encode promote-reviewed-candidate", "run_id": "1"}


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


class Checkout:
    """A made-up checkout. Two of its files still have metadata of the old form."""

    def __init__(self, folder: Path) -> None:
        self.root, self.day = folder / "rulespec-us", 1
        _tree(self.root)
        for path in (FILE, OTHER):
            document = yaml.safe_load(self.read(path))
            document["module"]["source_verification"] |= {
                "source_urls": ["https://example.org/manual"],
                "values": {"amount": 1},
            }
            text = yaml.safe_dump(document, sort_keys=False)
            # The migration takes a list only with the indentation of our files.
            text = text.replace("    - https://", "      - https://")
            self.write(path, text.encode())
        _sign(self.root, skip=(FILE, OTHER))
        for path in (FILE, OTHER):
            self.sign(path, **RUN)
        _git(self.root, "init", "-q")
        self.commit()
        self.slots = _slot_map(folder / "slots.yaml")

    def read(self, path: str) -> bytes:
        return (self.root / path).read_bytes()

    def write(self, path: str, raw: bytes) -> None:
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(raw)

    def commit(self) -> str:
        _git(self.root, "add", "-A")
        _git(self.root, "commit", "-q", "--no-verify", "--allow-empty", "-m", "x")
        return _git(self.root, "rev-parse", "HEAD").strip()

    def record(self, path: str) -> str:
        return f".axiom/encoding-manifests/{path.removesuffix('.yaml')}.json"

    def sign(self, path: str, broker=BROKER, **fields) -> None:
        """The newest record of this file, with the content that it has now."""
        self.day += 1
        payload = {
            **_manifest(
                self.root, [{"path": path, "sha256": sha(self.read(path))}], **fields
            ),
            "generated_at": f"2026-02-{self.day:02}T00:00:00+00:00",
        }
        if "run_id" not in fields:
            del payload["run_id"]
        if broker:
            cli._sign_applied_encoding_manifest(payload, broker)
        self.write(self.record(path), json.dumps(payload).encode())

    def migrate(
        self,
        path: str = FILE,
        *,
        plan: str = metadata.PLAN_SCHEMA_V2,
        binds: Callable[[dict], dict] = lambda binding: binding,
        after: Callable[[bytes], bytes] = lambda raw: raw,
        receipt: Callable[[dict], None] | None = None,
        **fields,
    ) -> None:
        """What the migration command writes; the options make it write a fault."""
        base, raw = self.commit(), self.read(self.record(path))
        prior = {"path": self.record(path), "sha256": sha(raw)}
        planned = {"schema_version": plan, "base_commit": base, "modules": [path]}
        made = metadata.build_migration(
            metadata.load_plan_bytes(json.dumps(planned).encode()),
            base_tree=_git(self.root, "rev-parse", f"{base}^{{tree}}").strip(),
            base_files=cli._retired_source_metadata_base_files(self.root, base),
            prior_manifests={path: binds(prior)},
        )
        text, name = made.receipt_bytes, made.receipt_relative
        [file] = made.files
        self.write(path, after(file.after))
        if receipt:
            changed = json.loads(text)
            receipt(changed)
            del changed["identity_sha256"]
            identity = metadata.receipt_identity_sha256(changed)
            changed["identity_sha256"] = identity
            text = metadata.canonical_json_bytes(changed) + b"\n"
            name = metadata.RECEIPT_DIR / f"{identity}.json"
        self.write(name.as_posix(), text)
        binding = {"receipt_path": name.as_posix(), "receipt_sha256": sha(text)}
        own = {
            "tool": cli.RETIRED_SOURCE_METADATA_TOOL,
            "retired_source_metadata": binding,
            "prior_manifest": binds({**prior, "manifest": json.loads(raw)}),
        }
        self.sign(path, **{**own, **fields})

    @property
    def receipt(self) -> Path:
        [file] = (self.root / metadata.RECEIPT_DIR).iterdir()
        return file

    def says(self, path: str = FILE) -> str | None:
        """Why the newest record of this file doesn't count; None if it does."""
        verifier = pa._apply_verifier(TEST_APPLY_PUBLIC_KEY_B64)
        wanted = {path: sha(self.read(path))}
        evidence = pa.signing_evidence(self.root, wanted, verifier)
        assert not evidence.failures
        if evidence.signed:
            assert not evidence.weak
            return None
        [[reason]] = evidence.weak.values()
        return reason


@pytest.fixture
def checkout(tmp_path: Path) -> Checkout:
    return Checkout(tmp_path)


# --- what counts --------------------------------------------------------------


@pytest.mark.parametrize("plan", metadata.PLAN_SCHEMAS[:2])
@pytest.mark.parametrize(
    "run", [RUN, {"tool": cli.APPLIED_ENCODING_MODEL_TOOL, "backend": "codex"}]
)
def test_a_migration_over_a_run_counts(checkout, plan, run) -> None:
    checkout.sign(FILE, **run)
    rules = yaml.safe_load(checkout.read(FILE))["rules"]
    checkout.migrate(plan=plan)
    document = yaml.safe_load(checkout.read(FILE))
    assert "values" not in document["module"]["source_verification"]
    assert document["rules"] == rules
    _commit_generated(checkout.root, checkout.slots)
    assert _check(checkout.root, checkout.slots) == []


def test_a_migration_over_a_migration_counts(checkout) -> None:
    checkout.migrate(plan=metadata.PLAN_SCHEMA)
    assert b"source_urls" in checkout.read(FILE)
    checkout.migrate(plan=metadata.PLAN_SCHEMA_V2)
    assert b"source_urls" not in checkout.read(FILE)
    assert checkout.says() is None


# --- the content --------------------------------------------------------------


def another_formula(raw: bytes) -> bytes:
    assert raw.count(b"rent_paid") == 1
    return raw.replace(b"rent_paid", b"2 * rent_paid")


def test_a_migration_that_changed_a_formula_doesnt_count(checkout) -> None:
    """The record is signed for this very content."""
    checkout.migrate(after=another_formula)
    assert "its receipt gives the file another content" in checkout.says()


def test_nor_if_its_receipt_names_that_content(checkout) -> None:
    def lie(receipt: dict) -> None:
        receipt["files"][0]["after_sha256"] = sha(checkout.read(FILE))

    checkout.migrate(after=another_formula, receipt=lie)
    assert "does not equal deterministic replay" in checkout.says()


def test_the_content_before_is_the_one_that_the_run_signed(checkout) -> None:
    """Somebody changed the file after the run, and the migration goes on from there."""
    checkout.write(FILE, another_formula(checkout.read(FILE)))
    checkout.migrate()
    assert "the record before it lists another content" in checkout.says()


def test_a_plan_that_gives_a_rule_an_end_date_doesnt_count(checkout) -> None:
    def lie(receipt: dict) -> None:
        receipt["schema_version"] = metadata.RECEIPT_SCHEMA_END_DATE
        receipt["plan"]["schema_version"] = metadata.PLAN_SCHEMA_END_DATE

    checkout.migrate(receipt=lie)
    assert "isn't one of a change to metadata alone" in checkout.says()


# --- the receipt --------------------------------------------------------------


def test_a_receipt_of_another_file_doesnt_count(checkout) -> None:
    checkout.migrate(OTHER)
    assert checkout.says(OTHER) is None
    theirs = json.loads(checkout.read(checkout.record(OTHER)))
    raw = checkout.read(checkout.record(FILE))
    prior = {"path": checkout.record(FILE), "sha256": sha(raw)}
    checkout.sign(
        FILE,
        tool=cli.RETIRED_SOURCE_METADATA_TOOL,
        retired_source_metadata=theirs["retired_source_metadata"],
        prior_manifest={**prior, "manifest": json.loads(raw)},
    )
    assert f"its receipt is of other files than {FILE}" in checkout.says()


def test_a_receipt_that_is_gone_or_changed_doesnt_count(checkout) -> None:
    checkout.migrate()
    raw = checkout.receipt.read_bytes()
    checkout.receipt.write_bytes(raw + b" ")
    assert "isn't the one that the record binds" in checkout.says()
    checkout.receipt.unlink()
    assert "that isn't proved" in checkout.says()


def test_a_receipt_in_another_folder_doesnt_count(checkout) -> None:
    checkout.migrate(
        retired_source_metadata={"receipt_path": "x.json", "receipt_sha256": "0" * 64}
    )
    assert "its receipt isn't in" in checkout.says()


def test_without_its_base_commit_a_receipt_proves_nothing(checkout) -> None:
    checkout.migrate(receipt=lambda receipt: receipt.update(base_commit="1" * 40))
    assert "that isn't proved" in checkout.says()


def test_a_receipt_with_another_tree_doesnt_count(checkout) -> None:
    checkout.migrate(receipt=lambda receipt: receipt.update(base_tree="1" * 40))
    assert "another tree than its base commit has" in checkout.says()


@pytest.mark.parametrize("binding", [None, {}, "x", {"receipt_path": 1}])
def test_a_record_without_a_whole_binding_doesnt_count(checkout, binding) -> None:
    checkout.migrate(retired_source_metadata=binding)
    assert "that isn't proved" in checkout.says()


# --- the record before --------------------------------------------------------


@pytest.mark.parametrize("steps", [1, 2])
def test_a_chain_that_reaches_no_run_doesnt_count(checkout, steps) -> None:
    checkout.sign(FILE, tool=cli.APPLIED_ENCODING_REVIEWED_REPAIR_TOOL)
    for plan in metadata.PLAN_SCHEMAS[:steps]:
        checkout.migrate(plan=plan)
    assert checkout.says().endswith("(it names no encoder run)")


@pytest.mark.parametrize("kind", ["legacy", "absent", "old-layout", "migrated"])
def test_a_record_before_it_of_another_kind_doesnt_count(checkout, kind) -> None:
    checkout.migrate(binds=lambda prior: {**prior, "kind": kind})
    assert "no record of an encoder run stood before it" in checkout.says()


def test_the_receipt_and_the_record_name_the_same_record_before(checkout) -> None:
    raw = checkout.read(checkout.record(FILE))
    prior = {"path": checkout.record(OTHER), "sha256": sha(raw)}
    checkout.migrate(prior_manifest={**prior, "manifest": json.loads(raw)})
    assert "its receipt names another record before it" in checkout.says()


UNSIGNED = {
    "no_signature": {"broker": None},
    "another_key": {"broker": _other_broker()},
    "an_exception": {"manual_exception": "x"},
    "the_form_before": {"schema_version": "axiom-encode/applied-rulespec/v1"},
}


@pytest.mark.parametrize("which", UNSIGNED)
def test_an_unsigned_step_doesnt_count(checkout, which) -> None:
    checkout.sign(FILE, **RUN, **UNSIGNED[which])
    checkout.migrate()
    assert "the record before its metadata migration doesn't count" in checkout.says()


def test_an_unsigned_step_further_back_doesnt_count(checkout) -> None:
    checkout.migrate(plan=metadata.PLAN_SCHEMA, broker=None)
    checkout.migrate(plan=metadata.PLAN_SCHEMA_V2)
    assert "the record before its metadata migration doesn't count" in checkout.says()


def test_a_migration_that_isnt_signed_doesnt_count(checkout) -> None:
    checkout.migrate(broker=None)
    assert "no ed25519 signature" in checkout.says()
