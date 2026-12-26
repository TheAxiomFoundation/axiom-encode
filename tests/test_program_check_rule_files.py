"""The two locks on changed rule files (axiom_encode.program_check.rule_files)."""

from __future__ import annotations

import base64
from pathlib import Path

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from axiom_encode import cli
from axiom_encode.program_check.change import CheckError
from tests.eval_evidence_fixtures import TEST_APPLY_PUBLIC_KEY_B64
from tests.program_check_repo import (
    OLD_PLACE,
    PAGE,
    RulesRepo,
    record,
    record_path,
    rules,
)

NEW = "us-zz/regulations/1/2.yaml"
TEXT = rules("poor", "more")


@pytest.fixture(scope="module")
def first_repo(tmp_path_factory):
    return RulesRepo(tmp_path_factory.mktemp("first") / "rulespec-us")


@pytest.fixture
def repo(tmp_path, first_repo):
    return RulesRepo(tmp_path / "rulespec-us", first_repo)


def one(refused: list[str]) -> str:
    assert len(refused) == 1, refused
    return refused[0]


# --- place ------------------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "us-zz/manual/page-1.yaml",
        "us-zz/guidance/x.yaml",
        "rules/policies/x.yaml",
        "us-zz/policies/x.yml",
        "x.yaml",
    ],
)
def test_rules_in_another_place_are_refused(repo, path) -> None:
    refused = one(repo.refused({path: TEXT}))
    assert refused.startswith(f"{path}: holds rules")


def test_a_folder_name_in_another_case_is_another_place(repo) -> None:
    assert "holds rules" in one(repo.placed("us-zz/Policies/x.yaml"))


def test_a_signed_record_doesnt_help_there(repo) -> None:
    repo.git("switch", "-q", "--detach")
    repo.signed({"us-zz/manual/page-1.yaml": TEXT})
    assert "holds rules" in one(repo.refused())


def test_the_old_file_in_such_a_place_passes_while_nobody_changes_it(repo) -> None:
    assert repo.refused({"README.md": "x\n"}) == []
    assert OLD_PLACE in one(repo.refused({OLD_PLACE: TEXT}))


def test_the_old_file_may_be_deleted(repo) -> None:
    assert repo.refused({OLD_PLACE: None}) == []


@pytest.mark.parametrize(
    "text",
    ["a: 1\n", "rules:\n  unpinned: {ignore: [x]}\n", "- 1\n", "", "rules: [x]\n"],
)
def test_other_yaml_files_pass(repo, text) -> None:
    assert repo.refused({".github/tool.yml": text, "known-gaps.yaml": text}) == []


@pytest.mark.parametrize(
    "text", ["a: [", "a: 1\n---\nrules: [{name: x}]\n", "a: !x 1\n"]
)
def test_a_file_that_nobody_can_read_is_refused(repo, text) -> None:
    assert "not readable as YAML" in one(repo.refused({"known-gaps.yaml": text}))


# --- record -----------------------------------------------------------------


@pytest.mark.parametrize("path", [PAGE, NEW, NEW.replace(".yaml", ".test.yaml")])
def test_a_signed_file_passes(repo, path) -> None:
    repo.git("switch", "-q", "--detach")
    repo.signed({path: TEXT})
    assert repo.refused() == []


@pytest.mark.parametrize("path", [PAGE, NEW, NEW.replace(".yaml", ".test.yaml")])
def test_a_file_without_a_record_is_refused(repo, path) -> None:
    assert one(repo.refused({path: TEXT})) == (
        f"{path}: no signed record names it with this content"
    )


def test_one_record_may_name_several_files(repo) -> None:
    files = {PAGE: TEXT, NEW: rules("other")}
    assert repo.refused({**files, record_path(NEW): record(files)}) == []


def test_a_deleted_file_needs_no_record(repo) -> None:
    assert repo.refused({PAGE: None}, key=None) == []


WRONG = {
    "another_content": lambda: record({NEW: TEXT + "\n"}),
    "another_path": lambda: record({PAGE: TEXT}),
    "no_signature": lambda: record({NEW: TEXT}, broker=None),
    "handmade": lambda: record({NEW: TEXT}, manual_exception="#1"),
    "the_form_before": lambda: record(
        {NEW: TEXT}, schema_version="axiom-encode/applied-rulespec/v1"
    ),
    "a_form_that_nobody_admits": lambda: record(
        {NEW: TEXT}, schema_version="axiom-encode/applied-rulespec/v6"
    ),
    "changed_after_signing": lambda: record({NEW: TEXT}).replace("codex", "claude"),
    "no_run_named": lambda: record({NEW: TEXT}, backend="manual", tool="by hand"),
    "only_renews": lambda: record(
        {NEW: TEXT}, backend=None, tool=cli.APPLIED_ENCODING_PIN_REFRESH_TOOL
    ),
    "only_renews_a_handmade_one": lambda: record(
        {NEW: TEXT},
        backend=None,
        tool=cli.RETIRED_SOURCE_METADATA_TOOL,
        prior_manifest={"kind": "legacy", "manifest": {"backend": "codex"}},
    ),
}


@pytest.mark.parametrize("which", WRONG)
def test_a_record_that_doesnt_count(repo, which) -> None:
    refused = one(repo.refused({NEW: TEXT, record_path(NEW): WRONG[which]()}))
    assert refused.startswith(f"{NEW}: ")
    assert ("only renews" in refused) == (
        which in ("no_run_named", "only_renews", "only_renews_a_handmade_one")
    )


def test_a_record_that_renews_one_of_a_run_counts(repo) -> None:
    prior = {"manifest": {"backend": "codex", "tool": cli.APPLIED_ENCODING_MODEL_TOOL}}
    text = record(
        {NEW: TEXT},
        backend=None,
        tool=cli.RETIRED_SOURCE_METADATA_TOOL,
        prior_manifest=prior,
    )
    assert repo.refused({NEW: TEXT, record_path(NEW): text}) == []


def test_a_record_in_another_folder_doesnt_count(repo) -> None:
    place = f"us-zz/{record_path(NEW)}"
    assert NEW in one(repo.refused({NEW: TEXT, place: record({NEW: TEXT})}))


def test_the_signature_is_verified_with_the_key_of_the_run(repo) -> None:
    other = Ed25519PrivateKey.generate().public_key()
    raw = other.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    repo.git("switch", "-q", "--detach")
    repo.signed({NEW: TEXT})
    refused = one(repo.refused(key=base64.b64encode(raw).decode()))
    assert "unknown encoder apply manifest signing key" in refused


def test_the_key_may_be_written_as_pem(repo) -> None:
    raw = base64.b64decode(TEST_APPLY_PUBLIC_KEY_B64)
    header = bytes.fromhex("302a300506032b6570032100")
    body = base64.b64encode(header + raw).decode()
    pem = f"-----BEGIN PUBLIC KEY-----\\n{body}\\n-----END PUBLIC KEY-----"
    repo.git("switch", "-q", "--detach")
    repo.signed({NEW: TEXT})
    assert repo.refused(key=pem) == []


@pytest.mark.parametrize("key", [None, "", "x", "-----BEGIN PUBLIC KEY-----"])
def test_without_a_key_nothing_counts_as_signed(repo, key) -> None:
    repo.git("switch", "-q", "--detach")
    repo.signed({NEW: TEXT})
    with pytest.raises(CheckError, match="public key"):
        repo.refused(key=key)


# --- real records -----------------------------------------------------------

#: Copies from rulespec-us: a page from a run of the encoder, and one whose
#: signature only renews a record from before the signatures of today.
REAL = Path(__file__).parent / "fixtures" / "program_check"
RUN = "us/statutes/7/2029/e.yaml"
RENEWED = "us/statutes/7/2017/a.yaml"
#: The public half of the key that signed them.
REAL_KEY = "Z49/3S0xAyn0yMWhSB/pfDt48B96Z4wwU+NuNnZNSdg="


def test_real_records_are_read_as_the_guard_reads_them(repo) -> None:
    files = {
        path.relative_to(REAL).as_posix(): path.read_text(encoding="utf-8")
        for path in REAL.rglob("*")
        if path.is_file()
    }
    assert {RUN, RENEWED, record_path(RUN), record_path(RENEWED)} <= files.keys()
    reason = f"{record_path(RENEWED)} only renews a record that no run of the encoder"
    refused = repo.refused(files, key=REAL_KEY)
    assert [point.split(": ")[0] for point in refused] == [
        RENEWED.replace(".yaml", ".test.yaml"),
        RENEWED,
    ]
    assert all(reason in point for point in refused)


def test_one_byte_beside_a_real_record_is_refused(repo) -> None:
    text = (REAL / RUN).read_text(encoding="utf-8")
    real = (REAL / record_path(RUN)).read_text(encoding="utf-8")
    edit = {RUN: text + "\n", record_path(RUN): real}
    assert "no signed record names it" in one(repo.refused(edit, key=REAL_KEY))
