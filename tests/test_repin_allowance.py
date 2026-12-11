"""Tests for staged one-time re-pin manifest allowances."""

from __future__ import annotations

import datetime as dt
import json

import pytest

from axiom_encode import entrypoint
from axiom_encode.repin_allowance import (
    REPIN_PATHS,
    AllowanceError,
    admit,
    check_change,
    guard_issue_fingerprint,
    parse_allowances,
)

MODULE = "us/regulations/7-cfr/273/4.yaml"
MANIFEST = ".axiom/encoding-manifests/us/regulations/7-cfr/273/4.json"
OTHER_MANIFEST = ".axiom/encoding-manifests/us/regulations/7-cfr/273/5.json"
A = ("release-a", "a" * 64)
B = ("release-b", "b" * 64)
C = ("release-c", "c" * 64)
TODAY = dt.date(2026, 12, 11)
ISSUE = f"{MANIFEST} source_attestation.row does not match the signed local corpus release resolver"
OTHER_ISSUE = f"{MANIFEST} source_attestation.source_sha256 does not match the signed local corpus release resolver"


def toolchain(release) -> bytes:
    return (
        "[toolchain]\n"
        f'axiom_corpus_release = "{release[0]}"\n'
        f'axiom_corpus_release_content_sha256 = "{release[1]}"\n'
    ).encode()


def record(**overrides) -> dict:
    value = {
        "module": MODULE,
        "manifest": MANIFEST,
        "from_release": {"name": A[0], "content_sha256": A[1]},
        "to_release": {"name": B[0], "content_sha256": B[1]},
        "issue_fingerprints": [guard_issue_fingerprint(ISSUE)],
        "owner": "@PavelMakarchuk",
        "reason": "The unit text changed in release B; the replacement lands after.",
        "expires": "2027-01-10",
    }
    value.update(overrides)
    return value


def file(*records) -> bytes:
    body = {
        "schema": "axiom-encode/repin-manifest-allowances/v1",
        "allowances": list(records) or [record()],
    }
    return json.dumps(body).encode()  # JSON is YAML


STAGED = file()


def run_admit(**overrides):
    arguments = {
        "base_allowances": STAGED,
        "head_allowances": STAGED,
        "base_toolchain": toolchain(A),
        "head_toolchain": toolchain(B),
        "changed_files": sorted(REPIN_PATHS),
        "added_issues": [ISSUE],
        "today": TODAY,
    }
    arguments.update(overrides)
    return admit(**arguments)


# --- admission ----------------------------------------------------------------


def test_the_staged_issue_is_admitted_in_the_named_re_pin():
    result = run_admit()
    assert result.admitted == (ISSUE,)
    assert result.refused == ()


def test_a_different_issue_on_the_same_manifest_is_refused():
    result = run_admit(added_issues=[ISSUE, OTHER_ISSUE])
    assert result.admitted == (ISSUE,)
    assert result.refused == (OTHER_ISSUE,)


def test_the_same_issue_text_on_another_manifest_is_refused():
    moved = ISSUE.replace(MANIFEST, OTHER_MANIFEST)
    staged = file(record(issue_fingerprints=[guard_issue_fingerprint(moved)]))
    result = run_admit(
        base_allowances=staged, head_allowances=staged, added_issues=[moved]
    )
    assert result.admitted == ()


def test_another_module_path_is_refused():
    other = ISSUE.replace("273/4", "273/5")
    assert run_admit(added_issues=[other]).admitted == ()


def test_a_re_pin_to_another_release_is_refused():
    assert run_admit(head_toolchain=toolchain(C)).admitted == ()


def test_a_re_pin_from_another_release_is_refused():
    assert run_admit(base_toolchain=toolchain(C)).admitted == ()


def test_same_release_name_with_another_digest_is_refused():
    assert run_admit(head_toolchain=toolchain((B[0], "d" * 64))).admitted == ()


def test_an_expired_record_is_refused():
    assert run_admit(today=dt.date(2027, 1, 11)).admitted == ()
    assert run_admit(today=dt.date(2027, 1, 10)).admitted == (ISSUE,)


def test_a_record_added_in_the_re_pin_itself_is_refused():
    result = run_admit(base_allowances=None, head_allowances=STAGED)
    assert result.admitted == ()
    assert "protected base" in result.reasons[0]


def test_a_record_changed_in_the_re_pin_is_refused():
    widened = file(
        record(
            issue_fingerprints=[
                guard_issue_fingerprint(ISSUE),
                guard_issue_fingerprint(OTHER_ISSUE),
            ]
        )
    )
    result = run_admit(head_allowances=widened, added_issues=[ISSUE, OTHER_ISSUE])
    assert result.admitted == ()


def test_a_second_use_after_the_re_pin_merged_is_refused():
    """After e, the base pins release B: the record names another re-pin."""

    result = run_admit(base_toolchain=toolchain(B), head_toolchain=toolchain(C))
    assert result.admitted == ()
    result = run_admit(base_toolchain=toolchain(B), head_toolchain=toolchain(B))
    assert result.admitted == ()


@pytest.mark.parametrize(
    "changed",
    [
        sorted(REPIN_PATHS | {"us/regulations/7-cfr/273/4.yaml"}),
        sorted(REPIN_PATHS - {"known-validation-gaps.yaml"}),
        [".axiom/toolchain.toml"],
    ],
)
def test_only_the_three_file_re_pin_is_admitted(changed):
    assert run_admit(changed_files=changed).admitted == ()


def test_an_issue_that_only_contains_the_manifest_is_refused():
    sneaky = "prefix " + ISSUE
    staged = file(record(issue_fingerprints=[guard_issue_fingerprint(sneaky)]))
    result = run_admit(
        base_allowances=staged, head_allowances=staged, added_issues=[sneaky]
    )
    assert result.admitted == ()


# --- parsing --------------------------------------------------------------------


@pytest.mark.parametrize(
    "module",
    [
        "us/regulations/7-cfr/273/*.yaml",
        "us/regulations/7-cfr/273/",
        "us/regulations/7-cfr/273",
        "/us/regulations/7-cfr/273/4.yaml",
        "us/regulations/../273/4.yaml",
        "us/regulations/7-cfr/273/[4].yaml",
        "us/regulations/7-cfr/273/4?.yaml",
        "us/regulations/7-cfr/273/4.test.yaml",
    ],
)
def test_wildcard_prefix_or_relative_paths_are_refused_at_parse(module):
    manifest = ".axiom/encoding-manifests/" + module.removesuffix(".yaml") + ".json"
    with pytest.raises(AllowanceError):
        parse_allowances(file(record(module=module, manifest=manifest)))


def test_the_manifest_must_be_the_modules_own():
    with pytest.raises(AllowanceError):
        parse_allowances(file(record(manifest=OTHER_MANIFEST)))


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("issue_fingerprints", []),
        ("issue_fingerprints", ["sha256:" + "0" * 63]),
        ("issue_fingerprints", [ISSUE]),
        ("owner", "PavelMakarchuk"),
        ("owner", "@a @b"),
        ("reason", " "),
        ("expires", "2027-1-10"),
        ("expires", "2027-02-30"),
        ("to_release", {"name": A[0], "content_sha256": A[1]}),
        ("from_release", {"name": A[0]}),
    ],
)
def test_malformed_fields_are_refused(field, value):
    with pytest.raises(AllowanceError):
        parse_allowances(file(record(**{field: value})))


def test_unknown_keys_and_duplicates_are_refused():
    with pytest.raises(AllowanceError):
        parse_allowances(file(record(extra="x")))
    with pytest.raises(AllowanceError):
        parse_allowances(file(record(), record()))
    duplicate = STAGED.replace(b'"owner"', b'"owner": "@x", "owner"', 1)
    with pytest.raises(AllowanceError):
        parse_allowances(duplicate)


def test_an_unquoted_date_is_refused():
    raw = (
        b"schema: axiom-encode/repin-manifest-allowances/v1\nallowances:\n"
        b"- module: "
        + MODULE.encode()
        + b"\n  manifest: "
        + MANIFEST.encode()
        + b"\n  from_release: {name: release-a, content_sha256: "
        + A[1].encode()
        + b"}\n  to_release: {name: release-b, content_sha256: "
        + B[1].encode()
        + b"}\n  issue_fingerprints: ['"
        + guard_issue_fingerprint(ISSUE).encode()
        + b"']\n  owner: '@PavelMakarchuk'\n  reason: r\n  expires: 2027-01-10\n"
    )
    with pytest.raises(AllowanceError):
        parse_allowances(raw)
    assert parse_allowances(raw.replace(b"2027-01-10", b"'2027-01-10'"))


def test_fingerprints_are_domain_separated_and_exact():
    import hashlib

    expected = hashlib.sha256(
        b"axiom-encode/guard-issue-fingerprint/v1\n" + ISSUE.encode()
    ).hexdigest()
    assert guard_issue_fingerprint(ISSUE) == "sha256:" + expected
    assert guard_issue_fingerprint(ISSUE) != guard_issue_fingerprint(ISSUE + " ")
    assert guard_issue_fingerprint(ISSUE).startswith("sha256:")


# --- lifecycle and debt -----------------------------------------------------------


def run_check(**overrides):
    arguments = {
        "base_allowances": None,
        "head_allowances": STAGED,
        "head_toolchain": toolchain(A),
        "changed_files": [".axiom/repin-manifest-allowances.yaml"],
        "today": TODAY,
    }
    arguments.update(overrides)
    return check_change(**arguments)


def test_staging_a_record_passes_and_is_reported_staged():
    result = run_check()
    assert result.errors == ()
    assert result.staged and not result.debts


def test_staging_requires_the_from_release_pinned():
    assert run_check(head_toolchain=toolchain(B)).errors


def test_staging_an_expiry_beyond_thirty_days_is_refused():
    assert run_check(today=dt.date(2026, 12, 10)).errors
    assert not run_check(today=dt.date(2026, 12, 11)).errors


def test_records_are_immutable():
    extended = file(record(expires="2027-01-11"))
    result = run_check(
        base_allowances=STAGED, head_allowances=extended, today=dt.date(2027, 1, 1)
    )
    assert any("immutable" in error for error in result.errors)


def test_after_the_re_pin_the_record_is_a_visible_debt():
    result = run_check(base_allowances=STAGED, head_toolchain=toolchain(B))
    assert result.errors == ()
    assert result.debts and "outstanding" in result.debts[0]


def test_an_expired_debt_fails_every_change():
    result = run_check(
        base_allowances=STAGED,
        head_toolchain=toolchain(B),
        today=dt.date(2027, 1, 11),
    )
    assert any("expired" in error for error in result.errors)


def test_only_the_replacement_clears_the_debt():
    removed = run_check(
        base_allowances=STAGED,
        head_allowances=None,
        head_toolchain=toolchain(B),
        changed_files=[".axiom/repin-manifest-allowances.yaml"],
    )
    assert removed.errors
    replaced = run_check(
        base_allowances=STAGED,
        head_allowances=None,
        head_toolchain=toolchain(B),
        changed_files=[".axiom/repin-manifest-allowances.yaml", MANIFEST, MODULE],
    )
    assert replaced.errors == ()


def test_an_unused_staged_record_may_be_withdrawn():
    assert run_check(base_allowances=STAGED, head_allowances=None).errors == ()


def test_a_record_whose_releases_are_not_pinned_fails():
    result = run_check(base_allowances=STAGED, head_toolchain=toolchain(C))
    assert result.errors


def test_an_invalid_head_file_fails():
    assert run_check(head_allowances=b"schema: [").errors


# --- command line -----------------------------------------------------------------


def test_cli_admit_and_check_change(tmp_path, monkeypatch, capsys):
    (tmp_path / "base.yaml").write_bytes(STAGED)
    (tmp_path / "a.toml").write_bytes(toolchain(A))
    (tmp_path / "b.toml").write_bytes(toolchain(B))
    (tmp_path / "changed.json").write_text(json.dumps(sorted(REPIN_PATHS)))
    (tmp_path / "added.json").write_text(json.dumps([ISSUE, OTHER_ISSUE]))
    common = [
        "--base-allowances", str(tmp_path / "base.yaml"),
        "--head-allowances", str(tmp_path / "base.yaml"),
        "--changed-files-json", str(tmp_path / "changed.json"),
        "--today", "2026-12-11",
    ]  # fmt: skip
    monkeypatch.setattr(
        "sys.argv",
        ["axiom-encode", "repin-allowance", "admit", *common,
         "--base-toolchain", str(tmp_path / "a.toml"),
         "--head-toolchain", str(tmp_path / "b.toml"),
         "--added-issues-json", str(tmp_path / "added.json")],
    )  # fmt: skip
    assert entrypoint.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out["admitted"] == [ISSUE] and out["refused"] == [OTHER_ISSUE]
    monkeypatch.setattr(
        "sys.argv",
        ["axiom-encode", "repin-allowance", "check-change", *common,
         "--head-toolchain", str(tmp_path / "b.toml")],
    )  # fmt: skip
    assert entrypoint.main() == 0
    assert "::warning::Re-pin allowance" in capsys.readouterr().out


def test_cli_fingerprint_lists_new_issues_of_one_manifest(
    tmp_path, monkeypatch, capsys
):
    (tmp_path / "head.json").write_text(
        json.dumps({"issues": [ISSUE, OTHER_ISSUE, "x other"]})
    )
    (tmp_path / "base.json").write_text(json.dumps({"issues": [OTHER_ISSUE]}))
    monkeypatch.setattr(
        "sys.argv",
        ["axiom-encode", "repin-allowance", "fingerprint",
         "--guard-json", str(tmp_path / "head.json"),
         "--base-guard-json", str(tmp_path / "base.json"),
         "--manifest", MANIFEST],
    )  # fmt: skip
    assert entrypoint.main() == 0
    out = json.loads(capsys.readouterr().out)
    assert out == [{"fingerprint": guard_issue_fingerprint(ISSUE), "issue": ISSUE}]


def test_cli_refuses_a_wildcard_manifest(tmp_path, monkeypatch, capsys):
    (tmp_path / "head.json").write_text(json.dumps({"issues": []}))
    monkeypatch.setattr(
        "sys.argv",
        ["axiom-encode", "repin-allowance", "fingerprint",
         "--guard-json", str(tmp_path / "head.json"),
         "--manifest", ".axiom/encoding-manifests/us/*.json"],
    )  # fmt: skip
    assert entrypoint.main() == 2


def test_an_unreadable_toolchain_admits_nothing():
    result = run_admit(head_toolchain=b"[toolchain]\n")
    assert result.admitted == ()
    assert result.reasons == ("a toolchain does not name a corpus release",)
