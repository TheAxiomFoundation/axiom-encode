"""Tests for staged one-time re-pin manifest allowances."""

from __future__ import annotations

import datetime as dt
import hashlib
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


STALE = b'{"stale": "manifest"}\n'
REPLACED = b'{"replacement": "manifest"}\n'
STALE_SHA = hashlib.sha256(STALE).hexdigest()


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
        "manifest_sha256": STALE_SHA,
        "from_release": {"name": A[0], "content_sha256": A[1]},
        "to_release": {"name": B[0], "content_sha256": B[1]},
        "issue_fingerprints": [guard_issue_fingerprint(ISSUE)],
        "owner": "@PavelMakarchuk",
        "reason": "The unit text changed in release B; the replacement lands after.",
        "staged_on": "2026-12-11",
        "renewed": False,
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
        "head_manifests": {MANIFEST: STALE},
    }
    arguments.update(overrides)
    if "allowed_record_sha256s" not in overrides and arguments["base_allowances"]:
        arguments["allowed_record_sha256s"] = [
            hashlib.sha256(arguments["base_allowances"]).hexdigest()
        ]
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
        ("renewed", "yes"),
        ("renewed", 0),
        ("staged_on", "2026-12-1"),
        ("expires", "2026-12-10"),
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
        + b"\n  manifest_sha256: "
        + STALE_SHA.encode()
        + b"\n  from_release: {name: release-a, content_sha256: "
        + A[1].encode()
        + b"}\n  to_release: {name: release-b, content_sha256: "
        + B[1].encode()
        + b"}\n  issue_fingerprints: ['"
        + guard_issue_fingerprint(ISSUE).encode()
        + b"']\n  owner: '@PavelMakarchuk'\n  reason: r\n  staged_on: '2026-12-11'\n  renewed: false\n  expires: 2027-01-10\n"
    )
    with pytest.raises(AllowanceError):
        parse_allowances(raw)
    assert parse_allowances(raw.replace(b"2027-01-10", b"'2027-01-10'"))


def test_fingerprints_are_domain_separated_and_exact():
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
        "base_toolchain": toolchain(A),
        "head_toolchain": toolchain(A),
        "head_manifests": {MANIFEST: STALE},
        "today": TODAY,
    }
    arguments.update(overrides)
    return check_change(**arguments)


SPENT = {
    "base_allowances": STAGED,
    "base_toolchain": toolchain(B),
    "head_toolchain": toolchain(B),
}


def test_staging_a_record_passes_and_is_reported_staged():
    result = run_check()
    assert result.errors == ()
    assert result.staged and not result.debts


def test_staging_requires_the_from_release_pinned():
    assert run_check(head_toolchain=toolchain(B)).errors


def test_staging_requires_the_current_manifest_digest():
    result = run_check(head_manifests={MANIFEST: REPLACED})
    assert any("manifest_sha256" in error for error in result.errors)
    assert run_check(head_manifests={MANIFEST: None}).errors


def test_staging_an_expiry_beyond_thirty_days_is_refused():
    assert run_check(today=dt.date(2026, 12, 10)).errors
    assert not run_check(today=dt.date(2026, 12, 11)).errors


def test_records_are_immutable_before_the_re_pin():
    extended = file(record(expires="2027-01-09"))
    result = run_check(
        base_allowances=STAGED, head_allowances=extended, today=dt.date(2027, 1, 1)
    )
    assert any("immutable" in error for error in result.errors)


def test_after_the_re_pin_the_record_is_a_visible_debt():
    result = run_check(**SPENT)
    assert result.errors == ()
    assert result.debts and "outstanding" in result.debts[0]


def test_an_expired_debt_fails_every_change():
    result = run_check(**SPENT, today=dt.date(2027, 1, 11))
    assert any("expired" in error for error in result.errors)


def test_removal_is_refused_while_the_stale_manifest_is_in_place():
    result = run_check(**SPENT, head_allowances=None)
    assert any("may be removed only after" in error for error in result.errors)


def test_removal_is_allowed_after_the_replacement_landed():
    result = run_check(
        **SPENT, head_allowances=None, head_manifests={MANIFEST: REPLACED}
    )
    assert result.errors == ()


def test_a_replaced_manifest_never_fails_on_expiry_and_asks_for_removal():
    result = run_check(
        **SPENT, head_manifests={MANIFEST: REPLACED}, today=dt.date(2027, 2, 1)
    )
    assert result.errors == ()
    assert "remove this" in result.debts[0]


def test_a_spent_stale_record_may_be_renewed_once_per_window():
    renewed = file(record(expires="2027-02-05", renewed=True))
    result = run_check(**SPENT, head_allowances=renewed, today=dt.date(2027, 1, 8))
    assert result.errors == (), result.errors
    assert any("renewed" in line for line in result.staged)


RENEWED = record(expires="2027-02-05", renewed=True)


@pytest.mark.parametrize(
    ("overrides", "renewal"),
    [
        ({}, record(expires="2027-02-08", renewed=True)),  # beyond 30 days of today
        ({}, record(expires="2027-01-09", renewed=True)),  # earlier expiry
        ({}, record(expires="2027-02-05", renewed=True, owner="@someone")),
        ({}, record(expires="2027-02-05", renewed=True, staged_on="2026-12-20")),
        ({"head_manifests": {MANIFEST: REPLACED}}, RENEWED),  # already replaced
        ({"head_toolchain": toolchain(A), "base_toolchain": toolchain(A)}, RENEWED),
        ({"today": dt.date(2027, 1, 11)}, record(expires="2027-02-09", renewed=True)),
    ],
)  # fmt: skip
def test_any_other_change_of_a_record_is_refused(overrides, renewal):
    arguments = {
        **SPENT,
        "head_allowances": file(renewal),
        "today": dt.date(2027, 1, 8),
    }
    arguments.update(overrides)
    result = run_check(**arguments)
    assert any("immutable" in error for error in result.errors)


def test_a_second_renewal_is_refused():
    result = run_check(
        **{**SPENT, "base_allowances": file(RENEWED)},
        head_allowances=file(record(expires="2027-02-08", renewed=True)),
        today=dt.date(2027, 1, 20),
    )
    assert any("immutable" in error for error in result.errors)


def test_a_renewal_past_the_sixty_day_cap_is_refused_at_parse():
    with pytest.raises(AllowanceError):
        parse_allowances(file(record(expires="2027-02-10", renewed=True)))
    assert parse_allowances(file(record(expires="2027-02-09", renewed=True)))
    with pytest.raises(AllowanceError):
        parse_allowances(file(record(expires="2027-01-11")))


def test_a_renewal_must_set_the_renewed_flag():
    early = file(record(expires="2027-01-05"))
    result = run_check(
        **{**SPENT, "base_allowances": early},
        head_allowances=file(record(expires="2027-01-10")),
        today=dt.date(2027, 1, 2),
    )
    assert any("immutable" in error for error in result.errors)


def test_a_renewal_after_expiry_is_refused():
    result = run_check(
        **SPENT, head_allowances=file(RENEWED), today=dt.date(2027, 1, 11)
    )
    assert any("immutable" in error for error in result.errors)


def test_a_new_record_must_be_unrenewed_and_staged_by_today():
    renewed = file(record(expires="2027-02-05", renewed=True))
    assert run_check(head_allowances=renewed).errors
    future = file(record(staged_on="2026-12-12", expires="2027-01-10"))
    assert run_check(head_allowances=future).errors


def test_admission_requires_a_listed_record_digest():
    assert run_admit(allowed_record_sha256s=[]).admitted == ()
    listed = hashlib.sha256(STAGED).hexdigest()
    assert run_admit(allowed_record_sha256s=[listed]).admitted == (ISSUE,)
    changed = file(
        record(
            reason="The unit text changed in release B; the replacement lands later."
        )
    )
    result = run_admit(
        base_allowances=changed,
        head_allowances=changed,
        allowed_record_sha256s=[listed],
    )
    assert result.admitted == ()
    assert "not listed" in result.reasons[0]


def test_a_file_with_two_records_is_refused():
    second = record(module="us/regulations/7-cfr/273/5.yaml", manifest=OTHER_MANIFEST)
    with pytest.raises(AllowanceError, match="at most one record"):
        parse_allowances(file(record(), second))


def test_the_pin_may_not_return_to_the_from_release_while_the_record_exists():
    result = run_check(**{**SPENT, "head_toolchain": toolchain(A)})
    assert any("move back" in error for error in result.errors)


def test_an_unused_staged_record_may_be_withdrawn():
    assert run_check(base_allowances=STAGED, head_allowances=None).errors == ()


def test_a_record_whose_releases_are_not_pinned_fails():
    result = run_check(base_allowances=STAGED, head_toolchain=toolchain(C))
    assert result.errors


def test_an_invalid_head_file_fails():
    assert run_check(head_allowances=b"schema: [").errors


def test_admission_requires_the_bound_stale_manifest():
    assert run_admit(head_manifests={MANIFEST: REPLACED}).admitted == ()
    assert run_admit(head_manifests={}).admitted == ()


@pytest.mark.parametrize(
    "records",
    [
        [record(), record(to_release={"name": C[0], "content_sha256": C[1]})],
        [record(issue_fingerprints=[guard_issue_fingerprint(ISSUE)] * 2)],
        [record(to_release={"name": "other-name", "content_sha256": A[1]})],
        [record(manifest_sha256="X" * 64)],
    ],
)
def test_parse_rules_one_manifest_distinct_fingerprints_and_digests(records):
    with pytest.raises(AllowanceError):
        parse_allowances(file(*records))


# --- command line -----------------------------------------------------------------


def _cli_files(tmp_path, *, base_record=STAGED, head_record=STAGED, manifest=STALE):
    (tmp_path / "base.yaml").write_bytes(base_record)
    (tmp_path / "head.yaml").write_bytes(head_record)
    (tmp_path / "a.toml").write_bytes(toolchain(A))
    (tmp_path / "b.toml").write_bytes(toolchain(B))
    (tmp_path / "changed.json").write_text(json.dumps(sorted(REPIN_PATHS)))
    (tmp_path / "added.json").write_text(json.dumps([ISSUE, OTHER_ISSUE]))
    root = tmp_path / "manifests"
    (root / MANIFEST).parent.mkdir(parents=True)
    (root / MANIFEST).write_bytes(manifest)
    return [
        "--base-allowances", str(tmp_path / "base.yaml"),
        "--head-allowances", str(tmp_path / "head.yaml"),
        "--head-manifest-root", str(root),
        "--today", "2026-12-11",
    ]  # fmt: skip


def _cli(monkeypatch, *argv):
    monkeypatch.setattr("sys.argv", ["axiom-encode", "repin-allowance", *argv])
    return entrypoint.main()


def test_cli_admit(tmp_path, monkeypatch, capsys):
    common = _cli_files(tmp_path)
    status = _cli(
        monkeypatch, "admit", *common,
        "--base-toolchain", str(tmp_path / "a.toml"),
        "--head-toolchain", str(tmp_path / "b.toml"),
        "--changed-files-json", str(tmp_path / "changed.json"),
        "--added-issues-json", str(tmp_path / "added.json"),
        "--allowed-record-sha256", hashlib.sha256(STAGED).hexdigest(),
    )  # fmt: skip
    assert status == 0
    out = json.loads(capsys.readouterr().out)
    assert out["admitted"] == [ISSUE] and out["refused"] == [OTHER_ISSUE]


def test_cli_admit_exits_2_on_malformed_input(tmp_path, monkeypatch, capsys):
    common = _cli_files(tmp_path)
    (tmp_path / "added.json").write_text('{"not": "a list"}')
    status = _cli(
        monkeypatch, "admit", *common,
        "--base-toolchain", str(tmp_path / "a.toml"),
        "--head-toolchain", str(tmp_path / "b.toml"),
        "--changed-files-json", str(tmp_path / "changed.json"),
        "--added-issues-json", str(tmp_path / "added.json"),
    )  # fmt: skip
    assert status == 2
    assert capsys.readouterr().out == ""


def test_cli_check_change_exit_codes(tmp_path, monkeypatch, capsys):
    common = _cli_files(tmp_path)
    args = ["check-change", *common, "--base-toolchain", str(tmp_path / "b.toml"),
            "--head-toolchain", str(tmp_path / "b.toml")]  # fmt: skip
    assert _cli(monkeypatch, *args) == 0
    assert "::warning::Re-pin allowance" in capsys.readouterr().out
    expired = [item if item != "2026-12-11" else "2027-01-11" for item in args]
    assert _cli(monkeypatch, *expired) == 1
    assert "::error::Re-pin allowance" in capsys.readouterr().err
    (tmp_path / "head.yaml").write_bytes(b"schema: [")
    assert _cli(monkeypatch, *args) == 2


def test_cli_lists_the_named_manifests(tmp_path, monkeypatch, capsys):
    (tmp_path / "a.yaml").write_bytes(STAGED)
    assert _cli(monkeypatch, "manifests", "--allowances", str(tmp_path / "a.yaml"),
                "--allowances", str(tmp_path / "missing.yaml")) == 0  # fmt: skip
    assert capsys.readouterr().out == MANIFEST + "\n"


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
