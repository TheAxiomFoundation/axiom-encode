"""Offline US replay benchmark: committed fixtures and the replay-benchmark gate.

``tests/fixtures/us_replay_benchmark`` holds real candidates from
``targeted-reencode-failure`` artifacts (visible, public-source cases only).
``scripts/replay_us_failure_bundles.py`` replays ``analyze_complete_source_unit``
over them, and ``snapshot.json`` pins every fixture's exact findings.

The full replay runs in the ``replay benchmark`` CI job (``ci`` command), not
here: these tests check the snapshot's shape and the gate's logic on small
synthetic reports. Rewrite the snapshot with::

    python scripts/replay_us_failure_bundles.py snapshot --base-ref origin/main

See ``docs/us-replay-benchmark.md``.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shlex
import subprocess
from pathlib import Path, PureWindowsPath

import pytest
import yaml

from scripts.replay_us_failure_bundles import (
    DEFAULT_FIXTURE_ROOT,
    FAILURE_CLASSES,
    FIXTURE_FILE,
    HELD_OUT,
    REPLAY_TRIGGER_PATHS,
    SNAPSHOT_FILE,
    SNAPSHOT_REPO_PATH,
    SNAPSHOT_SCHEMA,
    VISIBLE,
    ReplayCase,
    UnsafeBundlePath,
    _context_key,
    _git_blob_sha1,
    _read_inside,
    analyzer_module_paths,
    build_parser,
    build_report,
    bundle_case,
    case_is_control,
    compare_reports,
    discover_bundle_modules,
    extract_fixture,
    fixture_directories,
    format_comparison,
    format_summary,
    gate_markdown,
    guard_violations,
    import_export_bindings,
    import_symbol_contents,
    issue_rule,
    load_bundle_cases,
    load_fixture,
    load_split_map,
    main,
    read_snapshot_at,
    recorded_issue_rule,
    referenced_context_keys,
    replay_case,
    replay_is_needed,
    run_gate,
    snapshot_drift,
    snapshot_from_report,
    unneeded_allowances,
)
from tests.real_engine import binding_receipt

FIXTURES = DEFAULT_FIXTURE_ROOT
SNAPSHOT = FIXTURES / SNAPSHOT_FILE
COMPLETENESS_RULES = {
    "complete-source-unit:deferral",
    "complete-source-unit:formula-output",
    "complete-source-unit:numeric-recall",
    "complete-source-unit:source-explicit-conditions",
    "complete-source-unit:structure",
    "complete-source-unit:tests",
}
RECORDED_FAILURE_CLASSES = COMPLETENESS_RULES | {
    "compile",
    "oracle",
    "proof:excerpt-not-found",
    "tests:wrong-expected-value",
}
BASE_MAX_FIXTURE_BYTES = 5 * 1024 * 1024
# Preserve the public raw-merge regression's named 64 KiB allowance.
# Its retained case measures 61,524 bytes.
RAW_MERGE_FIXTURE = "local-date-silent-merge-41088317595"
RAW_MERGE_FIXTURE_ALLOWANCE = 64 * 1024
# The proof-alias diagnostic measures 38,278 bytes and has its own allowance.
# The shared fixture budget remains 5 MiB; named cases have separate caps.
PROOF_ALIAS_FIXTURE = "local-date-proof-alias-41648809989"
PROOF_ALIAS_FIXTURE_ALLOWANCE = 64 * 1024
# Keep the T1170 printed-table regression's separate twelve-block allowance.
PRINTED_TABLE_FIXTURE = "local-t1170-printed-tables-20261115"
PRINTED_TABLE_FIXTURE_ALLOWANCE = 12 * 64 * 1024
# The retained Schedule N diagnostic needs its own four-block allowance after
# main adds its public fixtures; the remaining fixtures keep the 5 MiB cap.
SCHEDULE_N_FIXTURE = "local-schedule-n-20261113"
SCHEDULE_N_FIXTURE_ALLOWANCE = 4 * 64 * 1024
# The signed 42 CFR 435.554 diagnostic for the flat direct Roman list gate
# measures 161,766 bytes and has its own three-block allowance.
FLAT_ROMAN_FIXTURE = "local-435-554-flat-roman-20261127"
FLAT_ROMAN_FIXTURE_ALLOWANCE = 3 * 64 * 1024
# The retained 1396a(xx) diagnostic has its own two-block allowance.
USC_1396A_XX_FIXTURE = "local-usc-42-1396a-xx-outline-67eb657c"
USC_1396A_XX_FIXTURE_ALLOWANCE = 2 * 64 * 1024
# The 7 CFR 273.4(a)(5) leaf-unit diagnostic for the roman run under a leaf
# paragraph's root has its own one-block allowance.
LEAF_ROMAN_FIXTURE = "local-273-4-a-5-leaf-roman-20261214"
LEAF_ROMAN_FIXTURE_ALLOWANCE = 64 * 1024
# The POMS SI 00520.011 diagnostic for a counterfactual "if" that is no
# condition has its own one-block allowance; the shared budget is full.
COUNTERFACTUAL_IF_FIXTURE = "local-poms-si-00520-011-b10-counterfactual-if-20261215"
COUNTERFACTUAL_IF_FIXTURE_ALLOWANCE = 64 * 1024
# The first-line entry of a US manual section page that numeric recall refused.
SECTION_ENTRY_FIXTURE = "local-us-ar-snap-manual-page-412-section-entry-20261217"
SECTION_ENTRY_FIXTURE_ALLOWANCE = 64 * 1024
# The year after a year label with its own initialism, `Fiscal Year (FY) 2026`,
# that numeric recall refused.
YEAR_LABEL_FIXTURE = "local-usda-snap-fy2026-income-standards-year-label-20261217"
YEAR_LABEL_FIXTURE_ALLOWANCE = 64 * 1024
# The editors' footnote marks of 26 U.S.C. 642(b), `$4,150 2 2 So in original.`,
# that numeric recall refused.
FOOTNOTE_MARK_FIXTURE = "local-usc-26-642-b-footnote-marks-20261222"
FOOTNOTE_MARK_FIXTURE_ALLOWANCE = 64 * 1024
# The household-size row label with a spaced dash, `1 – 2 $25`, that the
# formula-branch check read as subtraction.
SIZE_RANGE_FIXTURE = "local-usda-snap-fy2027-cola-household-size-range-20261222"
SIZE_RANGE_FIXTURE_ALLOWANCE = 64 * 1024
# Minnesota's two FPG limits were refused despite cases at both exact amounts.
MN_FPG_FIXTURE = "local-mn-fpg-3162"
MN_FPG_FIXTURE_ALLOWANCE = 64 * 1024
# "At least one member", answered by a count in an imported statute module.
EXISTENCE_FIXTURE = "local-usda-snap-fy2027-cola-asset-limit-existence-20261222"
EXISTENCE_FIXTURE_ALLOWANCE = 64 * 1024
# The printed page number `- 9 -` above an amount of Rev. Proc. 2021-45, whose
# second dash the proof check read as a minus sign.
PAGE_NUMBER_FIXTURE = "local-irs-rev-proc-2021-45-page-9-page-number-20261222"
PAGE_NUMBER_FIXTURE_ALLOWANCE = 64 * 1024
# The refused 26 USC 661 draft. Its formulas sit behind a gate that reads
# section 651, and the checker couldn't run them.
IMPORTED_GATE_FIXTURE = "local-usc-26-661-imported-gate-20261222"
IMPORTED_GATE_FIXTURE_ALLOWANCE = 2 * 64 * 1024
# The refused draft of page 6 of Rev. Proc. 2026-35: three tax tables, one of
# them without its first row and title, which are on page 5.
TAX_TABLES_FIXTURE = "local-rev-proc-2026-35-page-6-tax-tables-20261222"
TAX_TABLES_FIXTURE_ALLOWANCE = 64 * 1024
# The refused draft of Arizona's 200 percent page. The formula-branch check read
# the slashes of `Effective 03/01/2026` as a division.
SLASH_DATE_FIXTURE = "local-us-az-snap-200-percent-fpl-slash-date-20261225"
SLASH_DATE_FIXTURE_ALLOWANCE = 64 * 1024
# A made-up law whose condition is a duty and its breach. The exception-pair check
# took the "when" that dates an amount for the condition.
INFORMATION_DUTY_FIXTURE = "local-made-up-information-duty-20261226"
INFORMATION_DUTY_FIXTURE_ALLOWANCE = 64 * 1024
# A made-up right rule for "No individual may participate ..., unless ...".
LIFTED_BAN_FIXTURE = "local-made-up-one-household-ban-20261226"
LIFTED_BAN_FIXTURE_ALLOWANCE = 64 * 1024
MAX_FIXTURE_BYTES = (
    BASE_MAX_FIXTURE_BYTES
    + RAW_MERGE_FIXTURE_ALLOWANCE
    + PROOF_ALIAS_FIXTURE_ALLOWANCE
    + PRINTED_TABLE_FIXTURE_ALLOWANCE
    + SCHEDULE_N_FIXTURE_ALLOWANCE
    + FLAT_ROMAN_FIXTURE_ALLOWANCE
    + USC_1396A_XX_FIXTURE_ALLOWANCE
    + LEAF_ROMAN_FIXTURE_ALLOWANCE
    + COUNTERFACTUAL_IF_FIXTURE_ALLOWANCE
    + SECTION_ENTRY_FIXTURE_ALLOWANCE
    + YEAR_LABEL_FIXTURE_ALLOWANCE
    + FOOTNOTE_MARK_FIXTURE_ALLOWANCE
    + SIZE_RANGE_FIXTURE_ALLOWANCE
    + MN_FPG_FIXTURE_ALLOWANCE
    + EXISTENCE_FIXTURE_ALLOWANCE
    + PAGE_NUMBER_FIXTURE_ALLOWANCE
    + IMPORTED_GATE_FIXTURE_ALLOWANCE
    + TAX_TABLES_FIXTURE_ALLOWANCE
    + SLASH_DATE_FIXTURE_ALLOWANCE
    + INFORMATION_DUTY_FIXTURE_ALLOWANCE
    + LIFTED_BAN_FIXTURE_ALLOWANCE
)
LABEL_KEYS = ("expected_class", "expected_subclass", "class_evidence", "class_source")
# Private corpus: never committed (see docs/us-replay-benchmark.md).
PRIVATE_CITATION_PREFIXES = ("us/regulation/12/1005", "us/regulation/12/1006")


def test_snapshot_pins_exactly_the_committed_fixtures():
    snapshot = json.loads(SNAPSHOT.read_text())

    assert snapshot["schema"] == SNAPSHOT_SCHEMA
    assert snapshot["context"] == "workspace"
    assert sorted(snapshot["cases"]) == [
        directory.name for directory in fixture_directories(FIXTURES)
    ]
    for case_id, row in snapshot["cases"].items():
        metadata = json.loads((FIXTURES / case_id / FIXTURE_FILE).read_text())
        assert row["citation"] == metadata["citation"], case_id
        assert row["control"] == (
            metadata.get("recorded_verdict", "rejected") != "rejected"
        ), case_id
        assert row["error"] is None, case_id


def test_snapshot_totals_match_cases():
    snapshot = json.loads(SNAPSHOT.read_text())
    cases = snapshot["cases"].values()

    assert snapshot["totals"]["cases"] == len(snapshot["cases"])
    assert snapshot["totals"]["issues"] == sum(case["issues"] for case in cases)
    assert snapshot["totals"]["clean"] == sum(
        1 for case in cases if not case["issues"] and not case["error"]
    )
    rule_totals: dict[str, int] = {}
    for case in cases:
        assert case["issues"] == sum(case["rules"].values()) == len(case["findings"])
        assert case["findings"] == sorted(case["findings"])
        assert {
            rule: sum(1 for finding in case["findings"] if f"[{rule}]" in finding)
            for rule in case["rules"]
        } == case["rules"]
        for rule, count in case["rules"].items():
            rule_totals[rule] = rule_totals.get(rule, 0) + count
    assert snapshot["totals"]["rules"] == rule_totals
    assert all(
        isinstance(reason, str) and reason.strip()
        for reason in snapshot["allowed_regressions"].values()
    )


def test_fixture_set_covers_failing_rule_classes_and_controls():
    snapshot = json.loads(SNAPSHOT.read_text())
    replayed = {rule for case in snapshot["cases"].values() for rule in case["rules"]}
    # A rule class whose findings are advisory (docs/validator-checks.md) is
    # still replayed; its findings are pinned under `advisory_findings`.
    replayed |= {
        issue_rule(finding)
        for case in snapshot["cases"].values()
        for finding in case.get("advisory_findings", [])
    }
    recorded = {
        rule
        for directory in fixture_directories(FIXTURES)
        for rule in json.loads((directory / FIXTURE_FILE).read_text())["recorded_rules"]
    }
    citations = {case["citation"] for case in snapshot["cases"].values()}

    assert COMPLETENESS_RULES <= replayed
    assert RECORDED_FAILURE_CLASSES <= recorded
    assert len(citations) >= 20
    assert any(not case["issues"] for case in snapshot["cases"].values())
    assert any(case["control"] for case in snapshot["cases"].values())


def test_committed_fixtures_are_visible_public_and_unlabeled():
    # Held-out cases, hand labels and private-corpus sources stay outside git.
    for directory in fixture_directories(FIXTURES):
        metadata = json.loads((directory / FIXTURE_FILE).read_text())
        assert metadata.get("split", VISIBLE) == VISIBLE, directory.name
        assert not set(LABEL_KEYS) & set(metadata), directory.name
        assert not metadata["citation"].startswith(PRIVATE_CITATION_PREFIXES), (
            directory.name
        )
        private_paths = (
            "12-cfr/1005",
            "12-cfr/1006",
            "regulations/12/1005",
            "regulations/12/1006",
        )
        for key, relative in metadata["context_imports"].items():
            assert not any(part in key for part in private_paths), directory.name
            assert not any(part in relative for part in private_paths), directory.name


def _assert_local_diagnostic_provenance(directory, case):
    provenance = case.provenance
    assert provenance["origin"] == "local-diagnostic"
    assert provenance["recorded_verdict"] == "rejected"
    assert provenance["run_id"] == directory.name
    assert re.fullmatch(r"local-[a-z0-9-]+", directory.name)
    assert re.fullmatch(r"[0-9a-f]{40}", provenance["encoder_tree"])
    assert provenance["diagnostic_command"].startswith(
        "python scripts/replay_us_failure_bundles.py replay --fixtures "
    )
    # Local evidence must never masquerade as hosted or signed evidence.
    assert not {
        "run_url",
        "candidate_matches_bundle_inventory",
        "candidate_matches_recorded_issues",
        "source_matches_attestation",
    } & set(provenance)
    assert set(provenance["input_origins"]) == {
        "candidate.yaml",
        "candidate.test.yaml",
        "source.txt",
    }
    repository = Path(__file__).resolve().parents[1]
    rulespec_repository = provenance.get("rulespec_repository")
    if rulespec_repository is not None:
        assert rulespec_repository == "TheAxiomFoundation/rulespec-us"
        assert re.fullmatch(r"[0-9a-f]{40}", provenance["rulespec_ref"])
        module = Path(provenance["module_path"])
        assert module.parts[0] == "us"
        assert ".." not in module.parts
        assert provenance["input_origins"]["candidate.yaml"] == module.as_posix()
        assert (
            provenance["input_origins"]["candidate.test.yaml"]
            == module.with_suffix(".test.yaml").as_posix()
        )
        assert set(provenance["input_git_blob_sha1"]) == set(
            provenance["input_origins"]
        )
    for name, relative in provenance["input_origins"].items():
        if rulespec_repository is not None and name != "source.txt":
            assert provenance["input_git_blob_sha1"][name] == _git_blob_sha1(
                (directory / name).read_bytes()
            )
            continue
        source = repository / relative
        assert source.resolve().is_relative_to(repository / "tests/fixtures")
        assert not source.is_symlink()
        assert source.read_bytes() == (directory / name).read_bytes()
    report = json.loads((directory / "issues.json").read_text())
    assert report["id"] == report["run_id"] == directory.name
    assert report["citation"] == case.citation
    assert report["module"] == case.module_path
    assert report["error"] is None and report["issues"]
    assert report["control"] is False
    assert sorted(report["rules"]) == provenance["recorded_rules"]


def test_fixtures_carry_provenance_and_stay_small():
    total = 0
    for directory in fixture_directories(FIXTURES):
        case = load_fixture(directory)
        provenance = case.provenance
        control = provenance.get("recorded_verdict", "rejected") != "rejected"

        assert re.fullmatch(r"[0-9a-f]{40}", provenance["encoder_commit"])
        if provenance.get("origin") == "local-diagnostic":
            _assert_local_diagnostic_provenance(directory, case)
        else:
            assert provenance.get("origin", "hosted") == "hosted"
            assert re.fullmatch(r"[0-9]+", provenance["run_id"])
            assert directory.name.split("-")[0] == provenance["run_id"]
            assert provenance["run_url"].endswith(
                f"/actions/runs/{provenance['run_id']}"
            )
            if not control:
                # A control's recorded issues are guard failures, not its candidate's.
                assert provenance["candidate_matches_bundle_inventory"] is True
                assert provenance["candidate_matches_recorded_issues"] is True
            assert provenance["source_matches_attestation"] is True
        assert set(provenance["context_origins"]) == set(provenance["context_imports"])
        assert set(provenance["context_origins"].values()) <= {
            "workspace",
            "rulespec_ref",
        }
        providers = {
            relative
            for key, relative in provenance["context_imports"].items()
            if provenance["context_origins"][key] == "rulespec_ref"
        }
        assert set(provenance["provider_git_blob_sha1"]) == providers
        if providers:
            assert re.fullmatch(r"[0-9a-f]{40}", provenance["rulespec_ref"])
        assert {"candidate.yaml", "source.txt", "issues.json"} <= set(
            provenance["files"]
        )
        assert case.citation in case.candidate
        total += sum(
            path.stat().st_size for path in directory.rglob("*") if path.is_file()
        )

    assert total <= MAX_FIXTURE_BYTES
    raw_merge_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / RAW_MERGE_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < raw_merge_bytes <= RAW_MERGE_FIXTURE_ALLOWANCE
    proof_alias_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / PROOF_ALIAS_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < proof_alias_bytes <= PROOF_ALIAS_FIXTURE_ALLOWANCE
    assert PROOF_ALIAS_FIXTURE_ALLOWANCE == (
        (proof_alias_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    printed_table_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / PRINTED_TABLE_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < printed_table_bytes <= PRINTED_TABLE_FIXTURE_ALLOWANCE
    schedule_n_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / SCHEDULE_N_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < schedule_n_bytes <= SCHEDULE_N_FIXTURE_ALLOWANCE
    assert SCHEDULE_N_FIXTURE_ALLOWANCE == (
        (schedule_n_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    flat_roman_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / FLAT_ROMAN_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < flat_roman_bytes <= FLAT_ROMAN_FIXTURE_ALLOWANCE
    assert FLAT_ROMAN_FIXTURE_ALLOWANCE == (
        (flat_roman_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    usc_1396a_xx_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / USC_1396A_XX_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < usc_1396a_xx_bytes <= USC_1396A_XX_FIXTURE_ALLOWANCE
    assert USC_1396A_XX_FIXTURE_ALLOWANCE == (
        (usc_1396a_xx_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    leaf_roman_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / LEAF_ROMAN_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < leaf_roman_bytes <= LEAF_ROMAN_FIXTURE_ALLOWANCE
    assert LEAF_ROMAN_FIXTURE_ALLOWANCE == (
        (leaf_roman_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    counterfactual_if_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / COUNTERFACTUAL_IF_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < counterfactual_if_bytes <= COUNTERFACTUAL_IF_FIXTURE_ALLOWANCE
    assert COUNTERFACTUAL_IF_FIXTURE_ALLOWANCE == (
        (counterfactual_if_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    section_entry_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / SECTION_ENTRY_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < section_entry_bytes <= SECTION_ENTRY_FIXTURE_ALLOWANCE
    assert SECTION_ENTRY_FIXTURE_ALLOWANCE == (
        (section_entry_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    year_label_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / YEAR_LABEL_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < year_label_bytes <= YEAR_LABEL_FIXTURE_ALLOWANCE
    assert YEAR_LABEL_FIXTURE_ALLOWANCE == (
        (year_label_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    footnote_mark_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / FOOTNOTE_MARK_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < footnote_mark_bytes <= FOOTNOTE_MARK_FIXTURE_ALLOWANCE
    assert FOOTNOTE_MARK_FIXTURE_ALLOWANCE == (
        (footnote_mark_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    size_range_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / SIZE_RANGE_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < size_range_bytes <= SIZE_RANGE_FIXTURE_ALLOWANCE
    assert SIZE_RANGE_FIXTURE_ALLOWANCE == (
        (size_range_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    mn_fpg_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / MN_FPG_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < mn_fpg_bytes <= MN_FPG_FIXTURE_ALLOWANCE
    assert MN_FPG_FIXTURE_ALLOWANCE == (
        (mn_fpg_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    existence_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / EXISTENCE_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < existence_bytes <= EXISTENCE_FIXTURE_ALLOWANCE
    assert EXISTENCE_FIXTURE_ALLOWANCE == (
        (existence_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    page_number_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / PAGE_NUMBER_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < page_number_bytes <= PAGE_NUMBER_FIXTURE_ALLOWANCE
    assert PAGE_NUMBER_FIXTURE_ALLOWANCE == (
        (page_number_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    imported_gate_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / IMPORTED_GATE_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < imported_gate_bytes <= IMPORTED_GATE_FIXTURE_ALLOWANCE
    assert IMPORTED_GATE_FIXTURE_ALLOWANCE == (
        (imported_gate_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    tax_tables_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / TAX_TABLES_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < tax_tables_bytes <= TAX_TABLES_FIXTURE_ALLOWANCE
    assert TAX_TABLES_FIXTURE_ALLOWANCE == (
        (tax_tables_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    slash_date_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / SLASH_DATE_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < slash_date_bytes <= SLASH_DATE_FIXTURE_ALLOWANCE
    assert SLASH_DATE_FIXTURE_ALLOWANCE == (
        (slash_date_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    information_duty_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / INFORMATION_DUTY_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < information_duty_bytes <= INFORMATION_DUTY_FIXTURE_ALLOWANCE
    assert INFORMATION_DUTY_FIXTURE_ALLOWANCE == (
        (information_duty_bytes + 64 * 1024 - 1) // (64 * 1024)
    ) * (64 * 1024)
    lifted_ban_bytes = sum(
        path.stat().st_size
        for path in (FIXTURES / LIFTED_BAN_FIXTURE).rglob("*")
        if path.is_file()
    )
    assert 0 < lifted_ban_bytes <= LIFTED_BAN_FIXTURE_ALLOWANCE
    assert (
        total
        - raw_merge_bytes
        - proof_alias_bytes
        - printed_table_bytes
        - schedule_n_bytes
        - flat_roman_bytes
        - usc_1396a_xx_bytes
        - leaf_roman_bytes
        - counterfactual_if_bytes
        - section_entry_bytes
        - year_label_bytes
        - footnote_mark_bytes
        - size_range_bytes
        - mn_fpg_bytes
        - existence_bytes
        - page_number_bytes
        - imported_gate_bytes
        - tax_tables_bytes
        - slash_date_bytes
        - information_duty_bytes
        - lifted_ban_bytes
        <= BASE_MAX_FIXTURE_BYTES
    )


def test_usc_1396a_xx_fixture_pins_rulespec_provenance():
    directory = FIXTURES / USC_1396A_XX_FIXTURE
    provenance = load_fixture(directory).provenance
    assert provenance["rulespec_repository"] == "TheAxiomFoundation/rulespec-us"
    assert provenance["rulespec_ref"] == "475bff3308d583be03062c924f75e1f0bae01281"
    assert provenance["module_path"] == "us/statutes/42/1396a/xx.yaml"
    assert provenance["candidate_apply_manifest"] == (
        ".axiom/encoding-manifests/us/statutes/42/1396a/xx.json"
    )
    assert provenance["candidate_apply_manifest_git_blob_sha1"] == (
        "88eded10f90008c5dc43678f04fe2b979e8c97a5"
    )
    provider = "providers/us/statutes/26/3304.yaml"
    assert provenance["context_imports"] == {"us:statutes/26/3304": provider}

    # Git blobs and raw SHA-256s from the pinned rulespec-us revision.
    expected = {
        "candidate.yaml": (
            "ed0bf80a83de2a7f4d2a832223c63ba2f14e06e2",
            "b387ca2b62e96b93cb4e7c2f6277a2c83b2dc311327c318e10142d281c4ea047",
        ),
        "candidate.test.yaml": (
            "859fef70bfad3007f939c795472bd839de9c93ea",
            "15d9056fb28e894ce391d0fb5bd101ef8bceb476acd5288bdc7e49d7a2115f89",
        ),
        provider: (
            "42738de963f9ba4dd2f3e07f3de824f2d3095c1a",
            "86fc1e04b86968a3fea7737fce53a8297bc20be9c7896e4527512caed95bff86",
        ),
    }
    declared_blobs = (
        provenance["input_git_blob_sha1"] | provenance["provider_git_blob_sha1"]
    )
    for relative, (blob, sha256) in expected.items():
        data = _read_inside(directory, relative)
        assert _git_blob_sha1(data) == blob == declared_blobs[relative], relative
        assert hashlib.sha256(data).hexdigest() == sha256, relative
        assert provenance["files"][relative] == sha256, relative


def test_usc_1396a_xx_diagnostic_command_uses_relative_paths():
    provenance = load_fixture(FIXTURES / USC_1396A_XX_FIXTURE).provenance
    command = shlex.split(provenance["diagnostic_command"])
    assert command[:3] == ["python", "scripts/replay_us_failure_bundles.py", "replay"]
    args = build_parser().parse_args(command[2:])
    assert args.bundles is None
    for path in (args.fixtures, args.out):
        assert path and not PureWindowsPath(path).anchor and not path.startswith("~")


def test_printed_table_fixture_keeps_its_derived_runtime_input_origin():
    import yaml

    from axiom_encode.harness.bound_capital_gift_operands import bind_capital_gift
    from tests.t1170_contract_projection import (
        REMOVED_RULES,
        historical,
        projected_static,
    )
    from tests.test_capital_gift_real_engine import _cases

    directory = FIXTURES / PRINTED_TABLE_FIXTURE
    case = load_fixture(directory)
    metadata = case.provenance
    static = projected_static()
    assert metadata["derivation"]["not_historical_encoder_output"] is True
    repository = Path(__file__).resolve().parents[1]
    for origin in metadata["derivation"]["base_inputs"].values():
        raw = (repository / origin["path"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == origin["sha256"]
        assert (
            hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest()
            == origin["git_blob_sha1"]
        )
    assert case.candidate == static["policy_yaml"]
    assert case.tests == yaml.safe_dump(_cases(True), sort_keys=False)
    assert len(yaml.safe_load(case.tests)) == 124
    guide = (directory / "public-source-context/p113.txt").read_text()
    assert guide == historical("t1170-static.json")["p113_body"]
    assert (
        metadata["supplemental_public_sources"]["public-source-context/p113.txt"][
            "offline_replay_input"
        ]
        is False
    )
    binding = bind_capital_gift(case.candidate, case.source, guide)
    assert binding is not None and len(binding.rules) == 64
    assert REMOVED_RULES.isdisjoint(rule.name for rule in binding.rules)
    # The capture test executes these same bytes; an offline replay does not
    # acquire that test's private observations or become an accepted control.
    assert case_is_control(case) is False
    report = json.loads((directory / "issues.json").read_text())
    assert any("t1170-evidence" in issue for issue in report["issues"])


def test_public_proof_alias_diagnostic_preserves_its_public_inputs():
    directory = FIXTURES / PROOF_ALIAS_FIXTURE
    case = load_fixture(directory)
    mutation = case.provenance["mutation"]
    parent = FIXTURES / mutation["base_fixture"]
    original = (parent / "candidate.yaml").read_text()
    transformed = original
    for replacement in mutation["replacements"]:
        assert transformed.count(replacement["old"]) == 1
        transformed = transformed.replace(replacement["old"], replacement["new"], 1)
    assert transformed == case.candidate
    assert mutation["not_historical_encoder_output"] is True
    assert case.context == {}
    for name, digest in mutation["original_hashes"].items():
        assert hashlib.sha256((parent / name).read_bytes()).hexdigest() == digest
        blob = hashlib.sha1(
            f"blob {(parent / name).stat().st_size}\0".encode()
            + (parent / name).read_bytes()
        ).hexdigest()
        assert blob == mutation["original_git_blobs"][name]
        if name != "candidate.yaml":
            assert (directory / name).read_bytes() == (parent / name).read_bytes()
    assert (
        hashlib.sha256(case.candidate.encode()).hexdigest()
        == (mutation["mutated_candidate_sha256"])
    )
    # Reversing only the two proof aliases recovers every parsed value and type.
    payload = yaml.safe_load(case.candidate)
    rule = payload["rules"][0]
    assert "metadata" not in rule
    rule["metadata"] = {"proof": rule.pop("proof")}
    [period] = [
        atom
        for atom in rule["metadata"]["proof"]["atoms"]
        if atom["kind"] == "effective_period"
    ]
    source = period["source"]
    assert "excerpt" not in source
    source["excerpt"] = source.pop("quote")
    assert payload == yaml.safe_load(original)


def test_public_proof_alias_diagnostic_replays_without_the_old_false_positive():
    case = load_fixture(FIXTURES / PROOF_ALIAS_FIXTURE)
    original = load_fixture(FIXTURES / case.provenance["mutation"]["base_fixture"])
    recorded = json.loads((FIXTURES / PROOF_ALIAS_FIXTURE / "issues.json").read_text())
    assert recorded["control"] is False
    assert len(recorded["issues"]) == 1
    assert "`2026-03-01`" in recorded["issues"][0]
    assert recorded["rules"] == {"complete-source-unit:effective-date": 1}
    for candidate in (original, case):
        replayed = replay_case(candidate)
        assert replayed["error"] is None
        assert replayed["issues"] == []
    # Removing the date-bearing atom must restore the refusal; aliases do not
    # disable examination of the unit or make an arbitrary date supported.
    payload = yaml.safe_load(case.candidate)
    atoms = payload["rules"][0]["proof"]["atoms"]
    atoms[:] = [atom for atom in atoms if atom["kind"] != "effective_period"]
    unsupported = replay_case(
        dataclasses.replace(case, candidate=yaml.safe_dump(payload, sort_keys=False))
    )
    assert unsupported["error"] is None
    assert len(unsupported["issues"]) == 1
    assert "`2026-03-01`" in unsupported["issues"][0]


def test_public_proof_alias_diagnostic_keeps_proof_results_and_authentication_limit():
    from axiom_encode.harness.proof_validator import validate_rulespec_proofs

    case = load_fixture(FIXTURES / PROOF_ALIAS_FIXTURE)
    original = load_fixture(FIXTURES / case.provenance["mutation"]["base_fixture"])
    structural = [
        validate_rulespec_proofs(candidate.candidate) for candidate in (original, case)
    ]
    assert structural[0] == structural[1]
    assert structural[0].passed and structural[0].atoms_checked == 20
    available_text = [
        validate_rulespec_proofs(
            candidate.candidate, source_texts={candidate.citation: candidate.source}
        )
        for candidate in (original, case)
    ]
    assert available_text[0] == available_text[1]
    assert not available_text[0].passed
    assert available_text[0].atoms_checked == 20
    assert len(available_text[0].issues) == 4
    assert all(
        "Proof source unresolved:" in issue
        and "us-az/manual/des/archived-policy/2026-03-23-whats-changed" in issue
        for issue in available_text[0].issues
    )


def test_real_engine_public_proof_alias_preserves_program_and_companion(
    real_engine, tmp_path
):
    from axiom_encode.harness.validator_pipeline import ValidatorPipeline
    from axiom_encode.rules_engine_compat import run_rulespec_compile

    case = load_fixture(FIXTURES / PROOF_ALIAS_FIXTURE)
    original = load_fixture(FIXTURES / case.provenance["mutation"]["base_fixture"])
    assert case.context == {}
    checkout = tmp_path / "rulespec-us"
    country = checkout / case.policy_prefix
    program = country / case.module_path
    program.parent.mkdir(parents=True)
    receipt = binding_receipt(real_engine)
    config = checkout / ".axiom/toolchain.toml"
    config.parent.mkdir(parents=True)
    config.write_text(
        f'[toolchain]\naxiom_rules_engine_ref = "{receipt["engine_commit"]}"\n'
    )
    program.with_name(program.stem + ".test.yaml").write_text(case.tests)
    payloads = []
    for index, content in enumerate((original.candidate, case.candidate)):
        program.write_text(content)
        output = tmp_path / f"compiled-{index}.json"
        compiled = run_rulespec_compile(
            binary=real_engine.binary,
            program=program,
            rulespec_roots=[checkout],
            output=output,
            cwd=real_engine.root,
            env={"PATH": os.environ.get("PATH", "")},
        )
        assert compiled.returncode == 0, compiled.stderr or compiled.stdout
        payloads.append(output.read_bytes())
        pipeline = ValidatorPipeline(
            policy_repo_path=country,
            axiom_rules_path=real_engine.root,
            local_corpus_release=None,
            enable_oracles=False,
            max_workers=1,
            axiom_rules_engine_ref=receipt["engine_commit"],
        )
        assert (
            pipeline._run_rulespec_test_cases(
                rules_file=program,
                compiled_path=output,
                compiled_payload=json.loads(output.read_text()),
                cases=yaml.safe_load(case.tests),
            )
            == []
        )
    assert payloads[0] == payloads[1]


@pytest.mark.parametrize(
    "changes",
    [
        {"run_url": "https://github.com/example/actions/runs/1"},
        {"source_matches_attestation": True},
        {"candidate_matches_bundle_inventory": True},
        {"candidate_matches_recorded_issues": True},
        {"recorded_verdict": "accepted"},
        {"encoder_tree": "unresolved"},
        {"run_id": "1"},
        {"diagnostic_command": "invented"},
        {"input_origins": {}},
    ],
)
def test_local_diagnostic_cannot_claim_native_or_unbound_provenance(changes):
    directory = FIXTURES / "local-schedule2-floor-20261113"
    case = load_fixture(directory)
    altered = dataclasses.replace(case, provenance={**case.provenance, **changes})
    with pytest.raises(AssertionError):
        _assert_local_diagnostic_provenance(directory, altered)


def _copy_fixture(source: Path, tmp_path: Path) -> Path:
    copy = tmp_path / source.name
    for path in source.rglob("*"):
        if path.is_file():
            target = copy / path.relative_to(source)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(path.read_bytes())
    return copy


def _small_fixture() -> Path:
    return min(
        fixture_directories(FIXTURES),
        key=lambda d: sum(p.stat().st_size for p in d.rglob("*") if p.is_file()),
    )


def _rewrite_metadata(copy: Path, **changes) -> None:
    metadata = json.loads((copy / FIXTURE_FILE).read_text())
    for key, value in changes.items():
        if value is None:
            metadata.pop(key, None)
        else:
            metadata[key] = value
    (copy / FIXTURE_FILE).write_text(json.dumps(metadata, indent=2) + "\n")


def test_tampered_fixture_bytes_are_rejected(tmp_path):
    copy = _copy_fixture(_small_fixture(), tmp_path)
    (copy / "candidate.yaml").write_text(
        (copy / "candidate.yaml").read_text() + "\n# edited\n"
    )

    with pytest.raises(ValueError, match="sha256 mismatch"):
        load_fixture(copy)


def test_unlisted_fixture_files_are_rejected(tmp_path):
    copy = _copy_fixture(_small_fixture(), tmp_path)
    (copy / "context").mkdir(exist_ok=True)
    (copy / "context" / "extra.yaml").write_text("format: rulespec/v1\n")

    with pytest.raises(ValueError, match="files on disk differ"):
        load_fixture(copy)


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"split": "test"}, "split must be one of"),
        ({"recorded_verdict": ""}, "recorded_verdict must be a non-empty string"),
        ({"recorded_verdict": 3}, "recorded_verdict must be a non-empty string"),
    ],
)
def test_invalid_split_and_verdict_are_rejected(tmp_path, changes, message):
    copy = _copy_fixture(_small_fixture(), tmp_path)
    _rewrite_metadata(copy, **changes)

    with pytest.raises(ValueError, match=re.escape(message)):
        load_fixture(copy)


def test_split_and_control_come_from_fixture_metadata(tmp_path):
    copy = _copy_fixture(_small_fixture(), tmp_path)
    _rewrite_metadata(copy, split=HELD_OUT, recorded_verdict="validated")

    case = load_fixture(copy)
    report = build_report([case])

    assert report["cases"][0]["split"] == HELD_OUT
    assert report["cases"][0]["control"] is True
    assert report["summary"]["splits"][HELD_OUT]["cases"] == 1
    assert report["summary"]["controls"]["cases"] == 1
    with pytest.raises(ValueError, match="visible fixtures only"):
        snapshot_from_report(report)


def test_failure_class_vocabulary():
    assert {code: set(subs) for code, subs in FAILURE_CLASSES.items()} == {
        "encoder": {"omission", "formula", "test", "harness"},
        "validator_fp": set(),
        "corpus": {"content", "metadata"},
        "dependency": set(),
        "selection": set(),
        "engine": set(),
        "migration": {"schema", "elided_excerpt"},
        "process": set(),
        "infra": set(),
        "unknown": set(),
    }


@pytest.mark.parametrize(
    ("label", "message"),
    [
        ({"expected_class": "bogus"}, "unknown expected_class 'bogus'"),
        (
            {
                "expected_class": "selection",
                "expected_subclass": "schema",
                "class_evidence": "x",
                "class_source": "hand",
            },
            "expected_subclass 'schema' is not a subclass of 'selection'",
        ),
        (
            {"expected_class": "selection", "class_source": "hand"},
            "needs a non-empty class_evidence",
        ),
        (
            {"expected_class": "selection", "class_evidence": "x"},
            "class_source must be one of",
        ),
        ({"class_source": "hand"}, "class_source without expected_class"),
    ],
)
def test_invalid_failure_class_labels_are_rejected(tmp_path, label, message):
    copy = _copy_fixture(_small_fixture(), tmp_path)
    _rewrite_metadata(copy, **label)

    with pytest.raises(ValueError, match=re.escape(message)):
        load_fixture(copy)


def test_private_labels_are_reported_but_never_pinned(tmp_path):
    # Hand labels live in the private benchmark; the replay still reads them.
    copy = _copy_fixture(_small_fixture(), tmp_path)
    _rewrite_metadata(
        copy,
        expected_class="encoder",
        expected_subclass="test",
        class_evidence="synthetic label",
        class_source="hand",
    )
    labeled = load_fixture(copy)
    unlabeled = dataclasses.replace(labeled, case_id="unlabeled-copy", provenance={})

    report = build_report([labeled, unlabeled])

    rows = {row["id"]: row for row in report["cases"]}
    assert rows[labeled.case_id]["expected_class"] == "encoder"
    assert rows[labeled.case_id]["expected_subclass"] == "test"
    assert rows["unlabeled-copy"]["expected_class"] is None
    assert report["summary"]["expected_classes"] == {"encoder": 1, "unlabeled": 1}
    assert re.search(r"^  encoder +1$", format_summary(report), re.MULTILINE)
    assert "expected_class" not in json.dumps(snapshot_from_report(report))


def _report(cases, load_errors=()):
    return {
        "schema": "axiom-encode/us-replay-report/v1",
        "encoder_version": "0.0.0",
        "context": "workspace",
        "seconds": 0.1,
        "summary": {
            "cases": len(cases),
            "clean": sum(1 for c in cases if not c["issues"] and not c["error"]),
            "errors": sum(1 for c in cases if c["error"]),
            "issues": sum(len(c["issues"]) for c in cases),
            "rules": {},
        },
        "cases": cases,
        "load_errors": list(load_errors),
    }


def _case(case_id, issues, error=None, *, split=None, control=False):
    rules = {}
    for issue in issues:
        rule = re.search(r"\[([a-z-]+:[a-z-]+)\]", issue).group(1)
        rules[rule] = rules.get(rule, 0) + 1
    row = {
        "id": case_id,
        "citation": "us/statute/26/32",
        "issues": issues,
        "rules": rules,
        "error": error,
        "control": control,
        "imports_unresolved": [],
        "deferral_providers_unresolved": [],
    }
    if split:
        row["split"] = split
    return row


NUMERIC = "[complete-source-unit:numeric-recall] value 7 has no named scalar"
TESTS = "[complete-source-unit:tests] missing paired case"
STRUCTURE = "[complete-source-unit:structure] paragraph (b) has no rule"


# --- the snapshot pins exact findings ------------------------------------------


def test_drift_lists_every_added_and_removed_finding():
    pinned = snapshot_from_report(_report([_case("a", [NUMERIC, TESTS])]))

    assert snapshot_drift(pinned, _report([_case("a", [TESTS, NUMERIC])])) == []
    assert snapshot_drift(pinned, _report([_case("a", [TESTS])])) == [f"a - {NUMERIC}"]
    # Same counts per rule, different text: a reworded finding is drift too.
    reworded = NUMERIC.replace("value 7", "value 8")
    assert snapshot_drift(pinned, _report([_case("a", [reworded, TESTS])])) == [
        f"a - {NUMERIC}",
        f"a + {reworded}",
    ]
    assert snapshot_drift(pinned, _report([_case("a", [NUMERIC, NUMERIC, TESTS])])) == [
        f"a + {NUMERIC}"
    ]


def test_drift_flags_missing_new_erroring_and_reclassified_fixtures():
    pinned = snapshot_from_report(_report([_case("a", [TESTS])]))

    assert snapshot_drift(pinned, _report([_case("b", [TESTS])])) == [
        "a: pinned fixture is missing from the replay",
        "b: fixture is not pinned in the snapshot",
    ]
    assert snapshot_drift(
        pinned, _report([_case("a", [], error="ValueError: boom")])
    ) == ["a: replay error 'ValueError: boom'"]
    assert snapshot_drift(pinned, _report([_case("a", [TESTS], control=True)])) == [
        "a: control flag changed"
    ]
    with pytest.raises(ValueError, match="not a US replay snapshot"):
        snapshot_drift({}, _report([_case("a", [TESTS])]))
    old = {"schema": "axiom-encode/us-replay-snapshot/v1", "cases": {}}
    assert snapshot_drift(old, _report([]))[0].endswith("rewrite it")


def test_drift_output_is_bounded_per_case():
    pinned = snapshot_from_report(_report([_case("a", [])]))
    many = [f"[complete-source-unit:tests] case {n:03}" for n in range(30)]

    lines = snapshot_drift(pinned, _report([_case("a", many)]), limit=5)

    assert len(lines) == 6
    assert lines[-1] == "a + ... 25 more"


def test_snapshot_never_pins_errors():
    with pytest.raises(ValueError, match="never pinned"):
        snapshot_from_report(_report([_case("a", [], error="E: x")]))
    with pytest.raises(ValueError, match="never pinned"):
        snapshot_from_report(_report([], load_errors=[{"bundle": "x"}]))


# --- the guard: clean and control fixtures stay clean ---------------------------


def test_guard_refuses_clean_fixtures_that_become_refused_or_removed():
    base = snapshot_from_report(
        _report([_case("clean", []), _case("gone", []), _case("dirty", [TESTS])])
    )
    after = _report(
        [
            _case("clean", [NUMERIC]),
            _case("dirty", [TESTS, NUMERIC]),
            _case("new", [TESTS]),
        ]
    )

    violations = guard_violations(base, after)

    assert [line.split(" ")[0].rstrip(":") for line in violations] == ["clean", "gone"]
    assert "clean fixture is now refused with 1 findings" in violations[0]
    assert violations[1] == "gone: clean fixture was removed"


def test_guard_covers_new_controls_and_errors():
    base = snapshot_from_report(_report([_case("clean", [])]))
    after = _report(
        [
            _case("clean", [], error="ValueError: boom"),
            _case("ctl", [STRUCTURE], control=True),
            _case("ok-ctl", [], control=True),
        ]
    )

    violations = guard_violations(base, after)

    assert violations[0] == "clean: clean fixture now errors: ValueError: boom"
    assert violations[1].startswith("ctl (us/statute/26/32): control is now refused")
    assert len(violations) == 2


def test_unneeded_allowances_are_listed():
    base = snapshot_from_report(_report([_case("clean", []), _case("dirty", [TESTS])]))
    after = _report([_case("clean", [NUMERIC]), _case("dirty", [TESTS])])

    assert unneeded_allowances(base, after, {"clean": "x"}) == []
    assert unneeded_allowances(base, after, {"clean": "x", "dirty": "y"}) == ["dirty"]


def test_guard_accepts_a_recorded_reason_and_needs_a_base():
    base = snapshot_from_report(_report([_case("clean", []), _case("gone", [])]))
    after = _report([_case("clean", [NUMERIC])])

    assert (
        guard_violations(
            base, after, {"clean": "true defect: 7 is operative", "gone": "dup"}
        )
        == []
    )
    # A blank reason is no reason.
    assert len(guard_violations(base, after, {"clean": " ", "gone": "dup"})) == 1
    # Without a base snapshot only controls are guarded.
    assert guard_violations(None, after) == []
    # A v1 base snapshot (counts only) still guards its clean fixtures.
    v1 = {
        "schema": "axiom-encode/us-replay-snapshot/v1",
        "cases": {"clean": {"issues": 0, "error": None}},
    }
    assert len(guard_violations(v1, after)) == 1


# --- split-aware compare ----------------------------------------------------------


def test_compare_counts_issue_level_changes_by_rule():
    before = _report([_case("a", [NUMERIC, TESTS]), _case("b", [TESTS])])
    after = _report([_case("a", []), _case("b", [TESTS, NUMERIC])])

    diff = compare_reports(before, after)

    assert diff["removed_by_rule"] == {
        "complete-source-unit:numeric-recall": 1,
        "complete-source-unit:tests": 1,
    }
    assert diff["added_by_rule"] == {"complete-source-unit:numeric-recall": 1}
    assert diff["newly_clean"] == ["a"]
    assert (diff["issues_before"], diff["issues_after"]) == (3, 2)
    assert diff["splits"][VISIBLE]["compared"] == 2
    assert diff["splits"][HELD_OUT]["compared"] == 0


def test_compare_never_counts_a_crash_as_removed_issues():
    before = _report([_case("a", [NUMERIC, TESTS]), _case("b", [], error="E: x")])
    after = _report([_case("a", [], error="E: boom"), _case("b", [TESTS])])

    diff = compare_reports(before, after)

    assert diff["compared"] == 0
    assert [item["id"] for item in diff["errored"]] == ["a", "b"]
    assert diff["removed_by_rule"] == {} and diff["added_by_rule"] == {}
    assert diff["newly_clean"] == [] and diff["newly_failing"] == []
    assert (diff["clean_before"], diff["clean_after"]) == (0, 0)
    assert "ERRORED (not compared): 2" in format_comparison(diff)


def test_compare_splits_totals_and_hides_held_out_cases():
    before = _report(
        [
            _case("v1", [NUMERIC]),
            _case("v2", []),
            _case("h1", [TESTS, NUMERIC], split=HELD_OUT),
            _case("h2", [TESTS]),
        ]
    )
    after = _report(
        [
            _case("v1", []),
            _case("v2", [STRUCTURE]),
            _case("h1", [TESTS], split=HELD_OUT),
            _case("h2", []),
        ]
    )

    # h2 is held out only through the split map, which wins over report rows.
    diff = compare_reports(before, after, split_of={"h2": HELD_OUT, "v1": VISIBLE})

    visible, held_out = diff["splits"][VISIBLE], diff["splits"][HELD_OUT]
    assert (visible["compared"], held_out["compared"]) == (2, 2)
    assert (visible["issues_before"], visible["issues_after"]) == (1, 1)
    assert (held_out["issues_before"], held_out["issues_after"]) == (3, 1)
    assert visible["newly_clean"] == ["v1"] and visible["newly_failing"] == ["v2"]
    assert held_out["newly_clean"] == ["h2"]
    assert held_out["removed_by_rule"] == {
        "complete-source-unit:numeric-recall": 1,
        "complete-source-unit:tests": 1,
    }
    assert {c["id"]: c["split"] for c in diff["changed"]} == {
        "v1": VISIBLE,
        "v2": VISIBLE,
        "h1": HELD_OUT,
        "h2": HELD_OUT,
    }
    text = format_comparison(diff)
    assert "held_out: 2 modules, issues 3 -> 1" in text
    assert "h1 (" not in text and "h2 (" not in text
    assert "(2 changed held-out modules not listed)" in text
    assert "h1 (" in format_comparison(diff, show_held_out=True)


def test_split_map_reads_json_objects_and_manifest_lines(tmp_path):
    as_object = tmp_path / "split.json"
    as_object.write_text(json.dumps({"cases": {"a": "visible", "b": "held_out"}}))
    as_lines = tmp_path / "manifest.jsonl"
    as_lines.write_text(
        '{"case_id": "a", "split": "visible"}\n'
        '{"kind": "run", "run_id": "x"}\n\n'
        '{"case_id": "b", "split": "held_out"}\n'
    )
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"a": "test"}))

    assert load_split_map(as_object) == {"a": "visible", "b": "held_out"}
    assert load_split_map(as_lines) == {"a": "visible", "b": "held_out"}
    with pytest.raises(ValueError, match="split must be one of"):
        load_split_map(bad)


def test_compare_cli_hides_cases_held_out_only_in_the_before_report(tmp_path, capsys):
    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    before.write_text(json.dumps(_report([_case("h", [TESTS], split=HELD_OUT)])))
    after.write_text(json.dumps(_report([_case("h", [])])))

    assert main(["compare", str(before), str(after), "--json"]) == 0
    assert '"h"' not in capsys.readouterr().out


def test_ci_cli_skips_the_replay_when_no_trigger_path_changed(tmp_path, capsys):
    head = subprocess.run(
        ["git", "-C", str(FIXTURES.parents[2]), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    assert main(["ci", "--changed-since", head, "--fixtures", str(tmp_path)]) == 0
    assert "passes without a replay" in capsys.readouterr().out


def test_compare_cli_hides_held_out_cases_in_json(tmp_path, capsys):
    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    split = tmp_path / "split.json"
    before.write_text(json.dumps(_report([_case("v", [TESTS]), _case("h", [TESTS])])))
    after.write_text(json.dumps(_report([_case("v", []), _case("h", [])])))
    split.write_text(json.dumps({"h": "held_out"}))

    assert (
        main(["compare", str(before), str(after), "--split", str(split), "--json"]) == 0
    )
    output = capsys.readouterr().out
    diff = json.loads(output)
    assert [c["id"] for c in diff["changed"]] == ["v"]
    assert diff["newly_clean"] == ["v"] and diff["newly_clean_held_out"] == 1
    assert diff["splits"]["held_out"]["newly_clean"] == 1
    assert '"h"' not in output

    assert (
        main(
            [
                "compare",
                str(before),
                str(after),
                "--split",
                str(split),
                "--json",
                "--show-held-out",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["splits"]["held_out"]["newly_clean"] == [
        "h"
    ]


# --- the CI gate ---------------------------------------------------------------------


@pytest.mark.parametrize(
    ("paths", "needed"),
    [
        (["src/axiom_encode/harness/source_completeness.py"], True),
        (["src/axiom_encode/bare_structure.py"], True),
        (["src/axiom_encode/corpus_resolver.py"], True),
        (["tests/fixtures/us_replay_benchmark/snapshot.json"], True),
        (["scripts/replay_us_failure_bundles.py"], True),
        (["uv.lock"], True),
        (["docs/us-replay-benchmark.md", "README.md"], False),
        (["src/axiom_encode/cli.py"], False),
        (["src/axiom_encode/harness_extra.py"], False),
        (["src/axiom_encode/bare_structure.pyc"], False),
        ([], False),
    ],
)
def test_replay_trigger_paths(paths, needed):
    assert replay_is_needed(paths) is needed


def test_modules_the_replay_loads_trigger_it():
    loaded = analyzer_module_paths()

    assert "src/axiom_encode/harness/source_completeness.py" in loaded
    assert "src/axiom_encode/numeric_equality.py" in loaded
    assert replay_is_needed(["src/axiom_encode/numeric_equality.py"], loaded)
    assert not replay_is_needed(["src/axiom_encode/numeric_equality.py"])
    assert not replay_is_needed(["docs/us-replay-benchmark.md"], loaded)


def test_trigger_paths_exist():
    root = FIXTURES.parents[2]
    for trigger in REPLAY_TRIGGER_PATHS:
        assert (root / trigger).exists(), trigger


def test_gate_markdown_reports_verdict_and_changed_fixtures():
    base = snapshot_from_report(_report([_case("a", [TESTS]), _case("b", [])]))
    report = _report([_case("a", []), _case("b", [])])

    passed = gate_markdown(report, base, {"replay errors": []})
    failed = gate_markdown(report, base, {"replay errors": ["a: boom"]})

    assert "**passed**" in passed
    assert "| `a` | `us/statute/26/32` | 1 | 0 | 1 | 0 |" in passed
    assert "**FAILED: replay errors**" in failed
    assert "a: boom" in failed


def test_read_snapshot_at_reads_git_refs_and_fails_closed(tmp_path):
    def git(*args):
        subprocess.run(
            ["git", "-C", str(tmp_path), *args], check=True, capture_output=True
        )

    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "t")
    (tmp_path / "README").write_text("x\n")
    git("add", "README")
    git("commit", "-q", "-m", "no snapshot")
    target = tmp_path / SNAPSHOT_REPO_PATH
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps({"schema": SNAPSHOT_SCHEMA, "cases": {}}))
    git("add", SNAPSHOT_REPO_PATH)
    git("commit", "-q", "-m", "snapshot")

    assert read_snapshot_at("HEAD", repo=tmp_path) == {
        "schema": SNAPSHOT_SCHEMA,
        "cases": {},
    }
    assert read_snapshot_at("HEAD^1", repo=tmp_path) is None
    with pytest.raises(ValueError, match="cannot resolve"):
        read_snapshot_at("no-such-ref", repo=tmp_path)


def test_recorded_issue_classification():
    assert (
        recorded_issue_rule("x.yaml: ci: Test case `c` output `o` expected 1, got 2.")
        == "tests:wrong-expected-value"
    )
    assert recorded_issue_rule("x.yaml: ci: [complete-source-unit:deferral] y") == (
        "complete-source-unit:deferral"
    )


def test_bundle_reads_refuse_symlinks_and_traversal(tmp_path):
    (tmp_path / "outside.txt").write_text("secret")
    root = tmp_path / "bundle"
    root.mkdir()
    (root / "link.txt").symlink_to(tmp_path / "outside.txt")

    with pytest.raises(UnsafeBundlePath, match="symlink"):
        _read_inside(root, "link.txt")
    with pytest.raises(UnsafeBundlePath, match="unsafe relative path"):
        _read_inside(root, "../outside.txt")
    (tmp_path / "linked-root").symlink_to(root)
    (root / "plain.txt").write_text("ok")
    with pytest.raises(UnsafeBundlePath, match="symlinked root"):
        _read_inside(tmp_path / "linked-root", "plain.txt")


IMPORTING_CANDIDATE = """\
format: rulespec/v1
imports:
- us:statutes/26/1#tax_rate
module:
  source_verification:
    corpus_citation_path: us/statute/26/2
rules:
- name: tax
  kind: derived
  entity: TaxUnit
  dtype: Money
  period: Year
  versions:
  - effective_from: '2025-01-01'
    formula: income * tax_rate
"""
CONTEXT_MODULE = """\
format: rulespec/v1
rules:
- name: tax_rate
  kind: parameter
  dtype: Rate
  versions:
  - effective_from: '2025-01-01'
    formula: '0.15'
"""
RECALL_15_PERCENT = (
    "[complete-source-unit:numeric-recall] Authoritative corpus numeric value "
    "0.15 has no named scalar representation."
)


def _synthetic_bundle(tmp_path: Path, context_module: str = CONTEXT_MODULE) -> Path:
    root = tmp_path / "12345" / "x"
    candidate_dir = root / "generated/target/final-rejected-candidate"
    workspace = (
        root / "generated/target/_eval_workspaces/runner-a/us-statute-26-2/workspace"
    )
    (candidate_dir / "statutes/26").mkdir(parents=True)
    (workspace / "context/statutes/26").mkdir(parents=True)
    (root / "generated/target/runner-a/statutes/26").mkdir(parents=True)
    (candidate_dir / "statutes/26/2.yaml").write_text(IMPORTING_CANDIDATE)
    (root / "generated/target/runner-a/statutes/26/2.yaml").write_text(
        IMPORTING_CANDIDATE
    )
    (candidate_dir / "statutes/26/2.test.yaml").write_text("[]\n")
    (candidate_dir / "issues.json").write_text(
        json.dumps(
            {
                "citation": "us/statute/26/2",
                "encoder_version": "0.0.1",
                "issues": ["statutes/26/2.yaml: ci: [complete-source-unit:tests] x"],
            }
        )
    )
    (workspace / "source.txt").write_text("The tax is 15 percent of income.\n")
    (workspace / "context/statutes/26/1.yaml").write_text(context_module)
    (workspace / "context/statutes/26/9.yaml").write_text(CONTEXT_MODULE)
    (workspace / "context-manifest.json").write_text(
        json.dumps(
            {
                "policy_prefix": "us",
                "context_files": [
                    {
                        "import_path": "us:statutes/26/1",
                        "workspace_path": "context/statutes/26/1.yaml",
                    },
                    {
                        "import_path": "us:statutes/26/9",
                        "workspace_path": "context/statutes/26/9.yaml",
                    },
                ],
            }
        )
    )
    candidate_sha = hashlib.sha256(IMPORTING_CANDIDATE.encode())
    (root / "metadata.json").write_text(
        json.dumps(
            {
                "citation": "us/statute/26/2",
                "encoder_commit": "a" * 40,
                "workflow_run_id": "12345",
                "files": [
                    {
                        "path": "target/final-rejected-candidate/statutes/26/2.yaml",
                        "sha256": candidate_sha.hexdigest(),
                    }
                ],
            }
        )
    )
    return root


def test_extract_copies_only_imported_context_and_authenticates(tmp_path):
    bundle = _synthetic_bundle(tmp_path)
    (module,) = discover_bundle_modules(bundle.parent)

    fixture = extract_fixture(module, tmp_path / "fixtures")
    case = load_fixture(fixture)
    provenance = json.loads((fixture / FIXTURE_FILE).read_text())

    assert module.runner == "runner-a"
    assert case.context == {"us:statutes/26/1": CONTEXT_MODULE}
    assert not (fixture / "context/statutes/26/9.yaml").exists()
    assert provenance["candidate_matches_bundle_inventory"] is True
    assert provenance["recorded_rules"] == {"complete-source-unit:tests": 1}
    with pytest.raises(FileExistsError):
        extract_fixture(module, tmp_path / "fixtures")


def test_exports_bind_the_exact_bytes_of_the_context_module(tmp_path):
    written = CONTEXT_MODULE.replace("\n", "\r\n")
    bundle = _synthetic_bundle(tmp_path, written)
    (module,) = discover_bundle_modules(bundle.parent)
    extracted = load_fixture(extract_fixture(module, tmp_path / "fixtures"))

    for case in (extracted, bundle_case(module)):
        (export,) = import_export_bindings(case)
        symbols, _unresolved = import_symbol_contents(case)

        assert export.content_sha256 == hashlib.sha256(written.encode()).hexdigest()
        assert export.canonical_target == f"us:statutes/26/1#{export.export_name}"
        # The numeric reader takes the text as ``Path.read_text`` gives it.
        assert symbols == [(export.export_name, CONTEXT_MODULE)]


def test_imports_resolve_from_context_and_can_be_disabled(tmp_path):
    bundle = _synthetic_bundle(tmp_path)
    (module,) = discover_bundle_modules(bundle.parent)
    case = load_fixture(extract_fixture(module, tmp_path / "fixtures"))

    with_context = build_report([case])
    without_context = build_report([case], use_context=False)

    assert with_context["cases"][0]["imports_resolved"] == 1
    assert without_context["cases"][0]["imports_resolved"] == 0
    assert without_context["context"] == "none"
    assert not any(
        RECALL_15_PERCENT in issue for issue in with_context["cases"][0]["issues"]
    )
    assert any(
        RECALL_15_PERCENT in issue for issue in without_context["cases"][0]["issues"]
    )


def _withhold_provider(bundle: Path, action: str, *, keep_bytes: bool = True) -> None:
    """Move the imported provider out of the visible context, as the budget does."""

    slug = bundle / "generated/target/_eval_workspaces/runner-a/us-statute-26-2"
    workspace = slug / "workspace"
    visible = workspace / "context/statutes/26/1.yaml"
    withheld = slug / "withheld-context/context/statutes/26/1.yaml"
    if keep_bytes:
        withheld.parent.mkdir(parents=True)
        withheld.write_bytes(visible.read_bytes())
    visible.unlink()
    manifest_path = workspace / "context-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["context_files"] = [
        item
        for item in manifest["context_files"]
        if item["workspace_path"] != "context/statutes/26/1.yaml"
    ]
    record = {
        "import_path": "us:statutes/26/1",
        "workspace_path": "context/statutes/26/1.yaml",
        "action": action,
    }
    if action == "interface":
        view = "context/statutes/26/1.interface.txt"
        (workspace / view).write_text("interface view, not the module\n")
        manifest["context_files"].append(
            {"import_path": "us:statutes/26/1", "workspace_path": view}
        )
        record["interface_path"] = view
    manifest["context_budget"] = {"withheld": [record]}
    manifest_path.write_text(json.dumps(manifest))


@pytest.mark.parametrize("action", ["interface", "dropped"])
def test_withheld_providers_resolve_from_the_bundle_copy(tmp_path, action):
    bundle = _synthetic_bundle(tmp_path)
    _withhold_provider(bundle, action)
    (module,) = discover_bundle_modules(bundle.parent)

    case = load_fixture(extract_fixture(module, tmp_path / "fixtures"))
    report = build_report([case])

    assert case.context == {"us:statutes/26/1": CONTEXT_MODULE}
    assert report["cases"][0]["imports_resolved"] == 1
    assert not any(RECALL_15_PERCENT in issue for issue in report["cases"][0]["issues"])


def test_a_bundle_without_the_withheld_bytes_is_refused(tmp_path):
    bundle = _synthetic_bundle(tmp_path)
    _withhold_provider(bundle, "dropped", keep_bytes=False)

    cases, errors = load_bundle_cases(bundle.parent)

    assert cases == []
    assert len(errors) == 1
    assert "lacks the real bytes" in str(errors[0])


def test_a_symlinked_withheld_copy_is_refused(tmp_path):
    bundle = _synthetic_bundle(tmp_path)
    _withhold_provider(bundle, "dropped", keep_bytes=False)
    slug = bundle / "generated/target/_eval_workspaces/runner-a/us-statute-26-2"
    target = slug / "withheld-context/context/statutes/26/1.yaml"
    target.parent.mkdir(parents=True)
    outside = tmp_path / "outside.yaml"
    outside.write_text(CONTEXT_MODULE)
    target.symlink_to(outside)

    cases, errors = load_bundle_cases(bundle.parent)

    assert cases == []
    assert "lacks the real bytes" in str(errors[0])


@pytest.mark.parametrize("withheld", [{"a": 1}, ["not-an-object"]])
def test_a_malformed_withheld_list_is_refused(tmp_path, withheld):
    bundle = _synthetic_bundle(tmp_path)
    manifest_path = (
        bundle
        / "generated/target/_eval_workspaces/runner-a/us-statute-26-2/workspace"
        / "context-manifest.json"
    )
    manifest = json.loads(manifest_path.read_text())
    manifest["context_budget"] = {"withheld": withheld}
    manifest_path.write_text(json.dumps(manifest))

    cases, errors = load_bundle_cases(bundle.parent)

    assert cases == []
    assert "context_budget.withheld" in str(errors[0])


def test_imported_value_must_match_to_satisfy_recall(tmp_path):
    bundle = _synthetic_bundle(tmp_path, CONTEXT_MODULE.replace("'0.15'", "'0.2'"))
    (module,) = discover_bundle_modules(bundle.parent)
    case = load_fixture(extract_fixture(module, tmp_path / "fixtures"))

    report = build_report([case])

    assert report["cases"][0]["imports_resolved"] == 1
    assert any(RECALL_15_PERCENT in issue for issue in report["cases"][0]["issues"])


def _extracted_root(tmp_path: Path, *names: str) -> Path:
    root = tmp_path / "fixtures"
    for name in names:
        bundle = _synthetic_bundle(tmp_path / name)
        extract_fixture(discover_bundle_modules(bundle.parent)[0], root, name=name)
    return root


def test_snapshot_cli_writes_checks_and_records_new_fixtures(tmp_path, capsys):
    root = _extracted_root(tmp_path, "first")
    snapshot_path = root / SNAPSHOT_FILE

    assert main(["snapshot", "--fixtures", str(root), "--check"]) == 1
    assert main(["snapshot", "--fixtures", str(root)]) == 0
    assert main(["snapshot", "--fixtures", str(root), "--check"]) == 0
    pinned = json.loads(snapshot_path.read_text())
    assert pinned["schema"] == SNAPSHOT_SCHEMA
    assert pinned["cases"]["first"]["findings"]

    # Any edit to a pinned finding is drift until the snapshot is rewritten.
    edited = json.loads(snapshot_path.read_text())
    edited["cases"]["first"]["findings"][0] += " (edited)"
    snapshot_path.write_text(json.dumps(edited))
    capsys.readouterr()
    assert main(["snapshot", "--fixtures", str(root), "--check"]) == 1
    assert "first - " in capsys.readouterr().out
    assert main(["snapshot", "--fixtures", str(root)]) == 0
    assert json.loads(snapshot_path.read_text()) == pinned

    _synthetic = _synthetic_bundle(tmp_path / "second")
    extract_fixture(discover_bundle_modules(_synthetic.parent)[0], root, name="second")
    assert main(["snapshot", "--fixtures", str(root), "--check"]) == 1
    assert main(["snapshot", "--fixtures", str(root)]) == 0
    assert set(json.loads(snapshot_path.read_text())["cases"]) == {"first", "second"}


def test_snapshot_cli_needs_a_reason_to_refuse_a_clean_fixture(tmp_path, capsys):
    root = _extracted_root(tmp_path, "first")
    snapshot_path = root / SNAPSHOT_FILE
    assert main(["snapshot", "--fixtures", str(root)]) == 0
    # Pretend the base pinned the fixture clean.
    clean = json.loads(snapshot_path.read_text())
    clean["cases"]["first"].update(issues=0, rules={}, findings=[])
    snapshot_path.write_text(json.dumps(clean))

    assert main(["snapshot", "--fixtures", str(root)]) == 1
    assert "clean fixture is now refused" in capsys.readouterr().err
    assert json.loads(snapshot_path.read_text()) == clean
    assert (
        main(["snapshot", "--fixtures", str(root), "--allow-regression", "first"]) == 1
    )
    assert (
        main(["snapshot", "--fixtures", str(root), "--allow-regression", "nope=x"]) == 1
    )
    assert (
        main(
            [
                "snapshot",
                "--fixtures",
                str(root),
                "--allow-regression",
                "first=true defect",
            ]
        )
        == 0
    )
    written = json.loads(snapshot_path.read_text())
    assert written["allowed_regressions"] == {"first": "true defect"}
    # The next rewrite drops reasons it is not given again.
    assert main(["snapshot", "--fixtures", str(root)]) == 0
    assert json.loads(snapshot_path.read_text())["allowed_regressions"] == {}


def test_run_gate_passes_and_fails_on_each_condition(tmp_path):
    root = _extracted_root(tmp_path, "first")
    assert main(["snapshot", "--fixtures", str(root)]) == 0
    snapshot = json.loads((root / SNAPSHOT_FILE).read_text())

    report, failures = run_gate(root, base_snapshot=snapshot)
    assert not any(failures.values()), failures
    assert report["summary"]["cases"] == 1

    # A base that pinned the fixture clean: the guard fails.
    clean_base = json.loads(json.dumps(snapshot))
    clean_base["cases"]["first"].update(issues=0, rules={}, findings=[])
    _, failures = run_gate(root, base_snapshot=clean_base)
    assert failures["clean or control fixtures refused"]
    assert not failures["findings differ from the committed snapshot"]

    # A finding that differs from the committed snapshot: drift fails.
    edited = json.loads(json.dumps(snapshot))
    edited["cases"]["first"]["findings"].pop()
    (root / SNAPSHOT_FILE).write_text(json.dumps(edited))
    _, failures = run_gate(root, base_snapshot=snapshot)
    assert failures["findings differ from the committed snapshot"]

    # A hand edit that keeps the findings but changes the counts: refused.
    hand = json.loads(json.dumps(snapshot))
    hand["cases"]["first"]["issues"] += 1
    (root / SNAPSHOT_FILE).write_text(json.dumps(hand))
    _, failures = run_gate(root, base_snapshot=snapshot)
    assert "a hand edit?" in failures["findings differ from the committed snapshot"][0]

    # A reason for a fixture that does not regress against the base: refused.
    stale = json.loads(json.dumps(snapshot))
    stale["allowed_regressions"] = {"first": "old reason"}
    (root / SNAPSHOT_FILE).write_text(json.dumps(stale))
    _, failures = run_gate(root, base_snapshot=snapshot)
    assert failures["clean or control fixtures refused"] == [
        "allowed_regressions names first, which does not regress against the "
        "base; drop it (rewrite the snapshot without that reason)"
    ]
    # Against a base that pinned it clean, the same reason is needed and passes.
    _, failures = run_gate(root, base_snapshot=clean_base)
    assert not any(failures.values()), failures

    # After that change merges, the base carries the reason and pins the
    # fixture refused: the inherited reason is neither stale nor an excuse.
    merged = json.loads(json.dumps(snapshot))
    merged["allowed_regressions"] = {"first": "old reason"}
    _, failures = run_gate(root, base_snapshot=merged)
    assert not any(failures.values()), failures
    inherited_clean = json.loads(json.dumps(clean_base))
    inherited_clean["allowed_regressions"] = {"first": "old reason"}
    _, failures = run_gate(root, base_snapshot=inherited_clean)
    assert (
        "clean fixture is now refused"
        in (failures["clean or control fixtures refused"][0])
    )

    # A fixture that does not load: a replay error.
    (root / SNAPSHOT_FILE).write_text(json.dumps(snapshot))
    (root / "first" / "candidate.yaml").write_text("tampered\n")
    _, failures = run_gate(root, base_snapshot=snapshot)
    assert "sha256 mismatch" in failures["replay errors"][0]


def test_ci_cli_exit_status_and_summary(tmp_path, capsys):
    root = _extracted_root(tmp_path, "first")
    summary = tmp_path / "summary.md"
    assert main(["ci", "--fixtures", str(root)]) == 1
    assert "no snapshot at" in capsys.readouterr().out
    assert main(["snapshot", "--fixtures", str(root)]) == 0
    assert main(["ci", "--fixtures", str(root), "--summary", str(summary)]) == 0
    assert "**passed**" in summary.read_text()
    assert main(["ci", "--fixtures", str(root), "--base-ref", "no-such-ref-x"]) == 1


def test_rulespec_root_fills_deferral_providers_missing_from_context(tmp_path):
    bundle = _synthetic_bundle(tmp_path)
    candidate = bundle / "generated/target/final-rejected-candidate/statutes/26/2.yaml"
    candidate.write_text(
        IMPORTING_CANDIDATE.replace(
            "rules:\n",
            "  deferred_outputs:\n"
            "  - output: us:statutes/26/2#surtax\n"
            "    reason: Needs the base defined in section 32.\n"
            "    blocked_by:\n"
            "    - us:statutes/26/32#surtax_base\n"
            "rules:\n",
            1,
        )
    )
    (module,) = discover_bundle_modules(bundle.parent)
    rulespec = tmp_path / "rulespec-us"
    (rulespec / "us/statutes/26").mkdir(parents=True)
    (rulespec / "us/statutes/26/32.yaml").write_text(
        "format: rulespec/v1\nrules:\n- name: surtax_base\n  kind: derived\n"
    )

    without_root = load_fixture(extract_fixture(module, tmp_path / "a"))
    with_root = load_fixture(
        extract_fixture(module, tmp_path / "b", rulespec_root=rulespec)
    )
    gap = build_report([without_root])["cases"][0]
    filled = build_report([with_root])["cases"][0]

    assert gap["deferral_providers_unresolved"] == ["us:statutes/26/32#surtax_base"]
    assert filled["deferral_providers_unresolved"] == []
    assert filled["deferral_providers_resolved"] == ["us:statutes/26/32#surtax_base"]
    assert with_root.provenance["context_origins"] == {
        "us:statutes/26/1": "workspace",
        "us:statutes/26/32": "rulespec_ref",
    }
    assert with_root.provenance["context_imports"]["us:statutes/26/32"] == (
        "providers/us/statutes/26/32.yaml"
    )
    provider_bytes = (rulespec / "us/statutes/26/32.yaml").read_bytes()
    assert with_root.provenance["provider_git_blob_sha1"] == {
        "providers/us/statutes/26/32.yaml": hashlib.sha1(
            b"blob %d\0" % len(provider_bytes) + provider_bytes
        ).hexdigest()
    }

    (rulespec / "us/statutes/26/32.yaml").unlink()
    (rulespec / "us/statutes/26/32.yaml").symlink_to(tmp_path / "elsewhere.yaml")
    (tmp_path / "elsewhere.yaml").write_bytes(provider_bytes)
    with pytest.raises(UnsafeBundlePath, match="symlink"):
        extract_fixture(module, tmp_path / "c", rulespec_root=rulespec)


@pytest.mark.parametrize(
    ("target", "key"),
    (
        ("us:statutes/26/32", "us:statutes/26/32"),
        ("us:statutes/26/32.yaml", "us:statutes/26/32"),
        ("us-az:policies/des/faa5/x", "us-az:policies/des/faa5/x"),
        ("statutes/26/32", "us-ok:statutes/26/32"),
        ("/statutes/26/32/", "us-ok:statutes/26/32"),
        ("us:/statutes/26/32", None),
        ("us:statutes/26/32/", None),
        ("us:statutes//26/32", None),
        ("us:statutes/../26/32", None),
        ("us:sources/26/32", None),
        ("US:statutes/26/32", None),
    ),
)
def test_context_keys_follow_the_ci_resolver(target, key):
    assert _context_key(target, "us-ok") == key


def test_unprefixed_imports_without_a_policy_prefix_count_as_unresolved():
    case = ReplayCase(
        case_id="x",
        run_id="1",
        citation="us/statute/26/2",
        module_path="statutes/26/2.yaml",
        candidate=IMPORTING_CANDIDATE.replace(
            "us:statutes/26/1#tax_rate", "statutes/26/1#tax_rate"
        ),
        tests=None,
        source="The tax is 15 percent of income.",
        source_metadata=None,
        policy_prefix=None,
    )

    assert import_symbol_contents(case) == ([], ["statutes/26/1#tax_rate"])


_FAKE_IMPORT_URI = "us:statutes/26/1#tax_rate"


def _replay_case_with(candidate: str) -> ReplayCase:
    return ReplayCase(
        case_id="x",
        run_id="1",
        citation="us/statute/26/2",
        module_path="statutes/26/2.yaml",
        candidate=candidate,
        tests=None,
        source="The tax is 15 percent of income.",
        source_metadata=None,
        policy_prefix="us",
        context={"us:statutes/26/1": "format: rulespec/v1\nrules: []\n"},
    )


@pytest.mark.parametrize(
    "candidate",
    (
        "format: rulespec/v1\nmodule:\n  summary: |\n    imports:\n"
        f"      - {_FAKE_IMPORT_URI}\nrules: []\n",
        f"format: rulespec/v1\nmodule:\n  imports:\n    - {_FAKE_IMPORT_URI}\n"
        "rules: []\n",
        "format: rulespec/v1\nrules:\n  - name: tax\n    description: |\n"
        f"      imports:\n        - {_FAKE_IMPORT_URI}\n",
        f'format: rulespec/v1\nimports:\n  - "{_FAKE_IMPORT_URI} "\nrules: []\n',
        f"format: rulespec/v1\nimports:\n  - {_FAKE_IMPORT_URI}\nrules: [unclosed\n",
    ),
    ids=(
        "summary_block_scalar",
        "nested_under_module",
        "rule_description_block_scalar",
        "quoted_item_with_space",
        "unparsable_yaml",
    ),
)
def test_replay_binds_no_symbol_for_text_the_engine_does_not_import(candidate):
    assert import_symbol_contents(_replay_case_with(candidate)) == ([], [])


@pytest.mark.parametrize(
    "imports_block",
    (
        f"imports:\n  - {_FAKE_IMPORT_URI}\n",
        f"imports: [{_FAKE_IMPORT_URI}]\n",
        f'"imports":\n  - "{_FAKE_IMPORT_URI}"\n',
    ),
    ids=("block_sequence", "flow_sequence", "quoted_key_and_item"),
)
def test_replay_binds_and_collects_context_for_a_top_level_import(imports_block):
    candidate = "format: rulespec/v1\n" + imports_block + "rules: []\n"
    case = _replay_case_with(candidate)

    assert import_symbol_contents(case) == (
        [("tax_rate", case.context["us:statutes/26/1"])],
        [],
    )
    assert referenced_context_keys(candidate, "us") == ["us:statutes/26/1"]


def test_symlinked_bundle_roots_are_load_errors(tmp_path):
    real = _synthetic_bundle(tmp_path / "real")
    linked = tmp_path / "bundles" / "777"
    linked.mkdir(parents=True)
    (linked / "x").symlink_to(real)

    cases, errors = load_bundle_cases(tmp_path / "bundles")

    assert cases == []
    assert len(errors) == 1 and errors[0]["bundle"] == "777"
    assert "symlinked bundle root" in errors[0]["error"]


def test_malformed_bundles_are_reported_not_fatal(tmp_path):
    _synthetic_bundle(tmp_path / "bundles")
    bad = tmp_path / "bundles" / "999" / "x"
    bad.mkdir(parents=True)
    (bad / "metadata.json").write_text("[]")

    cases, errors = load_bundle_cases(tmp_path / "bundles")

    assert [case.run_id for case in cases] == ["12345"]
    assert errors == [
        {"bundle": "999", "error": "ValueError: metadata.json is not a JSON object"}
    ]
