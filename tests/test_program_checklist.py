"""Tests of the read-only program checklist (axiom_encode.program_checklist)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest

from axiom_encode.program_checklist.reach import walk
from axiom_encode.program_checklist.rulespec import (
    ModuleFacts,
    RepoAtRef,
    module_facts,
)
from axiom_encode.program_checklist.scorecard import (
    conformance,
    provision_modules,
    reach_summary,
    scope_and_have,
)
from axiom_encode.program_checklist.units import (
    citing_modules,
    program_modules,
    unit_states,
)

FIXTURE = Path(__file__).parent / "fixtures/program_checklist/us-az-snap-53f9576c9.json"

# The 17 hand-written nodes of Arizona SNAP, as listed by hand on 2026-12-18.
ARIZONA_HAND_WRITTEN = {
    "snap_eligible",
    "snap_total_allowable_shelter_expenses",
    "snap_residency_eligible",
    "gross_income",
    "household_entitled_to_excess_medical_deduction",
    "snap_benefit",
    "snap_initial_month_issued_allotment",
    "snap_member_eligible",
    "az_ordinary_resource_and_income_eligible",
    "az_income_and_resource_eligible",
    "na_budgetary_unit_is_eligible",
    "current_federal_poverty_level_amount",
    "az_applied_utility_allowance",
    "shelter_costs",
    "snap_total_medical_expenses",
    "budgetary_unit_includes_elderly_or_disabled_participant_with_medical_expenses",
    "snap_household_member_eligible",
}


def _facts(**overrides) -> ModuleFacts:
    values = dict(
        path="us/x.yaml",
        exists=True,
        kind=None,
        retired_metadata=False,
        encoder_manifest="none",
        encoder_version=None,
        waived=False,
        test_cases=0,
    )
    values.update(overrides)
    return ModuleFacts(**values)


# --- the Arizona scorecard --------------------------------------------------


def test_arizona_scorecard_matches_the_hand_count():
    fixture = json.loads(FIXTURE.read_text())
    facts = {f["path"]: ModuleFacts(**f) for f in fixture["module_facts"]}
    reach = walk(fixture["artifact"], fixture["outputs"])
    summary = reach_summary(reach, facts)
    assert (summary["reachable_derived"], summary["reachable_parameters"]) == (99, 43)
    assert summary["reachable_rules"] == 142
    assert summary["provision_backed_rules"] == 125
    assert summary["by_source"] == {
        "provision-module": 125,
        "composition": 9,
        "program-file": 8,
        "missing": 0,
    }
    assert {n["name"] for n in summary["hand_written_nodes"]} == ARIZONA_HAND_WRITTEN
    assert summary["inputs_read"] == 165

    card = conformance(reach, facts)
    assert card["rules_by_class"] == {
        "encoder-signed": 99,
        "hand-written": 26,
        "hand-written-composition": 9,
        "program-file": 8,
    }
    assert card["modules_retired_metadata"] == 5
    assert card["signed_rules_by_manifest"] == {
        "axiom-encode/applied-rulespec/v1 hmac-sha256": 97,
        "axiom-encode/applied-rulespec/v5 ed25519-domain-v1": 2,
    }

    states = unit_states(
        {c: tuple(v) for c, v in fixture["unit_classes"].items()},
        cites=fixture["unit_cites"],
        in_program=program_modules(fixture["artifact"]),
        reach=reach,
        provision_read=provision_modules(reach, facts),
        attempts=fixture["unit_attempts"],
    )
    scope, have = scope_and_have(states)
    assert len(fixture["scope_documents"]) == 11
    assert scope["units"] == 100
    assert scope["by_class"] == {"encode": 99, "excluded": 1}
    assert have["by_state"] == {
        "never-tried": 17,
        "tried-not-passed": 10,
        # three units whose latest attempt is a deferred module: never a pass
        "decided-no-rule": 3,
        "passed-no-review": 0,
        "passed-reviewer-no": 4,
        "passed-reviewer-yes": 2,
        "landed-no-rule": 0,
        "landed-not-in-program": 4,
        "landed-in-program-not-read": 52,
        "read-via-hand-written": 1,
        "read-by-output": 6,
    }


# --- known-bad cases --------------------------------------------------------


def _artifact(derived: list[tuple[str, str | None, list[str]]], parameters=()):
    return {
        "program": {
            "derived": [
                {
                    "id": legal_id,
                    "name": name,
                    "expr": {
                        "kind": "add",
                        "items": [{"kind": "derived", "name": r} for r in reads],
                    },
                }
                for name, legal_id, reads in derived
            ],
            "parameters": [{"id": i, "name": n} for n, i in parameters],
        }
    }


def test_a_hand_written_legal_node_is_reachable_but_never_provision_backed():
    artifact = _artifact(
        [
            ("benefit", "us:policies/x/composition#benefit", ["eligible", "amount"]),
            ("eligible", None, ["member_ok"]),  # program-file transformation
            ("member_ok", "us:regulations/7-cfr/273/4#member_ok", []),
            ("amount", "us:regulations/7-cfr/273/10#amount", []),
        ]
    )
    facts = {
        "us/policies/x/composition.yaml": _facts(
            path="us/policies/x/composition.yaml",
            kind="composition",
            encoder_manifest="bound",  # a manifest does not make it provision-backed
        ),
        "us/regulations/7-cfr/273/4.yaml": _facts(
            path="us/regulations/7-cfr/273/4.yaml"
        ),
        "us/regulations/7-cfr/273/10.yaml": _facts(
            path="us/regulations/7-cfr/273/10.yaml"
        ),
    }
    summary = reach_summary(walk(artifact, ["benefit"]), facts)
    assert summary["reachable_rules"] == 4
    assert summary["provision_backed_rules"] == 2
    assert {n["name"] for n in summary["hand_written_nodes"]} == {"benefit", "eligible"}


def test_a_landed_module_read_by_no_output_is_not_reachable():
    artifact = _artifact(
        [
            ("benefit", "us:regulations/a#benefit", []),
            ("unused", "us:regulations/b#unused", []),  # compiled, read by nothing
        ]
    )
    reach = walk(artifact, ["benefit"])
    assert set(reach.derived) == {"benefit"}
    states = unit_states(
        {"us/regulation/a/1": ("encode", None), "us/regulation/b/1": ("encode", None)},
        cites={
            "us/regulation/a/1": ["us/regulations/a.yaml"],
            "us/regulation/b/1": ["us/regulations/b.yaml"],
        },
        in_program={"us/regulations/a.yaml", "us/regulations/b.yaml"},
        reach=reach,
        provision_read={"us/regulations/a.yaml"},
    )
    assert [(s.citation, s.state) for s in states] == [
        ("us/regulation/a/1", "read-by-output"),
        ("us/regulation/b/1", "landed-in-program-not-read"),
    ]


def test_rules_read_only_in_an_older_version_still_count_and_missing_outputs_are_named():
    artifact = {
        "program": {
            "derived": [
                {
                    "id": "us:a#out",
                    "name": "out",
                    "expr": {"kind": "input", "name": "fact"},
                    "versions": [
                        {"expr": {"kind": "parameter_lookup", "parameter": "old_limit"}}
                    ],
                }
            ],
            "parameters": [{"id": "us:a#old_limit", "name": "old_limit"}],
        }
    }
    reach = walk(artifact, ["out", "gone"])
    assert set(reach.parameters) == {"old_limit"}
    assert reach.inputs == {"fact"}  # a missing output is not an input
    assert reach.missing_outputs == ["gone"]


# --- repository facts -------------------------------------------------------


def _git(repo: Path, *args: str) -> None:
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "PATH": os.environ.get("PATH", ""),
    }
    subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, env=env
    )


MODULE = "module:\n  source_verification:\n    corpus_citation_path: {cite}\nrules:\n  - name: r\n"


@pytest.fixture
def repo(tmp_path) -> Path:
    root = tmp_path / "rs"
    (root / "us" / "regulations").mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    signed = root / "us/regulations/signed.yaml"
    signed.write_text(MODULE.format(cite="us/regulation/1"))
    edited = root / "us/regulations/edited.yaml"
    edited.write_text(MODULE.format(cite="us/regulation/2"))
    (root / "us/regulations/hand.yaml").write_text(
        "module:\n  source_verification:\n    corpus_citation_paths: [us/regulation/3]\nrules:\n  - name: r\n"
    )
    (root / "us/regulations/empty.yaml").write_text(
        "module:\n  source_verification:\n    corpus_citation_path: us/regulation/4\nrules: []\n"
    )
    (root / "us/regulations/hand.test.yaml").write_text("- name: a\n- name: b\n")
    (root / "known-validation-gaps.yaml").write_text(
        'validate_failures:\n  "us/regulations/hand.yaml":\n    active: {}\n'
    )
    manifests = root / ".axiom/encoding-manifests/us/regulations"
    manifests.mkdir(parents=True)
    for name, text in (("signed", signed.read_text()), ("edited", "an older text\n")):
        manifests.joinpath(f"{name}.json").write_text(
            json.dumps(
                {
                    "schema_version": "axiom-encode/applied-rulespec/v5",
                    "axiom_encode_version": "0.2.1",
                    "applied_files": [
                        {
                            "path": f"us/regulations/{name}.yaml",
                            "sha256": hashlib.sha256(text.encode()).hexdigest(),
                        }
                    ],
                }
            )
        )
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "init")
    return root


def test_module_facts_tell_signed_edited_and_hand_written_apart(repo):
    at = RepoAtRef(repo, "main")
    facts = module_facts(
        at,
        [
            "us/regulations/signed.yaml",
            "us/regulations/edited.yaml",
            "us/regulations/hand.yaml",
            "us/regulations/missing.yaml",
        ],
    )
    assert facts["us/regulations/signed.yaml"].conformance == "encoder-signed"
    assert facts["us/regulations/signed.yaml"].encoder_version == "0.2.1"
    assert facts["us/regulations/edited.yaml"].conformance == "edited-after-signing"
    hand = facts["us/regulations/hand.yaml"]
    assert (hand.conformance, hand.retired_metadata, hand.waived, hand.test_cases) == (
        "hand-written",
        True,
        True,
        2,
    )
    assert facts["us/regulations/missing.yaml"].conformance == "missing"


def test_an_empty_module_does_not_cite_its_unit(repo):
    cites = citing_modules(RepoAtRef(repo, "main"), ["us"])
    assert "us/regulation/4" not in cites
    assert cites["us/regulation/1"] == ("us/regulations/signed.yaml",)
    assert cites["us/regulation/3"] == ("us/regulations/hand.yaml",)


def test_a_module_with_no_rules_never_lands_its_unit(repo):
    from axiom_encode.program_checklist.units import split_citing_modules

    (repo / "us/regulations/deferred.yaml").write_text(
        "module:\n  source_verification:\n    corpus_citation_path: us/regulation/5\n"
        "  deferred_outputs:\n    - name: d\n      reason: waits\nrules: []\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "deferred")
    cites, no_rule = split_citing_modules(RepoAtRef(repo, "main"), ["us"])
    assert "us/regulation/5" not in cites
    assert no_rule == {"us/regulation/5": ("us/regulations/deferred.yaml",)}
    assert cites["us/regulation/1"] == ("us/regulations/signed.yaml",)
    artifact = _artifact([("benefit", None, [])])
    reach = walk(artifact, ["benefit"])
    clean = {"outcome": "clean_candidate", "review": "yes", "ended_utc": "2026-12-01"}
    deferred = {
        "outcome": "deferred_module",
        "review": "yes",
        "ended_utc": "2026-12-02",
    }

    def state_of(attempts, unit_class="encode"):
        (state,) = unit_states(
            {"us/regulation/5": (unit_class, None)},
            cites=cites,
            in_program=set(),
            reach=reach,
            provision_read=set(),
            attempts=attempts,
            no_rule_cites=no_rule,
        )
        return state

    for attempts in (None, {}, {"us/regulation/5": [clean, deferred]}):
        state = state_of(attempts)
        assert (state.state, state.modules) == (
            "landed-no-rule",
            ("us/regulations/deferred.yaml",),
        )
    # a newer reviewed candidate is progress the no-rule module does not hide
    newer = {**clean, "ended_utc": "2026-12-03"}
    assert state_of({"us/regulation/5": [deferred, newer]}).state == (
        "passed-reviewer-yes"
    )
    excluded = state_of(None, "excluded")
    assert excluded.modules == ("us/regulations/deferred.yaml",)


def test_cli_writes_a_v1_scorecard(repo, tmp_path):
    import argparse

    from axiom_encode.program_checklist.cli import (
        build,
        register_program_checklist_parser,
    )

    (repo / "programs/us/p").mkdir(parents=True)
    (repo / "programs/us/p/fy.yaml").write_text("program: us/p\noutputs: [out]\n")
    (repo / "us/regulations/deferred.yaml").write_text(
        "module:\n  source_verification:\n    corpus_citation_path: us/regulation/5\n"
        "  deferred_outputs:\n    - name: d\n      reason: waits\nrules: []\n"
    )
    _git(repo, "add", ".")
    _git(repo, "commit", "-qm", "program")
    artifact = tmp_path / "a.json"
    artifact.write_text(
        json.dumps(
            _artifact(
                [("out", "us:regulations/signed#out", ["side"]), ("side", None, [])]
            )
        )
    )
    provisions = tmp_path / "rows.jsonl"
    provisions.write_text(
        "\n".join(
            json.dumps({"citation_path": c, "heading": None, "body": "Pay 5 dollars."})
            for c in (
                "us/regulation/1",
                "us/regulation/3",
                "us/regulation/5",
                "us/regulation/9",
            )
        )
        + "\n"
    )
    parser = argparse.ArgumentParser()
    register_program_checklist_parser(parser.add_subparsers(dest="command"))
    args = parser.parse_args(
        [
            "program-checklist",
            "--rulespec",
            str(repo),
            "--ref",
            "main",
            "--program",
            "programs/us/p/fy.yaml",
            "--artifact",
            f"engine-a={artifact}",
            "--compile-failure",
            "engine-b=did not load",
            "--corpus-provisions",
            str(provisions),
            "--scope-document",
            "us/regulation",
            "--scope-document",
            "us/statute/none",
            "--scope-from",
            "bundle",
        ]
    )
    card = build(args)
    assert card["schema"] == "axiom-encode/program-checklist/v1"
    assert card["reach"]["reachable_rules"] == 2
    assert card["reach"]["provision_backed_rules"] == 1
    assert card["have"]["by_state"] == {
        "not-landed": 1,
        # a deferred-only module on the ref: never landed progress
        "landed-no-rule": 1,
        "landed-not-in-program": 1,
        "landed-in-program-not-read": 0,
        "read-via-hand-written": 0,
        "read-by-output": 1,
    }
    assert [c["status"] for c in card["compiles"]] == ["compiled", "failed"]
    assert card["served"]["status"] == "unknown"
    assert card["rules_of_encoding"]["rules"] > 0
    assert card["scope"]["documents_without_text"] == ["us/statute/none"]
    # bundle screener keys without a corpus path stay in their own list
    assert card["scope"]["documents_not_ingested"] == []


def test_project_reads_a_checklist_as_scope_rung_one():
    from axiom_encode.delivery.scope import LayerScope, ProgramScope, apply_checklist

    card = {
        "schema": "axiom-encode/program-checklist/v1",
        "program": "us-az/snap",
        "rulespec_ref": "0" * 40,
        "scope": {
            "layers": ["us-az"],
            "documents_not_ingested": ["https://example.invalid/page"],
            "documents_without_text": ["us-az/manual/b", "us/regulation/7/273/99"],
            "unit_list": [
                {"citation": "us-az/manual/a/1", "class": "encode"},
                {"citation": "us-az/manual/a/2", "class": "needs_decision"},
                {"citation": "us-az/manual/a/3", "class": "excluded"},
            ],
        },
    }
    scope = ProgramScope("snap", "snap", "bundle-tier1", "snap@abc")
    scope.layers["us"] = LayerScope("us", {"us/regulation/7/273/9"})
    scope.layers["us-az"] = LayerScope("us-az", {"us-az/manual/old"})
    apply_checklist(scope, card)
    assert scope.basis == "checklist+bundle-tier1"
    assert scope.layers["us-az"].units == {"us-az/manual/a/1", "us-az/manual/a/2"}
    assert scope.layers["us-az"].not_ingested == [
        "https://example.invalid/page",
        "us-az/manual/b",
    ]
    assert scope.layers["us"].units == {"us/regulation/7/273/9"}  # untouched
    # a federal document without text goes to the federal layer
    assert scope.layers["us"].not_ingested == ["us/regulation/7/273/99"]

    unknown = apply_checklist(ProgramScope("snap", None, "unknown", None), card)
    assert unknown.basis == "checklist"
    with pytest.raises(ValueError, match="schema"):
        apply_checklist(ProgramScope("snap", None, "unknown", None), {"schema": "x"})
    with pytest.raises(ValueError, match="not scope for 'tanf'"):
        apply_checklist(ProgramScope("tanf", None, "unknown", None), card)


def test_historical_manifest_layouts_count_as_encoder_signed(tmp_path):
    root = tmp_path / "rs"
    for head in ("us", "us-az"):
        (root / head / "policies").mkdir(parents=True)
    _git(root, "init", "-q", "-b", "main")
    az = root / "us-az/policies/a.yaml"
    az.write_text(MODULE.format(cite="us-az/manual/a"))
    us = root / "us/policies/b.yaml"
    us.write_text(MODULE.format(cite="us/guidance/b"))

    def manifest(where: Path, relative: str, text: str) -> None:
        where.parent.mkdir(parents=True, exist_ok=True)
        where.write_text(
            json.dumps(
                {
                    "schema_version": "axiom-encode/applied-rulespec/v1",
                    "signature": {"algorithm": "hmac-sha256"},
                    "applied_files": [
                        {
                            "path": relative,
                            "sha256": hashlib.sha256(text.encode()).hexdigest(),
                        }
                    ],
                }
            )
        )

    # head-local layout, path relative to the head
    manifest(
        root / "us-az/.axiom/encoding-manifests/policies/a.json",
        "policies/a.yaml",
        az.read_text(),
    )
    # root layout without the head, path relative to the head
    manifest(
        root / ".axiom/encoding-manifests/policies/b.json",
        "policies/b.yaml",
        us.read_text(),
    )
    _git(root, "add", ".")
    _git(root, "commit", "-qm", "init")
    facts = module_facts(
        RepoAtRef(root, "main"), ["us-az/policies/a.yaml", "us/policies/b.yaml"]
    )
    assert facts["us-az/policies/a.yaml"].conformance == "encoder-signed"
    assert facts["us-az/policies/a.yaml"].manifest_layout == "head-historical"
    assert facts["us/policies/b.yaml"].conformance == "encoder-signed"
    assert facts["us/policies/b.yaml"].manifest_layout == "root-historical"
    assert facts["us/policies/b.yaml"].signature_algorithm == "hmac-sha256"


def test_a_unit_read_only_through_a_composition_is_not_read_by_output():
    artifact = _artifact([("benefit", "us:policies/comp#benefit", [])])
    facts = {
        "us/policies/comp.yaml": _facts(
            path="us/policies/comp.yaml", kind="composition"
        )
    }
    reach = walk(artifact, ["benefit"])
    states = unit_states(
        {"us/guidance/page-1": ("encode", None)},
        cites={"us/guidance/page-1": ["us/policies/comp.yaml"]},
        in_program={"us/policies/comp.yaml"},
        reach=reach,
        provision_read=provision_modules(reach, facts),
    )
    assert states[0].state == "read-via-hand-written"


def test_a_rule_from_a_module_missing_at_the_ref_is_never_provision_backed():
    artifact = _artifact([("benefit", "us:regulations/gone#benefit", [])])
    summary = reach_summary(walk(artifact, ["benefit"]), {})
    assert summary["provision_backed_rules"] == 0
    assert summary["by_source"]["missing"] == 1
    # nor is it a hand-written node: it is counted apart
    assert summary["hand_written_nodes"] == []
    assert [n["name"] for n in summary["missing_module_nodes"]] == ["benefit"]


def test_attempt_states_for_units_that_did_not_land():
    from axiom_encode.program_checklist.units import latest_attempt_state

    assert latest_attempt_state([]) == "never-tried"
    old_pass = {
        "outcome": "clean_candidate",
        "review": "yes",
        "ended_utc": "2026-12-01",
    }
    new_refusal = {"outcome": "refused", "review": "absent", "ended_utc": "2026-12-10"}
    assert latest_attempt_state([old_pass, new_refusal]) == "tried-not-passed"
    assert latest_attempt_state([{**new_refusal, "outcome": "timeout"}]) == (
        "tried-not-passed"
    )
    assert latest_attempt_state(
        [new_refusal, {**old_pass, "ended_utc": "2026-12-11"}]
    ) == ("passed-reviewer-yes")
    assert latest_attempt_state([{**old_pass, "review": "no"}]) == "passed-reviewer-no"
    assert latest_attempt_state([{**old_pass, "review": "absent"}]) == (
        "passed-no-review"
    )
    # on a tie or with no times, the later record wins
    assert latest_attempt_state(
        [{"outcome": "refused"}, {**old_pass, "ended_utc": None}]
    ) == ("passed-reviewer-yes")


@pytest.mark.parametrize("outcome", ["deferred_module", "non_computational"])
def test_a_module_with_no_rules_is_never_a_pass(outcome):
    from axiom_encode.program_checklist.scorecard import validation
    from axiom_encode.program_checklist.units import latest_attempt_state

    no_rule = {"outcome": outcome, "review": "yes", "ended_utc": "2026-12-02"}
    clean = {"outcome": "clean_candidate", "review": "yes", "ended_utc": "2026-12-01"}
    assert latest_attempt_state([no_rule]) == "decided-no-rule"
    assert latest_attempt_state([clean, no_rule]) == "decided-no-rule"
    assert latest_attempt_state([no_rule, {**clean, "ended_utc": "2026-12-03"}]) == (
        "passed-reviewer-yes"
    )
    artifact = _artifact([("benefit", None, [])])
    reach = walk(artifact, ["benefit"])
    reviews = validation(reach, {}, set(), {}, {"u": [clean, no_rule]})[
        "reviewer_results"
    ]
    assert reviews == {
        "attempts": 2,
        "passed": 1,
        "no_rule": 1,
        "reviewer_yes": 1,
        "reviewer_no": 0,
        "reviewer_absent": 0,
    }


def test_note_records_are_not_attempts():
    from axiom_encode.program_checklist.scorecard import validation
    from axiom_encode.program_checklist.units import latest_attempt_state

    clean_no = {"outcome": "clean_candidate", "review": "no", "ended_utc": "2026-12-01"}
    note = {
        "outcome": "review_retry_not_run",
        "review": "absent",
        "ended_utc": "2026-12-02",
    }
    cited = {"outcome": "already_cited_on_main", "ended_utc": "2026-12-03"}
    assert latest_attempt_state([clean_no, note]) == "passed-reviewer-no"
    assert latest_attempt_state([cited]) == "never-tried"
    artifact = _artifact([("benefit", None, [])])
    reach = walk(artifact, ["benefit"])
    reviews = validation(reach, {}, set(), {}, {"u": [clean_no, note, cited]})[
        "reviewer_results"
    ]
    assert reviews == {
        "attempts": 1,
        "passed": 1,
        "no_rule": 0,
        "reviewer_yes": 0,
        "reviewer_no": 1,
        "reviewer_absent": 0,
    }


def test_documents_follow_the_source_document_of_each_row():
    from axiom_encode.program_checklist.units import Release, program_scoped_documents

    # mostly one-row documents: the shape guess would return the whole manual
    release = Release(
        [
            ("us-az/manual/m", "toc"),
            ("us-az/manual/m/doc-a", "a"),
            ("us-az/manual/m/doc-a/block-1", "a"),
            ("us-az/manual/m/doc-a/block-2", "a"),
            ("us-az/manual/m/doc-b", "b"),
            ("us-az/manual/m/doc-c", "c"),
            ("us-az/manual/m/doc-d", "d"),
        ]
    )
    spec = {
        "scope": {"state": ["policies/a", "policies/b"], "federal": ["regulations/x"]}
    }
    cites = {
        "us-az/policies/a.yaml": ["us-az/manual/m/doc-a/block-2"],
        "us-az/policies/b.yaml": ["us-az/manual/m/doc-b"],
        "us/regulations/x.yaml": ["us/regulation/7/273/9"],
    }
    assert program_scoped_documents(spec, "us-az", ["us-az"], cites, release) == [
        "us-az/manual/m/doc-a",
        "us-az/manual/m/doc-b",
    ]
    assert release.basis == {"source-document"}
    # nested sections of one document stay in that document
    nested = Release(
        [
            ("us/regulation/7", "title"),
            ("us/regulation/7/273", "part-273"),
            ("us/regulation/7/273/9", "part-273"),
            ("us/regulation/7/273/9/c", "part-273"),
            ("us/regulation/7/273/9/c/1", "part-273"),
        ]
    )
    assert nested.document_of("us/regulation/7/273/9/c/1") == "us/regulation/7/273"


def test_without_a_recorded_source_the_shape_guess_is_used_and_named():
    from axiom_encode.program_checklist.units import Release

    release = Release(
        [
            ("us-az/manual/m", None),
            ("us-az/manual/m/doc-a", None),
            ("us-az/manual/m/doc-a/block-1", None),
            ("us-az/manual/m/doc-c", None),
            ("us-az/manual/m/doc-c/block-1", None),
        ]
    )
    assert release.document_of("us-az/manual/m/doc-a/block-1") == "us-az/manual/m/doc-a"
    assert release.basis == {"shape"}


def test_node_decisions_are_counted_never_made():
    from axiom_encode.program_checklist.scorecard import node_decisions

    summary = {"hand_written_nodes": [{"name": "a"}, {"name": "b"}, {"name": "c"}]}
    assert node_decisions(summary, {"x"}, None) == {
        "status": "no decisions file",
        "unclassified_nodes": 3,
        "unclassified_node_names": ["a", "b", "c"],
    }
    decided = node_decisions(
        summary,
        {"x", "y"},
        {
            "schema": "axiom-encode/program-node-decisions/v1",
            "nodes": {"a": "wiring", "b": "legal-with-text"},
            "inputs": {"x": "law-computes", "z": "true-input"},
        },
    )
    assert decided["nodes_by_class"] == {
        "wiring": 1,
        "legal-with-text": 1,
        "legal-without-text": 0,
    }
    assert decided["unclassified_nodes"] == 1
    assert decided["unclassified_node_names"] == ["c"]
    assert decided["inputs_by_class"] == {"law-computes": 1, "true-input": 0}
    assert decided["decided_inputs_not_read"] == ["z"]
    schema = "axiom-encode/program-node-decisions/v1"
    with pytest.raises(ValueError, match="unknown node class"):
        node_decisions(summary, set(), {"schema": schema, "nodes": {"a": "true-input"}})
    with pytest.raises(ValueError, match="unknown input class"):
        node_decisions(summary, set(), {"schema": schema, "inputs": {"x": "wiring"}})


def test_document_walk_stops_at_a_row_of_another_source():
    from axiom_encode.program_checklist.units import Release

    release = Release(
        [
            ("us/x", "vol"),
            ("us/x/part", "other"),
            ("us/x/part/sec", "vol"),
            ("us/x/part/sec/a", "vol"),
        ]
    )
    assert release.document_of("us/x/part/sec/a") == "us/x/part/sec"


def test_scope_flag_conflicts_fail(tmp_path):
    import argparse

    from axiom_encode.program_checklist.cli import (
        _check_scope_flags,
        register_program_checklist_parser,
    )

    parser = argparse.ArgumentParser()
    register_program_checklist_parser(parser.add_subparsers(dest="command"))
    base = ["program-checklist", "--rulespec", str(tmp_path), "--program", "p.yaml"]
    base += ["--artifact", "a=x.json", "--corpus-provisions", str(tmp_path)]
    for extra, message in (
        (["--scope-document", "us/r"], "replaces all scope sources"),
        (["--scope-document", "us/r", "--scope-from", "program"], "replaces all"),
        (["--scope-from", "bundle"], "needs --bundle"),
    ):
        args = parser.parse_args(base + extra)
        with pytest.raises(SystemExit, match=message):
            _check_scope_flags(args)
