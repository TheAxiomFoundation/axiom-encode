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
    reach_summary,
    scope_and_have,
)
from axiom_encode.program_checklist.units import citing_modules, unit_states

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
    }
    assert {n["name"] for n in summary["hand_written_nodes"]} == ARIZONA_HAND_WRITTEN
    assert summary["inputs_read"] == 165

    card = conformance(reach, facts)
    assert card["rules_by_class"] == {
        "encoder-signed": 71,
        "hand-written": 54,
        "hand-written-composition": 9,
        "program-file": 8,
    }
    assert card["modules_retired_metadata"] == 5

    states = unit_states(
        {c: tuple(v) for c, v in fixture["unit_classes"].items()},
        cites=fixture["unit_cites"],
        in_program=set(fixture["in_program_modules"]),
        reach=reach,
    )
    scope, have = scope_and_have(states)
    assert scope["units"] == 38
    assert scope["by_class"] == {"encode": 37, "excluded": 1}
    assert have["by_state"] == {
        "not-cited": 12,
        "cited": 4,
        "in-program": 18,
        "read-by-output": 3,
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
    )
    assert [(s.citation, s.state) for s in states] == [
        ("us/regulation/a/1", "read-by-output"),
        ("us/regulation/b/1", "in-program"),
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
    assert reach.inputs == {"fact", "gone"}
    assert reach.missing_outputs == ["gone"]


# --- repository facts -------------------------------------------------------


def _git(repo: Path, *args: str) -> None:
    env = {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
        "PATH": os.environ["PATH"],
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


def test_cli_writes_a_v1_scorecard(repo, tmp_path):
    import argparse

    from axiom_encode.program_checklist.cli import (
        build,
        register_program_checklist_parser,
    )

    (repo / "programs/us/p").mkdir(parents=True)
    (repo / "programs/us/p/fy.yaml").write_text("program: us/p\noutputs: [out]\n")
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
            for c in ("us/regulation/1", "us/regulation/3", "us/regulation/9")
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
        ]
    )
    card = build(args)
    assert card["schema"] == "axiom-encode/program-checklist/v1"
    assert card["reach"]["reachable_rules"] == 2
    assert card["reach"]["provision_backed_rules"] == 1
    assert card["have"]["by_state"] == {
        "not-cited": 1,
        "cited": 1,
        "in-program": 0,
        "read-by-output": 1,
    }
    assert [c["status"] for c in card["compiles"]] == ["compiled", "failed"]
    assert card["served"]["status"] == "unknown"
    assert card["rules_of_encoding"]["rules"] > 0


def test_project_reads_a_checklist_as_scope_rung_one():
    from axiom_encode.delivery.scope import LayerScope, ProgramScope, apply_checklist

    card = {
        "schema": "axiom-encode/program-checklist/v1",
        "program": "us-az/snap",
        "rulespec_ref": "0" * 40,
        "scope": {
            "layers": ["us-az"],
            "documents_not_ingested": ["https://example.invalid/page"],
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
    assert scope.layers["us"].units == {"us/regulation/7/273/9"}  # untouched
    assert scope.layers["us-az"].units == {"us-az/manual/a/1", "us-az/manual/a/2"}
    assert scope.layers["us-az"].not_ingested == ["https://example.invalid/page"]

    unknown = apply_checklist(ProgramScope("p", None, "unknown", None), card)
    assert unknown.basis == "checklist"
    with pytest.raises(ValueError, match="schema"):
        apply_checklist(ProgramScope("p", None, "unknown", None), {"schema": "x"})
