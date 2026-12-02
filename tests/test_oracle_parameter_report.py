"""The landing step's parameter comparison report: scope, statuses, findings, mode."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode import oracle_findings as of
from axiom_encode import oracle_parameter_report as opr

VT = "us-vt:policies/dcf/3squaresvt/3100-tables/block-7#homeless_shelter_deduction"
FY24 = "us:policies/usda/snap/fy-2024-cola/deductions#snap_homeless_shelter_deduction"
FY26 = "us:policies/usda/snap/fy-2026-cola/deductions#snap_homeless_shelter_deduction"
CELL = "gov.usda.snap.income.deductions.excess_shelter_expense.homeless.deduction"
PIN = "a" * 40


def seg(
    start,
    end,
    verdict,
    axiom,
    pe,
    axiom_id,
    *,
    projected=False,
    axiom_since=None,
    pe_since=None,
):
    return {
        "from": start,
        "to": end,
        "verdict": verdict,
        "axiom": axiom,
        "axiom_since": axiom_since or start,
        "axiom_id": axiom_id,
        "pe": pe,
        "pe_since": pe_since or start,
        "projected": projected,
        "hint": None,
    }


def result(target, axiom_ids, verdict, segments, conflicts=()):
    return {
        "target": target,
        "program": "snap",
        "axiom_ids": list(axiom_ids),
        "verdict": verdict,
        "conflicts": list(conflicts),
        "segments": segments,
        "projected": {},
        "pe_explicit_until": None,
    }


def homeless_report():
    """FY2024 stale (PolicyEngine's FY2025 value is newer), FY2026 and VT agree."""
    return {
        "ref": "c" * 40,
        "as_of": "2026-09-30",
        "map_release": "us-x",
        "policyengine_source": "offline",
        "rows": 3,
        "targets": 1,
        "unchecked": [],
        "results": [
            result(
                CELL,
                [FY24, FY26, VT],
                "stale-axiom",
                [
                    seg("2023-10-01", "2024-10-01", "match", 179.66, 179.66, FY24),
                    seg(
                        "2024-10-01",
                        "2025-10-01",
                        "stale-axiom",
                        179.66,
                        190.30,
                        FY24,
                        axiom_since="2023-10-01",
                    ),
                    seg("2025-10-01", "2026-08-01", "match", 198.99, 198.99, FY26),
                    seg("2026-08-01", "2026-10-01", "match", 198.99, 198.99, VT),
                    seg(
                        "2026-10-01",
                        None,
                        "stale-axiom",
                        198.99,
                        205.0,
                        VT,
                        projected=True,
                    ),
                ],
            )
        ],
    }


ROWS = [
    {
        "axiom": i,
        "policyengine_parameter": CELL,
        "comparison": "money",
        "program": "snap",
    }
    for i in (FY24, FY26, VT)
]


def provenance(origins=None, pin=PIN, on_main=True):
    return of.FindingsProvenance(pin, on_main, origins or {})


def candidate(pin=PIN, *ids):
    return of.CandidateIdentity(pin, frozenset(ids or {"author@example.org"}))


def build(
    report=None, *, scope=None, findings=(), prov=None, cand=None, base_report=None
):
    report = report or homeless_report()
    return opr.build_report(
        report=report,
        base_report=base_report,
        scope=scope if scope is not None else {FY24, FY26, VT},
        rows=ROWS,
        findings=list(findings),
        provenance=prov or provenance(),
        candidate=cand or candidate(),
        taxonomy_causes=of.KNOWN_CAUSES,
        version="2.162.1",
        context={"scope": "all"},
    )


def test_module_ids_from_changed_paths():
    assert (
        opr.module_id_of("us-vt/policies/x/block-7.yaml") == "us-vt:policies/x/block-7"
    )
    assert opr.module_id_of("us/statutes/26/24/h.yaml") == "us:statutes/26/24/h"
    assert opr.module_id_of("us-vt/policies/x/block-7.test.yaml") is None
    assert opr.module_id_of("oracle-coverage-pending.yaml") is None
    assert opr.module_id_of(".axiom/encoding-manifests/us-de/x.json") is None
    assert opr.module_id_of("tests/test_x.py") is None


def test_changed_modules_reads_base_to_head(tmp_path):
    env = {
        **os.environ,
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.org",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.org",
    }

    def git(*args):
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args],
            check=True,
            capture_output=True,
            text=True,
            env=env,
        ).stdout.strip()

    git("init", "-q")
    (tmp_path / "us").mkdir()
    (tmp_path / "us" / "a.yaml").write_text("rules: []\n")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    base = git("rev-parse", "HEAD")
    (tmp_path / "us-vt" / "p").mkdir(parents=True)
    (tmp_path / "us-vt" / "p" / "b.yaml").write_text("rules: []\n")
    (tmp_path / "us-vt" / "p" / "b.test.yaml").write_text("[]\n")
    (tmp_path / "us" / "a.yaml").write_text("rules: [] # changed\n")
    git("add", "-A")
    git("commit", "-q", "-m", "head")
    assert opr.changed_modules(tmp_path, base, "HEAD") == ["us-vt:p/b", "us:a"]


def test_oracles_rows_are_renamed_like_the_mappings_seed_and_mappings_win(tmp_path):
    path = tmp_path / "us.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "mappings": [
                    {
                        "legal_id": VT,
                        "country": "us",
                        "mapping_type": "parameter_value",
                        "policyengine_parameter": CELL,
                        "program": "snap",
                    },
                    {
                        "legal_id": FY26,
                        "country": "us",
                        "mapping_type": "parameter_value",
                        "policyengine_parameter": "gov.other",
                    },
                    {
                        "legal_id": "us:x#y",
                        "country": "us",
                        "mapping_type": "not_comparable",
                    },
                ]
            }
        )
    )
    rows = opr.oracles_parameter_rows(path)
    assert rows == [
        {"axiom": VT, "policyengine_parameter": CELL, "program": "snap"},
        {"axiom": FY26, "policyengine_parameter": "gov.other"},
    ]
    merged = opr.merge_rows([{"axiom": FY26, "policyengine_parameter": CELL}], rows)
    assert [
        (r["axiom"], r["policyengine_parameter"], r["map_source"]) for r in merged
    ] == [(FY26, CELL, "axiom-mappings"), (VT, CELL, "axiom-oracles")]


def test_a_landing_reads_every_row_of_the_parameters_it_touches():
    other = {"axiom": "us:a#b", "policyengine_parameter": "gov.other"}
    rows, scope = opr.select_rows(
        ROWS + [other], ["us-vt:policies/dcf/3squaresvt/3100-tables/block-7"]
    )
    assert scope == {VT}
    assert {r["axiom"] for r in rows} == {
        FY24,
        FY26,
        VT,
    }  # the whole history of the cell, not only VT
    rows, scope = opr.select_rows(ROWS + [other], None)
    assert len(rows) == 4 and scope == {FY24, FY26, VT, "us:a#b"}


def test_a_landing_sees_only_its_own_differences_on_a_shared_cell():
    targets, outputs = opr.classify(homeless_report(), {VT})
    assert [(t["target"], t["status"], len(t["differences"])) for t in targets] == [
        (CELL, "agree", 0)
    ]
    assert outputs == {VT: {"axiom_id": VT, "status": "agree", "targets": [CELL]}}
    doc = build(scope={VT})
    assert doc["counts"]["outputs"]["agree"] == 1 and doc["counts"]["differences"] == 0


def test_statuses_per_cell_and_output_in_a_full_run():
    targets, outputs = opr.classify(homeless_report(), {FY24, FY26, VT})
    assert targets[0]["status"] == "stale"
    assert {k: v["status"] for k, v in outputs.items()} == {
        FY24: "stale",
        FY26: "agree",
        VT: "agree",
    }


def test_unchecked_rows_are_not_evaluable_with_a_reason_class():
    report = homeless_report()
    report["unchecked"] = [
        {
            "axiom": "us:x#derived",
            "policyengine_parameter": "gov.x",
            "reason": "Axiom: a derived rule, whose value needs the program run (companion cases)",
        },
        {
            "axiom": "us:x#missing",
            "policyengine_parameter": "gov.x",
            "reason": "Axiom: id missing-rule at the pin (unresolved.yaml)",
        },
        {
            "axiom": "us:x#calc",
            "policyengine_parameter": "gov.x",
            "reason": "Mapping: the scale is evaluated at a run-time input",
        },
    ]
    _, outputs = opr.classify(
        report, {FY24, FY26, VT, "us:x#derived", "us:x#missing", "us:x#calc"}
    )
    assert {
        k: (v["status"], v.get("reason_class"))
        for k, v in outputs.items()
        if k.startswith("us:x")
    } == {
        "us:x#derived": ("not-evaluable", "derived-needs-engine"),
        "us:x#missing": ("not-evaluable", "id-not-on-tree"),
        "us:x#calc": ("not-evaluable", "cell-chosen-at-run-time"),
    }


def test_projected_intervals_never_count():
    report = homeless_report()
    report["results"][0]["segments"][1]["projected"] = (
        True  # FY2024's stale interval, now a projection
    )
    targets, _ = opr.classify(report, {FY24, FY26, VT})
    assert targets[0]["status"] == "agree" and targets[0]["differences"] == []


def finding(**over):
    base = {
        "program": "snap",
        "variable": CELL,
        "counterpart": "policyengine",
        "kind": "parameter",
        "cause": "counterpart-differs-from-law",
        "issue": "https://github.com/PolicyEngine/policyengine-us/issues/1",
        "note": "x",
        "evidence": {
            "axiom_ids": [FY24],
            "observed": {
                "axiom": 179.66,
                "counterpart": 190.30,
                "from": "2024-10-01",
                "to": "2025-09-30",
            },
        },
    }
    base.update(over)
    return base


def test_a_difference_with_no_finding_is_reported_unexplained_and_report_mode_exits_zero():
    doc = build()
    assert doc["mode"] == of.MODE_REPORT == of.ORACLE_GATE_MODE
    assert doc["counts"]["differences"] == 1 and doc["counts"]["unexplained"] == 1
    d = doc["differences"][0]
    assert (
        d["axiom_id"],
        d["from"],
        d["axiom"],
        d["policyengine"],
        d["status"],
        d["reason"],
    ) == (FY24, "2024-10-01", 179.66, 190.30, "stale", "no-finding")
    assert doc["gate"]["blocking"] == 0 and len(doc["gate"]["records"]) == 1
    assert opr.exit_status(doc) == 0


def test_a_finding_merged_earlier_by_another_author_explains_it():
    f = finding()
    prov = provenance(
        {
            of.finding_key(f): of.FindingOrigin(
                "b" * 40, frozenset({"reviewer@example.org"})
            )
        }
    )
    doc = build(findings=[f], prov=prov)
    d = doc["differences"][0]
    assert (
        d["explained"] is True and d["finding"]["finding_key"] == of.finding_key(f)[:16]
    )
    assert doc["counts"]["explained"] == 1 and doc["gate"]["records"] == []


def test_the_candidates_own_finding_does_not_explain_it():
    f = finding()
    prov = provenance(
        {
            of.finding_key(f): of.FindingOrigin(
                "b" * 40, frozenset({"author@example.org"})
            )
        }
    )
    d = build(findings=[f], prov=prov)["differences"][0]
    assert (d["explained"], d["reason"]) == (False, "finding-same-author")
    assert (
        d["finding"]["finding_key"] == of.finding_key(f)[:16]
    )  # named, so the reader sees which one


def test_a_finding_only_the_candidates_pin_bump_brings_does_not_explain_it():
    f = finding()
    prov = provenance(
        {
            of.finding_key(f): of.FindingOrigin(
                "b" * 40, frozenset({"reviewer@example.org"})
            )
        }
    )
    d = build(findings=[f], prov=prov, cand=candidate(None))["differences"][0]
    assert d["reason"] == "finding-not-merged-before-candidate"


def test_an_unclassified_finding_explains_nothing():
    f = finding(cause="unclassified")
    prov = provenance(
        {
            of.finding_key(f): of.FindingOrigin(
                "b" * 40, frozenset({"reviewer@example.org"})
            )
        }
    )
    assert (
        build(findings=[f], prov=prov)["differences"][0]["reason"]
        == "cause-unclassified"
    )


def test_refuse_mode_blocks_and_exits_one(monkeypatch):
    monkeypatch.setattr(of, "ORACLE_GATE_MODE", of.MODE_REFUSE)
    doc = build()
    assert (
        doc["mode"] == of.MODE_REFUSE
        and doc["gate"]["blocking"] == 1
        and opr.exit_status(doc) == 1
    )


def test_the_mode_is_a_code_constant_not_an_environment_switch():
    source = Path(opr.__file__).read_text()
    assert "os.environ" not in source and "getenv" not in source
    assert "ORACLE_GATE_MODE" not in source.replace(
        "``oracle_findings.ORACLE_GATE_MODE``", ""
    )


def test_base_values_feed_the_licence_rule():
    f = finding(
        cause="axiom-encoding-wrong",
        issue="https://github.com/TheAxiomFoundation/rulespec-us/issues/9",
    )
    prov = provenance(
        {
            of.finding_key(f): of.FindingOrigin(
                "b" * 40, frozenset({"reviewer@example.org"})
            )
        }
    )
    same = build(findings=[f], prov=prov, base_report=homeless_report())["differences"][
        0
    ]
    assert (
        same["explained"] is True
    )  # main serves the same wrong value: tracked, not introduced
    new = build(findings=[f], prov=prov, base_report={"results": []})["differences"][0]
    assert (new["explained"], new["reason"]) == (False, "known-wrong-not-licence")


def test_summary_lists_counts_values_and_what_is_not_covered():
    text = opr.summary_markdown(build())
    assert "report mode: refuses nothing" in text
    assert "| outputs | 2 | 0 | 1 | 0 |" in text
    assert (
        f"`{FY24}` | 2024-10-01 | 179.66 (since 2023-10-01) | 190.3 (since 2024-10-01) | stale: no-finding"
        in text
    )
    assert "Derived outputs" in text and "household comparisons" in text


def test_the_findings_path_is_where_axiom_mappings_keeps_it():
    assert of.FINDINGS_PATH == "axiom_mappings/data/us/findings.yaml"


@pytest.mark.parametrize("path", ["us-vtx/a.yaml", "usa/a.yaml", "us-v/a.yaml"])
def test_only_us_jurisdiction_directories_are_modules(path):
    assert opr.module_id_of(path) is None


def test_an_output_whose_intervals_are_all_projected_is_not_evaluable():
    """A new year on an uprated cell: never shown as agree, never given another output's status."""
    report = homeless_report()
    report["results"][0]["segments"][3]["projected"] = (
        True  # VT's only current interval
    )
    targets, outputs = opr.classify(report, {VT})
    assert targets[0]["status"] == "not-evaluable" and targets[0]["differences"] == []
    assert outputs[VT]["status"] == "not-evaluable"
    assert outputs[VT]["reason_class"] == "projected-or-uprated"


def test_a_shadowed_output_carries_the_cells_differences():
    """Same dates as another output: verify attributes the interval to that one; the landing still sees it."""
    report = homeless_report()
    report["results"][0]["axiom_ids"].append("us-xx:shadow#homeless")
    targets, outputs = opr.classify(report, {"us-xx:shadow#homeless"})
    assert outputs["us-xx:shadow#homeless"]["status"] == "stale"
    assert [s["axiom_id"] for s in targets[0]["differences"]] == [
        "us-xx:shadow#homeless"
    ]
    report["results"][0]["conflicts"] = ["2023-10-01: a vs b"]
    _, outputs = opr.classify(report, {"us-xx:shadow#homeless"})
    assert outputs["us-xx:shadow#homeless"]["status"] == "not-evaluable"
