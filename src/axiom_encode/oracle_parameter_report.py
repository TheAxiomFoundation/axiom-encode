"""Parameter-level PolicyEngine comparison for a rules-repository landing (report mode).

    python -m axiom_encode.oracle_parameter_report \\
        --rules-repo <rulespec-us> [--base SHA --head SHA | --all] \\
        --mappings-repo <axiom-mappings clone> \\
        --policyengine-parameters <policyengine-us>/policyengine_us/parameters \\
        --policyengine-version 2.162.1 --out report.json [--summary summary.md]

What it compares: every RuleSpec ``kind: parameter`` output that a ``parameter_value`` mapping ties to a
PolicyEngine-US parameter cell, over its whole dated history. It adds no comparator: the comparison is
axiom-mappings ``verify parameters`` (``axiom_mappings.verify.parameters.verify``), with PolicyEngine's
side read from the parameter YAML of the pinned commit (``axiom_mappings.verify.offline``), so it needs
no PolicyEngine install, no model and no secret.

Which mapping rows: the axiom-mappings rows at its pinned commit, plus every ``parameter_value`` row of
the axiom-oracles bridge map (the map ``oracle-coverage`` reads, which a landing must already satisfy)
whose output axiom-mappings does not map yet. axiom-mappings wins where both map an output.

Which outputs: with ``--base``/``--head``, the outputs of the RuleSpec modules the landing changes; every
other row mapped to the same PolicyEngine parameter is read too, so a cell's Axiom history is complete
(one module per fiscal year is common). With ``--all``, every mapped output.

Statuses, per PolicyEngine cell (a "target") and per output:

    agree           every current interval has the same value on both sides
    differ          a current interval has different values that took effect on the same date
    stale           a current interval differs and one side's value is newer (verify's stale-axiom/-pe)
    not-evaluable   no current interval can be compared: a derived output (needs the rules engine), a
                    formula that is not arithmetic on literals, a cell chosen by a run-time input, a
                    missing PolicyEngine path, or a gap where one side has no value

"Current" is verify's rule: not a projection (dated after ``verify_as_of`` of the pinned axiom-mappings,
or, offline, after the last explicit value of a cell PolicyEngine uprates at run time), and not history
before a side began.

Explained: each current ``differ``/``stale`` interval becomes one ``ObservedDifference`` and goes through
``oracle_findings.disposition`` unchanged: a finding explains it only if it matches the output and cell,
is classified with evidence and bounds, and was merged into axiom-mappings before the candidate by a
different author (owner decision B1). The findings are read at the axiom-mappings commit that the rules
repository pins at the candidate's base (``.axiom/oracle-findings.toml``). In an ``--all`` run there is
no candidate: provenance is checked against an author who wrote no finding.

Mode: ``oracle_findings.ORACLE_GATE_MODE``, a typed constant shipped as ``report``. In report mode the
exit status is 0 whatever the comparison finds; only an invalid invocation or a broken input exits
non-zero. ``refuse`` exits 1 when a difference is unexplained.

Not covered: derived outputs (their value needs the rules engine and a household), and variable-level
household comparisons (companion tests run in PolicyEngine). Both are listed as not-evaluable, never
guessed.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, Final

import yaml

from axiom_encode import oracle_findings as of

SCHEMA: Final = "axiom-encode/oracle-parameter-report/v1"
COUNTERPART: Final = "policyengine-us"
STATUSES: Final = ("differ", "stale", "not-evaluable", "agree")
VERDICT_STATUS: Final = {
    "match": "agree",
    "disagree": "differ",
    "stale-axiom": "stale",
    "stale-pe": "stale",
    "uncovered-axiom": "not-evaluable",
    "uncovered-pe": "not-evaluable",
    "no-overlap": "not-evaluable",
}
#: The identity a run with no candidate (``--all``) checks provenance with: no finding has it as author.
NO_CANDIDATE_IDENTITY: Final = "no-candidate@oracle-parameter-report.invalid"
MAX_SUMMARY_ROWS: Final = 60
NOT_COVERED: Final = (
    "Derived outputs: their value needs the rules engine and a household; they are listed as not-evaluable.",
    "Variable-level household comparisons (companion tests run in PolicyEngine): not run by this step.",
    "Values PolicyEngine uprates at run time after a cell's last explicit value: read offline as projections.",
    "Finding evidence links are checked for form and repository only; issue states are not fetched.",
)


# --------------------------------------------------------------------------
# Inputs
# --------------------------------------------------------------------------


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args], check=True, capture_output=True, text=True
    ).stdout


def module_id_of(path: str) -> str | None:
    """``us-vt/policies/x/block-7.yaml`` -> ``us-vt:policies/x/block-7``; None for a non-module file."""

    head, _, rest = path.partition("/")
    if not rest or not path.endswith(".yaml") or path.endswith(".test.yaml"):
        return None
    if head != "us" and not (head.startswith("us-") and len(head) == 5):
        return None
    return f"{head}:{rest.removesuffix('.yaml')}"


def changed_modules(rules_repo: Path, base: str, head: str) -> list[str]:
    """RuleSpec modules a landing adds, changes or removes (``base...head``)."""

    names = _git(
        rules_repo, "diff", "--name-only", "--no-renames", f"{base}...{head}"
    ).split()
    return sorted({m for name in names if (m := module_id_of(name))})


def oracles_parameter_rows(map_path: Path) -> list[dict[str, Any]]:
    """The axiom-oracles bridge map's ``parameter_value`` rows as axiom-mappings parameter rows: the
    same lossless renaming axiom-mappings seeded its table with (``legal_id`` -> ``axiom``)."""

    entries = (yaml.safe_load(map_path.read_text()) or {}).get("mappings") or []
    rows = []
    for entry in entries:
        if entry.get("mapping_type") != "parameter_value" or not entry.get("legal_id"):
            continue
        row = {
            k: v
            for k, v in entry.items()
            if k not in ("country", "mapping_type", "legal_id")
        }
        row["axiom"] = entry["legal_id"]
        rows.append(row)
    return rows


def default_oracles_map() -> Path | None:
    try:
        import axiom_oracles
    except ImportError:
        return None
    path = Path(axiom_oracles.__file__).parent / "bridges" / "mappings" / "us.yaml"
    return path if path.is_file() else None


def merge_rows(
    mappings_rows: Iterable[Mapping[str, Any]],
    oracles_rows: Iterable[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """axiom-mappings rows, then oracles rows for outputs axiom-mappings does not map; each tagged with
    ``map_source``."""

    out = [
        dict(r, map_source="axiom-mappings") for r in mappings_rows if r.get("axiom")
    ]
    have = {r["axiom"] for r in out}
    out += [
        dict(r, map_source="axiom-oracles")
        for r in oracles_rows
        if r["axiom"] not in have
    ]
    return out


def select_rows(
    rows: Sequence[Mapping[str, Any]], modules: Iterable[str] | None
) -> tuple[list[dict], set[str]]:
    """``(rows to verify, outputs in scope)``. With modules: the rows of outputs in those modules plus every
    row mapped to the same PolicyEngine parameter, so each cell's Axiom history is whole."""

    if modules is None:
        return [dict(r) for r in rows], {r["axiom"] for r in rows}
    wanted = set(modules)
    scope = {r["axiom"] for r in rows if r["axiom"].partition("#")[0] in wanted}
    paths = {r["policyengine_parameter"] for r in rows if r["axiom"] in scope}
    return [dict(r) for r in rows if r["policyengine_parameter"] in paths], scope


# --------------------------------------------------------------------------
# Comparison (axiom-mappings verify parameters)
# --------------------------------------------------------------------------


def run_verify(
    rows: Sequence[Mapping[str, Any]],
    *,
    rules_repo: Path,
    ref: str,
    parameters_dir: Path,
    policyengine_version: str,
    as_of: str | None = None,
) -> dict[str, Any]:
    from axiom_mappings import load
    from axiom_mappings.verify.offline import OfflineParameters
    from axiom_mappings.verify.parameters import verify

    m = load("us")
    m = dataclasses.replace(m, parameters=tuple(rows))
    source = OfflineParameters(parameters_dir, version=policyengine_version)
    return verify(m, rules_repo, source, as_of=as_of, ref=ref)


def _current(result: Mapping[str, Any]) -> list[dict[str, Any]]:
    """verify's current intervals of one target (its ``counts`` rule, recomputed from the segments)."""

    segments = result.get("segments") or []
    axiom_first = next((s["from"] for s in segments if s["axiom"] is not None), None)
    pe_first = next((s["from"] for s in segments if s["pe"] is not None), None)
    out = []
    for s in segments:
        if s["projected"]:
            continue
        if s["verdict"] == "uncovered-axiom" and not (
            axiom_first and s["from"] > axiom_first
        ):
            continue
        if s["verdict"] == "uncovered-pe" and not (pe_first and s["from"] > pe_first):
            continue
        out.append(s)
    return out


def _worst(statuses: Iterable[str]) -> str:
    seen = set(statuses)
    return next((s for s in STATUSES if s in seen), "not-evaluable")


def classify(
    report: Mapping[str, Any], scope: set[str]
) -> tuple[list[dict], dict[str, dict]]:
    """``(targets, outputs)``: one entry per PolicyEngine cell that an in-scope output maps to, and one
    per in-scope output with its own status (from the intervals its own versions hold)."""

    targets = []
    outputs: dict[str, dict] = {}
    for r in report.get("results") or []:
        ids = [i for i in r.get("axiom_ids") or [] if i in scope]
        if not ids:
            continue
        current = _current(r)
        # A cell can be mapped from several outputs (one module per fiscal year, or several state manuals
        # restating a federal amount); verify assembles one Axiom history from all of them. The cell's
        # status here is that of the intervals that in-scope outputs hold, so a landing is shown only its
        # own differences; with every output in scope it is verify's verdict.
        mine = [s for s in current if s.get("axiom_id") in scope]
        # An in-scope output with no interval of its own at all is shadowed: another output mapped to the
        # same cell holds the same dates (verify attributes an interval to one id). With no conflict
        # between them its values are the ones compared, so the cell's current intervals count for it,
        # differences included. An output whose own intervals are all projected is not shadowed: it is
        # not evaluable (dated after as_of, or after an uprated cell's last explicit PolicyEngine value).
        segment_ids = {s.get("axiom_id") for s in r.get("segments") or []}
        shadowed = [
            i for i in ids if i not in segment_ids and not (r.get("conflicts") or [])
        ]
        judged = mine + (
            [dict(s, axiom_id=i) for i in shadowed for s in current] if current else []
        )
        status = (
            _worst(VERDICT_STATUS.get(s["verdict"], "not-evaluable") for s in judged)
            if judged
            else "not-evaluable"
        )
        first = next(
            (s for s in judged if VERDICT_STATUS.get(s["verdict"]) == status),
            judged[0] if judged else None,
        )
        entry = {
            "target": r["target"],
            "program": r.get("program"),
            "axiom_ids": r.get("axiom_ids"),
            "status": status,
            "verdict": r["verdict"],
            "conflicts": r.get("conflicts") or [],
            "pe_explicit_until": r.get("pe_explicit_until"),
            "first": first,
            "differences": [
                s
                for s in judged
                if VERDICT_STATUS.get(s["verdict"]) in ("differ", "stale")
            ],
            "projected": r.get("projected") or {},
        }
        if status == "not-evaluable":
            entry["reason"] = (
                "no current interval of an in-scope output where both sides have a value"
            )
        targets.append(entry)
        for axiom_id in ids:
            own = [
                VERDICT_STATUS.get(s["verdict"], "not-evaluable")
                for s in judged
                if s.get("axiom_id") == axiom_id
            ]
            o = outputs.setdefault(
                axiom_id, {"axiom_id": axiom_id, "statuses": [], "targets": []}
            )
            o["targets"].append(r["target"])
            if own:
                o["statuses"].append(_worst(own))
                if axiom_id in shadowed:
                    o.setdefault("notes", []).append(
                        f"{r['target']}: compared through another output with the same dates"
                    )
                continue
            o["statuses"].append("not-evaluable")
            if any(
                s.get("axiom_id") == axiom_id and s["projected"]
                for s in r.get("segments") or []
            ):
                o.setdefault("reasons", []).append(
                    f"{r['target']}: projected: every interval of this output is dated after as_of "
                    "or after the cell's last explicit PolicyEngine value (uprated at run time)"
                )
            else:
                o.setdefault("reasons", []).append(
                    f"{r['target']}: no current interval holds this output's value"
                )
    for u in report.get("unchecked") or []:
        if u["axiom"] not in scope:
            continue
        o = outputs.setdefault(
            u["axiom"], {"axiom_id": u["axiom"], "statuses": [], "targets": []}
        )
        o["statuses"].append("not-evaluable")
        o.setdefault("reasons", []).append(u["reason"])
    for axiom_id in scope - set(outputs):
        outputs[axiom_id] = {
            "axiom_id": axiom_id,
            "statuses": ["not-evaluable"],
            "targets": [],
            "reasons": ["no comparable cell (no verify result)"],
        }
    for o in outputs.values():
        o["status"] = _worst(o.pop("statuses"))
        if o["status"] == "not-evaluable":
            o["reason_class"] = reason_class(o.get("reasons") or [])
    return targets, outputs


def reason_class(reasons: Sequence[str]) -> str:
    """One word for why an output was not compared, from verify's reasons."""

    text = " ".join(reasons)
    if "derived rule" in text or "rule, whose value needs" in text:
        return "derived-needs-engine"
    if "unresolved.yaml" in text or "deferred output" in text:
        return "id-not-on-tree"
    if text.startswith("Mapping") or "run-time input" in text or "picks no" in text:
        return "cell-chosen-at-run-time"
    if "PolicyEngine:" in text:
        return "policyengine-path-missing"
    if "not arithmetic on literals" in text:
        return "formula-not-literal"
    if "projected:" in text:
        return "projected-or-uprated"
    if "no current interval" in text or "uncovered" in text or "no-overlap" in text:
        return "no-overlapping-period"
    return "other"


# --------------------------------------------------------------------------
# Explained by a finding (oracle_findings, #2406 semantics)
# --------------------------------------------------------------------------


def _tolerance(target: str, money_targets: set[str]) -> of.Tolerance:
    """verify's own tolerance: to the cent for money, else 1e-9 (``verify.parameters._same``)."""
    return of.Tolerance(
        absolute=0.005 if target in money_targets else 1e-9, relative=1e-9
    )


def _base_value(
    base_report: Mapping[str, Any] | None, target: str, axiom_id: str, date: str
):
    """``(base_has_output, base_ours)``: Axiom's value for the output on the base revision at ``date``."""

    if base_report is None:
        return True, None
    for r in base_report.get("results") or []:
        if r["target"] != target or axiom_id not in (r.get("axiom_ids") or []):
            continue
        covering = [
            s
            for s in r.get("segments") or []
            if s["from"] <= date
            and (s["to"] is None or date < s["to"])
            and s["axiom"] is not None
        ]
        # The output's own value on the base; another output's value for the cell only when this one
        # holds no interval there (shadowed, same dates).
        own = [s for s in covering if s.get("axiom_id") == axiom_id]
        if own:
            return True, own[0]["axiom"]
        if covering and axiom_id not in {s.get("axiom_id") for s in r["segments"]}:
            return True, covering[0]["axiom"]
        return True, None
    return False, None


def observed_differences(
    targets: Sequence[Mapping[str, Any]],
    *,
    version: str,
    money_targets: set[str],
    base_report: Mapping[str, Any] | None,
) -> list[tuple[dict, of.ObservedDifference]]:
    out = []
    for t in targets:
        for s in t["differences"]:
            has, base = _base_value(base_report, t["target"], s["axiom_id"], s["from"])
            tolerance = _tolerance(t["target"], money_targets)
            if tolerance.close(s["axiom"], s["pe"]):
                continue
            out.append(
                (
                    dict(t, segment=s),
                    of.ObservedDifference(
                        counterpart=COUNTERPART,
                        variable=t["target"],
                        period=s["from"],
                        ours=s["axiom"],
                        theirs=s["pe"],
                        counterpart_version=version,
                        legal_id=s["axiom_id"],
                        program=t.get("program"),
                        kind="parameter",
                        tolerance=tolerance,
                        base_ours=base,
                        base_has_output=has,
                    ),
                )
            )
    return out


def _finding_label(finding: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "finding_key": of.finding_key(finding)[:16],
        "program": finding.get("program"),
        "variable": finding.get("variable"),
        "cause": finding.get("cause"),
        "issue": finding.get("issue"),
    }


def matching_findings(
    difference: of.ObservedDifference,
    findings: Iterable[Mapping[str, Any]],
    registry: Mapping[str, of.Counterpart],
) -> list[Mapping[str, Any]]:
    counterpart = registry[difference.counterpart]
    return [
        f
        for f in findings
        if isinstance(f, Mapping)
        and of.finding_identity_matches(difference, f, counterpart)
    ]


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------


def build_report(
    *,
    report: Mapping[str, Any],
    base_report: Mapping[str, Any] | None,
    scope: set[str],
    rows: Sequence[Mapping[str, Any]],
    findings: Sequence[Mapping[str, Any]],
    provenance: of.FindingsProvenance,
    candidate: of.CandidateIdentity,
    taxonomy_causes: Iterable[str],
    version: str,
    context: Mapping[str, Any],
) -> dict[str, Any]:
    registry = of.load_counterpart_registry()
    money_targets = set()
    for r in report.get("results") or []:
        rows_here = [row for row in rows if row["axiom"] in (r.get("axiom_ids") or [])]
        if any(row.get("comparison") == "money" for row in rows_here):
            money_targets.add(r["target"])
    targets, outputs = classify(report, scope)
    pairs = observed_differences(
        targets, version=version, money_targets=money_targets, base_report=base_report
    )
    decisions = []
    differences = []
    for entry, difference in pairs:
        decision = of.disposition(
            difference,
            findings,
            counterpart_registry=registry,
            provenance=provenance,
            candidate=candidate,
            taxonomy_causes=taxonomy_causes,
        )
        decisions.append((difference, decision))
        matched = matching_findings(difference, findings, registry)
        s = entry["segment"]
        differences.append(
            {
                "target": entry["target"],
                "axiom_id": difference.legal_id,
                "program": difference.program,
                "status": VERDICT_STATUS[s["verdict"]],
                "verdict": s["verdict"],
                "from": s["from"],
                "to": s["to"],
                "axiom": s["axiom"],
                "axiom_since": s["axiom_since"],
                "policyengine": s["pe"],
                "policyengine_since": s["pe_since"],
                "hint": s.get("hint"),
                "explained": isinstance(decision, of.Explained),
                "reason": None
                if isinstance(decision, of.Explained)
                else decision.reason,
                "detail": None
                if isinstance(decision, of.Explained)
                else decision.detail,
                "finding": _finding_label(decision.finding)
                if isinstance(decision, of.Explained)
                else (_finding_label(matched[0]) if len(matched) == 1 else None),
            }
        )
    outcome = of.gate_outcome(decisions)
    comparisons = [
        of.Comparison(
            COUNTERPART,
            t["target"],
            s["from"],
            VERDICT_STATUS[s["verdict"]] == "agree",
            version,
            legal_id=s.get("axiom_id"),
            program=t.get("program"),
            kind="parameter",
        )
        for t in targets
        for s in _current(
            next(r for r in report["results"] if r["target"] == t["target"])
        )
        if VERDICT_STATUS.get(s["verdict"]) in ("agree", "differ", "stale")
    ]
    stale = of.stale_findings(findings, comparisons, counterpart_registry=registry)
    return {
        "schema": SCHEMA,
        "mode": outcome.mode,
        "context": dict(context),
        "verify": {
            "rulespec_ref": report.get("ref"),
            "as_of": report.get("as_of"),
            "map_release": report.get("map_release"),
            "policyengine_source": report.get("policyengine_source"),
            "policyengine_version": version,
            "rows": report.get("rows"),
            "targets": report.get("targets"),
        },
        "map_rows": dict(Counter(r.get("map_source") for r in rows)),
        "counts": {
            "outputs": {
                s: sum(1 for o in outputs.values() if o["status"] == s)
                for s in STATUSES
            },
            "targets": {
                s: sum(1 for t in targets if t["status"] == s) for s in STATUSES
            },
            "not_evaluable_reasons": dict(
                Counter(
                    o["reason_class"]
                    for o in outputs.values()
                    if o["status"] == "not-evaluable"
                )
            ),
            "differences": len(differences),
            "explained": sum(1 for d in differences if d["explained"]),
            "unexplained": sum(1 for d in differences if not d["explained"]),
        },
        "outputs": sorted(
            outputs.values(), key=lambda o: (STATUSES.index(o["status"]), o["axiom_id"])
        ),
        "targets": sorted(
            ({k: v for k, v in t.items() if k != "differences"} for t in targets),
            key=lambda t: (STATUSES.index(t["status"]), t["target"]),
        ),
        "differences": differences,
        "unexplained_reasons": dict(
            Counter(d["reason"] for d in differences if not d["explained"])
        ),
        "gate": {
            "blocking": len(outcome.blocking),
            "records": list(outcome.report),
            "truncated": dict(outcome.truncated),
        },
        "stale_findings": of.stale_report_lines(
            [(COUNTERPART, f, why) for f, why in stale]
        ),
        "not_covered": list(NOT_COVERED),
    }


def summary_markdown(doc: Mapping[str, Any]) -> str:
    c = doc["counts"]
    v = doc["verify"]
    ctx = doc["context"]
    lines = [
        "## PolicyEngine parameter comparison"
        + (" (report mode: refuses nothing)" if doc["mode"] == of.MODE_REPORT else ""),
        "",
        f"Scope: {ctx.get('scope')}"
        + (
            f", {len(ctx.get('changed_modules') or [])} changed module(s)"
            if ctx.get("scope") == "landing"
            else ""
        )
        + f". RuleSpec `{str(v['rulespec_ref'])[:12]}`, policyengine-us {v['policyengine_version']}"
        f" (parameter YAML at `{str(ctx.get('policyengine_commit') or '')[:12]}`), axiom-mappings"
        f" `{str(ctx.get('mappings_commit') or '')[:12]}`, as of {v['as_of']}.",
        "",
        "| | agree | differ | stale | not evaluable |",
        "|---|---|---|---|---|",
        "| outputs | {agree} | {differ} | {stale} | {not-evaluable} |".format(
            **c["outputs"]
        ),
        "| PolicyEngine cells | {agree} | {differ} | {stale} | {not-evaluable} |".format(
            **c["targets"]
        ),
        "",
        "Not evaluable, by reason: "
        + (
            ", ".join(f"{k} {n}" for k, n in sorted(c["not_evaluable_reasons"].items()))
            or "none"
        )
        + ".",
        "",
        f"Differences in current intervals: {c['differences']} ({c['explained']} explained by a finding,"
        f" {c['unexplained']} unexplained).",
    ]
    if doc["unexplained_reasons"]:
        lines.append(
            "Why unexplained: "
            + ", ".join(
                f"{k} {n}" for k, n in sorted(doc["unexplained_reasons"].items())
            )
            + "."
        )
    if doc["differences"]:
        lines += [
            "",
            "| cell | output | from | Axiom | PolicyEngine | status | finding |",
            "|---|---|---|---|---|---|---|",
        ]
        for d in doc["differences"][:MAX_SUMMARY_ROWS]:
            finding = (d["finding"] or {}).get("finding_key") or "-"
            why = "explained" if d["explained"] else d["reason"]
            lines.append(
                f"| `{d['target']}` | `{d['axiom_id']}` | {d['from']} | {d['axiom']} (since {d['axiom_since']})"
                f" | {d['policyengine']} (since {d['policyengine_since']}) | {d['status']}: {why} | {finding} |"
            )
        if len(doc["differences"]) > MAX_SUMMARY_ROWS:
            lines.append(
                f"\n{len(doc['differences']) - MAX_SUMMARY_ROWS} more in the JSON artifact."
            )
    if doc["stale_findings"]:
        lines += ["", "Stale findings:"] + [
            f"- {s}" for s in doc["stale_findings"][:20]
        ]
    lines += ["", "Not covered:"] + [f"- {n}" for n in doc["not_covered"]]
    return "\n".join(lines) + "\n"


def exit_status(doc: Mapping[str, Any]) -> int:
    return 1 if doc["mode"] == of.MODE_REFUSE and doc["gate"]["blocking"] else 0


# --------------------------------------------------------------------------
# Command
# --------------------------------------------------------------------------


def _taxonomy_causes(mappings_repo: Path, commit: str) -> frozenset[str]:
    try:
        text = _git(
            mappings_repo, "show", f"{commit}:axiom_mappings/data/taxonomy.yaml"
        )
    except subprocess.CalledProcessError:
        return of.KNOWN_CAUSES
    doc = yaml.safe_load(text) or {}
    causes = doc.get("causes")
    if isinstance(causes, Mapping):
        return frozenset(str(k) for k in causes)
    if isinstance(causes, list):
        return frozenset(
            str(c.get("id") if isinstance(c, Mapping) else c) for c in causes
        )
    return of.KNOWN_CAUSES


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m axiom_encode.oracle_parameter_report",
        description=__doc__.split("\n\n")[0],
    )
    ap.add_argument("--rules-repo", type=Path, required=True)
    scope = ap.add_mutually_exclusive_group(required=True)
    scope.add_argument("--base", help="the landing's base commit (with --head)")
    scope.add_argument(
        "--all", action="store_true", help="every mapped output (scheduled run)"
    )
    ap.add_argument("--head", help="the landing's head commit (default HEAD)")
    ap.add_argument(
        "--mappings-repo",
        type=Path,
        required=True,
        help="axiom-mappings clone with history, importable at its checked-out commit",
    )
    ap.add_argument(
        "--oracles-map",
        type=Path,
        help="axiom-oracles bridges/mappings/us.yaml (default: installed axiom-oracles)",
    )
    ap.add_argument("--policyengine-parameters", type=Path, required=True)
    ap.add_argument("--policyengine-version", required=True)
    ap.add_argument("--policyengine-commit", default="")
    ap.add_argument(
        "--findings-commit",
        help="with --all: the axiom-mappings commit to read findings at (default: the rules repository's "
        ".axiom/oracle-findings.toml at --head, else the checked-out commit)",
    )
    ap.add_argument(
        "--actor",
        action="append",
        default=[],
        help="an extra candidate identity (e-mail)",
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--summary", type=Path)
    args = ap.parse_args(argv)

    rules = args.rules_repo
    head = _git(
        rules, "rev-parse", "--verify", f"{args.head or 'HEAD'}^{{commit}}"
    ).strip()
    mappings_commit = _git(args.mappings_repo, "rev-parse", "HEAD").strip()
    sys.path.insert(0, str(args.mappings_repo))
    from axiom_mappings import load

    oracles_map = args.oracles_map or default_oracles_map()
    oracles_rows = oracles_parameter_rows(oracles_map) if oracles_map else []
    rows = merge_rows(load("us").parameters, oracles_rows)
    if args.all:
        modules = None
        base = None
        candidate_base_pin = (
            args.findings_commit or of.findings_pin_at(rules, head) or mappings_commit
        )
        candidate_base_pin = _git(
            args.mappings_repo,
            "rev-parse",
            "--verify",
            f"{candidate_base_pin}^{{commit}}",
        ).strip()
    else:
        base = _git(rules, "rev-parse", "--verify", f"{args.base}^{{commit}}").strip()
        modules = changed_modules(rules, base, head)
    selected, scope_ids = select_rows(rows, modules)
    verify_args = dict(
        parameters_dir=args.policyengine_parameters,
        policyengine_version=args.policyengine_version,
    )
    if selected:
        report = run_verify(selected, rules_repo=rules, ref=head, **verify_args)
    else:  # the landing changes no mapped output: nothing to compare
        report = {
            "results": [],
            "unchecked": [],
            "ref": head,
            "as_of": load("us").pins.get("verify_as_of"),
            "policyengine_source": "offline",
            "rows": 0,
            "targets": 0,
        }
    base_report = None
    if base is not None and selected:
        base_report = run_verify(selected, rules_repo=rules, ref=base, **verify_args)
    if base is None:
        candidate = of.CandidateIdentity(
            candidate_base_pin, frozenset({NO_CANDIDATE_IDENTITY})
        )
    else:
        candidate = of.candidate_identity(rules, base, head, actors=args.actor)
    findings_pin = candidate.base_findings_pin or mappings_commit
    try:
        findings, provenance = of.read_findings_provenance(
            args.mappings_repo, findings_pin
        )
    except ValueError:
        findings, provenance = of.read_findings_provenance(
            args.mappings_repo, mappings_commit
        )
    doc = build_report(
        report=report,
        base_report=base_report,
        scope=scope_ids,
        rows=selected,
        findings=findings,
        provenance=provenance,
        candidate=candidate,
        taxonomy_causes=_taxonomy_causes(args.mappings_repo, provenance.pin),
        version=args.policyengine_version,
        context={
            "scope": "all" if args.all else "landing",
            "base": base,
            "head": head,
            "changed_modules": modules,
            "mappings_commit": mappings_commit,
            "findings_pin": provenance.pin,
            "candidate_base_findings_pin": candidate.base_findings_pin,
            "policyengine_commit": args.policyengine_commit,
            "oracles_map": "installed axiom-oracles"
            if not args.oracles_map
            else "given",
        },
    )
    args.out.write_text(json.dumps(doc, indent=1, sort_keys=True, default=str) + "\n")
    text = summary_markdown(doc)
    if args.summary:
        args.summary.write_text(text)
    print(text)
    return exit_status(doc)


if __name__ == "__main__":
    raise SystemExit(main())
