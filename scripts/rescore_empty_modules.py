"""Re-score stored EncodeBench local attempt records under the empty-module rule.

Results recorded before the `non_computational` outcome existed count an empty
module (no rules, no deferred outputs) as a gate pass. This reads each stored
`ok` attempt's module bytes and unit text again and prints the corrected
buckets: pass (at least one rule), deferred_only (no rule, deferrals only),
non_computational (empty module with a structural proof) and fail (an empty
module without a proof, which the gate now refuses). Zero model calls.

Usage:
  python -I scripts/rescore_empty_modules.py --records RUN.jsonl --runs RUNS_DIR \
      [--headings corpus-index.json] [--json OUT]

RUNS_DIR holds one folder per unit (the citation with `/` as `-`) with the
attempt's `rejected/` or `generated/` module and its
`generated/_eval_workspaces/*/*/workspace/source.txt`. `--headings` is a JSON
object mapping a citation path to `{"h": <corpus heading>}` (the queue's corpus
index); without it only blank pages can be proven. The headings of a unit's
siblings (the other paths under the same parent) prove a navigation list.
"""

from __future__ import annotations

import argparse
import collections
import functools
import hashlib
import json
import sys
from pathlib import Path

from axiom_encode.harness.non_computational import rescored_outcome, sibling_parent


def _module_for(unit_dir: Path, sha256: str | None) -> Path | None:
    for sub in ("rejected", "generated"):
        root = unit_dir / sub
        if not root.exists():
            continue
        for path in sorted(root.rglob("*.yaml")):
            if path.name.endswith(".test.yaml") or "_eval_workspaces" in path.parts:
                continue
            if sha256 and hashlib.sha256(path.read_bytes()).hexdigest() == sha256:
                return path
    return None


def _sibling_headings(citation: str, headings: dict) -> tuple[str, ...]:
    """The gate's sibling rule (`sibling_parent`) over the corpus index."""
    parent = sibling_parent(citation)
    if parent is None:
        return ()
    return tuple(
        value["h"]
        for path, value in sorted(headings.items())
        if path != citation
        and path.rpartition("/")[0] == parent
        and isinstance(value, dict)
        and isinstance(value.get("h"), str)
        and value["h"].strip()
    )


def rescore(records: Path, runs: Path, headings: dict) -> dict:
    counts: collections.Counter[str] = collections.Counter()
    units: list[dict] = []
    for line in records.read_text().splitlines():
        record = json.loads(line)
        if record.get("kind") != "attempt" or record["exit"]["status"] == "infra":
            continue
        citation = record["unit"]["citation"]
        recorded_pass = record["exit"]["status"] == "ok"
        counts["recorded_pass" if recorded_pass else "recorded_other"] += 1
        unit_dir = runs / citation.replace("/", "-")
        module = _module_for(
            unit_dir, (record.get("artifact") or {}).get("rulespec_sha256")
        )
        sources = sorted(
            unit_dir.glob("generated/_eval_workspaces/*/*/workspace/source.txt")
        )
        if recorded_pass and (module is None or not sources):
            # A recorded pass whose bytes are gone is never kept as a pass.
            counts["unreadable"] += 1
            units.append({"citation": citation, "outcome": "unreadable", "kind": None})
            continue
        outcome, kind = rescored_outcome(
            module.read_text() if module else "",
            sources[0].read_text() if sources else "",
            recorded_pass=recorded_pass,
            corpus_citation_path=citation,
            unit_heading=(headings.get(citation) or {}).get("h"),
            sibling_headings=functools.partial(_sibling_headings, citation, headings),
        )
        counts[outcome] += 1
        if recorded_pass and outcome != "pass":
            units.append({"citation": citation, "outcome": outcome, "kind": kind})
    return {"records": str(records), "counts": dict(counts), "changed": units}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--headings", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args(argv)
    headings = json.loads(args.headings.read_text()) if args.headings else {}
    report = rescore(args.records, args.runs, headings)
    print(json.dumps(report["counts"], sort_keys=True))
    if args.json:
        args.json.write_text(json.dumps(report, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
