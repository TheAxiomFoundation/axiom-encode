#!/usr/bin/env python3
"""Select a frozen, stratified EncodeBench US suite (seeded, deterministic, no model).

    python scripts/select_encodebench_suite.py \\
        --inventory units.json --corpus-provisions <corpus>/data/corpus/provisions \\
        --risk-index risk.json --truth-candidates truth.json --seed 20261205 \\
        --manifest-out benchmarks/encodebench_us_v0.yaml \\
        --holdout-out benchmarks/encodebench_us_v0.holdout.txt

Inputs (local files, never committed):

``--inventory``
    JSON list of units: ``citation``, ``family`` (program family), ``status``
    (only ``untried`` units are drawn), ``document``. Programs come from the
    corpus program bundles.
``--corpus-provisions``
    The pinned corpus provisions tree; the text is read only to compute tags
    (``harness/encodebench_tags.py``) and is never written out.
``--risk-index``
    JSON ``{citation: furniture risk}`` (offline furniture score).
``--truth-candidates``
    JSON list ``{citation, module, comparable_outputs}``: landed modules with
    at least one decided ``comparable:*`` oracle class
    (``oracle_classification.py``).
``--truth-verdicts``
    JSON ``{citation: status}`` from the PolicyEngine comparison of each
    candidate's LANDED module at the pinned PolicyEngine. Only ``agrees`` is
    eligible: every decided ``comparable:*`` output of the module was
    compared and agreed. ``partly_compared``, ``not_compared`` and
    ``disagrees`` are not truth units. Without this file no truth unit is
    drawn: a unit is never marked truth without a comparison.

Selection:

1. Every untried unit with text gets a stratum
   ``family x document group x rule-form group x risk group``.
2. ``--sample-size`` units are allocated: one to every stratum that holds at
   least ``--floor-min-size`` units, the rest proportionally to stratum size
   by largest remainder. Small strata can therefore get none; the stratum
   table in the manifest shows drawn / available for every stratum.
3. Inside a stratum, units are taken in the order of
   ``sha256("<seed>:<citation>")``, at most ``--per-document-cap`` per
   document over the whole suite. A shortfall (cap, small stratum) is filled
   from all units in the same order. Duplicate inventory citations count
   once. The order of the input files does not change the result.
4. ``--truth-size`` truth units are the first eligible candidates (status
   ``agrees``, text available) in the same seeded order, at most
   ``--per-jurisdiction-cap`` per jurisdiction. This is also the replacement
   rule: a candidate that does not agree is skipped and the next eligible one
   in seeded order takes its place, so the suite stays reproducible. A
   citation already drawn into the sample is skipped too: every citation is
   in the suite once.

Outputs: the manifest (eval-suite schema; tags and strata in comments, since
the manifest loader accepts no extra keys), the hold-out list (one citation
per line; the landing queue must skip these), and with ``--strata-out`` a
JSON stratum table.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import yaml

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from axiom_encode.harness.encodebench_cli import load_corpus_texts  # noqa: E402
from axiom_encode.harness.encodebench_tags import compute_tags  # noqa: E402

SELECTOR_VERSION = "1"

FAMILY_GROUPS = {
    "SNAP": "snap",
    "SSI + State supplements": "ssi",
    "TANF": "tanf",
    "Tax credits / income tax": "tax",
    "Medicaid/CHIP": "health",
    "Child care": "child_care",
}
FORM_GROUPS = {
    "bracket_table": "calculation",
    "phase_out": "calculation",
    "parameter": "calculation",
    "eligibility_condition": "condition",
    "cross_person": "condition",
    "definition": "text_only",
    "procedural": "text_only",
    "unknown": "unknown",
}


def seeded_key(seed: int, citation: str) -> str:
    return hashlib.sha256(f"{seed}:{citation}".encode()).hexdigest()


def doc_group(path_doc_class: str) -> str:
    if path_doc_class in {"statute", "regulation"}:
        return path_doc_class
    return "manual_guidance"


def risk_group(risk: int | None) -> str:
    if risk is None:
        return "risk_unknown"
    return "r0" if risk <= 0 else "r1plus"


def allocate(
    sizes: dict[tuple, int], total: int, *, floor_min_size: int = 100
) -> dict[tuple, int]:
    """One unit for each stratum of at least ``floor_min_size`` units, then the
    rest proportionally to stratum size by largest remainder."""
    strata = sorted(sizes, key=lambda key: (-sizes[key], key))
    allocation = {key: 0 for key in strata}
    if not strata or total <= 0:
        return allocation
    floored = [key for key in strata if sizes[key] >= floor_min_size][:total]
    for key in floored:
        allocation[key] = 1
    remaining = total - len(floored)
    pool = sum(sizes.values())
    quotas = {key: remaining * sizes[key] / pool for key in strata}
    for key in strata:
        allocation[key] += int(quotas[key])
    leftover = total - sum(allocation.values())
    order = sorted(strata, key=lambda key: (-(quotas[key] - int(quotas[key])), key))
    for key in order[:leftover]:
        allocation[key] += 1
    for key in strata:  # never more than the stratum holds
        allocation[key] = min(allocation[key], sizes[key])
    return allocation


def pick(
    candidates: list[dict],
    count: int,
    *,
    seed: int,
    group_of,
    cap: int,
    used: Counter[str] | None = None,
    taken: set[str] | None = None,
) -> list[dict]:
    """Up to ``count`` items in seeded order, at most ``cap`` per group.

    ``used`` and ``taken`` may be shared between calls so the cap holds
    across strata and no citation is drawn twice.
    """
    chosen: list[dict] = []
    used = Counter() if used is None else used
    taken = set() if taken is None else taken
    for item in sorted(candidates, key=lambda c: seeded_key(seed, c["citation"])):
        if len(chosen) >= count:
            break
        group = group_of(item)
        if item["citation"] in taken or used[group] >= cap:
            continue
        used[group] += 1
        taken.add(item["citation"])
        chosen.append(item)
    return chosen


def draw_sample(
    by_stratum: dict[tuple, list[dict]],
    allocation: dict[tuple, int],
    units: list[dict],
    size: int,
    *,
    seed: int,
    per_document_cap: int,
    taken: set[str],
) -> list[dict]:
    """Allocated units per stratum, then fill any shortfall from all units.

    A stratum can fall short (document cap, small stratum); the rest comes
    from all units in the same seeded order under the same document cap.
    ``taken`` collects every drawn citation.
    """
    used: Counter[str] = Counter()
    sample: list[dict] = []
    for stratum in sorted(by_stratum):
        sample += pick(
            by_stratum[stratum],
            allocation[stratum],
            seed=seed,
            group_of=lambda u: u["document"],
            cap=per_document_cap,
            used=used,
            taken=taken,
        )
    sample += pick(
        units,
        size - len(sample),
        seed=seed,
        group_of=lambda u: u["document"],
        cap=per_document_cap,
        used=used,
        taken=taken,
    )
    return sample


def case_name(citation: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", citation.lower()).strip("_")


def one_line(text: str) -> str:
    """Refuse text with control characters or with space at either end.

    The suite loader and the run records refuse such text later.
    """
    if not text or text != text.strip() or not text.isprintable():
        raise argparse.ArgumentTypeError(
            f"{text!r} must be printable text on one line, with no space at either end"
        )
    return text


def yaml_text(text: str) -> str:
    """Return ``text`` for the manifest, quoted only if YAML would misread it.

    A suite's identity includes the hash of its manifest, so text that already reads
    back correctly must keep its bytes.
    """
    try:
        if yaml.safe_load(f"key: {text}") == {"key": text}:
            return text
    except Exception:  # noqa: BLE001 - PyYAML leaks many kinds for bad tags and dates
        pass
    return json.dumps(text, ensure_ascii=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--corpus-provisions", type=Path, required=True)
    parser.add_argument("--risk-index", type=Path, required=True)
    parser.add_argument("--truth-candidates", type=Path, required=True)
    parser.add_argument("--truth-verdicts", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--sample-size", type=int, default=120)
    parser.add_argument("--truth-size", type=int, default=30)
    parser.add_argument("--per-document-cap", type=int, default=2)
    parser.add_argument("--floor-min-size", type=int, default=100)
    parser.add_argument("--per-jurisdiction-cap", type=int, default=4)
    parser.add_argument("--suite-name", type=one_line, default="EncodeBench US v0")
    parser.add_argument("--runner", type=one_line, default="sol=codex:gpt-6.1-sol")
    parser.add_argument("--manifest-out", type=Path, required=True)
    parser.add_argument("--holdout-out", type=Path, required=True)
    parser.add_argument("--strata-out", type=Path)
    args = parser.parse_args(argv)

    digests = {
        name: hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
        for name, path in (
            ("inventory", args.inventory),
            ("risk_index", args.risk_index),
            ("truth_candidates", args.truth_candidates),
            *(
                (("truth_verdicts", args.truth_verdicts),)
                if args.truth_verdicts
                else ()
            ),
        )
    }
    truth_verdicts = (
        json.loads(args.truth_verdicts.read_text()) if args.truth_verdicts else {}
    )
    inventory = json.loads(args.inventory.read_text())
    risks = json.loads(args.risk_index.read_text())
    truth_raw = json.loads(args.truth_candidates.read_text())
    # One entry per citation, chosen independently of the input order.
    deduped: dict[str, dict] = {}
    for unit in sorted(inventory, key=lambda u: json.dumps(u, sort_keys=True)):
        if unit.get("status") == "untried":
            deduped.setdefault(unit["citation"], unit)
    untried = [deduped[c] for c in sorted(deduped)]
    truth_pool = [t for t in truth_raw if isinstance(t.get("citation"), str)]
    texts = load_corpus_texts(
        args.corpus_provisions,
        {u["citation"] for u in untried} | {t["citation"] for t in truth_pool},
    )

    units: list[dict] = []
    for unit in untried:
        text = texts.get(unit["citation"])
        if text is None:
            continue
        tags = compute_tags(
            unit["citation"],
            text,
            programs=unit.get("programs") or [],
            furniture_risk=risks.get(unit["citation"]),
        )
        stratum = (
            FAMILY_GROUPS.get(unit.get("family"), "other"),
            doc_group(tags.path_doc_class),
            FORM_GROUPS[tags.rule_form],
            risk_group(tags.furniture_risk),
        )
        units.append(
            {
                "citation": unit["citation"],
                "document": unit.get("document") or unit["citation"],
                "stratum": stratum,
                "rule_form": tags.rule_form,
                "size_tier": tags.size_tier,
            }
        )
    by_stratum: dict[tuple, list[dict]] = defaultdict(list)
    for unit in units:
        by_stratum[unit["stratum"]].append(unit)
    allocation = allocate(
        {k: len(v) for k, v in by_stratum.items()},
        args.sample_size,
        floor_min_size=args.floor_min_size,
    )
    taken: set[str] = set()
    sample = draw_sample(
        by_stratum,
        allocation,
        units,
        args.sample_size,
        seed=args.seed,
        per_document_cap=args.per_document_cap,
        taken=taken,
    )

    truth_ready = [
        t
        for t in truth_pool
        if t["citation"] in texts and truth_verdicts.get(t["citation"]) == "agrees"
    ]
    truth = pick(
        truth_ready,
        args.truth_size,
        seed=args.seed,
        group_of=lambda t: t["citation"].split("/", 1)[0],
        cap=args.per_jurisdiction_cap,
        # Shared with the sample: a citation is in the suite at most once.
        taken=taken,
    )
    for item in truth:
        tags = compute_tags(item["citation"], texts[item["citation"]])
        item["stratum"] = (
            "truth",
            doc_group(tags.path_doc_class),
            FORM_GROUPS[tags.rule_form],
            "-",
        )

    cases = sorted(sample, key=lambda u: (u["stratum"], u["citation"])) + sorted(
        truth, key=lambda t: t["citation"]
    )
    header = [
        f"# {args.suite_name} — proposed frozen US suite for the EncodeBench",
        "# encoder-version track (encoder A vs B, same model, same units).",
        "#",
        "# PROPOSAL, NOT RUN. Generated by scripts/select_encodebench_suite.py",
        f"# (selector v{SELECTOR_VERSION}, seed {args.seed}, inputs sha256/16:",
        f"# inventory {digests['inventory']}, risk {digests['risk_index']},",
        f"# truth {digests['truth_candidates']}, verdicts "
        f"{digests.get('truth_verdicts', 'none')}). Do not edit cases by hand: a case",
        "# edit changes case identity and starts a new board; re-run the selector.",
        "#",
        f"# {len(sample)} sampled units: never-tried inventory units, stratified by",
        "# program family x document group x rule-form group x furniture-risk",
        f"# group (one per stratum of >= {args.floor_min_size} units, then proportional; at most",
        f"# {args.per_document_cap} per document). {len(truth)} truth units: landed modules with",
        "# a decided comparable oracle class whose every decided comparable output",
        "# agrees with the pinned PolicyEngine (first eligible in seeded order, at",
        f"# most {args.per_jurisdiction_cap} per jurisdiction; a disagreeing or uncompared candidate is",
        "# skipped). A truth unit's metric: the re-encode reproduces the landed",
        "# module's compared outputs (truth source a).",
        "#",
        "# Every case runs cold (no target module in context) with the complete-",
        "# source-unit contract, like the landing queue. Rate gates are 0.0: this",
        "# suite measures, it gates nothing. Suite citations are held out of the",
        "# landing queue: benchmarks/encodebench_us_v0.holdout.txt.",
        "#",
        "# Stratum table (stratum: drawn / available):",
    ]
    for stratum in sorted(by_stratum):
        drawn = sum(1 for u in sample if u["stratum"] == stratum)
        header.append(f"#   {'/'.join(stratum)}: {drawn} / {len(by_stratum[stratum])}")
    lines = header + [
        f"name: {yaml_text(args.suite_name)}",
        "runners:",
        f"  - {yaml_text(args.runner)}",
        "mode: cold",
        "gates:",
        f"  min_cases: {len(cases)}",
        "  min_success_rate: 0.0",
        "  min_compile_pass_rate: 0.0",
        "  min_ci_pass_rate: 0.0",
        "  min_zero_ungrounded_rate: 0.0",
        "  min_generalist_review_pass_rate: 0.0",
        "cases:",
    ]
    for case in cases:
        lines.append(
            f"  # {'/'.join(case['stratum'])}"
            + (f"; rule form {case['rule_form']}" if "rule_form" in case else "")
        )
        lines.append("  - kind: source")
        lines.append(f"    name: {json.dumps(case_name(case['citation']))}")
        lines.append(f"    corpus_citation_path: {json.dumps(case['citation'])}")
        lines.append("    require_complete_source_unit: true")
    args.manifest_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    args.holdout_out.write_text(
        "".join(
            f"{case['citation']}\n"
            for case in sorted(cases, key=lambda c: c["citation"])
        ),
        encoding="utf-8",
    )
    if args.strata_out:
        args.strata_out.write_text(
            json.dumps(
                {
                    "seed": args.seed,
                    "inputs": digests,
                    "strata": [
                        {
                            "stratum": list(stratum),
                            "available": len(by_stratum[stratum]),
                            "allocated": allocation[stratum],
                            "drawn": sum(1 for u in sample if u["stratum"] == stratum),
                        }
                        for stratum in sorted(by_stratum)
                    ],
                    "truth_candidates": len(truth_pool),
                    "truth_with_text": len(truth_ready),
                    "truth_drawn": len(truth),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(
        json.dumps(
            {
                "untried": len(untried),
                "with_text": len(units),
                "strata": len(by_stratum),
                "sampled": len(sample),
                "truth": len(truth),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
