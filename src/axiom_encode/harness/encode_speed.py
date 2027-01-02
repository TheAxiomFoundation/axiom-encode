"""Encoder time per provision, from local bulk-runner attempt records.

Reads ``axiom-encode-bulk/attempt/v1`` records (``results.jsonl`` of the local
serial or parallel bulk runner), keeps the ones that carry the per-stage
split (``stage_seconds``), and reports wall time per attempt and per unit by
stratum: complexity band x jurisdiction level x source type.

One unit is one corpus row (``citation``), the same unit the corpus counts as
a provision. No model is called. Every number is computed from the records
and the stored source text; nothing is estimated here.

Complexity band
---------------
Points from the source text only, so the band of a row that was never encoded
can be computed the same way:

* size: under 800 characters 0, under 2,000 1, else 2;
* conditions: condition cues (``if``, ``unless``, ``except``, ``only if``,
  ``at least``, ``more than``, ...) plus list items; 0-2 is 0, 3-6 is 1, else 2;
* cross-references to other provisions (EncodeBench ``xrefs``): 0-1 is 0,
  2-3 is 1, else 2;
* table-shaped text (EncodeBench ``table_shaped``): 2.

0-1 points is ``simple``, 2-3 ``medium``, 4 or more ``complex``. The rules and
imports of the produced module are reported next to the band as a check that
the band tracks the encoded size; they are not inputs to it.

Usage::

    python -m axiom_encode.harness.encode_speed \\
        --results ~/axiom-encode-bulk/runs/*/results.jsonl \\
        --json-out speed.json --markdown-out speed.md
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from axiom_encode.harness.encodebench_facts import (
    queue_outcome_class,
    read_queue_records,
)
from axiom_encode.harness.encodebench_tags import compute_tags

SPEED_SCHEMA = "axiom-encode/encode-speed/v1"

MODEL_STAGES = ("model_call", "review_model_call")
VALIDATION_STAGES = ("candidate_validation", "artifact_repair")
ACCEPTED = "clean_candidate"
NO_MODULE = frozenset({"deferred_module", "deferred_only", "non_computational"})

GUIDANCE_CLASSES = frozenset({"guidance", "policy", "form", "rulemaking"})
SOURCE_TYPES = ("statute", "regulation", "manual", "guidance")
LEVELS = ("federal", "state", "local")
BANDS = ("simple", "medium", "complex")

_CONDITION = re.compile(
    r"\b(?:if|unless|except|provided that|only if|whether|when|where|"
    r"at least|more than|less than|exceeds?|not (?:to )?exceed|or more|or less|"
    r"up to|minimum|maximum|but not)\b",
    re.IGNORECASE,
)
_LIST_ITEM = re.compile(
    r"^\s*(?:[•\-\*·]|\(?[0-9]{1,2}[.)]|\(?[a-zA-Z][.)]|\([ivx]{1,4}\))\s+\S",
    re.MULTILINE,
)


def level_of(citation: str) -> str:
    """``federal`` (``us/``), ``state`` (``us-xx/``), ``local`` or ``other``."""
    head = citation.split("/", 1)[0]
    if head == "us":
        return "federal"
    parts = head.split("-")
    if parts[0] != "us":
        return "other"
    if len(parts) == 2 and len(parts[1]) == 2:
        return "state"
    return "local"


def source_type_of(citation: str) -> str:
    parts = citation.split("/")
    kind = parts[1] if len(parts) > 1 else ""
    if kind in ("statute", "regulation", "manual"):
        return kind
    if kind in GUIDANCE_CLASSES:
        return "guidance"
    return "other"


def condition_count(text: str) -> int:
    return len(_CONDITION.findall(text)) + len(_LIST_ITEM.findall(text))


def _points(value: int, low: int, high: int) -> int:
    if value <= low:
        return 0
    if value <= high:
        return 1
    return 2


def complexity(citation: str, text: str | None, chars: int | None) -> dict[str, Any]:
    """Source-side complexity inputs, points and band of one row."""
    if text is None:
        size = chars or 0
        points = 0 if size < 800 else 1 if size < 2000 else 2
        return {
            "chars": chars,
            "conditions": None,
            "xrefs": None,
            "table_shaped": None,
            "points": points,
            "band": "unknown" if chars is None else _band(points),
            "text_available": False,
        }
    tags = compute_tags(citation, text, with_obligations=False)
    size = len(text)
    conditions = condition_count(text)
    xrefs = tags.xrefs or 0
    points = (
        (0 if size < 800 else 1 if size < 2000 else 2)
        + _points(conditions, 2, 6)
        + _points(xrefs, 1, 3)
        + (2 if tags.table_shaped else 0)
    )
    return {
        "chars": size,
        "conditions": conditions,
        "xrefs": xrefs,
        "table_shaped": bool(tags.table_shaped),
        "points": points,
        "band": _band(points),
        "text_available": True,
    }


def _band(points: int) -> str:
    if points <= 1:
        return "simple"
    if points <= 3:
        return "medium"
    return "complex"


def module_shape(path: Path) -> tuple[int | None, int | None]:
    """(rules, imports) of a candidate RuleSpec file, by top-level list items."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None, None
    counts = {"rules": 0, "imports": 0}
    section: str | None = None
    for line in lines:
        if line and not line.startswith((" ", "-", "#")):
            key = line.split(":", 1)[0].strip()
            section = key if key in counts else None
            continue
        if section and re.match(r"^(?:  )?- ", line):
            counts[section] += 1
    return counts["rules"], counts["imports"]


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def _read_text(record: Mapping[str, Any]) -> str | None:
    attempt_dir = record.get("attempt_dir")
    if not attempt_dir:
        return None
    path = Path(attempt_dir) / "evidence" / "source" / "source.txt"
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None


def attempt_row(
    record: Mapping[str, Any], *, text: str | None, read_candidate: bool = True
) -> dict[str, Any]:
    stages = record.get("stage_seconds") or {}
    citation = str(record["citation"])
    wall = float(record.get("wall_s") or 0.0)
    model = sum(float(stages.get(name) or 0.0) for name in MODEL_STAGES)
    validation = sum(float(stages.get(name) or 0.0) for name in VALIDATION_STAGES)
    rules = imports = None
    candidate = record.get("candidate_path")
    if read_candidate and candidate and record.get("outcome") == ACCEPTED:
        rules, imports = module_shape(Path(candidate))
    row = {
        "citation": citation,
        "run": record.get("run_name"),
        "attempt": record.get("attempt"),
        "encoder_version": record.get("encoder_version"),
        "model": record.get("model"),
        "outcome": record.get("outcome"),
        "outcome_class": queue_outcome_class(record),
        "reviewer": record.get("generalist_review"),
        "started": record.get("started_utc"),
        "ended": record.get("ended_utc"),
        "wall_s": wall,
        "model_s": model,
        "validation_s": validation,
        "overhead_s": max(wall - model - validation, 0.0),
        "input_tokens": record.get("input_tokens"),
        "cache_read_tokens": record.get("cache_read_tokens"),
        "output_tokens": record.get("output_tokens"),
        "level": level_of(citation),
        "source_type": source_type_of(citation),
        "rules": rules,
        "imports": imports,
    }
    row.update(complexity(citation, text, record.get("source_chars")))
    return row


def load_rows(
    paths: Iterable[Path],
    *,
    require_stages: bool = True,
    read_text: bool = True,
) -> list[dict[str, Any]]:
    rows = []
    for record in read_queue_records(paths):
        if require_stages and not record.get("stage_seconds"):
            continue
        if record.get("wall_s") is None or not record.get("citation"):
            continue
        text = _read_text(record) if read_text else None
        rows.append(attempt_row(record, text=text, read_candidate=read_text))
    return rows


def unit_journeys(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One entry per unit: its encoder attempts in time order, up to and
    including the first accepted one. Infra attempts are counted apart."""
    by_unit: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        by_unit[row["citation"]].append(row)
    journeys = []
    for citation, attempts in by_unit.items():
        attempts.sort(key=lambda r: r.get("started") or "")
        model_attempts = []
        infra_s = 0.0
        for row in attempts:
            if row["outcome_class"] != "attempt":
                infra_s += row["wall_s"]
                continue
            model_attempts.append(row)
            if row["outcome"] == ACCEPTED:
                break
        if not model_attempts:
            continue
        first, last = model_attempts[0], model_attempts[-1]
        journeys.append(
            {
                "citation": citation,
                "level": first["level"],
                "source_type": first["source_type"],
                "band": first["band"],
                "attempts": len(model_attempts),
                "wall_s": sum(r["wall_s"] for r in model_attempts),
                "model_s": sum(r["model_s"] for r in model_attempts),
                "retry_s": sum(r["wall_s"] for r in model_attempts[1:]),
                "infra_s": infra_s,
                "first_outcome": first["outcome"],
                "final_outcome": last["outcome"],
                "accepted": last["outcome"] == ACCEPTED,
                "no_module": last["outcome"] in NO_MODULE,
                "reviewer_yes": last["outcome"] == ACCEPTED
                and last.get("reviewer") == "yes",
                "rules": last.get("rules"),
                "imports": last.get("imports"),
            }
        )
    return journeys


def busy_seconds(rows: Sequence[Mapping[str, Any]]) -> float:
    """Seconds in which at least one attempt was running (union of intervals)."""
    spans = []
    for row in rows:
        start, end = _parse_time(row.get("started")), _parse_time(row.get("ended"))
        if start and end and end > start:
            spans.append((start.timestamp(), end.timestamp()))
    spans.sort()
    total = 0.0
    cur_start = cur_end = None
    for start, end in spans:
        if cur_end is None or start > cur_end:
            if cur_end is not None:
                total += cur_end - cur_start
            cur_start, cur_end = start, end
        else:
            cur_end = max(cur_end, end)
    if cur_end is not None:
        total += cur_end - cur_start
    return total


def _quantile(values: Sequence[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(int(round(q * (len(ordered) - 1))), len(ordered) - 1)
    return ordered[index]


def _dist(values: Sequence[float]) -> dict[str, Any]:
    values = [v for v in values if v is not None]
    return {
        "n": len(values),
        "median": statistics.median(values) if values else None,
        "p10": _quantile(values, 0.10),
        "p90": _quantile(values, 0.90),
    }


def stratum_stats(
    attempts: Sequence[Mapping[str, Any]], journeys: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    model_attempts = [r for r in attempts if r["outcome_class"] == "attempt"]
    accepted = [j for j in journeys if j["accepted"]]
    total_wall = sum(j["wall_s"] for j in journeys)
    first_pass = sum(1 for j in journeys if j["first_outcome"] == ACCEPTED)
    return {
        "attempts": len(model_attempts),
        "units": len(journeys),
        "accepted_units": len(accepted),
        "no_module_units": sum(1 for j in journeys if j["no_module"]),
        "first_pass_rate": first_pass / len(journeys) if journeys else None,
        "final_accept_rate": len(accepted) / len(journeys) if journeys else None,
        "reviewer_yes_rate": (
            sum(1 for j in accepted if j["reviewer_yes"]) / len(accepted)
            if accepted
            else None
        ),
        "attempt_wall_s": _dist([r["wall_s"] for r in model_attempts]),
        "attempt_model_s": _dist([r["model_s"] for r in model_attempts]),
        "attempt_validation_s": _dist([r["validation_s"] for r in model_attempts]),
        "unit_wall_s": _dist([j["wall_s"] for j in journeys]),
        "accepted_unit_wall_s": _dist([j["wall_s"] for j in accepted]),
        "attempts_per_unit": _dist([j["attempts"] for j in journeys]),
        "retry_share": (
            sum(j["retry_s"] for j in journeys) / total_wall if total_wall else None
        ),
        "model_share": (
            sum(j["model_s"] for j in journeys) / total_wall if total_wall else None
        ),
        "wall_s_per_unit": total_wall / len(journeys) if journeys else None,
        "wall_s_per_accepted_unit": total_wall / len(accepted) if accepted else None,
        "rules_per_module": _dist([j["rules"] for j in accepted]),
        "imports_per_module": _dist([j["imports"] for j in accepted]),
    }


def build_report(
    rows: Sequence[Mapping[str, Any]],
    *,
    keys: Sequence[str] = ("band", "level", "source_type"),
) -> dict[str, Any]:
    journeys = unit_journeys(rows)
    model_rows = [r for r in rows if r["outcome_class"] == "attempt"]
    busy = busy_seconds(rows)
    serial_wall = sum(r["wall_s"] for r in rows)
    report: dict[str, Any] = {
        "schema": SPEED_SCHEMA,
        "records": len(rows),
        "infra_records": len(rows) - len(model_rows),
        "infra_wall_s": serial_wall - sum(r["wall_s"] for r in model_rows),
        "encoder_versions": sorted({str(r["encoder_version"]) for r in rows}),
        "models": sorted({str(r["model"]) for r in rows}),
        "first_started": min(
            (r["started"] for r in rows if r["started"]), default=None
        ),
        "last_ended": max((r["ended"] for r in rows if r["ended"]), default=None),
        "busy_s": busy,
        "serial_wall_s": serial_wall,
        "mean_concurrency": serial_wall / busy if busy else None,
        "overall": stratum_stats(rows, journeys),
        "by": {},
    }
    groupings: list[tuple[str, ...]] = [(key,) for key in keys]
    groupings.append(tuple(keys))
    for group in groupings:
        cells_a: dict[tuple, list] = defaultdict(list)
        cells_j: dict[tuple, list] = defaultdict(list)
        for row in rows:
            cells_a[tuple(row[k] for k in group)].append(row)
        for journey in journeys:
            cells_j[tuple(journey[k] for k in group)].append(journey)
        report["by"]["x".join(group)] = [
            {
                "key": dict(zip(group, cell)),
                **stratum_stats(cells_a[cell], cells_j[cell]),
            }
            for cell in sorted(set(cells_a) | set(cells_j), key=str)
        ]
    return report


def _fmt_s(value: float | None) -> str:
    if value is None:
        return "–"
    if value >= 600:
        return f"{value / 60:.0f} min"
    if value >= 60:
        return f"{value / 60:.1f} min"
    return f"{value:.0f} s"


def _fmt_pct(value: float | None) -> str:
    return "–" if value is None else f"{100 * value:.0f}%"


def render_markdown(report: Mapping[str, Any], *, min_n: int = 20) -> str:
    lines = [
        "# Encoder time per provision",
        "",
        f"Records: {report['records']} attempts ({report['infra_records']} infra), "
        f"{report['first_started']} to {report['last_ended']}; encoder versions "
        f"{', '.join(report['encoder_versions'])}; models {', '.join(report['models'])}.",
        f"Mean concurrency {report['mean_concurrency']:.2f} "
        f"(serial attempt time / busy time).",
        "",
        "| Stratum | Units | Attempts | First pass | Accepted | Attempt wall (median, p10-p90) "
        "| Model time per attempt | Encoder time per unit | Per accepted unit | Retry share |",
        "|---|---:|---:|---:|---:|---|---:|---:|---:|---:|",
    ]
    for name, cells in report["by"].items():
        for cell in cells:
            label = " / ".join(str(v) for v in cell["key"].values())
            thin = " (thin)" if cell["units"] < min_n else ""
            wall = cell["attempt_wall_s"]
            lines.append(
                f"| {name}: {label}{thin} | {cell['units']} | {cell['attempts']} | "
                f"{_fmt_pct(cell['first_pass_rate'])} | {_fmt_pct(cell['final_accept_rate'])} | "
                f"{_fmt_s(wall['median'])} ({_fmt_s(wall['p10'])}-{_fmt_s(wall['p90'])}) | "
                f"{_fmt_s(cell['attempt_model_s']['median'])} | "
                f"{_fmt_s(cell['wall_s_per_unit'])} | "
                f"{_fmt_s(cell['wall_s_per_accepted_unit'])} | "
                f"{_fmt_pct(cell['retry_share'])} |"
            )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--results", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--since", help="keep attempts started on or after this ISO date"
    )
    parser.add_argument(
        "--include-unstaged",
        action="store_true",
        help="also keep records without stage_seconds",
    )
    parser.add_argument("--min-n", type=int, default=20)
    parser.add_argument("--rows-out", type=Path, help="write one JSON line per attempt")
    parser.add_argument("--json-out", type=Path)
    parser.add_argument("--markdown-out", type=Path)
    args = parser.parse_args(argv)
    rows = load_rows(args.results, require_stages=not args.include_unstaged)
    if args.since:
        rows = [r for r in rows if (r["started"] or "") >= args.since]
    if not rows:
        print("no attempt records matched", file=sys.stderr)
        return 1
    report = build_report(rows)
    if args.rows_out:
        with args.rows_out.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    markdown = render_markdown(report, min_n=args.min_n)
    if args.markdown_out:
        args.markdown_out.write_text(markdown, encoding="utf-8")
    else:
        print(markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
