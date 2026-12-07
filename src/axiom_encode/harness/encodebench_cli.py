"""EncodeBench encoder-track commands (no model call, no network).

    python -m axiom_encode.harness.encodebench_cli facts ...
    python -m axiom_encode.harness.encodebench_cli report ...
    python -m axiom_encode.harness.encodebench_cli encoder-track ...

``facts`` builds the fact table (JSON lines) from queue ``results.jsonl``
files, ``eval-suite`` outputs and/or local A/B attempt record files. ``report`` cuts it into sliced tables
and one ``/ops`` summary row. ``encoder-track`` pairs two encoder arms of one
suite, from ``eval-suite`` outputs or (``--input local``) from local A/B
attempt records. These commands live outside ``axiom-encode``'s ``cli.py`` on purpose;
they read local files and write only the paths given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from axiom_encode.harness.encodebench_encoder_track import (
    fold_encoder_track,
    render_encoder_track_markdown,
)
from axiom_encode.harness.encodebench_facts import (
    eval_suite_facts,
    join_oracle_classes,
    join_record_review,
    load_admitted_eval_suites,
    queue_fact,
    read_queue_records,
)
from axiom_encode.harness.encodebench_local_ab import (
    fold_local_encoder_track,
    local_attempt_facts,
    read_local_runs,
    site_run_record,
)
from axiom_encode.harness.encodebench_report import (
    DEFAULT_MIN_N,
    ops_summary_row,
    render_rate_table,
    render_stage_table,
    require_unpooled_evidence,
    slice_rates,
    stage_fail_rates,
    stage_shares,
)
from axiom_encode.harness.encodebench_tags import UnitTags, compute_tags
from axiom_encode.harness.eval_board import EvalBoardError


def load_corpus_texts(provisions_dir: Path, wanted: Iterable[str]) -> dict[str, str]:
    """Body text of the wanted citation paths from a corpus provisions tree."""
    remaining = set(wanted)
    texts: dict[str, str] = {}
    if not remaining:
        return texts
    for path in sorted(Path(provisions_dir).rglob("*.jsonl")):
        with path.open(encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if '"citation_path"' not in line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                citation = row.get("citation_path")
                body = row.get("body")
                if citation in remaining and isinstance(body, str):
                    texts[citation] = body
                    remaining.discard(citation)
        if not remaining:
            break
    return texts


def _read_json(path: Path | None) -> Any:
    if path is None:
        return None
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _programs_for(
    index: Mapping[str, Sequence[str]] | None, citation: str
) -> list[str]:
    if not index:
        return []
    probe = citation
    while probe:
        if probe in index:
            return list(index[probe])
        if "/" not in probe:
            break
        probe = probe.rsplit("/", 1)[0]
    return []


def _tagger(
    texts: Mapping[str, str],
    programs: Mapping[str, Sequence[str]] | None,
    risks: Mapping[str, int] | None,
):
    def tag(citation: str, record: Mapping[str, Any]) -> UnitTags:
        target = record.get("target_exists_in_policy_repo")
        return compute_tags(
            citation,
            texts.get(citation),
            programs=_programs_for(programs, citation),
            furniture_risk=(risks or {}).get(citation),
            target_exists=target if isinstance(target, bool) else None,
        )

    return tag


def cmd_facts(args: argparse.Namespace) -> int:
    notes: list[dict[str, Any]] = []
    records = read_queue_records(args.queue_results or [], notes=notes)
    payloads = load_admitted_eval_suites(
        args.eval_suite or [], allow_partial=args.allow_partial
    )
    local_runs = read_local_runs(args.local_attempts or [])
    if local_runs and (records or payloads):
        raise ValueError(
            "Local A/B attempt records are unsigned; build their fact table "
            "apart from queue or eval-suite inputs (never pooled)"
        )
    wanted = {str(r.get("citation")) for r in records}
    for run in local_runs:
        wanted.update(r["unit"]["citation"] for r in run.records)
    for _source, payload in payloads:
        wanted.update(str(r.get("citation")) for r in payload.get("results") or [])
    texts = (
        load_corpus_texts(args.corpus_provisions, wanted)
        if args.corpus_provisions
        else {}
    )
    tag = _tagger(texts, _read_json(args.programs_index), _read_json(args.risk_index))
    rows = [queue_fact(r, tag(str(r.get("citation")), r)) for r in records]
    for source, payload in payloads:
        rows.extend(eval_suite_facts(payload, tag, run=source))
    for run in local_runs:
        rows.extend(local_attempt_facts(run, tag))
    reviews = _read_json(args.record_review) or []
    unjoined: list[Mapping[str, Any]] = []
    joined = join_record_review(rows, reviews, unjoined=unjoined)
    oracle = _read_json(args.oracle_classes) or {}
    joined_oracle = join_oracle_classes(rows, oracle)
    with Path(args.out).open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "rows": len(rows),
                "queue_notes_left_out": len(notes),
                "texts_found": len(texts),
                "texts_wanted": len(wanted),
                "record_review_joined": joined,
                "record_review_unjoined": len(unjoined),
                "oracle_joined": joined_oracle,
                "unmapped_rows": sum(1 for r in rows if r["unmapped_keys"]),
            }
        )
    )
    return 0


def read_facts(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def cmd_report(args: argparse.Namespace) -> int:
    rows = read_facts(args.facts)
    lines = [
        f"# EncodeBench report: {args.title}",
        "",
        f"Evidence: {', '.join(require_unpooled_evidence(rows)) or 'none'}",
        "",
    ]
    if args.preamble:
        lines += [Path(args.preamble).read_text(encoding="utf-8").rstrip(), ""]
    lines += render_rate_table(
        "Overall",
        (),
        slice_rates(rows, (), "gate_pass", min_n=args.min_n),
        metric="gate_pass",
    )
    lines += ["### Blocking stage fail rates (any finding, measured rows)", ""]
    lines += ["| stage | fail rate | n |", "|---|---|---|"]
    for cell in stage_fail_rates(rows, min_n=args.min_n):
        lines.append(f"| {cell.key[0]} | {cell.render()} | {cell.n} |")
    lines.append("")
    for spec in args.slice or []:
        keys = tuple(spec.split(","))
        lines += render_rate_table(
            f"Gate pass by {spec}",
            keys,
            slice_rates(rows, keys, "gate_pass", min_n=args.min_n),
            metric="gate_pass",
        )
        lines += render_stage_table(
            f"First failed stage by {spec}", keys, stage_shares(rows, keys)
        )
    for spec in args.review_slice or []:
        keys = tuple(spec.split(","))
        lines += render_rate_table(
            f"Record review pass by {spec}",
            keys,
            slice_rates(rows, keys, "record_review_pass", min_n=args.min_n),
            metric="record_review_pass",
        )
        lines += render_rate_table(
            f"Reviewer pass by {spec}",
            keys,
            slice_rates(rows, keys, "reviewer_pass", min_n=args.min_n),
            metric="reviewer_pass",
        )
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.ops_row:
        row = ops_summary_row(rows, suite=args.title, arm=args.arm, min_n=args.min_n)
        Path(args.ops_row).write_text(
            json.dumps(row, indent=2) + "\n", encoding="utf-8"
        )
    return 0


def cmd_encoder_track(args: argparse.Namespace) -> int:
    if args.input == "local":
        result = fold_local_encoder_track(
            args.baseline,
            args.treatment,
            runner=args.runner,
            allow_unrecorded_runner_binary=args.allow_unrecorded_runner_binary,
            allow_partial=args.allow_partial,
            suite_manifest=args.suite_manifest,
            allow_no_suite_manifest=args.no_suite_manifest,
        )
    else:
        if args.suite_manifest:
            raise ValueError("--suite-manifest applies to --input local only")
        result = fold_encoder_track(
            args.baseline,
            args.treatment,
            allow_partial=args.allow_partial,
            runner=args.runner,
            allow_unrecorded_runner_binary=args.allow_unrecorded_runner_binary,
        )
    if args.site_run_out:
        record = site_run_record(
            result,
            publish_local_unsigned=args.publish_local_unsigned,
            allow_no_suite_manifest=args.no_suite_manifest,
        )
        Path(args.site_run_out).write_text(
            json.dumps(record, indent=2) + "\n", encoding="utf-8"
        )
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(result.to_json(), indent=2) + "\n", encoding="utf-8"
        )
    markdown = render_encoder_track_markdown(result)
    if args.markdown_out:
        Path(args.markdown_out).write_text(markdown, encoding="utf-8")
    print(markdown, end="")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m axiom_encode.harness.encodebench_cli",
        description="EncodeBench encoder track: fact table, sliced report, encoder A/B.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    facts = sub.add_parser("facts", help="build the fact table (JSON lines)")
    facts.add_argument(
        "--queue-results", nargs="*", type=Path, help="queue results.jsonl files"
    )
    facts.add_argument("--eval-suite", nargs="*", type=Path, help="eval-suite outputs")
    facts.add_argument(
        "--local-attempts",
        nargs="*",
        type=Path,
        help="local A/B attempt record files (one run of one arm each; unsigned)",
    )
    facts.add_argument(
        "--corpus-provisions", type=Path, help="corpus provisions tree (read-only)"
    )
    facts.add_argument(
        "--programs-index", type=Path, help="JSON {citation or document: [program ids]}"
    )
    facts.add_argument(
        "--risk-index", type=Path, help="JSON {citation: furniture risk}"
    )
    facts.add_argument(
        "--record-review", type=Path, help="JSON [{unit, run, attempt?, verdict}]"
    )
    facts.add_argument("--oracle-classes", type=Path, help="JSON {unit: oracle class}")
    facts.add_argument(
        "--allow-partial",
        action="store_true",
        help="admit incomplete eval-suite runs (as eval-board --allow-partial)",
    )
    facts.add_argument("--out", type=Path, required=True)
    facts.set_defaults(func=cmd_facts)

    report = sub.add_parser("report", help="sliced report over a fact table")
    report.add_argument("--facts", type=Path, required=True)
    report.add_argument("--title", default="EncodeBench")
    report.add_argument("--arm", default="all")
    report.add_argument("--preamble", type=Path, help="markdown placed under the title")
    report.add_argument("--slice", action="append", help="comma-separated fact columns")
    report.add_argument(
        "--review-slice", action="append", help="slices for review verdicts"
    )
    report.add_argument("--min-n", type=int, default=DEFAULT_MIN_N)
    report.add_argument("--out", type=Path, required=True)
    report.add_argument("--ops-row", type=Path, help="write the /ops summary row JSON")
    report.set_defaults(func=cmd_report)

    track = sub.add_parser("encoder-track", help="pair two encoder arms of one suite")
    track.add_argument(
        "--input",
        choices=("eval-suite", "local"),
        default="eval-suite",
        help="eval-suite outputs (signed) or local A/B attempt record files "
        "(unsigned; the result carries evidence: local-unsigned)",
    )
    track.add_argument("--baseline", nargs="+", type=Path, required=True)
    track.add_argument("--treatment", nargs="+", type=Path, required=True)
    track.add_argument("--allow-partial", action="store_true")
    track.add_argument(
        "--runner", help="runner to compare when the suite declares several"
    )
    track.add_argument(
        "--allow-unrecorded-runner-binary",
        action="store_true",
        help="fold although a local CLI binary is not recorded (listed as unverified)",
    )
    track.add_argument(
        "--suite-manifest",
        type=Path,
        help="(--input local) suite manifest: its bytes must match the records' "
        "digest and its cases the records' units",
    )
    track.add_argument(
        "--no-suite-manifest",
        action="store_true",
        help="(--input local) fold without --suite-manifest; the headline says "
        "the units are unchecked",
    )
    track.add_argument("--json-out", type=Path)
    track.add_argument(
        "--site-run-out", type=Path, help="write the public-board run file"
    )
    track.add_argument(
        "--publish-local-unsigned",
        action="store_true",
        help="allow a local-unsigned run in the public-board run file, labelled "
        "as a local run (default off: refused)",
    )
    track.add_argument("--markdown-out", type=Path)
    track.set_defaults(func=cmd_encoder_track)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (EvalBoardError, ValueError, OSError) as exc:
        print(f"encodebench: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
