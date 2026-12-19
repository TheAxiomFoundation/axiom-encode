"""``python -m axiom_encode.delivery``: project, backtest, compare. Read-only."""

from __future__ import annotations

import argparse
import glob
import json
import random
import subprocess
import sys
from datetime import UTC, date, datetime
from pathlib import Path

from .attempts import outcomes_of, read_attempts
from .backtest import backtest
from .compare import compare_versions, load_reference_mix
from .config import load_config
from .landings import REPLAY_VERSION, DoneEvent, replay_done_events
from .projection import first_event_time, project_milestone, project_scope
from .scope import apply_checklist, load_corpus_units, program_scopes

EVENTS_CACHE_SCHEMA = "axiom-encode/delivery-done-events/v1"


def _resolve(repo: str, ref: str) -> tuple[str, datetime]:
    sha = subprocess.run(
        ["git", "-C", repo, "rev-parse", ref],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    epoch = subprocess.run(
        ["git", "-C", repo, "show", "-s", "--format=%ct", sha],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    return sha, datetime.fromtimestamp(int(epoch), tz=UTC)


def _events(args: argparse.Namespace) -> tuple[list[DoneEvent], str, datetime]:
    sha, head_time = _resolve(args.rulespec, args.rulespec_ref)
    cache = Path(args.events_cache) if args.events_cache else None
    if cache and cache.exists():
        document = json.loads(cache.read_text(encoding="utf-8"))
        if (
            document.get("schema") == EVENTS_CACHE_SCHEMA
            and document.get("ref") == sha
            and document.get("replay_version") == REPLAY_VERSION
        ):
            events = [
                DoneEvent(datetime.fromisoformat(e[0]), e[1], int(e[2]), e[3])
                for e in document["events"]
            ]
            events.sort(key=lambda event: event.at)
            return events, sha, head_time
    events = replay_done_events(args.rulespec, sha)
    if cache:
        cache.write_text(
            json.dumps(
                {
                    "schema": EVENTS_CACHE_SCHEMA,
                    "ref": sha,
                    "replay_version": REPLAY_VERSION,
                    "events": [
                        [e.at.isoformat(), e.citation, e.delta, e.commit]
                        for e in events
                    ],
                }
            ),
            encoding="utf-8",
        )
    return events, sha, head_time


def _when(text: str | None, default: datetime) -> datetime:
    if not text:
        return default
    if len(text) == 10:
        day = date.fromisoformat(text)
        return datetime(day.year, day.month, day.day, tzinfo=UTC)
    parsed = datetime.fromisoformat(text)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _write(
    document: dict, json_out: str | None, markdown: str, markdown_out: str | None
) -> None:
    if json_out:
        Path(json_out).write_text(
            json.dumps(document, indent=2) + "\n", encoding="utf-8"
        )
    if markdown_out:
        Path(markdown_out).write_text(markdown, encoding="utf-8")
    if not json_out and not markdown_out:
        sys.stdout.write(markdown)


def _cell(result: dict) -> str:
    if result.get("status") == "date":
        text = f"P50 {result['p50']}, P80 {result['p80']}"
        if "on_time_share" in result:
            text += f" (on time in {result['on_time_share']:.0%})"
        if result.get("gate"):
            text += f" [diagnostic: {result['gate']}]"
        return text
    text = f"no date: {result.get('reason', '')}"
    if "ingested_part" in result:
        text += f"; ingested part {_cell(result['ingested_part'])}"
    return text


def cmd_project(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    events, sha, head_time = _events(args)
    at = _when(args.at, head_time)
    corpus = load_corpus_units(args.corpus_units, args.corpus_release)
    scopes = program_scopes(config.programs, args.corpus_repo, corpus, at)
    checklists = []
    for value in args.checklist or []:
        program, sep, path = value.partition("=")
        if not sep or program not in scopes:
            raise SystemExit(
                f"--checklist: expected PROGRAM=PATH with a configured program, got {value!r}"
            )
        card = json.loads(Path(path).read_text(encoding="utf-8"))
        try:
            apply_checklist(scopes[program], card)
        except ValueError as error:
            raise SystemExit(f"--checklist: {error}") from error
        checklists.append(
            {
                "program": program,
                "checklist_program": card.get("program"),
                "rulespec_ref": card.get("rulespec_ref"),
                "corpus_release": card.get("corpus_release"),
            }
        )
    rng = random.Random(args.seed)
    start = first_event_time(events)
    enforce = not args.diagnostic
    programs = [
        project_scope(
            config,
            scopes[p.id],
            events,
            at,
            start,
            rng=rng,
            simulations=args.simulations,
            enforce_minimums=enforce,
        )
        for p in config.programs
    ]
    milestones = [
        project_milestone(
            config,
            m,
            scopes,
            events,
            at,
            start,
            rng=rng,
            simulations=args.simulations,
            enforce_minimums=enforce,
        )
        for m in config.milestones
    ]
    document = {
        "schema": "axiom-encode/delivery-projection/v1",
        "as_of": at.isoformat(),
        "rulespec_ref": sha,
        "corpus_units_release": corpus.release,
        "minimums_enforced": enforce,
        "checklists": checklists,
        "programs": programs,
        "milestones": milestones,
    }
    lines = [f"# Delivery projection, as of {at.date().isoformat()}", ""]
    if not enforce:
        lines += [
            "Minimums off (diagnostic): dates below the minimums are shown, marked.",
            "",
        ]
    lines += ["| Milestone | Due | Stage date | Landed part |", "|---|---|---|---|"]
    for m in milestones:
        stage = _cell(m["stage_date"]) if m["stage_date"] else "-"
        lines.append(
            f"| {m['milestone']} ({m['firmness']}) | {m['due']} | {stage} | {_cell(m['landed_part'])} |"
        )
    lines += [
        "",
        "| Program | Scope units | Done | Not ingested | Landed |",
        "|---|---|---|---|---|",
    ]
    for p in programs:
        s = p["scope"]
        lines.append(
            f"| {p['program']} | {s['units']} | {s['done']} | {s['documents_not_ingested']} | {_cell(p['landed'])} |"
        )
    _write(document, args.json_out, "\n".join(lines) + "\n", args.markdown_out)
    return 0


def cmd_backtest(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    events, sha, head_time = _events(args)
    horizon = _when(args.horizon, head_time)
    corpus = load_corpus_units(args.corpus_units, args.corpus_release)
    scopes_by_cutoff = {}
    for text in args.cutoff:
        cutoff = _when(text, head_time)
        scopes_by_cutoff[cutoff] = program_scopes(
            config.programs, args.corpus_repo, corpus, cutoff
        )
    report = backtest(
        config,
        scopes_by_cutoff,
        events,
        horizon,
        first_event_time(events),
        seed=args.seed,
        simulations=args.simulations,
    )
    report["rulespec_ref"] = sha
    report["corpus_units_release"] = corpus.release
    report["scope_basis"] = (
        "bundle membership at each cutoff; corpus rows of one release"
        f" ({corpus.release}), so units ingested after a cutoff are in its scope"
    )
    lines = [f"# Backtest (latest data {horizon.date().isoformat()})", ""]
    lines += [f"Scope: {report['scope_basis']}.", ""]
    lines += [
        "| Cutoff | Scored to | Cells | n | In P10-P90 (all / band with width) | Moved: in band | Model CRPS | Baseline abs. error | Model beats baseline | Landed: actual / model P50 / baseline | Would show no date |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for s in report["summary"]:
        wide = s["in_band_share_with_width"]
        wide_text = "-" if wide is None else f"{wide:.0%}"
        lines.append(
            f"| {s['cutoff']} | {s['scored_to']} | {s['cells']} | {s['n']} | {s['in_band_share']:.0%} / {wide_text} of {s['band_with_width']} | "
            f"{s['moved_in_band']} of {s['moved']} | {s['model_mean_crps']} | "
            f"{s['baseline_mean_abs_error']} | {'yes' if s['model_beats_baseline'] else 'no'} ({s['model_wins']} of {s['n']}) | "
            f"{s['actual_landed']} / {s['model_p50_landed']} / {s['baseline_landed']} | {s['gated_no_date']} |"
        )
    lines += [
        "",
        "| Cutoff | Program | Units | Done at cutoff | Actual | P10 | P50 | P90 | Baseline |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for c in report["cells"]:
        if c["layer"] == "all":
            lines.append(
                f"| {c['cutoff']} | {c['program']} | {c['units']} | {c['done_at_cutoff']} | {c['actual']} | "
                f"{c['p10']:.0f} | {c['p50']:.0f} | {c['p90']:.0f} | {c['baseline']:.0f} |"
            )
    _write(report, args.json_out, "\n".join(lines) + "\n", args.markdown_out)
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    paths = sorted({p for pattern in args.results for p in glob.glob(pattern)})
    outcomes = outcomes_of(read_attempts(paths))
    result = compare_versions(
        outcomes,
        args.versions[0],
        args.versions[1],
        load_reference_mix(args.reference_mix),
        min_attempts=int(config.minimums["cell_attempts"]),
        min_coverage=float(config.minimums["reference_mix_coverage"]),
    )
    if result["comparable"]:
        rates = result["standardized_pass_rate"]
        text = (
            f"standardized to {result['reference_mix']} (coverage {result['coverage']:.0%}): "
            + ", ".join(f"{v} {r:.1%}" for v, r in rates.items())
            + "\n"
        )
    else:
        text = result["reason"] + "\n"
    _write(result, args.json_out, text, None)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m axiom_encode.delivery", description=__doc__
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument(
            "--config", help="delivery targets file (default: the packaged one)"
        )
        p.add_argument("--rulespec", required=True, help="RuleSpec repository clone")
        p.add_argument("--rulespec-ref", default="origin/main")
        p.add_argument(
            "--corpus-repo", required=True, help="axiom-corpus clone (bundle history)"
        )
        p.add_argument(
            "--corpus-units", required=True, help="corpus rows (JSONL file or folder)"
        )
        p.add_argument(
            "--corpus-release", help="label of the corpus release the rows come from"
        )
        p.add_argument(
            "--events-cache", help="file to keep replayed events for the same ref"
        )
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--simulations", type=int, default=2000)
        p.add_argument("--json-out")
        p.add_argument("--markdown-out")

    project = sub.add_parser("project", help="P50/P80 dates per program and milestone")
    common(project)
    project.add_argument(
        "--at", help="as-of time (default: the RuleSpec ref's commit time)"
    )
    project.add_argument(
        "--checklist",
        action="append",
        help="PROGRAM=PATH of a program-checklist JSON; its layers replace the bundle scope",
    )
    project.add_argument(
        "--diagnostic",
        action="store_true",
        help="compute dates below the minimums, marked",
    )
    project.set_defaults(func=cmd_project)

    back = sub.add_parser("backtest", help="fit at past cutoffs and score")
    common(back)
    back.add_argument("--cutoff", action="append", required=True)
    back.add_argument(
        "--horizon", help="scoring time (default: the RuleSpec ref's commit time)"
    )
    back.set_defaults(func=cmd_backtest)

    compare = sub.add_parser(
        "compare", help="pass rates of two encoder versions on one reference mix"
    )
    compare.add_argument("--config")
    compare.add_argument(
        "--results", action="append", required=True, help="attempt record files (glob)"
    )
    compare.add_argument("--versions", nargs=2, required=True)
    compare.add_argument("--reference-mix", required=True)
    compare.add_argument("--json-out")
    compare.set_defaults(func=cmd_compare)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
