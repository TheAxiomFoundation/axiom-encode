"""Command surface: build suites, run judges, fold boards."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any, Optional

from axiom_encode.judges.client import DEFAULT_PROVISION_CHARS, truncate_provision

from . import DEFECT_KINDS, VARIANT_CONTROL, VARIANT_DEFECTIVE
from .agreement import AgreementError, compare_runs
from .board import (
    DEFAULT_FALSE_ALARM_CEILING,
    VerifierBoardError,
    board_to_json,
    fold_verifier_board,
    render_board_markdown,
    render_board_text,
)
from .breakdown import PROPERTIES, BreakdownError, breakdown
from .cases import CaseSuite, SuiteError
from .judges import make_runner
from .judges.referee import normalize_effort
from .mutator import MUTATOR_VERSION, audit_planted_edit
from .pricing import load_pricing, price_for
from .report import ReportError, current_block, load_board, render_block, splice
from .results import ResultsError, reassemble_results, run_suite
from .sources import encodings_db, eval_suite, real, synthetic


def _eprint(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _effort(value: str) -> Optional[str]:
    # argparse replaces a plain ValueError's text with its own.
    try:
        return normalize_effort(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def cmd_build_synthetic(args: argparse.Namespace) -> int:
    if bool(args.from_encodings_db) == bool(args.from_eval_suite):
        _eprint(
            "build-synthetic needs exactly one of --from-encodings-db / --from-eval-suite"
        )
        return 2
    corpus_release: Optional[str] = None
    if args.from_encodings_db:
        artifacts, identity = encodings_db.load_known_good(
            Path(args.from_encodings_db),
            generator_model=args.generator_model,
            citation_prefix=args.citation_prefix,
            max_artifact_chars=args.max_artifact_chars,
        )
        source_kind = "encodings_db"
    else:
        artifacts, identity = eval_suite.load_known_good(
            [Path(p) for p in args.from_eval_suite]
        )
        source_kind = "eval_suite"
        releases = identity.get("corpus_releases") or []
        corpus_release = releases[0] if len(releases) == 1 else None
    _eprint(f"known-good artifacts: {len(artifacts)} from {source_kind}")
    kinds = tuple(args.kinds) if args.kinds else DEFECT_KINDS
    suite, report = synthetic.build_synthetic_suite(
        artifacts,
        name=args.name,
        source_kind=source_kind,
        source_identity=identity,
        provision_chars=args.provision_chars,
        truncate=truncate_provision,
        per_kind=args.per_kind,
        seed=args.seed,
        kinds=kinds,
        corpus_release=corpus_release,
    )
    suite_path, manifest_path = suite.write(Path(args.out))
    _eprint(json.dumps(report, indent=1))
    _eprint(f"suite sha256 {suite.sha256}")
    _eprint(f"wrote {suite_path} and {manifest_path}")
    if report["short_of_quota"]:
        _eprint(f"warning: short of quota for {report['short_of_quota']}")
    return 0


def cmd_build_real(args: argparse.Namespace) -> int:
    suite, report = real.build_real_suite(
        Path(args.dir),
        provision_chars=args.provision_chars,
        truncate=truncate_provision,
        name=args.name,
        representatives_only=not args.all_family_members,
        triage_statuses=tuple(args.triage_status or ()),
        min_confidence=args.min_confidence,
        jurisdictions=tuple(args.jurisdiction or ()),
        judgeable_only=not args.include_not_judgeable,
    )
    suite_path, manifest_path = suite.write(Path(args.out))
    _eprint(json.dumps(report, indent=1))
    _eprint(json.dumps(suite.summary(), indent=1))
    for note in suite.notes:
        _eprint(f"note: {note}")
    _eprint(f"wrote {suite_path} and {manifest_path}")
    return 0


def cmd_filter_suite(args: argparse.Namespace) -> int:
    suite = CaseSuite.load(Path(args.suite))
    keep = tuple(args.keep_citation_prefix or ())
    drop = tuple(args.drop_citation_prefix or ())
    drop_pairs = set(args.drop_pair or ())
    max_chars = args.max_case_chars
    if not keep and not drop and not drop_pairs and max_chars is None:
        _eprint(
            "filter-suite needs --keep-citation-prefix, --drop-citation-prefix, "
            "--drop-pair and/or --max-case-chars"
        )
        return 2
    if max_chars is not None and max_chars < 1:
        _eprint("error: --max-case-chars must be at least 1")
        return 2
    sizes: dict[str, int] = {}
    for case in suite.cases:
        size = len(case.provision_text) + len(case.artifact_text)
        sizes[case.pair_id] = max(sizes.get(case.pair_id, 0), size)
    known_pairs = {case.pair_id for case in suite.cases}
    unknown = sorted(drop_pairs - known_pairs)
    if unknown:
        _eprint(f"error: --drop-pair names pairs not in the suite: {unknown}")
        return 2
    if drop_pairs and not args.reason:
        _eprint("error: --drop-pair needs --reason (recorded in the child suite)")
        return 2

    def keep_pair(case) -> bool:
        citation = case.citation
        if case.pair_id in drop_pairs:
            return False
        if max_chars is not None and sizes[case.pair_id] > max_chars:
            return False
        if keep and not citation.startswith(keep):
            return False
        return not (drop and citation.startswith(drop))

    child = suite.filtered(
        name=args.name,
        keep_pair=keep_pair,
        description={
            "keep_citation_prefix": list(keep),
            "drop_citation_prefix": list(drop),
            "drop_pairs": sorted(drop_pairs),
            "max_case_chars": max_chars,
            "reason": args.reason,
        },
    )
    suite_path, manifest_path = child.write(Path(args.out))
    _eprint(json.dumps(child.summary(), indent=1))
    dropped = child.source_identity["derived_from"]["dropped_pairs"]
    _eprint(f"dropped {len(dropped)} pair(s): {dropped}")
    _eprint(f"wrote {suite_path} and {manifest_path}")
    return 0


def cmd_audit_suite(args: argparse.Namespace) -> int:
    """Re-check every planted pair against this mutator version's guards."""

    suite = CaseSuite.load(Path(args.suite))
    if not suite.mutator_version:
        _eprint("error: audit-suite needs a synthetic suite (this one has no mutator)")
        return 2
    pairs: dict[str, dict[str, Any]] = {}
    for case in suite.cases:
        pairs.setdefault(case.pair_id, {})[case.variant] = case
    failing = []
    checked = 0
    for pair_id, members in pairs.items():
        control = members.get(VARIANT_CONTROL)
        defective = members.get(VARIANT_DEFECTIVE)
        if control is None or defective is None:
            failing.append({"pair_id": pair_id, "reason": "pair is incomplete"})
            continue
        checked += 1
        reason = audit_planted_edit(
            control.artifact_text,
            defective.artifact_text,
            defective.provision_text,
            defective.defect_kind,
        )
        if reason:
            failing.append(
                {
                    "pair_id": pair_id,
                    "defect_kind": defective.defect_kind,
                    "detail": defective.locator.detail if defective.locator else None,
                    "reason": reason,
                }
            )
    if args.ids:
        for item in failing:
            print(item["pair_id"])
    else:
        report = {
            "suite": suite.name,
            "suite_sha256": suite.sha256,
            "built_with_mutator": suite.mutator_version,
            "audited_with_mutator": MUTATOR_VERSION,
            "pairs_checked": checked,
            "failing": failing,
        }
        print(json.dumps(report, indent=1, ensure_ascii=False))
    return 1 if failing else 0


def cmd_show_suite(args: argparse.Namespace) -> int:
    suite = CaseSuite.load(Path(args.suite))
    print(json.dumps(suite.summary(), indent=1))
    if args.locators:
        for index, case in enumerate(suite.cases, 1):
            if case.is_defective and case.locator:
                print(
                    f"{index:04d} {case.pair_id}: {case.locator.detail} @ {case.locator.path}"
                )
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    suite = CaseSuite.load(Path(args.suite))
    runner = make_runner(
        args.judge,
        name=args.name,
        provision_chars=suite.provision_chars,
        max_attempts=args.max_attempts,
        retry_seconds=args.retry_seconds,
        max_tokens=args.max_tokens,
        effort=args.effort,
        timeout=args.timeout,
        # JudgeClient counts attempts; the TypeSafe RetryPolicy counts retries
        # after the first attempt. Keep both families on the same budget.
        max_retries=max(0, args.max_attempts - 1),
    )
    prices = load_pricing(Path(args.pricing)) if args.pricing else load_pricing()
    price = price_for(runner.model, prices)
    if price is None:
        _eprint(f"no published price recorded for {runner.model}; cost will be blank")
    try:
        payload = run_suite(
            suite,
            runner,
            Path(args.out),
            price=price,
            workers=args.workers,
            resume=not args.fresh,
            limit=args.limit,
            progress=_eprint if not args.quiet else None,
            retry_errors=not args.keep_errors,
        )
    except KeyboardInterrupt:
        _eprint(
            "interrupted: queued cases cancelled, finished rows kept; re-run to resume"
        )
        return 130
    coverage = payload["coverage"]
    _eprint(
        f"{runner.name}: scored {coverage['scored']} errors {coverage['errors']} "
        f"of {coverage['expected']} in suite; complete={coverage['complete']}"
    )
    return 0 if coverage["errors"] == 0 else 1


def cmd_reassemble(args: argparse.Namespace) -> int:
    suite = CaseSuite.load(Path(args.suite))
    payload = reassemble_results(suite, Path(args.from_run), Path(args.out))
    coverage = payload["coverage"]
    _eprint(
        f"{payload['runner']['name']}: re-assembled {coverage['scored']} scored, "
        f"{coverage['errors']} errors of {coverage['expected']} in "
        f"{suite.name!r}; complete={coverage['complete']}; judged nothing"
    )
    return 0 if coverage["complete"] else 1


def cmd_report(args: argparse.Namespace) -> int:
    boards = [load_board(Path(path)) for path in args.board]
    block = render_block(boards)
    runbook_path = Path(args.runbook)
    runbook = runbook_path.read_text(encoding="utf-8")
    if args.check:
        if current_block(runbook) != block:
            _eprint(
                f"{runbook_path}: the generated boards block is stale; run "
                "`verifier.py report` without --check to regenerate it"
            )
            return 1
        return 0
    runbook_path.write_text(splice(runbook, block), encoding="utf-8")
    _eprint(f"wrote the boards block of {runbook_path} from {len(boards)} board(s)")
    return 0


def cmd_board(args: argparse.Namespace) -> int:
    try:
        board = fold_verifier_board(
            [Path(p) for p in args.inputs],
            false_alarm_ceiling=args.false_alarm_ceiling,
            allow_partial=args.allow_partial,
        )
    except VerifierBoardError as exc:
        _eprint(f"error: {exc}")
        return 2
    print(render_board_text(board))
    if args.markdown_out:
        Path(args.markdown_out).write_text(render_board_markdown(board))
        _eprint(f"wrote {args.markdown_out}")
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(board_to_json(board), indent=1))
        _eprint(f"wrote {args.json_out}")
    if args.csv_out:
        with Path(args.csv_out).open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                [
                    "judge",
                    "model",
                    "rank_status",
                    "kind",
                    "pairs",
                    "kind_auc",
                    "verdict_auc",
                    "paired_rise",
                    "detection_at_ceiling",
                    "native_detection",
                    "native_false_alarm",
                    "localization",
                    "errors",
                    "channel",
                ]
            )
            for stats in board.ordered_runners():
                for kind in board.kinds:
                    ks = stats.kinds[kind]
                    writer.writerow(
                        [
                            stats.runner,
                            stats.model,
                            stats.rank_status,
                            kind,
                            ks.complete_pairs,
                            ks.kind_auc,
                            ks.verdict_auc,
                            ks.kind_rise_rate,
                            ks.detection_at_ceiling,
                            ks.native_detection_rate,
                            ks.native_false_alarm_rate,
                            ks.localization_rate,
                            ks.errors,
                            ks.channel,
                        ]
                    )
        _eprint(f"wrote {args.csv_out}")
    return 0


def cmd_agreement(args: argparse.Namespace) -> int:
    try:
        report = compare_runs(Path(args.run_a), Path(args.run_b))
    except AgreementError as exc:
        _eprint(f"error: {exc}")
        return 2
    print(report.render())
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(report.to_dict(), indent=1))
        _eprint(f"wrote {args.json_out}")
    return 0


def cmd_breakdown(args: argparse.Namespace) -> int:
    suite = CaseSuite.load(Path(args.suite))
    reports = []
    for prop in args.by:
        try:
            report = breakdown(suite, Path(args.run), prop)
        except BreakdownError as exc:
            _eprint(f"error: {exc}")
            return 2
        print(report.render())
        print()
        reports.append(report.to_dict())
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(reports, indent=1))
        _eprint(f"wrote {args.json_out}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verifier",
        description="EncodeBench verifier track: benchmark fidelity judges.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-synthetic", help="plant defects in known-good artifacts")
    p.add_argument("--from-encodings-db", help="path to a read-only encodings.db")
    p.add_argument("--from-eval-suite", nargs="+", help="eval-suite output dir(s)")
    p.add_argument("--generator-model", default="gpt-5.5")
    p.add_argument("--citation-prefix", default=None, help="e.g. uk/ or us")
    p.add_argument("--max-artifact-chars", type=int, default=12_000)
    p.add_argument("--per-kind", type=int, default=30)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--kinds", nargs="*", choices=DEFECT_KINDS, default=None)
    p.add_argument("--provision-chars", type=int, default=DEFAULT_PROVISION_CHARS)
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_build_synthetic)

    p = sub.add_parser("build-real", help="load recorded real defect pairs")
    p.add_argument("--dir", required=True)
    p.add_argument("--provision-chars", type=int, default=DEFAULT_PROVISION_CHARS)
    p.add_argument("--name", default=None)
    p.add_argument(
        "--all-family-members",
        action="store_true",
        help="keep every member of a correction family, not just representatives",
    )
    p.add_argument(
        "--triage-status",
        nargs="*",
        default=["fidelity"],
        help="triage statuses to keep (default: fidelity); pass none to keep all",
    )
    p.add_argument("--min-confidence", type=float, default=0.0)
    p.add_argument("--jurisdiction", nargs="*", default=None, help="e.g. us uk")
    p.add_argument(
        "--include-not-judgeable",
        action="store_true",
        help="keep cases the corpus records as not judgeable from the provision, "
        "and cases whose decisive text the provision window cuts away",
    )
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_build_real)

    p = sub.add_parser(
        "filter-suite",
        help="derive a child suite by citation prefix (records parent digest)",
    )
    p.add_argument("--suite", required=True)
    p.add_argument("--keep-citation-prefix", nargs="*", default=None)
    p.add_argument("--drop-citation-prefix", nargs="*", default=None)
    p.add_argument(
        "--drop-pair",
        nargs="*",
        default=None,
        help="pair ids to drop; the criterion must not depend on judge outputs",
    )
    p.add_argument("--reason", default=None, help="why pairs were dropped (recorded)")
    p.add_argument(
        "--max-case-chars",
        type=int,
        default=None,
        help=(
            "drop pairs whose larger member (provision window + artifact) exceeds "
            "this many characters, e.g. to fold a like-for-like board over cases "
            "every judge could read"
        ),
    )
    p.add_argument("--name", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_filter_suite)

    p = sub.add_parser(
        "audit-suite",
        help=(
            "re-check planted pairs against this mutator version's guards "
            "(exit 1 if any fail)"
        ),
    )
    p.add_argument("suite")
    p.add_argument(
        "--ids",
        action="store_true",
        help="print only failing pair ids, one per line (for filter-suite --drop-pair)",
    )
    p.set_defaults(func=cmd_audit_suite)

    p = sub.add_parser("show-suite", help="summarise a suite")
    p.add_argument("suite")
    p.add_argument("--locators", action="store_true")
    p.set_defaults(func=cmd_show_suite)

    p = sub.add_parser("run", help="judge a suite with one runner")
    p.add_argument("--suite", required=True)
    p.add_argument(
        "--judge", required=True, help="referee:<model> | jev[:<model>] | replay:<file>"
    )
    p.add_argument("--name", default=None, help="runner name on the board")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="judge only the first N suite cases (rows already done are kept)",
    )
    p.add_argument(
        "--fresh",
        action="store_true",
        help="rotate cases.jsonl and results.json to .bak files and start over",
    )
    p.add_argument(
        "--keep-errors",
        action="store_true",
        help=(
            "do not re-judge error rows on resume; use to re-assemble results.json "
            "(for a derived suite, a new price) without spending"
        ),
    )
    p.add_argument("--max-attempts", type=int, default=4)
    p.add_argument("--retry-seconds", type=float, default=15.0)
    p.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help=(
            "referee output budget; default is the production JudgeClient value. "
            "Recorded in the runner identity."
        ),
    )
    p.add_argument(
        "--effort",
        type=_effort,
        default=None,
        help=(
            "referee effort (for example low, high, max); default is the model's "
            "own default, whatever AXIOM_JUDGE_EFFORT says. Recorded in the "
            "runner identity when set."
        ),
    )
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--pricing", default=None)
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser(
        "agreement",
        help="run-to-run self-agreement of one judge on identical case text",
    )
    p.add_argument("run_a")
    p.add_argument("run_b")
    p.add_argument("--json-out", default=None)
    p.set_defaults(func=cmd_agreement)

    p = sub.add_parser(
        "breakdown",
        help="paired detection of one run by module size, diff, fix stage, ...",
    )
    p.add_argument("--suite", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--by", nargs="+", choices=PROPERTIES, default=["size", "diff"])
    p.add_argument("--json-out", default=None)
    p.set_defaults(func=cmd_breakdown)

    p = sub.add_parser(
        "reassemble",
        help=(
            "fold a finished run onto a suite filtered from its suite without "
            "building a judge (no credentials, no spend)"
        ),
    )
    p.add_argument("--suite", required=True, help="the filtered child suite")
    p.add_argument(
        "--from", dest="from_run", required=True, help="the parent run directory"
    )
    p.add_argument("--out", required=True, help="an empty output directory")
    p.set_defaults(func=cmd_reassemble)

    p = sub.add_parser(
        "report", help="regenerate (or --check) the runbook's boards block"
    )
    p.add_argument(
        "--board", nargs="+", required=True, help="committed board directories"
    )
    p.add_argument("--runbook", default="docs/encodebench-verifier.md")
    p.add_argument("--check", action="store_true", help="exit 1 if the block is stale")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("board", help="fold results into a leaderboard")
    p.add_argument("inputs", nargs="+")
    p.add_argument(
        "--false-alarm-ceiling", type=float, default=DEFAULT_FALSE_ALARM_CEILING
    )
    p.add_argument("--allow-partial", action="store_true")
    p.add_argument("--markdown-out", default=None)
    p.add_argument("--json-out", default=None)
    p.add_argument("--csv-out", default=None)
    p.set_defaults(func=cmd_board)
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (
        SuiteError,
        real.RealDefectsError,
        eval_suite.EvalSuiteSourceError,
        ResultsError,
        ReportError,
        ValueError,
        KeyError,
        OSError,
        sqlite3.Error,
    ) as exc:
        _eprint(f"error: {type(exc).__name__}: {exc}")
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
