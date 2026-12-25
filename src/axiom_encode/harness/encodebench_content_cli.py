"""The ``content-read`` commands of ``encodebench_cli``.

::

    content-read sample    draw the production stream from queue results
    content-read run       take a stream from one run of a panel
    content-read packets   write the packets of readers A and B, and the key
    content-read read      start a reader on each open packet (model calls)
    content-read next      write packets for reader C or D; print what is open
    content-read fold      one ledger row of a finished read
    content-read report    the headline table over the last reads
    engine-check collect   the claims of the settled faults of a read
    engine-check build     the packets of the blind test authors, and the key
    engine-check author    start a blind author per packet (model calls)
    engine-check map       start a blind mapper per packet (model calls)
    engine-check run       run every case in the rules engine
    engine-check report    planted faults against their limit, then the faults

Only ``read``, ``author`` and ``map`` call a model. They do not use the login of
the encoder.
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from axiom_encode.harness.encodebench_content_packets import (
    READER_PROGRAMS,
    ContentReadError,
    build_packets,
    check_folder,
    draw,
    load_controls,
    load_stream,
    run_cases,
    sha256,
    write_json,
)
from axiom_encode.harness.encodebench_content_read import (
    MAX_PARALLEL,
    append_row,
    case_results,
    fold_read,
    next_packets,
    read_rows,
    read_state,
    report,
    run_readers,
    to_do,
)
from axiom_encode.harness.encodebench_engine_check import (
    AUTHOR,
    MAPPER,
    build,
    claims_from_read,
    claims_on_right_modules,
    load_claims,
    run_engine,
    run_party,
    summary,
)
from axiom_encode.harness.encodebench_facts import read_queue_records
from axiom_encode.harness.encodebench_starts import bind_release


def _write_stream(out: Path, stream: dict) -> None:
    check_folder(out.parent)
    if out.exists():
        raise ContentReadError(f"{out} exists; a sample is drawn once")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_json(out, stream)
    print(json.dumps({"stream": stream["stream"], "cases": len(stream["cases"])}))


def read_number_files(paths) -> tuple[dict[str, list | None] | None, list[str]]:
    """The demanded numbers of each unit, and the digest of each file."""
    if not paths:
        return None, []
    numbers: dict[str, list | None] = {}
    files = []
    for path in paths:
        data = path.read_bytes()
        files.append(sha256(data))
        table = json.loads(data)
        if not isinstance(table, dict) or not all(
            isinstance(listed, list | None) for listed in table.values()
        ):
            raise ContentReadError(f"{path}: expected a list or null for each citation")
        counted = {unit: n for unit, n in numbers.items() if n is not None}
        numbers = numbers | table | counted
    return numbers, files


def cmd_sample(args: argparse.Namespace) -> int:
    programs = json.loads(args.programs.read_text("utf-8")) if args.programs else {}
    unknown = set(programs.values()) - set(READER_PROGRAMS)
    if unknown:
        raise ContentReadError(f"unknown programs: {sorted(unknown)}")
    numbers, files = read_number_files(args.demanded_numbers or ())
    stream = draw(
        read_queue_records(args.queue_results),
        first_day=args.first_day,
        end_day=args.end_day,
        cases=args.cases,
        seed=args.seed,
        reviewer_model=args.reviewer_model,
        programs=programs,
        numbers=numbers,
    )
    if numbers is not None:
        stream["number_files"] = files
    _write_stream(args.out, stream)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    lines = args.records.read_text(encoding="utf-8").splitlines()
    stream = run_cases(
        args.stream,
        json.loads(args.row.read_text(encoding="utf-8")),
        [json.loads(line) for line in lines if line.strip()],
        args.run_dir,
        reviewer_model=args.reviewer_model,
    )
    _write_stream(args.out, stream)
    return 0


def cmd_packets(args: argparse.Namespace) -> int:
    streams = [load_stream(path) for path in args.stream]
    pins = {
        "release": args.release,
        "release_content_sha256": args.release_content_sha256,
    }
    key = build_packets(
        args.folder,
        streams,
        load_controls(args.controls) if args.controls else [],
        bind_release(args.corpus, pins, args.trust_roots),
        read_id=args.read_id,
        seed=args.seed,
        policy_repo=args.policy_repo,
        allow_missing_controls=args.allow_missing_controls,
    )
    not_read = sum("not_read" in c for c in key["cases"].values())
    print(json.dumps({"readers": len(key["readers"]), "not_read": not_read}))
    return 0


def cmd_read(args: argparse.Namespace) -> int:
    counts = run_readers(
        args.folder, model=args.model, only=args.only or (), parallel=args.parallel
    )
    print(json.dumps(counts))
    return 1 if counts["rejected"] else 0


def cmd_next(args: argparse.Namespace) -> int:
    made = next_packets(args.folder)
    for line in to_do(read_state(args.folder)):
        print(json.dumps(line, sort_keys=True))
    print(json.dumps({"new_packets": made}))
    return 0


def cmd_fold(args: argparse.Namespace) -> int:
    row = fold_read(args.folder, read_on=args.read_on)
    results = "".join(
        json.dumps(line, sort_keys=True) + "\n"
        for line in case_results(read_state(args.folder))
    )
    if args.ledger:
        append_row(args.ledger, row)
    (args.folder / "results.jsonl").write_text(results, encoding="utf-8")
    write_json(args.folder / "row.json", row)
    counts = {
        name: {
            k: v
            for k, v in block.items()
            if k not in ("cells", "units", "number_groups")
        }
        for name, block in row["streams"].items()
    }
    print(json.dumps({**row, "streams": counts}, sort_keys=True))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    print(report(read_rows(args.ledger), args.reads), end="")
    return 0


def add_content_read(sub: argparse._SubParsersAction) -> None:
    root = sub.add_parser("content-read", help="blind content read of reviewed passes")
    steps = root.add_subparsers(dest="step", required=True)

    def step(name: str, help_text: str, func) -> argparse.ArgumentParser:
        parser = steps.add_parser(name, help=help_text)
        parser.set_defaults(func=func)
        return parser

    sample = step("sample", "draw the production stream", cmd_sample)
    sample.add_argument("--queue-results", nargs="+", type=Path, required=True)
    sample.add_argument("--first-day", type=date.fromisoformat, required=True)
    sample.add_argument(
        "--end-day", type=date.fromisoformat, required=True, help="not included (UTC)"
    )
    sample.add_argument("--cases", type=int, default=80)
    sample.add_argument("--seed", type=int, required=True)
    sample.add_argument(
        "--programs", type=Path, help="JSON object: citation to program"
    )
    sample.add_argument(
        "--demanded-numbers",
        nargs="+",
        type=Path,
        help="JSON objects: citation to the list of its demanded numbers, or null; "
        "together they name every unit that ran in the window; the first list "
        "of a unit counts",
    )
    sample.add_argument("--out", type=Path, required=True)

    run = step("run", "take a stream from one run of a panel", cmd_run)
    run.add_argument("--stream", choices=("core", "cells"), required=True)
    run.add_argument("--row", type=Path, required=True, help="row of --row-out")
    run.add_argument("--records", type=Path, required=True)
    run.add_argument("--run-dir", type=Path, required=True)
    run.add_argument("--out", type=Path, required=True)
    for parser in (sample, run):
        # The records do not name it, and a reader may not be of its family.
        parser.add_argument(
            "--reviewer-model", required=True, help="model of the reviewer of the runs"
        )

    packets = step("packets", "write the first packets and the key", cmd_packets)
    packets.add_argument("folder", type=Path)
    packets.add_argument("--stream", action="append", type=Path, required=True)
    packets.add_argument("--controls", type=Path, help="JSON lines of control cases")
    packets.add_argument("--allow-missing-controls", action="store_true")
    packets.add_argument("--read-id", required=True)
    packets.add_argument("--seed", type=int, required=True)
    packets.add_argument("--corpus", type=Path, required=True)
    packets.add_argument("--release", required=True)
    packets.add_argument("--release-content-sha256", required=True)
    packets.add_argument("--trust-roots", type=Path, required=True)
    packets.add_argument("--policy-repo", type=Path, help="shows imported modules")

    read = step("read", "start the readers (model calls)", cmd_read)
    read.add_argument("folder", type=Path)
    read.add_argument("--model", required=True, help="full name of a Claude model")
    read.add_argument("--parallel", type=int, default=MAX_PARALLEL)
    read.add_argument("--only", action="append", help="reader folder; repeatable")

    following = step("next", "write the next packets; print what is open", cmd_next)
    following.add_argument("folder", type=Path)

    fold = step("fold", "one ledger row of a finished read", cmd_fold)
    fold.add_argument("folder", type=Path)
    fold.add_argument("--read-on", type=date.fromisoformat, required=True)
    fold.add_argument("--ledger", type=Path)

    table = step("report", "the headline table", cmd_report)
    table.add_argument("--ledger", type=Path, required=True)
    table.add_argument("--reads", type=int, default=4)


def cmd_claims(args: argparse.Namespace) -> int:
    if args.right_modules:
        claims = claims_on_right_modules(
            args.read, args.name, args.right_modules, args.seed
        )
    else:
        claims = claims_from_read(args.read, args.name, args.parents)
    with args.out.open("a", encoding="utf-8") as out:
        out.writelines(json.dumps(claim, sort_keys=True) + "\n" for claim in claims)
    print(json.dumps({"cases": len(claims)}))
    return 0


def cmd_build(args: argparse.Namespace) -> int:
    key = build(
        args.folder,
        load_claims(args.claims),
        expected_planted=args.expected_planted,
        limit_planted=args.limit_planted,
        expected_alarms=args.expected_alarms,
    )
    print(json.dumps({"cases": len(key["cases"]), "authors": len(key[AUTHOR])}))
    return 0


def cmd_party(args: argparse.Namespace) -> int:
    counts = run_party(
        args.folder, args.party, model=args.model, parallel=args.parallel
    )
    print(json.dumps(counts))
    return 1 if counts["rejected"] else 0


def cmd_engine(args: argparse.Namespace) -> int:
    run_engine(
        args.folder, args.policy_repo, args.commit, args.engine, args.artifact_engine
    )
    return cmd_summary(args)


def cmd_summary(args: argparse.Namespace) -> int:
    result = summary(args.folder)
    print(json.dumps(result, indent=1))
    return 0 if result["usable"] else 1


def add_engine_check(sub: argparse._SubParsersAction) -> None:
    root = sub.add_parser("engine-check", help="the faults of a read in the engine")
    steps = root.add_subparsers(dest="step", required=True)

    claims = steps.add_parser("collect", help="the claims of the faults of a read")
    claims.add_argument("read", type=Path, help="folder of a finished content read")
    claims.add_argument("--name", required=True, help="start of the claim ids")
    claims.add_argument("--parents", type=Path, help="modules before the planted edit")
    claims.add_argument(
        "--right-modules",
        type=int,
        default=0,
        help="draw this many modules that the read called right instead",
    )
    claims.add_argument("--seed", type=int, default=0)
    claims.add_argument("--out", type=Path, required=True, help="is added to")
    claims.set_defaults(func=cmd_claims)

    packets = steps.add_parser("build", help="write the packets of the authors")
    packets.add_argument("folder", type=Path)
    packets.add_argument("--claims", type=Path, required=True)
    packets.add_argument(
        "--expected-planted", type=int, required=True, help="stated before the run"
    )
    packets.add_argument(
        "--limit-planted", type=int, required=True, help="below it: not usable"
    )
    packets.add_argument(
        "--expected-alarms", type=int, default=0, help="on the right modules"
    )
    packets.set_defaults(func=cmd_build)

    for name, party in (("author", AUTHOR), ("map", MAPPER)):
        step = steps.add_parser(name, help=f"start the {party}s (model calls)")
        step.add_argument("folder", type=Path)
        step.add_argument("--model", required=True, help="full name of a Claude model")
        step.add_argument("--parallel", type=int, default=MAX_PARALLEL)
        step.set_defaults(func=cmd_party, party=party)

    engine = steps.add_parser("run", help="run every case in the rules engine")
    engine.add_argument("folder", type=Path)
    engine.add_argument("--policy-repo", type=Path, required=True)
    engine.add_argument("--commit", required=True, help="for modules without imports")
    engine.add_argument("--engine", type=Path, required=True, help="validation engine")
    engine.add_argument("--artifact-engine", type=Path)
    engine.set_defaults(func=cmd_engine)

    table = steps.add_parser("report", help="the outcomes")
    table.add_argument("folder", type=Path)
    table.set_defaults(func=cmd_summary)
