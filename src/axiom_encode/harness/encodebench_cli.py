"""EncodeBench encoder-track commands.

Only ``content-read read`` calls a model.

    python -m axiom_encode.harness.encodebench_cli facts ...
    python -m axiom_encode.harness.encodebench_cli report ...
    python -m axiom_encode.harness.encodebench_cli encoder-track ...
    python -m axiom_encode.harness.encodebench_cli kit-records ...
    python -m axiom_encode.harness.encodebench_cli reference ...
    python -m axiom_encode.harness.encodebench_cli content-read ...
    python -m axiom_encode.harness.encodebench_cli check-cases ...
    python -m axiom_encode.harness.encodebench_cli engine-cases ...

``facts`` builds the fact table (JSON lines) from queue ``results.jsonl``
files, ``eval-suite`` outputs and/or local A/B attempt record files. ``report`` cuts it into sliced tables
and one ``/ops`` summary row. ``encoder-track`` pairs two encoder arms of one
suite, from ``eval-suite`` outputs or (``--input local``) from local A/B
attempt records. ``kit-records`` writes those records from a finished A/B kit
folder, or the replay records of a kit that runs the reviewer on known cases. ``reference`` folds one run of the reference set (or the stored queue
attempts of a runtime that match its pins, or one run of a kit arm) into one
ledger row with a paired comparison to an earlier row. ``content-read`` samples
reviewed passes for blind readers and folds their votes. ``check-cases`` runs a
validator check on stored modules with a known answer. ``engine-cases`` computes
one output of landed modules on the engine, against the answer of the text. These commands live outside ``axiom-encode``'s ``cli.py`` on purpose;
they read local files and write only the paths given.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from axiom_encode import __version__
from axiom_encode.harness import encodebench_engine_cases as engine_cases
from axiom_encode.harness.encodebench_check_cases import BAD, load_index, run_case
from axiom_encode.harness.encodebench_check_cases import summary as check_summary
from axiom_encode.harness.encodebench_content_cli import (
    add_content_read,
    add_engine_check,
)
from axiom_encode.harness.encodebench_encoder_track import (
    fold_encoder_track,
    render_encoder_track_markdown,
)
from axiom_encode.harness.encodebench_engine_check import PolicyTree, engine_runner
from axiom_encode.harness.encodebench_facts import (
    eval_suite_facts,
    join_oracle_classes,
    join_record_review,
    load_admitted_eval_suites,
    queue_fact,
    read_queue_records,
)
from axiom_encode.harness.encodebench_kit import (
    build_kit_run,
    corpus_texts,
    kit_runs,
    load_kit,
    reference_deviations,
    reference_outcomes,
    write_kit_run,
)
from axiom_encode.harness.encodebench_local_ab import (
    fold_local_encoder_track,
    local_attempt_facts,
    read_local_runs,
    site_run_record,
)
from axiom_encode.harness.encodebench_reference import (
    RESULTS_FILE_KEY,
    Reference,
    append_ledger,
    build_run,
    check_manifest,
    compare_rows,
    fold_row,
    load_reference,
    previous_row,
    read_ledger,
    stored_outcomes,
    write_records,
)
from axiom_encode.harness.encodebench_reference import (
    site_run_record as reference_site_run_record,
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
from axiom_encode.harness.encodebench_reviewer_replay import (
    load_cases,
    read_kit,
    summarize,
)
from axiom_encode.harness.encodebench_starts import (
    NO_RELEASE,
    BoundRelease,
    StartsError,
    bind_release,
)
from axiom_encode.harness.encodebench_tags import UnitTags, compute_tags
from axiom_encode.harness.eval_board import EvalBoardError

_HEX_COMMIT = re.compile(r"^[0-9a-f]{7,40}$")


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


def _reviewer_kit_records(args: argparse.Namespace) -> int:
    """The records of a kit that replays the reviewer on known cases."""
    if args.arm or args.run or args.runner_name:
        raise ValueError("--arm, --run and --runner-name are for a kit of the encoder")
    if not (args.check or args.out_dir):
        raise ValueError("--reviewer-cases needs --out-dir (or --check)")
    cases = load_cases(args.reviewer_cases)
    backends = sorted(path.stem for path in (args.kit / "results").glob("*.jsonl"))
    if not backends:
        raise ValueError("the kit has no results")
    options = {
        "reason_column": args.reason_column,
        "cli_version": args.cli_version,
        "cli_sha256": args.cli_sha256,
    }
    # Every backend is read before the first file is written.
    runs = {name: read_kit(args.kit, name, cases, **options) for name in backends}
    for name, run in runs.items():
        if not args.check:
            args.out_dir.mkdir(parents=True, exist_ok=True)
            (args.out_dir / f"reviewer-{name}.jsonl").write_text(
                "".join(json.dumps(r, sort_keys=True) + "\n" for r in run.records),
                encoding="utf-8",
            )
        line = {"backend": name, "written": not args.check, **summarize(run)}
        print(json.dumps(line, sort_keys=True))
    return 0


def cmd_kit_records(args: argparse.Namespace) -> int:
    if args.reviewer_cases:
        return _reviewer_kit_records(args)
    kit = load_kit(args.kit)
    texts = corpus_texts(kit, load_corpus_texts)
    runs = [
        (arm, run)
        for arm, run in kit_runs(kit)
        if args.arm in (None, arm) and args.run in (None, run)
    ]
    if not runs and args.check:
        # Before the run: the units, texts and pins must already give records.
        runs = [(arm, "r1") for arm in kit.config["arms"] if args.arm in (None, arm)]
    if not runs:
        raise ValueError("the kit has no attempt folder for that arm and run")
    for arm, run in runs:
        built = build_kit_run(
            kit, arm, run, texts, runner_name=args.runner_name or "sol"
        )
        if args.check:
            built.check()
        else:
            write_kit_run(kit, built, args.out_dir or kit.root / "records")
        print(
            json.dumps(
                {
                    "file": built.file_name,
                    "run_id": built.run_id,
                    "records": built.by_status(),
                    "left_out": built.left_out,
                    "written": not args.check,
                },
                sort_keys=True,
            )
        )
    return 0


def _starts_file(args: argparse.Namespace) -> Path | None:
    """``--starts``, else ``<reference>.starts.yaml`` beside ``<reference>.expect.yaml``."""
    if args.starts:
        return args.starts
    name = args.reference.name
    beside = args.reference.with_name(name.replace(".expect.yaml", ".starts.yaml"))
    return beside if beside.name != name and beside.is_file() else None


def _start_release(
    args: argparse.Namespace, reference: Reference, corpus: Path, kept: Any
) -> BoundRelease:
    """The pinned release for the start audit, or the reason why there is none.

    ``--trust-roots`` asks for the audit, so a release that does not fit then
    refuses. With ``kept``, the key file that the run or kit used, it makes the
    starts "not measured", and the rest of the row stands.
    """
    if reference.starts is None:
        return NO_RELEASE
    pins = reference.pins["corpus"]
    if args.trust_roots:
        return bind_release(corpus, pins, args.trust_roots)
    if kept is None:
        return NO_RELEASE
    try:
        return bind_release(corpus, pins, Path(kept).expanduser())
    except StartsError as exc:
        # The detail can hold a local path, so it stays out of the row.
        print(f"encodebench: starts not measured: {exc}", file=sys.stderr)
        return "the corpus release or its key file is gone or does not fit"


def _kit_row(args: argparse.Namespace, reference, manifest_sha: str) -> dict[str, Any]:
    """The reference row of one run of one arm of a kit."""
    if not (args.arm and args.run):
        raise ValueError("--kit needs --arm and --run")
    kit = load_kit(args.kit)
    if (args.arm, args.run) not in kit_runs(kit):
        raise ValueError(f"the kit has no run {args.run!r} of arm {args.arm!r}")
    deviations = reference_deviations(kit, args.arm, reference)
    texts = corpus_texts(kit, load_corpus_texts)
    run = build_kit_run(
        kit, args.arm, args.run, texts, runner_name=reference.pins["runner"]["name"]
    )
    release = _start_release(
        args,
        reference,
        Path(kit.config["corpus"]).expanduser(),
        kit.config.get("trust_roots"),
    )
    outcomes = reference_outcomes(run, reference, texts, release)
    version, commit = kit.encoder(args.arm)
    wanted = set(reference.citations)
    starts = [
        r["timing"]["started_at"][:10]
        for r in run.records
        if r["kind"] == "attempt" and r["unit"]["citation"] in wanted
    ]
    if not starts:
        raise ValueError("the kit run has no attempt of a reference unit")
    extra: dict[str, Any] = {
        "kit": {
            "name": kit.name,
            "arm": args.arm,
            "run": args.run,
            "settings": kit.settings(args.arm),
            "pin_deviations": deviations,
            "freeze_sha256": kit.freeze_sha256,
            "folded_with": __version__,
        }
    }
    if args.backfilled:
        extra["backfill"] = {
            "backfilled_on": date.today().isoformat(),
            "source_kit": kit.name,
            "caveats": list(args.caveat or []),
        }
    return fold_row(
        reference,
        outcomes,
        origin="kit",
        encoder={"version": version, "commit": commit},
        run_date=max(starts),
        run_id=run.run_id,
        manifest_sha256=manifest_sha,
        extra=extra,
    )


def cmd_reference(args: argparse.Namespace) -> int:
    reference = load_reference(args.reference, _starts_file(args))
    manifest_sha = check_manifest(reference, args.suite_manifest)
    if sum(map(bool, (args.run_dir, args.queue_results, args.kit))) != 1:
        raise ValueError("give exactly one of --run-dir, --queue-results and --kit")
    if (args.backfilled or args.arm or args.run) and not args.kit:
        raise ValueError("--arm, --run and --backfilled need --kit")
    if args.caveat and not args.backfilled:
        raise ValueError("--caveat needs --backfilled")
    if args.kit:
        row = _kit_row(args, reference, manifest_sha)
    elif args.run_dir:
        if not args.corpus:
            raise ValueError("--run-dir needs --corpus (the pinned corpus clone)")
        texts = load_corpus_texts(
            args.corpus / "data" / "corpus" / "provisions", reference.citations
        )
        runtime = json.loads(
            (args.run_dir / "freeze.json").read_text(encoding="utf-8")
        ).get("runtime")
        release = _start_release(
            args,
            reference,
            args.corpus,
            Path(runtime) / "signing-trust-roots.json" if runtime else None,
        )
        run = build_run(args.run_dir, reference, args.suite_manifest, texts, release)
        write_records(args.records_out or args.run_dir / "records.jsonl", run.records)
        state = run.freeze["state"]
        starts = [
            r["timing"]["started_at"][:10]
            for r in run.records
            if r["kind"] == "attempt"
        ]
        row = fold_row(
            reference,
            run.outcomes,
            origin="run",
            encoder={
                "version": state["encoder_version"],
                "commit": state["encoder_commit"],
            },
            run_date=max(starts) if starts else date.today().isoformat(),
            run_id=run.freeze["run_id"],
            manifest_sha256=manifest_sha,
        )
    else:
        if not args.corpus:
            # Without the source texts the worked-example controls cannot be
            # judged the same way as in a run row.
            raise ValueError("--queue-results needs --corpus (the pinned corpus clone)")
        texts = load_corpus_texts(
            args.corpus / "data" / "corpus" / "provisions", reference.citations
        )
        if not (args.encoder_version and args.encoder_commit and args.policy_repo):
            raise ValueError(
                "--queue-results needs --encoder-version, --encoder-commit and "
                "--policy-repo (to resolve recorded policy heads to trees)"
            )
        trees: dict[str, str | None] = {}

        def tree_of(commit: str) -> str | None:
            if not _HEX_COMMIT.match(commit):
                return None
            if commit not in trees:
                result = subprocess.run(
                    [
                        "git",
                        "-C",
                        str(args.policy_repo),
                        "rev-parse",
                        "--verify",
                        "--quiet",
                        "--end-of-options",
                        commit + "^{tree}",
                    ],
                    capture_output=True,
                    text=True,
                )
                trees[commit] = (
                    result.stdout.strip() if result.returncode == 0 else None
                )
            return trees[commit]

        rows: list[dict[str, Any]] = []
        for path in args.queue_results:
            with Path(path).open(encoding="utf-8") as handle:
                for line in handle:
                    if line.strip():
                        try:
                            row = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(row, dict):
                            row[RESULTS_FILE_KEY] = str(Path(path).resolve())
                            rows.append(row)
        outcomes, meta = stored_outcomes(
            rows,
            reference,
            encoder_version=args.encoder_version,
            policy_tree_of=tree_of,
            texts=texts,
        )
        starts = sorted(
            str(r.get("started_utc"))[:10]
            for r in rows
            if r.get("encoder_version") == args.encoder_version
            and r.get("citation") in set(reference.citations)
        )
        row = fold_row(
            reference,
            outcomes,
            origin="stored",
            encoder={"version": args.encoder_version, "commit": args.encoder_commit},
            run_date=starts[-1] if starts else date.today().isoformat(),
            run_id=f"stored-{args.encoder_version}",
            manifest_sha256=manifest_sha,
            extra={"stored_selection": {**meta, "source_texts": len(texts or {})}},
        )
    # A context_incomplete unit is final without a measurement: a resumed run
    # stops at it again, so it does not make the row partial.
    open_units = row["units"] - row["units_measured"] - row["context_incomplete"]
    if (
        row["origin"] in ("run", "kit")
        and open_units
        and args.ledger
        and not args.dry_run
        and not args.allow_partial
    ):
        raise ValueError(
            f"{open_units} units are not measured yet; "
            "resume the run first, or pass --allow-partial (the ledger keeps one "
            "row per run id)"
        )
    if (
        row["origin"] in ("run", "kit")
        and row["starts"]
        and row["starts"]["not_measured"]
        and args.ledger
        and not args.dry_run
        and not args.allow_partial
    ):
        raise ValueError(
            f"the starts are not measured: {row['starts']['not_measured']}; give "
            "--trust-roots, or pass --allow-partial (the ledger keeps one row per "
            "run id)"
        )
    ledger_rows = read_ledger(args.ledger) if args.ledger else []
    previous = previous_row(ledger_rows, row, run_id=args.compare_to)
    if previous is not None:
        row["comparison"] = compare_rows(previous, row)
    site = None
    if args.site_run_out:
        site = reference_site_run_record(
            row,
            published=args.published or date.today().isoformat(),
            publish_local_unsigned=args.publish_local_unsigned,
        )
    if args.ledger and not args.dry_run:
        append_ledger(args.ledger, row)
    if args.row_out:
        args.row_out.write_text(json.dumps(row, indent=1, sort_keys=True) + "\n")
    if site is not None:
        args.site_run_out.write_text(json.dumps(site, indent=2) + "\n")
    summary = {
        k: row[k]
        for k in (
            "origin",
            "run_id",
            "units_measured",
            "context_incomplete",
            "attempts",
            "gate_passes",
            "substantive_passes",
            "reviewer_yes",
            "audit_findings",
            "wrong_passes",
            "audit_unmeasured",
            "correct",
            "minutes",
        )
    }
    summary["version"] = row["encoder"]["version"]
    summary["commit"] = row["encoder"]["commit"]
    summary["controls_refused_correctly"] = row["controls"]["refused_correctly"]
    summary["starts"] = row["starts"]
    summary["comparison"] = row["comparison"]
    print(json.dumps(summary, sort_keys=True))
    return 0


def cmd_check_cases(args: argparse.Namespace) -> int:
    index = load_index(args.index)
    cases = [c for c in index.cases if args.only is None or args.only in c.case_id]
    if not cases:
        raise ValueError("no case has that text in its id")
    release: BoundRelease = NO_RELEASE
    if args.corpus and args.trust_roots and index.corpus:
        release = bind_release(args.corpus, index.corpus, args.trust_roots)
    lines = [run_case(case, args.bundle, release) for case in cases]
    for line in lines:
        print(json.dumps(line, sort_keys=True))
    print(json.dumps(check_summary(index, lines), sort_keys=True))
    return 1 if any(line["result"] in BAD for line in lines) else 0


def cmd_engine_cases(args: argparse.Namespace) -> int:
    index = engine_cases.load_index(args.index)
    cases = [c for c in index.cases if args.only is None or args.only in c.case_id]
    if not cases:
        raise ValueError("no case has that text in its id")
    commit = args.policy_commit
    if commit is not None:  # an empty name is an error, not the default
        commit = engine_cases.full_commit(args.policy_repo, commit)
    engines = [engine_runner(path) for path in args.engine]
    lines = []
    with tempfile.TemporaryDirectory() as work:
        tree = PolicyTree(Path(work), args.policy_repo, commit or "")
        for case in cases:
            line = engine_cases.run_case(
                case, args.bundle, args.policy_repo, tree, engines, commit
            )
            lines.append(line)
            print(json.dumps(line, sort_keys=True), flush=True)
    print(json.dumps(engine_cases.summary(index, lines), sort_keys=True))
    return 1 if any(line["result"] in engine_cases.BAD for line in lines) else 0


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

    kit = sub.add_parser(
        "kit-records",
        help="write records/<arm>-<run>.jsonl of a finished A/B kit (after post.sh)",
    )
    kit.add_argument("--kit", type=Path, required=True, help="folder with config.json")
    kit.add_argument("--arm", help="only this arm (default: every arm)")
    kit.add_argument("--run", help="only this run, r1, r2, ... (default: every run)")
    kit.add_argument("--runner-name", help="runner.name of the records (default: sol)")
    kit.add_argument(
        "--out-dir",
        type=Path,
        help="default <kit>/records; required with --reviewer-cases",
    )
    kit.add_argument(
        "--check",
        action="store_true",
        help="build and validate the records, write nothing; also before the run",
    )
    kit.add_argument(
        "--reviewer-cases",
        type=Path,
        help="the kit replays the reviewer: the index of its known cases",
    )
    kit.add_argument(
        "--reason-column",
        help="(--reviewer-cases) SCORES.tsv column: does the no name the known fault?",
    )
    kit.add_argument("--cli-version", help="(--reviewer-cases) of the model CLI")
    kit.add_argument("--cli-sha256", help="(--reviewer-cases) of the model CLI")
    kit.set_defaults(func=cmd_kit_records)

    ref = sub.add_parser(
        "reference", help="fold a reference-set run (or stored attempts) into a row"
    )
    ref.add_argument(
        "--reference",
        type=Path,
        default=Path("benchmarks/encodebench_reference_v1.expect.yaml"),
    )
    ref.add_argument(
        "--suite-manifest",
        type=Path,
        default=Path("benchmarks/encodebench_reference_v1.yaml"),
    )
    ref.add_argument(
        "--starts",
        type=Path,
        help="start expectations of a v1 reference file "
        "(default: <reference>.starts.yaml beside <reference>.expect.yaml)",
    )
    ref.add_argument(
        "--trust-roots",
        type=Path,
        help="signing-trust-roots.json that checks the corpus release for the "
        "start audit (default: the one of the run's runtime or of the kit)",
    )
    ref.add_argument("--run-dir", type=Path, help="run folder of run_reference.py")
    ref.add_argument("--kit", type=Path, help="A/B kit that ran the reference units")
    ref.add_argument("--arm", help="(--kit) the arm")
    ref.add_argument("--run", help="(--kit) the run, r1, r2, ...")
    ref.add_argument(
        "--backfilled",
        action="store_true",
        help="(--kit) mark the row as added after the fact",
    )
    ref.add_argument(
        "--caveat",
        action="append",
        help="(--backfilled) a limit of the row; repeatable",
    )
    ref.add_argument(
        "--compare-to",
        metavar="RUN_ID",
        help="compare with this ledger row (default: the last earlier runtime)",
    )
    ref.add_argument(
        "--corpus",
        type=Path,
        help="pinned corpus clone with its provisions (required with --run-dir "
        "and with --queue-results)",
    )
    ref.add_argument(
        "--records-out",
        type=Path,
        help="(--run-dir) local attempt records (default <run-dir>/records.jsonl)",
    )
    ref.add_argument(
        "--queue-results", nargs="*", type=Path, help="queue results.jsonl files"
    )
    ref.add_argument("--encoder-version", help="(--queue-results) runtime version")
    ref.add_argument("--encoder-commit", help="(--queue-results) runtime commit")
    ref.add_argument(
        "--policy-repo", type=Path, help="(--queue-results) policy clone for trees"
    )
    ref.add_argument("--ledger", type=Path, help="JSON-lines ledger to append to")
    ref.add_argument(
        "--dry-run", action="store_true", help="compare, but do not append"
    )
    ref.add_argument("--row-out", type=Path)
    ref.add_argument("--site-run-out", type=Path, help="encodebench.org suite-run file")
    ref.add_argument("--published", help="YYYY-MM-DD for the site run file")
    ref.add_argument(
        "--publish-local-unsigned",
        action="store_true",
        help="allow the site file of this local, unsigned run (labelled a local run)",
    )
    ref.add_argument(
        "--allow-partial",
        action="store_true",
        help="append a run or kit row with unmeasured units or starts to the ledger",
    )
    ref.set_defaults(func=cmd_reference)

    check = sub.add_parser(
        "check-cases", help="stored modules against the answer a check must give"
    )
    check.add_argument("--index", type=Path, required=True)
    check.add_argument("--bundle", type=Path, required=True, help="the stored files")
    check.add_argument("--only", metavar="TEXT", help="cases whose id holds this text")
    check.add_argument("--corpus", type=Path, help="corpus clone, for a start check")
    check.add_argument("--trust-roots", type=Path, help="key file of the release")
    check.set_defaults(func=cmd_check_cases)

    engine = sub.add_parser(
        "engine-cases", help="landed modules on the engine, against the text's answer"
    )
    engine.add_argument("--index", type=Path, required=True)
    engine.add_argument("--bundle", type=Path, required=True, help="the case files")
    engine.add_argument("--policy-repo", type=Path, required=True)
    engine.add_argument(
        "--policy-commit", help="the commit to judge; the default is that of each case"
    )
    engine.add_argument(
        "--engine", type=Path, required=True, action="append", help="may stand twice"
    )
    engine.add_argument("--only", metavar="TEXT", help="cases whose id holds this text")
    engine.set_defaults(func=cmd_engine_cases)

    add_content_read(sub)
    add_engine_check(sub)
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
