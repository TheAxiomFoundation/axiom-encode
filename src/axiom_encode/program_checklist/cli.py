"""``axiom-encode program-checklist``: the read-only program scorecard."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import resources
from pathlib import Path

import yaml

from ..delivery.scope import corpus_revision_at, read_bundle
from ..unit_classification import read_provision_rows
from .reach import PROGRAM_FILE, walk
from .rulespec import RepoAtRef, module_facts, oracle_pending_ids
from .scorecard import (
    SCHEMA,
    compiles,
    conformance,
    reach_summary,
    rules_of_encoding,
    scope_and_have,
    served,
    validation,
)
from .units import citing_modules, classify, program_modules, scope_rows, unit_states


def _labelled(values: list[str], flag: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values or []:
        label, sep, rest = value.partition("=")
        if not sep or not label or not rest:
            raise SystemExit(f"{flag}: expected LABEL=VALUE, got {value!r}")
        result[label] = rest
    return result


def _provision_files(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for raw in paths:
        path = Path(raw)
        files.extend(sorted(path.rglob("*.jsonl")) if path.is_dir() else [path])
    return files


def _scope_documents(
    args: argparse.Namespace, jurisdiction: str
) -> tuple[list[str], dict]:
    if args.scope_document:
        return list(args.scope_document), {"basis": "documents-given"}
    revision = args.corpus_ref or corpus_revision_at(args.corpus_repo, _now())
    bundle = read_bundle(args.corpus_repo, args.bundle, revision)
    if bundle is None:
        raise SystemExit(f"bundle {args.bundle!r} not found at {revision}")
    layers = set(args.layer or [jurisdiction])
    documents, not_ingested = [], []
    for layer in bundle.get("layers") or []:
        if layer.get("jurisdiction") not in layers:
            continue
        for item in layer.get("screener") or []:
            if item.get("scope") != "in":
                continue
            if item.get("citation_path"):
                documents.append(item["citation_path"])
            else:
                not_ingested.append(str(item.get("key")))
    return sorted(documents), {
        "basis": "bundle-tier1",
        "bundle": args.bundle,
        "corpus_revision": revision,
        "layers": sorted(layers),
        "documents": sorted(documents),
        "documents_not_ingested": sorted(not_ingested),
    }


def _now():
    from datetime import UTC, datetime

    return datetime.now(tz=UTC)


def build(args: argparse.Namespace) -> dict:
    repo = RepoAtRef(args.rulespec, args.ref)
    spec_raw = repo.read(args.program)
    if spec_raw is None:
        raise SystemExit(f"{args.program} not found at {repo.sha}")
    spec = yaml.safe_load(spec_raw)
    program_id = spec["program"]
    outputs = list(spec.get("outputs") or [])
    jurisdiction = program_id.split("/", 1)[0]

    artifact_paths = _labelled(args.artifact, "--artifact")
    if not artifact_paths:
        raise SystemExit("--artifact: at least one compiled artifact is needed")
    artifacts = {
        label: json.loads(Path(path).read_text(encoding="utf-8"))
        for label, path in artifact_paths.items()
    }
    main_label = args.main_engine or next(iter(artifact_paths))
    main = artifacts[main_label]
    reach = walk(main, outputs)
    served_artifact = (
        json.loads(Path(args.served_artifact).read_text(encoding="utf-8"))
        if args.served_artifact
        else None
    )
    every_module = {n.module for n in reach.rules}
    for artifact in [
        *artifacts.values(),
        *([served_artifact] if served_artifact else []),
    ]:
        every_module |= {n.module for n in walk(artifact, outputs).rules}
    every_module.discard(PROGRAM_FILE)
    facts = module_facts(repo, every_module)
    main_summary = reach_summary(reach, facts)

    documents, scope_basis = _scope_documents(args, jurisdiction)
    rows = scope_rows(
        read_provision_rows(_provision_files(args.corpus_provisions)), documents
    )
    heads = sorted({d.split("/", 1)[0] for d in documents}) or [jurisdiction]
    states = unit_states(
        classify(rows),
        cites=citing_modules(repo, heads),
        in_program=program_modules(main),
        reach=reach,
    )
    scope, have = scope_and_have(states)
    scope.update(scope_basis)
    registry = json.loads(
        resources.files("axiom_encode").joinpath("data/check_registry.json").read_text()
    )
    legal_ids = {
        d["name"]: d.get("id")
        for d in main["program"].get("derived", [])
        if d["name"] in outputs
    }
    return {
        "schema": SCHEMA,
        "program": program_id,
        "program_file": args.program,
        "rulespec_ref": repo.sha,
        "corpus_release": args.corpus_release,
        "main_engine": main_label,
        "scope": scope,
        "have": have,
        "rules_of_encoding": rules_of_encoding(registry),
        "reach": main_summary,
        "conformance": conformance(reach, facts),
        "compiles": compiles(
            artifacts,
            _labelled(args.compile_failure, "--compile-failure"),
            outputs,
            facts,
        ),
        "served": served(served_artifact, main_summary, outputs, facts),
        "validation": validation(reach, facts, oracle_pending_ids(repo), legal_ids),
    }


def markdown(card: dict) -> str:
    reach, have, scope = card["reach"], card["have"], card["scope"]
    lines = [
        f"# Program checklist: {card['program']} (rulespec {card['rulespec_ref'][:9]})",
        "",
        "| Question | Answer |",
        "|---|---|",
        f"| 1 Scope | {scope['units']} units: "
        + ", ".join(f"{v} {k}" for k, v in scope["by_class"].items())
        + " |",
        "| 2 Have | "
        + ", ".join(f"{v} {k}" for k, v in have["by_state"].items())
        + " |",
        f"| 3 Rules of encoding | {card['rules_of_encoding']['rules']} rules, each with its enforcing check |",
        "| 4 Conformance | "
        + ", ".join(
            f"{v} {k}" for k, v in card["conformance"]["rules_by_class"].items()
        )
        + f"; {card['conformance']['modules_retired_metadata']} modules with retired metadata,"
        f" {card['conformance']['modules_waived']} waived |",
        "| 5 Compiles | "
        + "; ".join(
            f"{c['engine']}: {c['status']}"
            + (
                f" ({c['reachable_rules']} reachable)"
                if c["status"] == "compiled"
                else f" ({c['reason']})"
            )
            for c in card["compiles"]
        )
        + " |",
        f"| 6 Served | {card['served'].get('served_reachable_rules', card['served'].get('reason'))} |",
        f"| V Validation | {card['validation']['modules_with_tests']} of {card['validation']['modules_read']}"
        f" modules read have tests ({card['validation']['test_cases']} cases) |",
        "",
        f"Reachable rules: {reach['reachable_rules']} ({reach['reachable_derived']} derived,"
        f" {reach['reachable_parameters']} parameters); provision-backed: {reach['provision_backed_rules']};"
        f" hand-written nodes: {len(reach['hand_written_nodes'])}.",
    ]
    return "\n".join(lines) + "\n"


def cmd_program_checklist(args: argparse.Namespace) -> int:
    card = build(args)
    if args.json_out:
        Path(args.json_out).write_text(
            json.dumps(card, indent=2) + "\n", encoding="utf-8"
        )
    text = markdown(card)
    if args.markdown_out:
        Path(args.markdown_out).write_text(text, encoding="utf-8")
    if not args.json_out and not args.markdown_out:
        sys.stdout.write(text)
    return 0


def register_program_checklist_parser(subparsers) -> None:
    parser = subparsers.add_parser(
        "program-checklist",
        help="Read-only program scorecard: scope, have, rules, conformance, compiles, served, validation",
    )
    parser.add_argument("--rulespec", required=True, help="RuleSpec repository clone")
    parser.add_argument("--ref", default="origin/main")
    parser.add_argument(
        "--program", required=True, help="program file path in the repository"
    )
    parser.add_argument(
        "--artifact",
        action="append",
        required=True,
        help="LABEL=PATH of a compiled program artifact, one per engine",
    )
    parser.add_argument(
        "--main-engine", help="label of the artifact that main is measured on"
    )
    parser.add_argument(
        "--compile-failure",
        action="append",
        help="LABEL=REASON for an engine that did not compile",
    )
    parser.add_argument("--served-artifact", help="the artifact the API serves")
    parser.add_argument(
        "--corpus-provisions",
        action="append",
        required=True,
        help="provision JSONL files or folders",
    )
    parser.add_argument(
        "--corpus-release", help="label of the corpus release of those files"
    )
    parser.add_argument("--corpus-repo", help="axiom-corpus clone (program bundles)")
    parser.add_argument(
        "--corpus-ref", help="corpus revision for the bundle (default: latest)"
    )
    parser.add_argument("--bundle", help="program bundle id, e.g. snap")
    parser.add_argument(
        "--layer",
        action="append",
        help="bundle layer(s); default: the program's jurisdiction",
    )
    parser.add_argument(
        "--scope-document",
        action="append",
        help="in-scope document paths (instead of a bundle)",
    )
    parser.add_argument("--json-out")
    parser.add_argument("--markdown-out")
    parser.set_defaults(func=cmd_program_checklist)
