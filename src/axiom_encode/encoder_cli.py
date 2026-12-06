"""Encoder-only ``axiom-encode`` subcommands.

These subcommands write reports, telemetry and local session records. None of
them signs, applies signed bytes, admits, promotes, writes or verifies a
manifest that promotion reads, binds an engine or toolchain pin, or runs as a
check that gates the hosted signing lane. ``axiom_encode.cli`` (code-owner
protected) registers them in its own order and dispatches to them, so the
command surface is unchanged.

This module is not code-owner protected. ``tests/test_cli_signing_boundary.py``
(protected) fails when a module like this one registers or shadows a
signing-lane subcommand, reaches a protected module other than through its
allow-list, or names an environment variable the signing lane trusts. The
helpers at the end of this file are the only ``axiom_encode.cli`` names this
module may call; each resolves ``axiom_encode.cli`` at call time.
"""

import contextlib
import csv
import json
import re
import sys
import tempfile
from collections import Counter
from dataclasses import asdict
from datetime import date
from pathlib import Path
from typing import Any

import yaml
from axiom_oracles.bridges.coverage import (
    build_policyengine_candidate_report,
    build_policyengine_cloud_queue_report,
    build_policyengine_coverage_report,
)

from .concepts import (
    audit_corpus as audit_concept_corpus,
)
from .concepts import (
    load_concept_registry,
)
from .constants import (
    RULESPEC_ATOMIC_MODULE_ROOTS,
    RULESPEC_COMPOSITION_SPEC_ROOT,
)
from .harness.encoding_db import (
    EncodingDB,
    EncodingRun,
    Iteration,
    IterationError,
    ReviewResult,
    ReviewResults,
)
from .harness.eval_board import (
    EvalBoardError,
    eval_board_case_rows,
    eval_board_to_json,
    fold_eval_board,
    render_eval_board_markdown,
    render_eval_board_text,
)
from .harness.validator_pipeline import (
    ValidatorPipeline,
    find_interval_table_reencoding_candidates,
    find_structured_scale_parameter_issue_records,
)
from .oracles.policyengine.pending import (
    PendingDeclarationError,
    apply_pending_to_report,
    load_pending_declarations,
    load_pending_files,
    ratchet_problems,
    sync_repo_pending,
)
from .oracles.policyengine.snap_readiness import build_snap_readiness_report
from .program_scope import ProgramScopeError, sync_program_scope
from .repo_routing import (
    canonical_rulespec_root_identity,
    jurisdiction_subdir_names,
)
from .signing_cli import (
    resolve_canonical_rulespec_checkout as _resolve_canonical_rulespec_checkout,
)

# Same value as axiom_encode.cli.DEFAULT_DB (a test pins the two equal).
DEFAULT_DB = Path.home() / "TheAxiomFoundation" / "axiom-encode" / "encodings.db"


def _load_rulespec_payload(path: Path) -> dict:
    """Load a RuleSpec YAML file and normalize missing/empty content."""
    payload = yaml.safe_load(path.read_text()) or {}
    if not isinstance(payload, dict):
        return {}
    return payload


def _is_composition_rulespec(payload: dict) -> bool:
    """Detect composition modules without depending on one hard-coded path."""
    module = payload.get("module") if isinstance(payload.get("module"), dict) else {}
    marker_values = [
        module.get("kind"),
        module.get("type"),
        module.get("category"),
        module.get("summary"),
    ]
    marker_text = " ".join(str(value) for value in marker_values if value)
    if re.search(r"\bcomposition\b", marker_text, flags=re.IGNORECASE):
        return True

    for rule in payload.get("rules", []) or []:
        if not isinstance(rule, dict):
            continue
        source = rule.get("source")
        if isinstance(source, str) and re.search(
            r"\bcomposition\b", source, flags=re.IGNORECASE
        ):
            return True
    return False


def build_rulespec_inventory(root: Path) -> dict:
    """Build an inventory for one explicit canonical country checkout."""
    checkout = _resolve_canonical_rulespec_checkout(root)
    total_kind_counts: Counter[str] = Counter()
    repo_root_counts: Counter[str] = Counter()
    repo_files = 0
    repo_source_provision_files = 0
    repo_composition_files = 0
    repo_rules = 0

    for rulespec_file in _rulespec_module_paths(checkout):
        payload = _load_rulespec_payload(rulespec_file)
        rules = payload.get("rules", []) or []
        if not isinstance(rules, list):
            rules = []
        is_composition = _is_composition_rulespec(payload)
        relative = rulespec_file.relative_to(checkout)
        root_name = relative.parts[1]

        repo_files += 1
        repo_root_counts[root_name] += 1
        if is_composition:
            repo_composition_files += 1
        else:
            repo_source_provision_files += 1

        for rule in rules:
            if not isinstance(rule, dict):
                continue
            kind = str(rule.get("kind") or "missing")
            total_kind_counts[kind] += 1
            repo_rules += 1

    return {
        "root": str(checkout),
        "total_files": repo_files,
        "source_provision_files": repo_source_provision_files,
        "composition_files": repo_composition_files,
        "total_rules": repo_rules,
        "kind_counts": dict(sorted(total_kind_counts.items())),
        "repos": [
            {
                "repo": checkout.name,
                "files": repo_files,
                "source_provision_files": repo_source_provision_files,
                "composition_files": repo_composition_files,
                "rules": repo_rules,
                "roots": dict(sorted(repo_root_counts.items())),
                "kinds": dict(sorted(total_kind_counts.items())),
            }
        ],
    }


def _rulespec_repos_under(root: Path) -> list[Path]:
    """Compatibility-free wrapper for callers that audit one explicit checkout."""
    return [_resolve_canonical_rulespec_checkout(root)]


def build_interval_table_audit(
    root: Path,
    *,
    include_selector_bounds: bool = False,
) -> dict:
    """Build an inventory of RuleSpecs needing native interval-table re-encoding."""
    audit_root = _resolve_canonical_rulespec_checkout(root)
    issues: list[dict[str, Any]] = []
    files_scanned = 0
    kind_counts: Counter[str] = Counter()

    for repo in _rulespec_repos_under(audit_root):
        for rulespec_file in _rulespec_module_paths(repo):
            files_scanned += 1
            with contextlib.suppress(OSError):
                content = rulespec_file.read_text()
                for issue in find_interval_table_reencoding_candidates(
                    content,
                    include_selector_bounds=include_selector_bounds,
                ):
                    issue_payload = asdict(issue)
                    kind_counts[issue.kind] += 1
                    issue_payload.update(
                        {
                            "repo": repo.name,
                            "path": str(rulespec_file.relative_to(repo)),
                        }
                    )
                    issues.append(issue_payload)
                for issue in find_structured_scale_parameter_issue_records(content):
                    kind_counts[issue.kind] += 1
                    issues.append(
                        {
                            "kind": issue.kind,
                            "rule": issue.rule,
                            "literal": "",
                            "value": None,
                            "message": issue.message,
                            "repo": repo.name,
                            "path": str(rulespec_file.relative_to(repo)),
                        }
                    )

    blocking_issue_count = sum(
        1
        for issue in issues
        if issue["kind"]
        in {
            "non_selector_interval_bound_literal",
            "branch_formula_scale",
            "malformed_parameter_table",
        }
    )

    return {
        "root": str(audit_root),
        "files_scanned": files_scanned,
        "issue_count": len(issues),
        "blocking_issue_count": blocking_issue_count,
        "kind_counts": dict(sorted(kind_counts.items())),
        "issues": issues,
    }


def cmd_program_scope_sync(args):
    """Apply or check one deterministic ProgramSpec scope update."""
    if not args.add and not args.remove:
        raise SystemExit("program-scope-sync requires at least one --add or --remove")
    try:
        result = sync_program_scope(
            repo=args.repo,
            program_spec=args.program_spec,
            scope=args.scope,
            add=args.add,
            remove=args.remove,
            write=not args.check,
        )
    except (OSError, ProgramScopeError) as exc:
        raise SystemExit(f"program-scope-sync failed: {exc}") from exc
    payload = asdict(result)
    if args.json:
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        action = (
            "would update"
            if args.check and result.changed
            else ("updated" if result.changed else "unchanged")
        )
        print(f"{action}: {result.program_spec} scope={result.scope}")
    if args.check and result.changed:
        raise SystemExit(1)


def cmd_compile(args):
    """Compile a RuleSpec YAML file with the Axiom rules engine."""
    if not args.file.exists():
        print(f"File not found: {args.file}")
        sys.exit(1)

    try:
        rulespec_file = args.file.resolve()
        policy_repo_path, axiom_rules_path = _resolve_validation_repo_roots(
            rulespec_file,
            args.axiom_rules_path,
        )
        pipeline = ValidatorPipeline(
            policy_repo_path=policy_repo_path,
            axiom_rules_path=axiom_rules_path,
            axiom_compose_path=_resolve_optional_axiom_compose_path(
                getattr(args, "axiom_compose_path", None)
            ),
            local_corpus_release=None,
            enable_oracles=False,
            rulespec_dependency_roots=_rulespec_dependency_roots_from_args(args),
            axiom_rules_engine_ref=getattr(args, "axiom_rules_engine_ref", None),
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = Path(tmpdir) / "compiled.json"
            result, compiled = pipeline._compile_rulespec_to_artifact(
                rulespec_file,
                output_path,
            )
            if result.returncode != 0:
                raise RuntimeError(result.stderr.strip() or result.stdout.strip())
            if compiled is None:
                raise RuntimeError("RuleSpec compile returned no artifact payload")

        program = compiled.get("program") if isinstance(compiled, dict) else {}
        if not isinstance(program, dict):
            program = {}
        rule_names = [
            item.get("name")
            for key in ("parameters", "derived", "relations")
            for item in (program.get(key) or [])
            if isinstance(item, dict) and item.get("name")
        ]

        if args.json:
            output = {
                "success": True,
                "file": str(rulespec_file),
                "axiom_rules_path": str(axiom_rules_path),
                "rules": rule_names,
                "rule_count": len(rule_names),
            }
            print(json.dumps(output, indent=2, default=str))
        else:
            print(f"Compiled: {rulespec_file}")
            print(f"Axiom rules engine: {axiom_rules_path}")
            print(f"Rules: {len(rule_names)}")
            for name in rule_names:
                print(f"  - {name}")
            print("\nResult: compiled successfully")

        sys.exit(0)

    except Exception as e:
        if args.json:
            output = {
                "success": False,
                "file": str(args.file.resolve()),
                "error": str(e),
            }
            print(json.dumps(output, indent=2))
        else:
            print(f"Compilation failed: {e}")

        sys.exit(1)


def cmd_log(args):
    """Log an encoding run."""
    db = EncodingDB(args.db)

    # Parse errors
    errors_data = json.loads(args.errors) if args.errors else []
    iteration_errors = [
        IterationError(
            error_type=e.get("type", "other"),
            message=e.get("message", ""),
            variable=e.get("variable"),
            fix_applied=e.get("fix"),
        )
        for e in errors_data
    ]

    # Build iterations (simplified: all errors in iteration 1, success in last)
    iterations = []
    for i in range(1, args.iterations + 1):
        is_last = i == args.iterations
        iterations.append(
            Iteration(
                attempt=i,
                duration_ms=args.duration // args.iterations,
                errors=iteration_errors if i == 1 else [],
                success=is_last,
            )
        )

    # Parse review results from --scores.
    review_results = None
    if args.scores:
        s = json.loads(args.scores)
        reviews = []
        for reviewer_name, key in [
            ("rulespec_reviewer", "rulespec"),
            ("formula_reviewer", "formula"),
            ("parameter_reviewer", "param"),
            ("integration_reviewer", "integration"),
        ]:
            score = float(s.get(key, 0))
            reviews.append(
                ReviewResult(
                    reviewer=reviewer_name,
                    passed=score >= 7.0,
                    items_checked=10,
                    items_passed=int(score),
                )
            )
        review_results = ReviewResults(reviews=reviews)

    # Read RuleSpec content.
    rulespec_content = ""
    if args.file.exists():
        rulespec_content = args.file.read_text()

    run = EncodingRun(
        citation=args.citation,
        file_path=str(args.file),
        review_results=review_results,
        iterations=iterations,
        total_duration_ms=args.duration,
        rulespec_content=rulespec_content,
        session_id=args.session,
    )

    db.log_run(run)

    print(f"Logged: {run.id}")
    print(f"  Citation: {args.citation}")
    print(f"  Iterations: {args.iterations}")
    print(f"  Duration: {args.duration}ms")
    if args.session:
        print(f"  Session: {args.session}")
    if review_results:
        passed = sum(1 for r in review_results.reviews if r.passed)
        total = len(review_results.reviews)
        print(f"  Reviews: {passed}/{total} passed")


def cmd_stats(args):
    """Show encoding statistics."""
    if not args.db.exists():
        print(f"Database not found: {args.db}")
        print("Run some encodings first to collect data.")
        sys.exit(1)

    db = EncodingDB(args.db)

    # Iteration stats
    iter_stats = db.get_iteration_stats()
    print("=== Iteration Statistics ===")
    print(f"Total runs: {iter_stats['total_runs']}")
    print(f"Average iterations: {iter_stats['average']:.1f}")
    print(f"First-try success rate: {iter_stats['first_try_rate']:.0f}%")
    print(f"Distribution: {iter_stats['distribution']}")
    print()

    # Error stats
    error_stats = db.get_error_stats()
    print("=== Error Statistics ===")
    print(f"Total errors: {error_stats['total_errors']}")
    if error_stats["counts"]:
        print("By type:")
        for error_type, count in sorted(
            error_stats["counts"].items(), key=lambda x: -x[1]
        ):
            pct = error_stats["percentages"][error_type]
            print(f"  {error_type}: {count} ({pct:.0f}%)")
    print()

    # Improvement suggestions
    print("=== Improvement Suggestions ===")
    if error_stats["counts"]:
        top_error = max(error_stats["counts"].items(), key=lambda x: x[1])
        print(f"Focus on: {top_error[0]} errors ({top_error[1]} occurrences)")
        if top_error[0] == "test":
            print("  → Add more RuleSpec test examples")
        elif top_error[0] == "parse":
            print("  → Clarify RuleSpec syntax")
        elif top_error[0] == "import":
            print("  → Document import patterns better")
    else:
        print("Not enough data yet. Run more encodings.")


def cmd_inventory(args):
    """Show RuleSpec inventory across rulespec-* repos."""
    inventory = build_rulespec_inventory(args.root)

    if args.json:
        print(json.dumps(inventory, indent=2, sort_keys=True))
        return

    print("RuleSpec inventory")
    print(f"Root: {inventory['root']}")
    print(
        "Files: "
        f"{inventory['total_files']} total; "
        f"{inventory['source_provision_files']} source/provision; "
        f"{inventory['composition_files']} composition"
    )
    print(f"Rules: {inventory['total_rules']}")
    print(f"Kinds: {_format_counter(inventory['kind_counts'])}")
    print()

    for repo in inventory["repos"]:
        print(
            f"{repo['repo']}: "
            f"files={repo['files']} "
            f"source/provision={repo['source_provision_files']} "
            f"composition={repo['composition_files']} "
            f"rules={repo['rules']} "
            f"roots={_format_counter(repo['roots'])}"
        )


def cmd_interval_table_audit(args):
    """Show RuleSpecs that should be re-encoded with native interval tables."""
    report = build_interval_table_audit(
        args.root,
        include_selector_bounds=args.include_selector_bounds,
    )

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print("Interval table re-encoding audit")
        print(f"Root: {report['root']}")
        print(f"Files scanned: {report['files_scanned']}")
        print(
            f"Issues: {report['issue_count']} "
            f"({report['blocking_issue_count']} blocking)"
        )
        print(f"Kinds: {_format_counter(report['kind_counts'])}")
        print()
        if not report["issues"]:
            print("No interval-table re-encoding candidates found.")
        else:
            limit = max(0, int(args.limit))
            for issue in report["issues"][:limit]:
                literal = f" for `{issue['literal']}`" if issue.get("literal") else ""
                print(
                    f"{issue['repo']}/{issue['path']}: "
                    f"{issue['kind']} in `{issue['rule']}`{literal}"
                )
                print(f"  {issue['message']}")
            remaining = len(report["issues"]) - limit
            if remaining > 0:
                print(f"... {remaining} more issue(s) omitted")

    if args.fail_on_issues and report["blocking_issue_count"]:
        sys.exit(1)


def cmd_oracle_candidates(args):
    """Show candidate outputs for expanding oracle coverage."""
    if args.oracle != "policyengine":
        print(f"Unsupported oracle: {args.oracle}")
        sys.exit(2)

    root = _resolve_canonical_rulespec_checkout(args.root)
    report = build_policyengine_candidate_report(root, program=args.program)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        sys.exit(0)

    print("PolicyEngine oracle candidates")
    print(f"Root: {report['root']}")
    if args.program:
        print(f"Program: {args.program}")
    print(f"Candidates: {report['total_candidates']}")
    print(f"Categories: {_format_counter(report['category_counts'])}")
    print(f"Priorities: {_format_counter(report['priority_counts'])}")
    print(f"Coverage status: {_format_counter(report['coverage_status_counts'])}")
    if not report.get("policyengine_variables_available"):
        print("PolicyEngine variables: unavailable; exact-variable hints omitted")

    items = report["items"]
    if items:
        print()
        print(f"Top candidates (first {args.limit}):")
        for item in items[: args.limit]:
            target = item.get("policyengine_variable") or item.get(
                "policyengine_parameter"
            )
            target_suffix = f" -> {target}" if target else ""
            tested = "tested" if item.get("tested") else "untested"
            weight = item.get("policybench_household_weight")
            weight_suffix = (
                f" policybench={weight:.2f}%"
                if isinstance(weight, (int, float))
                else ""
            )
            print(
                f"  - [{item['priority']}] {item['category']} "
                f"{item['legal_id']}{target_suffix} ({tested}{weight_suffix})"
            )
            print(f"    {item['recommendation']}")
            if item.get("rationale"):
                print(f"    current rationale: {item['rationale']}")


def cmd_cloud_queue(args):
    """Export deterministic work items for future cloud-parallel encoding."""
    if args.oracle != "policyengine":
        print(f"Unsupported oracle: {args.oracle}")
        sys.exit(2)

    root = _resolve_canonical_rulespec_checkout(args.root)
    country = root.name.removeprefix("rulespec-")
    report = build_policyengine_cloud_queue_report(
        root,
        country=country,
        program=args.program,
        include_deferred_jurisdictions=not args.exclude_deferred_jurisdictions,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        sys.exit(0)

    print("PolicyEngine cloud-parallel work queue")
    print(f"Schema: {report['schema']}")
    print(f"Root: {report['root']}")
    print(f"Country: {report['country']}")
    if args.program:
        print(f"Program: {args.program}")
    print(f"Items: {report['total_items']}")
    print(f"Actions: {_format_counter(report['action_counts'])}")
    print(f"Priorities: {_format_counter(report['priority_counts'])}")

    items = report["items"]
    if items:
        print()
        print(f"Top work items (first {args.limit}):")
        for item in items[: args.limit]:
            state = f" [{item['state']}]" if item.get("state") else ""
            print(
                f"  - [{item.get('priority') or 'unprioritized'}] "
                f"{item['action']} {item['policyengine_variable']}{state} "
                f"-> {item['target_repo']}"
            )
            print(f"    locks: {', '.join(item['lock_scopes'])}")
        if len(items) > args.limit:
            print(f"  - ... {len(items) - args.limit} more")

    sys.exit(0)


def _pending_sync_authorized_prefixes(
    root: Path,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return new-entry and existing legacy report path prefixes."""

    nested_checkout = root / root.name
    if nested_checkout.is_dir() and not nested_checkout.is_symlink():
        content_checkout = nested_checkout
        display_prefix = f"{root.name}/"
        country = root.name.removeprefix("rulespec-")
        jurisdictions = sorted(
            child.name
            for child in content_checkout.iterdir()
            if child.is_dir()
            and not child.is_symlink()
            and re.fullmatch(rf"{re.escape(country)}(?:-[a-z0-9]+)*", child.name)
        )
    else:
        content_checkout = root
        display_prefix = ""
        country = root.name.removeprefix("rulespec-")
        jurisdictions = sorted(
            jurisdiction_subdir_names(root, allow_composition_specs=True)
        )

    prefixes = [
        f"{display_prefix}{jurisdiction}/{module_root}/"
        for jurisdiction in jurisdictions
        for module_root in sorted(RULESPEC_ATOMIC_MODULE_ROOTS)
    ]
    legacy_prefixes = [
        f"{display_prefix}{jurisdiction}/manual/" for jurisdiction in jurisdictions
    ]
    programs_dir = content_checkout / RULESPEC_COMPOSITION_SPEC_ROOT
    if programs_dir.is_dir() and not programs_dir.is_symlink():
        prefixes.extend(
            f"{display_prefix}{RULESPEC_COMPOSITION_SPEC_ROOT}/{child.name}/"
            for child in sorted(programs_dir.iterdir())
            if child.is_dir()
            and not child.is_symlink()
            and re.fullmatch(rf"{re.escape(country)}(?:-[a-z0-9]+)*", child.name)
        )
    return tuple(prefixes), tuple(legacy_prefixes)


def cmd_oracle_coverage_pending(args):
    """Check or synchronize one exact checkout's declared-pending ratchet."""
    root = _resolve_composition_rulespec_checkout(args.root)
    if args.pending_command == "sync":
        report = build_policyengine_coverage_report(root)
        authorized_prefixes, existing_legacy_prefixes = (
            _pending_sync_authorized_prefixes(root)
        )
        try:
            existing_pending_ids = set(load_pending_declarations(root))
        except PendingDeclarationError as error:
            print(f"oracle-coverage-pending error: {error}", file=sys.stderr)
            sys.exit(2)

        unmapped = [
            item["legal_id"]
            for item in report.get("items") or []
            if item.get("status") == "unmapped"
            and str(item.get("legal_id") or "").partition(":")[0].split("-", 1)[0]
            == root.name.removeprefix("rulespec-")
            and (
                str(item.get("file") or "").startswith(authorized_prefixes)
                or (
                    item.get("legal_id") in existing_pending_ids
                    and str(item.get("file") or "").startswith(existing_legacy_prefixes)
                )
            )
        ]
        try:
            result = sync_repo_pending(
                repo_root=root,
                unmapped_legal_ids=unmapped,
                source=args.source,
                since=args.since or date.today().isoformat(),
                issue=args.issue,
            )
        except PendingDeclarationError as error:
            print(f"oracle-coverage-pending error: {error}", file=sys.stderr)
            sys.exit(2)
        verb = "Updated" if result["changed"] else "Unchanged"
        print(
            f"{verb} {result['path']}: {result['count']} declared "
            f"(+{len(result['added'])} added, "
            f"-{len(result['dropped'])} drained)."
        )
        sys.exit(0)

    report = build_policyengine_coverage_report(root, program=args.program)
    try:
        files = load_pending_files(root)
        apply_pending_to_report(report, _declarations_or_raise(files))
        problems = ratchet_problems(report, files)
    except PendingDeclarationError as error:
        print(f"oracle-coverage-pending error: {error}", file=sys.stderr)
        sys.exit(2)
    pending = report.get("pending") or {}
    if args.json:
        print(
            json.dumps(
                {"pending": pending, "problems": problems},
                indent=2,
                sort_keys=True,
            )
        )
        sys.exit(1 if problems else 0)
    print("PolicyEngine oracle-coverage pending ratchet")
    print(f"Root: {root}")
    print(
        f"Declared: {pending.get('declared', 0)} "
        f"applied: {len(pending.get('applied') or [])} "
        f"stale: {len(pending.get('stale') or [])}"
    )
    if problems:
        print(f"Pending ratchet failed ({len(problems)}):", file=sys.stderr)
        for problem in problems[:50]:
            print(f"- {problem}", file=sys.stderr)
        if len(problems) > 50:
            print(f"- ... {len(problems) - 50} more", file=sys.stderr)
        sys.exit(1)
    print("Pending ratchet passed.")
    sys.exit(0)


def _declarations_or_raise(files):
    from .oracles.policyengine.pending import declarations_from_files

    return declarations_from_files(files)


def cmd_classify(args):
    """Emit PolicyEngine oracle mappings for a canonical state content root."""
    from axiom_encode.oracles.policyengine.classifier import (
        classify_rulespec_repo,
        emit_us_yaml_block,
    )

    state = args.state.lower()
    if re.fullmatch(r"[a-z]{2}", state) is None:
        print(
            f"--state must be a two-letter state code: {args.state!r}", file=sys.stderr
        )
        sys.exit(1)
    repo = args.repo.resolve()
    expected_identity = f"rulespec-us/us-{state}"
    if canonical_rulespec_root_identity(repo) != expected_identity:
        print(
            "--repo must be the exact canonical state content root "
            f"{expected_identity}: {repo}",
            file=sys.stderr,
        )
        sys.exit(1)

    classifications = classify_rulespec_repo(
        repo_root=repo,
        jurisdiction=f"us-{state}",
        program=args.program,
    )
    block = emit_us_yaml_block(classifications, program=args.program)

    if args.write_us_yaml is None:
        print(block)
        sys.exit(0)

    target = args.write_us_yaml.resolve()
    if not target.is_file():
        print(f"--write-us-yaml target not found: {target}", file=sys.stderr)
        sys.exit(1)

    import re as _re

    text = target.read_text()
    # Remove existing bulk prefix entries for this state (each starts with
    # `legal_id_prefix: us-<state>:` and runs until the next list item or
    # top-level key).
    bulk_pattern = _re.compile(
        rf"^  - legal_id_prefix: us-{state}:.*?(?=^  - |^[a-z]|\Z)",
        _re.MULTILINE | _re.DOTALL,
    )
    text_without_bulk = bulk_pattern.sub("", text)
    text_without_bulk = _re.sub(r"\n{3,}", "\n\n", text_without_bulk)

    appendix = block
    if "prefixes:" in text_without_bulk:
        new_text = text_without_bulk.replace("prefixes:", appendix + "\n\nprefixes:", 1)
    else:
        new_text = text_without_bulk.rstrip() + "\n\n" + appendix + "\n"

    target.write_text(new_text)
    print(
        f"Wrote {len(classifications)} entries for us-{state} to {target} "
        f"(removed bulk legal_id_prefix entries for the same state).",
        file=sys.stderr,
    )
    sys.exit(0)


def cmd_snap_readiness(args):
    """Report SNAP corpus, RuleSpec, and Microcosm oracle readiness."""
    root = args.root.resolve()
    corpus_root = args.corpus_path.resolve()
    report = build_snap_readiness_report(root, corpus_root=corpus_root)

    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return

    print("SNAP encoding readiness")
    print(f"Root: {report['root']}")
    print(f"Corpus: {report['corpus_root']}")
    print(f"Modules: {report['total_modules']}")
    print(f"Status: {_format_counter(report['status_counts'])}")
    print()

    for item in report["items"]:
        blockers = item.get("blockers") or []
        blocker_suffix = f" blockers={'; '.join(blockers)}" if blockers else ""
        print(
            f"{item['repo']}: "
            f"status={item['status']} "
            f"corpus={item['corpus_snap_provisions']} "
            f"files={item['rulespec_files']} "
            f"outputs={item['executable_outputs']} "
            f"tests={item['companion_test_files']} "
            f"microcosm_config={str(item['policyengine_populace_configured']).lower()} "
            f"program_module={str(item['program_module_exists']).lower()}"
            f"{blocker_suffix}"
        )


def cmd_calibration(args):
    """Show review results summary across recent runs."""
    if not args.db.exists():
        print(f"Database not found: {args.db}")
        sys.exit(1)

    db = EncodingDB(args.db)
    runs = db.get_recent_runs(limit=args.limit)

    # Filter to runs with review results
    runs_with_reviews = [r for r in runs if r.review_results]

    if not runs_with_reviews:
        print("No runs with review results yet.")
        print("Use --scores when logging runs to enable review summaries.")
        return

    print("=== Calibration Report ===\n")
    print(f"Runs with reviews: {len(runs_with_reviews)}")
    print()

    # Per-reviewer pass rates
    reviewer_stats: dict[str, list[bool]] = {}
    for run in runs_with_reviews:
        for review in run.review_results.reviews:
            reviewer_stats.setdefault(review.reviewer, []).append(review.passed)

    print("Reviewer Pass Rates:")
    print("-" * 50)
    print(f"{'Reviewer':<25} {'Passed':>8} {'Total':>8} {'Rate':>8}")
    print("-" * 50)

    for reviewer, results in sorted(reviewer_stats.items()):
        passed = sum(1 for r in results if r)
        total = len(results)
        rate = passed / total * 100 if total > 0 else 0
        print(f"{reviewer:<25} {passed:>8} {total:>8} {rate:>7.0f}%")

    print()

    # Per-run breakdown
    print("Per-Run Breakdown:")
    print("-" * 70)
    print(f"{'Citation':<25} {'Passed':>8} {'Total':>8} {'Crit':>8} {'Iter':>6}")
    print("-" * 70)

    for run in runs_with_reviews[-10:]:  # Last 10
        rr = run.review_results
        passed = sum(1 for r in rr.reviews if r.passed)
        total = len(rr.reviews)
        critical = rr.total_critical_issues
        citation = run.citation[:25]
        print(
            f"{citation:<25} {passed:>8} {total:>8} {critical:>8} {run.iterations_needed:>6}"
        )


def cmd_runs(args):
    """List recent runs."""
    if not args.db.exists():
        print(f"Database not found: {args.db}")
        sys.exit(1)

    db = EncodingDB(args.db)
    runs = db.get_recent_runs(limit=args.limit)

    if not runs:
        print("No encoding runs found.")
        return

    print(f"{'ID':<10} {'Citation':<30} {'Iter':<5} {'Time':<8} {'Result'}")
    print("-" * 70)

    for run in runs:
        result = "✓" if run.success else "✗"
        time_s = run.total_duration_ms / 1000
        print(
            f"{run.id:<10} {run.citation:<30} {run.iterations_needed:<5} {time_s:>6.1f}s {result}"
        )


def cmd_concepts_audit(args):
    """Walk one or more rules/rulespec roots and report concept drift."""
    registry = load_concept_registry()
    path_filter = (
        re.compile(args.path_filter, re.IGNORECASE) if args.path_filter else None
    )
    findings = audit_concept_corpus(
        [Path(r).expanduser() for r in args.roots],
        registry,
        path_filter=path_filter,
        name_prefixes=tuple(args.name_prefix) if args.name_prefix else None,
    )
    if args.json:
        payload = [
            {
                "kind": f.kind,
                "name": f.name,
                "anchor": f.anchor,
                "site_paths": [str(p) for p in f.site_paths],
                "detail": f.detail,
                "nearby_producers": list(f.nearby_producers),
                "accepted_producers": list(f.accepted_producers),
            }
            for f in findings
        ]
        print(json.dumps({"findings": payload, "count": len(findings)}, indent=2))
        return
    by_kind: dict[str, list] = {}
    for f in findings:
        by_kind.setdefault(f.kind, []).append(f)
    print(f"Concept-drift findings: {len(findings)}")
    for kind in (
        "blocked_synonym",
        "canonical_conflict",
        "anchored_ref_miss",
        "missing_producer",
    ):
        items = by_kind.get(kind, [])
        if not items:
            continue
        print(f"\n[{kind}] {len(items)}")
        for f in items:
            if len(f.accepted_producers) > 1 and kind != "anchored_ref_miss":
                anchor = " @ one of " + ", ".join(f.accepted_producers)
            else:
                anchor = f" @ {f.anchor}" if f.anchor else ""
            nearby = (
                f" (nearby: {', '.join(f.nearby_producers[:4])})"
                if f.nearby_producers
                else ""
            )
            print(f"  - {f.name}{anchor} — {len(f.site_paths)} site(s){nearby}")


def _run_log_repo_paths(repos_arg):
    """Resolve rulespec repo checkouts to index apply-manifests from."""
    if not repos_arg:
        raise ValueError(
            "run-log-export requires at least one explicit --repos checkout"
        )
    repos = [
        _resolve_canonical_rulespec_checkout(
            Path(repo),
            label="Run-log RuleSpec checkout",
        )
        for repo in repos_arg
    ]
    if len(set(repos)) != len(repos):
        raise ValueError("run-log-export --repos contains a duplicate checkout")
    return repos


def cmd_run_log_spec(args):
    """Print the machine-readable pipeline stage DAG."""
    from .run_log import pipeline_spec_dict

    print(json.dumps(pipeline_spec_dict(), indent=2, sort_keys=True))


def cmd_run_log_export(args):
    """Backfill run-log JSONL from encodings.db + apply-manifests."""
    from .run_log_export import export_backfill

    repos = _run_log_repo_paths(getattr(args, "repos", None))
    report = export_backfill(
        Path(args.db), repos, log_dir=args.log_dir, limit=args.limit
    )
    print(json.dumps(report, indent=2, sort_keys=True))


def cmd_run_log_publish(args):
    """Fold run-log JSONL into committed dashboard artifacts."""
    from .run_log import run_log_dir
    from .run_log_export import publish

    log_dir = args.log_dir or run_log_dir(None)
    meta = publish(log_dir, Path(args.out), max_detail_runs=args.max_detail_runs)
    print(json.dumps(meta, indent=2, sort_keys=True))


def cmd_run_log_staleness(args):
    """Fail (exit 1) when the published run-log has gone stale."""
    from .run_log import run_log_dir
    from .run_log_export import check_staleness

    log_dir = args.log_dir or run_log_dir(None)
    result = check_staleness(Path(args.out), log_dir, max_lag_hours=args.max_lag_hours)
    print(json.dumps(result, indent=2, sort_keys=True))
    if not result["ok"]:
        sys.exit(1)


def cmd_eval_board(args):
    """Fold eval-suite outputs into an N-runner model-capability board."""
    try:
        board = fold_eval_board(
            [Path(entry) for entry in args.results],
            allow_partial=args.allow_partial,
            allow_mixed_toolchains=args.allow_mixed_toolchains,
        )
    except EvalBoardError as exc:
        print(str(exc))
        sys.exit(1)

    if args.csv_out:
        rows = eval_board_case_rows(board)
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("w", newline="") as fh:
            fieldnames = list(rows[0].keys()) if rows else []
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            if fieldnames:
                writer.writeheader()
                writer.writerows(rows)

    if args.markdown_out:
        rendered_markdown = render_eval_board_markdown(board)
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(rendered_markdown)

    if args.json:
        print(json.dumps(eval_board_to_json(board), indent=2))
    else:
        print(render_eval_board_text(board))


def cmd_session_start(args):
    """Start a new session."""
    db = EncodingDB(args.db)
    from . import __version__

    session = db.start_session(
        model=args.model,
        cwd=args.cwd or str(Path.cwd()),
        axiom_encode_version=__version__,
    )

    # Output just the session ID for hooks to capture
    print(session.id)


def cmd_session_end(args):
    """End a session."""
    db = EncodingDB(args.db)
    db.end_session(args.session)
    print(f"Session {args.session} ended")


def cmd_log_event(args):
    """Log an event to a session."""
    db = EncodingDB(args.db)

    metadata = {}
    if args.metadata:
        try:
            metadata = json.loads(args.metadata)
        except json.JSONDecodeError:
            pass

    event = db.log_event(
        session_id=args.session,
        event_type=args.type,
        tool_name=args.tool,
        content=args.content,
        metadata=metadata,
    )

    print(f"Event {event.sequence}: {event.event_type}")


def cmd_sessions(args):
    """List recent sessions."""
    db = EncodingDB(args.db)
    sessions = db.get_recent_sessions(limit=args.limit)

    if not sessions:
        print("No sessions found.")
        return

    print(
        f"{'ID':<10} {'Started':<20} {'Events':<8} {'Model':<15} {'Version':<10} {'Status'}"
    )
    print("-" * 82)

    for s in sessions:
        started = s.started_at.strftime("%Y-%m-%d %H:%M") if s.started_at else "?"
        status = "ended" if s.ended_at else "active"
        model = s.model[:15] if s.model else "-"
        version = s.axiom_encode_version[:10] if s.axiom_encode_version else "-"
        print(
            f"{s.id:<10} {started:<20} {s.event_count:<8} {model:<15} {version:<10} {status}"
        )


def cmd_session_show(args):
    """Show a session transcript."""
    db = EncodingDB(args.db)

    session = db.get_session(args.session_id)
    if not session:
        print(f"Session not found: {args.session_id}")
        sys.exit(1)

    events = db.get_session_events(args.session_id)

    if args.json:
        output = {
            "session": {
                "id": session.id,
                "started_at": session.started_at.isoformat()
                if session.started_at
                else None,
                "ended_at": session.ended_at.isoformat() if session.ended_at else None,
                "model": session.model,
                "cwd": session.cwd,
                "axiom_encode_version": session.axiom_encode_version,
                "event_count": session.event_count,
            },
            "events": [
                {
                    "sequence": e.sequence,
                    "timestamp": e.timestamp.isoformat() if e.timestamp else None,
                    "type": e.event_type,
                    "tool": e.tool_name,
                    "content": e.content[:500]
                    if e.content
                    else "",  # Truncate long content
                    "metadata": e.metadata,
                }
                for e in events
            ],
        }
        print(json.dumps(output, indent=2))
    else:
        print(f"Session: {session.id}")
        print(f"Model: {session.model}")
        print(f"Axiom Encode: {session.axiom_encode_version or '-'}")
        print(f"Started: {session.started_at}")
        print(f"Ended: {session.ended_at or 'active'}")
        print(f"Events: {session.event_count}")
        print("-" * 60)

        for e in events:
            time_str = e.timestamp.strftime("%H:%M:%S") if e.timestamp else "?"
            tool_str = f" [{e.tool_name}]" if e.tool_name else ""
            content_preview = (
                (e.content[:80] + "...")
                if e.content and len(e.content) > 80
                else (e.content or "")
            )

            print(f"{e.sequence:3}. [{time_str}] {e.event_type}{tool_str}")
            if content_preview:
                print(f"     {content_preview}")


def cmd_session_stats(args):
    """Show session statistics."""
    db = EncodingDB(args.db)
    stats = db.get_session_stats()

    print("=== Session Statistics ===")
    print(f"Total sessions: {stats['total_sessions']}")
    print(f"Avg events/session: {stats['avg_events_per_session']}")
    print()

    if stats["event_type_counts"]:
        print("Event types:")
        for event_type, count in sorted(
            stats["event_type_counts"].items(), key=lambda x: -x[1]
        ):
            print(f"  {event_type}: {count}")
        print()

    if stats["tool_usage"]:
        print("Top tools:")
        for tool, count in list(stats["tool_usage"].items())[:10]:
            print(f"  {tool}: {count}")


def cmd_sync_transcripts(args):
    """Sync local transcripts to Supabase."""
    from .supabase_sync import sync_transcripts_to_supabase

    print(
        f"Syncing transcripts{f' for session {args.session}' if args.session else ''}..."
    )

    try:
        stats = sync_transcripts_to_supabase(session_id=args.session)
        print(
            f"Done! {stats['synced']} synced, {stats['failed']} failed of {stats['total']} total"
        )
    except ValueError as e:
        print(f"Error: {e}")
        print(
            "Set AXIOM_ENCODE_SUPABASE_URL and "
            "AXIOM_ENCODE_SUPABASE_SECRET_KEY environment variables"
        )
        sys.exit(1)


def cmd_transcript_stats(args):
    """Show local transcript database stats."""
    from .supabase_sync import get_local_transcript_stats

    stats = get_local_transcript_stats()

    if not stats.get("exists"):
        print("No local transcript database found")
        print("Transcripts are created automatically when subagents complete")
        return

    print("=== Local Transcript Stats ===")
    print(f"Total transcripts: {stats['total']}")
    print(f"Unsynced: {stats['unsynced']}")
    print(f"Synced: {stats['synced']}")
    print()

    if stats.get("by_type"):
        print("By agent type:")
        for agent_type, count in sorted(stats["by_type"].items(), key=lambda x: -x[1]):
            print(f"  {agent_type}: {count}")


def cmd_sync_agent_sessions(args):
    """Sync agent sessions to Supabase."""
    from .supabase_sync import sync_agent_sessions_to_supabase

    print(f"Syncing agent sessions{f' for {args.session}' if args.session else ''}...")

    try:
        stats = sync_agent_sessions_to_supabase(
            session_id=args.session,
            include_all=getattr(args, "all", False) is True,
        )
        print(
            f"Done! {stats['synced']} synced, {stats['failed']} failed of {stats['total']} total"
        )
    except ValueError as e:
        print(f"Error: {e}")
        print(
            "Set AXIOM_ENCODE_SUPABASE_URL and "
            "AXIOM_ENCODE_SUPABASE_SECRET_KEY environment variables"
        )
        sys.exit(1)


def cmd_sync_applied_runs(args):
    """Backfill Supabase encoding_runs from applied-rulespec manifests."""
    from .supabase_sync import sync_applied_manifest_runs

    missing = [repo for repo in args.repos if not Path(repo).is_dir()]
    if missing:
        for repo in missing:
            print(f"Repo checkout not found: {repo}")
        sys.exit(1)

    try:
        stats = sync_applied_manifest_runs(
            [Path(repo) for repo in args.repos],
            dry_run=getattr(args, "dry_run", False) is True,
        )
    except ValueError as e:
        print(f"Error: {e}")
        print(
            "Set AXIOM_ENCODE_SUPABASE_URL and "
            "AXIOM_ENCODE_SUPABASE_SECRET_KEY environment variables"
        )
        sys.exit(1)

    print(
        f"manifests={stats['total']} synced={stats['synced']} "
        f"failed={stats['failed']} skipped={stats['skipped']} "
        f"preserved={stats.get('preserved', 0)}"
    )
    if stats["failed"]:
        sys.exit(1)


def register_log_parser(subparsers) -> None:
    """Register the ``log`` subcommand (called from ``axiom_encode.cli.main``)."""
    # log command
    log_parser = subparsers.add_parser("log", help="Log an encoding run to encoding DB")
    log_parser.add_argument("--citation", required=True, help="Legal citation")
    log_parser.add_argument(
        "--file", type=Path, required=True, help="Path to RuleSpec YAML file"
    )
    log_parser.add_argument(
        "--iterations", type=int, default=1, help="Number of iterations"
    )
    log_parser.add_argument(
        "--errors", type=str, default="[]", help="Errors as JSON array"
    )
    log_parser.add_argument(
        "--duration", type=int, default=0, help="Total duration in ms"
    )
    log_parser.add_argument(
        "--scores",
        type=str,
        help="Reviewer scores as JSON {rulespec,formula,param,integration}",
    )
    log_parser.add_argument(
        "--session", type=str, help="Session ID to link this run to"
    )
    log_parser.add_argument("--db", type=Path, default=Path("encodings.db"))


def register_stats_parser(subparsers) -> None:
    """Register the ``stats`` subcommand (called from ``axiom_encode.cli.main``)."""
    # stats command
    stats_parser = subparsers.add_parser("stats", help="Show encoding statistics")
    stats_parser.add_argument("--db", type=Path, default=Path("encodings.db"))


def register_inventory_parser(subparsers) -> None:
    """Register the ``inventory`` subcommand (called from ``axiom_encode.cli.main``)."""
    # inventory command
    inventory_parser = subparsers.add_parser(
        "inventory", help="Show RuleSpec inventory for one canonical checkout"
    )
    inventory_parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    inventory_parser.add_argument("--json", action="store_true", help="Output as JSON")


def register_interval_table_audit_parser(subparsers) -> None:
    """Register the ``interval-table-audit`` subcommand (called from ``axiom_encode.cli.main``)."""
    interval_table_audit_parser = subparsers.add_parser(
        "interval-table-audit",
        help="Report RuleSpecs that should be re-encoded with native interval tables",
    )
    interval_table_audit_parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    interval_table_audit_parser.add_argument(
        "--include-selector-bounds",
        action="store_true",
        help=(
            "Also report currently allowed inline selector bounds as future "
            "re-encoding inventory"
        ),
    )
    interval_table_audit_parser.add_argument(
        "--limit",
        type=int,
        default=50,
        help="Maximum issues to print in text mode",
    )
    interval_table_audit_parser.add_argument(
        "--fail-on-issues",
        action="store_true",
        help=(
            "Exit non-zero when any blocking interval-table re-encoding issue "
            "is found; selector inventory remains non-blocking"
        ),
    )
    interval_table_audit_parser.add_argument(
        "--json",
        action="store_true",
        help="Output as JSON",
    )


def register_oracle_coverage_pending_parser(subparsers) -> None:
    """Register the ``oracle-coverage-pending`` subcommand (called from ``axiom_encode.cli.main``)."""
    # oracle-coverage-pending command — declared-pending ratchet
    pending_parser = subparsers.add_parser(
        "oracle-coverage-pending",
        help=(
            "Check the declared oracle-coverage pending ratchet for one "
            "canonical checkout."
        ),
    )
    pending_sub = pending_parser.add_subparsers(dest="pending_command", required=True)

    pending_check = pending_sub.add_parser(
        "check",
        help=(
            "Enforce the pending ratchet: fail on undeclared unmapped outputs, "
            "stale declarations, or ceiling overflow."
        ),
    )
    pending_check.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    pending_check.add_argument(
        "--program",
        default=None,
        help="Restrict the ratchet to a program label such as snap or tax",
    )
    pending_check.add_argument(
        "--json", action="store_true", help="Output the pending summary as JSON"
    )

    pending_sync = pending_sub.add_parser(
        "sync",
        help=(
            "Atomically rewrite one exact checkout's declaration to its current "
            "unmapped outputs."
        ),
    )
    pending_sync.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    pending_sync.add_argument(
        "--source",
        default="bulk",
        help="Source label for newly declared outputs (default: bulk)",
    )
    pending_sync.add_argument(
        "--since",
        default=None,
        help="ISO date for newly declared outputs (default: today)",
    )
    pending_sync.add_argument(
        "--issue",
        default=None,
        help="Optional tracking issue URL to retain in the declaration",
    )


def register_classify_parser(subparsers) -> None:
    """Register the ``classify`` subcommand (called from ``axiom_encode.cli.main``)."""
    # classify command — emit us.yaml mapping entries for a state's encoded outputs
    classify_parser = subparsers.add_parser(
        "classify",
        help=(
            "Emit PolicyEngine oracle mapping entries (us.yaml) for a canonical "
            "rulespec-us/us-<state> content root, using the requested program's "
            "adapter catalog as the "
            "single source of truth for rule-name to PE-variable matches."
        ),
    )
    classify_parser.add_argument(
        "--state",
        required=True,
        help="Two-letter state code (e.g., 'ma'); must match rulespec-us/us-ma.",
    )
    classify_parser.add_argument(
        "--program",
        default="snap",
        help=(
            "Program label. Supported adapter catalogs include snap, medicaid, "
            "chip, aca_ptc, and health."
        ),
    )
    classify_parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Exact canonical rulespec-us/us-<state> content root",
    )
    classify_parser.add_argument(
        "--write-us-yaml",
        type=Path,
        default=None,
        help=(
            "Optional path to a us.yaml file. When provided, the command rewrites the file "
            "in place: existing bulk legal_id_prefix entries for this state are removed, "
            "and per-rule mapping entries are inserted before the prefixes: section. When "
            "omitted, the YAML fragment is written to stdout for review."
        ),
    )


def register_oracle_candidates_parser(subparsers) -> None:
    """Register the ``oracle-candidates`` subcommand (called from ``axiom_encode.cli.main``)."""
    oracle_candidates_parser = subparsers.add_parser(
        "oracle-candidates",
        help="Show candidate RuleSpec outputs for expanding oracle coverage",
    )
    oracle_candidates_parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    oracle_candidates_parser.add_argument(
        "--oracle",
        choices=["policyengine"],
        default="policyengine",
        help="Oracle registry to inspect",
    )
    oracle_candidates_parser.add_argument(
        "--program",
        default=None,
        help="Restrict report to a program label such as snap or tax",
    )
    oracle_candidates_parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Maximum candidates to print in text mode",
    )
    oracle_candidates_parser.add_argument(
        "--json", action="store_true", help="Output as JSON"
    )


def register_cloud_queue_parser(subparsers) -> None:
    """Register the ``cloud-queue`` subcommand (called from ``axiom_encode.cli.main``)."""
    cloud_queue_parser = subparsers.add_parser(
        "cloud-queue",
        help=(
            "Export deterministic PolicyEngine parity work items for future "
            "cloud-parallel encoding"
        ),
    )
    cloud_queue_parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    cloud_queue_parser.add_argument(
        "--oracle",
        choices=["policyengine"],
        default="policyengine",
        help="Oracle surface inventory to inspect",
    )
    cloud_queue_parser.add_argument(
        "--program",
        default=None,
        help="Restrict queue to a program label such as snap or tax",
    )
    cloud_queue_parser.add_argument(
        "--exclude-deferred-jurisdictions",
        action="store_true",
        help="Exclude deferred jurisdiction source-ingestion tasks from the queue",
    )
    cloud_queue_parser.add_argument(
        "--limit",
        type=int,
        default=25,
        help="Maximum work items to print in text mode",
    )
    cloud_queue_parser.add_argument(
        "--json", action="store_true", help="Output as JSON"
    )


def register_snap_readiness_parser(subparsers) -> None:
    """Register the ``snap-readiness`` subcommand (called from ``axiom_encode.cli.main``)."""
    snap_readiness_parser = subparsers.add_parser(
        "snap-readiness",
        help="Report SNAP corpus, RuleSpec, and Microcosm oracle readiness by state repo",
    )
    snap_readiness_parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="Exact canonical rulespec-us checkout",
    )
    _add_required_corpus_path_argument(snap_readiness_parser)
    snap_readiness_parser.add_argument(
        "--json", action="store_true", help="Output as JSON"
    )


def register_calibration_parser(subparsers) -> None:
    """Register the ``calibration`` subcommand (called from ``axiom_encode.cli.main``)."""
    # calibration command
    calibration_parser = subparsers.add_parser(
        "calibration", help="Show review pass-rate metrics"
    )
    calibration_parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    calibration_parser.add_argument("--limit", type=int, default=50)


def register_runs_parser(subparsers) -> None:
    """Register the ``runs`` subcommand (called from ``axiom_encode.cli.main``)."""
    # runs command
    runs_parser = subparsers.add_parser("runs", help="List recent encoding runs")
    runs_parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    runs_parser.add_argument("--limit", type=int, default=20)


def register_concepts_audit_parser(subparsers) -> None:
    """Register the ``concepts-audit`` subcommand (called from ``axiom_encode.cli.main``)."""
    concepts_audit_parser = subparsers.add_parser(
        "concepts-audit",
        help="Report canonical-concept drift across sibling rules/rulespec repos",
    )
    concepts_audit_parser.add_argument(
        "--roots",
        nargs="+",
        type=Path,
        required=True,
        help=(
            "Exact canonical country checkouts or direct jurisdiction roots "
            "(e.g. ~/rulespec-us ~/rulespec-us/us-co)"
        ),
    )
    concepts_audit_parser.add_argument(
        "--path-filter",
        default=None,
        help="Optional regex applied to file paths to narrow the walk",
    )
    concepts_audit_parser.add_argument(
        "--name-prefix",
        action="append",
        default=None,
        help="Restrict findings to identifiers with this prefix (repeatable)",
    )
    concepts_audit_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit findings as JSON instead of human-readable text",
    )


def register_run_log_export_parser(subparsers) -> None:
    """Register the ``run-log-export`` subcommand (called from ``axiom_encode.cli.main``)."""
    run_log_export_parser = subparsers.add_parser(
        "run-log-export",
        help=(
            "Backfill axiom_encode.run_log.v1 JSONL from encodings.db + signed "
            "apply-manifests (absent fields null; never fabricated)"
        ),
    )
    run_log_export_parser.add_argument("--db", type=Path, required=True)
    run_log_export_parser.add_argument(
        "--log-dir",
        type=Path,
        required=True,
        help="Explicit run-log output directory",
    )
    run_log_export_parser.add_argument(
        "--repos",
        nargs="+",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkouts to index",
    )
    run_log_export_parser.add_argument("--limit", type=int, default=100000)


def register_run_log_publish_parser(subparsers) -> None:
    """Register the ``run-log-publish`` subcommand (called from ``axiom_encode.cli.main``)."""
    run_log_publish_parser = subparsers.add_parser(
        "run-log-publish",
        help=(
            "Fold run-log JSONL into committed dashboard artifacts "
            "(pipeline spec + folded runs + capped events)"
        ),
    )
    run_log_publish_parser.add_argument("--log-dir", type=Path, default=None)
    run_log_publish_parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help=(
            "Dashboard data dir to write run_log_*.json into "
            "(e.g. axiom-oracles/dashboard/public/data)"
        ),
    )
    run_log_publish_parser.add_argument("--max-detail-runs", type=int, default=800)


def register_run_log_staleness_parser(subparsers) -> None:
    """Register the ``run-log-staleness`` subcommand (called from ``axiom_encode.cli.main``)."""
    run_log_staleness_parser = subparsers.add_parser(
        "run-log-staleness",
        help=(
            "Freshness guard: exit non-zero if the published run-log lags the "
            "source beyond --max-lag-hours (corpus staleness-guard analog)"
        ),
    )
    run_log_staleness_parser.add_argument("--log-dir", type=Path, default=None)
    run_log_staleness_parser.add_argument("--out", type=Path, required=True)
    run_log_staleness_parser.add_argument("--max-lag-hours", type=float, default=24.0)


def register_run_log_spec_parser(subparsers) -> None:
    """Register the ``run-log-spec`` subcommand (called from ``axiom_encode.cli.main``)."""
    subparsers.add_parser(
        "run-log-spec",
        help="Print the machine-readable pipeline stage DAG (renderer input)",
    )


def register_program_scope_sync_parser(subparsers) -> None:
    """Register the ``program-scope-sync`` subcommand (called from ``axiom_encode.cli.main``)."""
    program_scope_parser = subparsers.add_parser(
        "program-scope-sync",
        help="Deterministically update one axiom-compose ProgramSpec scope",
    )
    program_scope_parser.add_argument(
        "--repo",
        type=Path,
        required=True,
        help="Exact canonical rulespec-<country> checkout",
    )
    program_scope_parser.add_argument(
        "--program-spec",
        type=Path,
        required=True,
        help="ProgramSpec path, relative to --repo",
    )
    program_scope_parser.add_argument(
        "--scope",
        required=True,
        help="Scope key to update, such as federal or state",
    )
    program_scope_parser.add_argument(
        "--add",
        action="append",
        default=[],
        help="Module path to add without jurisdiction prefix or .yaml (repeatable)",
    )
    program_scope_parser.add_argument(
        "--remove",
        action="append",
        default=[],
        help="Module path to remove without jurisdiction prefix or .yaml (repeatable)",
    )
    program_scope_parser.add_argument(
        "--check",
        action="store_true",
        help="Do not write; exit nonzero when the requested scope state differs",
    )
    program_scope_parser.add_argument(
        "--json", action="store_true", help="Output the sync result as JSON"
    )


def register_compile_parser(subparsers) -> None:
    """Register the ``compile`` subcommand (called from ``axiom_encode.cli.main``)."""
    # compile command
    compile_parser = subparsers.add_parser(
        "compile", help="Compile a RuleSpec YAML file with the Axiom rules engine"
    )
    compile_parser.add_argument("file", type=Path, help="Path to RuleSpec YAML file")
    compile_parser.add_argument(
        "--as-of",
        default=None,
        help="Date for temporal resolution (YYYY-MM-DD, default: today)",
    )
    compile_parser.add_argument("--json", action="store_true", help="Output as JSON")
    compile_parser.add_argument(
        "--axiom-rules-engine-path",
        dest="axiom_rules_path",
        metavar="AXIOM_RULES_ENGINE_PATH",
        type=Path,
        required=True,
        help="Exact axiom-rules-engine checkout (no sibling discovery)",
    )
    compile_parser.add_argument(
        "--axiom-rules-engine-ref",
        dest="axiom_rules_engine_ref",
        default=None,
        help=(
            "Full 40-hex axiom-rules-engine commit that overrides the "
            "toolchain-declared engine pin"
        ),
    )
    compile_parser.add_argument(
        "--axiom-compose-path",
        type=Path,
        help="Exact axiom-compose executable for composition modules (no discovery)",
    )
    _add_rulespec_dependency_root_argument(compile_parser)


def register_eval_board_parser(subparsers) -> None:
    """Register the ``eval-board`` subcommand (called from ``axiom_encode.cli.main``)."""
    eval_board_parser = subparsers.add_parser(
        "eval-board",
        help=(
            "Fold one or more eval-suite results.json outputs into an "
            "N-runner model-capability board"
        ),
    )
    eval_board_parser.add_argument(
        "results",
        type=Path,
        nargs="+",
        help=(
            "eval-suite results.json files or suite output directories; "
            "runs fold only when suite name, case identities, corpus "
            "release identity, and score-affecting execution identity "
            "(checkout locations ignored) all match"
        ),
    )
    eval_board_parser.add_argument(
        "--allow-partial",
        action="store_true",
        help=(
            "Fold incomplete suite runs; missing case cells render as not "
            "run and per-runner rates cover only the cases that ran"
        ),
    )
    eval_board_parser.add_argument(
        "--allow-mixed-toolchains",
        action="store_true",
        help=(
            "Fold runs whose score-affecting execution identities differ "
            "(encoder, rules engine, RuleSpec content/toolchain/waivers, "
            "PolicyEngine runtime); the mismatch is recorded in the board "
            "instead of refusing the fold"
        ),
    )
    eval_board_parser.add_argument(
        "--markdown-out",
        type=Path,
        default=None,
        help="Optional path to write the rendered Markdown board",
    )
    eval_board_parser.add_argument(
        "--csv-out",
        type=Path,
        default=None,
        help="Optional path to write the per-case grid as CSV",
    )
    eval_board_parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the machine-readable board JSON instead of text",
    )


def register_session_start_parser(subparsers) -> None:
    """Register the ``session-start`` subcommand (called from ``axiom_encode.cli.main``)."""
    # session-start command
    session_start_parser = subparsers.add_parser(
        "session-start", help="Start a new session (called by SessionStart hook)"
    )
    session_start_parser.add_argument("--model", default="", help="Model name")
    session_start_parser.add_argument("--cwd", default="", help="Working directory")
    session_start_parser.add_argument("--db", type=Path, default=DEFAULT_DB)


def register_session_end_parser(subparsers) -> None:
    """Register the ``session-end`` subcommand (called from ``axiom_encode.cli.main``)."""
    # session-end command
    session_end_parser = subparsers.add_parser(
        "session-end", help="End a session (called by SessionEnd hook)"
    )
    session_end_parser.add_argument("--session", required=True, help="Session ID")
    session_end_parser.add_argument("--db", type=Path, default=DEFAULT_DB)


def register_log_event_parser(subparsers) -> None:
    """Register the ``log-event`` subcommand (called from ``axiom_encode.cli.main``)."""
    # log-event command
    log_event_parser = subparsers.add_parser(
        "log-event", help="Log an event to a session (called by hooks)"
    )
    log_event_parser.add_argument("--session", required=True, help="Session ID")
    log_event_parser.add_argument("--type", required=True, help="Event type")
    log_event_parser.add_argument(
        "--tool", default=None, help="Tool name (for tool events)"
    )
    log_event_parser.add_argument("--content", default="", help="Event content")
    log_event_parser.add_argument("--metadata", default="{}", help="Metadata as JSON")
    log_event_parser.add_argument("--db", type=Path, default=DEFAULT_DB)


def register_sessions_parser(subparsers) -> None:
    """Register the ``sessions`` subcommand (called from ``axiom_encode.cli.main``)."""
    # sessions command
    sessions_parser = subparsers.add_parser("sessions", help="List recent sessions")
    sessions_parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    sessions_parser.add_argument("--limit", type=int, default=20)


def register_session_show_parser(subparsers) -> None:
    """Register the ``session-show`` subcommand (called from ``axiom_encode.cli.main``)."""
    # session-show command
    session_show_parser = subparsers.add_parser(
        "session-show", help="Show a session transcript"
    )
    session_show_parser.add_argument("session_id", help="Session ID")
    session_show_parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    session_show_parser.add_argument(
        "--json", action="store_true", help="Output as JSON"
    )


def register_session_stats_parser(subparsers) -> None:
    """Register the ``session-stats`` subcommand (called from ``axiom_encode.cli.main``)."""
    # session-stats command
    session_stats_parser = subparsers.add_parser(
        "session-stats", help="Show session statistics"
    )
    session_stats_parser.add_argument("--db", type=Path, default=DEFAULT_DB)


def register_sync_transcripts_parser(subparsers) -> None:
    """Register the ``sync-transcripts`` subcommand (called from ``axiom_encode.cli.main``)."""
    # sync-transcripts command
    sync_transcripts_parser = subparsers.add_parser(
        "sync-transcripts", help="Sync local transcripts to Supabase"
    )
    sync_transcripts_parser.add_argument(
        "--session", default=None, help="Only sync specific session"
    )


def register_transcript_stats_parser(subparsers) -> None:
    """Register the ``transcript-stats`` subcommand (called from ``axiom_encode.cli.main``)."""
    # transcript-stats command
    subparsers.add_parser(
        "transcript-stats", help="Show local transcript database stats"
    )


def register_sync_agent_sessions_parser(subparsers) -> None:
    """Register the ``sync-agent-sessions`` subcommand (called from ``axiom_encode.cli.main``)."""
    # sync-agent-sessions command
    sync_agent_parser = subparsers.add_parser(
        "sync-agent-sessions", help="Sync agent sessions to Supabase"
    )
    sync_agent_parser.add_argument(
        "--session", default=None, help="Only sync specific session"
    )
    sync_agent_parser.add_argument(
        "--all",
        action="store_true",
        help="Sync every local session, including broad agent history",
    )


def register_sync_applied_runs_parser(subparsers) -> None:
    """Register the ``sync-applied-runs`` subcommand (called from ``axiom_encode.cli.main``)."""
    sync_applied_parser = subparsers.add_parser(
        "sync-applied-runs",
        help=(
            "Backfill Supabase encoding_runs from applied-rulespec manifests "
            "committed in rulespec repo checkouts"
        ),
    )
    sync_applied_parser.add_argument(
        "repos",
        nargs="+",
        type=Path,
        help="Paths to rulespec repo checkouts to scan",
    )
    sync_applied_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List the runs that would sync without writing to Supabase",
    )


# The only axiom_encode.cli names this module calls (allow-listed in
# tests/test_cli_signing_boundary.py). Each looks the name up at call time,
# so this module never imports axiom_encode.cli at import time.


def _add_required_corpus_path_argument(*args, **kwargs):
    from . import cli as _protected_cli

    return _protected_cli._add_required_corpus_path_argument(*args, **kwargs)


def _add_rulespec_dependency_root_argument(*args, **kwargs):
    from . import cli as _protected_cli

    return _protected_cli._add_rulespec_dependency_root_argument(*args, **kwargs)


def _format_counter(*args, **kwargs):
    from . import cli as _protected_cli

    return _protected_cli._format_counter(*args, **kwargs)


def _resolve_composition_rulespec_checkout(*args, **kwargs):
    from . import cli as _protected_cli

    return _protected_cli._resolve_composition_rulespec_checkout(*args, **kwargs)


def _resolve_optional_axiom_compose_path(*args, **kwargs):
    from . import cli as _protected_cli

    return _protected_cli._resolve_optional_axiom_compose_path(*args, **kwargs)


def _resolve_validation_repo_roots(*args, **kwargs):
    from . import cli as _protected_cli

    return _protected_cli._resolve_validation_repo_roots(*args, **kwargs)


def _rulespec_dependency_roots_from_args(*args, **kwargs):
    from . import cli as _protected_cli

    return _protected_cli._rulespec_dependency_roots_from_args(*args, **kwargs)


def _rulespec_module_paths(*args, **kwargs):
    from . import cli as _protected_cli

    return _protected_cli._rulespec_module_paths(*args, **kwargs)
