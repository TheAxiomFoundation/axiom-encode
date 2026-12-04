"""Report-only oracle classification summary for one RuleSpec landing.

``axiom-encode oracle-coverage`` answers a whole-checkout question: is every
executable output mapped, declared pending, or classified not comparable. A
landing (a merge train, a promotion, one signed module) adds a few modules,
and the whole-checkout answer hides what those modules add. A landing whose
outputs are all declared pending passes the coverage gate, and "the oracle
coverage check passed" then reads as "the oracle compared this landing",
which it did not.

This module counts, for the RuleSpec modules of one landing only, how the
coverage classifier sees their executable outputs:

- ``comparable_tested``: an exact PolicyEngine mapping exists and the
  classifier found test evidence for the output. It could be compared; this
  command does not compare it.
- ``comparable_untested``: an exact mapping exists and the classifier found
  no test evidence for the output.
- ``pending_classification``: declared in ``oracle-coverage-pending.yaml``.
  Nobody has decided whether the output is comparable.
- ``known_not_comparable``: the registry classifies the output as out of
  oracle scope, by an exact entry or by a prefix.
- ``unmapped``: no mapping, no prefix and no pending declaration.

Any other status the classifier reports is counted under its own name.

It runs no comparison: neither PolicyEngine nor a composed-program suite. It
never fails on a classification. It exits 0 with a report, or 2 when its
inputs are wrong. It is a counter for a landing record, not a gate.

Run it on the checkout that holds the landing::

    python -m axiom_encode.oracles.policyengine.landing_summary \
        --root /path/to/rulespec-us --base origin/main

``--base`` takes the modules that differ between the merge base of that ref
and ``HEAD``; uncommitted changes are not part of the landing.
``--files-from`` takes an explicit list of checkout-relative paths, one per
line, instead.

A module is a ``.yaml`` or ``.yml`` file under a jurisdiction directory
(``us``, ``us-vt``) or under ``programs``. A module that declares executable
rules but has no classified output is listed under
``modules_not_classified``: the classifier did not attribute its outputs to
that file, so its counts are missing from the totals.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

import yaml
from axiom_oracles.bridges.coverage import build_policyengine_coverage_report

from ...repo_routing import is_composition_policy_repo_root
from .pending import (
    PendingDeclarationError,
    apply_pending_to_report,
    load_pending_declarations,
)

SCHEMA = "axiom-encode/oracle-landing-summary/v1"

COMPARABLE_TESTED = "comparable_tested"
COMPARABLE_UNTESTED = "comparable_untested"

# Printed first and always, also at zero, so two landing records line up.
# Other classifier statuses follow in name order.
_FIXED_CLASSES = (
    COMPARABLE_TESTED,
    COMPARABLE_UNTESTED,
    "pending_classification",
    "known_not_comparable",
    "unmapped",
)
_CLASS_LABELS = {
    COMPARABLE_TESTED: "could be compared (not compared here), has test evidence",
    COMPARABLE_UNTESTED: "could be compared (not compared here), no test evidence",
    "pending_classification": "pending classification (declared debt)",
    "known_not_comparable": "known not comparable",
    "unmapped": "unmapped",
}
_YAML_SUFFIXES = (".yaml", ".yml")
# The classifier reads only ``<module>.test.yaml`` as a companion test.
_TEST_SUFFIX = ".test.yaml"
_JURISDICTION_DIR = re.compile(r"[a-z]{2}(-[a-z0-9]+)*")
_PROGRAMS_DIR = "programs"
_EXECUTABLE_RULE_KINDS = frozenset({"parameter", "derived", "derived_relation"})


class LandingSummaryError(ValueError):
    """The inputs do not describe one landing in one canonical checkout."""


def module_path_for(path: str) -> str | None:
    """Return the RuleSpec module a changed checkout-relative path stands for.

    A companion test (``<module>.test.yaml``) stands for its module. Only
    files under a jurisdiction directory or under ``programs`` are modules:
    top-level ledgers (``oracle-coverage-pending.yaml``), dot-directories
    (``.axiom``, ``.github``), ``_axiom`` directories and other directories
    (``bulk``, ``docs``) are not.
    """

    text = path.strip()
    if not text:
        return None
    pure = PurePosixPath(text)
    if pure.is_absolute() or ".." in pure.parts:
        raise LandingSummaryError(
            f"Changed path must be relative to the checkout: {text}"
        )
    parts = pure.parts
    if len(parts) < 2 or any(part.startswith((".", "_")) for part in parts):
        return None
    if parts[0] != _PROGRAMS_DIR and not _JURISDICTION_DIR.fullmatch(parts[0]):
        return None
    normalized = pure.as_posix()
    if normalized.endswith(_TEST_SUFFIX):
        return normalized[: -len(_TEST_SUFFIX)] + ".yaml"
    if normalized.endswith(_YAML_SUFFIXES):
        return normalized
    return None


def landing_modules(
    root: Path, changed_paths: Iterable[str], *, strict: bool = False
) -> list[str]:
    """Return the sorted modules of a landing that exist in the checkout.

    A path whose module is not in the checkout is skipped (a diff lists
    deleted modules, and a companion test can outlive its module), or refused
    when ``strict`` is set (an explicit list that names a missing module is a
    caller error).
    """

    modules: set[str] = set()
    for path in changed_paths:
        module = module_path_for(path)
        if module is None:
            continue
        if (root / module).is_file():
            modules.add(module)
        elif strict:
            raise LandingSummaryError(
                f"Listed path has no RuleSpec module in the checkout: {path.strip()}"
            )
    return sorted(modules)


def _item_class(item: dict[str, Any]) -> str:
    status = str(item.get("status") or "unknown")
    if status == "comparable":
        return COMPARABLE_TESTED if item.get("tested") else COMPARABLE_UNTESTED
    return status


def _ordered(counts: Counter[str]) -> dict[str, int]:
    ordered = {name: int(counts.get(name, 0)) for name in _FIXED_CLASSES}
    for name in sorted(set(counts) - set(_FIXED_CLASSES)):
        ordered[name] = int(counts[name])
    return ordered


def summarize_landing(report: dict[str, Any], modules: Sequence[str]) -> dict[str, Any]:
    """Count the coverage classes of the given modules' executable outputs.

    ``report`` is a coverage report whose item ``file`` values are relative to
    the checkout, after ``apply_pending_to_report``. ``modules`` are
    checkout-relative module paths.
    """

    wanted = sorted(set(modules))
    by_file: dict[str, Counter[str]] = {module: Counter() for module in wanted}
    for item in report.get("items") or []:
        counts = by_file.get(str(item.get("file") or ""))
        if counts is not None:
            counts[_item_class(item)] += 1

    totals: Counter[str] = Counter()
    rows: list[dict[str, Any]] = []
    for module in wanted:
        counts = by_file[module]
        totals.update(counts)
        rows.append(
            {
                "file": module,
                "outputs": sum(counts.values()),
                "classes": _ordered(counts),
            }
        )
    comparable = (COMPARABLE_TESTED, COMPARABLE_UNTESTED)
    return {
        "schema": SCHEMA,
        "comparison_executed": False,
        "module_count": len(rows),
        "modules_without_outputs": [row["file"] for row in rows if row["outputs"] == 0],
        "modules_not_classified": [],
        "modules_with_comparable_output": sum(
            1 for row in rows if any(row["classes"][name] for name in comparable)
        ),
        "output_count": sum(totals.values()),
        "classes": _ordered(totals),
        "modules": rows,
    }


def _git(root: Path, *args: str) -> str:
    env = {
        key: value for key, value in os.environ.items() if not key.startswith("GIT_")
    }
    env.update(
        {
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_OPTIONAL_LOCKS": "0",
            "GIT_TERMINAL_PROMPT": "0",
        }
    )
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            check=False,
            env=env,
            text=True,
        )
    except OSError as error:
        raise LandingSummaryError(f"git could not run: {error}") from error
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise LandingSummaryError(f"git {' '.join(args)} failed: {detail}")
    return completed.stdout


def changed_paths_from_git(root: Path, base: str) -> tuple[list[str], str, str]:
    """Return paths that differ between the merge base of ``base`` and ``HEAD``.

    The comparison starts at the merge base, so commits that reached ``base``
    after the landing branched do not count. Deleted paths are included: a
    deleted companion test changes the classification of its module, and a
    deleted module is dropped later because it is not in the checkout.
    Returns the paths, the merge-base commit and the ``HEAD`` commit.
    """

    if base.startswith("-"):
        raise LandingSummaryError(f"Base ref must not start with '-': {base}")
    top = Path(_git(root, "rev-parse", "--show-toplevel").strip())
    if top.resolve() != root.resolve():
        raise LandingSummaryError(
            f"--root must be the top of its git checkout; git reports {top}"
        )
    head = _git(root, "rev-parse", "--verify", "HEAD^{commit}").strip()
    base_commit = _git(root, "rev-parse", "--verify", f"{base}^{{commit}}").strip()
    try:
        merge_base = _git(root, "merge-base", base_commit, head).strip()
    except LandingSummaryError as error:
        raise LandingSummaryError(
            f"{base} and HEAD have no common commit in this clone "
            "(unrelated histories, or a shallow clone cut above the merge base)"
        ) from error
    listing = _git(
        root,
        "diff",
        "--name-only",
        "--no-renames",
        "--diff-filter=AMDT",
        "-z",
        merge_base,
        head,
        "--",
    )
    return [path for path in listing.split("\0") if path], merge_base, head


def _declares_executable_rules(path: Path) -> bool:
    """Say whether a module file declares a rule the classifier should count.

    An unreadable or unparsable file counts as declaring one, so that it is
    named and not silently reported as empty.
    """

    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return True
    rules = payload.get("rules") if isinstance(payload, dict) else None
    if not isinstance(rules, list):
        return False
    return any(
        isinstance(rule, dict)
        and rule.get("kind") in _EXECUTABLE_RULE_KINDS
        and rule.get("name")
        for rule in rules
    )


def _worktree_differs_from_head(root: Path) -> bool:
    return bool(_git(root, "status", "--porcelain", "--untracked-files=all").strip())


def build_landing_summary(
    root: Path,
    *,
    base: str | None = None,
    changed_paths: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Classify one checkout and summarize the modules of one landing."""

    if (base is None) == (changed_paths is None):
        raise LandingSummaryError("Give exactly one of a base ref or a path list")
    raw_root = Path(root).expanduser()
    if not raw_root.is_dir() or not is_composition_policy_repo_root(raw_root):
        raise LandingSummaryError(
            f"Root must be the exact canonical rulespec-<country> checkout: {raw_root}"
        )
    checkout = raw_root.resolve(strict=True)

    provenance: dict[str, Any] = {"base": None, "head": None, "worktree_clean": None}
    if base is not None:
        paths, merge_base, head = changed_paths_from_git(checkout, base)
        provenance = {
            "base": merge_base,
            "head": head,
            "worktree_clean": not _worktree_differs_from_head(checkout),
        }
    else:
        paths = list(changed_paths or [])

    modules = landing_modules(checkout, paths, strict=base is None)
    report = build_policyengine_coverage_report(checkout)
    report_root = Path(str(report.get("root") or "")).resolve()
    if report_root != checkout:
        raise LandingSummaryError(
            "The coverage report describes another root, so its file paths "
            f"cannot be matched: report root {report_root}, checkout {checkout}"
        )
    try:
        apply_pending_to_report(report, load_pending_declarations(checkout))
    except PendingDeclarationError as error:
        raise LandingSummaryError(f"oracle-coverage-pending error: {error}") from error

    summary = summarize_landing(report, modules)
    summary["modules_not_classified"] = [
        module
        for module in summary["modules_without_outputs"]
        if _declares_executable_rules(checkout / module)
    ]
    summary["root"] = str(checkout)
    summary.update(provenance)
    return summary


def format_landing_summary(summary: dict[str, Any]) -> str:
    """Render the summary as the lines a landing record carries."""

    classes: dict[str, int] = summary["classes"]
    without = len(summary["modules_without_outputs"])
    lines = [
        "Oracle classification of this landing "
        "(report only; no PolicyEngine comparison was run)",
        f"Root: {summary['root']}",
    ]
    if summary.get("base"):
        lines.append(f"Base: {summary['base']}")
        lines.append(f"Head: {summary['head']}")
        if summary.get("worktree_clean") is False:
            lines.append(
                "Warning: the working tree differs from Head. The module list "
                "comes from committed changes only; uncommitted modules are "
                "not counted, and the classification reads the working tree."
            )
    if summary["module_count"] == 0:
        lines.append("No RuleSpec module is part of this landing.")
    lines.append(
        f"Modules: {summary['module_count']} ({without} without executable outputs)"
    )
    lines.append(f"Executable outputs: {summary['output_count']}")
    for name, count in classes.items():
        lines.append(f"  {_CLASS_LABELS.get(name, name)}: {count}")
    lines.append(
        "Modules with at least one output that could be compared: "
        f"{summary['modules_with_comparable_output']} of {summary['module_count']}"
    )
    for module in summary.get("modules_not_classified") or []:
        lines.append(
            "Warning: not classified, missing from the counts above "
            f"(declares executable rules, no classified output): {module}"
        )
    return "\n".join(lines)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m axiom_encode.oracles.policyengine.landing_summary",
        description=(
            "Report how the PolicyEngine oracle coverage classifier sees the "
            "modules of one landing. Report only: it runs no comparison and "
            "never fails on a classification."
        ),
    )
    parser.add_argument(
        "--root",
        type=Path,
        required=True,
        help="The exact canonical rulespec-<country> checkout that holds the landing",
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--base",
        help=(
            "Git ref the landing is based on; modules that differ between "
            "its merge base with HEAD and HEAD are summarized"
        ),
    )
    source.add_argument(
        "--files-from",
        type=Path,
        help="File with one changed checkout-relative path per line",
    )
    parser.add_argument("--json", action="store_true", help="Output as JSON")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.files_from is not None:
            try:
                listed = args.files_from.read_text(encoding="utf-8").splitlines()
            except (OSError, UnicodeDecodeError) as error:
                raise LandingSummaryError(
                    f"Cannot read --files-from: {error}"
                ) from error
            summary = build_landing_summary(args.root, changed_paths=listed)
        else:
            summary = build_landing_summary(args.root, base=args.base)
    except LandingSummaryError as error:
        print(f"oracle landing summary error: {error}", file=sys.stderr)
        return 2
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print(format_landing_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
