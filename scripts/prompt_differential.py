#!/usr/bin/env python3
"""Compare the first-attempt encoder prompt between two commits, with no model call.

The encoder prompt is built by one large function. A change that is meant to
be neutral for some targets (moving text, adding guidance for one
jurisdiction, a refactor) needs a proof that the rendered prompt of every
other target is byte-identical. This script renders the prompt for a fixed
set of synthetic targets and compares two renders.

    # hashes of the working tree
    python scripts/prompt_differential.py render

    # compare the working tree with a base commit
    python scripts/prompt_differential.py compare --base-ref origin/main

    # a change that is meant to touch only the Taiwan and SNAP targets
    python scripts/prompt_differential.py compare --base-ref origin/main \\
        --expect-changed tw-statute,us-cfr-snap

``compare`` exits 0 when exactly the targets named by ``--expect-changed``
differ (none by default), and 1 otherwise. It prints, per changed target, the
number of added and removed lines; ``--diff-dir`` also writes unified diffs.

The base is rendered from ``git archive`` of the ref in a temporary folder,
by this file of the working tree, so the base commit does not need to
contain this script. Nothing is committed: there is no stored golden prompt
to refresh, and two open pull requests never conflict on one.

The sources are synthetic sentences written for this script. They are not
law text. They carry only the structure that selects prompt branches (a
citation path, numbered paragraphs, a table row, an amount).
"""

from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Target:
    """One synthetic encode request."""

    name: str
    citation: str
    target_file: str
    source: str
    complete_source_unit: bool = True


_EN_PARAGRAPHS = (
    "(1) A person is entitled to the example allowance for a period if the "
    "person satisfies the residence condition.\n"
    "(2) The amount of the example allowance is 100 for each period.\n"
    "(3) Subsection (2) does not apply to a person who is a member of an "
    "excluded group, except where subsection (4) applies.\n"
    "(4) This subsection applies where the person has reached the age of 65.\n"
)
_US_PARAGRAPHS = (
    "(a) General rule. A household is eligible for the example benefit if its "
    "countable income does not exceed the limit in paragraph (b).\n"
    "(b) Limit. The limit is $1,000 per month, increased by $250 for each "
    "additional member.\n"
    "(c) Exception. Paragraph (a) does not apply to a household that the "
    "State agency determines is ineligible under section 9.\n"
)
_TABLE = (
    "Household size | Monthly limit\n"
    "1 | $1,000\n"
    "2 | $1,250\n"
    "3 | $1,500\n"
    "Each additional member | $250\n"
)

TARGETS: tuple[Target, ...] = (
    Target(
        "uk-statute",
        "uk/statute/2020/1/section/1",
        "statutes/2020/1/1.yaml",
        _EN_PARAGRAPHS,
    ),
    Target(
        "uk-regulation",
        "uk/regulation/2020/100/regulation/2",
        "regulations/2020/100/2.yaml",
        _EN_PARAGRAPHS,
    ),
    Target(
        "us-statute-tax", "us/statute/26/9999", "statutes/26/9999.yaml", _US_PARAGRAPHS
    ),
    Target(
        "us-cfr-snap",
        "us/regulation/7/273/999",
        "regulations/7-cfr/273/999.yaml",
        _US_PARAGRAPHS,
    ),
    Target(
        "us-state-manual",
        "us-me/manual/example/program-manual/section-1/block-1",
        "policies/example/program-manual/section-1/block-1.yaml",
        "A household that reports a change within 10 days keeps its benefit "
        "for the month. EXCEPTION: this does not apply to a household that "
        "moved out of the State.\n",
    ),
    Target(
        "us-state-table",
        "us-me/manual/example/program-manual/appendix-a/page-1",
        "policies/example/program-manual/appendix-a/page-1.yaml",
        _TABLE,
    ),
    Target(
        "us-rate-only",
        "us-me/guidance/example/rate-schedule",
        "policies/example/rate-schedule.yaml",
        "The example rate is 5 percent.\n",
    ),
    Target(
        "de-statute",
        "de/statute/beispielg/1",
        "statutes/beispielg/1.yaml",
        "(1) Der Beispielbetrag beträgt 100 Euro je Monat. Satz 1 gilt nicht "
        "für Personen nach Absatz 2.\n(2) Absatz 1 ist nicht anzuwenden, wenn "
        "die Person das 65. Lebensjahr vollendet hat.\n",
    ),
    Target(
        "tw-statute",
        "tw/statute/z9999999/1",
        "statutes/z9999999/1.yaml",
        # Blank-separated blocks and no final newline: the shape of an
        # ingested Taiwanese article.
        "範例津貼之金額，每月為新臺幣一百元。\n\n"
        "有下列情形之一者，不適用前項規定：\n\n"
        "一、未設籍於本國。\n\n"
        "二、年滿六十五歲。",
    ),
    Target(
        "il-statute",
        "il/statute/example/1",
        "statutes/example/1.yaml",
        "(א) סכום הקצבה לדוגמה הוא מאה שקלים חדשים לחודש.\n"
        "(ב) סעיף קטן (א) לא יחול על מי שמלאו לו שישים וחמש שנים.\n",
    ),
    Target(
        "ca-policy",
        "ca/policy/example/schedule-1",
        "policies/example/schedule-1.yaml",
        "Line 1: enter the example amount. Line 2: multiply line 1 by 15%. "
        "Line 3: enter the lesser of line 2 and $500.\n",
    ),
    Target(
        "us-cfr-snap-not-complete",
        "us/regulation/7/273/999",
        "regulations/7-cfr/273/999.yaml",
        _US_PARAGRAPHS,
        complete_source_unit=False,
    ),
)


def render_target(target: Target) -> str:
    """Render the cold first-attempt prompt of one target. Read-only."""

    from axiom_encode.harness import evals

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        source = root / "source.txt"
        source.write_text(target.source, encoding="utf-8")
        workspace = evals.EvalWorkspace(
            root=root,
            source_text_file=source,
            manifest_file=root / "context-manifest.json",
            source_metadata={
                "source_attestation": {
                    "requested_corpus_citation_path": target.citation,
                    "resolved_text_sha256": hashlib.sha256(
                        target.source.encode("utf-8")
                    ).hexdigest(),
                }
            },
        )
        prompt = evals._build_eval_prompt(
            citation=target.citation,
            mode="cold",
            workspace=workspace,
            context_files=[],
            target_file_name=target.target_file,
            include_tests=True,
            runner_backend="codex",
            require_complete_source_unit=target.complete_source_unit,
        )
    # The workspace folder is temporary; a prompt must not depend on it.
    text = str(prompt)
    if str(root) in text:
        raise RuntimeError(f"{target.name}: the prompt contains the temporary path")
    return text


def render_all(out_dir: Path | None = None) -> dict[str, dict[str, object]]:
    """Render every target; optionally write the prompt texts to ``out_dir``."""

    rendered: dict[str, dict[str, object]] = {}
    for target in TARGETS:
        try:
            text = render_target(target)
        except Exception as exc:  # report per target, never hide
            rendered[target.name] = {"error": f"{type(exc).__name__}: {exc}"[:300]}
            continue
        rendered[target.name] = {
            "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "chars": len(text),
        }
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{target.name}.prompt.txt").write_text(text, encoding="utf-8")
    return rendered


def _render_tree(src_root: Path, out_dir: Path) -> dict[str, dict[str, object]]:
    """Render with the ``axiom_encode`` package found under ``src_root``."""

    code = (
        "import json, sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(src_root)!r})\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
        "import axiom_encode\n"
        f"assert Path(axiom_encode.__file__).resolve().is_relative_to(Path({str(src_root)!r}).resolve()), axiom_encode.__file__\n"
        "import prompt_differential as pd\n"
        f"print(json.dumps(pd.render_all(Path({str(out_dir)!r}))))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    if done.returncode != 0:
        raise RuntimeError(f"render failed for {src_root}:\n{done.stderr[-2000:]}")
    return json.loads(done.stdout.strip().splitlines()[-1])


def _extract_ref(ref: str, into: Path) -> Path:
    """Extract ``src/`` of a git ref into a folder; return its ``src`` path."""

    resolved = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--verify", f"{ref}^{{commit}}"],
        capture_output=True,
        text=True,
        check=False,
    )
    if resolved.returncode != 0:
        raise ValueError(f"git cannot resolve the base ref {ref!r}")
    archive = into / "base.tar"
    subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "archive",
            "-o",
            str(archive),
            resolved.stdout.strip(),
            "src",
        ],
        check=True,
    )
    with tarfile.open(archive) as tar:
        tar.extractall(into, filter="data")
    return into / "src"


def compare(
    base: dict[str, dict[str, object]],
    head: dict[str, dict[str, object]],
    expect_changed: set[str],
) -> tuple[list[str], list[str]]:
    """Return (changed target names, problems)."""

    problems: list[str] = []
    changed: list[str] = []
    unknown = expect_changed - set(head)
    if unknown:
        problems.append(f"unknown target in --expect-changed: {sorted(unknown)}")
    for name in sorted(set(base) | set(head)):
        b, h = base.get(name), head.get(name)
        if b is None or h is None:
            problems.append(f"{name}: rendered on one side only")
            continue
        if "error" in b or "error" in h:
            problems.append(f"{name}: render error: {b.get('error') or h.get('error')}")
            continue
        if b["sha256"] != h["sha256"]:
            changed.append(name)
    for name in changed:
        if name not in expect_changed:
            problems.append(f"{name}: prompt changed but is not in --expect-changed")
    for name in sorted(expect_changed & set(head)):
        if name not in changed:
            problems.append(f"{name}: expected to change but is byte-identical")
    return changed, problems


def _line_delta(base_text: str, head_text: str) -> tuple[int, int]:
    added = removed = 0
    for line in difflib.unified_diff(
        base_text.splitlines(), head_text.splitlines(), lineterm="", n=0
    ):
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return added, removed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    render = sub.add_parser("render", help="render the working tree and print hashes")
    render.add_argument("--out-dir", type=Path, help="also write the prompt texts here")
    cmp_parser = sub.add_parser(
        "compare", help="compare the working tree with a base ref"
    )
    cmp_parser.add_argument("--base-ref", required=True)
    cmp_parser.add_argument(
        "--expect-changed",
        default="",
        help="comma-separated target names whose prompt is meant to change",
    )
    cmp_parser.add_argument("--diff-dir", type=Path, help="write unified diffs here")
    sub.add_parser("targets", help="list the target names")
    args = parser.parse_args(argv)

    if args.command == "targets":
        for target in TARGETS:
            print(f"{target.name}\t{target.citation}")
        return 0
    if args.command == "render":
        rendered = _render_tree(
            REPO_ROOT / "src", args.out_dir or Path(tempfile.mkdtemp())
        )
        print(json.dumps(rendered, indent=2, sort_keys=True))
        return 1 if any("error" in value for value in rendered.values()) else 0

    expect = {name.strip() for name in args.expect_changed.split(",") if name.strip()}
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        (tmp_path / "base").mkdir()
        try:
            base_src = _extract_ref(args.base_ref, tmp_path / "base")
        except ValueError as exc:
            print(exc, file=sys.stderr)
            return 2
        base = _render_tree(base_src, tmp_path / "base-out")
        head = _render_tree(REPO_ROOT / "src", tmp_path / "head-out")
        changed, problems = compare(base, head, expect)
        for name in sorted(head):
            if name in changed:
                base_text = (tmp_path / "base-out" / f"{name}.prompt.txt").read_text(
                    encoding="utf-8"
                )
                head_text = (tmp_path / "head-out" / f"{name}.prompt.txt").read_text(
                    encoding="utf-8"
                )
                added, removed = _line_delta(base_text, head_text)
                print(
                    f"CHANGED    {name}: +{added} -{removed} lines, {len(base_text)} -> {len(head_text)} chars"
                )
                if args.diff_dir is not None:
                    args.diff_dir.mkdir(parents=True, exist_ok=True)
                    (args.diff_dir / f"{name}.diff").write_text(
                        "\n".join(
                            difflib.unified_diff(
                                base_text.splitlines(),
                                head_text.splitlines(),
                                f"base/{name}",
                                f"head/{name}",
                                lineterm="",
                            )
                        )
                        + "\n",
                        encoding="utf-8",
                    )
            elif "error" not in head[name]:
                print(f"identical  {name}: {head[name]['chars']} chars")
    for problem in problems:
        print(f"PROBLEM    {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
