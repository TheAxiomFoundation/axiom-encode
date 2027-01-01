"""``python -m axiom_encode.program_check --repo CHECKOUT --head COMMIT``"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from axiom_encode.program_check import composed, programs, rule_files
from axiom_encode.program_check.change import MAIN, Change, CheckError, changes

KEY = "AXIOM_ENCODE_APPLY_SIGNING_PUBLIC_KEY"


def refusals(
    change: Change, public_key: str | None, writer: composed.Writer | None = None
) -> list[str]:
    """Why the change can't go in; empty if it can."""
    lost = programs.lost_tests(change)
    if change.restores_main:
        return lost
    found = programs.problems(change, writer)
    found += rule_files.problems(change, public_key)
    return [*found, *lost]


def nothing_to_compare(steps: list[Change]) -> str | None:
    """A sentence for a run that can't say anything, so that green isn't misread."""
    if not steps:
        return "the commit is on main already, as on a push or a daily run"
    if rule_files.stands_at_the_root(steps[0].main):
        return (
            "the rule files of this repository stand at its root, not in a folder for "
            "each jurisdiction, and this check isn't for that yet"
        )
    return None


def _writer(args: argparse.Namespace) -> composed.Writer | None:
    if args.composer is None or args.engine is None:
        return None
    return composed.Writer(
        composer=args.composer,
        engine=args.engine,
        repository=args.repository or args.repo.resolve().name,
        public_key=os.environ.get(KEY),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m axiom_encode.program_check")
    parser.add_argument("--repo", type=Path, required=True, help="a full clone")
    parser.add_argument("--head", required=True, help="the commit that would be main")
    parser.add_argument("--main-ref", default=MAIN)
    parser.add_argument(
        "--pins",
        action="store_true",
        help="only print the commits of the tools that main names, if the change has a "
        "program of the composer",
    )
    for name, means in (
        ("--composer", "the axiom-compose program"),
        ("--engine", "the axiom-rules-engine program"),
    ):
        parser.add_argument(name, type=Path, help=means)
    parser.add_argument("--repository", help="its name, if the clone has another one")
    args = parser.parse_args(argv)
    found = []
    try:
        steps = changes(args.repo, args.head, args.main_ref)
        if args.pins:
            if any(map(composed.has_a_program, steps)):
                pins = composed.pins(steps[0].main)
                print("\n".join(f"{name}={commit}" for name, commit in pins.items()))
            return 0
        if why := nothing_to_compare(steps):
            print(f"::notice title=Program files::Nothing was compared: {why}.")
            return 0
        for change in steps:
            print(f"From {change.before.name} to {change.after.name}")
            found += refusals(change, os.environ.get(KEY), _writer(args))
            for note in change.notes:
                said = " ".join(note.split())
                print(f"::notice title=Program files::On main already: {said}")
    except CheckError as error:
        print(
            f"This change can't be checked, so it is refused: {error}", file=sys.stderr
        )
        return 2
    if not found:
        print("Program files and rule files: nothing to refuse.")
        return 0
    print("\n".join(["Refused:", *(f"- {point}" for point in found)]), file=sys.stderr)
    print("The rules are in axiom-encode, docs/program-file-check.md.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
