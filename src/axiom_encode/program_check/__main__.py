"""``python -m axiom_encode.program_check --repo CHECKOUT --head COMMIT``"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from axiom_encode.program_check import programs, rule_files
from axiom_encode.program_check.change import MAIN, Change, CheckError

KEY = "AXIOM_ENCODE_APPLY_SIGNING_PUBLIC_KEY"


def refusals(change: Change, public_key: str | None) -> list[str]:
    """Why the change can't go in; empty if it can."""
    lost = programs.lost_tests(change)
    if change.restores_main:
        return lost
    found = [*programs.problems(change), *rule_files.problems(change, public_key)]
    return [*found, *lost]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m axiom_encode.program_check")
    parser.add_argument("--repo", type=Path, required=True, help="a full clone")
    parser.add_argument("--head", required=True, help="the commit that would be main")
    parser.add_argument("--main-ref", default=MAIN)
    args = parser.parse_args(argv)
    try:
        change = Change(args.repo, args.head, args.main_ref)
        found = refusals(change, os.environ.get(KEY))
    except CheckError as error:
        print(
            f"This change can't be checked, so it is refused: {error}", file=sys.stderr
        )
        return 2
    print(f"Compared {change.head.name} with main at {change.main.name}.")
    if not found:
        print("Program files and rule files: nothing to refuse.")
        return 0
    print("\n".join(["Refused:", *(f"- {point}" for point in found)]), file=sys.stderr)
    print("The rules are in axiom-encode, docs/program-file-check.md.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
