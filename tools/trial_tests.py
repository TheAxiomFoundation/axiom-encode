"""A trial, never merged: ``files k/n`` lists the tests of one piece; ``compare a b`` counts."""

import collections
import json
import sys
from pathlib import Path

WORDS = (
    "analyze_complete_source_unit",
    "replay_case",
    "pair_finding",
    "require_complete_source_unit",
)


def files(piece):
    """The test files of main that name the check, spread by the time they take."""
    part, parts = map(int, piece.split("/"))
    texts = {path: path.read_text("utf-8") for path in Path("before/tests").glob("test_*.py")}
    named = [p for p, text in texts.items() if any(word in text for word in WORDS)]
    table = json.loads(Path("before/tests/ci_shard_seconds.json").read_text("utf-8"))
    takes = {p: float(table.get("ordinary", table).get(f"tests/{p.name}", 5)) for p in named}
    loads: list[list] = [[0, n, []] for n in range(parts)]
    for path in sorted(named, key=lambda p: (-takes[p], p.name)):
        least = min(loads)
        least[0] += takes[path]
        least[2].append(f"tests/{path.name}")
    print("\n".join(loads[part][2]))


def rows(folder):
    found = {}
    for path in Path(folder).glob("*.jsonl"):
        for line in path.read_text("utf-8").splitlines():
            row = json.loads(line)
            found[row["test"], row["call"]] = row
    return found


def compare(before, after):
    old, new = rows(before), rows(after)
    said: collections.Counter = collections.Counter()
    refused = {row["test"] for row in old.values() if row["refused"]}
    said["tests that give the check a file"] = len({test for test, _call in old})
    said["tests with a file that main refuses"] = len(refused)
    # A test can hand over the same files in another order.
    again = {(test, row["file"]): row for (test, _call), row in new.items()}
    for key, row in old.items():
        said["files given to the check"] += 1
        said["files that main refuses"] += row["refused"] > 0
        other = new.get(key)
        if other is None or other["file"] != row["file"]:
            said["in another place of its test"] += 1
            other = again.get((key[0], row["file"]))
        if other is None:
            said["NOT GIVEN on the other side"] += 1
            said[f"  not given: {key[0].partition('[')[0]}"] += 1
            continue
        said["files that the head refuses, of these"] += (
            row["refused"] > 0 and other["refused"] > 0
        )
        said["the same findings, letter for letter"] += row["found"] == other["found"]
        said["OTHER FINDINGS"] += row["found"] != other["found"]
        said["REFUSED BY MAIN, NOT BY THE HEAD"] += (
            row["refused"] > 0 and other["refused"] == 0
        )
        for check in {*row["checks"]} - {*other["checks"]}:
            said[f"gone: {check}"] += 1
    said["files at the head alone"] = len(new.keys() - old.keys())
    for name, count in sorted((+said).items()):
        print(f"{count:8} {name}")


if sys.argv[1] == "files":
    files(sys.argv[2])
else:
    compare(*sys.argv[2:4])
