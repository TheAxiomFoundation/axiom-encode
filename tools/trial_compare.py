"""A trial, never merged: the findings of two versions beside each other. Counts only."""

import collections
import json
import sys

USED = "complete-source-unit:tests/answered-elsewhere"
before, after = (
    {row["file"]: row for row in map(json.loads, open(name))} for name in sys.argv[1:3]
)
said = collections.Counter()
assert before.keys() == after.keys()
for name, old in before.items():
    new = after[name]
    said["files compared"] += 1
    if "TooLong" in (old["error"], new["error"]):
        said["took too long on one side or both"] += 1
        continue
    said["findings before"] += len(old["found"])
    said["findings after"] += len(new["found"])
    said["notes on used entries after"] += sum(one[1] == USED for one in new["found"])
    if (old["error"], old["found"]) == (new["error"], new["found"]):
        said["files with the same findings, letter for letter"] += 1
        continue
    said["files with other findings"] += 1
    was, now = (collections.Counter(map(tuple, row["found"])) for row in (old, new))
    used = any(one[1] == USED for one in new["found"])
    for one in (was - now).elements():
        said[f"gone: {one[1]}"] += 1
        said["gone in a file that used no entry"] += not used
    for one in (now - was).elements():
        said[f"new: {one[1]}"] += 1
    if old["error"] != new["error"]:
        said[f"other error: {old['error']} / {new['error']}"] += 1
for name, count in sorted(said.items()):
    print(f"{count:8} {name}")
