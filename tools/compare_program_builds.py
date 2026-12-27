"""A trial that is never merged: compare two builds of the program files of rulespec-us.

compare_program_builds.py OLD NEW: two folders that tools/build_program_artifacts.py
wrote. It compares each file byte for byte, and says where a file differs.
"""

from __future__ import annotations

import difflib
import json
import sys
from pathlib import Path


def differences(old, new, at: str = "") -> list[str]:
    if isinstance(old, dict) and isinstance(new, dict):
        found = []
        for key in [*old, *(key for key in new if key not in old)]:
            if key not in old or key not in new:
                one = old.get(key, new.get(key))
                side = "only old" if key in old else "only new"
                found.append(f"{at}.{key}: {side}: {json.dumps(one)[:300]}")
            else:
                found += differences(old[key], new[key], f"{at}.{key}")
        return found
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [f"{at}: {len(old)} entries, now {len(new)}"]
        pairs = enumerate(zip(old, new, strict=True))
        return [d for i, (a, b) in pairs for d in differences(a, b, f"{at}[{i}]")]
    same = type(old) is type(new) and old == new
    return [] if same else [f"{at}: {json.dumps(old)[:200]} -> {json.dumps(new)[:200]}"]


def main(old: Path, new: Path) -> int:
    names = sorted({path.name for folder in (old, new) for path in folder.iterdir()})
    equal, other = [], []
    for name in names:
        if not (old / name).exists() or not (new / name).exists():
            other.append(name)
            print(f"ONLY {'OLD' if (old / name).exists() else 'NEW'} {name}")
            continue
        before, after = (old / name).read_bytes(), (new / name).read_bytes()
        if before == after:
            equal.append(name)
            continue
        other.append(name)
        print(f"\nDIFFERS {name}: {len(before)} bytes, now {len(after)}")
        if name.endswith(".json"):
            found = differences(json.loads(before), json.loads(after))
            print(f"  {len(found)} differences in what the file says")
            print("\n".join(f"  {line}" for line in found[:12]))
        elif name.endswith(".yaml"):
            texts = [data.decode().splitlines() for data in (before, after)]
            lines = list(difflib.unified_diff(*texts, "old", "new", lineterm="", n=2))
            print("\n".join(f"  {line[:260]}" for line in lines[:60]))
    for kind in (".compiled.json", ".rulespec.yaml", ".joined.tar", "manifest.json"):
        same = sum(name.endswith(kind) for name in equal)
        print(f"{kind}: {same} equal, {sum(n.endswith(kind) for n in other)} differ")
    return bool(other)


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]), Path(sys.argv[2])))
