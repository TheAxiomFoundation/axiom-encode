"""A trial, never merged: plain yes-or-no formulas with a capital letter in a name.

Arguments: checkouts of rule files. A plain formula holds only names, and, or, not and
brackets. It prints counts, and the public places of what it finds.
"""

import collections
import re
import sys
from pathlib import Path

import yaml

WORDS = {"and", "or", "not"}


class Loader(yaml.CSafeLoader):
    """Days stay text."""


Loader.yaml_implicit_resolvers = {
    first: [pair for pair in pairs if pair[0] != "tag:yaml.org,2002:timestamp"]
    for first, pairs in yaml.CSafeLoader.yaml_implicit_resolvers.items()
}
SAID: collections.Counter = collections.Counter()
FOUND = []
for root in map(Path, sys.argv[1:]):
    SAID["repositories"] += 1
    for path in sorted(root.rglob("*.yaml")):
        place = path.relative_to(root)
        if place.parts[0].startswith(".") or path.name.endswith(".test.yaml"):
            continue
        data = yaml.load(path.read_bytes(), Loader=Loader)
        rules = data.get("rules") if isinstance(data, dict) else None
        if not isinstance(rules, list):
            continue
        SAID["rule files"] += 1
        for rule in rules:
            for version in (rule.get("versions") or ()) if isinstance(rule, dict) else ():
                formula = version.get("formula") if isinstance(version, dict) else None
                if not isinstance(formula, str) or rule.get("dtype") != "Judgment":
                    continue
                SAID["formulas of Judgments"] += 1
                words = re.findall(r"\w+", formula)
                if not re.fullmatch(r"[\w\s()]+", formula) or not all(
                    re.fullmatch(r"[A-Za-z_]\w*", word) for word in words
                ):
                    continue
                kind = "with and/or" if {"and", "or"} & {*words} else "one name"
                SAID[f"plain formulas, {kind}"] += 1
                names = sorted({w for w in words if w not in WORDS and w != w.lower()})
                if names:
                    SAID[f"PLAIN, WITH A CAPITAL LETTER, {kind}"] += 1
                    FOUND.append((root.name, str(place), rule.get("name"), kind, names))
                if str(rule.get("name")) != str(rule.get("name")).lower():
                    SAID["the rule's own name has a capital letter, plain formula"] += 1
for name, count in sorted(SAID.items()):
    print(f"{count:8} {name}")
for one in FOUND:
    print("  ", *one)
