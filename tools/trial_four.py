"""A trial, never merged: how some words are written in the rule files of a checkout. It
looks at the nodes of each file and prints counts only."""

import collections
import re
import sys
from pathlib import Path

import yaml

root = Path(sys.argv[1])
FOUND: collections.Counter = collections.Counter()
FILES: dict[str, set] = collections.defaultdict(set)


def note(what: str, path: Path) -> None:
    FOUND[what] += 1
    FILES[what].add(path)


def pairs(node: object) -> list:
    return node.value if isinstance(node, yaml.MappingNode) else []


def under(node: object, key: str) -> list:
    return [value for name, value in pairs(node) if name.value == key]


def items(node: object, key: str) -> list:
    lists = [one for one in under(node, key) if isinstance(one, yaml.SequenceNode)]
    return [item for one in lists for item in one.value]


def kind(node: object) -> str:
    if not isinstance(node, yaml.ScalarNode):
        return "no word"
    return "in quotes" if node.style else node.tag.rpartition(":")[2]


def walk(node: object, path: Path, seen: set) -> None:
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, yaml.ScalarNode):
        if kind(node) == "str" and re.fullmatch(r"[-+]?0[0-9]+", node.value):
            note("(4) a word like 08 without quotes, anywhere", path)
        if kind(node) == "timestamp":
            note("a day without quotes, anywhere", path)
        return
    for one in node.value:
        for part in one if isinstance(one, tuple) else (one,):
            walk(part, path, seen)
    for name, _value in pairs(node):
        if kind(name) == "timestamp":
            note("a key that is a day without quotes", path)


for path in sorted(root.rglob("*.y*ml")):
    place = path.relative_to(root).parts
    if path.suffix not in (".yaml", ".yml") or place[0].startswith("."):
        continue
    if path.name.endswith(".test.yaml") or "programs" in place[:2]:
        continue
    try:
        file = yaml.compose(path.read_bytes(), Loader=yaml.CSafeLoader)
    except yaml.YAMLError:
        FOUND["no YAML"] += 1
        continue
    rules = [one for one in items(file, "rules") if isinstance(one, yaml.MappingNode)]
    if not rules:
        FOUND["no rule file"] += 1
        continue
    FOUND["rule files"] += 1
    walk(file, path, set())
    for key, right in (("imports", yaml.SequenceNode), ("module", yaml.MappingNode)):
        for value in under(file, key):
            if not isinstance(value, right) and kind(value) != "null":
                note(f"{key} of another shape", path)
    for module in under(file, "module"):
        for source in under(module, "source_verification"):
            for value in under(source, "corpus_citation_path"):
                if kind(value) not in ("str", "in quotes"):
                    note(f"a corpus_citation_path that is {kind(value)}", path)
    for rule in rules:
        FOUND["rules"] += 1
        for name in under(rule, "name"):
            if kind(name) not in ("str", "in quotes"):
                note(f"a name that is {kind(name)}", path)
        for place_ in (rule, *items(rule, "versions")):
            for formula in under(place_, "formula"):
                if kind(formula) == "float":
                    note("(1) a formula that is a decimal without quotes", path)
            for key in ("effective_from", "from"):
                for day in under(place_, key):
                    if kind(day) != "in quotes":
                        note(f"(2) a first day that is {kind(day)}", path)
            for key in ("effective_to", "to"):
                for day in under(place_, key):
                    if kind(day) == "null":
                        note(f"(3) a last day that is {day.value!r}", path)
                    elif kind(day) != "in quotes":
                        note(f"(2) a last day that is {kind(day)}", path)

print(root.name, "0/1")
for what, count in sorted(FOUND.items()):
    print(
        f"{count:8} {what}" + (f" | files {len(FILES[what])}" if what in FILES else "")
    )
