"""A trial, never merged: the two versions of ``program_forms`` over the rule files of a
checkout. It prints counts only."""

import collections
import importlib.util
import re
import sys
from pathlib import Path

import yaml

from axiom_encode import program_forms as old

root, piece = Path(sys.argv[1]), sys.argv[2]
part, parts = (int(one) for one in piece.split("/"))
spec = importlib.util.spec_from_file_location("new_forms", sys.argv[3])
new = importlib.util.module_from_spec(spec)
spec.loader.exec_module(new)
FOUND: collections.Counter = collections.Counter()
WORD = re.compile(r"(-?)(0|[1-9][0-9]*)(\.[0-9]+)?")


def shape(word: str) -> str:
    return re.sub(r"[A-Za-z]+", "a", re.sub(r"[0-9]+", "9", word))[:20]


def signs(text: bytes) -> None:
    file = yaml.CSafeLoader(text)
    while file.check_event():
        event = file.get_event()
        if isinstance(event, yaml.AliasEvent):
            FOUND["an alias"] += 1
        elif getattr(event, "tag", None) is not None:
            FOUND["a tag"] += 1
        elif isinstance(event, yaml.ScalarEvent) and event.implicit[0]:
            tag = file.resolve(yaml.ScalarNode, event.value, event.implicit)
            kind = tag.rpartition(":")[2]
            if kind == "str":
                if new.is_yaml12_core_non_string(event.value):
                    FOUND[
                        f"text for PyYAML, no text for YAML 1.2: {shape(event.value)}"
                    ] += 1
            elif WORD.fullmatch(event.value):
                digits = sum(map(str.isdigit, event.value))
                FOUND[
                    "a plain number" + (" with a point" if "." in event.value else "")
                ] += 1
                if digits > 12:
                    FOUND[f"a plain number of {digits} digits"] += 1
            else:
                said = event.value if kind in ("bool", "null") else shape(event.value)
                FOUND[f"{kind}: {said!r}"] += 1


def rules(data: object) -> list:
    listed = data.get("rules") if isinstance(data, dict) else None
    return [one for one in listed or [] if isinstance(one, dict)]


def look(data: object) -> None:
    for rule in rules(data):
        kind = str(rule.get("kind"))
        versions = [one for one in rule.get("versions") or [] if isinstance(one, dict)]
        FOUND[f"rule: {kind}"] += 1
        if kind in ("parameter", "derived") and not versions:
            FOUND["a value rule without versions"] += 1
        if kind.endswith("_relation") and not rule.get(kind):
            FOUND["a relation without its body"] += 1
        if "indexed_by" in rule and not any(one.get("values") for one in versions):
            FOUND["an index without a table"] += 1
        for one in versions:
            if "formula" in one:
                FOUND[f"formula: {type(one['formula']).__name__}"] += 1


def files() -> list[Path]:
    found = []
    for path in sorted(root.rglob("*.y*ml")):
        place = path.relative_to(root).parts
        if path.suffix not in (".yaml", ".yml") or place[0].startswith("."):
            continue
        if path.name.endswith(".test.yaml") or "programs" in place[:2]:
            continue
        found.append(path)
    return found


for number, path in enumerate(files()):
    if number % parts != part:
        continue
    text = path.read_bytes()
    try:
        before, forms, _names = old.load_law_file(text)
    except (AttributeError, LookupError, ValueError, yaml.YAMLError):
        before = forms = None
    if before is not None and not rules(before):
        FOUND["no rule file"] += 1
        continue
    FOUND["rule files"] += 1
    try:
        after, others = new.load_law_file(text)
    except (AttributeError, LookupError, ValueError, yaml.YAMLError) as error:
        why = re.sub(r"'.*?'|\*\S+|line \d+", "_", str(error))[:80]
        FOUND["read by neither" if before is None else f"LOST: {shape(why)}"] += 1
        continue
    if before is None:
        FOUND["read by the new one alone"] += 1
        continue
    FOUND["read by both"] += 1
    FOUND["the same data" if repr(before) == repr(after) else "OTHER DATA"] += 1
    if set(forms) == set(others):
        FOUND["the same forms"] += 1
    for _rule, form in set(others) - set(forms):
        FOUND[f"NEW FORM: {form[:60]}"] += 1
    for _rule, form in set(forms) - set(others):
        FOUND[f"form gone: {form[:60]}"] += 1
    signs(text)
    look(after)

print(root.name, piece)
for name, count in sorted(FOUND.items()):
    print(f"{count:8} {name}")
