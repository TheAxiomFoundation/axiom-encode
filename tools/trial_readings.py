"""Compare each rule of rulespec-us's program files with the engine's reading, and print counts only.

trial_readings.py <checkout of rulespec-us> <composer> <engine> [<piece>/<pieces>]
"""

import re
import sys
import time
from collections import Counter
from pathlib import Path

import yaml

from axiom_encode import program_assemble as pa
from axiom_encode.program_compiled import (
    DERIVED,
    PARAMETER,
    RELATION,
    CompileError,
    Tools,
    compile_program,
)
from axiom_encode.program_readings import other_readings
from axiom_encode.program_years import Years, load_years

root, composer, engine = (Path(one).resolve() for one in sys.argv[1:4])
SIDES = re.compile(r"reads (.*) for the assembler, and (.*) for the engine$")


def file_of(target: str) -> Path:
    place, _, page = target.partition(":")
    return root / place / f"{page}.yaml"


def payload(target: str) -> dict:
    file = file_of(target)
    return yaml.safe_load(file.read_bytes()) or {} if file.is_file() else {}


def loaded(spec: dict) -> dict[str, dict]:
    state = spec["program"].split("/")[0]
    left = [
        page if ":" in page else f"{ {'federal': 'us', 'state': state}.get(place, place) }:{page.strip('/')}"
        for place, pages in (spec.get("scope") or {}).items()
        for page in pages or ()
    ]
    found: dict[str, dict] = {}
    while left:
        target = left.pop().partition("#")[0].strip()
        if target not in found and (data := payload(target)):
            found[target] = data
            left += data.get("imports") or (data.get("module") or {}).get("imports") or []
    return found


def stated_by_the_program(reason: str, own: set[str]) -> bool:
    """The file asks for a name, and the program file has a rule of this name."""

    if (match := SIDES.search(reason)) is None:
        return False
    ours, theirs = (
        {one for one in side.split(", ") if one != "nothing"} for side in match.groups()
    )
    names = {one.partition(" (")[0] for one in ours}
    return (
        bool(ours)
        and names == {one.partition(" (")[0] for one in theirs} <= own
        and all("(asked" in one for one in ours)
        and all("(a rule" in one for one in theirs)
    )


def kind_of(slot: str, reason: str, every: pa.Loaded) -> str:
    """The form of a difference, without a name and without a day."""

    form = re.sub(r"\d{4}-\d{2}-\d{2}", "DAY", reason)
    form = re.sub(r"[\w/:.#-]+ \((asked|a rule|a relation)( of each [\w/:.#-]+)?\)", r"NAME (\1)", form)
    form = re.sub(r"(NAME \([a-z ]+\))(, \1)+", r"\1, more", form)
    form = re.sub(r"address \S+", "address NAME", form)
    names = {rule.ref: rule for file in every.modules.values() for rule in file.rules}
    rule = names.get(slot)
    shape = f"{rule.kind}, {len(rule.days)} versions" if rule else "no rule of a file"
    return f"{shape}: {form}"


kinds: Counter = Counter()
forms: Counter = Counter()
sides: Counter = Counter()
total = dict.fromkeys(("programs", "rules", "stated", "added", "set", "side", "other", "refused"), 0)
piece, pieces = map(int, (sys.argv[4] if len(sys.argv) > 4 else "0/1").split("/"))
given = [one for one in sorted((root / "programs").rglob("*.yaml")) if "tariff" not in str(one)]
for file in given[piece::pieces]:
    spec = yaml.safe_load(file.read_bytes())
    if not isinstance(spec, dict) or "program" not in spec or "scope" not in spec:
        continue
    began = time.monotonic()
    count = dict.fromkeys(total, 0) | {"programs": 1}
    files = loaded(spec)
    sets = {
        rule["source_relation"].get("target")
        for data in files.values()
        for rule in data.get("rules") or ()
        if (rule.get("source_relation") or {}).get("type") == "sets"
    }
    own = {str(entry.get("name")) for entry in spec.get("transformations") or ()}
    try:
        program = compile_program(root, file, Tools(composer, engine))
    except CompileError:
        count["refused"] = 1
    else:
        print(f"{time.monotonic() - began:.0f} s until it was built")
        # Only the files that the program loads.
        modules = {
            one: pa._read_module(root, file_of(one), one, {}) for one in files
        }
        # An assembled program names every declared year. One of these files may load only
        # the first year, and then nothing is joined.
        years = load_years(root)
        if years.missing(sorted(files)):
            years = Years()
        every = pa._load(sorted(files), modules, years)
        count["rules"] = sum(
            rule.kind in ("parameter", "derived")
            for one in every.scoped
            if one in every.modules
            for rule in every.modules[one].rules
        )
        for file_ in every.scoped:
            for _, form in modules[file_].other_forms if file_ in modules else ():
                forms[form] += 1
        items = {(table, name) for table in (PARAMETER, DERIVED, RELATION) for name in own}
        for one in other_readings(program, every, items):
            if stated_by_the_program(one.reason, own):
                count["stated"] += 1
            elif one.reason.endswith("no file states it") and "#" not in one.slot:
                count["added"] += 1
            elif "and the engine looks for that among the" in one.reason:
                count["side"] += 1
                sides[one.slot] += 1
            elif one.slot in sets:
                count["set"] += 1
            else:
                count["other"] += 1
                kinds[kind_of(one.slot, one.reason, every)] += 1
    total = {key: total[key] + count[key] for key in total}
    print(f"{time.monotonic() - began:.0f} s in all")
    print(spec["program"], spec["period"], *(f"{key} {n}" for key, n in count.items()), flush=True)
print("ALL", *(f"{key} {n}" for key, n in total.items()))
for form, n in kinds.most_common():
    print("KIND", n, form)
for rule, n in sorted(sides.items()):
    print("SIDE", n, rule)
for form, n in forms.most_common():
    print("FORM", n, form)
