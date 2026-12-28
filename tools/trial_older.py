"""Count the numbers from before the program's first day that the outputs of rulespec-us's program files read.

trial_older.py <checkout of rulespec-us> <composer> <engine>: counts only, each number once.
"""

import sys
from collections import defaultdict
from pathlib import Path

import yaml

from axiom_encode.program_amounts import numbers_reached
from axiom_encode.program_compiled import CompileError, Tools, compile_program
from axiom_encode.program_entries import needs_an_entry
from axiom_encode.program_older_amounts import _papers, _replaced
from axiom_encode.program_years import load_years

root, composer, engine = (Path(one).resolve() for one in sys.argv[1:4])
years = load_years(root)


def payload(target: str) -> dict:
    place, _, page = target.partition(":")
    file = root / place / f"{page}.yaml"
    return yaml.safe_load(file.read_bytes()) or {} if file.is_file() else {}


def loaded(spec: dict) -> dict[str, dict]:
    state = spec["program"].split("/")[0]
    names = {"federal": "us", "state": state}
    left = [
        page if ":" in page else f"{names.get(place, place)}:{page.strip('/')}"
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


def days(name: str) -> tuple[str, str]:
    """Taxes answer for 2026, benefits for the fiscal year 2026."""

    taxes = ("fiit", "payroll", "income-tax", "scretd")
    if any(word in name for word in taxes):
        return "2026-01-01", "2026-12-31"
    return "2025-10-01", "2026-09-30"


# (kind of program) -> {(rule, first day of the version): the numbers in it}, all and without a declared year
every: dict[str, dict] = defaultdict(dict)
rest: dict[str, dict] = defaultdict(dict)
for file in sorted((root / "programs").rglob("*.yaml")):
    spec = yaml.safe_load(file.read_bytes())
    if not isinstance(spec, dict) or "scope" not in spec or "tariff" in str(file):
        continue
    program, kind = spec["program"], spec["program"].split("/")[1]
    try:
        made = compile_program(root, file, Tools(composer, engine))
    except CompileError:
        print(program, "refused by the engine", flush=True)
        continue
    first, last = days(program)
    files, count = loaded(spec), [0, 0, 0]
    replaced = set(_replaced(files))
    for one in numbers_reached(made, [str(name) for name in spec["outputs"]], first, last):
        begins = one.version.begins or ""
        numbers = {(n.place, n.says) for n in one.version.numbers if needs_an_entry(n)}
        if begins >= first or not numbers:
            continue
        if one.rule is None or "#" not in one.rule:
            count[2] += 1
            continue
        key = one.rule, begins
        every[kind][key] = numbers
        count[0] += 1
        papers = [] if one.rule in replaced else _papers(one, years, files)
        if not any(start <= begins and one.until <= end for _, start, end in papers):
            rest[kind][key] = numbers
            count[1] += 1
    print(program, first, "older versions", count[0], "without a declared year", count[1])
    print("   of the program file itself", count[2], flush=True)
for title, found in (("ALL", every), ("WITHOUT A DECLARED YEAR", rest)):
    for kind in sorted(found):
        print(title, kind, len(found[kind]), "versions,", sum(map(len, found[kind].values())), "numbers")
    joined = {key: numbers for one in found.values() for key, numbers in one.items()}
    print(title, "together", len(joined), "versions,", sum(map(len, joined.values())), "numbers")
    pages = {rule.partition("#")[0] for rule, _ in joined}
    print(title, "on", len(pages), "pages")
