"""Split the test suite across CI shards without dropping a test.

CI runs the suite as several parallel jobs. Each one sets
``AXIOM_ENCODE_TEST_SHARD=k/N`` on its pytest run, and ``tests/conftest.py``
keeps only the tests this module assigns to shard ``k``. Unset, nothing here
runs and pytest behaves as it always has.

The unit of assignment is the test function: a parametrized function's cases
stay together, and a few functions take most of the suite's time, so their
files are split. Two rules change the unit (``unit_for``):

- Tests that use a module- or class-scoped fixture form one unit per module
  or class (per module, where the module has a module-scoped fixture). Such a
  fixture is set up once per shard that runs one of its tests, so splitting
  them would repeat the setup.
- Otherwise each case of a parametrized function whose ``ci_shard_seconds.json``
  entry is at least ``SPLIT_FUNCTION_SECONDS`` is its own unit, and weighs an
  equal share of that entry, so the slowest function does not set the floor.
  A case is told by its node id, so this needs pytest to give each case the
  same id in every shard (``test_ci_shards.py`` lists the functions the
  table splits, each checked for that).

``assign`` is a pure function of the collected tests (node id, function, the
scope of the fixtures they share) and ``ci_shard_seconds.json``;
every shard collects the same suite, so every shard computes the same units
and assignment and each test runs in exactly one of them.

That argument needs every shard to see the same collection and the same
table, and each shard to run what it kept. So a shard publishes a report only
when pytest exits 0 having run every test it kept. The report carries a
digest of the collection and assignment, and one of the node ids that ran.
The gates check the shard reports against a separate unfiltered collection.
That collection assigns every node id by its real_engine marker first, then
by time within its group. Even if all shards miss the same file, or two tests
trade places across the marker boundary, the digests won't match.

``ci_shard_seconds.json`` holds separate timings for ordinary and real_engine
tests, which can share a file. A stale or missing entry never drops a test.
To refresh each section, save that matrix's pytest step logs from a green
run and replace the section with the output of::

    python -m tests.ci_shards seconds shard-1.log shard-2.log ...

No shard can be shorter than the slowest unit.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

SHARD_ENV = "AXIOM_ENCODE_TEST_SHARD"
REPORT_ENV = "AXIOM_ENCODE_TEST_SHARD_REPORT"
PLAN_ENV = "AXIOM_ENCODE_TEST_PLAN"
JOBS = {"ordinary": "test", "real_engine": "real-engine"}
SECONDS_PATH = Path(__file__).with_name("ci_shard_seconds.json")
# Weight of a file the seconds table does not name yet. Most files take about a second.
DEFAULT_FILE_MILLISECONDS = 1_000
# A function gets its own entry in a refreshed table once its listed tests take this long.
FUNCTION_ENTRY_SECONDS = 20
# A parametrized function whose entry is this long runs as separate cases: about a
# quarter of a shard's time when the suite took eight shards of 12 to 14 minutes.
SPLIT_FUNCTION_SECONDS = 180

_SHARD = re.compile(r"([1-9][0-9]{0,2})/([1-9][0-9]{0,2})")
_REPORT = re.compile(
    r"([0-9]+)/([0-9]+):([0-9]+):([0-9]+):([0-9]+):([0-9]+):([0-9a-f]{64})"
    r"(?::([0-9a-f]{64}):([0-9a-f]+))?"
)
_LOG_FILE_LINE = re.compile(r"(tests/\S+\.py) ([.sxXFE]+)\s*(?:\[\s*\d+%\])?")
_LOG_MORE_LINE = re.compile(r"([.sxXFE]+)\s*(?:\[\s*\d+%\])?")
_LOG_DURATION = re.compile(r"(\d+\.\d+)s (?:call|setup|teardown)\s+(tests/\S+\.py::.+)")
_LOG_STAMP = re.compile(
    r"\ufeff?(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,6})?)\d*Z (.*)"
)


def parse_shard(value: str) -> tuple[int, int]:
    """``"k/N"`` as ``(k, N)`` with ``1 <= k <= N``; anything else is an error."""
    match = _SHARD.fullmatch(value)
    if match is None:
        raise ValueError(f"{SHARD_ENV} must look like 3/8, not {value!r}")
    shard, shards = int(match.group(1)), int(match.group(2))
    if shard > shards:
        raise ValueError(f"{SHARD_ENV}={value!r} names a shard past the last one")
    return shard, shards


def unit_of(nodeid: str, name: str, originalname: str | None) -> str:
    """The test function a collected item belongs to.

    A parametrized item's ``name`` is ``originalname`` plus ``[case id]``; its
    unit is the node id without that suffix. An item pytest gives no function
    name for is its own unit.
    """
    if (
        originalname
        and name.startswith(originalname)
        and nodeid.endswith(name)
        and (len(name) == len(originalname) or name[len(originalname)] == "[")
    ):
        return nodeid[: len(nodeid) - len(name)] + originalname
    return nodeid


class Collected(NamedTuple):
    """A collected test as the split sees it.

    ``function`` is its test function (``unit_of``). ``scope`` is ``"module"``
    if it uses a module-scoped fixture, else ``"class"`` if it is a method that
    uses a class-scoped fixture, else ``None``. pytest builds one fixture
    closure per function, so all of a function's cases have the same scope.

    ``whole`` keeps a function's cases together however slow it is. Every
    real-engine function has it: two runners that list its values in another
    order could otherwise give one case id to different values, run the same
    value twice and never run the other, with equal digests. Ordinary functions
    split only after a review (``REVIEWED_SPLITS`` in ``test_ci_shards.py``).
    """

    nodeid: str
    function: str
    scope: str | None = None
    whole: bool = False


def collected(item: Any) -> Collected:
    """A pytest item as the split sees it."""
    function = unit_of(item.nodeid, item.name, getattr(item, "originalname", None))
    # pytest has no public API for the fixture definitions an item uses. The
    # last definition of each name serves this item, but it may request the
    # name itself and so use the one before it: count every definition.
    info = getattr(item, "_fixtureinfo", None)
    definitions = info.name2fixturedefs.values() if info is not None else ()
    scopes = {str(definition.scope) for defs in definitions for definition in defs}
    # A parametrized argument is cached at its parametrize call's scope
    # (`parametrize(..., indirect=True, scope="module")`), whatever the
    # fixture's own scope.
    callspec = getattr(item, "callspec", None)
    arg_scopes = getattr(callspec, "_arg2scope", {}) if callspec is not None else {}
    scopes |= {
        str(getattr(arg_scopes[name], "value", arg_scopes[name]))
        for name in getattr(callspec, "params", {})
        if name in arg_scopes
    }
    whole = item.get_closest_marker("real_engine") is not None
    if "module" in scopes:
        return Collected(item.nodeid, function, "module", whole)
    # A class-scoped fixture serves a function outside a class once per test.
    if "class" in scopes and getattr(item, "cls", None) is not None:
        return Collected(item.nodeid, function, "class", whole)
    return Collected(item.nodeid, function, None, whole)


def _file_of(unit: str) -> str:
    return unit.split("::", 1)[0]


def _milliseconds(seconds: float) -> int:
    return max(0, round(seconds * 1000))


def _has_entry(function: str, seconds: Mapping[str, float]) -> bool:
    return "::" in function and function in seconds


def unit_for(
    test: Collected,
    cases: int,
    seconds: Mapping[str, float],
    fixture_modules: frozenset[str] = frozenset(),
) -> str:
    """The unit ``test`` is assigned with.

    ``cases`` counts its function's tests, and ``fixture_modules`` holds the
    modules (``tests/x.py``; the empty string outside pytest's rootdir) where
    some test uses a module-scoped fixture.

    A test that uses a module- or class-scoped fixture in one of those modules
    is in the module's unit, since one of its class's tests may also use the
    module's fixture. One that uses a class-scoped fixture elsewhere is in its
    class's unit (``tests/x.py::TestK``). Otherwise the test is its own unit if
    its function is parametrized, its entry reaches ``SPLIT_FUNCTION_SECONDS``
    and it isn't kept ``whole``, and else its function is.
    """
    module = _file_of(test.nodeid)
    if test.scope == "module" or (test.scope == "class" and module in fixture_modules):
        return module
    if test.scope == "class":
        return test.function.rsplit("::", 1)[0]
    if (
        cases > 1
        and not test.whole
        and _has_entry(test.function, seconds)
        and seconds[test.function] >= SPLIT_FUNCTION_SECONDS
    ):
        return test.nodeid
    return test.function


def units_for(tests: Sequence[Collected], seconds: Mapping[str, float]) -> list[str]:
    """The unit of each test, in order."""
    cases = Counter(test.function for test in tests)
    fixture_modules = frozenset(
        _file_of(test.nodeid) for test in tests if test.scope == "module"
    )
    return [
        unit_for(test, cases[test.function], seconds, fixture_modules) for test in tests
    ]


def weights(tests: Sequence[Collected], seconds: Mapping[str, float]) -> dict[str, int]:
    """Each unit's expected time in whole microseconds (at least 1).

    ``seconds`` maps test files, and some test functions, to seconds. A function
    with its own entry weighs that. The others share what is left of their
    file's time in proportion to their case counts. A unit weighs the share of
    each function's time that its tests are of that function's tests.
    """
    cases = Counter(test.function for test in tests)
    shared_cases: Counter[str] = Counter()
    own_milliseconds: Counter[str] = Counter()
    for function, count in cases.items():
        if _has_entry(function, seconds):
            own_milliseconds[_file_of(function)] += _milliseconds(seconds[function])
        else:
            shared_cases[_file_of(function)] += count
    held = Counter(zip(units_for(tests, seconds), (test.function for test in tests)))
    result: Counter[str] = Counter()
    for (unit_name, function), count in held.items():
        file = _file_of(function)
        if _has_entry(function, seconds):
            microseconds = (
                _milliseconds(seconds[function]) * 1000 * count // cases[function]
            )
        else:
            shared = (
                DEFAULT_FILE_MILLISECONDS
                if file not in seconds
                else max(0, _milliseconds(seconds[file]) - own_milliseconds[file])
            )
            microseconds = shared * 1000 * count // shared_cases[file]
        result[unit_name] += microseconds
    return {unit_name: max(1, weight) for unit_name, weight in result.items()}


def assign(
    tests: Sequence[Collected], seconds: Mapping[str, float], shards: int
) -> dict[str, int]:
    """Shard (1-based) of every unit: heaviest first, each to the lightest shard.

    Depends only on which tests were collected and the table's contents, never
    on their order. Ties go to the lower shard and, between units, to the
    lexically smaller one.
    """
    if shards < 1:
        raise ValueError(f"cannot split into {shards} shards")
    unit_weights = weights(tests, seconds)
    loads = [0] * shards
    assignment = {}
    for name in sorted(unit_weights, key=lambda u: (-unit_weights[u], u)):
        lightest = min(range(shards), key=lambda index: (loads[index], index))
        loads[lightest] += unit_weights[name]
        assignment[name] = lightest + 1
    return assignment


def digest(
    memberships: Mapping[tuple[str, str], int], assignment: Mapping[str, int]
) -> str:
    """Identifies a collection and its split.

    ``memberships`` counts the tests of each (unit, function) pair. The digest
    covers each pair, its count and the unit's shard, so two shards with equal
    digests put the same number of each function's tests in each unit and
    assigned the units the same way. All of a function's tests share a unit
    unless the function is split, and then each unit is one test's node id.
    """
    lines = "".join(
        json.dumps([unit, function, cases, assignment[unit]]) + "\n"
        for (unit, function), cases in sorted(memberships.items())
    )
    return hashlib.sha256(lines.encode("utf-8")).hexdigest()


def load_seconds(
    path: Path = SECONDS_PATH, *, group: str = "ordinary"
) -> dict[str, float]:
    try:
        table = json.loads(path.read_text(encoding="utf-8"))[group]
    except FileNotFoundError:
        return {}  # The table only balances the shards; every test still has one.
    if not isinstance(table, dict) or not all(
        isinstance(key, str)
        and isinstance(value, int | float)
        and not isinstance(value, bool)
        and value >= 0
        for key, value in table.items()
    ):
        raise ValueError(f"{path.name} must map test files and functions to seconds")
    return table


def select(
    tests: Sequence[Collected],
    shard: int,
    shards: int,
    seconds: Mapping[str, float],
) -> tuple[list[bool], str]:
    """Which collected tests (in order) shard ``k`` keeps.

    Returns the keep flags and the report line the shard publishes.
    """
    if not 1 <= shard <= shards:
        raise ValueError(f"shard {shard} is not one of 1..{shards}")
    test_units = units_for(tests, seconds)
    memberships = Counter(zip(test_units, (test.function for test in tests)))
    assignment = assign(tests, seconds, shards)
    keep = [assignment[unit_name] == shard for unit_name in test_units]
    kept_units = sum(
        1 for unit_name in set(test_units) if assignment[unit_name] == shard
    )
    return keep, report(
        shard=shard,
        shards=shards,
        units=len(set(test_units)),
        kept_units=kept_units,
        cases=len(tests),
        kept_cases=sum(keep),
        collection=digest(memberships, assignment),
    )


def report(
    *,
    shard: int,
    shards: int,
    units: int,
    kept_units: int,
    cases: int,
    kept_cases: int,
    collection: str,
) -> str:
    """``k/N:units:kept units:tests:kept tests:collection digest``."""
    return f"{shard}/{shards}:{units}:{kept_units}:{cases}:{kept_cases}:{collection}"


def stable_nodeid(nodeid: str) -> str:
    # An ids=str parameter in test_reviewed_pr_admission includes a sentinel's
    # address. It changes in each process, even for the same case.
    return re.sub(r"<object object at 0x[0-9a-f]+>", "<object object>", nodeid)


def node_digest(nodeids: Iterable[str]) -> str:
    """Order doesn't matter, but replacing a test with a repeat must change the digest."""
    result = hashlib.sha256()
    for nodeid in sorted(map(stable_nodeid, nodeids)):
        result.update((json.dumps(nodeid) + "\n").encode())
    return result.hexdigest()


@cache
def suite_files() -> tuple[str, ...]:
    """Every test file in the checkout, by the names pytest collects."""
    return files_under(Path(__file__).resolve().parent)


def files_under(tests: Path) -> tuple[str, ...]:
    found = {*tests.rglob("test_*.py"), *tests.rglob("*_test.py")}
    return tuple(sorted(path.relative_to(tests.parent).as_posix() for path in found))


def files_mask(nodeids: Iterable[str]) -> str:
    """The suite files these tests are in, as one hex number: bit i is file i.

    A job output has little room, and the gate has the same checkout, so it can
    turn the bits back into names.
    """
    held = {_file_of(nodeid) for nodeid in nodeids}
    return f"{sum(1 << i for i, file in enumerate(suite_files()) if file in held):x}"


def _held(files: Mapping[str, str], group: str) -> set[str]:
    mask = int(files[group], 16)
    return {file for i, file in enumerate(suite_files()) if mask >> i & 1}


def plan_for(
    tests: Sequence[Collected], shards: int, seconds: Mapping[str, float]
) -> list[str]:
    """Each shard's expected node ids, computed without the shard's keep filter."""
    assignment = assign(tests, seconds, shards)
    by_shard: list[list[str]] = [[] for _ in range(shards)]
    for test, unit in zip(tests, units_for(tests, seconds), strict=True):
        by_shard[assignment[unit] - 1].append(test.nodeid)
    return [node_digest(nodes) for nodes in by_shard]


def collection_plan(items: Sequence[Any], jobs: Mapping[str, Any]) -> dict[str, Any]:
    """The workflow matrices determine the number of reports each gate needs."""
    groups: dict[str, list[Collected]] = {group: [] for group in JOBS}
    seen = set()
    for item in items:
        nodeid = stable_nodeid(item.nodeid)
        if nodeid in seen:
            raise ValueError(f"collected twice: {item.nodeid}")
        seen.add(nodeid)
        marked = item.get_closest_marker("real_engine") is not None
        groups["real_engine" if marked else "ordinary"].append(collected(item))

    plan: dict[str, Any] = {
        "files": {
            group: files_mask(test.nodeid for test in tests)
            for group, tests in groups.items()
        }
    }
    for group, job_id in JOBS.items():
        job = jobs[job_id]
        shards = job["strategy"]["matrix"]["shard"]
        # GitHub requires static output names even for a matrix.
        outputs = {
            f"shard_{i}": f"${{{{ steps.tests.outputs.shard_{i} }}}}" for i in shards
        }
        if shards != list(range(1, len(shards) + 1)) or job["outputs"] != outputs:
            raise ValueError(f"{group} matrix and shard outputs must agree")
        plan[group] = plan_for(groups[group], len(shards), load_seconds(group=group))
    return plan


def check_gate(group: str, plan: str, outputs: str) -> list[str]:
    """Match each completed shard to the independent collection, including its marker."""
    try:
        expected = json.loads(plan)[group]
        files = {job: json.loads(plan)["files"][job] for job in JOBS}
        held = {job: _held(files, job) for job in JOBS}
    except (ValueError, KeyError, TypeError):
        return [f"{group} has no valid collection plan"]
    if not isinstance(expected, list) or not expected:
        return [f"{group} has no valid collection plan"]
    # The plan alone shows these, so a missing report can't hide them.
    problems = [
        f"has no test in any group from {file}"
        for file in suite_files()
        if not any(file in names for names in held.values())
    ]
    problems += _report_problems(expected, held[group], outputs)
    return [f"{group} {problem}" for problem in problems]


def _report_problems(expected: list[str], held: set[str], outputs: str) -> list[str]:
    try:
        reports = json.loads(outputs)
    except (ValueError, TypeError):
        return ["has no valid reports"]
    if not isinstance(reports, dict):
        return ["has no valid reports"]
    keys = [f"shard_{i}" for i in range(1, len(expected) + 1)]
    if reports.keys() != set(keys):
        return [f"expected {keys}, got {sorted(reports)}"]
    if not all(isinstance(value, str) for value in reports.values()):
        return ["published an invalid report"]
    problems = check_reports([reports[key] for key in keys])
    matches = [_REPORT.fullmatch(reports[key]) for key in keys]
    # A shard without a report is named above, and its files can't be told apart.
    if all(match and match[9] for match in matches):
        ran = set().union(
            *(_held({"ran": match[9]}, "ran") for match in matches if match)
        )
        problems += [f"shards ran no test from {file}" for file in sorted(held - ran)]
    for key, match, wanted in zip(keys, matches, expected, strict=True):
        if match and (not match[8] or match[8] != wanted):
            problems.append(
                f"{key} ran different tests than the unfiltered collection assigned"
            )
    return problems


def check_reports(reports: Sequence[str]) -> list[str]:
    """Why these reports do not prove the shards ran all their tests; empty if they do.

    ``reports[k - 1]`` must be the report of shard ``k`` of ``len(reports)``;
    pass ``""`` for a shard that published none.
    """
    if not reports:
        return ["no shards"]
    problems = []
    parsed = []
    for index, text in enumerate(reports, start=1):
        match = _REPORT.fullmatch(text)
        if match is None:
            problems.append(f"shard {index} published no valid report: {text!r}")
            continue
        shard, shards, units, kept_units, cases, kept_cases = (
            int(match.group(group)) for group in range(1, 7)
        )
        if (shard, shards) != (index, len(reports)):
            problems.append(
                f"report {index} of {len(reports)} is from shard {shard} of {shards}"
            )
        if kept_units > units or kept_cases > cases:
            problems.append(f"shard {index} kept more than it collected: {text!r}")
        parsed.append((units, kept_units, cases, kept_cases, match.group(7)))
    if problems:
        return problems
    collections = {
        (units, cases, collection) for units, _, cases, _, collection in parsed
    }
    if len(collections) != 1:
        return [f"shards collected different suites: {sorted(collections)}"]
    units, cases, _ = next(iter(collections))
    kept_units = sum(row[1] for row in parsed)
    kept_cases = sum(row[3] for row in parsed)
    if kept_units != units:
        problems.append(f"shards kept {kept_units} units of {units}")
    if kept_cases != cases:
        problems.append(f"shards kept {kept_cases} tests of {cases}")
    if cases == 0:
        problems.append("the suite collected no tests")
    return problems


def seconds_from_logs(logs: Iterable[str]) -> dict[str, float]:
    """The seconds table, from the given "Run tests" step logs added together.

    Files: pytest's default progress lines (``tests/x.py ....  [ 5%]``) and the
    timestamp GitHub puts before each one. A file's time in one log runs from
    the previous progress line (or the session start) to its last line.

    Functions: the ``--durations`` lines (``12.34s call tests/x.py::test_y[z]``).
    A function whose listed tests add up to ``FUNCTION_ENTRY_SECONDS`` or more
    gets its own entry. The list is pytest's slowest tests, not all of them, so
    an entry can undercount; the rest of the file's time is shared out anyway.
    """
    totals: Counter[str] = Counter()
    functions: Counter[str] = Counter()
    for log in logs:
        previous = None
        current = None
        for raw in log.splitlines():
            stamped = _LOG_STAMP.fullmatch(raw.split("\t")[-1])
            if stamped is None:
                continue
            at = datetime.fromisoformat(stamped.group(1))
            text = stamped.group(2)
            if "test session starts" in text:
                previous, current = at, None
                continue
            duration = _LOG_DURATION.fullmatch(text)
            if duration is not None:
                functions[duration.group(2).split("[", 1)[0].rstrip()] += float(
                    duration.group(1)
                )
                continue
            if previous is None:
                continue
            file_line = _LOG_FILE_LINE.fullmatch(text)
            if file_line is not None:
                current = file_line.group(1)
            elif _LOG_MORE_LINE.fullmatch(text) is None or current is None:
                continue
            totals[current] += (at - previous).total_seconds()
            previous = at
    table = {file: round(seconds, 1) for file, seconds in totals.items()}
    for function, seconds in functions.items():
        if seconds >= FUNCTION_ENTRY_SECONDS and _file_of(function) in table:
            table[function] = round(seconds, 1)
    return dict(sorted(table.items()))


def main(argv: Sequence[str]) -> int:
    if len(argv) == 4 and argv[0] == "gate" and argv[1] in JOBS:
        problems = check_gate(argv[1], argv[2], argv[3])
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        if not problems:
            print(f"all {argv[1]} shards matched the unfiltered collection")
        return 1 if problems else 0
    if len(argv) >= 2 and argv[0] == "seconds":
        logs = [
            Path(name).read_text(encoding="utf-8", errors="replace")
            for name in argv[1:]
        ]
        json.dump(seconds_from_logs(logs), sys.stdout, indent=0, sort_keys=True)
        sys.stdout.write("\n")
        return 0
    if len(argv) >= 2 and argv[0] == "check":
        problems = check_reports(argv[1:])
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        if not problems:
            print(
                f"all {len(argv) - 1} shards agree and together ran every test they select"
            )
        return 1 if problems else 0
    print(
        "usage: python -m tests.ci_shards (seconds LOG... | check REPORT... | gate GROUP PLAN OUTPUTS)",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
