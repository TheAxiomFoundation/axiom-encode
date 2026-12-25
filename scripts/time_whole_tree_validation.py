#!/usr/bin/env python3
"""Measure how long whole-tree replacement validation takes on this machine.

This measures TIME, not correctness. It signs nothing, holds no key and writes
to no repository. ``.github/workflows/whole-tree-validation-timing.yml`` runs
it on the runner class of the signing job, by dispatch only.

It builds the two trees of a reviewed replacement as the writer does (raw Git
blobs, ``b/`` and ``c/`` at paths of equal length) and calls
``reviewed_replacement_universe.validate_replacement`` with the real engines
and the real composer. The candidate tree is a STAND-IN: the base tree with one
trailing YAML comment line after the replaced module, which never leaves the
runner. So a pass here says nothing about any replacement.

The compile stages cover the whole tree and do not depend on the unit. Two
other stages do, and for this unit both are at their FLOOR, because no other
module imports it:

- companion tests: a test runs when a file it can read differs, and so does the
  test of every composition that a program serves. Here that is the unit's own
  test and those compositions. A replaced module with importers adds the test of
  every module that reaches it;
- determinism recheck: it compiles, one at a time, only units whose artifact
  changed. The stand-in should change none, so the stage is near zero. For a
  real candidate the units that hold the replaced module (the report counts
  them by kind) are the ones to recheck. The compile times here are taken with
  all workers busy, so they overstate a serial recheck.

So a run inside the job limit does not show that the lane fits that limit for
a widely imported unit. Also:

- the writer also puts a placeholder at the owner manifest's path, which no
  tool reads. The stand-in does not.

``measured`` sets the validation switch in this process only, as the tests do,
and restores it, so a run does not depend on the committed value; no constant
changes.

The report is plain JSON, rewritten whole after every stage and every minute,
so a run that is stopped by a time limit keeps every finished stage and the
progress of the one that ran. Its ``result`` stays ``incomplete`` until the
validation returns. Exit status: 0 when every stage did its work, whether the
validation passed or refused (both are measurements); 1 when it stopped early,
or when it refused companion tests without running them or every selected test
ended with a file error (``refused-incomplete``): then the time of the test
stage is not a measurement.

A selected test can also start and fail at once with a file error (at setup, in
the composer, at load). Some files do so on both trees of a normal run, so this
alone does not fail the trial. The report counts the selected tests by
``file_error_stage`` for each tree: a run with many of them is not a full
measurement of the test stage, even when the job is green.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import platform
import re
import resource
import subprocess
import sys
import threading
import time
import tomllib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SCHEMA = "axiom-encode/whole-tree-validation-timing/v1"
# The one unit this measures. Not an input.
UNIT = "us/statutes/42/1397ff/e.yaml"
COUNTRY_CHECKOUT = "rulespec-us"
STAND_IN_LINE = b"# Timing stand-in: this line is the only change.\n"
NOTE = (
    "Measures time, not correctness: the candidate is the base tree with one "
    "trailing comment line in the replaced module. No other module imports this "
    "unit, so the companion tests and the determinism recheck are at their "
    "floor. This does not show that a widely imported unit fits the job limit."
)
WORK_NOTE = (
    "work.*.*.seconds is summed over parallel workers, so it can exceed the "
    "wall time of its stage. Times taken with all workers busy overstate a "
    "serial recheck."
)
SETUP_NOTE = (
    "setup_checkouts: rulespec-us, both engines and axiom-compose with full "
    "history, the pin reads and the branch checks (not the axiom-encode "
    "checkout). setup_encoder_install: uv, the Rust toolchain, Python 3.13 and "
    "3.14, and the locked encoder environment."
)
PINS = {
    "validation_engine": "axiom_rules_engine_ref",
    "program_engine": "axiom_artifact_rules_engine_ref",
    "composer": "axiom_compose_ref",
}
HEARTBEAT_SECONDS = 60
_COMMIT = re.compile(r"[0-9a-f]{40}")
_MARK = re.compile(r"([a-z][a-z0-9_]*) ([0-9]{1,12})")


class TimingRefused(ValueError):
    """The measurement cannot start or continue."""


def commit(value: str) -> str:
    if _COMMIT.fullmatch(value) is None:
        raise TimingRefused("the rulespec-us commit must be 40 lowercase hex digits")
    return value


def read_pins(checkout: Path) -> dict[str, str]:
    """The three tool commits that the RuleSpec checkout pins, or refuse."""
    path = Path(checkout) / ".axiom" / "workflow-toolchain.toml"
    if path.is_symlink() or not path.is_file():
        raise TimingRefused("the RuleSpec workflow toolchain is not a regular file")
    table = tomllib.loads(path.read_text(encoding="utf-8")).get("workflow_toolchain")
    pins = {}
    for tool, key in PINS.items():
        value = table.get(key) if isinstance(table, dict) else None
        if not isinstance(value, str) or _COMMIT.fullmatch(value) is None:
            raise TimingRefused(f"the workflow toolchain declares no full {key}")
        pins[tool] = value
    return pins


def setup_stages(text: str) -> list[dict]:
    """The stages between setup marks: ``<stage that just ended> <epoch>`` lines.

    The first line starts the clock; its name is not a stage.
    """
    marks = []
    for line in text.splitlines():
        match = _MARK.fullmatch(line)
        if match is None:
            raise TimingRefused(f"malformed setup mark {line!r}")
        marks.append((match.group(1), int(match.group(2))))
    return [
        {"stage": f"setup_{name}", "seconds": ended - started}
        for (_name, started), (name, ended) in zip(marks, marks[1:])
    ]


def _memory() -> dict:
    """Peak resident memory of this process and of its largest finished child."""
    unit = 1024 * 1024 if sys.platform == "darwin" else 1024
    return {
        "peak_process_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // unit,
        "peak_largest_child_mb": (
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss // unit
        ),
    }


def _meminfo(field: str) -> int | None:
    """A /proc/meminfo field in MB; ``None`` where there is no such file."""
    try:
        text = Path("/proc/meminfo").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(rf"^{field}:\s+(\d+) kB$", text, re.M)
    return int(match.group(1)) // 1024 if match else None


def _cpu_model() -> str | None:
    try:
        text = Path("/proc/cpuinfo").read_text(encoding="utf-8")
    except OSError:
        return None
    match = re.search(r"^model name\s*:\s*(.+)$", text, re.M)
    return match.group(1).strip() if match else None


class Recorder:
    """Stage times and counts, written to one JSON file as they happen.

    Stages follow each other without a gap: ``begin`` ends the running stage.
    """

    def __init__(self, path: Path, clock=time.monotonic) -> None:
        self.path = Path(path)
        self.clock = clock
        self._lock = threading.RLock()
        self._started: float | None = None
        self.data: dict = {
            "schema": SCHEMA,
            "note": NOTE,
            "work_note": WORK_NOTE,
            "setup_note": SETUP_NOTE,
            "unit": UNIT,
            "result": "incomplete",
            "running": None,
            "machine": {
                "cores": os.cpu_count(),
                "cpu": _cpu_model(),
                "architecture": platform.machine(),
                "memory_mb": _meminfo("MemTotal"),
            },
            "stages": [],
            "counts": {},
            "work": {},
            "memory": {},
        }

    def write(self) -> None:
        with self._lock:
            if self.data["running"] is not None and self._started is not None:
                self.data["running"]["seconds"] = round(self.clock() - self._started, 1)
            self.data["memory"].update(_memory())
            available = _meminfo("MemAvailable")
            if available is not None:
                self.data["memory"]["least_available_mb"] = min(
                    available,
                    self.data["memory"].get("least_available_mb", available),
                )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Replaced whole: a stop during the write leaves the last report.
            temporary = self.path.with_name(self.path.name + ".tmp")
            temporary.write_text(json.dumps(self.data, indent=2) + "\n")
            os.replace(temporary, self.path)

    def update(self, section: str | None = None, **values) -> None:
        with self._lock:
            (self.data if section is None else self.data[section]).update(values)

    def end(self) -> None:
        with self._lock:
            running = self.data["running"]
            if running is not None and self._started is not None:
                stage = {
                    "stage": running["stage"],
                    "seconds": round(self.clock() - self._started, 1),
                }
                self.data["stages"].append(stage)
                self.data["running"] = self._started = None
                print(f"{stage['stage']}: {stage['seconds']} s", flush=True)
            self.write()

    def begin(self, stage: str) -> None:
        with self._lock:
            self.end()
            self._started = self.clock()
            self.data["running"] = {"stage": stage, "seconds": 0.0}
            self.write()

    def add(self, kind: str, seconds: float) -> None:
        """One finished unit of work of ``kind`` in the running stage."""
        with self._lock:
            running = self.data["running"]
            stage = running["stage"] if running is not None else "none"
            entry = (
                self.data["work"]
                .setdefault(stage, {})
                .setdefault(kind, {"count": 0, "seconds": 0.0, "longest": 0.0})
            )
            entry["count"] += 1
            entry["seconds"] = round(entry["seconds"] + seconds, 3)
            entry["longest"] = round(max(entry["longest"], seconds), 3)

    def progress(self) -> None:
        """One log line: what is left if the runner itself is lost."""
        with self._lock:
            running = self.data["running"]
            if running is None:
                return
            done = {
                kind: entry["count"]
                for kind, entry in self.data["work"].get(running["stage"], {}).items()
            }
            print(
                f"... {running['stage']}: {running['seconds']} s, done {done}, "
                f"memory {self.data['memory']}",
                flush=True,
            )

    @contextlib.contextmanager
    def heartbeat(self, every: float = HEARTBEAT_SECONDS):
        stop = threading.Event()

        def beat() -> None:
            while not stop.wait(every):
                self.write()
                self.progress()

        thread = threading.Thread(target=beat, daemon=True)
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join()


@contextlib.contextmanager
def measured(universe, recorder: Recorder, base_tree: Path, candidate_tree: Path):
    """The validation switched on and timed, inside this block only.

    ``validate_replacement`` finds its stages by name in its module, so each
    one is replaced there by a wrapper that marks the stage and calls it with
    the same arguments. The companion-test workers are other processes: they
    import the unwrapped module and get the switch value from the parent.
    """
    saved = {}

    def replace(name: str, value) -> None:
        saved[name] = getattr(universe, name)
        setattr(universe, name, value)

    def staged(name: str, stage) -> None:
        original = getattr(universe, name)

        def call(*args, **kwargs):
            recorder.begin(stage(args, kwargs) if callable(stage) else stage)
            return original(*args, **kwargs)

        replace(name, call)

    def timed(name: str, kind: str) -> None:
        original = getattr(universe, name)

        def call(*args, **kwargs):
            started = recorder.clock()
            try:
                return original(*args, **kwargs)
            finally:
                recorder.add(kind, recorder.clock() - started)

        replace(name, call)

    trees = {
        Path(base_tree).resolve(): "compile_base_tree",
        Path(candidate_tree).resolve(): "compile_candidate_tree",
    }
    run_tests = universe._run_tests_in_workers

    def companion_tests(checkout, jobs, workers, composer):
        recorder.update("counts", companion_test_jobs=len(jobs))
        recorder.begin("companion_tests")
        results = run_tests(checkout, jobs, workers, composer)
        recorder.begin("companion_test_comparison")
        return results

    try:
        replace("UNIVERSE_VALIDATION_ENABLED", True)
        staged("run_tree", lambda args, _kwargs: trees[Path(args[1]).resolve()])
        staged("compare_trees", "artifact_comparison")
        staged("check_companion_tests", "owners_and_test_selection")
        replace("_run_tests_in_workers", companion_tests)
        staged("recheck_determinism", "determinism_recheck")
        timed("compile_module", "module_compiles")
        timed("compile_program", "program_composes_and_compiles")
        timed("composition_owner_index", "composition_owner_indexes")
        yield
    finally:
        for name, value in saved.items():
            setattr(universe, name, value)


def write_stand_in(candidate_tree: Path, unit: str = UNIT) -> None:
    """Append the comment line to the candidate's primary; parse both, or refuse."""
    import yaml

    path = Path(candidate_tree) / unit
    if path.is_symlink() or not path.is_file():
        raise TimingRefused(f"{unit} is not a module at this commit")
    before = path.read_bytes()
    after = before + (b"" if before.endswith(b"\n") else b"\n") + STAND_IN_LINE
    if yaml.safe_load(before) != yaml.safe_load(after):
        raise TimingRefused("the stand-in line changes what the module says")
    path.write_bytes(after)


def file_error_stages(units: list[dict]) -> tuple[dict, bool]:
    """How the selected tests ended on each tree, and whether all of a kind failed.

    A selected test (one per owner of a composition) counts on each tree it ran
    on, under the stage of its file error or under ``no_file_error``. The second
    value is true when tests of a kind ran and none of that kind ended without a
    file error on any tree. The kinds are the compositions and the other
    modules: one good test of the unit itself says nothing about a composer
    that fails on every composition.
    """
    counts = {"base": Counter(), "candidate": Counter()}
    ended = {"module": Counter(), "composition": Counter()}
    for unit in units:
        tests = unit.get("tests", {})
        if "skipped" in tests:
            continue
        # One record, or for a composition one record per owning program.
        kind = "module" if "candidate" in tests else "composition"
        for record in [tests] if kind == "module" else tests.values():
            for tree, count in counts.items():
                if (outcome := record[tree]) is None:
                    continue  # A test that newly compiles has no base run.
                stage = "no_file_error"
                if outcome["file_error"] is not None:
                    stage = outcome["file_error_stage"] or "unknown"
                count[stage] += 1
                ended[kind][stage] += 1
    all_failed = any(c and not c["no_file_error"] for c in ended.values())
    return {tree: dict(sorted(c.items())) for tree, c in counts.items()}, all_failed


def record_report(recorder: Recorder, report: dict) -> None:
    """The counts and the outcome of a finished validation.

    ``check_companion_tests`` leaves a ``tests`` record on every unit whose
    test it ran or skipped by selection, and lists a composition that no
    program serves on either tree (nothing to run). Any other test file was
    refused without a run, for example every composition when the composer
    fails on one program: the stage then measured less than its work.
    """
    units = report["units"]
    selection = report["companion_test_selection"]
    unowned = len(report["unowned_composition_modules"])
    not_run = selection["test_files"] - sum("tests" in item for item in units) - unowned
    stages, all_failed = file_error_stages(units)
    result = "passed" if report["passed"] else "refused"
    if not_run or all_failed:
        result = "refused-incomplete"
    recorder.update(
        "counts",
        companion_test_files=selection["test_files"],
        companion_tests_selected=selection["runs"],
        companion_tests_skipped=selection["skipped"],
        companion_tests_without_an_owner=unowned,
        companion_tests_refused_without_a_run=not_run,
        companion_tests_by_file_error_stage=stages,
        unit_statuses=dict(sorted(Counter(item["status"] for item in units).items())),
        units_holding_the_primary={
            kind: sum(item["kind"] == kind and item["holds_primary"] for item in units)
            for kind in ("module", "program")
        },
        units_rechecked=sum(
            item["status"] in {"changed", "newly-compiles"} for item in units
        ),
    )
    recorder.update(
        result=result,
        refusal_count=len(report["refusals"]),
        refusals=[str(item)[:300] for item in report["refusals"][:20]],
    )


def run(args: argparse.Namespace) -> int:
    rulespec_commit = commit(args.rulespec_commit)
    workers = args.workers or os.cpu_count() or 1
    if workers < 2:
        # With one worker the module runs the tests in this process, where
        # their stage is not separate.
        raise TimingRefused("the measurement needs at least 2 workers")
    recorder = Recorder(args.output)
    recorder.update(
        rulespec_commit=rulespec_commit,
        workers=workers,
        stages=setup_stages(args.setup_marks.read_text()) if args.setup_marks else [],
    )
    recorder.begin("materialize_trees_and_bind_tools")

    from axiom_encode import cli
    from axiom_encode import reviewed_replacement_universe as universe

    checkout = args.rulespec_checkout.resolve()
    head = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if head != rulespec_commit:
        raise TimingRefused("the RuleSpec checkout is not at the given commit")
    pins = read_pins(checkout)
    args.work.mkdir(parents=True)
    trees = []
    for side in ("b", "c"):
        tree = args.work.resolve() / side / COUNTRY_CHECKOUT
        tree.parent.mkdir()
        cli._materialize_reviewed_replacement_base(
            checkout, rulespec_commit, tree, full_tree=True
        )
        trees.append(tree)
    base_tree, candidate_tree = trees
    write_stand_in(candidate_tree)

    with (
        recorder.heartbeat(),
        measured(universe, recorder, base_tree, candidate_tree),
    ):
        validation_engine = (
            args.validation_engine_checkout.resolve()
            / "target/release/axiom-rules-engine"
        )
        program_engine = args.program_engine.resolve()
        try:
            identities = {
                "validation_engine": universe.validation_engine_identity(
                    validation_engine
                ),
                # The signing job takes this binary from its root-owned
                # runtime. Here ``engine-bind`` left the same kind of receipt
                # as for the validation engine, so read the commit from it.
                "program_engine": universe.validation_engine_identity(program_engine),
                "composer": universe.composer_identity(args.composer, pins["composer"]),
            }
            for tool, pin in pins.items():
                if identities[tool]["commit"] != pin:
                    raise TimingRefused(f"the {tool} is not at the RuleSpec pin")
            tools = universe.Tools(
                validation_engine=validation_engine,
                program_engine=program_engine,
                composer=args.composer,
                identities=identities,
                validation_engine_checkout=args.validation_engine_checkout.resolve(),
            )
            units = universe.enumerate_units(base_tree)
            recorder.update(
                "counts", modules=len(units.modules), programs=len(units.programs)
            )
            recorder.update(tools=identities)
            recorder.begin("static_checks")
            report = universe.validate_replacement(
                tools,
                base_tree,
                candidate_tree,
                primary=UNIT,
                declared={},
                workers=workers,
                companion_tests=universe.TESTS_AFFECTED,
            )
        except (universe.UniverseError, OSError, ValueError) as exc:
            # The stage that stopped stays in ``running``: it did not finish.
            recorder.update(
                result="stopped", reason=f"{type(exc).__name__}: {exc}"[:2000]
            )
            recorder.write()
            print(json.dumps(recorder.data, indent=2), flush=True)
            return 1
        record_report(recorder, report)
        recorder.end()
    print(json.dumps(recorder.data, indent=2), flush=True)
    return 1 if recorder.data["result"] == "refused-incomplete" else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-commit", help="refuse a malformed commit")
    check.add_argument("rulespec_commit")
    pins = commands.add_parser("pins", help="print the tool commits RuleSpec pins")
    pins.add_argument("rulespec_checkout", type=Path)
    measure = commands.add_parser("run", help="build the trees, validate, report")
    measure.add_argument("--rulespec-checkout", type=Path, required=True)
    measure.add_argument("--rulespec-commit", required=True)
    measure.add_argument("--validation-engine-checkout", type=Path, required=True)
    measure.add_argument("--program-engine", type=Path, required=True)
    measure.add_argument("--composer", type=Path, required=True)
    measure.add_argument("--work", type=Path, required=True)
    measure.add_argument("--output", type=Path, required=True)
    measure.add_argument("--setup-marks", type=Path)
    measure.add_argument("--workers", type=int)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "check-commit":
            commit(args.rulespec_commit)
            return 0
        if args.command == "pins":
            for tool, value in read_pins(args.rulespec_checkout).items():
                print(f"{tool}={value}")
            return 0
        return run(args)
    except TimingRefused as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
