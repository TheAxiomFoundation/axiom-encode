#!/usr/bin/env python3
"""Run whole-tree replacement validation on this machine and time it.

It signs nothing, holds no key and writes to no repository, and a pass is no
approval. ``.github/workflows/whole-tree-validation-timing.yml`` runs it on the
runner class of the signing job, by dispatch only.

It builds the two trees of a reviewed replacement as the writer does (raw Git
blobs, ``b/`` and ``c/`` at paths of equal length) and calls
``reviewed_replacement_universe.validate_replacement`` with the real engines
and the real composer. The report's ``mode`` names the candidate it had.

REAL CANDIDATE, with ``--candidate-commit``, ``--module-path`` and
``--citation`` (all three): the candidate tree is the tree of that commit. The
result is the question here, so everything but a pass ends with status 1. The
commit is on a branch that anybody with write access can push, so it is read as
raw Git objects: nothing of it is checked out or imported, and no program of it
runs. The engines and the test executor read its module and test as data.

- ``check_candidate`` refuses a commit on no branch of the repository (a
  commit id can also name a commit of a fork), a commit that does not descend
  from the base commit, any changed file besides the module, its companion test
  and the derived index, a changed file that is not a regular file or is over
  the lane's size limit, and a citation that is not the module's.
- ``find_declared_changes`` finds the declared changes with the writer's own
  ``replacement_check``, and makes three more refusals of the lane that need
  only the two modules.

- The report gives the case names of the module's own companion test on both
  sides beside the times: the lane refuses a candidate whose test gains, loses,
  renames or moves a case. That is a result, not a fault of the run.

What the signing run also checks and this does not: the pull request and its
review, the owner manifests, the behaviour-change record of the dispatch, the
module's proof and source text against the corpus, and the cases of the module's
test with a reading of its own.

STAND-IN, without them: this measures TIME, not correctness. The candidate tree
is the base tree with one trailing YAML comment line after ``UNIT``, which never
leaves the runner. So a pass says nothing about any replacement.

The compile stages cover the whole tree and do not depend on the unit. Two
other stages do, and for the stand-in both are at their FLOOR, because no other
module imports its unit:

- companion tests: a test runs when a file it can read differs, and so does the
  test of every composition that a program serves. Here that is the unit's own
  test and those compositions. A replaced module with importers adds the test of
  every module that reaches it;
- determinism recheck: it compiles, one at a time, only units whose artifact
  changed. The stand-in should change none, so the stage is near zero. For a
  real candidate the units that hold the replaced module (the report counts
  them by kind) are the ones to recheck. The compile times here are taken with
  all workers busy, so they overstate a serial recheck.

So a stand-in run inside the job limit does not show that the lane fits that
limit for a widely imported unit. Also:

- the writer also puts a placeholder at the owner manifest's path, and takes
  the superseded owner manifests away, which no tool reads. This does not.

``measured`` sets the validation switch in this process only, as the tests do,
and restores it, so a run does not depend on the committed value; no constant
changes.

The report is plain JSON, rewritten whole after every stage and every minute,
so a run that is stopped by a time limit keeps every finished stage and the
progress of the one that ran. Its ``result`` stays ``incomplete`` until the
validation returns. Exit status of a stand-in run: 0 when every stage did its
work, whether the validation passed or refused (both are measurements); 1 when
it stopped early, or when no program compiled on both trees, it refused
companion tests without running them or every selected test ended with a file
error (``refused-incomplete``): then the times are not a measurement.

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
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SCHEMA = "axiom-encode/whole-tree-validation-timing/v1"
MODE_STAND_IN = (
    "stand-in: the base tree with one comment line, no real candidate. A pass is "
    "no approval and signs nothing."
)
MODE_CANDIDATE = (
    "real candidate: the tree of a candidate commit. A pass is no approval and "
    "signs nothing."
)
# The one unit a stand-in run measures. Not an input.
UNIT = "us/statutes/42/1397ff/e.yaml"
COUNTRY_CHECKOUT = "rulespec-us"
STAND_IN_LINE = b"# Timing stand-in: this line is the only change.\n"
NOTE = (
    "Measures time, not correctness: the candidate is the base tree with one "
    "trailing comment line in the replaced module. No other module imports this "
    "unit, so the companion tests and the determinism recheck are at their "
    "floor. This does not show that a widely imported unit fits the job limit."
)
CASES_NOTE = (
    "The cases of the module's own companion test. The whole-tree validation "
    "refuses a candidate whose test gains, loses, renames or moves a case, and one "
    "whose module has a test on one side only. That refusal is the lane's answer to "
    "the candidate, not a fault of this run; other_refusals counts the rest. A list "
    "that is null: no test on that side, or the test did not run there."
)
CASE_REFUSALS = (
    "companion cases differ between trees",
    "its companion test exists on one tree only",
)
NOT_VALIDATED = "the two files alone refuse the candidate, so nothing was compiled"
NO_RECORD_SETTLES = (
    "Do not declare it in the behaviour-change record: the lane never accepts a "
    "dropped or changed source_relation."
)
CANDIDATE_NOTE = (
    "The candidate tree is the tree of candidate.commit. It differs from the tree "
    "of rulespec_commit in candidate.changed_files only. The signing run also "
    "checks what this run does not: the pull request and its review, the owner "
    "manifests, the behaviour-change record of its dispatch, the module's proof "
    "and source text against the corpus, and the cases of the module's test with a "
    "reading of its own. So a green run can still hold a case that the signing run "
    "refuses."
)
DECLARED_NOTE = (
    "What replacement_check finds between the two modules. The signing run takes "
    "a behaviour-change record from its dispatch and refuses one that does not "
    "declare exactly what record_must_declare lists. It asks for no declaration of "
    "an added rule and refuses one, so added_rules is a list of its own. Read both: "
    "a change here that nobody meant is a fault of the candidate. Not compared: a "
    "rule's source, summary and proof, the module's own summary, source pin and "
    "proof setting, and the description of an input."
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
# How many refusals the report shows, and how much of each.
SHOWN_STAND_IN = (20, 300)
SHOWN_CANDIDATE = (200, 1000)
# The issues of ``replacement_check`` that a behaviour-change record settles by
# declaring the change. Every other issue refuses whatever the record says.
RECORD_SETTLES = frozenset(
    {
        "undeclared_change",
        "undeclared_interface_change",
        "undeclared_module_change",
        "undeclared_removal",
    }
)
_COMMIT = re.compile(r"[0-9a-f]{40}")
# A module path or citation of rulespec-us: no empty segment and none that
# starts with a dot, so no ``..`` and no ``.axiom``.
_US_PATH = re.compile(r"us(?:-[a-z0-9_-]+)?(?:/[A-Za-z0-9_-][A-Za-z0-9._-]*)+")
_MARK = re.compile(r"([a-z][a-z0-9_]*) ([0-9]{1,12})")


class TimingRefused(ValueError):
    """The measurement cannot start or continue."""


def commit(value: str, label: str = "the rulespec-us commit") -> str:
    if _COMMIT.fullmatch(value) is None:
        raise TimingRefused(f"{label} must be 40 lowercase hex digits")
    return value


class Candidate(NamedTuple):
    """A real candidate: one commit that replaces one module."""

    commit: str
    module: str
    citation: str

    @property
    def companion(self) -> str:
        return self.module.removesuffix(".yaml") + ".test.yaml"


def candidate_inputs(
    commit_id: str | None, module: str | None, citation: str | None
) -> Candidate | None:
    """The candidate that the three inputs name, ``None`` when all are empty.

    Refuses one or two of them alone and a malformed one. This is their form
    only; ``check_candidate`` reads the commit.
    """
    given = Candidate(commit_id or "", module or "", citation or "")
    missing = [name for name, value in given._asdict().items() if not value]
    if len(missing) == len(given):
        return None
    if missing:
        raise TimingRefused(
            "a real candidate needs a commit, a module path and a citation; missing: "
            + ", ".join(missing)
        )
    commit(given.commit, "the candidate commit")
    for name in ("module", "citation"):
        value = getattr(given, name)
        if len(value) > 512 or _US_PATH.fullmatch(value) is None:
            raise TimingRefused(f"the {name} {value!r} is not a plain rulespec-us path")
    if not given.module.endswith(".yaml") or given.module.endswith(".test.yaml"):
        raise TimingRefused(f"{given.module!r} does not name a module")
    return given


def _git(checkout: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(checkout), *arguments], capture_output=True, check=False
    )


def _tree_files(checkout: Path, commit_id: str) -> dict[str, tuple[str, ...]]:
    """{path: (mode, kind, object id, size)} of every file of a commit's tree.

    A directory counts only when it is empty: nothing else shows that one.
    """
    listed = _git(checkout, "ls-tree", "-rtlz", "--full-tree", commit_id)
    if listed.returncode != 0:
        raise TimingRefused(f"git cannot list the tree of {commit_id}")
    entries = {}
    for record in filter(None, listed.stdout.split(b"\0")):
        meta, _tab, path = record.partition(b"\t")
        if os.fsdecode(path) in entries:
            raise TimingRefused(f"{os.fsdecode(path)!r} is twice in {commit_id}")
        entries[os.fsdecode(path)] = tuple(meta.decode("ascii").split())
    parents = {path.rpartition("/")[0] for path in entries}
    return {path: entry for path, entry in entries.items() if path not in parents}


def check_candidate(checkout: Path, base: str, candidate: Candidate) -> dict[str, str]:
    """{changed path: ``modified`` or ``added``} of an admitted candidate, or refuse.

    Every read is of Git objects by id; nothing of the commit is checked out.
    """
    from axiom_encode import cli
    from axiom_encode.prepare_signed_backfill import citation_rulespec_path
    from axiom_encode.reviewed_pr_admission import (
        INDEX_PATH,
        require_candidate_source_pin,
    )

    head, module = candidate.commit, candidate.module
    if _git(checkout, "cat-file", "-t", head).stdout != b"commit\n":
        raise TimingRefused(f"{head} is not a commit of the rulespec-us checkout")
    # A commit id can also name a commit of a fork.
    branch = _git(
        checkout, "for-each-ref", "--count=1", "--contains", head, "refs/remotes/origin"
    )
    if branch.returncode != 0 or not branch.stdout:
        raise TimingRefused(f"{head} is on no branch of rulespec-us")
    if _git(checkout, "merge-base", "--is-ancestor", base, head).returncode != 0:
        raise TimingRefused(f"{head} does not descend from the rulespec-us commit")
    before, after = _tree_files(checkout, base), _tree_files(checkout, head)
    changed = {}
    for path in sorted(before.keys() | after.keys()):
        if before.get(path) == after.get(path):
            continue
        if path not in {module, candidate.companion, INDEX_PATH}:
            raise TimingRefused(
                f"the candidate changes {path!r}, which is not the module, its "
                "companion test or the derived index"
            )
        if path not in after:
            raise TimingRefused(f"the candidate removes {path!r}")
        mode, kind, _object, size = after[path]
        if (mode, kind) != ("100644", "blob"):
            raise TimingRefused(f"{path!r} is not a regular file in the candidate")
        if int(size) > cli._REPLACEMENT_BASE_MAX_FILE_BYTES:
            raise TimingRefused(f"{path!r} is over the size limit of the lane")
        changed[path] = "modified" if path in before else "added"
    if before.get(module, ())[:2] != ("100644", "blob"):
        raise TimingRefused(f"{module!r} is not a module at the rulespec-us commit")
    if module not in changed:
        raise TimingRefused(f"the candidate does not change {module!r}")
    if candidate.companion not in after:
        raise TimingRefused(f"the candidate has no {candidate.companion!r}")
    try:
        if citation_rulespec_path(candidate.citation).as_posix() != module:
            raise TimingRefused(f"{module!r} is not the module path of the citation")
        text = _git(checkout, "cat-file", "blob", after[module][2]).stdout
        require_candidate_source_pin(text, candidate.citation)
    except ValueError as exc:
        raise TimingRefused(str(exc)) from exc
    return changed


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
            "mode": MODE_STAND_IN,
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


def companion_cases(base_tree: Path, candidate_tree: Path, module: str) -> dict:
    """The case names of the module's own test on both sides, before it runs.

    Named as the lane names them (``run_companion_tests``), where a case is the
    same only under the same name at the same place.
    """
    import yaml

    from axiom_encode import cli

    companion = module.removesuffix(".yaml") + ".test.yaml"
    names: dict[str, list[str] | None] = {}
    for side, tree in (("base", base_tree), ("candidate", candidate_tree)):
        path = Path(tree) / companion
        names[side] = None
        if path.is_file():
            try:
                cases = cli._load_rulespec_test_cases(path)
            except (ValueError, yaml.YAMLError) as exc:
                raise TimingRefused(f"the {side} test cannot be read: {exc}") from exc
            names[side] = [
                str(case.get("name") or f"case_{index}")
                for index, case in enumerate(cases)
            ]
    before, after = names["base"] or [], names["candidate"] or []
    return {
        "note": CASES_NOTE,
        "same": names["base"] == names["candidate"],
        **names,
        "only_on_base": [name for name in before if name not in after],
        "only_on_candidate": [name for name in after if name not in before],
    }


def failing_cases(report: dict, module: str) -> dict[str, list[str] | None]:
    """The cases of the module's own test that fail; ``None`` where it did not run."""
    [tests] = [
        item.get("tests", {}) for item in report["units"] if item["path"] == module
    ]
    failing: dict[str, list[str] | None] = {}
    for side in ("base", "candidate"):
        ran = tests.get(side)
        failing[side] = None
        if ran is not None and ran["file_error"] is None:
            failing[side] = [
                key.partition(":")[2]
                for key, outcome in ran["cases"].items()
                if outcome == "fail"
            ]
    return failing


def record_cases(recorder: Recorder, report: dict, module: str) -> None:
    """Beside the case names: which fail, the lane's refusal of the names, the rest.

    The whole-tree validation refuses a case that passes on main and fails on the
    candidate, not one that fails on both or that it did not compare. The signing
    run's validation of the module runs the cases again and refuses those that
    fail there, so this adds a refusal: a green run holds no case that fails here.
    """
    failing, refusals = failing_cases(report, module), report["refusals"]
    for name in failing["candidate"] or []:
        if f"{module}: companion case {name} fails on C" not in refusals:
            refusals.append(
                f"{module}: companion case {name} fails on the candidate. The "
                "whole-tree validation does not refuse that. The signing run's "
                "validation of the module runs the case again and refuses it unless "
                "it passes there, as one with a quoted whole number can"
            )
            report["passed"] = False
    of_names = {f"{module}: {text}" for text in CASE_REFUSALS}
    own = [item for item in refusals if item in of_names]
    recorder.update(
        "companion_cases",
        refusal=own[0] if own else None,
        other_refusals=len(refusals) - len(own),
        failing_on_base=failing["base"],
        failing_on_candidate=failing["candidate"],
    )


def find_declared_changes(
    universe, base_tree: Path, candidate_tree: Path, module: str
) -> tuple[dict, dict[str, list[str]], list[str]]:
    """(declared changes, the lists that the author reads, refusals).

    The writer runs ``check_replacement`` with the behaviour-change record of
    its dispatch and hands ``declared_changes`` of the passed report to the
    validation. Nothing builds that record: its author writes it, and this run
    has none. It is not needed for the answer. ``check_replacement`` passes only
    a record that declares every difference exactly, and ``declared_changes``
    reads the differences, so every record that passes gives the answer given
    here. An issue that such a record settles is what it must declare; any
    other issue refuses here as it does there.

    The lane also refuses three things whatever the record says, from the two
    modules alone. Its own functions decide them here, on the same bytes.
    """
    from axiom_encode import cli
    from axiom_encode.encode_apply_checks import proof_requirement_preservation_issues
    from axiom_encode.harness.non_computational import zero_rule_admission_refusal
    from axiom_encode.replacement_check import check_replacement

    report = check_replacement(base_tree, module, {module: candidate_tree / module})
    new = (candidate_tree / module).read_bytes()
    texts = (base_tree / module).read_bytes().decode("utf-8"), new.decode("utf-8")
    relations = cli._source_relation_preservation_issues(*texts)
    refusals = [f"{issue} {NO_RECORD_SETTLES}" for issue in relations]
    refusals.extend(map(str, proof_requirement_preservation_issues(*texts)))
    if (no_rules := zero_rule_admission_refusal(new)) is not None:
        refusals.append(no_rules)
    # The names of those relations: ``check_replacement`` would let the record
    # declare them, and every issue of a rule starts with the rule's name.
    lost = tuple(
        f"{record['name']} "
        for record in cli._source_relation_records(texts[0])
        if any(f"source_relation `{record['name']}` (" in item for item in relations)
    )
    to_declare = []
    for issue in report["issues"]:
        text = f"{issue['code']}: {issue['message']}"
        if issue["code"] not in RECORD_SETTLES:
            refusals.append(text)
        elif not issue["message"].startswith(lost):
            to_declare.append(text)
    lists = {
        "record_must_declare": to_declare,
        "added_rules": report["exports"]["added"],
    }
    return universe.declared_changes(report), lists, refusals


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


def record_refusals(recorder: Recorder, refusals: list, shown: tuple[int, int]) -> None:
    """How many refusals, and the first ``shown[0]`` cut to ``shown[1]`` characters."""
    count, length = shown
    recorder.update(
        refusal_count=len(refusals),
        refusals=[str(item)[:length] for item in refusals[:count]],
    )


def record_report(
    recorder: Recorder, report: dict, shown: tuple[int, int] = SHOWN_STAND_IN
) -> None:
    """The counts and the outcome of a finished validation.

    ``check_companion_tests`` leaves a ``tests`` record on every unit whose
    test it ran or skipped by selection, and lists a composition that no
    program serves on either tree (nothing to run). Any other test file was
    refused without a run, for example every composition when the composer
    fails on one program: the stage then measured less than its work. A run in
    which no program compiled on both trees compared no program at all.
    """
    units = report["units"]
    selection = report["companion_test_selection"]
    unowned = len(report["unowned_composition_modules"])
    not_run = selection["test_files"] - sum("tests" in item for item in units) - unowned
    stages, all_failed = file_error_stages(units)
    compared = any(
        item["kind"] == "program" and item["status"] in {"identical", "changed"}
        for item in units
    )
    result = "passed" if report["passed"] else "refused"
    if not_run or all_failed or not compared:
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
    recorder.update(result=result)
    record_refusals(recorder, report["refusals"], shown)


def run(args: argparse.Namespace) -> int:
    rulespec_commit = commit(args.rulespec_commit)
    candidate = candidate_inputs(args.candidate_commit, args.module_path, args.citation)
    workers = args.workers or os.cpu_count() or 1
    if workers < 2:
        # With one worker the module runs the tests in this process, where
        # their stage is not separate.
        raise TimingRefused("the measurement needs at least 2 workers")
    recorder = Recorder(args.output)
    primary, shown = UNIT, SHOWN_STAND_IN
    if candidate is not None:
        primary, shown = candidate.module, SHOWN_CANDIDATE
        recorder.update(mode=MODE_CANDIDATE, note=CANDIDATE_NOTE, unit=primary)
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
    candidate_commit = rulespec_commit
    if candidate is not None:
        changed = check_candidate(checkout, rulespec_commit, candidate)
        recorder.update(candidate={**candidate._asdict(), "changed_files": changed})
        candidate_commit = candidate.commit
    args.work.mkdir(parents=True)
    trees = []
    for side, source in (("b", rulespec_commit), ("c", candidate_commit)):
        tree = args.work.resolve() / side / COUNTRY_CHECKOUT
        tree.parent.mkdir()
        cli._materialize_reviewed_replacement_base(
            checkout, source, tree, full_tree=True
        )
        trees.append(tree)
    base_tree, candidate_tree = trees
    if candidate is None:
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
            declared: dict = {}
            if candidate is not None:
                recorder.begin("replacement_check")
                declared, lists, refusals = find_declared_changes(
                    universe, base_tree, candidate_tree, primary
                )
                recorder.update(
                    declared_changes={
                        "note": DECLARED_NOTE,
                        "names": sorted(declared),
                        **lists,
                    },
                    companion_cases=companion_cases(base_tree, candidate_tree, primary),
                )
                if refusals:
                    recorder.update(result="refused", reason=NOT_VALIDATED)
                    record_refusals(recorder, refusals, shown)
                    recorder.end()
                    print(json.dumps(recorder.data, indent=2), flush=True)
                    return 1
            recorder.begin("static_checks")
            report = universe.validate_replacement(
                tools,
                base_tree,
                candidate_tree,
                primary=primary,
                declared=declared,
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
        if candidate is not None:
            record_cases(recorder, report, primary)
            recorder.update(
                units_holding_the_module=[
                    item["path"] for item in report["units"] if item["holds_primary"]
                ]
            )
        record_report(recorder, report, shown)
        recorder.end()
    print(json.dumps(recorder.data, indent=2), flush=True)
    result = recorder.data["result"]
    if candidate is not None:
        return 0 if result == "passed" else 1
    return 1 if result == "refused-incomplete" else 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-commit", help="refuse a malformed commit")
    check.add_argument("rulespec_commit")
    names = commands.add_parser(
        "check-inputs", help="refuse one or two candidate inputs, or a malformed one"
    )
    for name in ("candidate_commit", "module_path", "citation"):
        names.add_argument(name)
    tree = commands.add_parser(
        "check-candidate", help="refuse a candidate commit that changes anything else"
    )
    tree.add_argument("--rulespec-checkout", type=Path, required=True)
    for name in ("rulespec_commit", "candidate_commit", "module_path", "citation"):
        tree.add_argument(name)
    pins = commands.add_parser("pins", help="print the tool commits RuleSpec pins")
    pins.add_argument("rulespec_checkout", type=Path)
    measure = commands.add_parser("run", help="build the trees, validate, report")
    measure.add_argument("--rulespec-checkout", type=Path, required=True)
    measure.add_argument("--rulespec-commit", required=True)
    for name in ("--candidate-commit", "--module-path", "--citation"):
        measure.add_argument(name, help="a real candidate: all three or none")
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
        if args.command in {"check-inputs", "check-candidate"}:
            candidate = candidate_inputs(
                args.candidate_commit, args.module_path, args.citation
            )
            if args.command == "check-candidate" and candidate is not None:
                base = commit(args.rulespec_commit)
                changed = check_candidate(args.rulespec_checkout, base, candidate)
                print(json.dumps({**candidate._asdict(), "changed_files": changed}))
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
