"""Local, PARALLEL, subscription-only bulk encode runner.

N workers (default 4, max 8) run the installed trusted signing supervisor at the same time, on the
Codex ChatGPT subscription. Each worker has its own rulespec-us worktree, output root, SQLite DB,
TMPDIR (outside any git repository) and Codex auth outbox. No signing, no --apply, no telemetry
sync, no GitHub writes. Standard library only. Python 3.11+.

Same-directory rule (0.2.0): two units with the same target directory never run at the same time.
They run in sequence, in worklist order; other workers take units of other directories
(--same-directory-limit N allows N at a time: faster for a batch with one large directory, but units
that run at the same time do not see each other). Before an
attempt, the clean candidates of the other units of that directory (this run, and the sources of
--sibling-candidates) are copied into the worker worktree at their target paths as untracked files,
so that the encoder and its validator see them as sibling modules. The copies are removed after the
attempt; the worktree must then be clean, as before.

Outcome rules (0.2.1):
- `incomplete_output`: the encoder ended with exit 0 and every proof of a validated module, but with no
  companion test file, and the module is not a `status: deferred` module without rules. A FAILED unit
  (never a clean candidate, never a sibling module, no retry). The run continues.
- `unknown`: any other result that the runner cannot classify. The unit is final (no retry) and the run
  continues, but only up to --unknown-consecutive-limit (default 3) unknown results in a row or
  --unknown-total-limit (default 5) in one invocation; then the run aborts as before. A run that ends
  with an unknown unit has the state `complete_with_unknowns`, never `complete`.
- A WARNING is printed (dry run and run start) when the policy commit is older than --policy-stale-days
  (default 2). No fetch, no network call.

The serial runner `runner.py` (same folder) is loaded by path and reused: config, selection,
preflight, auth check, command construction, command safety check, classification, feedback retry,
review retry, records and summary are the serial runner's own code. See README-parallel.md.

    python3.11 -I runner_parallel.py --config config.toml --runtime /opt/axiom-verification-<v> --workers 4
    python3.11 -I runner_parallel.py --config config.toml --runtime ... --workers 4 --dry-run
"""

from __future__ import annotations

import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import os
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

if sys.version_info < (3, 11):
    sys.exit("runner_parallel.py needs Python 3.11 or newer")

import tomllib

HERE = Path(__file__).resolve().parent
SERIAL_PATH = HERE / "runner.py"


def load_serial_runner():
    """runner.py as a module, loaded by path (it is not a package). Reused if it is already loaded."""
    loaded = sys.modules.get("runner")
    if loaded is not None and Path(getattr(loaded, "__file__", "") or "").resolve() == SERIAL_PATH:
        return loaded
    spec = importlib.util.spec_from_file_location("runner", SERIAL_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["runner"] = module
    spec.loader.exec_module(module)
    return module


R = load_serial_runner()

PARALLEL_VERSION = "0.2.1"
DEFAULT_WORKERS = 4
MAX_WORKERS = 8
DEFAULT_GAP_SECONDS = 2.0
DEFAULT_PAUSE_SECONDS = 60.0
MAX_PAUSES_IN_A_ROW = 3
SUPERVISOR_PATTERN = "axiom-encode-signing-supervisor"   # the serial runner's `pgrep -f` pattern
FOREIGN_WAIT_LIMIT_S = 1800                               # the serial runner waits 30 min, then aborts
PARALLEL_MARKER = "parallel-run.json"
OUTBOX_NAME = "auth.refreshed.json"
TMP_DIR_NAME = "axiom-encode-bulk-parallel"
CODEX_SCRATCH_GLOB = "axiom-codex-*"   # the supervisor's scratch CODEX_HOME (holds a copy of the login)
# "Selected model is at capacity" (provider). The serial classify() calls it `unknown`, which aborts the run.
CAPACITY_RX = re.compile(r"\bat capacity\b", re.I)
# Row fields that only the parallel runner writes (all other fields are the serial runner's).
PARALLEL_ROW_KEYS = ("worker", "worker_db", "stage_seconds", "parallel_runner_version", "worktree_clean_after",
                     "credential_scratch_dirs_removed", "outcome_reclassified_from", "sibling_overlay",
                     "sibling_overlay_problems", "policy_repo_changes_during_attempt", "incomplete_output",
                     "unknown_evidence")

# --- 0.2.1: outcome `incomplete_output`
# The serial classify() returns `unknown` with exactly this detail when exit 0, the database row
# (standalone_validated, final_success), the console lines (success=True, compile=yes, ci=yes), a candidate
# file that is not empty and "no rejected/issues.json" are ALL present and ONLY the companion test file is
# missing, and the module is not a deferred module without rules. Seen 2026-11-29: validated modules with
# `status: entity_not_supported` and `rules: []`. Any other missing proof stays `unknown`.
INCOMPLETE = "incomplete_output"
INCOMPLETE_DETAIL = "exit 0 but proof is missing: companion test file (.test.yaml)"
# The unit state of the serial runner (unit_state, state_for, run_attempt) counts the outcomes of this tuple
# against the per-unit attempt budget (1 in the parallel runner). Without the new outcome in it, a unit with
# an `incomplete_output` row would never be final and would be encoded again without end.
if INCOMPLETE not in R.MODEL_OUTCOMES:
    R.MODEL_OUTCOMES = tuple(R.MODEL_OUTCOMES) + (INCOMPLETE,)
MODULE_STATUS_RX = re.compile(r"(?m)^  status:[ \t]*[\"']?([A-Za-z0-9_.-]+)[\"']?[ \t]*$")
RULES_EMPTY_RX = re.compile(r"(?m)^rules:[ \t]*\[\][ \t]*$")

# --- 0.2.1: bounded `unknown`
# Until 0.2.0 the first `unknown` result aborted the run. Now the unit is recorded as `unknown` (final, no
# retry) and the run goes on, until one of these limits (per invocation). 1 and 1 give the old behaviour.
DEFAULT_UNKNOWN_CONSECUTIVE_LIMIT = 3
DEFAULT_UNKNOWN_TOTAL_LIMIT = 5
# A result of one of these outcomes proves that the encoder ran to a result that the runner can read; it
# ends a row of unknown results. Infrastructure errors, limits and timeouts do not.
READABLE_OUTCOMES = (R.CLEAN, R.REFUSED, R.DEFERRED, R.NON_COMPUTATIONAL, INCOMPLETE)
COMPLETE_WITH_UNKNOWNS = "complete_with_unknowns"

# --- 0.2.1: stale policy commit warning (no network call)
DEFAULT_POLICY_STALE_DAYS = 2.0
GIT_ENV_NAMES = ("HOME", "USER", "LOGNAME", "LANG", "PATH")

PHASE_RX = re.compile(r"try=\d+ phase=([a-z_]+) at=(\S+)")
TRY_START_RX = re.compile(r"try=\d+ start at=(\S+)")
TRY_END_RX = re.compile(r"try=\d+ end at=(\S+)")
# A sibling module path below the policy repo root: plain relative path of a RuleSpec module.
RULES_KEY_RX = re.compile(r"(?m)^rules:[ \t]*$")
RULE_NAME_RX = re.compile(r"(?m)^([ \t]*)- name:[ \t]*[\"']?([A-Za-z_][A-Za-z0-9_]*)[\"']?[ \t]*$")
SIBLING_TARGET_RX = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*(/[A-Za-z0-9][A-Za-z0-9._-]*)+\.yaml")


# --------------------------------------------------------------------------- helpers
def parse_time(text: str | None):
    if not text:
        return None
    try:
        value = datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    return value if value.tzinfo else value.replace(tzinfo=datetime.timezone.utc)


def stage_seconds(console_text: str, started_utc: str | None, ended_utc: str | None) -> dict | None:
    """Seconds per encoder phase from its own `try=N phase=<name> at=<time>` lines.

    `startup` = attempt start (runner clock, 1 s resolution) to the first `try=N start`;
    `teardown` = last `try=N end` to attempt end. None = no phase line (for example a setup failure).
    """
    events, first_start, last_end = [], None, None
    for line in console_text.splitlines():
        match = TRY_START_RX.search(line)
        if match and first_start is None:
            first_start = parse_time(match.group(1))
        match = PHASE_RX.search(line)
        if match:
            when = parse_time(match.group(2))
            if when:
                events.append((match.group(1), when))
        match = TRY_END_RX.search(line)
        if match:
            last_end = parse_time(match.group(1)) or last_end
    if not events:
        return None
    stages: dict[str, float] = {}
    for index, (name, when) in enumerate(events):
        following = events[index + 1][1] if index + 1 < len(events) else last_end
        if following is None or following < when:
            continue
        stages[name] = stages.get(name, 0.0) + (following - when).total_seconds()
    start, end = parse_time(started_utc), parse_time(ended_utc)
    if first_start and start:
        stages["startup"] = max(0.0, (first_start - start).total_seconds())
    if last_end and end:
        stages["teardown"] = max(0.0, (end - last_end).total_seconds())
    return {name: round(value, 1) for name, value in sorted(stages.items())}


def find_capacity(console_text: str, db_row: dict | None) -> str | None:
    """A provider "at capacity" line in the same texts that the serial find_infra() reads."""
    console = R.parse_console(console_text)
    texts = list(console["error_lines"]) + list(console["supervisor_lines"])
    iterations = (db_row or {}).get("iterations") or []
    if iterations and isinstance(iterations[-1], dict):
        for err in iterations[-1].get("errors") or []:
            if isinstance(err, dict) and err.get("message"):
                texts.append(str(err["message"]))
    if not console["run_id"]:
        texts += console_text.splitlines()[-200:]
    for text in texts:
        if CAPACITY_RX.search(text):
            return text.strip()[:300]
    return None


def incomplete_output_evidence(row: dict) -> dict | None:
    """Evidence for the outcome `incomplete_output`, or None if `row` is not exactly that case.

    The serial run_attempt() copied the candidate to <attempt>/evidence/candidate/. No file is changed."""
    if row.get("outcome") != R.UNKNOWN or row.get("exit_code") != 0 or row.get("outcome_detail") != INCOMPLETE_DETAIL:
        return None
    folder = Path(row.get("attempt_dir") or "") / "evidence" / "candidate"
    modules = [p for p in sorted(folder.glob("*.yaml")) if not p.name.endswith(".test.yaml")
               and p.is_file() and not p.is_symlink()] if row.get("attempt_dir") else []
    if len(modules) != 1 or modules[0].stat().st_size == 0:
        return None   # no single candidate copy to point at: the row stays `unknown`
    if modules[0].with_name(modules[0].name[:-5] + ".test.yaml").exists():
        return None   # a companion test file exists after all: not this case
    text = modules[0].read_text(errors="replace")
    status = MODULE_STATUS_RX.search(text)
    return {"missing": ["companion test file (.test.yaml)"], "candidate_evidence_path": str(modules[0]),
            "candidate_sha256": R.sha256_file(modules[0]), "candidate_bytes": modules[0].stat().st_size,
            "module_status": status.group(1) if status else None,
            "rules_empty": bool(RULES_EMPTY_RX.search(text)),
            "rule_names": sorted(rule_names(text))[:20],
            "encoder_status": row.get("status"), "compile": row.get("compile"), "ci": row.get("ci"),
            "generalist_review": row.get("generalist_review"), "generalist_score": row.get("generalist_score"),
            "serial_outcome_detail": row.get("outcome_detail")}


def unknown_evidence(row: dict) -> dict:
    """What the runner knows about an `unknown` result, in one place. `wall_clock_gap_s` = the wall-clock
    time between the start and the end record minus the measured run time (monotonic clock): a large
    value means that the Mac slept during the attempt."""
    start, end = parse_time(row.get("started_utc")), parse_time(row.get("ended_utc"))
    gap = None
    if start and end and isinstance(row.get("wall_s"), (int, float)):
        gap = round((end - start).total_seconds() - float(row["wall_s"]), 1)
    return {"exit_code": row.get("exit_code"), "encoder_status": row.get("status"),
            "primary_error": row.get("primary_error"), "run_id": row.get("run_id"),
            "input_tokens": row.get("input_tokens"), "output_tokens": row.get("output_tokens"),
            "compile": row.get("compile"), "ci": row.get("ci"), "wall_clock_gap_s": gap,
            "sleep_suspected": bool(gap is not None and gap >= 60)}


def policy_commit_age(repo: str, now: datetime.datetime | None = None) -> dict:
    """Commit date and age of HEAD of `repo`, and the time of the last fetch into that repository (the
    modification time of FETCH_HEAD). Local git commands and one stat() only: no fetch, no network."""
    info = {"commit_date": None, "age_days": None, "last_fetch_local": None, "last_fetch_age_days": None}
    now = now or datetime.datetime.now(datetime.timezone.utc)
    try:
        when = git(["-C", repo, "log", "-1", "--format=%cI", "HEAD"], timeout=30).stdout.strip()
        common = git(["-C", repo, "rev-parse", "--path-format=absolute", "--git-common-dir"], timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return info
    date = parse_time(when)
    if date:
        info["commit_date"] = when
        info["age_days"] = round((now - date).total_seconds() / 86400, 2)
    try:
        fetched = os.stat(os.path.join(common, "FETCH_HEAD")).st_mtime if common else None
    except OSError:
        fetched = None
    if fetched:
        info["last_fetch_local"] = datetime.datetime.fromtimestamp(fetched).astimezone().isoformat(timespec="seconds")
        info["last_fetch_age_days"] = round((now.timestamp() - fetched) / 86400, 2)
    return info


def staleness_warning(info: dict, limit_days: float) -> str | None:
    """The warning text when the policy commit is older than `limit_days` (0 = no check), or when its
    date cannot be read."""
    if limit_days <= 0:
        return None
    fetch = (f"last `git fetch` in that repository: {info['last_fetch_local']} "
             f"({info['last_fetch_age_days']:g} days ago)" if info.get("last_fetch_local")
             else "no record of a `git fetch` in that repository (no FETCH_HEAD)")
    if info.get("age_days") is None:
        return (f"STALE POLICY COMMIT WARNING: the date of the policy commit cannot be read; {fetch}. "
                f"The runner makes no fetch.")
    if info["age_days"] <= limit_days:
        return None
    return (f"STALE POLICY COMMIT WARNING: the policy commit is {info['age_days']:g} days old (commit date "
            f"{info['commit_date']}; limit {limit_days:g} days, --policy-stale-days); {fetch}. The runner makes "
            f"no fetch: GitHub main can be far ahead, and then units that landed are not skipped and landed "
            f"sibling modules are not visible. Refresh: `git fetch origin main` in the main clone, then "
            f"`git checkout --detach origin/main` in the policy worktree (only when no runner is active).")


def process_table() -> dict[int, tuple[int, int, str]]:
    """pid -> (ppid, pgid, full command line), from one `ps` snapshot."""
    try:
        out = subprocess.run(["/bin/ps", "-Aww", "-o", "pid=,ppid=,pgid=,command="], capture_output=True,
                             text=True, timeout=20, stdin=subprocess.DEVNULL).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    table = {}
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) >= 3 and all(p.lstrip("-").isdigit() for p in parts[:3]):
            table[int(parts[0])] = (int(parts[1]), int(parts[2]), parts[3] if len(parts) > 3 else "")
    return table


def descendants(table: dict, root_pid: int) -> set[int]:
    children: dict[int, list[int]] = {}
    for pid, (ppid, _pgid, _cmd) in table.items():
        children.setdefault(ppid, []).append(pid)
    found, stack = set(), [root_pid]
    while stack:
        for child in children.get(stack.pop(), []):
            if child not in found:
                found.add(child)
                stack.append(child)
    return found


def foreign_supervisor_pids(pattern: str = SUPERVISOR_PATTERN, root_pid: int | None = None,
                            table: dict | None = None) -> list[int]:
    """Processes whose command line contains `pattern` (the serial runner's `pgrep -f` match) and that are
    NOT this run's process or one of its descendants. A worker's supervisor and its `__broker` child are
    descendants; a supervisor of any other session is foreign."""
    root_pid = os.getpid() if root_pid is None else root_pid
    table = process_table() if table is None else table
    mine = descendants(table, root_pid) | {root_pid}
    return sorted(pid for pid, (_ppid, _pgid, cmd) in table.items() if pattern in cmd and pid not in mine)


def user_tmp_base() -> str:
    """The per-user private temp folder of macOS (`getconf DARWIN_USER_TEMP_DIR`), symlinks resolved.
    It is outside the home folder, so it is outside any git repository."""
    try:
        out = subprocess.run(["/usr/bin/getconf", "DARWIN_USER_TEMP_DIR"], capture_output=True, text=True,
                             timeout=20, stdin=subprocess.DEVNULL).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        out = ""
    if not out:
        raise R.StartRefused("cannot read the per-user temp folder (`getconf DARWIN_USER_TEMP_DIR`)")
    return os.path.realpath(out)


def git_env() -> dict:
    return {k: os.environ[k] for k in GIT_ENV_NAMES if k in os.environ} | {"GIT_TERMINAL_PROMPT": "0"}


def git(args: list[str], cwd: str | None = None, timeout: int = 600) -> subprocess.CompletedProcess:
    return subprocess.run(["/usr/bin/git", "-c", "core.hooksPath=/dev/null"] + args, cwd=cwd, capture_output=True,
                          text=True, timeout=timeout, stdin=subprocess.DEVNULL, env=git_env())


def inside_git_repository(path: str) -> bool | None:
    """True if `path` (or its nearest existing parent) is inside a git work tree or git dir."""
    probe = Path(path)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        r = git(["-C", str(probe), "rev-parse", "--git-dir"], timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return r.returncode == 0


def delete_outbox_files(directory: Path) -> int:
    """Delete the auth outbox file and the supervisor's temporary outbox files WITHOUT reading them."""
    removed = 0
    if not directory.is_dir():
        return 0
    for path in [directory / OUTBOX_NAME] + sorted(directory.glob(f".{OUTBOX_NAME}.*.tmp")):
        try:
            if path.is_symlink() or path.exists():
                path.unlink()
                removed += 1
        except FileNotFoundError:
            pass
    return removed


def remove_codex_scratch(tmpdir: str | Path) -> int:
    """Delete a leftover supervisor scratch CODEX_HOME (it holds a copy of the login) without reading it.
    The supervisor removes it itself; a leftover only stays after a hard kill."""
    removed = 0
    base = Path(tmpdir)
    if not base.is_dir():
        return 0
    for path in sorted(base.glob(CODEX_SCRATCH_GLOB)):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
    return removed



# --------------------------------------------------------------------------- same-directory rule
def pick_next_unit(units: list[dict], dir_of: dict[str, str], in_flight: set, is_terminal, units_started: set,
                   allow_new: bool, limit: int = 1) -> dict | None:
    """The next unit to start, in worklist order. A unit is not started while `limit` (default 1) other
    units with the same target directory are running. Because a unit that is not final is found before
    the later units of its directory, with limit 1 the units of one directory run in sequence, in
    worklist order."""
    running: dict[str, int] = {}
    for citation in in_flight:
        if citation in dir_of:
            running[dir_of[citation]] = running.get(dir_of[citation], 0) + 1
    busy = {folder for folder, count in running.items() if count >= max(1, limit)}
    for row in units:
        citation = row["citation_path"]
        if citation in in_flight:
            continue
        if not allow_new and citation not in units_started:
            continue
        if dir_of.get(citation) in busy:
            continue
        if not is_terminal(citation):
            return row
    return None


def directory_groups(units: list[dict], dir_of: dict[str, str]) -> dict[str, list[str]]:
    """target directory -> citations (worklist order), only directories with two or more selected units."""
    groups: dict[str, list[str]] = {}
    for row in units:
        groups.setdefault(dir_of.get(row["citation_path"], ""), []).append(row["citation_path"])
    return {d: c for d, c in groups.items() if len(c) > 1}


def rule_names(text: str) -> set[str]:
    """Names of the rules of a RuleSpec module, without a YAML parser: the `- name:` items with the
    smallest indent after the top-level `rules:` key. Used for a report only, never for a decision."""
    match = RULES_KEY_RX.search(text)
    if not match:
        return set()
    items = [(len(m.group(1).expandtabs()), m.group(2)) for m in RULE_NAME_RX.finditer(text, match.end())]
    if not items:
        return set()
    indent = min(i for i, _ in items)
    return {name for i, name in items if i == indent}


def find_name_overlaps(modules: dict[str, str]) -> list[dict]:
    """Rule names that two or more modules of one directory export. `modules`: target path -> file."""
    by_dir: dict[str, dict[str, list[str]]] = {}
    for target in sorted(modules):
        try:
            names = rule_names(Path(modules[target]).read_text(errors="replace"))
        except OSError:
            continue
        for name in names:
            by_dir.setdefault(os.path.dirname(target), {}).setdefault(name, []).append(target)
    return [{"directory": folder, "name": name, "modules": targets}
            for folder, names in sorted(by_dir.items()) for name, targets in sorted(names.items()) if len(targets) > 1]


def safe_sibling_target(target: str) -> bool:
    return bool(SIBLING_TARGET_RX.fullmatch(target)) and ".." not in target.split("/") \
        and not target.endswith(".test.yaml")


def sibling_entry(target: str, candidate: Path, source: str, expected_sha256: str | None = None) -> tuple[dict | None, str | None]:
    """(entry, problem) for one sibling candidate module. The file must be a regular file (the encoder
    refuses a checkout with a symlink) and, when a hash is known, must still have it."""
    if not safe_sibling_target(target):
        return None, f"{source}: target path {target!r} is not a plain relative module path"
    if candidate.is_symlink() or not candidate.is_file():
        return None, f"{source}: candidate {candidate} for {target} is missing or not a regular file"
    digest = R.sha256_file(candidate)
    if expected_sha256 and digest != expected_sha256:
        return None, f"{source}: candidate {candidate} for {target} does not have its recorded sha256"
    tests = candidate.with_name(candidate.name[:-5] + ".test.yaml")
    has_tests = tests.is_file() and not tests.is_symlink()
    return {"target": target, "candidate": str(candidate), "sha256": digest,
            "tests": str(tests) if has_tests else None,
            "tests_sha256": R.sha256_file(tests) if has_tests else None, "source": source}, None


def load_sibling_candidates(specs: list[str]) -> tuple[dict[str, dict], list[str]]:
    """Clean candidates of earlier runs: target path -> entry, and a list of problems.

    Each item of `specs` is a folder: (a) the output root of a run of this runner (it holds results.jsonl):
    the chosen clean candidate of each unit, at the unit's target path; or (b) a folder tree with RuleSpec
    modules at their target paths (<folder>/us-xx/policies/.../block-2.yaml, optional .test.yaml beside).
    A later item wins over an earlier item for the same target path. Read only."""
    found: dict[str, dict] = {}
    problems: list[str] = []
    for spec in specs:
        root = Path(R.expand(spec))
        if not root.is_dir():
            problems.append(f"--sibling-candidates {spec}: not a folder")
            continue
        results = root / "results.jsonl"
        if results.is_file():
            by_citation: dict[str, list[dict]] = {}
            try:
                for line in results.read_text().splitlines():
                    if line.strip():
                        row = json.loads(line)
                        if isinstance(row, dict) and row.get("citation") and row.get("outcome"):
                            by_citation.setdefault(row["citation"], []).append(row)
            except (OSError, ValueError) as exc:
                problems.append(f"--sibling-candidates {spec}: cannot read results.jsonl ({type(exc).__name__})")
                continue
            for citation, rows in by_citation.items():
                chosen = R.chosen_clean_row(rows)
                if not chosen or not chosen.get("candidate_path") or not chosen.get("target_path"):
                    continue
                entry, problem = sibling_entry(chosen["target_path"], Path(chosen["candidate_path"]),
                                               f"run {root.name} ({citation} attempt {chosen.get('attempt')})",
                                               chosen.get("candidate_sha256"))
                if problem:
                    problems.append(problem)
                else:
                    found[entry["target"]] = entry
            continue
        count = 0
        for path in sorted(root.rglob("*.yaml")):
            if path.name.endswith(".test.yaml") or ".git" in path.relative_to(root).parts:
                continue
            target = path.relative_to(root).as_posix()
            try:
                is_module = not path.is_symlink() and bool(R.RULESPEC_FORMAT_RX.search(path.read_text(errors="replace")))
            except OSError:
                is_module = False
            if not is_module:
                continue
            entry, problem = sibling_entry(target, path, f"tree {root}")
            if problem:
                problems.append(problem)
            else:
                found[entry["target"]] = entry
                count += 1
        if not count:
            problems.append(f"--sibling-candidates {spec}: no results.jsonl and no RuleSpec module below it")
    return found, problems


def place_sibling_overlay(worktree: Path, entries: list[dict]) -> dict:
    """Copy sibling modules (and companion tests) into `worktree` at their target paths, as regular,
    untracked files. A path that exists in the checkout is never replaced. Returns the overlay state
    for remove_sibling_overlay(). Raises RuntimeError on any doubt (nothing stays behind)."""
    state = {"files": [], "dirs": [], "placed": [], "skipped": []}
    base = os.path.realpath(worktree)
    try:
        for entry in entries:
            target = entry["target"]
            if not safe_sibling_target(target):
                raise RuntimeError(f"sibling overlay: unsafe target path {target!r}")
            dest = Path(base) / target
            if os.path.lexists(dest):
                state["skipped"].append({"target": target, "reason": "exists in the checkout", "source": entry["source"]})
                continue
            parent = dest.parent
            missing = []
            probe = parent
            while not os.path.lexists(probe):
                missing.append(probe)
                probe = probe.parent
            if os.path.realpath(probe) != str(probe) or not (str(probe) + "/").startswith(base + "/"):
                raise RuntimeError(f"sibling overlay: {probe} is not a plain folder inside the worktree")
            for folder in reversed(missing):
                folder.mkdir()
                state["dirs"].append(str(folder))
            pairs = [(entry["candidate"], dest, entry["sha256"])]
            dest_tests = dest.with_name(dest.name[:-5] + ".test.yaml")
            if entry.get("tests") and not os.path.lexists(dest_tests):
                pairs.append((entry["tests"], dest_tests, entry["tests_sha256"]))
            for source, destination, digest in pairs:
                if Path(source).is_symlink() or not Path(source).is_file():
                    raise RuntimeError(f"sibling overlay: source {source} is missing or not a regular file")
                state["files"].append({"path": str(destination), "sha256": digest})
                shutil.copyfile(source, destination, follow_symlinks=False)
                if R.sha256_file(destination) != digest:
                    raise RuntimeError(f"sibling overlay: {source} changed after it was recorded (sha256)")
            state["placed"].append({"target": target, "sha256": entry["sha256"], "source": entry["source"],
                                    "tests": len(pairs) == 2})
    except BaseException:
        remove_sibling_overlay(state, force=True)   # the attempt has not started: every copy is ours
        raise
    return state


def remove_sibling_overlay(state: dict | None, force: bool = False) -> list[str]:
    """Delete the files and folders that place_sibling_overlay() made. A file whose content changed is
    NOT deleted (it stays as evidence; the worktree is then not clean and the run aborts, as for any
    other change of the worktree). Returns the problems."""
    problems: list[str] = []
    if not state:
        return problems
    kept = []
    for item in state["files"]:
        path = Path(item["path"])
        if not os.path.lexists(path):
            continue
        if not force and (path.is_symlink() or not path.is_file() or R.sha256_file(path) != item["sha256"]):
            problems.append(f"sibling overlay file {path} was changed during the attempt; it is kept")
            kept.append(item)
            continue
        path.unlink()
    state["files"] = kept
    for folder in reversed(state["dirs"]):
        try:
            os.rmdir(folder)
        except OSError:
            pass
    state["dirs"] = [d for d in state["dirs"] if os.path.isdir(d)]
    return problems


def overlay_status_lines(worktree: Path, state: dict | None) -> set[str]:
    """The `git status --porcelain` lines that the overlay files of `state` make (untracked files)."""
    base = os.path.realpath(worktree)
    return {"?? " + os.path.relpath(item["path"], base) for item in (state or {}).get("files", [])}


# --------------------------------------------------------------------------- worker view
class WorkerView(R.Runner):
    """One worker, seen as a serial Runner whose output root, policy repo, TMPDIR and outbox are the
    worker's own. The serial `plan_attempt` and `run_attempt` run on it unchanged; state and records
    stay with the controller."""

    def __init__(self, ctl: "ParallelRunner", index: int, cfg: dict):  # noqa: D107 (no super().__init__)
        self.ctl = ctl
        self.index = index
        self.cfg = cfg
        self.args = ctl.args
        self.fake = ctl.fake
        self.root = Path(cfg["output_root"])
        self.invocation_id = ctl.invocation_id
        self.planned: dict | None = None
        self.worktree = Path(cfg["policy_repo_path"])
        self.outbox = Path(cfg["auth"]["codex_auth_outbox"])
        self.tmp_root = Path(cfg["tmp_root"])
        self.overlay: dict | None = None        # sibling modules now in the worktree (place_sibling_overlay)
        self.overlay_lines: set[str] = set()    # their `git status` lines, kept for the row of the attempt
        self.overlay_report: list[dict] = []
        self.overlay_skipped: list[dict] = []

    # sibling overlay of one attempt
    def place_overlay(self, citation: str) -> None:
        entries = self.ctl.sibling_entries(citation)
        self.overlay = place_sibling_overlay(self.worktree, entries)
        self.overlay_lines = overlay_status_lines(self.worktree, self.overlay)
        self.overlay_report = list(self.overlay["placed"])
        self.overlay_skipped = list(self.overlay["skipped"])
        if self.overlay_report:
            self.log(f"{citation}: {len(self.overlay_report)} sibling module(s) of the same directory are in the "
                     f"worktree for this attempt: {', '.join(os.path.basename(e['target']) for e in self.overlay_report)}")

    def remove_overlay(self) -> list[str]:
        problems = remove_sibling_overlay(self.overlay)
        if self.overlay is not None and not self.overlay["files"]:
            self.overlay = None
        for problem in problems:
            self.log(f"WARNING: {problem}")
        return problems

    # state of the controller
    rows = property(lambda self: self.ctl.rows)
    pins = property(lambda self: self.ctl.pins)
    unit_info = property(lambda self: self.ctl.unit_info)
    registry = property(lambda self: self.ctl.registry)
    cited = property(lambda self: self.ctl.cited)

    @property
    def interrupted(self) -> bool:
        return self.ctl.interrupted

    @interrupted.setter
    def interrupted(self, value) -> None:
        pass

    def rows_for(self, citation: str) -> list[dict]:
        return self.ctl.rows_for(citation)

    def state_for(self, citation: str) -> dict:
        return self.ctl.state_for(citation)

    def plan_attempt(self, row: dict) -> dict:
        if self.planned is not None and self.planned["citation"] == row["citation_path"]:
            return self.planned
        plan = R.Runner.plan_attempt(self, row)
        plan["worker"] = self.index
        return plan

    def log(self, line: str) -> None:
        self.ctl.log(f"[w{self.index}] {line}")

    def append_row(self, row: dict) -> None:
        self.ctl.augment_row(self, row)
        self.ctl.append_row(row)


# --------------------------------------------------------------------------- controller
class ParallelRunner(R.Runner):
    def __init__(self, cfg: dict, args):
        super().__init__(cfg, args)
        self.n_workers = int(args.workers)
        self.state_lock = threading.RLock()
        self.log_lock = threading.Lock()
        self.write_q: queue.Queue = queue.Queue()
        self.done_q: queue.Queue = queue.Queue()
        self.writer: threading.Thread | None = None
        self.writer_error: str | None = None
        self.views: list[WorkerView] = []
        self.policy_commit: str | None = None
        self.tmp_run_dir: Path | None = None
        self.private_dir = self.root / "private"
        self.pause_until = 0.0          # monotonic; no new start before it
        self.pause_streak = 0
        self.probe = False              # after a pause: one attempt at a time until a result without a limit
        self.need_auth_after_pause = False
        self.pauses: list[dict] = []
        self.consecutive_infra = 0
        self.seen_pgids: dict[int, set[str]] = {}
        self.cleanup_report: dict = {}
        self.worktrees_created: list[str] = []
        self.supervisor_pattern = args.test_supervisor_pattern or SUPERVISOR_PATTERN
        self._dry_index = 0
        self.unit_dir: dict[str, str] = {}          # citation -> target directory (same-directory rule)
        self.unit_target: dict[str, str] = {}       # citation -> target path
        self.sibling_specs: list[str] = list(getattr(args, "sibling_candidates", None) or [])
        self.sibling_external: dict[str, dict] = {}  # target path -> entry (clean candidates of earlier runs)
        self.sibling_problems: list[str] = []
        self.overlay_attempts = 0
        self.same_dir_limit = int(getattr(args, "same_directory_limit", 1) or 1)
        self.name_overlaps: list[dict] | None = None   # set at the end of the run (report only)
        self.unknown_consecutive_limit = int(getattr(args, "unknown_consecutive_limit", None)
                                             or DEFAULT_UNKNOWN_CONSECUTIVE_LIMIT)
        self.unknown_total_limit = int(getattr(args, "unknown_total_limit", None) or DEFAULT_UNKNOWN_TOTAL_LIMIT)
        self.unknown_streak = 0          # unknown results in a row (this invocation)
        self.unknown_total = 0           # unknown results of this invocation
        self.unknown_events: list[dict] = []
        stale = getattr(args, "policy_stale_days", None)
        self.policy_stale_days = float(DEFAULT_POLICY_STALE_DAYS if stale is None else stale)
        self.policy_age: dict = {}
        self.policy_stale_warning: str | None = None

    # -- same-directory rule
    def setup_siblings(self) -> None:
        """Target directory of every selected unit, and the --sibling-candidates sources. Read only."""
        self.unit_target = {c: info["target_path"] for c, info in self.unit_info.items()}
        self.unit_dir = {c: os.path.dirname(t) for c, t in self.unit_target.items()}
        self.sibling_external, self.sibling_problems = load_sibling_candidates(self.sibling_specs)

    def sibling_entries(self, citation: str) -> list[dict]:
        """Sibling modules for an attempt of `citation`: clean candidates with the same target directory,
        never the unit's own target. A candidate of this run wins over one from --sibling-candidates."""
        own, folder = self.unit_target[citation], self.unit_dir[citation]
        entries = {t: e for t, e in self.sibling_external.items() if os.path.dirname(t) == folder and t != own}
        with self.state_lock:
            for other, other_dir in self.unit_dir.items():
                if other == citation or other_dir != folder or self.unit_target[other] == own:
                    continue
                chosen = R.chosen_clean_row(self.rows_for(other))
                if not chosen or not chosen.get("candidate_path"):
                    continue
                entry, problem = sibling_entry(self.unit_target[other], Path(chosen["candidate_path"]),
                                               f"this run ({other} attempt {chosen['attempt']})",
                                               chosen.get("candidate_sha256"))
                if problem:
                    raise RuntimeError(f"sibling overlay for {citation}: {problem}")
                entries[entry["target"]] = entry
        return [entries[t] for t in sorted(entries)]

    def find_overlaps(self) -> list[dict]:
        """Report only: rule names that two clean candidates of one directory export (candidates of this
        run, and --sibling-candidates modules in the directories of this run's units)."""
        folders = set(self.unit_dir.values())
        modules = {t: e["candidate"] for t, e in self.sibling_external.items() if os.path.dirname(t) in folders}
        with self.state_lock:
            for citation, target in self.unit_target.items():
                chosen = R.chosen_clean_row(self.rows_for(citation))
                if chosen and chosen.get("candidate_path"):
                    modules[target] = chosen["candidate_path"]
        return find_name_overlaps(modules)

    # -- logging (thread-safe)
    def log(self, line: str) -> None:
        text = f"{R.local_now()} {line}"
        with self.log_lock:
            print(text, flush=True)
            if not self.args.dry_run and self.root.is_dir():
                with open(self.root / "runner.log", "a") as handle:
                    handle.write(text + "\n")

    # -- layout
    def setup_layout(self) -> None:
        """Compute every per-worker path. Writes nothing."""
        cfg = self.cfg
        self.policy_commit = R.git_head(Path(cfg["policy_repo_path"])) if cfg["policy_repo_path"] else None
        base = user_tmp_base()
        self.tmp_run_dir = Path(base) / TMP_DIR_NAME / f"{cfg['run_name']}-{self.invocation_id}"
        self.views = []
        for index in range(1, self.n_workers + 1):
            wroot = self.root / "workers" / f"w{index}"
            wcfg = copy.deepcopy(cfg)
            wcfg["output_root"] = str(wroot)
            wcfg["policy_repo_path"] = str(wroot / "rulespec-us")
            wcfg["tmp_root"] = str(self.tmp_run_dir / f"w{index}")
            wcfg["auth"]["codex_auth_outbox"] = str(self.private_dir / f"w{index}" / OUTBOX_NAME)
            self.views.append(WorkerView(self, index, wcfg))
        # The controller never starts a supervisor; its own outbox setting points at worker 1's file.
        cfg["auth"]["codex_auth_outbox"] = self.views[0].cfg["auth"]["codex_auth_outbox"]

    def layout_problems(self) -> list[str]:
        problems = []
        if self.tmp_run_dir is None:
            return ["layout not computed"]
        inside = inside_git_repository(str(self.tmp_run_dir))
        if inside is not False:
            problems.append(f"worker TMPDIR {self.tmp_run_dir} is inside a git repository (or git failed)")
        if str(self.tmp_run_dir).startswith(str(Path.home()) + "/"):
            problems.append(f"worker TMPDIR {self.tmp_run_dir} is under the home folder")
        if not self.fake and os.path.realpath(self.private_dir) != str(self.private_dir):
            problems.append(f"auth outbox folder {self.private_dir} has a symlink in its path (the supervisor "
                            f"refuses it)")
        if not self.policy_commit:
            problems.append(f"policy repo {self.cfg['policy_repo_path']} is not a git checkout (worktrees need one)")
        paths = [(v.root, v.worktree, v.tmp_root, v.outbox, v.root / "encodings.db") for v in self.views]
        for column in zip(*paths):
            if len(set(column)) != len(column):
                problems.append(f"two workers share a path: {sorted(map(str, column))}")
        return problems

    # -- worktrees
    def create_worktrees(self) -> None:
        policy = self.cfg["policy_repo_path"]
        dirty = R.git_status_lines(Path(policy))
        if dirty is None or dirty:
            raise R.StartRefused(f"the configured policy repo {policy} is not a clean git checkout "
                                 f"({(dirty or ['git failed'])[:3]})")
        for view in self.views:
            path = view.worktree
            if path.exists():
                head = R.git_head(path)
                status = R.git_status_lines(path)
                if head != self.policy_commit or status is None or status:
                    raise R.StartRefused(f"worker worktree {path} exists at {head} (want {self.policy_commit}) "
                                         f"or is not clean; remove it with `git -C {policy} worktree remove {path}`")
                self.log(f"worktree w{view.index}: reusing {path} at {head}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            r = git(["-C", policy, "worktree", "add", "--detach", str(path), self.policy_commit])
            if r.returncode != 0:
                raise R.StartRefused(f"git worktree add {path} failed: {(r.stderr or r.stdout).strip()[-300:]}")
            self.worktrees_created.append(str(path))
            head, status = R.git_head(path), R.git_status_lines(path)
            if head != self.policy_commit or status is None or status:
                raise R.StartRefused(f"new worktree {path} is at {head} or not clean")
            self.log(f"worktree w{view.index}: {path} at {head}")

    def remove_worktrees(self) -> list[dict]:
        report = []
        policy = self.cfg["policy_repo_path"]
        for view in self.views:
            path = view.worktree
            if not path.exists():
                continue
            status = R.git_status_lines(path)
            item = {"worker": view.index, "path": str(path), "clean": status == [], "removed": False}
            if self.args.keep_worktrees:
                item["reason"] = "--keep-worktrees"
            elif status != []:
                item["reason"] = "not clean; kept for inspection"
            else:
                r = git(["-C", policy, "worktree", "remove", str(path)])
                item["removed"] = r.returncode == 0 and not path.exists()
                if not item["removed"]:
                    item["reason"] = (r.stderr or r.stdout).strip()[-200:]
            report.append(item)
        return report

    # -- private folders
    def prepare_private_dirs(self) -> int:
        """0700 folders for the outboxes and the TMPDIRs. Stale outbox files are deleted unread."""
        stale = 0
        self.private_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(self.private_dir, 0o700)
        for view in self.views:
            view.outbox.parent.mkdir(parents=True, exist_ok=True)
            os.chmod(view.outbox.parent, 0o700)
            stale += delete_outbox_files(view.outbox.parent)
            view.root.mkdir(parents=True, exist_ok=True)
            view.tmp_root.mkdir(parents=True, exist_ok=True)
            # only the folders that this runner made: <base>/axiom-encode-bulk-parallel/<run>-<invocation>/w<i>
            for folder in (self.tmp_run_dir.parent, self.tmp_run_dir, view.tmp_root):
                os.chmod(folder, 0o700)
        if stale:
            self.log(f"deleted {stale} stale auth outbox file(s) from an earlier invocation (not read)")
        return stale

    # -- overrides of the serial runner
    def append_row(self, row: dict) -> None:
        """Every row goes through the one writer thread."""
        if self.writer is None or not self.writer.is_alive():
            raise RuntimeError("record writer is not running")
        done = threading.Event()
        holder: dict = {}
        self.write_q.put((row, done, holder))
        done.wait()
        if "error" in holder:
            raise RuntimeError(f"record writer failed: {holder['error']}")

    def _writer_loop(self) -> None:
        while True:
            item = self.write_q.get()
            if item is None:
                return
            row, done, holder = item
            try:
                with self.state_lock:
                    R.Runner.append_row(self, row)
            except Exception as exc:  # noqa: BLE001
                holder["error"] = f"{type(exc).__name__}: {exc}"
                self.writer_error = holder["error"]
            done.set()

    def review_retry_for(self, rows: list[dict]) -> dict | None:
        """The serial logic; the only change: the reviewer findings come from the DB of the worker that ran
        the source attempt (`worker_db` of its row), not from one run-wide DB."""
        attempts = [r for r in rows if r["outcome"] not in R.NOTE_OUTCOMES]
        retries = [r for r in attempts if r.get("review_feedback_source_attempt") is not None]
        done = [r for r in retries if r["outcome"] not in R.NO_RESULT_OUTCOMES]
        if done:
            return {"status": "done", "reason": None, "source_attempt": done[-1]["review_feedback_source_attempt"],
                    "attempt": done[-1]["attempt"], "result": done[-1].get("review_retry_result")}
        if len([r for r in retries if r["outcome"] == R.INFRA]) > int(self.cfg["max_infra_retries_per_unit"]):
            return {"status": "infra_gave_up", "reason": "too many infrastructure failures of the review retry",
                    "source_attempt": retries[-1]["review_feedback_source_attempt"]}
        results = [r for r in attempts if r["outcome"] not in R.NO_RESULT_OUTCOMES]
        if not results or results[-1]["outcome"] != R.CLEAN or results[-1].get("generalist_review") != "no":
            return None
        last = results[-1]
        key = (last["citation"], last["attempt"])
        if key not in self._review_eligibility:
            db = Path(last.get("worker_db") or self.root / "encodings.db")
            self._review_eligibility[key] = R.review_retry_eligibility(last, db)
        return self._review_eligibility[key]

    def discard_orphans(self, row: dict) -> None:
        """An attempt folder (in any worker root) with no row in results.jsonl moves to discarded/."""
        citation = row["citation_path"]
        slug = R.slugify(citation)
        known = {r.get("attempt_dir") for r in self.rows_for(citation)}
        for view in self.views:
            for path in sorted((view.root / "units" / slug).glob("attempt-*")):
                if re.fullmatch(r"attempt-\d+", path.name) and str(path) not in known:
                    dest = self.root / "discarded" / f"w{view.index}-{slug}-{path.name}-{int(time.time())}"
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(path), str(dest))
                    self.log(f"discarded orphan attempt folder {path} -> {dest}")

    def plan_attempt(self, row: dict) -> dict:
        """Dry run only: show the command as worker 1..N would get it (round robin)."""
        view = self.views[self._dry_index % len(self.views)]
        self._dry_index += 1
        return view.plan_attempt(row)

    def help_preflight(self) -> None:
        if self.fake or self.args.skip_help_preflight:
            return
        view = self.views[0]
        tmpdir = R.Runner.make_tmpdir(view, "help")
        env = R.child_env(view.cfg, tmpdir)
        cmd = R.build_command(view.cfg, "", view.root, self.pins["engine_ref"] or "", [], help_only=True)
        R.assert_safe(cmd, env, view.cfg)
        try:
            r = subprocess.run(cmd, env=env, cwd=view.root, capture_output=True, text=True, timeout=180,
                               stdin=subprocess.DEVNULL, start_new_session=True)
            rc, text = r.returncode, (r.stdout or "") + (r.stderr or "")
        except (OSError, subprocess.SubprocessError) as exc:
            rc, text = 99, f"{type(exc).__name__}: {exc}"
        remove_codex_scratch(tmpdir)
        R.Runner.remove_tmpdir(tmpdir)
        (self.root / "preflight-encode-help.log").write_text(text)
        if rc != 0:
            last = text.strip().splitlines()[-1][:300] if text.strip() else ""
            raise R.StartRefused(f"preflight: supervised `encode --help` failed with exit {rc}: {last} "
                                 f"(full text in {self.root}/preflight-encode-help.log; "
                                 f"--skip-help-preflight skips this check)")
        R.refuse_missing_encode_flags(view.cfg, view.root, self.pins["engine_ref"] or "", text, self.root,
                                      self.any_required_imports())

    def foreign_pids(self) -> list[int]:
        """The serial "no other supervisor alive" rule, made exact for N workers: no supervisor process that
        is not a descendant of THIS run. Skipped with the fake encoder (as in the serial runner) unless a
        test pattern is given."""
        if self.fake and not self.args.test_supervisor_pattern:
            return []
        return foreign_supervisor_pids(self.supervisor_pattern)

    # -- rows
    def augment_row(self, view: WorkerView, row: dict) -> None:
        """Add the parallel columns to a row of the serial run_attempt (worker thread, before it is written)."""
        console_path = Path(row.get("console_log_path") or "")
        console_text = console_path.read_text(errors="replace") if console_path.is_file() else ""
        row["worker"] = view.index
        row["worker_db"] = str(view.root / "encodings.db")
        row["parallel_runner_version"] = PARALLEL_VERSION
        row["stage_seconds"] = stage_seconds(console_text, row.get("started_utc"), row.get("ended_utc"))
        if row["outcome"] in (R.UNKNOWN, R.INFRA) and (row["outcome"] == R.UNKNOWN or row.get("infra_kind") == "setup"):
            line = find_capacity(console_text, R.read_db_row(view.root / "encodings.db", row.get("run_id")))
            if line:
                row["outcome_reclassified_from"] = row["outcome"]
                row.update(outcome=R.RATE_LIMITED, infra_kind="capacity", outcome_detail=line,
                           model_attempt_index=None)
                view.log(f"{row['citation']} attempt {row['attempt']}: {row['outcome_reclassified_from']} -> "
                         f"rate_limited (capacity): {line[:160]}")
        # 0.2.1: exit 0 with every proof but the companion test file = a failed unit of its own class.
        evidence = incomplete_output_evidence(row)
        if evidence is not None:
            row["outcome_reclassified_from"] = row["outcome"]
            row.update(outcome=INCOMPLETE, incomplete_output=evidence,
                       outcome_detail=f"exit 0, validated module (status {evidence['module_status']!r}, "
                                      f"rules {'empty' if evidence['rules_empty'] else 'not empty'}) without the "
                                      f"companion test file (.test.yaml); failed unit, not a clean candidate")
            view.log(f"{row['citation']} attempt {row['attempt']}: unknown -> {INCOMPLETE}: {row['outcome_detail']}")
        if row["outcome"] == R.UNKNOWN:
            row["unknown_evidence"] = unknown_evidence(row)
        # Sibling overlay: remove the copies first; then the worktree must be clean, as without an overlay.
        overlay_lines = set(view.overlay_lines)
        overlay_problems = view.remove_overlay()
        row["sibling_overlay"] = list(view.overlay_report)
        row["sibling_overlay_problems"] = overlay_problems + [
            f"{s['target']}: not copied ({s['reason']})" for s in view.overlay_skipped]
        if view.overlay_report:
            self.overlay_attempts += 1
        status = R.git_status_lines(view.worktree)
        row["worktree_clean_after"] = (status == []) if status is not None else None
        during = row.get("policy_repo_changes_after") or []
        if row.get("policy_repo_clean_after") is False and overlay_lines and status == [] \
                and set(during) <= overlay_lines:
            # The serial run_attempt looked at the worktree while the overlay was still in it (feedback and
            # review attempts). Every path it recorded (at most 20) is an overlay file. Only unchanged overlay
            # files were deleted since, and the worktree is clean now: so nothing else was in it.
            row["policy_repo_changes_during_attempt"] = list(during)
            row.update(policy_repo_clean_after=True, policy_repo_changes_after=[])
        view.overlay_lines, view.overlay_report, view.overlay_skipped = set(), [], []
        plan = view.planned or {}
        row["credential_scratch_dirs_removed"] = remove_codex_scratch(plan["tmpdir"]) if plan.get("tmpdir") else 0
        if row["credential_scratch_dirs_removed"]:
            R.Runner.remove_tmpdir(plan["tmpdir"])
        attempt_dir = Path(row.get("attempt_dir") or "")
        if (attempt_dir / "result.json").is_file():
            R.write_atomic(attempt_dir / "result.json", json.dumps(row, indent=2, sort_keys=True) + "\n")

    # -- summary
    def parallel_section(self) -> dict:
        per_worker = {}
        for view in self.views:
            rows = [r for r in self.rows if r.get("worker") == view.index]
            per_worker[f"w{view.index}"] = {
                "attempts": len(rows), "wall_s": round(sum(r.get("wall_s") or 0 for r in rows), 1),
                "output_root": str(view.root), "worktree": str(view.worktree), "tmpdir": str(view.tmp_root),
                "auth_outbox": str(view.outbox), "db": str(view.root / "encodings.db")}
        stage_totals: dict[str, float] = {}
        for r in self.rows:
            for name, value in (r.get("stage_seconds") or {}).items():
                stage_totals[name] = round(stage_totals.get(name, 0.0) + value, 1)
        return {"parallel_runner_version": PARALLEL_VERSION, "serial_runner_sha256": R.sha256_file(SERIAL_PATH),
                "workers": self.n_workers, "policy_commit": self.policy_commit,
                "max_attempts_policy": "1; a second attempt only for a feedback-retry or review-retry eligible unit",
                "gap_seconds": float(self.cfg["gap_seconds"]),
                "pause_seconds_start": float(self.args.rate_limit_pause_seconds),
                "pause_seconds_max": float(self.cfg["rate_limit_pause_max_min"]) * 60,
                "pauses": list(self.pauses), "pause_streak": self.pause_streak,
                "consecutive_infra": self.consecutive_infra, "per_worker": per_worker,
                "stage_seconds_total": dict(sorted(stage_totals.items())),
                "foreign_supervisor_rule": "no supervisor process that is not a descendant of this run",
                "same_directory_rule": "units with one target directory run in sequence; clean sibling candidates "
                                       "are copied into the worker worktree for the attempt and removed after it",
                "same_directory_limit": self.same_dir_limit,
                "same_directory_name_overlaps": self.name_overlaps,
                "same_directory_groups": {d: len(c) for d, c in directory_groups(self.units, self.unit_dir).items()},
                "sibling_candidate_sources": list(self.sibling_specs),
                "sibling_candidates_loaded": len(self.sibling_external),
                "attempts_with_sibling_overlay": self.overlay_attempts,
                "unknown_policy": {
                    "rule": "an unknown result makes the unit final (`unknown`, no retry) and the run continues; "
                            "the run aborts at the consecutive limit or at the total limit of one invocation",
                    "consecutive_limit": self.unknown_consecutive_limit, "total_limit": self.unknown_total_limit,
                    "unknown_in_a_row_now": self.unknown_streak,
                    "unknown_results_this_invocation": self.unknown_total,
                    "events_this_invocation": list(self.unknown_events),
                    "units_unknown": self.units_with_result(R.UNKNOWN) if self.units else []},
                "incomplete_output_units": [
                    {"citation": r["citation"], "attempt": r["attempt"], **(r.get("incomplete_output") or {})}
                    for r in self.rows if r.get("outcome") == INCOMPLETE],
                "policy_commit_age": dict(self.policy_age),
                "policy_stale_days_limit": self.policy_stale_days,
                "policy_stale_warning": self.policy_stale_warning,
                "cleanup": dict(self.cleanup_report)}

    def write_summary(self) -> None:
        with self.state_lock:
            super().write_summary()
            section = self.parallel_section()
            summary = json.loads((self.root / "summary.json").read_text())
            summary["parallel"] = section
            R.write_atomic(self.root / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
            lines = ["", "## Parallel run", "",
                     f"- Runner `runner_parallel.py` {PARALLEL_VERSION}, {section['workers']} workers, policy commit "
                     f"`{section['policy_commit']}`, gap {section['gap_seconds']:g} s, max attempts 1 (+ eligible "
                     f"feedback or review retry)",
                     f"- Rate-limit / capacity pauses: {len(section['pauses'])} (streak {section['pause_streak']}); "
                     f"consecutive infrastructure errors now {section['consecutive_infra']}", "",
                     "| Worker | Attempts | Encode min |", "|---|---:|---:|"]
            lines += [f"| {w} | {v['attempts']} | {v['wall_s'] / 60:.1f} |" for w, v in section["per_worker"].items()]
            if section["stage_seconds_total"]:
                lines += ["", "| Encoder stage (all attempts) | Minutes |", "|---|---:|"]
                lines += [f"| {k} | {v / 60:.1f} |" for k, v in section["stage_seconds_total"].items()]
            policy = section["unknown_policy"]
            lines += ["", f"- Unknown results: {policy['unknown_results_this_invocation']} in this invocation "
                          f"(abort at {policy['total_limit']} or at {policy['consecutive_limit']} in a row); units "
                          f"with the result `unknown`: {len(policy['units_unknown'])}"]
            lines += [f"  - `{c}`: read its attempt folder; the result is not classified" for c in policy["units_unknown"]]
            if section["incomplete_output_units"]:
                lines += ["", "| `incomplete_output` unit (failed, not a clean candidate) | Attempt | Module status | "
                              "Rules | Candidate copy |", "|---|---:|---|---|---|"]
                lines += [f"| `{u['citation']}` | {u['attempt']} | {u.get('module_status')} | "
                          f"{'empty' if u.get('rules_empty') else 'not empty'} | `{u.get('candidate_evidence_path')}` |"
                          for u in section["incomplete_output_units"]]
            if section["policy_stale_warning"]:
                lines += ["", f"**{section['policy_stale_warning']}**"]
            if section["cleanup"]:
                lines += ["", "Cleanup: `" + json.dumps(section["cleanup"], sort_keys=True) + "`"]
            text = (self.root / "summary.md").read_text().rstrip("\n") + "\n" + "\n".join(lines) + "\n"
            R.write_atomic(self.root / "summary.md", text)

    # -- dry run
    def dry_run(self) -> int:
        cfg = self.cfg
        print(f"# PARALLEL DRY RUN ({R.local_now()}). runner_parallel.py {PARALLEL_VERSION} on runner.py "
              f"{R.RUNNER_VERSION} (sha256 {R.sha256_file(SERIAL_PATH)}). Nothing is started, nothing is written.")
        print(f"# workers: {self.n_workers}; max attempts per unit: 1 (a second attempt only for a unit that is "
              f"eligible for the feedback retry or the review retry); gap between attempts of a worker: "
              f"{float(cfg['gap_seconds']):g} s")
        print(f"# rate limit / usage limit / 'at capacity': pause ALL workers {self.args.rate_limit_pause_seconds:g} s, "
              f"doubling to {float(cfg['rate_limit_pause_max_min']) * 60:g} s; one probe attempt after a pause; "
              f"a {MAX_PAUSES_IN_A_ROW + 1}th limit in a row (after {MAX_PAUSES_IN_A_ROW} pauses) stops the run")
        print(f"# output root: {self.root} (run name {cfg['run_name']}); lock file {cfg['lock_file']}")
        print(f"# configured policy repo: {cfg['policy_repo_path']} at {self.policy_commit}")
        if cfg["policy_repo_path"]:
            remote = git(["-C", cfg["policy_repo_path"], "rev-parse", "--verify", "-q", "refs/remotes/origin/main"],
                         timeout=30).stdout.strip() or None
            print(f"#   local refs/remotes/origin/main = {remote} "
                  f"({'same commit as the LOCAL copy of origin/main (this does not show that it is current)' if remote == self.policy_commit else 'DIFFERENT: refresh the worktree first?'}; "
                  f"no fetch was made)")
            when = git(["-C", cfg["policy_repo_path"], "log", "-1", "--format=%cI", "HEAD"], timeout=30).stdout.strip()
            remote_when = git(["-C", cfg["policy_repo_path"], "log", "-1", "--format=%cI", "refs/remotes/origin/main"],
                              timeout=30).stdout.strip() if remote else ""
            print(f"#   policy commit date {when or 'unknown'}; local origin/main commit date {remote_when or 'unknown'}. "
                  f"'same commit' only compares with the LOCAL origin/main: without a new `git fetch origin main` in "
                  f"that repository, both can be behind GitHub main.")
            warning = self.check_policy_age()
            fetched = self.policy_age.get("last_fetch_local")
            print(f"#   policy commit age: {self.policy_age.get('age_days')} days; last `git fetch` in that repository: "
                  f"{fetched or 'no record (no FETCH_HEAD)'}; warning limit {self.policy_stale_days:g} days "
                  f"(--policy-stale-days; 0 = no check)")
            if warning:
                print(f"# WARNING: {warning}")
        print(f"# unknown results: the unit is final (`unknown`, no retry) and the run continues; abort at "
              f"{self.unknown_consecutive_limit} in a row or {self.unknown_total_limit} in one invocation "
              f"(--unknown-consecutive-limit, --unknown-total-limit); a run that ends with an unknown unit has the "
              f"state `{COMPLETE_WITH_UNKNOWNS}`. Exit 0 without the companion test file = `{INCOMPLETE}` "
              f"(failed unit, the run continues)")
        for problem in self.layout_problems():
            print(f"#   LAYOUT PROBLEM (a real run refuses to start): {problem}")
        foreign = self.foreign_pids()
        print(f"# foreign supervisor processes now (rule: not a descendant of this run): {foreign or 'none'}"
              + ("  (a real run refuses to start)" if foreign else ""))
        print("# worker resources (the auth outbox is a path only; the supervisor writes it, the runner deletes it "
              "unread at the end):")
        for view in self.views:
            print(f"#   w{view.index}: output root {view.root}; db {view.root / 'encodings.db'}; worktree {view.worktree}; "
                  f"TMPDIR {view.tmp_root}/a<nnnn>-<attempt>/ (0700); auth outbox {view.outbox} (folder 0700)")
            print(f"     /usr/bin/git -c core.hooksPath=/dev/null -C {shlex.quote(cfg['policy_repo_path'])} worktree add "
                  f"--detach {shlex.quote(str(view.worktree))} {self.policy_commit}")
        groups = directory_groups(self.units, self.unit_dir)
        limit = self.same_dir_limit
        print(f"# same-directory rule: "
              + ("units with one target directory never run at the same time (worklist order); " if limit == 1 else
                 f"at most {limit} units with one target directory run at the same time (--same-directory-limit; units "
                 f"that run at the same time do NOT see each other: check same_directory_name_overlaps in the summary); ")
              + f"{len(groups)} director{'y has' if len(groups) == 1 else 'ies have'} two or more selected units")
        for folder, citations in groups.items():
            print(f"#   {folder}: {len(citations)} units {'in sequence' if limit == 1 else f'({limit} at a time)'}: "
                  f"{', '.join(c.rsplit('/', 1)[-1] for c in citations)}")
        if groups:
            largest = max(len(c) for c in groups.values())
            print(f"#   throughput: the largest directory has {largest} units; {len(self.units)} selected units in "
                  f"{len({self.unit_dir[r['citation_path']] for r in self.units})} directories; the run needs at least "
                  f"{max(-(-largest // limit), -(-len(self.units) // self.n_workers))} attempt times one after the other "
                  f"(without the rule: {-(-len(self.units) // self.n_workers)})")
        print(f"# sibling candidates (--sibling-candidates {self.sibling_specs or 'not given'}): "
              f"{len(self.sibling_external)} module(s) loaded")
        for problem in self.sibling_problems:
            print(f"#   SIBLING CANDIDATES PROBLEM (a real run refuses to start): {problem}")
        for row in self.units:
            citation = row["citation_path"]
            try:
                entries = self.sibling_entries(citation)
            except RuntimeError as exc:
                print(f"#   SIBLING PROBLEM (a real run aborts at this unit): {exc}")
                continue
            if entries:
                exists = [e for e in entries if os.path.lexists(os.path.join(cfg["policy_repo_path"], e["target"]))]
                print(f"#   {citation}: {len(entries) - len(exists)} sibling module(s) would be copied into the worker "
                      f"worktree now: {[os.path.basename(e['target']) for e in entries if e not in exists]}"
                      + (f"; {len(exists)} not copied (path exists in the checkout)" if exists else "")
                      + " (clean candidates of this run are added as they appear)")
        print("# Attempt assignment is dynamic in a real run (next free worker). Below: round robin.")
        print("# The cwd of each command is its worker's output root (workers/w<i>). The serial line "
              "'cwd for every command' below names the run root; in the parallel runner it does not apply.")
        print("# ---------------------------------------------------------------- serial runner dry-run output")
        return R.Runner.dry_run(self)

    # -- main
    def run(self) -> int:
        cfg, args = self.cfg, self.args
        rows = R.load_worklist(cfg["worklist"])
        self.units = R.select_units(rows, cfg["selection"], args.only)
        self.unit_info = {r["citation_path"]: R.main_module_info(r, cfg["policy_repo_path"]) for r in self.units}
        self.cited = R.scan_citing_modules(cfg["policy_repo_path"], [r["citation_path"] for r in self.units])
        self.setup_layout()
        self.setup_siblings()
        if args.dry_run:
            self.load_rows()
            return self.dry_run()
        if self.sibling_problems:
            raise R.StartRefused("--sibling-candidates:\n  - " + "\n  - ".join(self.sibling_problems))
        version, runtime_problems = R.validate_runtime_prefix(cfg["runtime_prefix"])
        if runtime_problems:
            raise R.StartRefused(runtime_problems[0])
        bad_env = R.forbidden_env_names(os.environ)
        if bad_env:
            raise R.StartRefused(f"forbidden environment names (API key / provider / R2 / Supabase): {bad_env}; "
                                 f"start the runner with `env -i` as in README-parallel.md", R.EXIT_AUTH)
        if (self.root / "results.jsonl").exists() and not (self.root / PARALLEL_MARKER).exists():
            raise R.StartRefused(f"{self.root} holds a serial run (results.jsonl without {PARALLEL_MARKER}); "
                                 f"use another --output-root")
        problems = self.layout_problems()
        if problems:
            raise R.StartRefused("layout check failed:\n  - " + "\n  - ".join(problems))
        self.root.mkdir(parents=True, exist_ok=True)
        self.acquire_lock()
        if (self.root / "STOP").exists():
            raise R.StartRefused(f"{self.root}/STOP exists; remove it to run")
        others = self.foreign_pids()
        if others:
            raise R.StartRefused(f"a signing supervisor process that is not part of this run is alive (pid {others}); "
                                 f"it shares the Codex subscription login. Wait for it to end.")
        self.load_rows()
        self.preflight(report_only=False)
        auth = self.auth_check("start")
        if not auth["ok"]:
            raise R.StartRefused("subscription auth pre-check failed:\n  - " + "\n  - ".join(auth["problems"]),
                                 R.EXIT_AUTH)
        self.writer = threading.Thread(target=self._writer_loop, name="record-writer", daemon=True)
        self.writer.start()
        try:
            self.prepare_private_dirs()
            self.create_worktrees()
            self.help_preflight()
            if (self.root / "ABORTED").exists():
                (self.root / "ABORTED").rename(self.root / f"ABORTED.{int(time.time())}")
            signal.signal(signal.SIGTERM, self.on_signal)
            signal.signal(signal.SIGINT, self.on_signal)
            if not (self.root / PARALLEL_MARKER).exists():
                R.write_atomic(self.root / PARALLEL_MARKER, json.dumps({
                    "runner": "runner_parallel.py", "parallel_runner_version": PARALLEL_VERSION,
                    "first_invocation_id": self.invocation_id}, indent=2) + "\n")
            with open(self.root / "invocations.jsonl", "a") as handle:
                handle.write(json.dumps({
                    "invocation_id": self.invocation_id, "started_utc": R.utc_now(), "pid": os.getpid(),
                    "runner_version": R.RUNNER_VERSION, "parallel_runner_version": PARALLEL_VERSION,
                    "serial_runner_sha256": R.sha256_file(SERIAL_PATH), "argv": sys.argv[1:], "pins": self.pins,
                    "worklist_sha256": R.sha256_file(Path(cfg["worklist"])), "units_selected": len(self.units),
                    "config": {k: v for k, v in cfg.items()}, "fake_encoder": self.fake,
                    "workers": self.n_workers, "policy_commit": self.policy_commit,
                    "sibling_candidate_sources": list(self.sibling_specs),
                    "sibling_candidates": {t: {"sha256": e["sha256"], "source": e["source"]}
                                           for t, e in sorted(self.sibling_external.items())},
                    "worker_cfg": {f"w{v.index}": {"output_root": v.cfg["output_root"],
                                                   "policy_repo_path": v.cfg["policy_repo_path"],
                                                   "tmp_root": v.cfg["tmp_root"],
                                                   "codex_auth_outbox": v.cfg["auth"]["codex_auth_outbox"]}
                                   for v in self.views}}, sort_keys=True) + "\n")
            for row in self.units:
                self.discard_orphans(row)
            for row in self.units:
                if self.state_for(row["citation_path"])["result"] == R.CITED:
                    self.record_cited(row)
            for row in self.units:
                self.record_review_note(row)
            pending = [r for r in self.units if not self.state_for(r["citation_path"])["terminal"]]
            self.log(f"RUN {cfg['run_name']} invocation {self.invocation_id}: {len(self.units)} units selected, "
                     f"{len(pending)} pending, {self.n_workers} workers, runtime {cfg['runtime_prefix']} "
                     f"(encoder {self.pins.get('encoder_version')}), policy commit {self.policy_commit}")
            groups = directory_groups(self.units, self.unit_dir)
            self.log(f"same-directory rule: {len(groups)} directories with two or more selected units, at most "
                     f"{self.same_dir_limit} unit(s) of one directory at a time (largest: "
                     f"{max((len(c) for c in groups.values()), default=0)} units); "
                     f"{len(self.sibling_external)} sibling candidate(s) from --sibling-candidates")
            self.log(f"unknown results: continue until {self.unknown_consecutive_limit} in a row or "
                     f"{self.unknown_total_limit} in this invocation, then abort")
            warning = self.check_policy_age()
            self.log(f"policy commit date {self.policy_age.get('commit_date') or 'unknown'} "
                     f"({self.policy_age.get('age_days')} days old); last `git fetch` in that repository: "
                     f"{self.policy_age.get('last_fetch_local') or 'no record'}; no fetch is made")
            if warning:
                self.log(f"WARNING: {warning}")
            self.write_summary()
            code = self.loop()
        except BaseException:
            self.interrupted = True
            self.finish()
            raise
        self.finish()
        return code

    def finish(self) -> None:
        """Wait for workers, check for leftover processes, delete outboxes unread, remove worktrees,
        write the final summary."""
        deadline = time.monotonic() + 120
        for thread in getattr(self, "_threads", {}).values():
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        report: dict = {}
        table = process_table()
        mine = descendants(table, os.getpid())
        markers = [str(v.outbox) for v in self.views] + [str(v.root / "encodings.db") for v in self.views]
        my_pgid = os.getpgrp()

        def ours_by_group(pgid: int, cmd: str) -> bool:
            # a process group seen during the run; the command must also look like ours (a pgid can be reused)
            seen = self.seen_pgids.get(pgid)
            return bool(seen) and pgid != my_pgid and (
                cmd in seen or self.supervisor_pattern in cmd or "codex" in cmd or "axiom-encode" in cmd
                or bool(self.fake and self.fake in cmd))

        leftovers = sorted(pid for pid, (_ppid, pgid, cmd) in table.items() if pid != os.getpid() and (
            ours_by_group(pgid, cmd) or (pid in mine and pgid != my_pgid) or any(m in cmd for m in markers)))
        report["leftover_processes_found"] = [{"pid": p, "command": table[p][2][:200]} for p in leftovers]
        for pgid in sorted({table[p][1] for p in leftovers if table[p][1] != my_pgid}):
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        for pid in leftovers:
            try:
                os.kill(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        if leftovers:
            time.sleep(0.5)
            self.log(f"WARNING: {len(leftovers)} leftover process(es) of this run were alive after the workers "
                     f"ended; killed: {leftovers}")
        alive = [p for p in leftovers if p in process_table()]
        report["leftover_processes_alive_after_kill"] = alive
        report["supervisor_processes_of_this_run_alive"] = bool(alive)
        removed = {}
        for view in self.views:
            removed[f"w{view.index}"] = delete_outbox_files(view.outbox.parent)
            try:
                view.outbox.parent.rmdir()
            except OSError:
                pass
        try:
            self.private_dir.rmdir()
        except OSError:
            pass
        report["auth_outbox_files_deleted_unread"] = removed
        report["auth_outbox_files_left"] = [str(v.outbox) for v in self.views if v.outbox.exists()]
        scratch, kept_tmp = 0, []
        for view in self.views:
            scratch += remove_codex_scratch(view.tmp_root)
            for sub in sorted(view.tmp_root.glob("*")) if view.tmp_root.is_dir() else []:
                scratch += remove_codex_scratch(sub)
                R.Runner.remove_tmpdir(str(sub))
            if not R.Runner.remove_tmpdir(str(view.tmp_root)) and view.tmp_root.exists():
                kept_tmp.append(str(view.tmp_root))
        if self.tmp_run_dir is not None:
            for folder in (self.tmp_run_dir, self.tmp_run_dir.parent):
                try:
                    folder.rmdir()
                except OSError:
                    pass
        report["codex_scratch_dirs_removed_unread"] = scratch
        report["tmpdirs_kept_for_inspection"] = kept_tmp
        # A sibling overlay stays only if a worker ended without a row (runner error, hard kill of a thread).
        overlay_left = []
        for view in self.views:
            thread = getattr(self, "_threads", {}).get(view.index)
            if view.overlay is not None and not (thread is not None and thread.is_alive()):
                view.remove_overlay()
            if view.overlay is not None:
                overlay_left += [item["path"] for item in view.overlay["files"]]
        report["sibling_overlay_files_left"] = overlay_left
        report["worktrees"] = self.remove_worktrees() if self.views else []
        self.cleanup_report = report
        self.log("CLEANUP: " + json.dumps(report, sort_keys=True))
        try:
            self.name_overlaps = self.find_overlaps() if self.unit_target else None
        except Exception as exc:  # noqa: BLE001 (a report must not stop the cleanup)
            self.log(f"rule name overlap report failed: {type(exc).__name__}: {exc}")
        for item in self.name_overlaps or []:
            self.log(f"WARNING: rule name `{item['name']}` is exported by {len(item['modules'])} clean candidates of "
                     f"{item['directory']}: {', '.join(os.path.basename(m) for m in item['modules'])}")
        if self.root.is_dir() and (self.root / "summary.json").exists() or self.rows:
            try:
                self.write_summary()
            except Exception as exc:  # noqa: BLE001
                self.log(f"final summary failed: {type(exc).__name__}: {exc}")
        if self.writer is not None and self.writer.is_alive():
            self.write_q.put(None)
            self.writer.join(timeout=30)

    # -- scheduling
    def _worker_run(self, view: WorkerView, row: dict) -> None:
        citation = row["citation_path"]
        try:
            head, status = R.git_head(view.worktree), R.git_status_lines(view.worktree)
            if head != self.policy_commit or status is None or status:
                self.done_q.put(("dirty_before", view.index, citation,
                                 f"worktree {view.worktree} at {head}, changes {(status or ['git failed'])[:3]}"))
                return
            # Sibling modules of the same directory go into the worktree only now (after the clean check)
            # and leave it in augment_row(), before the row of the attempt is written.
            view.place_overlay(citation)
            result = R.Runner.run_attempt(view, row)
            self.done_q.put(("result", view.index, citation, result))
        except BaseException as exc:  # noqa: BLE001
            try:
                view.remove_overlay()   # no row was written: do not leave the copies in the worktree
            except Exception:  # noqa: BLE001
                pass
            self.done_q.put(("error", view.index, citation,
                             f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-1500:]}"))

    def _track_processes(self) -> None:
        """Remember the process groups of the running attempts (pgid -> commands seen in it)."""
        table = process_table()
        my_pgid = os.getpgrp()
        for pid in descendants(table, os.getpid()):
            pgid = table[pid][1]
            if pgid != my_pgid:
                self.seen_pgids.setdefault(pgid, set()).add(table[pid][2])

    def _next_unit(self, in_flight_citations: set, units_started: set, allow_new: bool) -> dict | None:
        with self.state_lock:
            return pick_next_unit(self.units, self.unit_dir, in_flight_citations,
                                  lambda citation: self.state_for(citation)["terminal"], units_started, allow_new,
                                  self.same_dir_limit)

    def loop(self) -> int:
        cfg, args = self.cfg, self.args
        gap = float(cfg["gap_seconds"])
        start = time.monotonic()
        # worker w may start its first attempt at start + (w - 1) * gap
        free_at = {v.index: start + (v.index - 1) * gap for v in self.views}
        in_flight: dict[int, dict] = {}
        self._threads: dict[int, threading.Thread] = {}
        units_started: set[str] = set()
        stop_reason = abort_reason = None
        foreign_since = None
        last_track = 0.0
        while True:
            # 1. results
            try:
                kind, w, citation, payload = self.done_q.get(timeout=0.2)
            except queue.Empty:
                kind = None
            if kind is not None:
                flight = in_flight.pop(w)
                free_at[w] = time.monotonic() + gap
                row = flight["row"]
                if kind == "error":
                    abort_reason = abort_reason or f"runner error on {citation} (worker {w}): {payload.splitlines()[0]}"
                    self.log(f"ERROR w{w} {citation}: {payload}")
                elif kind == "dirty_before":
                    abort_reason = abort_reason or f"worker {w} worktree is not clean before an attempt of {citation}: {payload}"
                else:
                    reason, stop = self.handle_result(w, row, payload, flight["started"])
                    if reason:
                        abort_reason = abort_reason or reason
                    if stop:
                        stop_reason = stop_reason or stop
                    if self.state_for(citation)["terminal"]:
                        self.record_review_note(row)
                self.write_summary()
            now = time.monotonic()
            if now - last_track >= 1.0 and in_flight:
                self._track_processes()
                last_track = now
            # 2. stop conditions (drain: running attempts finish)
            if not stop_reason and not abort_reason:
                stop_reason = self.stop_reason()
            if self.interrupted:
                stop_reason = "interrupted by signal"
            if stop_reason or abort_reason or self.writer_error:
                if self.writer_error and not abort_reason:
                    abort_reason = f"record writer failed: {self.writer_error}"
                if not in_flight:
                    break
                continue
            # 3. dispatch
            if now < self.pause_until:
                continue
            if self.need_auth_after_pause:
                self.need_auth_after_pause = False
                auth = self.auth_check("after rate limit")
                if not auth["ok"]:
                    abort_reason = "subscription auth pre-check failed: " + "; ".join(auth["problems"])
                    continue
            if self.probe and in_flight:
                continue
            idle = [w for w in sorted(free_at) if w not in in_flight and free_at[w] <= now]
            if not idle:
                continue
            allow_new = not (args.max_units and len(units_started) >= args.max_units)
            row = self._next_unit({f["citation"] for f in in_flight.values()}, units_started, allow_new)
            if row is None:
                if not in_flight:
                    if not allow_new and self._next_unit(set(), units_started, True) is not None:
                        stop_reason = f"max-units {args.max_units}"
                    break
                continue
            foreign = self.foreign_pids()
            if foreign:
                foreign_since = foreign_since or now
                if now - foreign_since >= FOREIGN_WAIT_LIMIT_S:
                    abort_reason = "another signing supervisor process stayed alive for 30 min"
                elif foreign_since == now:
                    self.log(f"a signing supervisor process that is not part of this run is alive (pid {foreign}); "
                             f"waiting")
                continue
            foreign_since = None
            citation = row["citation_path"]
            if citation not in units_started:
                every = int(cfg["auth_check_every_units"])
                if units_started and every > 0 and len(units_started) % every == 0:
                    auth = self.auth_check(f"before unit {len(units_started) + 1}")
                    if not auth["ok"]:
                        abort_reason = "subscription auth pre-check failed: " + "; ".join(auth["problems"])
                        continue
                units_started.add(citation)
            view = self.views[idle[0] - 1]
            with self.state_lock:
                view.planned = None
                view.planned = view.plan_attempt(row)
            thread = threading.Thread(target=self._worker_run, args=(view, row), name=f"worker-{view.index}",
                                      daemon=True)
            in_flight[view.index] = {"citation": citation, "row": row, "started": time.monotonic()}
            self._threads[view.index] = thread
            thread.start()
        # end of the loop: no attempt is running
        if abort_reason:
            return self.abort(abort_reason)
        if stop_reason:
            return self.stopped(stop_reason)
        pending = [r for r in self.units if not self.state_for(r["citation_path"])["terminal"]]
        unknown = self.units_with_result(R.UNKNOWN)
        if pending:
            self.run_state = {"status": "stopped", "reason": None}
        elif unknown:
            # Never `complete` with an unknown unit: a script that looks for 'complete' must not pass.
            self.run_state = {"status": COMPLETE_WITH_UNKNOWNS,
                              "reason": f"{len(unknown)} unit(s) have the result `unknown` (not classified; a "
                                        f"person must read the attempt folders): {', '.join(unknown[:5])}"
                                        + (" ..." if len(unknown) > 5 else "")}
        else:
            self.run_state = {"status": "complete", "reason": None}
        self.log(f"DONE: {len(self.units) - len(pending)} of {len(self.units)} units have a final result"
                 + (f"; {len(unknown)} of them `unknown` -> run state {COMPLETE_WITH_UNKNOWNS}" if unknown else ""))
        self.write_summary()
        return R.EXIT_OK

    def units_with_result(self, result: str) -> list[str]:
        """Citations of the selected units whose final result is `result` (every invocation counts)."""
        found = []
        for row in self.units:
            state = self.state_for(row["citation_path"])
            if state["terminal"] and state["result"] == result:
                found.append(row["citation_path"])
        return found

    def check_policy_age(self) -> str | None:
        """Sets policy_age and policy_stale_warning (local git only, no fetch)."""
        repo = self.cfg["policy_repo_path"]
        self.policy_age = policy_commit_age(repo) if repo else {}
        self.policy_stale_warning = staleness_warning(self.policy_age, self.policy_stale_days) if repo else None
        return self.policy_stale_warning

    def handle_result(self, w: int, row: dict, result: dict, started: float) -> tuple[str | None, str | None]:
        """(abort reason, stop reason) after one attempt. The serial runner's rules, counted across workers."""
        cfg = self.cfg
        citation = row["citation_path"]
        outcome = result["outcome"]
        after_pause = started >= self.pause_until   # the attempt started after the last pause ended
        if outcome == R.INTERRUPTED:
            return None, "interrupted by signal"
        if result.get("worktree_clean_after") is not True or result.get("policy_repo_clean_after") is False:
            return (f"the worktree of worker {w} is not clean after attempt {result['attempt']} of {citation}: "
                    f"{result.get('policy_repo_changes_after') or R.git_status_lines(self.views[w - 1].worktree)}"), None
        if outcome == R.UNKNOWN:
            # 0.2.1: one unknown result does not abort the batch. The unit is final (`unknown`, no retry). The
            # run aborts, as before, when unknown results repeat: N in a row or M in this invocation.
            self.unknown_streak += 1
            self.unknown_total += 1
            evidence = result.get("unknown_evidence") or {}
            self.unknown_events.append({"citation": citation, "attempt": result["attempt"], "worker": w,
                                        "outcome_detail": result["outcome_detail"],
                                        "sleep_suspected": evidence.get("sleep_suspected"),
                                        "attempt_dir": result.get("attempt_dir")})
            what = f"unknown outcome for {citation} attempt {result['attempt']}: {result['outcome_detail']}"
            if self.unknown_streak >= self.unknown_consecutive_limit:
                return (f"{what} ({self.unknown_streak} unknown result(s) in a row; limit "
                        f"{self.unknown_consecutive_limit}, --unknown-consecutive-limit)"), None
            if self.unknown_total >= self.unknown_total_limit:
                return (f"{what} ({self.unknown_total} unknown result(s) in this invocation; limit "
                        f"{self.unknown_total_limit}, --unknown-total-limit)"), None
            self.log(f"WARNING: {what}. The unit is recorded as `unknown` (final, no retry) and the run continues: "
                     f"{self.unknown_streak} in a row (abort at {self.unknown_consecutive_limit}), "
                     f"{self.unknown_total} in this invocation (abort at {self.unknown_total_limit})"
                     + (f"; the Mac slept about {evidence.get('wall_clock_gap_s'):g} s during the attempt"
                        if evidence.get("sleep_suspected") else ""))
            return None, None   # not a proof that the encoder works: the infra and pause counters stay as they are
        if outcome == R.RATE_LIMITED:
            if not after_pause:
                self.log(f"limit on {citation} (worker {w}) from an attempt that started before the last pause; "
                         f"same episode, no new pause")
                return None, None
            self.pause_streak += 1
            if self.pause_streak > MAX_PAUSES_IN_A_ROW:
                return None, (f"{MAX_PAUSES_IN_A_ROW} rate-limit / capacity pauses in a row did not help "
                              f"(last: {result['infra_kind']} on {citation})")
            seconds = min(float(self.args.rate_limit_pause_seconds) * 2 ** (self.pause_streak - 1),
                          float(cfg["rate_limit_pause_max_min"]) * 60)
            now = time.monotonic()
            self.pause_until = now + seconds
            self.probe = True
            self.need_auth_after_pause = True
            wall = time.time()
            self.pauses.append({"streak": self.pause_streak, "seconds": seconds, "kind": result["infra_kind"],
                                "citation": citation, "worker": w, "start_epoch": round(wall, 3),
                                "end_epoch": round(wall + seconds, 3), "start_local": R.local_now()})
            self.log(f"{result['infra_kind']} on {citation} (worker {w}): pause ALL workers {seconds:g} s "
                     f"(pause {self.pause_streak} of {MAX_PAUSES_IN_A_ROW} in a row), then one probe attempt")
            return None, None
        if outcome == R.INFRA:
            self.consecutive_infra += 1
            if result["infra_kind"] == R.REQUIRED_IMPORT_REFUSED:
                return (f"the encoder refused a required import of {citation}: {result['outcome_detail']} "
                        f"(correct the worklist)"), None
            if result["infra_kind"] == "auth":
                return (f"auth failure on {citation}: {result['outcome_detail']} "
                        f"(operator: run `codex login`; the runner never touches credentials)"), None
            if self.consecutive_infra >= int(cfg["abort_after_consecutive_infra"]):
                return (f"{self.consecutive_infra} consecutive infrastructure failures "
                        f"(last: {result['infra_kind']} on {citation})"), None
            auth = self.auth_check("after infrastructure error")
            if not auth["ok"]:
                return "subscription auth pre-check failed: " + "; ".join(auth["problems"]), None
            return None, None
        if outcome == R.CONTEXT_INCOMPLETE:
            # The gate stopped the unit before any model call. It is final and uses no attempt. It is no proof
            # that the login works, so the infra, pause and unknown counters stay as they are.
            self.log(f"{citation}: {R.CONTEXT_INCOMPLETE} (no model call, no attempt used): "
                     f"{result['outcome_detail']}")
            return None, None
        self.consecutive_infra = 0
        if outcome in READABLE_OUTCOMES:
            self.unknown_streak = 0
        if outcome == INCOMPLETE:
            self.log(f"WARNING: {citation} attempt {result['attempt']}: {INCOMPLETE} (failed unit, not a clean "
                     f"candidate, no retry): {result['outcome_detail']}")
        if after_pause:
            self.pause_streak = 0
            self.probe = False
        return None, None


# --------------------------------------------------------------------------- arguments
def parse_args(argv=None):
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    pre.add_argument("--workers", type=int, default=DEFAULT_WORKERS)
    pre.add_argument("--keep-worktrees", action="store_true")
    pre.add_argument("--gap-seconds", type=float, default=DEFAULT_GAP_SECONDS)
    pre.add_argument("--rate-limit-pause-seconds", type=float, default=DEFAULT_PAUSE_SECONDS)
    pre.add_argument("--test-supervisor-pattern")
    pre.add_argument("--sibling-candidates", action="append", metavar="FOLDER[,FOLDER]")
    pre.add_argument("--same-directory-limit", type=int, default=1)
    pre.add_argument("--unknown-consecutive-limit", type=int, default=DEFAULT_UNKNOWN_CONSECUTIVE_LIMIT)
    pre.add_argument("--unknown-total-limit", type=int, default=DEFAULT_UNKNOWN_TOTAL_LIMIT)
    pre.add_argument("--policy-stale-days", type=float, default=DEFAULT_POLICY_STALE_DAYS)
    pre.add_argument("-h", "--help", action="store_true")
    known, rest = pre.parse_known_args(argv)
    if known.help:
        print(__doc__)
        print("Parallel options:\n"
              f"  --workers N                 workers (default {DEFAULT_WORKERS}, max {MAX_WORKERS})\n"
              "  --keep-worktrees            keep the worker worktrees at the end\n"
              f"  --gap-seconds S             gap between two attempts of one worker (default {DEFAULT_GAP_SECONDS:g})\n"
              f"  --rate-limit-pause-seconds S first pause on a limit (default {DEFAULT_PAUSE_SECONDS:g}; doubles)\n"
              "  --test-supervisor-pattern P tests only (with --fake-encoder)\n"
              "  --sibling-candidates F[,F]  clean candidates of earlier runs that are not on main yet: output root\n"
              "                              of a run (results.jsonl) or a folder tree with modules at their\n"
              "                              target paths; copied into the worker worktree as sibling modules\n"
              "                              for units of the same directory (repeat or comma-separate)\n"
              "  --same-directory-limit N    units of one target directory that may run at the same time\n"
              "                              (default 1 = in sequence; above 1, units that run at the same time\n"
              "                              do not see each other and can produce the same rule name)\n"
              f"  --unknown-consecutive-limit N abort after N unknown results in a row (default "
              f"{DEFAULT_UNKNOWN_CONSECUTIVE_LIMIT}; 1 = abort at the first one, as before 0.2.1)\n"
              f"  --unknown-total-limit M     abort after M unknown results in one invocation (default "
              f"{DEFAULT_UNKNOWN_TOTAL_LIMIT})\n"
              f"  --policy-stale-days D       WARNING when the policy commit is older than D days (default "
              f"{DEFAULT_POLICY_STALE_DAYS:g}; 0 = no check; never a fetch)\n\n"
              "Every option of runner.py is accepted (except --max-attempts above 1):\n")
        R.parse_args(["--help"])
    args = R.parse_args(rest)
    for key, value in vars(known).items():
        setattr(args, key, value)
    args.sibling_candidates = [item.strip() for value in (known.sibling_candidates or [])
                               for item in value.split(",") if item.strip()]
    return args


def load_parallel_config(args) -> dict:
    if args.workers < 1 or args.workers > MAX_WORKERS:
        raise R.StartRefused(f"--workers must be 1..{MAX_WORKERS} (got {args.workers})")
    if args.max_attempts is not None and args.max_attempts != 1:
        raise R.StartRefused("--max-attempts must be 1 in the parallel runner: a second attempt runs only for a unit "
                             "that is eligible for the feedback retry or the review retry, never a blind repeat")
    if args.test_supervisor_pattern and not args.fake_encoder:
        raise R.StartRefused("--test-supervisor-pattern is for tests with --fake-encoder only")
    if args.same_directory_limit < 1 or args.same_directory_limit > MAX_WORKERS:
        raise R.StartRefused(f"--same-directory-limit must be 1..{MAX_WORKERS} (got {args.same_directory_limit})")
    if args.unknown_consecutive_limit < 1 or args.unknown_total_limit < 1:
        raise R.StartRefused("--unknown-consecutive-limit and --unknown-total-limit must be >= 1 "
                             "(1 = abort at the first unknown result)")
    if args.policy_stale_days < 0:
        raise R.StartRefused("--policy-stale-days must be >= 0 (0 = no check)")
    if args.gap_seconds < 0 or args.rate_limit_pause_seconds <= 0:
        raise R.StartRefused("--gap-seconds must be >= 0 and --rate-limit-pause-seconds > 0")
    loaded = {}
    if args.config:
        with open(args.config, "rb") as handle:
            loaded = tomllib.load(handle)
    configured_attempts = loaded.get("max_attempts")
    args.max_attempts = 1
    cfg = R.load_config(args)
    serial_root = cfg["output_root"]
    if args.output_root is None:
        cfg["output_root"] = serial_root.rstrip("/") + "-parallel"
        if args.run_name is None:
            cfg["run_name"] = cfg["run_name"] + "-parallel"
    if not R.RUN_NAME_RX.fullmatch(cfg["run_name"]):
        raise R.StartRefused(f"run_name {cfg['run_name']!r} must match {R.RUN_NAME_RX.pattern}")
    if "lock_file" not in loaded:
        cfg["lock_file"] = os.path.join(cfg["output_root"], "runner.lock")
    cfg["tmp_root"] = ""   # not used: each worker has its own TMPDIR outside any git repository
    cfg["gap_seconds"] = float(args.gap_seconds)
    cfg["max_attempts"] = 1
    cfg["_configured_max_attempts"] = configured_attempts
    return cfg


def main(argv=None) -> int:
    args = parse_args(argv)
    runner = None
    try:
        cfg = load_parallel_config(args)
        cfg.pop("_configured_max_attempts", None)
        if args.fake_encoder and not os.path.isfile(args.fake_encoder):
            raise R.StartRefused(f"--fake-encoder {args.fake_encoder} does not exist")
        runner = ParallelRunner(cfg, args)
        return runner.run()
    except R.StartRefused as exc:
        print(f"refusing to start: {exc}", file=sys.stderr)
        return exc.code
    finally:
        if runner is not None and runner.lock_handle is not None:
            runner.lock_handle.close()


if __name__ == "__main__":
    sys.exit(main())
