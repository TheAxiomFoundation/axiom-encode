"""``axiom-encode contributor``: run the central encode queue on a second machine.

The contributor encode kit is the first worker of the central queue
(:mod:`axiom_encode.encode_queue`). A person starts it with one command on a
machine with the installed runtime and a subscription login:

    axiom-encode contributor run --config ~/.config/axiom-encode/contributor.toml

Per batch it

1. checks the preconditions (:func:`preflight`): the installed runtime is the
   version of this checkout; no API key, provider, R2 or Supabase variable is
   set; the Codex subscription login file exists (it is never read); no other
   encode, runner or signing supervisor runs; enough disk; the lid is open
   and the battery is not low;
2. claims units from the packages assigned to the person (a lease, an atomic
   claim; another machine never gets the same unit);
3. runs them with the local parallel runner
   (``scripts/local_encode_runner/runner_parallel.py``, the runner of the
   live queue, unchanged): one attempt per unit, no feedback, review or
   infrastructure retries, a worktree, a
   database, a TMPDIR and an auth outbox per worker, a clean child
   environment, no signing, no ``--apply``, no telemetry sync, no GitHub write;
4. marks every claimed unit ``encoding`` before the runner starts (fail
   closed: if the kit dies, the units count as attempted), and keeps the
   leases alive while the batch runs;
5. reports every unit: ``candidate``, ``refused`` (first finding id),
   ``blocked`` (attempted once with no usable result: timeout, interrupt,
   infrastructure error after the start) or ``release`` (not an attempt: the
   unit never started, or every attempt was a rate, usage or auth limit);
   and
6. stops on a usage, rate or auth limit, on many timeouts, or when one check
   refuses most of a batch, and prints a short summary.

Results stay in ``results_root`` outside every git checkout. ``publish``
turns reviewed clean candidates into candidate pull request branches (module
and test only, on the newest RuleSpec main) with the review record that the
promotion lane reads. ``bundle`` writes the typed outcomes of a run, with no
source text, for the analysis of the queue owner.

Nothing here uses or asks for an API key, signs, dispatches a workflow or
merges.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tomllib
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from axiom_encode.encode_queue import model
from axiom_encode.encode_queue.model import QueueError
from axiom_encode.encode_queue.service import EncodeQueue
from axiom_encode.encode_queue.store import (
    GitHubApiError,
    GitHubBranchStore,
    GitHubUnknownResult,
    LocalFileStore,
    QueueStore,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNNER_DIR = REPO_ROOT / "scripts" / "local_encode_runner"
ENV_CONFIG = "AXIOM_ENCODE_CONTRIBUTOR_CONFIG"
RUN_SCHEMA = "axiom-encode/contributor-run/v1"
BUNDLE_SCHEMA = "axiom-encode/contributor-results-bundle/v1"
# Below this the runtime lacks fixes the first worklists need (PR 2486,
# numeric-only values). The main rule is stricter: runtime == this checkout.
MINIMUM_RUNTIME_VERSION = "0.2.2429"
RUNTIME_RX = re.compile(r"axiom-verification-(\d+\.\d+\.\d+)")
# The names the live runner refuses (values are never read).
_FORBIDDEN_PREFIXES = ("ANTHROPIC_", "OPENAI_", "R2_", "AWS_", "CLOUDFLARE_")
_FORBIDDEN_NAMES = ("CODEX_HOME", "CODEX_API_KEY")
# Processes that must not run beside a batch: another runner or encode, and
# any signing supervisor (one Codex login allows one encode at a time).
_BUSY_PATTERNS = (
    "axiom-encode-signing-supervisor",
    "runner_parallel.py",
    "local_encode_runner/runner.py",
    "fallback_chain",
    " axiom-encode encode ",
    "axiom_encode.cli encode ",
)
CHILD_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"

# Results of the runner (runner.py constants).
CLEAN = "clean_candidate"
REFUSED = "refused"
DEFERRED = "deferred_module"
CITED = "already_cited_on_main"
# The only outcome that cannot have reached the model: the provider refused
# the call (rate, usage or auth limit, "at capacity"). An interrupt or an
# infrastructure error can come after model calls, so it counts as an attempt.
NOT_AN_ATTEMPT = ("rate_limited",)
SLOW = ("timeout", "unknown", "infra_gave_up", "incomplete_output")
_CATEGORY_CLEAN = re.compile(r"[^a-z0-9_.:/-]+")
# The local runner refuses a whole worklist when one citation is not a plain
# path (runner.py CITATION_RX), for example one with ":" or ",".
RUNNER_CITATION_RX = re.compile(r"[a-z0-9][a-z0-9._-]*(/[a-z0-9][a-z0-9._-]*)+")


class KitError(Exception):
    """A refusal of the kit. Nothing was claimed, or every claim was released."""


# ------------------------------------------------------------------ config


@dataclass
class KitConfig:
    machine: str
    person: str
    runtime_prefix: Path
    corpus_path: Path
    corpus_ref: str
    engine_path: Path
    engine_ref: str
    rulespec_path: Path
    results_root: Path
    store_dir: Path | None = None
    repo: str | None = None
    branch: str = "encoding-queue-state"
    prefix: str = "central-queue"
    packages: list[str] = field(default_factory=list)
    workers: int = 2
    batch_size: int = 8
    max_batches: int = 0
    lease_seconds: int = 30 * 60
    heartbeat_seconds: int = 240
    model_name: str = "gpt-6.1-sol"
    timeout_min: float = 15.0
    min_free_gb: float = 20.0
    min_battery: int = 30
    codex_auth_file: Path = Path("~/.codex/auth.json")
    codex_bin: str = ""
    login_status_check: bool = True
    lock_file: Path | None = None
    trust_keys: dict[str, str] = field(default_factory=dict)
    # Tests only (never read from the TOML file): extra runner arguments, such
    # as the fake encoder of tests/fixtures/local_encode_runner, and extra
    # runner config lines.
    runner_test_args: list[str] = field(default_factory=list)
    runner_test_config: str = ""

    @property
    def lock_path(self) -> Path:
        return self.lock_file or self.results_root / "contributor.lock"


_PATH_KEYS = (
    "runtime_prefix",
    "corpus_path",
    "engine_path",
    "rulespec_path",
    "results_root",
    "store_dir",
    "codex_auth_file",
    "lock_file",
)


def load_config(path: Path) -> KitConfig:
    """Read the kit configuration (TOML, outside every git checkout)."""

    try:
        raw = tomllib.loads(path.read_text())
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise KitError(f"config {path} cannot be read: {error}") from None
    queue = raw.pop("queue", {}) or {}
    trust = raw.pop("trust", {}) or {}
    raw.update({k: v for k, v in queue.items() if k in ("store_dir", "repo")})
    for key in ("branch", "prefix", "packages"):
        if key in queue:
            raw[key] = queue[key]
    if "model" in raw:
        raw["model_name"] = raw.pop("model")
    known = set(KitConfig.__dataclass_fields__) - {
        "runner_test_args",
        "runner_test_config",
        "trust_keys",
    }
    unknown = sorted(set(raw) - known)
    if unknown:
        raise KitError(f"config {path}: unknown keys {unknown}")
    for key in _PATH_KEYS:
        if raw.get(key):
            raw[key] = Path(os.path.expanduser(str(raw[key])))
    try:
        cfg = KitConfig(**raw, trust_keys={k: str(v) for k, v in trust.items()})
    except TypeError as error:
        raise KitError(f"config {path}: {error}") from None
    model.check_owner(cfg.machine, cfg.person)
    if bool(cfg.store_dir) == bool(cfg.repo):
        raise KitError("config: set exactly one of queue.repo or queue.store_dir")
    if not 1 <= cfg.workers <= 8:
        raise KitError("config: workers must be 1 to 8")
    if not 1 <= cfg.batch_size <= model.MAX_CLAIM_COUNT:
        raise KitError(f"config: batch_size must be 1 to {model.MAX_CLAIM_COUNT}")
    for package in cfg.packages:
        model.check_package_id(package)
    return cfg


def open_store(cfg: KitConfig) -> QueueStore:
    if cfg.store_dir:
        return LocalFileStore(cfg.store_dir)
    return GitHubBranchStore(
        cfg.repo,
        branch=cfg.branch,
        prefix=cfg.prefix,
        cache_dir=str(cfg.results_root / ".queue-cache"),
    )


# --------------------------------------------------------------- preflight


def version_tuple(text: str) -> tuple[int, ...]:
    return tuple(int(part) for part in text.split("."))


def forbidden_env_names(environ: dict[str, str] | os._Environ) -> list[str]:
    """Names of API key, provider, R2 and Supabase variables. Values unread."""

    bad = []
    for name in environ:
        upper = name.upper()
        if (
            upper.endswith(("_API_KEY", "_API_TOKEN"))
            or upper.startswith(_FORBIDDEN_PREFIXES)
            or "SUPABASE" in upper
            or upper in _FORBIDDEN_NAMES
        ):
            bad.append(name)
    return sorted(bad)


def busy_processes(ps_lines: list[str], own_pid: int) -> list[str]:
    found = []
    for line in ps_lines:
        parts = line.strip().split(None, 1)
        if len(parts) != 2 or not parts[0].isdigit() or int(parts[0]) == own_pid:
            continue
        command = f" {parts[1]} "
        if any(pattern in command for pattern in _BUSY_PATTERNS):
            found.append(f"{parts[0]} {parts[1][:120]}")
    return found


def parse_power(pmset: str, ioreg: str) -> dict[str, Any]:
    """Battery and lid state from ``pmset -g batt`` and ``ioreg``."""

    percent = re.search(r"(\d+)%", pmset)
    return {
        "on_ac": "AC Power" in pmset,
        "discharging": "discharging" in pmset,
        "battery_percent": int(percent.group(1)) if percent else None,
        "lid_closed": '"AppleClamshellState" = Yes' in ioreg,
    }


@dataclass
class Probe:
    """What the preflight reads from the machine. Tests replace it."""

    environ: dict[str, str]
    checkout_version: str
    ps_lines: list[str]
    free_gb: float
    power: dict[str, Any] | None
    own_pid: int
    which: Callable[[str], str | None] = shutil.which

    @classmethod
    def live(cls, cfg: KitConfig) -> Probe:
        from axiom_encode import __version__

        ps = subprocess.run(
            ["ps", "-axo", "pid=,command="], capture_output=True, text=True
        ).stdout.splitlines()
        cfg.results_root.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(cfg.results_root).free / 1e9
        power = None
        if sys.platform == "darwin":
            pmset = subprocess.run(
                ["pmset", "-g", "batt"], capture_output=True, text=True
            ).stdout
            ioreg = subprocess.run(
                ["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"],
                capture_output=True,
                text=True,
            ).stdout
            power = parse_power(pmset, ioreg)
        return cls(dict(os.environ), __version__, ps, free, power, os.getpid())


def preflight(cfg: KitConfig, probe: Probe) -> tuple[list[str], dict[str, Any]]:
    """Problems that refuse a start, and a report of what was checked."""

    problems: list[str] = []
    report: dict[str, Any] = {"checkout_version": probe.checkout_version}
    match = RUNTIME_RX.fullmatch(cfg.runtime_prefix.name)
    runtime = match.group(1) if match else None
    report["runtime_version"] = runtime
    if runtime is None:
        problems.append(
            f"runtime_prefix {cfg.runtime_prefix} is not an "
            "/opt/axiom-verification-<version> folder"
        )
    elif not cfg.runtime_prefix.is_dir():
        problems.append(f"runtime {cfg.runtime_prefix} is not installed")
    elif runtime != probe.checkout_version:
        problems.append(
            f"installed runtime {runtime} is not the version of this checkout "
            f"({probe.checkout_version}); update the checkout to main, or "
            "install the runtime of main (docs/contributor-encode-queue.md)"
        )
    if runtime and version_tuple(runtime) < version_tuple(MINIMUM_RUNTIME_VERSION):
        problems.append(
            f"runtime {runtime} is older than {MINIMUM_RUNTIME_VERSION}, "
            "which has the fixes the worklists need"
        )
    bad_env = forbidden_env_names(probe.environ)
    report["forbidden_env_names"] = bad_env
    report["auth_file_present"] = cfg.codex_auth_file.is_file()
    if not report["auth_file_present"]:
        problems.append(
            f"no Codex login file at {cfg.codex_auth_file}: run `codex login` "
            "with the ChatGPT subscription (never an API key)"
        )
    for tool in ("codex", "claude", "git"):
        if probe.which(tool) is None and not (tool == "codex" and cfg.codex_bin):
            problems.append(f"`{tool}` is not on PATH")
    busy = busy_processes(probe.ps_lines, probe.own_pid)
    report["busy_processes"] = busy
    if busy:
        problems.append(
            f"another encode, runner or signing supervisor runs: {busy[:3]}"
        )
    report["free_gb"] = round(probe.free_gb, 1)
    if probe.free_gb < cfg.min_free_gb:
        problems.append(
            f"only {probe.free_gb:.0f} GB free under {cfg.results_root} "
            f"(need {cfg.min_free_gb:g})"
        )
    report["power"] = probe.power
    if probe.power:
        if probe.power["lid_closed"]:
            problems.append("the lid is closed (a closed lid on battery sleeps)")
        level = probe.power["battery_percent"]
        if probe.power["discharging"] and level is not None and level < cfg.min_battery:
            problems.append(
                f"battery {level}% is discharging, under {cfg.min_battery}%"
            )
    for label, path in (
        ("corpus_path", cfg.corpus_path),
        ("engine_path", cfg.engine_path),
        ("rulespec_path", cfg.rulespec_path),
    ):
        if not path.is_dir():
            problems.append(f"{label} {path} is not a directory")
    for label, path in (("results_root", cfg.results_root),):
        if _inside_git(path):
            problems.append(f"{label} {path} is inside a git checkout")
    return problems, report


def _inside_git(path: Path) -> bool:
    probe = path if path.exists() else path.parent
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    result = subprocess.run(
        ["git", "-C", str(probe), "rev-parse", "--is-inside-work-tree"],
        capture_output=True,
        text=True,
    )
    return result.returncode == 0 and result.stdout.strip() == "true"


def child_environment(environ: dict[str, str] | os._Environ) -> dict[str, str]:
    """The runner's environment: a few names, never a key (``env -i``)."""

    env = {
        "HOME": environ.get("HOME") or os.path.expanduser("~"),
        "USER": environ.get("USER") or environ.get("LOGNAME") or "",
        "LANG": environ.get("LANG") or "en_US.UTF-8",
        "PATH": environ.get("PATH") or CHILD_PATH,
    }
    env["LOGNAME"] = env["USER"]
    if "TMPDIR" in environ:
        env["TMPDIR"] = environ["TMPDIR"]
    assert not forbidden_env_names(env)
    return env


# ------------------------------------------------------------- the lock


class RunLock:
    """One kit run per lock path (its own path, never the live queue's)."""

    def __init__(self, path: Path):
        import fcntl

        path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = open(path, "a+")
        try:
            fcntl.flock(self._handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            self._handle.close()
            raise KitError(f"another kit run holds {path}") from None
        self._handle.seek(0)
        self._handle.truncate()
        self._handle.write(f"{os.getpid()}\n")
        self._handle.flush()

    def close(self) -> None:
        self._handle.close()


# ------------------------------------------------------- outcome mapping


def category_of(unit: dict[str, Any]) -> str:
    """The first finding id of a refused unit, in the queue's grammar."""

    for raw in unit.get("finding_categories") or []:
        text = _CATEGORY_CLEAN.sub("-", str(raw).lower()).strip("-./:")[:120]
        if text and re.fullmatch(r"[a-z0-9][a-z0-9_.:/-]{0,119}", text):
            return text
    return "refused-without-finding-id"


def queue_operation(
    unit: dict[str, Any] | None, lease: dict[str, Any], owner: dict[str, str]
) -> dict[str, Any]:
    """The queue operation for one claimed unit after its batch.

    ``unit`` is the result of :func:`final_unit`: ``None`` when the runner
    never started the unit, or when every attempt was refused by a rate,
    usage or auth limit before the model call. Only those are released.
    Every other result is reported, so the unit is not attempted again.
    """

    base = {"citation": lease["citation"], "lease_id": lease["lease_id"], **owner}
    result = (unit or {}).get("result")
    if result is None or result in NOT_AN_ATTEMPT:
        return {"op": "release", **base}
    if result == CLEAN:
        review = unit.get("generalist_review")
        return {
            "op": "report",
            "state": model.CANDIDATE,
            "note": f"local clean candidate; generalist review {review}; "
            "not published yet",
            **base,
        }
    if result == REFUSED:
        return {
            "op": "report",
            "state": model.REFUSED,
            "category": category_of(unit),
            **base,
        }
    if result == DEFERRED:
        return {
            "op": "report",
            "state": model.REFUSED,
            "category": "deferred_module",
            **base,
        }
    if result == CITED:
        return {
            "op": "report",
            "state": model.BLOCKED,
            "category": "already_cited_on_main",
            "unblock": "a module on RuleSpec main cites this unit; the next "
            "build removes it",
            **base,
        }
    return {
        "op": "report",
        "state": model.BLOCKED,
        "category": _CATEGORY_CLEAN.sub("-", str(result).lower())[:60] or "unknown",
        "unblock": f"attempted once ({result}); a person requeues it",
        **base,
    }


def final_unit(
    unit: dict[str, Any] | None,
    attempts: list[dict[str, Any]],
    *,
    started: bool = True,
) -> dict[str, Any] | None:
    """The unit as :func:`queue_operation` reads it (fail closed).

    - Not started (no attempt folder): ``None``, not an attempt.
    - A final result that can have reached the model: the unit as it is.
    - Otherwise (``pending``, rate limited, interrupted, infrastructure
      error): ``None`` only when every attempt record is a rate, usage or
      auth limit; else the last other outcome is the result. A started unit
      with no record at all (the kit or the runner died) is ``unrecorded``.
    """

    result = (unit or {}).get("result")
    if result == CITED:
        return unit  # skipped by the runner with no attempt folder; blocked
    if not started:
        return None
    if result not in (None, "pending", "rate_limited", "interrupted", "infra_error"):
        return unit
    rows = [row for row in attempts if row.get("attempt", 0) > 0]
    if not rows:
        return {**(unit or {}), "result": "unrecorded"}
    reached = [r.get("outcome") for r in rows if r.get("outcome") not in NOT_AN_ATTEMPT]
    if not reached:
        return None
    return {**(unit or {}), "result": reached[-1]}


def stop_reasons(summary: dict[str, Any], claimed: int) -> tuple[list[str], bool]:
    """The live guard's rules. Returns (reasons, hard): hard stops the run."""

    units = summary.get("units") or []
    n = len(units) or 1
    reasons: list[str] = []
    hard = False
    pauses = (summary.get("parallel") or {}).get("pauses") or []
    state = json.dumps(summary.get("run_state")).lower()
    bad = [p for p in pauses if p.get("kind") != "capacity"]
    if bad or re.search(r"usage limit|rate limit|\bauth\b|unauthori", state):
        hard = True
        reasons.append("usage, rate or auth limit: wait for the limit to reset")
    slow = sum(1 for u in units if u.get("result") in SLOW)
    if slow / n > 0.25:
        hard = True
        reasons.append(f"{slow} of {len(units)} units ended as timeout or unknown")
    checks: Counter[str] = Counter()
    for unit in units:
        if unit.get("result") == REFUSED:
            for check in set(unit.get("finding_categories") or []):
                checks[check] += 1
    if checks and claimed >= 4:
        top, count = checks.most_common(1)[0]
        if count / n > 0.70:
            hard = True
            reasons.append(
                f"{count} of {len(units)} units refused by the same check {top}: "
                "more runs will not help; report it (docs/contributor-encode-queue.md)"
            )
    return reasons, hard


# --------------------------------------------------------------- runner


def runner_config(
    cfg: KitConfig, *, run_name: str, output_root: Path, worklist: Path
) -> str:
    """The TOML of one batch for the local runner. One attempt, no retries."""

    def q(value: Any) -> str:
        return json.dumps(str(value))

    lines = [
        "# Written by axiom-encode contributor run. One attempt per unit.",
        f"run_name = {q(run_name)}",
        f"output_root = {q(output_root)}",
        f"lock_file = {q(output_root / 'runner.lock')}",
        f"worklist = {q(worklist)}",
        f"runtime_prefix = {q(cfg.runtime_prefix)}",
        f"corpus_path = {q(cfg.corpus_path)}",
        f"corpus_ref = {q(cfg.corpus_ref)}",
        f"engine_path = {q(cfg.engine_path)}",
        f"engine_ref = {q(cfg.engine_ref)}",
        f"policy_repo_path = {q(cfg.rulespec_path)}",
        f"model = {q(cfg.model_name)}",
        "max_attempts = 1",
        "max_infra_retries_per_unit = 0",
        f"timeout_min = {float(cfg.timeout_min)}",
        "feedback_retry = false",
        "review_retry = false",
        "include_cited = false",
        "",
        "[selection]",
        'filters = { run_set = "full" }',
        'status_column = "status"',
        'require_status = "untried"',
        "",
        "[auth]",
        f"codex_auth_file = {q(cfg.codex_auth_file)}",
        f"codex_bin = {q(cfg.codex_bin)}",
        f"login_status_check = {'true' if cfg.login_status_check else 'false'}",
        "",
    ]
    if cfg.runner_test_config:
        index = lines.index("[selection]")
        lines[index:index] = [cfg.runner_test_config, ""]
    return "\n".join(lines)


WORKLIST_COLUMNS = ("citation_path", "target_path", "status", "run_set", "package")


def write_worklist(path: Path, leases: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=WORKLIST_COLUMNS)
        writer.writeheader()
        for lease in leases:
            writer.writerow(
                {
                    "citation_path": lease["citation"],
                    "target_path": lease["target_path"],
                    "status": "untried",
                    "run_set": "full",
                    "package": lease["package"],
                }
            )


def slugify(citation: str) -> str:
    """The runner's unit folder name (runner.py ``slugify``)."""

    return re.sub(r"[^a-z0-9._-]+", "-", citation.lower()).strip("-")


def started_units(output_root: Path, citations: list[str]) -> set[str]:
    """Citations whose first attempt folder exists: the runner started them."""

    found = set()
    for citation in citations:
        slug = slugify(citation)
        # The parallel runner writes workers/w<i>/units/<slug>/attempt-<n>.
        if any(output_root.glob(f"workers/w*/units/{slug}/attempt-*")) or any(
            output_root.glob(f"units/{slug}/attempt-*")
        ):
            found.add(citation)
    return found


@dataclass
class RunnerCall:
    argv: list[str]
    env: dict[str, str]
    output_root: Path
    dry_run: bool


INTERRUPTED_EXIT = 130


def run_runner(call: RunnerCall, on_wait: Callable[[], None], every: float) -> int:
    """Start the runner and call ``on_wait`` every ``every`` seconds.

    SIGINT and SIGTERM go on to the runner's process group; the answer is
    then :data:`INTERRUPTED_EXIT`. When the kit leaves for any reason, a
    runner that still runs is stopped, so no unit starts unseen.
    """

    log = call.output_root.parent / f"{call.output_root.name}.stdout.log"
    with log.open("a") as out:
        process = subprocess.Popen(
            call.argv,
            env=call.env,
            stdout=out,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )

        interrupted = []

        def forward(signum: int, _frame: Any) -> None:
            interrupted.append(signum)
            try:
                os.killpg(process.pid, signum)
            except ProcessLookupError:
                pass

        previous = {
            s: signal.signal(s, forward) for s in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            while True:
                try:
                    code = process.wait(timeout=every)
                    return INTERRUPTED_EXIT if interrupted else code
                except subprocess.TimeoutExpired:
                    on_wait()
        finally:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                    process.wait(timeout=60)
                except ProcessLookupError:
                    pass
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
            for s, handler in previous.items():
                signal.signal(s, handler)


# ------------------------------------------------------------------ run


@dataclass
class BatchResult:
    name: str
    claimed: list[dict[str, Any]]
    operations: list[dict[str, Any]]
    answers: list[dict[str, Any]]
    outcomes: Counter[str]
    stop: list[str]
    hard_stop: bool
    runner_exit: int | None


class Kit:
    def __init__(
        self,
        cfg: KitConfig,
        queue: EncodeQueue,
        *,
        runner: Callable[[RunnerCall, Callable[[], None], float], int] = run_runner,
        environ: dict[str, str] | None = None,
        stamp: str | None = None,
        out: Callable[[str], None] = print,
    ):
        self.cfg = cfg
        self.queue = queue
        self.runner = runner
        self.environ = dict(os.environ if environ is None else environ)
        self.stamp = stamp or dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        self.out = out
        self.owner = {"machine": cfg.machine, "person": cfg.person}
        self.run_root = cfg.results_root / f"run-{self.stamp}"

    # -- queue
    def packages(self) -> list[str]:
        status = self.queue.status()
        assigned = [
            p["id"]
            for p in status["packages"]
            if p.get("assigned_to") == self.cfg.person
        ]
        chosen = self.cfg.packages or assigned
        foreign = [
            p["id"]
            for p in status["packages"]
            if p["id"] in chosen and p.get("assigned_to") not in (self.cfg.person,)
        ]
        if foreign:
            raise KitError(
                f"packages {foreign} are not assigned to {self.cfg.person}; ask "
                "the queue owner to assign them (queue policy --assigned-to)"
            )
        if not chosen:
            raise KitError(f"no package of the queue is assigned to {self.cfg.person}")
        loose = [
            p["id"]
            for p in status["packages"]
            if p["id"] in chosen and not p.get("one_attempt")
        ]
        if loose:
            raise KitError(
                f"packages {loose} do not have the one-attempt policy; ask the "
                "queue owner to set it (queue policy --one-attempt)"
            )
        return chosen

    def claim(self, batch: int, packages: list[str]) -> list[dict[str, Any]]:
        from axiom_encode import __version__

        claimed: list[dict[str, Any]] = []
        for index, package in enumerate(packages):
            want = self.cfg.batch_size - len(claimed)
            if want <= 0:
                break
            request = f"{self.cfg.machine}-{self.stamp}-b{batch:03d}-{index:02d}"
            claimed += self.queue.claim(
                **self.owner,
                encoder_version=__version__,
                count=want,
                package=package,
                lease_seconds=self.cfg.lease_seconds,
                request_id=request,
            )
        return claimed

    def heartbeat(
        self, leases: list[dict[str, Any]], started: set[str], flipped: set[str]
    ) -> set[str]:
        """Extend the leases; mark started units ``encoding``. Lost leases."""

        ops = []
        new = {c for c in started if c not in flipped}
        if new:
            ops.append(
                {
                    "op": "heartbeat",
                    "encoding": True,
                    "leases": {
                        x["citation"]: x["lease_id"]
                        for x in leases
                        if x["citation"] in new
                    },
                    **self.owner,
                }
            )
        rest = {
            x["citation"]: x["lease_id"] for x in leases if x["citation"] not in new
        }
        if rest:
            ops.append({"op": "heartbeat", "leases": rest, **self.owner})
        lost: set[str] = set()
        for answer in self.queue.apply(ops):
            if not answer.get("ok"):
                continue
            for citation, item in (answer.get("leases") or {}).items():
                if not item.get("ok") or item.get("superseded"):
                    lost.add(citation)
        flipped.update(new)
        return lost

    # -- one batch
    def batch(self, number: int, packages: list[str], dry_run: bool) -> BatchResult:
        name = f"b{number:03d}"
        leases = self.claim(number, packages)
        if not leases:
            return BatchResult(name, [], [], [], Counter(), [], False, None)
        plain = [x for x in leases if RUNNER_CITATION_RX.fullmatch(x["citation"])]
        odd = [x for x in leases if x not in plain]
        if odd:
            # Not an attempt, and never claimable again by this runner.
            self.queue.apply(
                [
                    {
                        "op": "report",
                        "state": model.BLOCKED,
                        "category": "runner-citation-not-plain",
                        "unblock": "the local runner accepts only plain citation "
                        "paths; encode it another way",
                        "citation": x["citation"],
                        "lease_id": x["lease_id"],
                        **self.owner,
                    }
                    for x in odd
                ]
            )
            if not plain:
                return self.batch(number, packages, dry_run)
            leases = plain
        root = self.run_root / name
        root.parent.mkdir(parents=True, exist_ok=True)
        worklist = self.run_root / f"{name}-worklist.csv"
        write_worklist(worklist, leases)
        config = self.run_root / f"{name}-runner.toml"
        run_name = f"{self.cfg.machine}-{self.stamp}-{name}"
        config.write_text(
            runner_config(
                self.cfg, run_name=run_name, output_root=root, worklist=worklist
            )
        )
        argv = [
            sys.executable,
            "-I",
            str(RUNNER_DIR / "runner_parallel.py"),
            "--config",
            str(config),
            "--output-root",
            str(root),
            "--run-name",
            run_name,
            "--workers",
            str(self.cfg.workers),
            "--only",
            ",".join(x["citation"] for x in leases),
            "--allow-battery",
        ]
        argv += self.cfg.runner_test_args
        if dry_run:
            argv.append("--dry-run")
        citations = [x["citation"] for x in leases]
        flipped: set[str] = set()
        lost: set[str] = set()

        def on_wait() -> None:
            if dry_run:
                return
            started = started_units(root, citations)
            try:
                lost.update(self.heartbeat(leases, started, flipped))
            except (QueueError, GitHubApiError, GitHubUnknownResult) as error:
                self.out(f"kit: heartbeat not sent ({error}); the next one retries")

        call = RunnerCall(argv, child_environment(self.environ), root, dry_run)
        if not dry_run:
            # Fail closed: every unit is "encoding" before the runner can
            # start it. If the kit dies, the leases expire as attempts; the
            # units that never started are released below when it does not.
            lost.update(self.heartbeat(leases, set(citations), flipped))
            if lost:
                # A lease lost before the start: never give that unit to the runner.
                keep = [x for x in leases if x["citation"] not in lost]
                at = argv.index("--only") + 1
                argv[at] = ",".join(x["citation"] for x in keep)
                if not keep:
                    return BatchResult(
                        name,
                        leases,
                        [],
                        [],
                        Counter(lease_lost=len(lost)),
                        [],
                        False,
                        None,
                    )
        self.out(f"kit: {name}: {len(leases)} units claimed; runner starts")
        try:
            code: int | None = self.runner(call, on_wait, self.cfg.heartbeat_seconds)
        except KeyboardInterrupt:
            code = None
        if code == INTERRUPTED_EXIT:
            code = None
        on_wait()
        started = started_units(root, citations)
        summary = _read_json(root / "summary.json") or {}
        by_citation = {u.get("citation"): u for u in summary.get("units") or []}
        attempts: dict[str, list[dict[str, Any]]] = {}
        for row in _read_jsonl(root / "results.jsonl"):
            attempts.setdefault(row.get("citation"), []).append(row)
        ops = []
        outcomes: Counter[str] = Counter()
        for lease in leases:
            unit = (
                None
                if dry_run
                else final_unit(
                    by_citation.get(lease["citation"]),
                    attempts.get(lease["citation"], []),
                    started=lease["citation"] in started,
                )
            )
            if lease["citation"] in lost:
                outcomes["lease_lost"] += 1
                continue  # "Stop this unit": the result is not reported
            op = queue_operation(unit, lease, self.owner)
            outcomes[(unit or {}).get("result") or "not_started"] += 1
            ops.append(op)
        answers = self.queue.apply(ops) if ops else []
        stop, hard = ([], False) if dry_run else stop_reasons(summary, len(leases))
        if code not in (0, None) and not dry_run and not by_citation:
            hard = True
            stop.append(
                f"the runner refused to start (exit {code}); see {root}.stdout.log"
            )
        if dry_run and code != 0:
            hard = True
            stop.append(
                f"the runner dry run failed (exit {code}); see {root}.stdout.log"
            )
        if code is None:
            hard = True
            stop.append("interrupted")
        return BatchResult(name, leases, ops, answers, outcomes, stop, hard, code)

    def run(self, *, dry_run: bool = False, max_batches: int | None = None) -> dict:
        packages = self.packages()
        self.run_root.mkdir(parents=True, exist_ok=True)
        limit = self.cfg.max_batches if max_batches is None else max_batches
        batches: list[BatchResult] = []
        number = 0
        while not limit or number < limit:
            number += 1
            try:
                result = self.batch(number, packages, dry_run)
            except KeyboardInterrupt:
                self.out(
                    "kit: interrupted between steps; held leases expire (a started "
                    "unit counts as attempted)"
                )
                break
            if not result.claimed:
                self.out("kit: nothing left to claim in your packages")
                break
            batches.append(result)
            self.out(
                f"kit: {result.name}: "
                + ", ".join(f"{k} {v}" for k, v in sorted(result.outcomes.items()))
            )
            if result.hard_stop or dry_run:
                break
        record = {
            "schema": RUN_SCHEMA,
            "stamp": self.stamp,
            "machine": self.cfg.machine,
            "person": self.cfg.person,
            "dry_run": dry_run,
            "packages": packages,
            "batches": [
                {
                    "name": b.name,
                    "claimed": [
                        {k: x[k] for k in ("citation", "package", "lease_id")}
                        for x in b.claimed
                    ],
                    "outcomes": dict(b.outcomes),
                    "operations": b.operations,
                    "answers": b.answers,
                    "stop": b.stop,
                    "runner_exit": b.runner_exit,
                }
                for b in batches
            ],
        }
        (self.run_root / "kit-run.json").write_text(json.dumps(record, indent=1) + "\n")
        total: Counter[str] = Counter()
        for b in batches:
            total.update(b.outcomes)
        stop = batches[-1].stop if batches else []
        lines = [
            f"kit: run {self.stamp} ({'dry run' if dry_run else 'encode'}): "
            f"{sum(len(b.claimed) for b in batches)} units in {len(batches)} batches",
            "kit: outcomes: "
            + (", ".join(f"{k} {v}" for k, v in sorted(total.items())) or "none"),
            f"kit: stopped: {'; '.join(stop)}" if stop else "kit: no stop rule fired",
            f"kit: results: {self.run_root}",
        ]
        for line in lines:
            self.out(line)
        return record


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = []
    try:
        lines = path.read_text().splitlines()
    except OSError:
        return rows
    for line in lines:
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


# -------------------------------------------------------------- bundle


_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9 _.:/()\-–]{0,199}")


def results_bundle(run_root: Path, cfg: KitConfig) -> dict[str, Any]:
    """Typed outcomes of a run for the queue owner. No source or module text.

    Each unit carries its citation, result, finding ids, failed check ids and
    the generalist verdict and score. Free text (reviewer prose, validator
    messages, source excerpts) is never copied. Every string must match a
    plain identifier grammar, or it is left out and counted.
    """

    record = _read_json(run_root / "kit-run.json") or {}
    units: list[dict[str, Any]] = []
    dropped = 0

    def plain(values: Any) -> list[str]:
        nonlocal dropped
        kept = []
        for value in values or []:
            if isinstance(value, str) and _ID.fullmatch(value):
                kept.append(value)
            else:
                dropped += 1
        return kept

    pins: dict[str, Any] = {}
    for batch in record.get("batches") or []:
        summary = _read_json(run_root / batch["name"] / "summary.json") or {}
        pins = (summary.get("config") or {}).get("pins") or pins
        for unit in summary.get("units") or []:
            citation = unit.get("citation")
            if not isinstance(citation, str) or not _ID.fullmatch(citation):
                dropped += 1
                continue
            units.append(
                {
                    "citation": citation,
                    "batch": batch["name"],
                    "result": str(unit.get("result")),
                    "finding_categories": plain(unit.get("finding_categories")),
                    "failed_checks": plain(unit.get("failed_checks")),
                    "generalist_review": unit.get("generalist_review")
                    if unit.get("generalist_review") in ("yes", "no", None)
                    else "other",
                    "generalist_score": unit.get("generalist_score")
                    if isinstance(unit.get("generalist_score"), (int, float))
                    else None,
                    "wall_s": unit.get("wall_s")
                    if isinstance(unit.get("wall_s"), (int, float))
                    else None,
                }
            )
    return {
        "schema": BUNDLE_SCHEMA,
        "run": record.get("stamp"),
        "machine": cfg.machine,
        "person": cfg.person,
        "runtime": cfg.runtime_prefix.name,
        "corpus_ref": cfg.corpus_ref,
        "engine_ref": cfg.engine_ref,
        "units": units,
        "strings_left_out": dropped,
        "pins": {
            k: v for k, v in pins.items() if isinstance(v, str) and _ID.fullmatch(v)
        },
    }


# -------------------------------------------------------------- publish


@dataclass
class Candidate:
    citation: str
    module: Path
    test: Path
    target_path: str
    lease_package: str | None = None


def reviewed_candidates(run_root: Path) -> list[Candidate]:
    """Clean candidates of a run whose generalist review said yes."""

    found = []
    record = _read_json(run_root / "kit-run.json") or {}
    for batch in record.get("batches") or []:
        summary = _read_json(run_root / batch["name"] / "summary.json") or {}
        for unit in summary.get("units") or []:
            if unit.get("result") != CLEAN or unit.get("generalist_review") != "yes":
                continue
            path = unit.get("candidate_path")
            if not path:
                continue
            module = Path(path)
            test = module.with_name(module.name[: -len(".yaml")] + ".test.yaml")
            found.append(
                Candidate(
                    citation=unit["citation"],
                    module=module,
                    test=test,
                    target_path=model.target_path(unit["citation"]),
                )
            )
    return found


def branch_name(person: str, citation: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", citation.lower()).strip("-")[:80]
    return f"contrib/{person.lower()}/{slug}"


def prepare_candidate_branch(
    rulespec: Path, candidate: Candidate, person: str, *, git: str = "git"
) -> dict[str, Any]:
    """A branch with exactly the module and its test, on ``origin/main``.

    The branch is made in a new worktree beside the checkout, from the
    ``origin/main`` that a fetch just read, so the candidate is on the newest
    main. The commit holds the two files and nothing else; their bytes are
    the encoder's, unchanged.
    """

    if not candidate.module.is_file() or not candidate.test.is_file():
        raise KitError(f"{candidate.citation}: candidate module or test is missing")

    def run(*argv: str, cwd: Path = rulespec) -> str:
        result = subprocess.run([git, *argv], cwd=cwd, capture_output=True, text=True)
        if result.returncode != 0:
            raise KitError(f"git {' '.join(argv[:3])}: {result.stderr.strip()[:300]}")
        return result.stdout.strip()

    run("fetch", "--quiet", "origin", "main")
    base = run("rev-parse", "origin/main")
    branch = branch_name(person, candidate.citation)
    worktree = rulespec.parent / f"{rulespec.name}-{branch.replace('/', '-')}"
    if worktree.exists():
        raise KitError(f"{worktree} exists; remove it or publish from it")
    run("worktree", "add", "--quiet", "-b", branch, str(worktree), base)
    try:
        return _fill_branch(candidate, worktree, branch, base, run)
    except BaseException:
        # Leave nothing behind, so the next publish can try again.
        subprocess.run(
            [git, "worktree", "remove", "--force", str(worktree)],
            cwd=rulespec,
            capture_output=True,
        )
        subprocess.run([git, "branch", "-D", branch], cwd=rulespec, capture_output=True)
        raise


def _fill_branch(
    candidate: Candidate,
    worktree: Path,
    branch: str,
    base: str,
    run: Callable[..., str],
) -> dict[str, Any]:
    target = worktree / candidate.target_path
    test_target = target.with_name(target.name[: -len(".yaml")] + ".test.yaml")
    for path in (target, test_target):
        if path.exists():
            raise KitError(f"{path.relative_to(worktree)} is already on main")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(candidate.module, target)
    shutil.copyfile(candidate.test, test_target)
    run("add", "--", str(target), str(test_target), cwd=worktree)
    changed = run("diff", "--cached", "--name-only", cwd=worktree).splitlines()
    expected = sorted([candidate.target_path, str(test_target.relative_to(worktree))])
    if sorted(changed) != expected:
        raise KitError(f"{candidate.citation}: the commit would change {changed}")
    run(
        "commit",
        "--quiet",
        "-m",
        f"Add encoder candidate for {candidate.citation}",
        cwd=worktree,
    )
    return {
        "citation": candidate.citation,
        "branch": branch,
        "worktree": str(worktree),
        "base": base,
        "head": run("rev-parse", "HEAD", cwd=worktree),
        "files": expected,
        "module_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "test_sha256": hashlib.sha256(test_target.read_bytes()).hexdigest(),
    }


def review_record_commands(
    cfg: KitConfig, prepared: dict[str, Any], records: Path, run_id: str
) -> list[list[str]]:
    """The review-record commands for one prepared branch (see ``publish``)."""

    record = records / f"{slugify(prepared['citation'])}.json"
    keys = []
    for flag in (
        "corpus-release-public-key",
        "apply-public-key",
        "eval-public-key",
    ):
        value = cfg.trust_keys.get(flag.replace("-", "_"))
        if value:
            keys += [f"--{flag}", value]
    return [
        [
            "axiom-encode",
            "review-record",
            "create",
            "--repo",
            prepared["worktree"],
            "--citation",
            prepared["citation"],
            "--corpus-path",
            str(cfg.corpus_path),
            "--out",
            str(record),
            "--run-id",
            run_id,
            "--attempt",
            "1",
            *keys,
        ],
        ["axiom-encode", "review-record", "render", "--record-file", str(record)],
    ]


def pr_body(prepared: dict[str, Any], rendered_records: str, run_stamp: str) -> str:
    return "\n".join(
        [
            "## Scope",
            "",
            f"Encoder candidate for `{prepared['citation']}`: the module and its "
            "companion test, unedited encoder output, on the newest RuleSpec main.",
            "",
            "## Local run",
            "",
            f"- Contributor encode kit run `{run_stamp}`; one attempt; clean "
            "candidate; generalist review passed.",
            f"- Module SHA-256 `{prepared['module_sha256']}`; test SHA-256 "
            f"`{prepared['test_sha256']}`.",
            "- Do not push to this branch after the review: the record binds "
            "these bytes.",
            "",
            "This candidate awaits protected signing through the reviewed-"
            "candidate promotion workflow.",
            "",
            rendered_records.strip(),
            "",
        ]
    )


# ------------------------------------------------------------------ CLI


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="axiom-encode contributor",
        description="Run the central encode queue on a contributor machine.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=os.environ.get(ENV_CONFIG),
        help=f"Kit configuration (TOML; or ${ENV_CONFIG}).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("preflight", help="Check the machine; claim nothing.")
    run = commands.add_parser("run", help="Claim, encode and report batches.")
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--max-batches", type=int)
    bundle = commands.add_parser("bundle", help="Write the typed outcomes of a run.")
    bundle.add_argument("--run", required=True, type=Path)
    bundle.add_argument("--out", required=True, type=Path)
    publish = commands.add_parser(
        "publish", help="Make candidate branches of reviewed clean candidates."
    )
    publish.add_argument("--run", required=True, type=Path)
    publish.add_argument("--citation", action="append")
    publish.add_argument(
        "--push",
        action="store_true",
        help="Also push each branch and open a draft pull request with `gh`.",
    )
    return parser


def run_contributor(argv: list[str]) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.config is None:
            raise KitError(f"give --config or set ${ENV_CONFIG}")
        cfg = load_config(args.config)
        if args.command == "bundle":
            data = results_bundle(args.run, cfg)
            args.out.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
            print(f"kit: {len(data['units'])} units written to {args.out}")
            return 0
        if args.command == "publish":
            return _publish(cfg, args)
        problems, report = preflight(cfg, Probe.live(cfg))
        print(json.dumps(report, indent=1, sort_keys=True))
        if problems:
            for problem in problems:
                print(f"kit: refused: {problem}", file=sys.stderr)
            return 1
        if args.command == "preflight":
            print("kit: preflight passed")
            return 0
        lock = RunLock(cfg.lock_path)
        try:
            Kit(cfg, EncodeQueue(open_store(cfg))).run(
                dry_run=args.dry_run, max_batches=args.max_batches
            )
        finally:
            lock.close()
        return 0
    except (KitError, QueueError, GitHubApiError, GitHubUnknownResult) as error:
        print(f"kit: refused: {error}", file=sys.stderr)
        return 1


def _publish(cfg: KitConfig, args: argparse.Namespace) -> int:
    candidates = [
        c
        for c in reviewed_candidates(args.run)
        if not args.citation or c.citation in args.citation
    ]
    if not candidates:
        print("kit: no clean candidate with a passed generalist review in this run")
        return 0
    records = args.run / "review-records"
    records.mkdir(exist_ok=True)
    env = child_environment(os.environ)
    stamp = args.run.name.removeprefix("run-")
    failed = 0
    for candidate in candidates:
        try:
            _publish_one(cfg, args, candidate, records, env, stamp)
        except (KitError, subprocess.CalledProcessError, OSError) as error:
            failed += 1
            print(f"kit: {candidate.citation}: not published: {error}", file=sys.stderr)
    return 1 if failed else 0


def _publish_one(
    cfg: KitConfig,
    args: argparse.Namespace,
    candidate: Candidate,
    records: Path,
    env: dict[str, str],
    stamp: str,
) -> None:
    prepared = prepare_candidate_branch(cfg.rulespec_path, candidate, cfg.person)
    create, render = review_record_commands(
        cfg, prepared, records, f"local:{cfg.machine}-{stamp}"
    )
    if subprocess.run(create, env=env).returncode != 0:
        raise KitError(
            "the review record did not pass; the branch stays local and unpushed"
        )
    rendered = subprocess.run(
        render, env=env, capture_output=True, text=True, check=True
    ).stdout
    body = args.run / f"pr-body-{slugify(candidate.citation)}.md"
    body.write_text(pr_body(prepared, rendered, stamp))
    push = [
        "git",
        "-C",
        prepared["worktree"],
        "push",
        "-u",
        "origin",
        prepared["branch"],
    ]
    create_pr = [
        "gh",
        "pr",
        "create",
        "--draft",
        "--repo",
        "TheAxiomFoundation/rulespec-us",
        "--base",
        "main",
        "--head",
        prepared["branch"],
        "--title",
        f"Encode {candidate.citation}",
        "--body-file",
        str(body),
    ]
    if args.push:
        subprocess.run(push, check=True)
        subprocess.run(create_pr, check=True)
    else:
        print(f"kit: {candidate.citation}: branch {prepared['branch']} is ready")
        print("  " + " ".join(push))
        print("  " + " ".join(create_pr))
