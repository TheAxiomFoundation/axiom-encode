"""``axiom-encode contributor``: run the central encode queue on a second machine.

The contributor encode kit is the first worker of the central queue
(:mod:`axiom_encode.encode_queue`). A person starts it with one command on a
machine with the installed runtime and a subscription login:

    axiom-encode contributor run --config ~/.config/axiom-encode/contributor.toml

Per batch it

1. checks the preconditions (:func:`preflight`): the installed runtime is
   from ``CONTRIBUTOR_RUNTIME_FLOOR`` up to the signing version, its
   attestation names a build commit on origin/main's first-parent line that
   declares the runtime's version and contains
   ``CONTRIBUTOR_RUNTIME_FLOOR_COMMIT``, and this
   checkout is the signing version and contains the merge of that version's
   bump on origin/main (not only the bump's own commit); no API key, provider, R2 or Supabase variable is
   set; the pinned corpus release can be opened (its provisions files are
   placed in the corpus checkout, as an encode does); the Codex subscription
   login file exists (it is never read); no other
   encode, runner or signing supervisor runs; enough disk; the lid is open
   and the battery is not low;
2. claims units from the packages assigned to the person (a lease, an atomic
   claim; another machine never gets the same unit; a unit on the queue's
   hold list or attempted on machine 1 is never claimed), screens them, and
   reads the hold list and the attempt list of machine 1 again right before
   the encode: a unit held since its claim is reported ``blocked`` (category
   ``queue-hold``, not an attempt) and never starts; a unit that machine 1
   attempted since its claim is released (not an attempt) and never starts;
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
skips a candidate on the hold list and
turns reviewed clean candidates into candidate pull request branches (module
and test only, on the newest RuleSpec main) with the review record that the
promotion lane reads. ``bundle`` writes the typed outcomes of a run, with no
source text, for the analysis of the queue owner.

Nothing here uses or asks for an API key, signs, dispatches a workflow or
merges.
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shlex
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
from axiom_encode.runtime_attestation import (
    RUNTIME_ATTESTATION_FILENAME,
    read_bounded_attestation_json,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
RULESPEC_REPO = "TheAxiomFoundation/rulespec-us"
# `review-record create` reads a RuleSpec checkout only from a folder with
# exactly this name.
RULESPEC_CHECKOUT_NAME = RULESPEC_REPO.split("/", 1)[1]
RUNNER_DIR = REPO_ROOT / "scripts" / "local_encode_runner"
ENV_CONFIG = "AXIOM_ENCODE_CONTRIBUTOR_CONFIG"
RUN_SCHEMA = "axiom-encode/contributor-run/v1"
BUNDLE_SCHEMA = "axiom-encode/contributor-results-bundle/v1"
# Below this the runtime lacks fixes the first worklists need (PR 2486,
# numeric-only values).
MINIMUM_RUNTIME_VERSION = "0.2.2429"
# After each version bump, the Contributor runtime floor workflow
# (scripts/contributor_runtime_floor.py) reports when the floor below is behind
# and the installable version to raise it to, with the merge commit that
# CONTRIBUTOR_RUNTIME_FLOOR_COMMIT must name.
# The oldest runtime a contributor run may use. Preflight accepts a runtime R
# with CONTRIBUTOR_RUNTIME_FLOOR <= R <= the signing version (main's latest
# bump), so a version bump on main does not force a new install. Landing does
# not depend on R: the signing run validates and signs the candidate files with
# main's encoder. The floor never moves with a version bump. Raise it only
# when a merged change makes the output of an older runtime invalid or unsafe:
# a validator or gate false-positive fix (a refusal under one_attempt blocks
# the unit), a tightened gate that signing applies, a prompt fix, a change to
# the runner's encode command or to the runtime output it reads, or a security
# fix. The version is assigned after merge, so raise it in a follow-up pull
# request, to the version of the bump that carries the change.
CONTRIBUTOR_RUNTIME_FLOOR = "0.2.2584"
# The commit that a runtime at the floor must be built from: the merge of the
# floor's version bump on main's first-parent line (the provisioner's
# counted-from commit). The bump's own commit declares the same version but
# lacks the pull requests that landed between its base and its merge, so the
# version alone does not identify a good runtime. Preflight reads the
# runtime's attestation and refuses a build commit that is not on origin/main's
# first-parent line, that does not declare the runtime's version, or that does
# not contain this one. Raise it together with the floor, to the merge that
# scripts/contributor_runtime_floor.py names.
CONTRIBUTOR_RUNTIME_FLOOR_COMMIT = "bfb0e0011e3468df9badd665c924949d8c43632e"
# Where the provisioner (scripts/provision_verification_supervisor.py) writes
# the runtime's identity: ``axiom_encode.version`` and ``axiom_encode.commit``.
RUNTIME_ATTESTATION = Path("python") / RUNTIME_ATTESTATION_FILENAME
MAIN_REF = "refs/remotes/origin/main"
COMMIT_RX = re.compile(r"[0-9a-f]{40}")
RUNTIME_FIX = (
    "install the runtime from the merge commit of main's version bump "
    "(`COMMIT` in docs/contributor-encode-queue.md)"
)
RUNTIME_RX = re.compile(r"axiom-verification-(\d+\.\d+\.\d+)")
VERSION_RX = re.compile(r"\d+(?:\.\d+)+")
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
    "/axiom-encode encode ",
)
CHILD_PATH = "/usr/bin:/bin:/usr/sbin:/sbin"

# Results of the runner (runner.py constants).
CLEAN = "clean_candidate"
REFUSED = "refused"
DEFERRED = "deferred_module"
NON_COMPUTATIONAL = "non_computational"
CITED = "already_cited_on_main"
CONTEXT_INCOMPLETE = "context_incomplete"
# A limit is "rate_limited" in the runner also when it came after model turns
# (its regex reads the errors of the last iteration). So a limit is not an
# attempt only when the encoder never started a run: no run id and no tokens
# (:func:`true_non_start`). Every other limit is "limit mid-attempt".
NOT_AN_ATTEMPT = ("rate_limited",)
# A limit after the start: before any gate verdict (no finding ids, no
# compile or CI result, no review), or after one. Both block the unit; only
# the first may be requeued without an override (queue report --state ready).
LIMIT_BEFORE_VERDICT = "limit-before-verdict"
LIMIT_AFTER_VERDICT = "limit-after-verdict"


def has_verdict(row: dict[str, Any]) -> bool:
    """A gate verdict in an attempt record: findings, compile, CI or review."""

    return bool(
        row.get("finding_categories")
        or row.get("failed_checks")
        or row.get("compile") not in (None, "", {}, [])
        or row.get("ci") not in (None, "", {}, [])
        or row.get("generalist_review") not in (None, "")
    )


def true_non_start(row: dict[str, Any]) -> bool:
    """An attempt record that cannot have reached the model."""

    return (
        row.get("outcome") == "rate_limited"
        and not row.get("run_id")
        and not row.get("iterations")
        and not row.get("input_tokens")
        and not row.get("output_tokens")
    )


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
    # Its own state branch: encoding-queue-state has another (disabled) writer.
    branch: str = "central-queue-state"
    prefix: str = "central-queue"
    packages: list[str] = field(default_factory=list)
    workers: int = 2
    batch_size: int = 0  # 0: one unit per worker, so a crash burns little
    max_batches: int = 0
    lease_seconds: int = 30 * 60
    heartbeat_seconds: int = 240
    model_name: str = "gpt-6.1-sol"
    # Room for two encoder calls that stop after 900 silent seconds, and the checks.
    timeout_min: float = 45.0
    min_free_gb: float = 20.0
    min_battery: int = 30
    codex_auth_file: Path = Path("~/.codex/auth.json")
    codex_bin: str = ""
    login_status_check: bool = True
    allow_env_names: bool = False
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
        "allow_env_names",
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
    if cfg.batch_size == 0:
        cfg.batch_size = cfg.workers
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


def runtime_version(cfg: KitConfig) -> str:
    """The version of the configured runtime, from its folder name."""

    match = RUNTIME_RX.fullmatch(cfg.runtime_prefix.name)
    if match is None:
        raise KitError(
            f"runtime_prefix {cfg.runtime_prefix} is not an "
            "/opt/axiom-verification-<version> folder"
        )
    return match.group(1)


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
    # The current signing version: src/axiom_encode/__init__.py of the
    # fetched origin/main of this checkout. Version bumps are the only
    # commits that change it, so it is the version of main's latest bump.
    signing_version: str | None = None
    # The RuleSpec checkout after a fetch: head, origin/main, changed files.
    rulespec: dict[str, Any] | None = None
    # The GitHub login of the local `gh` session (GitHub store only).
    gh_login: str | None = None
    # The runtime's attestation (:func:`read_runtime_attestation`); None: not
    # read, which preflight refuses like a missing file.
    runtime_attestation: dict[str, Any] | None = None
    # Whether the first commit is an ancestor of (or equal to) the second in
    # this checkout, after the fetch of origin main; None: a commit is unknown.
    is_ancestor: Callable[[str, str], bool | None] = lambda older, newer: None
    # Whether a commit is on origin/main's first-parent line after the fetch:
    # a bump's merge or another main commit, never a bump's own commit (a
    # second parent). None: the line cannot be read.
    on_main_line: Callable[[str], bool | None] = lambda commit: None
    # The version that a commit's own src/axiom_encode/__init__.py declares.
    declared_version: Callable[[str], str | None] = lambda commit: None
    # Whether the fetch of origin main in this checkout succeeded; None: unknown.
    main_fetched: bool | None = None
    # This axiom-encode checkout (:func:`checkout_state`): its HEAD, whether it
    # is shallow, the merge of the signing version's bump on origin/main, and
    # whether HEAD contains it. None: not read, which preflight refuses.
    checkout: dict[str, Any] | None = None
    # Why the runner or an encode would refuse the engine (:func:`engine_error`);
    # None: its binary is bound. The default refuses: not checked.
    engine_error: Callable[[], str | None] = lambda: "it was not checked"
    # Opens the pinned corpus release as an encode does
    # (:func:`corpus_release_state`). Preflight calls it last, and only when
    # nothing else refuses. The default refuses: not opened.
    open_corpus: Callable[[], dict[str, Any]] = lambda: {"error": "it was not opened"}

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
        # Fetch origin main first, so the build-commit checks below know main.
        main_fetched = _fetch_main(REPO_ROOT)
        signing_version = _signing_version(REPO_ROOT, fetch=False)
        return cls(
            dict(os.environ),
            __version__,
            ps,
            free,
            power,
            os.getpid(),
            signing_version=signing_version,
            rulespec=_rulespec_state(cfg.rulespec_path),
            gh_login=_gh_login() if cfg.repo else None,
            runtime_attestation=read_runtime_attestation(cfg.runtime_prefix),
            is_ancestor=lambda older, newer: commit_is_ancestor(
                REPO_ROOT, older, newer
            ),
            on_main_line=lambda commit: on_first_parent_line(
                REPO_ROOT, commit, MAIN_REF
            ),
            declared_version=lambda commit: declared_version_at(REPO_ROOT, commit),
            main_fetched=main_fetched,
            checkout=checkout_state(REPO_ROOT, signing_version),
            engine_error=lambda: engine_error(
                cfg.engine_path, cfg.engine_ref, cfg.rulespec_path
            ),
            open_corpus=lambda: corpus_release_state(
                cfg.corpus_path, cfg.rulespec_path, cfg.corpus_ref
            ),
        )


def read_runtime_attestation(runtime_prefix: Path) -> dict[str, Any]:
    """The version and build commit that the runtime's attestation records.

    The file is read as data only, with the shared bounded reader
    (:func:`axiom_encode.runtime_attestation.read_bounded_attestation_json`:
    no final symlink, no blocking, a regular file, a size cap); nothing of the
    runtime runs. ``error`` is None when the file was read and holds an
    ``axiom_encode`` object.
    """

    path = runtime_prefix / RUNTIME_ATTESTATION
    found: dict[str, Any] = {
        "path": str(path),
        "version": None,
        "commit": None,
        "error": None,
    }
    if not path.exists() and not path.is_symlink():
        found["error"] = "is missing"
        return found
    try:
        raw = read_bounded_attestation_json(path)
    except (RuntimeError, RecursionError) as error:
        found["error"] = f"is unreadable ({_unreadable_reason(error)})"
        return found
    encoder = raw.get("axiom_encode") if isinstance(raw, dict) else None
    if not isinstance(encoder, dict):
        found["error"] = "has no axiom_encode object"
        return found
    for key in ("version", "commit"):
        value = encoder.get(key)
        found[key] = value if isinstance(value, str) else None
    return found


def _unreadable_reason(error: BaseException) -> str:
    """A short reason, without the reader's own message text."""

    cause = error.__cause__ or error
    reason = type(cause).__name__
    if type(cause) is OSError and (cause.strerror or cause.args):
        reason += f": {cause.strerror or cause.args[0]}"
    return reason


def commit_is_ancestor(repo: Path, older: str, newer: str) -> bool | None:
    """``git merge-base --is-ancestor`` in ``repo``; None if a commit is unknown."""

    for commit in (older, newer):
        if _git_out(repo, "cat-file", "-e", f"{commit}^{{commit}}") is None:
            return None
    result = subprocess.run(
        ["git", "-C", str(repo), "merge-base", "--is-ancestor", older, newer],
        capture_output=True,
        text=True,
    )
    if result.returncode in (0, 1):
        return result.returncode == 0
    return None


def _git_out(repo: Path, *argv: str) -> str | None:
    result = subprocess.run(
        ["git", "-C", str(repo), *argv], capture_output=True, text=True
    )
    return result.stdout.strip() if result.returncode == 0 else None


def on_first_parent_line(repo: Path, commit: str, ref: str) -> bool | None:
    """Whether ``commit`` is on the first-parent line of ``ref`` in ``repo``."""

    line = _git_out(repo, "rev-list", "--first-parent", ref)
    return None if line is None else commit in line.split()


def declared_version_at(repo: Path, ref: str) -> str | None:
    """The ``__version__`` of src/axiom_encode/__init__.py at ``ref``."""

    text = _git_out(repo, "show", f"{ref}:src/axiom_encode/__init__.py") or ""
    match = re.search(r'__version__\s*=\s*"(\d+(?:\.\d+)+)"', text)
    return match.group(1) if match else None


# How far back origin/main's first-parent commits that change
# src/axiom_encode/__init__.py are read to find where the version arrived.
VERSION_ARRIVAL_DEPTH = 50


def version_arrival(repo: Path, ref: str, version: str) -> str | None:
    """The commit on ``ref``'s first-parent line where it reached ``version``.

    That is the merge of the version's bump: the first first-parent commit that
    declares ``version`` while its first parent does not (the commit that the
    install steps call ``COMMIT``). Only version bumps change the version, so
    it holds every pull request that merged before the bump's merge. None when
    the history cannot be read or does not show the arrival (a missing ref, a
    shallow boundary, or ``ref`` at another version).
    """

    commits = _git_out(
        repo,
        "log",
        "--first-parent",
        f"--max-count={VERSION_ARRIVAL_DEPTH}",
        "--format=%H",
        ref,
        "--",
        "src/axiom_encode/__init__.py",
    )
    for commit in (commits or "").split():
        if declared_version_at(repo, commit) != version:
            return None
        parent = _git_out(repo, "rev-parse", "--verify", "-q", f"{commit}^1")
        if parent is None:
            return None
        if declared_version_at(repo, parent) != version:
            return commit
    return None


def checkout_state(repo: Path, signing_version: str | None) -> dict[str, Any]:
    """This checkout's HEAD and whether it contains the signing version's merge.

    Read from the local git data only (after the fetch of origin main). A
    checkout at a bump's own commit declares the signing version but lacks the
    pull requests that merged between the bump's base and its merge; only a
    checkout that contains the merge has them.
    """

    shallow = _git_out(repo, "rev-parse", "--is-shallow-repository")
    state: dict[str, Any] = {
        "head": _git_out(repo, "rev-parse", "--verify", "-q", "HEAD^{commit}"),
        "shallow": {"true": True, "false": False}.get(shallow or ""),
        "signing_merge": None,
        "contains": None,
    }
    if signing_version and state["shallow"] is False and state["head"]:
        merge = version_arrival(repo, MAIN_REF, signing_version)
        state["signing_merge"] = merge
        if merge:
            state["contains"] = commit_is_ancestor(repo, merge, state["head"])
    return state


def corpus_commit_error(
    corpus_path: Path, corpus_ref: str, rulespec_path: Path
) -> str | None:
    """Why the runner would refuse the commit of this corpus checkout, or None.

    The runner compares it with ``corpus_ref`` and with the corpus that
    ``rulespec_path`` pins, after the claim; every claimed unit is then
    released without a start.
    """

    head = _git_out(corpus_path, "rev-parse", "HEAD")
    if head is None:
        return "git cannot read a commit there"
    if head != corpus_ref:
        return (
            f"the checkout is at {head}, corpus_ref in the kit config is {corpus_ref}"
        )
    toolchain = rulespec_path / ".axiom" / "workflow-toolchain.toml"
    if not toolchain.is_file():
        return None
    table = tomllib.loads(toolchain.read_text()).get("workflow_toolchain")
    pinned = table.get("axiom_corpus_ref") if isinstance(table, dict) else None
    if pinned and pinned != head:
        return (
            f"rulespec-us pins axiom-corpus {pinned}, the checkout is at {head} "
            "(check the pinned commit out and update corpus_ref)"
        )
    return None


def corpus_release_state(
    corpus_path: Path, rulespec_path: Path, corpus_ref: str | None = None
) -> dict[str, Any]:
    """Place the pinned release's provisions as an encode does, and count them.

    An encode opens the whole release that ``rulespec_path`` pins: in a corpus
    checkout with lock files it places every provisions file of every
    jurisdiction, and stops when one has no source
    (:class:`axiom_encode.corpus_resolver.LocalCorpusRelease`). This does the
    same placement first, and with more sources: the signing supervisor gives
    the encode the runtime's folder as HOME, so the encode finds only files
    that are already placed or in git, not the local cache or R2 credentials.
    ``missing`` counts the files that could not be placed; one stops every
    unit. The R2 variables that preflight forbids are not used as a source.
    ``unreadable`` counts files that differ from the release (the checkout's
    lock pins other bytes, or a local edit): an encode opens the release
    without them and stops only when it reads one. ``error`` is set when the
    release cannot be loaded, when a part of either path is a symlink, or when
    the checkout is not at ``corpus_ref`` (:func:`corpus_commit_error`); then
    nothing is placed. The signature is not checked here; the encode checks it.
    """

    from axiom_encode.corpus_materialize import (
        corpus_uses_lock_files,
        load_pinned_release,
        materialize_release_artifacts,
        release_sources,
    )
    from axiom_encode.signing_cli import resolve_explicit_existing_directory
    from axiom_encode.toolchain import load_rulespec_corpus_release_pin

    def sources() -> Any:  # opened only when a file is missing
        print(
            "kit: placing missing corpus files; this can take minutes", file=sys.stderr
        )
        return release_sources(
            root,
            git_commit=verified.git_commit,
            r2_bucket=verified.r2_bucket,
            environ={
                name: value
                for name, value in os.environ.items()
                if not name.upper().startswith("R2_")
            },
        )

    state: dict[str, Any] = {"release": None, "content_sha256": None, "error": None}
    try:
        # The encode refuses a symlink in any part of the two paths.
        corpus_path = resolve_explicit_existing_directory(
            corpus_path, label="Axiom Corpus"
        )
        rulespec_path = resolve_explicit_existing_directory(
            rulespec_path, label="RuleSpec checkout"
        )
        if corpus_ref is not None:
            state["error"] = corpus_commit_error(corpus_path, corpus_ref, rulespec_path)
            if state["error"]:
                return state
        name, content_sha256 = load_rulespec_corpus_release_pin(rulespec_path)
        state.update(release=name, content_sha256=content_sha256)
        root, verified = load_pinned_release(corpus_path, name, content_sha256)
        artifacts = [a for a in verified.artifacts if a.artifact_class == "provisions"]
        state["provisions"] = len(artifacts)
        state["uses_locks"] = corpus_uses_lock_files(root)
        if not state["uses_locks"]:  # git tracks the files; an encode places none
            try:
                resolve_explicit_existing_directory(
                    root / "data" / "corpus" / "provisions", label="provisions"
                )
            except ValueError as error:
                state["error"] = f"it has no lock files, and the {error}"
            return state
        placed = materialize_release_artifacts(
            root,
            artifacts,
            sources=sources,
            release_commit=verified.git_commit,
            note_present=False,
        )
    except (ValueError, RuntimeError, OSError) as error:
        state["error"] = str(error) or type(error).__name__
        return state
    unreadable = {**placed.notes, **placed.skipped, **placed.modified}
    state.update(
        present=len(placed.present),
        placed=len(placed.materialized),
        unreadable=len(unreadable),
        first_unreadable=dict(sorted(unreadable.items())[:3]),
        missing=len(placed.failed),
        first_missing=dict(sorted(placed.failed.items())[:3]),
    )
    return state


def engine_error(engine_path: Path, engine_ref: str, rulespec_path: Path) -> str | None:
    """Why the runner or an encode would refuse this engine checkout, or None.

    The encode's own checks, without its build: no part of the path is a
    symlink, the checkout is at ``engine_ref``, and a binary in it has a
    receipt for that commit. An encode builds a binary that has none, but the
    runner's environment has no ``cargo``, so every encode would stop before
    the model call. The runner also needs the release binary, and refuses an
    ``engine_ref`` that is not the engine that ``rulespec_path`` pins.
    """

    from axiom_encode.engine_binding import (
        ENGINE_BINARY_NAME,
        EnginePin,
        load_workflow_engine_pin,
        require_engine_ref_sha,
        resolve_pinned_engine_binary,
    )
    from axiom_encode.signing_cli import resolve_explicit_existing_directory

    try:
        ref = require_engine_ref_sha(engine_ref, description="engine_ref")
        engine = resolve_explicit_existing_directory(
            engine_path, label="Axiom rules engine"
        )
        pinned = load_workflow_engine_pin(rulespec_path)
        if pinned is not None and pinned.sha != ref:
            return (
                f"rulespec-us pins the engine {pinned.sha}, engine_ref in the kit "
                f"config is {ref} (update it, check that commit out, bind it again)"
            )
        head = _git_out(engine, "rev-parse", "HEAD")
        if head is None:
            return "git cannot read a commit there"
        if head != ref:
            return f"the checkout is at {head}, not at engine_ref {ref}"
        pin = EnginePin(sha=ref, source=Path("<contributor-config>"))
        resolve_pinned_engine_binary(engine, pin, allow_build=False)
        release = engine / "target" / "release" / ENGINE_BINARY_NAME
        if not release.is_file():
            return (
                f"the runner needs the release binary {release} (engine-bind "
                "keeps a bound debug binary: remove target/debug first)"
            )
    except (ValueError, OSError) as exc:
        return str(exc)
    return None


def _corpus_release_problems(
    cfg: KitConfig, probe: Probe, report: dict[str, Any]
) -> list[str]:
    """Problems when an encode could not open the pinned corpus release.

    Every encode opens it before the model call, and the queue allows one
    attempt per unit, so a gap must refuse the start and not use up claims.
    """

    state = probe.open_corpus()
    report["corpus_release"] = state
    if state.get("error"):
        return [
            f"the corpus release that {cfg.rulespec_path} pins cannot be opened "
            f"in {cfg.corpus_path}: {state['error']}"
        ]
    total = state.get("provisions")
    if state.get("missing"):
        return [
            f"{state['missing']} of {total} provisions files of corpus release "
            f"{state.get('release')} are missing in {cfg.corpus_path} and could "
            "not be placed. Every encode opens the whole release, all "
            "jurisdictions, so every unit would stop. See "
            'docs/contributor-encode-queue.md ("Corpus files"). '
            f"First: {_reasons(state.get('first_missing'))}"
        ]
    if total and state.get("unreadable") == total:
        return [
            f"no provisions file in {cfg.corpus_path} can be read as corpus release "
            f"{state.get('release')}: every unit would stop. Check out "
            "axiom-corpus at the commit that rulespec-us pins. "
            f"First: {_reasons(state.get('first_unreadable'))}"
        ]
    return []


def _reasons(paths: dict[str, str] | None) -> str:
    return "; ".join(f"{path} ({why})" for path, why in (paths or {}).items())


def corpus_release_warning(report: dict[str, Any]) -> str | None:
    """A line about files that an encode can open the release without, but not
    read. They do not refuse the start: only units that read them stop."""

    state = report.get("corpus_release") or {}
    if not state.get("unreadable"):
        return None
    return (
        f"{state['unreadable']} of {state.get('provisions')} provisions files "
        "differ from the pinned corpus release; a unit that reads one stops. "
        f"Tell the queue owner. First: {_reasons(state.get('first_unreadable'))}"
    )


def _checkout_commit_problems(
    signing: str, probe: Probe, report: dict[str, Any]
) -> list[str]:
    """Problems when this checkout lacks the merge of the signing bump."""

    state = probe.checkout or {}
    head = state.get("head")
    merge = state.get("signing_merge")
    report["checkout_commit"] = head
    report["signing_version_merge"] = merge
    if state.get("shallow") is True:
        return [
            "this axiom-encode checkout is shallow, so preflight cannot check "
            f"that it contains the merge of the {signing} version bump: run "
            "`git fetch --unshallow origin`, then pull main"
        ]
    if state.get("shallow") is not False or not isinstance(head, str):
        return [
            "cannot read the commit of this axiom-encode checkout with git: "
            "use a full git clone of axiom-encode and pull main"
        ]
    if not isinstance(merge, str):
        return [
            f"cannot find the merge of the {signing} version bump on "
            "origin/main in this axiom-encode checkout: fetch origin main, "
            "then pull main"
        ]
    contains = state.get("contains")
    if contains is True:
        return []
    if contains is None:
        return [
            f"cannot check that this axiom-encode checkout ({head[:12]}) "
            f"contains {merge[:12]}, the merge of the {signing} version bump: "
            "fetch origin main, then pull main"
        ]
    return [
        f"this axiom-encode checkout ({head[:12]}) declares {signing} but does "
        f"not contain {merge[:12]}, the merge of the {signing} version bump "
        "on main; a bump's own commit lacks the pull requests that merged "
        "before its merge: pull main"
    ]


def _fetch_main(repo: Path) -> bool:
    return _git_out(repo, "fetch", "--quiet", "origin", "main") is not None


def _signing_version(repo: Path, *, fetch: bool = True) -> str | None:
    if fetch:
        _fetch_main(repo)
    return declared_version_at(repo, "origin/main")


def _rulespec_state(repo: Path) -> dict[str, Any]:
    fetched = _git_out(repo, "fetch", "--quiet", "origin", "main") is not None
    status = _git_out(repo, "status", "--porcelain")
    return {
        "fetched": fetched,
        "head": _git_out(repo, "rev-parse", "HEAD"),
        "origin_main": _git_out(repo, "rev-parse", "origin/main"),
        "dirty": status is None or bool(status),
        "origin_url": _git_out(repo, "remote", "get-url", "origin") or "",
    }


def _gh_login() -> str | None:
    result = subprocess.run(
        ["gh", "api", "user", "--jq", ".login"], capture_output=True, text=True
    )
    return result.stdout.strip() or None if result.returncode == 0 else None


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
    signing = probe.signing_version
    report["signing_version"] = signing
    report["signing_version_source"] = (
        "src/axiom_encode/__init__.py at the fetched origin/main (the version of "
        "main's latest bump commit)"
    )
    report["runtime_floor"] = CONTRIBUTOR_RUNTIME_FLOOR
    if runtime and (signing is None or not VERSION_RX.fullmatch(signing)):
        problems.append("the signing version cannot be read: fetch origin main")
    elif runtime and cfg.runtime_prefix.is_dir():
        if version_tuple(runtime) < version_tuple(CONTRIBUTOR_RUNTIME_FLOOR):
            problems.append(
                f"installed runtime {runtime} is older than the contributor "
                f"runtime floor {CONTRIBUTOR_RUNTIME_FLOOR}; install the runtime "
                f"of main, {signing} (docs/contributor-encode-queue.md)"
            )
        elif version_tuple(runtime) > version_tuple(signing):
            problems.append(
                f"installed runtime {runtime} is newer than the signing version "
                f"{signing}: no version bump on main covers it; install the "
                "runtime of main (docs/contributor-encode-queue.md)"
            )
    report["runtime_floor_commit"] = CONTRIBUTOR_RUNTIME_FLOOR_COMMIT
    if runtime and cfg.runtime_prefix.is_dir():
        problems.extend(_build_commit_problems(runtime, probe, report))
    if signing and probe.checkout_version != signing:
        problems.append(
            f"this axiom-encode checkout is {probe.checkout_version}, main is "
            f"{signing}: pull main"
        )
    elif signing:
        problems.extend(_checkout_commit_problems(signing, probe, report))
    if runtime and version_tuple(runtime) < version_tuple(MINIMUM_RUNTIME_VERSION):
        problems.append(
            f"runtime {runtime} is older than {MINIMUM_RUNTIME_VERSION}, "
            "which has the fixes the worklists need"
        )
    bad_env = forbidden_env_names(probe.environ)
    report["forbidden_env_names"] = bad_env
    if bad_env and not cfg.allow_env_names:
        problems.append(
            f"API key, provider, R2 or Supabase variables are set: {bad_env}; "
            "unset them, or pass --allow-env-names (they are still removed "
            "from the runner's environment)"
        )
    state = probe.rulespec
    report["rulespec"] = state
    if state is not None:
        if not state.get("fetched"):
            problems.append(f"cannot fetch origin main in {cfg.rulespec_path}")
        if state.get("dirty"):
            problems.append(f"{cfg.rulespec_path} has changed or untracked files")
        if state.get("head") != state.get("origin_main"):
            problems.append(
                f"{cfg.rulespec_path} is not at origin/main: the runner encodes "
                "against this checkout; run `git checkout --detach origin/main`"
            )
    if cfg.repo:
        report["gh_login"] = probe.gh_login
        if probe.gh_login != cfg.person:
            problems.append(
                f"the `gh` login is {probe.gh_login!r}, not the configured person "
                f"{cfg.person!r}"
            )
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
    report["engine_error"] = None
    if cfg.engine_path.is_dir():
        report["engine_error"] = error = probe.engine_error()
        if error:
            problems.append(
                f"no unit can be encoded with the rules engine in {cfg.engine_path}: "
                f"{error}. It must be a clean checkout, without a symlink in its "
                "path, at the engine that rulespec-us pins, bound with "
                "`axiom-encode engine-bind` "
                "(docs/contributor-encode-queue.md, setup step 2)"
            )
    for label, path in (("results_root", cfg.results_root),):
        if _inside_git(path):
            problems.append(f"{label} {path} is inside a git checkout")
    # Last, and only on a machine that nothing else refuses: it writes files.
    report["corpus_release"] = None
    if not problems:
        problems.extend(_corpus_release_problems(cfg, probe, report))
    return problems, report


def _build_commit_problems(
    runtime: str, probe: Probe, report: dict[str, Any]
) -> list[str]:
    """Whether the runtime was built from a main commit of its version that
    holds the floor commit.

    The folder version alone does not tell: a version bump's own commit
    declares the version but lacks what landed before its merge. That commit
    is the merge's second parent, so it is never on main's first-parent line;
    this holds for a version above the floor too.
    """

    attestation = probe.runtime_attestation or {
        "path": str(RUNTIME_ATTESTATION),
        "error": "was not read",
    }
    path = attestation.get("path")
    attested = attestation.get("commit")
    report["runtime_attested_commit"] = attested
    if attestation.get("error"):
        return [f"runtime attestation {path} {attestation['error']}; {RUNTIME_FIX}"]
    version = attestation.get("version")
    if version != runtime:
        return [
            f"runtime attestation {path} names version {version!r}, not the "
            f"folder version {runtime}; {RUNTIME_FIX}"
        ]
    if not isinstance(attested, str) or not COMMIT_RX.fullmatch(attested):
        shown = attested[:12] if isinstance(attested, str) else attested
        return [
            f"runtime attestation {path} names build commit {shown!r}, not a "
            f"40-hex commit; {RUNTIME_FIX}"
        ]
    # A failed fetch leaves an old origin/main that may lack a good commit.
    fix = (
        "the fetch of origin main failed: fetch origin main, then run preflight again"
        if probe.main_fetched is False
        else RUNTIME_FIX
    )
    on_main = probe.on_main_line(attested)
    if on_main is None:
        return [
            "origin/main's first-parent line cannot be read in this axiom-encode "
            f"checkout to check the build commit {attested[:12]}: fetch origin "
            "main, then run preflight again"
        ]
    if not on_main:
        return [
            f"installed runtime {runtime} was built from {attested[:12]}, which "
            "is not on origin/main's first-parent line (a version bump's own "
            f"commit, or a commit outside main); {fix}"
        ]
    declared = probe.declared_version(attested)
    if declared != runtime:
        return [
            f"installed runtime {runtime} was built from {attested[:12]}, whose "
            f"src/axiom_encode/__init__.py declares {declared!r}, not {runtime}; "
            f"{RUNTIME_FIX}"
        ]
    floor_commit = CONTRIBUTOR_RUNTIME_FLOOR_COMMIT
    holds = probe.is_ancestor(floor_commit, attested)
    if holds is None:
        return [
            f"installed runtime {runtime} was built from {attested[:12]}, which "
            "this axiom-encode checkout does not know after a fetch of origin "
            f"main (or the floor commit {floor_commit[:12]} is unknown); {fix}"
        ]
    if not holds:
        return [
            f"installed runtime {runtime} was built from {attested[:12]}, which "
            f"does not contain the contributor runtime floor commit "
            f"{floor_commit[:12]} (the merge of the {CONTRIBUTOR_RUNTIME_FLOOR} "
            f"version bump); {RUNTIME_FIX}"
        ]
    return []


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

        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(path, "a+")
        except OSError as error:
            raise KitError(f"cannot open the lock file {path}: {error}") from error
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
    never started the unit, or when every attempt was a true non-start (a
    limit before the encoder started a run). Only those are released.
    Every other result is reported, so the unit is not attempted again.
    """

    base = {"citation": lease["citation"], "lease_id": lease["lease_id"], **owner}
    result = (unit or {}).get("result")
    if result is None or result in NOT_AN_ATTEMPT:
        return {"op": "release", **base}
    if result in (LIMIT_BEFORE_VERDICT, LIMIT_AFTER_VERDICT):
        when = "before" if result == LIMIT_BEFORE_VERDICT else "after"
        return {
            "op": "report",
            "state": model.BLOCKED,
            "category": result,
            "unblock": f"limit mid-attempt, {when} a gate verdict: a usage, rate "
            "or auth limit after the encode started; a person requeues it",
            **base,
        }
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
    if result == NON_COMPUTATIONAL:
        return {
            "op": "report",
            "state": model.REFUSED,
            "category": NON_COMPUTATIONAL,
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
    if result == CONTEXT_INCOMPLETE:
        return {
            "op": "report",
            "state": model.BLOCKED,
            "category": CONTEXT_INCOMPLETE,
            "unblock": "stopped before a model call: the manual page of this "
            "block is too long to show; a requeue stops again until the "
            "encoder can show such a page",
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
      error): ``None`` only when every attempt record is a true non-start
      (:func:`true_non_start`); a later limit is ``limit-before-verdict``
      or ``limit-after-verdict`` (:func:`has_verdict`); else
      the last other outcome is the result. A started unit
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
    reached = [
        (LIMIT_AFTER_VERDICT if has_verdict(r) else LIMIT_BEFORE_VERDICT)
        if r.get("outcome") in NOT_AN_ATTEMPT
        else r.get("outcome")
        for r in rows
        if not true_non_start(r)
    ]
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


def unknown_results(
    operations: list[dict[str, Any]], attempts: dict[str, list[dict[str, Any]]]
) -> list[str]:
    """A stop message for each unit reported as an ``unknown`` result.

    The runner records ``unknown`` when it does not recognise how an encode
    ended (for example an encode status it does not know). The unit is
    reported blocked, as every started attempt is, but the run stops: a
    result the kit cannot read must reach a person before another batch
    spends more attempts the same way.
    """

    messages = []
    for op in operations:
        if op.get("op") != "report" or op.get("category") != "unknown":
            continue
        rows = attempts.get(op["citation"]) or [{}]
        last = rows[-1]
        messages.append(
            f"{op['citation']} ended as unknown (encode status "
            f"{last.get('status')!r}: {last.get('outcome_detail')}); the runner "
            "does not recognise this result: report it "
            "(docs/contributor-encode-queue.md) before you run again"
        )
    return messages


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


def rulespec_open_prs() -> dict[str, int]:
    """Target path -> open RuleSpec pull request (one `gh` call)."""

    from axiom_encode.encode_queue.build import open_pr_paths

    result = subprocess.run(
        [
            "gh",
            "pr",
            "list",
            "--repo",
            RULESPEC_REPO,
            "--state",
            "open",
            "--limit",
            "1000",
            "--json",
            "number,files",
        ],
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode != 0:
        raise KitError(result.stderr.strip()[:200] or "gh pr list failed")
    listed = json.loads(result.stdout)
    if len(listed) >= 1000:
        raise KitError("1000 or more open pull requests: the list may be cut")
    return open_pr_paths(listed)


def units_on_main(rulespec: Path, citations: list[str]) -> set[str]:
    """Citations whose target file exists or that a module cites, or whose
    parent or part a module with rules cites (the rule of the build)."""

    from axiom_encode.encode_queue.build import _on_main, scan_rulespec_landed

    modules, cited, empty = scan_rulespec_landed(rulespec)
    ordered = sorted(cited)
    return {
        c
        for c in citations
        if model.target_path(c) in modules or _on_main(c, cited, ordered, empty)
    }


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
    # Units on the hold list: passed over by a dry-run preview, or blocked
    # by the check right before the encode (no attempt).
    held: list[dict[str, Any]] = field(default_factory=list)
    # Units whose hold report the queue refused: released, never encoded.
    released: list[str] = field(default_factory=list)
    # Units that machine 1 attempted: passed over by a dry-run preview, or
    # released by the check right before the encode (no attempt here).
    attempted: list[dict[str, Any]] = field(default_factory=list)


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
        open_prs: Callable[[], dict[str, int]] | None = None,
        on_main: Callable[[list[str]], set[str]] | None = None,
    ):
        self.cfg = cfg
        self.open_prs = open_prs or (lambda: rulespec_open_prs())
        self.on_main = on_main or (lambda cits: units_on_main(cfg.rulespec_path, cits))
        self.queue = queue
        self.runner = runner
        self.environ = dict(os.environ if environ is None else environ)
        self.stamp = stamp or dt.datetime.now(dt.UTC).strftime("%Y%m%dT%H%M%SZ")
        self.out = out
        self.owner = {"machine": cfg.machine, "person": cfg.person}
        self.run_root = cfg.results_root / f"run-{self.stamp}"
        self.previewed_held: list[dict[str, Any]] = []
        self.previewed_attempted: list[dict[str, Any]] = []

    # -- queue
    def journal(self, name: str, leases: list[dict[str, Any]]) -> None:
        """Write the leases at claim time, so `recover` finds them after a crash."""

        self.run_root.mkdir(parents=True, exist_ok=True)
        with (self.run_root / "claims.jsonl").open("a") as handle:
            for lease in leases:
                entry = {k: lease[k] for k in ("citation", "package", "lease_id")}
                handle.write(json.dumps({"batch": name, **entry}) + "\n")

    def screen(
        self, leases: list[dict[str, Any]], *, dry_run: bool = False
    ) -> list[dict[str, Any]]:
        """Before the runner: report units that must not be encoded here.

        A unit with an open RuleSpec pull request for its target is a
        candidate; a unit on RuleSpec main, or with a citation the local
        runner refuses, is blocked. None of these is an attempt. A failed
        pull request listing refuses the batch (fail closed).
        """

        try:
            open_prs = self.open_prs()
        except Exception as error:  # noqa: BLE001
            raise KitError(f"the open RuleSpec pull requests cannot be listed: {error}")
        on_main = self.on_main([x["citation"] for x in leases])
        ops, keep = [], []
        for x in leases:
            base = {"citation": x["citation"], "lease_id": x["lease_id"], **self.owner}
            if x["target_path"] in open_prs:
                ops.append(
                    {
                        "op": "report",
                        "state": model.CANDIDATE,
                        "candidate_pr": open_prs[x["target_path"]],
                        "note": "an open RuleSpec pull request has this target",
                        **base,
                    }
                )
            elif x["citation"] in on_main:
                ops.append(
                    {
                        "op": "report",
                        "state": model.BLOCKED,
                        "category": "on-rulespec-main",
                        "unblock": "a module on RuleSpec main has or cites this "
                        "unit; the next build removes it",
                        **base,
                    }
                )
            elif not RUNNER_CITATION_RX.fullmatch(x["citation"]):
                ops.append(
                    {
                        "op": "report",
                        "state": model.BLOCKED,
                        "category": "runner-citation-not-plain",
                        "unblock": "the local runner accepts only plain citation "
                        "paths; encode it another way",
                        **base,
                    }
                )
            else:
                keep.append(x)
        if ops and not dry_run:
            self.queue.apply(ops)
        return keep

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
        damaged = (status.get("holds") or {}).get("damaged")
        if damaged:
            raise KitError(
                f"the hold list is damaged ({damaged}); ask the queue owner to "
                "publish it again (queue holds publish)"
            )
        stale = [
            p["id"]
            for p in status["packages"]
            if p["id"] in chosen and p.get("holds_stale")
        ]
        if stale:
            raise KitError(
                f"the hold list was not published for the current units of "
                f"{stale}; ask the queue owner to publish it (queue holds publish)"
            )
        damaged = (status.get("attempts") or {}).get("damaged")
        if damaged:
            raise KitError(
                f"the attempt list of machine 1 is damaged ({damaged}); ask the "
                "queue owner to publish it again (queue attempts publish)"
            )
        stale = [
            p["id"]
            for p in status["packages"]
            if p["id"] in chosen and p.get("attempts_stale")
        ]
        if stale:
            raise KitError(
                f"the attempt list of machine 1 was not published for the "
                f"current units of {stale}; ask the queue owner to publish it "
                "(queue attempts publish)"
            )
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

    def claim(
        self, batch: int, packages: list[str], *, dry_run: bool = False
    ) -> list[dict[str, Any]]:
        # The runtime runs the encode, so a claim records its version, which
        # may be older than this checkout (CONTRIBUTOR_RUNTIME_FLOOR).
        encoder_version = runtime_version(self.cfg)
        if dry_run:
            # Read only: the units a claim would give, with no claim commit.
            # The held units it passes over are shown, not previewed.
            self.previewed_held = []
            self.previewed_attempted = []
            return self.queue.preview_claim(
                **self.owner,
                encoder_version=encoder_version,
                count=self.cfg.batch_size,
                packages=packages,
                lease_seconds=self.cfg.lease_seconds,
                held=self.previewed_held,
                attempted=self.previewed_attempted,
            )
        claimed: list[dict[str, Any]] = []
        for index, package in enumerate(packages):
            want = self.cfg.batch_size - len(claimed)
            if want <= 0:
                break
            request = f"{self.cfg.machine}-{self.stamp}-b{batch:03d}-{index:02d}"
            try:
                claimed += self.queue.claim(
                    **self.owner,
                    encoder_version=encoder_version,
                    count=want,
                    package=package,
                    lease_seconds=self.cfg.lease_seconds,
                    request_id=request,
                )
            except model.HoldListError as error:
                # A seed or build during this run changed the package, or the
                # list was damaged: the claims wait for the owner's next
                # publish. Give back what this batch already claimed and stop.
                self._release(claimed)
                attempts = getattr(error, "list_name", None) == model.ATTEMPTS_LIST
                listed = "attempt list of machine 1" if attempts else "hold list"
                what = (
                    f"the {listed} is damaged"
                    if isinstance(error, model.DamagedHoldsError)
                    else f"package {package} changed after the {listed} was published"
                )
                raise KitError(
                    f"{what}; run the kit again after the queue owner's next "
                    + ("attempts publish" if attempts else "hold publish")
                ) from None
        return claimed

    def _release(self, leases: list[dict[str, Any]]) -> None:
        """Give leases back. A failed release is said, not raised: the leases
        are still ``reserved`` and expire with no attempt."""

        if not leases:
            return
        try:
            answers = self.queue.apply(
                [
                    {
                        "op": "release",
                        "citation": x["citation"],
                        "lease_id": x["lease_id"],
                        **self.owner,
                    }
                    for x in leases
                ]
            )
        except (QueueError, GitHubApiError, GitHubUnknownResult) as error:
            self.out(
                f"kit: release not sent ({error}); the {len(leases)} reserved "
                "leases expire with no attempt"
            )
            return
        for lease, answer in zip(leases, answers, strict=True):
            if not answer.get("ok"):
                self.out(
                    f"kit: release of {lease['citation']} refused "
                    f"({answer.get('error')}); its lease expires"
                )

    def heartbeat(
        self,
        leases: list[dict[str, Any]],
        started: set[str],
        flipped: set[str],
        *,
        held: set[str] | None = None,
        attempted: set[str] | None = None,
        before_start: bool = False,
    ) -> set[str]:
        """Extend the leases; mark started units ``encoding``. Lost leases.

        A lease that the queue ended because its unit is on the hold list
        is lost and added to ``held``; one that it ended because machine 1
        attempted the unit is lost and added to ``attempted``. ``before_start``: the call that marks
        the units ``encoding`` before the runner starts; a refusal of that
        whole operation (for example a damaged queue document) loses every
        unit in it, so none starts without being ``encoding``.
        """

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
        for op, answer in zip(ops, self.queue.apply(ops), strict=True):
            if not answer.get("ok"):
                if before_start and op.get("encoding"):
                    lost.update(op["leases"])
                continue
            for citation, item in (answer.get("leases") or {}).items():
                if not item.get("ok") or item.get("superseded"):
                    lost.add(citation)
                if item.get("held") and held is not None:
                    held.add(citation)
                if item.get("attempted") and attempted is not None:
                    attempted.add(citation)
        flipped.update(new)
        return lost

    def recheck_holds(
        self, leases: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[str]]:
        """Right before the encode: read the hold list again from the store.

        A unit that was held after its claim is reported ``blocked`` with
        the category ``queue-hold`` (not an attempt; its lease ends) and is
        not given to the runner. Returns (units to run, held units, units
        whose report was refused and whose lease was released). A list that
        cannot be read refuses the batch (fail closed).
        """

        try:
            holds = self.queue.hold_index()
        except (QueueError, GitHubApiError, GitHubUnknownResult) as error:
            raise KitError(f"the hold list cannot be read: {error}") from None
        keep, held, ops = [], [], []
        for x in leases:
            on = holds.holds_for(x["citation"])
            if not on:
                keep.append(x)
                continue
            held.append(
                {
                    "citation": x["citation"],
                    "package": x["package"],
                    "holds": model.hold_summary(on),
                }
            )
            ops.append(
                {
                    "op": "report",
                    "state": model.BLOCKED,
                    "category": model.HOLD_CATEGORY,
                    "unblock": model.hold_unblock(on, x["citation"]),
                    "citation": x["citation"],
                    "lease_id": x["lease_id"],
                    **self.owner,
                }
            )
        if not ops:
            return keep, held, []
        try:
            answers = self.queue.apply(ops)
        except (QueueError, GitHubApiError, GitHubUnknownResult) as error:
            raise KitError(f"the held units cannot be reported: {error}") from None
        refused = []
        for op, answer in zip(ops, answers, strict=True):
            if not answer.get("ok"):
                refused.append(op["citation"])
                self.out(
                    f"kit: hold report on {op['citation']} refused "
                    f"({answer.get('error')}); its lease is released"
                )
        # A refused report leaves the lease open: give it back, never run it.
        self._release([x for x in leases if x["citation"] in refused])
        held = [x for x in held if x["citation"] not in refused]
        return keep, held, refused

    def recheck_attempts(
        self, leases: list[dict[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Right before the encode: read machine 1's attempt list again.

        A unit that machine 1 attempted since its claim is released (the
        encode never started here, so it is not an attempt; the attempt list
        keeps it from every later claim) and is not given to the runner. The
        kit claims only one-attempt packages, so every attempt counts.
        The same for a direct claim (another party's direct encode) on the
        unit, a unit above it or a unit below it. Returns (units to run,
        attempted units). A list that cannot be read refuses the batch
        (fail closed).
        """

        try:
            attempts = self.queue.attempt_index()
        except (QueueError, GitHubApiError, GitHubUnknownResult) as error:
            raise KitError(
                f"the attempt list of machine 1 cannot be read: {error}"
            ) from None
        try:
            claims = self.queue.claim_index()
        except (QueueError, GitHubApiError, GitHubUnknownResult) as error:
            raise KitError(
                f"the list of direct claims cannot be read: {error}"
            ) from None
        keep, attempted = [], []
        for x in leases:
            tried = attempts.blocking(x["citation"], None, one_attempt=True)
            direct = claims.blocking(x["citation"], None, one_attempt=True)
            if not tried and not direct:
                keep.append(x)
                continue
            found = {"citation": x["citation"], "package": x["package"]}
            found["attempts"] = model.attempt_summary(tried)
            if direct:
                found["direct_claims"] = model.claim_summary(direct)
            attempted.append(found)
        self._release([x for x in leases if x not in keep])
        return keep, attempted

    # -- one batch
    def batch(self, number: int, packages: list[str], dry_run: bool) -> BatchResult:
        name = f"b{number:03d}"
        try:
            leases = self.claim(number, packages, dry_run=dry_run)
        except KitError as error:
            return BatchResult(name, [], [], [], Counter(), [str(error)], True, None)
        held: list[dict[str, Any]] = []
        released: list[str] = []
        attempted: list[dict[str, Any]] = []
        if dry_run:
            held = list(self.previewed_held)
            for x in held:
                self.out(f"kit: {name}: held, not previewed: {_held_line(x)}")
            attempted = list(self.previewed_attempted)
            for x in attempted:
                self.out(
                    f"kit: {name}: attempted on machine 1, not previewed: "
                    f"{_attempted_line(x)}"
                )
        if not leases:
            return BatchResult(name, [], [], [], Counter(), [], False, None)
        if not dry_run:
            self.journal(name, leases)
        previewed = leases
        try:
            leases = self.screen(leases, dry_run=dry_run)
            if not dry_run:
                # The last look at the hold list before the units are marked
                # ``encoding``: a unit held since its claim never starts.
                leases, held, released = self.recheck_holds(leases)
                for x in held:
                    self.out(f"kit: {name}: held, not encoded: {_held_line(x)}")
                leases, attempted = self.recheck_attempts(leases)
                for x in attempted:
                    self.out(
                        f"kit: {name}: attempted on machine 1, not encoded: "
                        f"{_attempted_line(x)}"
                    )
        except KitError as error:
            if dry_run:
                return BatchResult(
                    name, leases, [], [], Counter(), [str(error)], True, None
                )
            self._release(leases)
            return BatchResult(
                name, leases, [], [], Counter(), [str(error)], True, None
            )
        if not leases:
            if dry_run:
                # A preview has no claim to move past the screened units.
                return BatchResult(
                    name,
                    previewed,
                    [],
                    [],
                    Counter(screened=len(previewed)),
                    [
                        "every previewed unit was screened out (an open RuleSpec "
                        "pull request, on main, or a citation the runner refuses)"
                    ],
                    True,
                    None,
                    held,
                    attempted=attempted,
                )
            later = self.batch(number, packages, dry_run)
            if held:
                later.held = held + later.held
                later.outcomes["held"] += len(held)
            if released:
                later.released = released + later.released
                later.outcomes["released"] += len(released)
            if attempted:
                later.attempted = attempted + later.attempted
                later.outcomes["attempted"] += len(attempted)
            return later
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
        held_now: set[str] = set()
        attempted_now: set[str] = set()

        def lost_as(citation: str) -> str:
            if citation in held_now:
                return "held"
            return "attempted" if citation in attempted_now else "lease_lost"

        def on_wait() -> None:
            if dry_run:
                return
            started = started_units(root, citations)
            try:
                lost.update(
                    self.heartbeat(
                        leases, started, flipped, held=held_now, attempted=attempted_now
                    )
                )
            except (QueueError, GitHubApiError, GitHubUnknownResult) as error:
                self.out(f"kit: heartbeat not sent ({error}); the next one retries")

        call = RunnerCall(argv, child_environment(self.environ), root, dry_run)
        if not dry_run:
            # Fail closed: every unit is "encoding" before the runner can
            # start it. If the kit dies, the leases expire as attempts; the
            # units that never started are released below when it does not.
            lost.update(
                self.heartbeat(
                    leases,
                    set(citations),
                    flipped,
                    held=held_now,
                    attempted=attempted_now,
                    before_start=True,
                )
            )
            if lost:
                # A lease lost before the start: never give that unit to the runner.
                keep = [x for x in leases if x["citation"] not in lost]
                at = argv.index("--only") + 1
                argv[at] = ",".join(x["citation"] for x in keep)
                if not keep:
                    outcomes = Counter(lost_as(c) for c in lost)
                    outcomes["held"] += len(held)
                    outcomes["released"] += len(released)
                    outcomes["attempted"] += len(attempted)
                    return BatchResult(
                        name,
                        leases,
                        [],
                        [],
                        +outcomes,
                        [],
                        False,
                        None,
                        held,
                        released,
                        attempted,
                    )
        self.out(
            f"kit: {name}: {len(leases)} units "
            + ("previewed (dry run: nothing claimed)" if dry_run else "claimed")
            + "; runner starts"
        )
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
            if dry_run:
                outcomes["previewed"] += 1
                continue  # nothing was claimed, so nothing is reported
            if lease["citation"] in lost:
                # "Stop this unit": the result is not reported.
                outcomes[lost_as(lease["citation"])] += 1
                continue
            op = queue_operation(unit, lease, self.owner)
            outcomes[(unit or {}).get("result") or "not_started"] += 1
            ops.append(op)
        answers = self.queue.apply(ops) if ops else []
        stop, hard = ([], False) if dry_run else stop_reasons(summary, len(leases))
        if not dry_run:
            unknown = unknown_results(ops, attempts)
            if unknown:
                hard = True
                stop.extend(unknown)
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
        if held:
            outcomes["held"] += len(held)
        if released:
            outcomes["released"] += len(released)
        if attempted:
            outcomes["attempted"] += len(attempted)
        return BatchResult(
            name,
            leases,
            ops,
            answers,
            outcomes,
            stop,
            hard,
            code,
            held,
            released,
            attempted,
        )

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
                    "kit: interrupted between steps (dry run: nothing was claimed)"
                    if dry_run
                    else "kit: interrupted between steps; held leases expire (a "
                    "started unit counts as attempted)"
                )
                break
            if not result.claimed and not result.hard_stop:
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
                        {
                            k: x[k]
                            for k in ("citation", "package", "lease_id", "preview")
                            if k in x
                        }
                        for x in b.claimed
                    ],
                    "outcomes": dict(b.outcomes),
                    "operations": b.operations,
                    "answers": b.answers,
                    "stop": b.stop,
                    "runner_exit": b.runner_exit,
                    "held": b.held,
                    "released": b.released,
                    "attempted": b.attempted,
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


def _held_line(held: dict[str, Any]) -> str:
    named = "; ".join(
        f"{h['kind']} hold {h['class']} from {h['source']}" for h in held["holds"]
    )
    return f"{held['citation']} ({named})"


def _attempted_line(attempted: dict[str, Any]) -> str:
    named = "; ".join(
        f"{a['outcome']} at {a['encoder_version'] or 'an unknown version'} "
        f"from {model.attempt_sources_text(a)}"
        + (f" on {a['citation']}" if a.get("match") == model.ATTEMPT_MATCH_TREE else "")
        for a in attempted["attempts"]
    )
    for c in attempted.get("direct_claims", []):
        named += ("; " if named else "") + (
            f"direct claim by {c['owner']['person']} on {c['citation']} "
            f"({c['effective']})"
        )
    return f"{attempted['citation']} ({named})"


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
            if isinstance(value, str) and value.startswith("untyped:"):
                # The first words of an encoder message, which can quote the
                # source: only a digest leaves the machine.
                digest = hashlib.sha256(value.encode()).hexdigest()[:16]
                kept.append(f"untyped-sha256:{digest}")
            elif isinstance(value, str) and _ID.fullmatch(value):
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
            k: v
            for k, v in pins.items()
            if isinstance(v, str) and _ID.fullmatch(v) and "/" not in v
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
    """The candidate branch of one unit.

    A name that is cut ends in a digest of the citation: units of one manual
    chapter differ only at the end, and two of them must not share a branch.
    """

    slug = re.sub(r"[^a-z0-9]+", "-", citation.lower()).strip("-")
    if len(slug) > 80:
        digest = hashlib.sha256(citation.encode()).hexdigest()[:10]
        slug = f"{slug[:69].rstrip('-')}-{digest}"
    return f"contrib/{person.lower()}/{slug}"


_ORIGIN_RX = re.compile(
    r"(https://github\.com/|git@github\.com:|ssh://git@github\.com/)"
    r"TheAxiomFoundation/rulespec-us(\.git)?/?"
)


def check_origin(url: str) -> None:
    """A candidate branch must be in the RuleSpec repository, not a fork."""

    if not _ORIGIN_RX.fullmatch(url.strip()):
        raise KitError(
            f"origin is {url.strip()!r}, not {RULESPEC_REPO}: the signing lane "
            "admits only branches of that repository"
        )


def _new_worktree_path(rulespec: Path, label: str, branch: str | None = None) -> Path:
    """Where a new worktree goes: ``<checkout>-<label>/rulespec-us``.

    The label is in the outer folder and never in the worktree's own name,
    because the reviewer refuses a checkout with another name. What an
    earlier run left there, or as the new ``branch``, is never touched: the
    refusal gives the commands that remove it.
    """

    folder = rulespec.parent / f"{rulespec.name}-{label}"
    worktree = folder / RULESPEC_CHECKOUT_NAME
    git = ["git", "-C", str(rulespec)]
    left = []
    if folder.is_symlink() or (
        folder.exists() and not (folder.is_dir() and not any(folder.iterdir()))
    ):
        left.append(str(folder))
    # An older kit made the worktree in the outer folder itself.
    old = worktree
    if (folder / ".git").is_file() and not folder.is_symlink():
        old = folder
    remove = [[*git, "worktree", "remove", "--force", "--force", str(old)]]
    remove.append([*git, "worktree", "prune"])
    if branch is not None:
        remove.append([*git, "branch", "-D", branch])
        ref = f"refs/heads/{branch}"
        found = subprocess.run([*git, "show-ref", "--verify", "--quiet", ref])
        if found.returncode == 0:
            left.append(f"branch {branch}")
    if left:
        raise KitError(
            f"{' and '.join(left)} exists from an earlier run. "
            + ("If its review passed, push that branch. " if branch else "")
            + f"{'Otherwise remove' if branch else 'Remove'} it (a command for a part "
            "that is already gone fails; go on with the next one):\n  "
            + "\n  ".join(shlex.join(command) for command in remove)
            + f"\nIf {folder} is still there after that, look at what it holds and "
            "remove it yourself."
        )
    return worktree


def _remove_worktree(rulespec: Path, worktree: Path, *, git: str = "git") -> None:
    """Remove a worktree of the kit and its outer folder, if that is empty.

    A killed ``worktree add`` leaves the worktree locked: only a second
    ``--force`` removes that.
    """

    subprocess.run(
        [git, "worktree", "remove", "--force", "--force", str(worktree)],
        cwd=rulespec,
        capture_output=True,
    )
    with contextlib.suppress(OSError):
        worktree.parent.rmdir()


def _remove_branch(
    rulespec: Path, worktree: Path, branch: str, *, git: str = "git"
) -> None:
    """Remove a worktree that the kit made and its local branch."""

    _remove_worktree(rulespec, worktree, git=git)
    subprocess.run([git, "branch", "-D", branch], cwd=rulespec, capture_output=True)


def _publish_lock(rulespec: Path) -> RunLock:
    """One publish or record per checkout: they make worktrees and branches."""

    return RunLock(rulespec.parent / f".{rulespec.name}-publish.lock")


def _review_result(record: Path) -> str:
    """What a review record file says, for a message to a person."""

    if not record.is_file():
        return "the review wrote no record; see its message above"
    try:
        status = json.loads(record.read_text())["status"]
    except (OSError, ValueError, KeyError, TypeError):
        status = "unreadable"
    if status == "passed":
        return f"the review passed; see {record}"
    if status == "failed":
        return f"the review did not pass; see {record}"
    if status == "partial":
        return (
            "the reviewer said yes but did not see everything, which does not "
            f"count as passed (status partial); see {record}"
        )
    return f"the review gave no verdict (status {status}); see {record}"


def _rendered_block(render: list[str], env: dict[str, str], record: Path) -> str:
    """The pull request block of a review record that is already there."""

    rendered = subprocess.run(render, env=env, capture_output=True, text=True)
    if rendered.returncode != 0:
        raise KitError(
            f"{_review_result(record)}. The block for the pull request was not "
            f"made: {rendered.stderr.strip()[-300:]}. No new review is needed; "
            f"this command prints the block:\n  {shlex.join(render)}"
        )
    return rendered.stdout


def _record_path(records: Path, citation: str) -> Path:
    """The record file of one unit; refused when a review already wrote it."""

    record = records / f"{slugify(citation)}.json"
    # The reviewer also refuses a raw answer that an earlier review left.
    raw = record.with_name(record.name + ".raw.txt")
    left = [str(p) for p in (record, raw) if p.exists() or p.is_symlink()]
    if left:
        result = _review_result(record) if record.is_file() else "no record is there"
        raise KitError(
            f"this unit had a review call: {result}. If it passed, push its "
            f"branch. Otherwise send {' and '.join(left)} to the queue owner, who "
            "decides on another review. Delete nothing: after the owner's yes, "
            "move what is named here to another folder and run this again"
        )
    return record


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

    check_origin(run("config", "--get", "remote.origin.url"))
    run("fetch", "--quiet", "origin", "main")
    base = run("rev-parse", "origin/main")
    branch = branch_name(person, candidate.citation)
    # Neither the folder nor the branch exists, and the caller holds the
    # publish lock: what the cleanup below removes is this call's own.
    worktree = _new_worktree_path(rulespec, branch.replace("/", "-"), branch)
    try:
        run("worktree", "add", "--quiet", "-b", branch, str(worktree), base)
        return _fill_branch(candidate, worktree, branch, base, run)
    except BaseException:
        # Leave nothing behind, so the next publish can try again.
        _remove_branch(rulespec, worktree, branch, git=git)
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
    cfg: KitConfig, prepared: dict[str, Any], record: Path, run_id: str
) -> list[list[str]]:
    """The review-record commands for one prepared branch (see ``publish``)."""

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
    for sub in (run, commands.choices["preflight"]):
        sub.add_argument(
            "--allow-env-names",
            action="store_true",
            help="Start although API key or provider variables are set; they "
            "are still removed from the runner's environment.",
        )
    recover = commands.add_parser(
        "recover", help="Close the leases of a run that crashed."
    )
    recover.add_argument("--run", required=True, type=Path)
    record = commands.add_parser(
        "record",
        help="Make the review record of an existing candidate branch.",
    )
    record.add_argument("--branch", required=True)
    record.add_argument("--citation", required=True)
    record.add_argument("--out", required=True, type=Path)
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
        if args.command == "recover":
            print(json.dumps(recover_run(args.run, cfg, EncodeQueue(open_store(cfg)))))
            return 0
        if args.command == "record":
            return _record(cfg, args)
        cfg.allow_env_names = bool(getattr(args, "allow_env_names", False))
        problems, report = preflight(cfg, Probe.live(cfg))
        print(json.dumps(report, indent=1, sort_keys=True))
        warning = corpus_release_warning(report)
        if warning and not problems:
            print(f"kit: warning: {warning}", file=sys.stderr)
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
    # A candidate on the hold list is not published: the promotion lane
    # would sign it. Nor is one whose unit (or a unit above or below it)
    # machine 1 has as a candidate: that would be a second candidate pull
    # request for the same text. The lists are read now, not at the time of
    # the run.
    queue = EncodeQueue(open_store(cfg))
    holds = queue.hold_index()
    attempts = queue.attempt_index()
    claims = queue.claim_index()
    free = []
    for candidate in candidates:
        on = holds.holds_for(candidate.citation)
        theirs = [
            a
            for a in attempts.attempts_for(candidate.citation)
            if a["outcome"] == model.ATTEMPT_CANDIDATE
        ]
        direct = [
            c
            for c in claims.claims_for(candidate.citation)
            if model.claim_outcome(c, claims.now) == model.ATTEMPT_CANDIDATE
        ]
        if on:
            line = _held_line(
                {"citation": candidate.citation, "holds": model.hold_summary(on)}
            )
            print(f"kit: not published, on the hold list: {line}")
        elif theirs:
            line = _attempted_line(
                {
                    "citation": candidate.citation,
                    "attempts": model.attempt_summary(theirs),
                }
            )
            print(f"kit: not published, a candidate on machine 1: {line}")
        elif direct:
            line = _attempted_line(
                {
                    "citation": candidate.citation,
                    "attempts": [],
                    "direct_claims": model.claim_summary(direct),
                }
            )
            print(f"kit: not published, a candidate of a direct encode: {line}")
        else:
            free.append(candidate)
    candidates = free
    records = args.run / "review-records"
    records.mkdir(exist_ok=True)
    env = child_environment(os.environ)
    stamp = args.run.name.removeprefix("run-")
    failed = 0
    lock = _publish_lock(cfg.rulespec_path)
    try:
        for candidate in candidates:
            try:
                _publish_one(cfg, args, candidate, records, env, stamp)
            except (KitError, subprocess.CalledProcessError, OSError) as error:
                failed += 1
                print(
                    f"kit: {candidate.citation}: not published: {error}",
                    file=sys.stderr,
                )
    finally:
        lock.close()
    return 1 if failed else 0


def _publish_one(
    cfg: KitConfig,
    args: argparse.Namespace,
    candidate: Candidate,
    records: Path,
    env: dict[str, str],
    stamp: str,
) -> None:
    record = _record_path(records, candidate.citation)
    prepared = prepare_candidate_branch(cfg.rulespec_path, candidate, cfg.person)
    create, render = review_record_commands(
        cfg, prepared, record, f"local:{cfg.machine}-{stamp}"
    )
    passed = False
    try:
        passed = subprocess.run(create, env=env).returncode == 0
    finally:
        if not passed:
            # The run folder still has the candidate's bytes.
            _remove_branch(
                cfg.rulespec_path, Path(prepared["worktree"]), prepared["branch"]
            )
    if not passed:
        raise KitError(
            f"{_review_result(record)}. Nothing was pushed, and the local branch "
            "is removed"
        )
    rendered = _rendered_block(render, env, record)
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
        print("  " + shlex.join(push))
        print("  " + shlex.join(create_pr))


# -------------------------------------------------------------- recover


def recover_run(run_root: Path, cfg: KitConfig, queue: EncodeQueue) -> dict[str, int]:
    """Close the leases of a run that stopped without reporting.

    Reads ``claims.jsonl`` (written at claim time). A unit with an attempt
    folder is reported blocked (it may have reached the model); a unit
    without one is released. A lease that is already closed or was claimed
    again is left alone.
    """

    lock = RunLock(cfg.lock_path)  # never beside a running kit
    try:
        return _recover(run_root, cfg, queue)
    finally:
        lock.close()


def _recover(run_root: Path, cfg: KitConfig, queue: EncodeQueue) -> dict[str, int]:
    owner = {"machine": cfg.machine, "person": cfg.person}
    counts: Counter[str] = Counter()
    for entry in _read_jsonl(run_root / "claims.jsonl"):
        started = entry["citation"] in started_units(
            run_root / entry["batch"], [entry["citation"]]
        )
        base = {"citation": entry["citation"], "lease_id": entry["lease_id"], **owner}
        op = (
            {
                "op": "report",
                "state": model.BLOCKED,
                "category": "recovered-after-crash",
                "unblock": "the kit stopped during the encode; a person requeues it",
                **base,
            }
            if started
            else {"op": "release", **base}
        )
        [answer] = queue.apply([op])
        if not answer.get("ok"):
            counts["gone"] += 1
        elif answer.get("repeated"):
            counts["already_closed"] += 1
        else:
            counts["blocked" if started else "released"] += 1
    return dict(counts)


# --------------------------------------------------------------- record


def _record(cfg: KitConfig, args: argparse.Namespace) -> int:
    """The review record of an existing candidate branch (for example PR 3556).

    The branch is checked out at its committed head in a new worktree; it
    must change exactly the module of the citation and its test against
    origin/main. The reviewer runs on those committed bytes, as in
    ``publish``. The rendered block is written to ``--out`` for the pull
    request body.
    """

    rulespec = cfg.rulespec_path

    def git(*argv: str, cwd: Path = rulespec) -> str:
        result = subprocess.run(["git", *argv], cwd=cwd, capture_output=True, text=True)
        if result.returncode != 0:
            raise KitError(f"git {' '.join(argv[:3])}: {result.stderr.strip()[:300]}")
        return result.stdout.strip()

    check_origin(git("config", "--get", "remote.origin.url"))
    git("fetch", "--quiet", "origin", "main", args.branch)
    target = model.target_path(args.citation)
    test = target[: -len(".yaml")] + ".test.yaml"
    changed = git(
        "diff", "--name-only", f"origin/main...origin/{args.branch}"
    ).splitlines()
    if sorted(changed) != sorted([target, test]):
        raise KitError(
            f"branch {args.branch} changes {changed}, not {target} and its test"
        )
    head = f"origin/{args.branch}"
    lock = _publish_lock(rulespec)
    try:
        record = _record_path(args.out.parent, args.citation)
        worktree = _new_worktree_path(rulespec, f"record-{slugify(args.citation)}")
    except BaseException:
        lock.close()
        raise
    try:
        git("worktree", "add", "--quiet", "--detach", str(worktree), head)
        prepared = {"citation": args.citation, "worktree": str(worktree)}
        create, render = review_record_commands(
            cfg, prepared, record, f"local:{cfg.machine}-record"
        )
        env = child_environment(os.environ)
        if subprocess.run(create, env=env).returncode != 0:
            raise KitError(_review_result(record))
        args.out.write_text(_rendered_block(render, env, record))
        print(f"kit: review record block written to {args.out}")
        return 0
    finally:
        _remove_worktree(rulespec, worktree)
        lock.close()
