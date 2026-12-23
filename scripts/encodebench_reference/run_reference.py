"""Run the EncodeBench reference set on one installed encoder runtime.

Eval mode only: each unit is one verification-only ``axiom-encode encode``
of the installed runtime (``/opt/axiom-verification-<version>``) through
``wrapper.py``. It signs nothing, applies nothing, syncs nothing and writes
no production attempt: the outputs stay in the run folder. The encode uses
the runtime's own Codex CLI and the local subscription login (checked with
``codex login status`` before the run and before each attempt); the
environment is built from empty, so no API key reaches it, and this script
never opens the auth file.

Usage (run with the runtime's Python, which has PyYAML):

  <runtime>/python/bin/python3.13 -I scripts/encodebench_reference/run_reference.py \\
      prepare-policy --repo <rulespec-us clone at the pinned base commit>
  <runtime>/python/bin/python3.13 -I scripts/encodebench_reference/run_reference.py \\
      run --runtime <runtime> --run-dir <dir> --corpus <axiom-corpus clone> \\
      --engine <axiom-rules-engine clone> --policy-repo <prepared clone> \\
      --queue-dir <queue folder> [--concurrency 1..4] [--preflight]
  <runtime>/python/bin/python3.13 -I scripts/encodebench_reference/run_reference.py \\
      status --run-dir <dir>

Rules:

* every input is compared with the pins of the reference file and with the
  run's ``freeze.json`` before every attempt; any difference refuses;
* one attempt per unit; a finished unit is never rerun (resume skips it); an
  attempt with a rate or auth signal, or one that stopped because the encoder
  could not use the Codex login, is moved to ``attempts-infra/`` and retried
  on resume, at most ``--max-infra-retries`` times per unit;
* attempts start only in an idle queue or a held PAUSE window (a plain
  ``PAUSE`` in the queue folder and only the chain driver alive), concurrency
  up to 4; ``--share-login`` runs beside live queue encodes at concurrency 1
  or 2 and is not recommended (token-refresh risk; see the runbook). The
  first such signal stops new attempts.

Fold the run with ``python -m axiom_encode.harness.encodebench_cli reference
--run-dir <dir> ...`` from an encoder checkout that has the reference module.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import yaml

TOOLS = Path(__file__).resolve().parent
REPO = TOOLS.parent.parent
REFERENCE = REPO / "benchmarks" / "encodebench_reference_v1.expect.yaml"
MANIFEST = REPO / "benchmarks" / "encodebench_reference_v1.yaml"
FREEZE_SCHEMA = "axiom-encode/encodebench-reference-freeze/v1"
TIMING_SCHEMA = "axiom-encode/encodebench-reference-attempt/v1"
QUEUE_PATTERNS = (
    "fallback_chain",
    "runner_parallel.py",
    "local_encode_runner",
    " runner.py",
    "/runner.py",
    "axiom-encode-signing-supervisor",
    "contributor run",
    # any other encode on the login (an A/B kit, a manual or thread encode);
    # this run's own attempts are its descendants and are left out
    " axiom-encode encode ",
    "axiom_encode.cli encode ",
    "/axiom-encode encode ",
)
RATE_AUTH_SIGNALS = (
    "rate limit",
    "rate_limit",
    "ratelimit",
    "usage limit",
    "usage_limit",
    "at capacity",
    "too many requests",
    "status 429",
    "http 429",
    "unauthorized",
    "status 401",
    "not logged in",
    "login required",
    "token expired",
    "refresh token",
    "insufficient_quota",
    # evals.CodexLoginLinkError: this machine is at fault, not the unit.
    "codex was not started",
)
PIN_AUTHOR = "EncodeBench reference <encodebench-reference@localhost>"
PIN_DATE = "2026-12-19T00:00:00+00:00"
PIN_MESSAGE = "LOCAL ENCODE-ONLY: reference-set corpus pin (never pushed)\n"


def _sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _git(repo: Path, *args: str, env: dict | None = None) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, env=env
    )
    if result.returncode != 0:
        raise SystemExit(
            f"git {' '.join(args)} in {repo} failed: {result.stderr.strip()}"
        )
    return result.stdout.strip()


def _tree_sha(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob("*.py")):
        digest.update(
            str(path.relative_to(root)).encode() + b"\0" + path.read_bytes() + b"\0"
        )
    return digest.hexdigest()


def load_pins() -> dict:
    data = yaml.safe_load(REFERENCE.read_text(encoding="utf-8"))
    return data


def unit_slug(citation: str) -> str:
    return citation.replace("/", "-").replace(" ", "_")


# -- policy repo ---------------------------------------------------------------------


def _set_toml_value(text: str, key: str, value: str) -> str:
    pattern = re.compile(rf'^{re.escape(key)}\s*=\s*"[^"]*"', re.MULTILINE)
    if len(pattern.findall(text)) != 1:
        raise SystemExit(f"expected one {key} line")
    return pattern.sub(f'{key} = "{value}"', text)


def prepare_policy(repo: Path, pins: dict) -> str:
    """Make the deterministic local pin commit on a clean clone at the base commit."""
    policy = pins["pins"]["policy"]
    if _git(repo, "status", "--porcelain"):
        raise SystemExit(f"{repo} has local changes")
    head = _git(repo, "rev-parse", "HEAD")
    if head != policy["base_commit"]:
        if _git(repo, "rev-parse", "HEAD^{tree}") == policy["tree"]:
            print(f"already prepared: {head}")
            return head
        raise SystemExit(f"{repo} HEAD is {head}, expected {policy['base_commit']}")
    for rel, values in policy["pin_patch"].items():
        path = repo / rel
        text = path.read_text(encoding="utf-8")
        for key, value in values.items():
            text = _set_toml_value(text, key, value)
        path.write_text(text, encoding="utf-8")
        _git(repo, "add", rel)
    if _git(repo, "write-tree") != policy["tree"]:
        _git(repo, "reset", "--hard", "HEAD")
        raise SystemExit("the patched tree is not the pinned tree; nothing committed")
    name, _, email = PIN_AUTHOR.partition(" <")
    env = {
        **{k: v for k, v in os.environ.items() if k in ("PATH", "HOME", "LANG")},
        "GIT_AUTHOR_NAME": name,
        "GIT_AUTHOR_EMAIL": email.rstrip(">"),
        "GIT_COMMITTER_NAME": name,
        "GIT_COMMITTER_EMAIL": email.rstrip(">"),
        "GIT_AUTHOR_DATE": PIN_DATE,
        "GIT_COMMITTER_DATE": PIN_DATE,
    }
    _git(
        repo,
        "-c",
        "commit.gpgsign=false",
        "commit",
        "-q",
        "--no-verify",
        "-m",
        PIN_MESSAGE.strip(),
        env=env,
    )
    commit = _git(repo, "rev-parse", "HEAD")
    if policy["commit"] and commit != policy["commit"]:
        raise SystemExit(
            f"pin commit is {commit}, the reference pins {policy['commit']}"
        )
    print(commit)
    return commit


# -- frozen state ---------------------------------------------------------------------


def _release_file_sha(corpus: Path, p: dict) -> str | None:
    """Digest of the pinned release file in the corpus clone (None when absent).

    The provisions and releases trees are not tracked in Git; the encoder reads
    them locally (no fetch), so the clone must hold the pinned release.
    """
    release = (
        corpus
        / "releases"
        / p["corpus"]["release"]
        / f"{p['corpus']['release_content_sha256']}.json"
    )
    if (
        not release.is_file()
        or not (corpus / "data" / "corpus" / "provisions").is_dir()
    ):
        return None
    return _sha_file(release)


def current_state(args: argparse.Namespace, pins: dict) -> dict:
    p = pins["pins"]
    runtime = Path(args.runtime)
    attestation = json.loads(
        (runtime / "python" / "runtime-attestation.json").read_text()
    )["axiom_encode"]
    site = runtime / "python" / "lib" / "python3.13" / "site-packages" / "axiom_encode"
    codex = runtime / "bin" / "codex"
    state = {
        "encoder_version": attestation["version"],
        "encoder_commit": attestation["commit"],
        "encoder_package_tree_sha256": attestation["package_tree_sha256"],
        "encoder_py_tree_sha256": _tree_sha(site),
        "codex_bin_sha256": _sha_file(codex),
        "corpus_commit": _git(Path(args.corpus), "rev-parse", "HEAD"),
        "corpus_dirty": bool(
            _git(Path(args.corpus), "status", "--porcelain", "--untracked-files=no")
        ),
        "policy_commit": _git(Path(args.policy_repo), "rev-parse", "HEAD"),
        "policy_tree": _git(Path(args.policy_repo), "rev-parse", "HEAD^{tree}"),
        "policy_dirty": bool(_git(Path(args.policy_repo), "status", "--porcelain")),
        "engine_commit": _git(Path(args.engine), "rev-parse", "HEAD"),
        "engine_binary_sha256": _sha_file(
            Path(args.engine) / "target" / "release" / "axiom-rules-engine"
        ),
        "trust_roots_sha256": _sha_file(runtime / "signing-trust-roots.json"),
        "corpus_release_file_sha256": _release_file_sha(Path(args.corpus), p),
        "tools_sha256": {f.name: _sha_file(f) for f in sorted(TOOLS.glob("*.py"))},
        "reference_sha256": _sha_file(REFERENCE),
        "suite_manifest_sha256": _sha_file(MANIFEST),
    }
    problems = []
    if state["codex_bin_sha256"] != p["runner"]["cli_sha256"]:
        problems.append("the runtime's Codex CLI is not the pinned binary")
    if state["corpus_commit"] != p["corpus"]["commit"] or state["corpus_dirty"]:
        problems.append("corpus clone is not the pinned clean commit")
    if state["corpus_release_file_sha256"] is None:
        problems.append(
            "corpus clone lacks the pinned release file or data/corpus/provisions"
        )
    if state["policy_tree"] != p["policy"]["tree"] or state["policy_dirty"]:
        problems.append(
            "policy clone is not the pinned clean tree (run prepare-policy)"
        )
    if p["policy"]["commit"] and state["policy_commit"] != p["policy"]["commit"]:
        problems.append("policy clone is not the pinned pin commit")
    if state["engine_commit"] != p["rules_engine"]["commit"]:
        problems.append("rules engine clone is not the pinned commit")
    if problems:
        raise SystemExit("refusing: " + "; ".join(problems))
    return state


def freeze(args: argparse.Namespace, pins: dict) -> dict:
    run_dir = Path(args.run_dir)
    path = run_dir / "freeze.json"
    state = current_state(args, pins)
    if path.exists():
        frozen = json.loads(path.read_text())
        if frozen["state"] != state:
            diff = sorted(
                k
                for k in set(state) | set(frozen["state"])
                if state.get(k) != frozen["state"].get(k)
            )
            raise SystemExit(f"refusing: inputs differ from freeze.json: {diff}")
        return frozen
    run_dir.mkdir(parents=True, exist_ok=True)
    frozen = {
        "schema": FREEZE_SCHEMA,
        "run_id": f"reference-{state['encoder_version']}-{time.strftime('%Y%m%dT%H%M%S')}",
        "runtime": str(Path(args.runtime)),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "state": state,
    }
    path.write_text(json.dumps(frozen, indent=1, sort_keys=True))
    return frozen


# -- queue guard ---------------------------------------------------------------------


def _descendants(root: int) -> set[int]:
    """PIDs of the live descendants of ``root`` (this run's own attempts)."""
    try:
        result = subprocess.run(
            ["ps", "-A", "-o", "pid=,ppid="], capture_output=True, text=True
        )
    except OSError as exc:
        raise SystemExit(f"refusing: ps failed: {exc}") from exc
    if result.returncode != 0:
        raise SystemExit(f"refusing: ps failed with code {result.returncode}")
    children: dict[int, list[int]] = {}
    for line in result.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            children.setdefault(int(parts[1]), []).append(int(parts[0]))
    found: set[int] = set()
    todo = [root]
    while todo:
        for child in children.get(todo.pop(), []):
            if child not in found:
                found.add(child)
                todo.append(child)
    return found


def queue_processes() -> list[str]:
    """Commands of live queue processes (checked by PID, never by pattern alone).

    A ``pgrep`` that fails (not exit 0 or 1) refuses: an empty answer must
    never read as an idle queue.
    """
    own = os.getpid()
    seen: dict[int, str] = {}
    for pattern in QUEUE_PATTERNS:
        try:
            result = subprocess.run(
                ["pgrep", "-f", pattern], capture_output=True, text=True
            )
        except OSError as exc:
            raise SystemExit(f"refusing: pgrep failed: {exc}") from exc
        if result.returncode not in (0, 1):
            raise SystemExit(
                f"refusing: pgrep failed with code {result.returncode}: "
                f"{result.stderr.strip()}"
            )
        for token in result.stdout.split():
            pid = int(token)
            if pid == own or pid in seen:
                continue
            command = subprocess.run(
                ["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True
            ).stdout.strip()
            if command and pattern in command and "run_reference.py" not in command:
                seen[pid] = command
    # This run's own attempts, read after the matches so that an attempt
    # started meanwhile is left out too.
    mine = _descendants(own)
    return [seen[pid] for pid in sorted(seen) if pid not in mine]


def queue_check(args: argparse.Namespace) -> dict:
    """Whether attempts may start now, and in which queue mode.

    ``idle``: no queue process. ``pause_window``: the queue folder holds a
    plain PAUSE and only the chain driver is alive (no batch runner, local
    runner or signing supervisor: the batch runner does not read PAUSE and
    would start the next encode).
    ``share_login``: queue encodes run and ``--share-login`` was given
    (concurrency 1-2; see the runbook for the token-refresh risk). Anything
    else refuses.
    """
    live = queue_processes()
    pause = None
    if args.queue_dir:
        pause_file = Path(args.queue_dir) / "PAUSE"
        pause = pause_file.exists() and pause_file.read_text().strip() == "PAUSE"
    encoding = [c for c in live if "fallback_chain" not in c]
    if not live:
        mode, limit = "idle", 4
    elif pause and not encoding:
        mode, limit = "pause_window", 4
    elif args.share_login:
        mode, limit = "share_login", 2
    else:
        raise SystemExit(
            f"refusing: {len(live)} queue process(es) alive and no held PAUSE window "
            "(a plain PAUSE and only the chain driver alive); or pass --share-login "
            "to run beside the queue at concurrency 1-2"
        )
    if args.concurrency < 1 or args.concurrency > limit:
        raise SystemExit(f"refusing: concurrency must be 1..{limit} here")
    return {"queue_processes": len(live), "pause_file": pause, "queue_mode": mode}


def subscription_check(args: argparse.Namespace) -> None:
    """Refuse unless the Codex CLI reports a ChatGPT subscription login.

    The CLI reads its own login; this script never opens the auth file and
    keeps no output.
    """
    codex = Path(args.runtime) / "bin" / "codex"
    env = {
        "HOME": os.environ.get("HOME", ""),
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "LANG": "en_US.UTF-8",
    }
    try:
        result = subprocess.run(
            [str(codex), "login", "status"],
            capture_output=True,
            text=True,
            timeout=60,
            stdin=subprocess.DEVNULL,
            env=env,
        )
        ok = result.returncode == 0 and "Logged in using ChatGPT" in (
            (result.stdout or "") + (result.stderr or "")
        )
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    if not ok:
        raise SystemExit(
            "refusing: the Codex CLI does not report a ChatGPT subscription login"
        )


# -- one attempt ------------------------------------------------------------------------


def rate_auth_signals(out: Path) -> list[str]:
    """Rate and auth signals from error channels only (never from findings)."""
    errors: list[str] = []
    calls = out / "calls.json"
    if calls.exists():
        errors += [str(c.get("error") or "") for c in json.loads(calls.read_text())]
    for trace in (out / "generated" / "traces").rglob("*.json"):
        try:
            for event in json.loads(trace.read_text()).get("events") or []:
                if isinstance(event, dict) and event.get("type") in (
                    "error",
                    "turn.failed",
                ):
                    errors.append(json.dumps(event))
        except (OSError, ValueError):
            continue
    console = out / "console.log"
    if console.exists():
        errors += [
            line
            for line in console.read_text(errors="replace").splitlines()
            if line.strip()
            .lower()
            .startswith(("error", "traceback", "codex was not started:"))
            or "error=" in line.lower()
        ]
    text = "\n".join(errors).lower()
    return sorted({s for s in RATE_AUTH_SIGNALS if s in text})


# Live attempt process groups of this run, for the stop handler.
LIVE: dict[int, subprocess.Popen] = {}
# Reentrant: a second signal can run the handler inside the first one.
LIVE_LOCK = threading.RLock()
ABORT = threading.Event()


def _signal_group(pid: int, sig: int) -> None:
    # macOS refuses a signal to a group whose members have all exited
    # (EPERM), Linux reports ESRCH: both mean "already gone".
    try:
        os.killpg(pid, sig)
    except (ProcessLookupError, PermissionError):
        pass


def stop_live_attempts(signum: int | None = None, _frame=None) -> None:
    """Stop handler: no new attempts; SIGTERM now and SIGKILL in 10 s to the
    groups of the running attempts.

    A group is signalled only while its leader is registered in ``LIVE``,
    under ``LIVE_LOCK``; a worker removes the leader under the same lock
    before it reaps it, so a group id is never signalled after it could be
    reused.
    """
    first = not ABORT.is_set()
    ABORT.set()
    with LIVE_LOCK:
        pids = list(LIVE)
        for pid in pids:
            _signal_group(pid, signal.SIGTERM if first else signal.SIGKILL)
    if first and pids:
        timer = threading.Timer(10.0, _kill_registered, args=(pids,))
        timer.daemon = True
        timer.start()
    if signum is not None:
        try:
            print(f"signal {signum}: stopping running attempts", flush=True)
        except (OSError, RuntimeError):
            pass


def _kill_registered(pids: list[int]) -> None:
    with LIVE_LOCK:
        for pid in pids:
            if pid in LIVE:
                _signal_group(pid, signal.SIGKILL)


def _exited_unreaped(pid: int, timeout: float) -> bool:
    """Wait up to ``timeout`` s for ``pid`` to exit without reaping it (the
    zombie keeps its pid and so its group id reserved)."""
    end = time.monotonic() + timeout
    while True:
        info = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOWAIT | os.WNOHANG)
        if info is not None and info.si_pid:
            return True
        left = end - time.monotonic()
        if left <= 0:
            return False
        time.sleep(min(0.2, left))


def _finish_group(proc: subprocess.Popen) -> int:
    """After the leader exited (unreaped): SIGKILL what is left of its group,
    unregister it, then reap it."""
    with LIVE_LOCK:
        _signal_group(proc.pid, signal.SIGKILL)
        LIVE.pop(proc.pid, None)
    return proc.wait()


def _move_aside(run_dir: Path, out: Path) -> None:
    aborted = run_dir / "attempts-aborted" / f"{out.name}.{int(time.time())}"
    aborted.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(out), str(aborted))


def run_attempt(args, pins, frozen, citation: str, guard: dict) -> dict | None:
    p = pins["pins"]
    runtime = Path(args.runtime)
    run_dir = Path(args.run_dir)
    out = run_dir / "attempts" / unit_slug(citation)
    if ABORT.is_set():
        return None
    if out.exists():
        _move_aside(run_dir, out)
    (out / "generated").mkdir(parents=True)
    tmp = (
        Path(args.tmp_root)
        / frozen["run_id"]
        / f"{out.name}-{os.getpid()}-{threading.get_ident()}"
    )
    tmp.mkdir(parents=True, exist_ok=False)
    inside = subprocess.run(
        ["git", "-C", str(tmp), "rev-parse", "--show-toplevel"], capture_output=True
    )
    if inside.returncode == 0:
        raise SystemExit(f"refusing: TMPDIR {tmp} is inside a git repository")
    roots = json.loads((runtime / "signing-trust-roots.json").read_text())
    model = p["runner"]["model"]
    cmd = [
        str(runtime / "python" / "bin" / "python3.13"),
        "-I",
        str(TOOLS / "wrapper.py"),
        "--",
        "encode",
        citation,
        "--backend",
        p["runner"]["backend"],
        "--model",
        model,
        "--escalation-model",
        model,
        "--no-escalation",
        "--mode",
        p["mode"],
        "--require-complete-source-unit",
        "--no-sync",
        "--corpus-path",
        str(Path(args.corpus)),
        "--axiom-rules-engine-path",
        str(Path(args.engine)),
        "--axiom-rules-engine-ref",
        p["rules_engine"]["commit"],
        "--policy-repo-path",
        str(Path(args.policy_repo)),
        "--output",
        str(out / "generated"),
        "--db",
        str(out / "encodings.db"),
        "--emit-final-rejected-candidate",
        str(out / "rejected"),
        "--corpus-release-public-key",
        roots["corpus_release_ed25519_public_key"],
        "--apply-public-key",
        roots["apply_ed25519_public_key"],
        "--eval-public-key",
        roots["eval_ed25519_public_key"],
    ]
    user = os.environ.get("USER", "")
    env = {
        "HOME": os.environ.get("HOME", ""),
        "USER": user,
        "LOGNAME": user,
        "LANG": "en_US.UTF-8",
        "TMPDIR": str(tmp) + "/",
        "PATH": "/usr/bin:/bin:/usr/sbin:/sbin",
        "AXIOM_ENCODE_REVIEWER_CLI": "codex",
        "AXIOM_ENCODE_REVIEWER_CODEX_MODEL": model,
        "AXIOM_ENCODE_CODEX_BIN": str(runtime / "bin" / "codex"),
        "AXIOM_CORPUS_NO_FETCH": "1",
        "EB_LOG": str(out),
    }
    started = time.time()
    start_local = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    timed_out = False
    with open(out / "console.log", "w") as log:
        with LIVE_LOCK:
            if ABORT.is_set():
                proc = None
            else:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(out),
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                LIVE[proc.pid] = proc
        if proc is None:
            shutil.rmtree(tmp, ignore_errors=True)
            _move_aside(run_dir, out)
            return None
        limit = float(p["case_timeout_seconds"])
        cut = args.deadline is not None and args.deadline - time.time() < limit
        if cut:
            limit = max(1.0, args.deadline - time.time())
        try:
            if not _exited_unreaped(proc.pid, limit):
                timed_out = True
                with LIVE_LOCK:
                    _signal_group(proc.pid, signal.SIGTERM)
                if not _exited_unreaped(proc.pid, 10.0):
                    with LIVE_LOCK:
                        _signal_group(proc.pid, signal.SIGKILL)
                    if not _exited_unreaped(proc.pid, 60.0):
                        print(
                            f"{citation}: attempt still alive 60 s after SIGKILL",
                            flush=True,
                        )
            code = _finish_group(proc)
        finally:
            with LIVE_LOCK:
                LIVE.pop(proc.pid, None)
    wall = time.time() - started
    if ABORT.is_set():
        # Stopped by a signal to the runner: not a measurement.
        shutil.rmtree(tmp, ignore_errors=True)
        _move_aside(run_dir, out)
        return None
    if timed_out and cut:
        # Stopped by the window deadline, not by the case timeout: not a
        # measurement. Move it aside; a resume runs the unit again.
        shutil.rmtree(tmp, ignore_errors=True)
        _move_aside(run_dir, out)
        return None
    calls = (
        json.loads((out / "calls.json").read_text())
        if (out / "calls.json").exists()
        else []
    )
    signals = rate_auth_signals(out)
    timing = {
        "schema": TIMING_SCHEMA,
        "citation": citation,
        "command": cmd,
        "env_names": sorted(env),
        "encoder": f"{frozen['state']['encoder_version']} {frozen['state']['encoder_commit']}",
        "freeze_sha256": _sha_file(run_dir / "freeze.json"),
        "start_local": start_local,
        "end_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "wall_s": round(wall, 1),
        "exit_code": code,
        "timed_out_outer": timed_out,
        "model_calls": len(calls),
        "rate_auth_signals": signals,
        "queue_processes_at_start": guard["queue_processes"],
        "queue_mode": guard["queue_mode"],
        "share_login": bool(args.share_login),
    }
    (out / "timing.json").write_text(json.dumps(timing, indent=1))
    shutil.rmtree(tmp, ignore_errors=True)
    if signals:
        infra_root = run_dir / "attempts-infra"
        infra_root.mkdir(exist_ok=True)
        n = len([d for d in infra_root.iterdir() if _numbered(d.name, out.name)]) + 1
        shutil.move(str(out), str(infra_root / f"{out.name}.{n}"))
    return timing


# -- commands -----------------------------------------------------------------------------


def _numbered(name: str, slug: str) -> bool:
    """Whether a folder name is ``<slug>.<number>`` (an infra or aborted copy).

    Same rule as ``encodebench_reference._numbered`` (this script runs
    standalone under the runtime's Python, so it keeps its own copy)."""
    stem, dot, number = name.rpartition(".")
    return bool(dot) and stem == slug and number.isdigit()


def lock_run_dir(run_dir: Path):
    """Exclusive lock on ``<run-dir>/.lock`` for the whole run; refuse if held."""
    run_dir.mkdir(parents=True, exist_ok=True)
    handle = open(run_dir / ".lock", "w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise SystemExit(f"refusing: another run holds {run_dir / '.lock'}")
    return handle


def units(pins: dict) -> list[str]:
    return [u["citation"] for u in pins["units"]]


def status(run_dir: Path, pins: dict) -> dict:
    done, infra, pending = [], {}, []
    for citation in units(pins):
        slug = unit_slug(citation)
        if (run_dir / "attempts" / slug / "timing.json").exists():
            done.append(citation)
        else:
            pending.append(citation)
        root = run_dir / "attempts-infra"
        if root.exists():
            count = len([d for d in root.iterdir() if _numbered(d.name, slug)])
            if count:
                infra[citation] = count
    minutes = 0.0
    for citation in done:
        timing = json.loads(
            (run_dir / "attempts" / unit_slug(citation) / "timing.json").read_text()
        )
        minutes += timing["wall_s"] / 60.0
    return {
        "done": len(done),
        "pending": len(pending),
        "infra_attempts": infra,
        "minutes": round(minutes, 1),
    }


def cmd_run(args: argparse.Namespace) -> int:
    if args.min_start < 0:
        raise SystemExit("refusing: --min-start must be 0 or more")
    if args.deadline is not None and args.deadline - time.time() < args.min_start:
        raise SystemExit("refusing: --deadline is past or within --min-start")
    pins = load_pins()
    lock = lock_run_dir(Path(args.run_dir))  # noqa: F841 - held until exit
    guard = queue_check(args)
    if guard["queue_mode"] == "share_login":
        print(
            "warning: --share-login runs beside live queue encodes on the same "
            "subscription login; a token refresh here can invalidate the queue's "
            "copy of the login (see the runbook)",
            flush=True,
        )
    subscription_check(args)
    frozen = freeze(args, pins)
    run_dir = Path(args.run_dir)
    wanted = units(pins)
    if args.only:
        only = [c.strip() for c in args.only.split(",") if c.strip()]
        unknown = sorted(set(only) - set(wanted))
        if unknown:
            raise SystemExit(f"not reference units: {unknown}")
        wanted = [c for c in wanted if c in only]
    todo = []
    for citation in wanted:
        slug = unit_slug(citation)
        if (run_dir / "attempts" / slug / "timing.json").exists():
            continue
        root = run_dir / "attempts-infra"
        tries = (
            len([d for d in root.iterdir() if _numbered(d.name, slug)])
            if root.exists()
            else 0
        )
        if tries > args.max_infra_retries:  # 1 first try + N retries
            print(f"skip {citation}: {tries} infra attempts", flush=True)
            continue
        todo.append(citation)
    print(
        json.dumps({"run_id": frozen["run_id"], "todo": len(todo), **guard}), flush=True
    )
    if args.preflight:
        return 0
    stop = threading.Event()

    def one(citation: str) -> None:
        if stop.is_set() or ABORT.is_set():
            return
        try:
            if current_state(args, pins) != frozen["state"]:
                raise SystemExit("refusing: inputs changed during the run")
            # A queue that starts during the run stops new attempts unless the
            # run shares the login at concurrency 1-2.
            live = queue_check(args)
            subscription_check(args)
        except SystemExit as exc:
            print(f"stop before {citation}: {exc}", flush=True)
            stop.set()
            return
        if args.deadline is not None and args.deadline - time.time() < args.min_start:
            print(f"stop before {citation}: window deadline near", flush=True)
            stop.set()
            return
        try:
            timing = run_attempt(args, pins, frozen, citation, live)
        except BaseException as exc:  # noqa: BLE001 - stop the run on any failure
            print(f"stop at {citation}: {type(exc).__name__}: {exc}", flush=True)
            stop.set()
            return
        if timing is None:
            reason = (
                "stopped by a signal"
                if ABORT.is_set()
                else "cut by the window deadline"
            )
            print(f"{citation}: {reason} (moved aside)", flush=True)
            stop.set()
            return
        print(
            f"{citation} rc={timing['exit_code']} wall={timing['wall_s']:.0f}s "
            f"calls={timing['model_calls']} signals={timing['rate_auth_signals']}",
            flush=True,
        )
        if timing["rate_auth_signals"]:
            stop.set()

    for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(signum, stop_live_attempts)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(one, todo))
    if ABORT.is_set():
        stop.set()
    report = status(run_dir, pins)
    print(json.dumps(report), flush=True)
    if stop.is_set():
        print("stopped early; rerun the same command later to resume", flush=True)
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare-policy", help="make the pinned local policy commit")
    prep.add_argument("--repo", required=True)
    run = sub.add_parser("run", help="run (or resume) the reference set on one runtime")
    run.add_argument("--runtime", required=True)
    run.add_argument("--run-dir", required=True)
    run.add_argument("--corpus", required=True)
    run.add_argument("--engine", required=True)
    run.add_argument("--policy-repo", required=True)
    run.add_argument("--queue-dir")
    run.add_argument("--concurrency", type=int, default=1)
    run.add_argument("--share-login", action="store_true")
    run.add_argument("--only", help="comma-separated reference citations")
    run.add_argument("--max-infra-retries", type=int, default=2)
    run.add_argument(
        "--tmp-root",
        default=str(Path(tempfile.gettempdir()) / "axiom-eb-reference"),
        help="parent of each attempt's TMPDIR (must be outside any git repository)",
    )
    run.add_argument(
        "--deadline",
        type=float,
        help="epoch seconds: end of the run window; no attempt starts later than "
        "--min-start seconds before it, and an attempt still running at the "
        "deadline is stopped and moved aside (not a measurement)",
    )
    run.add_argument("--min-start", type=float, default=300.0)
    run.add_argument(
        "--preflight",
        action="store_true",
        help="check pins, freeze and the queue guard; start no attempt",
    )
    stat = sub.add_parser("status", help="units done, pending and infra attempts")
    stat.add_argument("--run-dir", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare-policy":
        prepare_policy(Path(args.repo), load_pins())
        return 0
    if args.command == "status":
        print(json.dumps(status(Path(args.run_dir), load_pins())))
        return 0
    return cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
