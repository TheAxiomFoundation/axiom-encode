"""Fake encoder for runner_parallel tests. It never calls a model and never reads a credential.

A wrapper around fake_encoder.py (unchanged). The parallel runner starts it as
python -I fake_encoder_parallel.py <the full real supervisor command>.

- The scenario and the per-citation call count are RUN-wide (<run root>/fake-scenario.json and
  fake-state.json, under an flock), because the attempts of one unit can run on different workers.
  The run root is the parent of `workers/` (the folder of --db is <run root>/workers/w<i>).
- Each call is recorded in <run root>/fake-par-invocations.jsonl (worker, pid, start and end time,
  --db, --policy-repo-path, --codex-auth-outbox, TMPDIR).
- Like the real supervisor, every call writes the --codex-auth-outbox file. Its content is a made-up
  marker (not a credential), so a test can prove that no runner output holds it.
- Then the chosen behaviour runs. Behaviours of fake_encoder.py are passed on to it (with a one-entry
  scenario in the worker root). Extra behaviours:
    slow=<seconds>     sleep, then "clean"
    capacity           exit 2 with "Selected model is at capacity" (the serial classify() says unknown)
    broker             start a child whose command line holds the test supervisor pattern and
                       "__broker" (like the real supervisor), keep it 3 s, then "clean"
    clean_touch_stop   write <run root>/STOP, then "clean"
"""

import fcntl
import json
import os
import runpy
import subprocess
import sys
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
FAKE = HERE / "fake_encoder.py"
OUTBOX_MARKER = "FAKE-OUTBOX-MARKER-9876543210"  # a made-up string, not a credential


def arg(argv, flag, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


class RunLock:
    def __init__(self, root: Path):
        self.path = root / "fake-state.lock"

    def __enter__(self):
        self.handle = open(self.path, "a+")
        fcntl.flock(self.handle, fcntl.LOCK_EX)
        return self

    def __exit__(self, *exc):
        fcntl.flock(self.handle, fcntl.LOCK_UN)
        self.handle.close()


def record(run_root: Path, entry: dict) -> None:
    with RunLock(run_root):
        with open(run_root / "fake-par-invocations.jsonl", "a") as handle:
            handle.write(json.dumps(entry) + "\n")


def delegate(argv, worker_root: Path, behaviour: str) -> int:
    (worker_root / "fake-scenario.json").write_text(json.dumps({"default": behaviour, "units": {}}))
    (worker_root / "fake-state.json").write_text("{}")
    saved = sys.argv
    sys.argv = [str(FAKE)] + argv
    try:
        runpy.run_path(str(FAKE), run_name="__main__")
        return 0
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
    finally:
        sys.argv = saved


def main() -> int:
    argv = sys.argv[1:]
    encode = argv[argv.index("--") + 1:]
    if "--help" in encode:
        print("usage: axiom-encode encode (fake, parallel wrapper)")
        return 0
    citation = encode[2]
    worker_root = Path(arg(encode, "--db")).parent
    run_root = worker_root.parent.parent
    outbox = arg(argv, "--codex-auth-outbox")
    with RunLock(run_root):
        scenario_path = run_root / "fake-scenario.json"
        scenario = json.loads(scenario_path.read_text()) if scenario_path.is_file() else {}
        state_path = run_root / "fake-state.json"
        state = json.loads(state_path.read_text()) if state_path.is_file() else {}
        call = state.get(citation, 0)
        state[citation] = call + 1
        state_path.write_text(json.dumps(state))
    plan = scenario.get("units", {}).get(citation) or [scenario.get("default", "clean")]
    behaviour = plan[min(call, len(plan) - 1)]
    entry = {"citation": citation, "call": call, "behaviour": behaviour, "worker": worker_root.name,
             "pid": os.getpid(), "pgid": os.getpgrp(), "start": time.time(), "db": arg(encode, "--db"),
             "policy_repo_path": arg(encode, "--policy-repo-path"), "outbox": outbox,
             "tmpdir": os.environ.get("TMPDIR"), "cwd": os.getcwd(),
             "outbox_dir_mode": oct(os.stat(os.path.dirname(outbox)).st_mode & 0o777) if outbox else None,
             "tmpdir_mode": (oct(os.stat(os.environ["TMPDIR"]).st_mode & 0o777)
                             if os.path.isdir(os.environ.get("TMPDIR", "")) else None)}
    record(run_root, dict(entry, event="start"))
    if outbox:  # the real supervisor publishes a refreshed login here after every run
        Path(outbox).write_text(json.dumps({"tokens": {"access_token": OUTBOX_MARKER}}))
        os.chmod(outbox, 0o600)
    broker = None
    if behaviour.startswith("slow="):
        time.sleep(float(behaviour.split("=", 1)[1]))
        behaviour = "clean"
    elif behaviour == "broker":
        pattern = scenario.get("broker_pattern", "fake-supervisor-pattern")
        broker = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(30)", pattern, "__broker"])
        with RunLock(run_root):
            with open(run_root / "fake-broker-pids.txt", "a") as handle:
                handle.write(f"{broker.pid}\n")
        time.sleep(3)
        behaviour = "clean"
    elif behaviour == "clean_touch_stop":
        (run_root / "STOP").write_text("stop requested by the fake encoder\n")
        behaviour = "clean"
    if behaviour == "capacity":
        model = arg(encode, "--model")
        print(f"Output root: {arg(encode, '--output')}")
        print(f"Runner: codex:{model}")
        print("")
        print(f"{citation} [codex-{model}]")
        print("  success=False duration_ms=10 cost_est=unknown")
        print("  error=Selected model is at capacity. Please try a different model.")
        print(f"  run_id={uuid.uuid4().hex[:8]}")
        print("signing supervisor: trusted generation failed: exit status 1")
        rc = 2
    else:
        rc = delegate(argv, worker_root, behaviour)
    if broker is not None:
        broker.kill()
        broker.wait()
    record(run_root, dict(entry, event="end", end=time.time(), rc=rc))
    return rc


if __name__ == "__main__":
    sys.exit(main())
