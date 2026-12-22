"""Replay recorded Codex commands with and without the permission profile.

For each recorded trace in a local queue runs folder, take every completed
``command_execution`` item and run its command in the recorded workspace twice
under the trusted Codex binary's sandbox: (a) ``read-only`` alone, as the eval
runner did when it recorded the trace, and (b) the eval runner's own sandbox
arguments now (``codex_eval_sandbox_args``: mode plus profile). A command breaks when (b) differs from
(a) in exit code or output. Both runs read the same workspace now, so changes
since the recording cancel out; the baseline exit is also compared with the
recorded one.

The worker environment is rebuilt as the signing supervisor builds it
(``cleanChildEnvironment``): PATH is the trusted Python's ``bin`` folder and
HOME is the trusted Python runtime.

Limits: ``codex sandbox`` runs the command without a model turn, so a shell
snapshot is not sourced; the backend's ``workspace-write`` path is not in the
recorded traces (tests/test_codex_permission_profile.py covers it end to end).

Usage:
  uv run python scripts/replay_codex_commands_under_profile.py \\
      /opt/axiom-verification-<v>/bin/codex ~/axiom-encode-bulk/runs out.jsonl \\
      --codex-home <empty folder> [--runs-glob 'q3[0-9][0-9]-*'] [--limit N]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from axiom_encode.harness.evals import codex_eval_sandbox_args

_TRACE_GLOB = "workers/*/units/*/attempt-*/generated/traces/*/*.json"
_DENIED = "Operation not permitted"


def recorded_commands(runs: Path, runs_glob: str) -> Iterator[tuple[str, Path, dict]]:
    for trace in sorted(glob.glob(str(runs / runs_glob / _TRACE_GLOB))):
        trace_path = Path(trace)
        runner, unit = trace_path.parent.name, trace_path.stem
        workspace = (
            trace_path.parents[2] / "_eval_workspaces" / runner / unit / "workspace"
        )
        payload = json.loads(trace_path.read_text())
        for event in payload.get("events") or []:
            item = event.get("item") or {}
            if (
                event.get("type") == "item.completed"
                and item.get("type") == "command_execution"
            ):
                yield trace, workspace, item


def shell_body(command: str) -> str:
    """The script inside ``/bin/zsh -lc '<script>'``, unquoted by zsh itself."""
    for prefix in ("/bin/zsh -lc ", "/bin/bash -lc "):
        if command.startswith(prefix):
            inner = command[len(prefix) :]
            if len(inner) >= 2 and inner[0] == inner[-1] and inner[0] in "'\"":
                return subprocess.run(
                    ["/bin/zsh", "-c", f"print -r -- {inner}"],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout[:-1]
            return inner
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("codex", help="trusted Codex binary (0.159+)")
    parser.add_argument("runs", type=Path, help="local queue runs folder")
    parser.add_argument("out", type=Path, help="JSONL record of every command")
    parser.add_argument("--codex-home", required=True, help="empty CODEX_HOME")
    parser.add_argument("--runs-glob", default="q3[0-9][0-9]-*")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=2)
    options = parser.parse_args()

    trusted_python = Path(options.codex).resolve().parent.parent / "python"
    worker_env = {
        "PATH": str(trusted_python / "bin"),
        "HOME": str(trusted_python),
        "LANG": "C.UTF-8",
        "TMPDIR": os.environ.get("TMPDIR", "/tmp"),
        "CODEX_HOME": options.codex_home,
    }

    def sandboxed(workspace: Path, script: str, sandbox: list[str]):
        argv = [options.codex, "sandbox", *sandbox, "--", "/bin/zsh", "-lc", script]
        try:
            done = subprocess.run(
                argv,
                cwd=workspace,
                env=worker_env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=60,
            )
        except subprocess.TimeoutExpired:
            return "timeout", ""
        return done.returncode, done.stdout + done.stderr

    def replay(entry: tuple[str, Path, dict]) -> dict:
        trace, workspace, item = entry
        record = {
            "trace": trace,
            "command": item.get("command"),
            "recorded_exit": item.get("exit_code"),
        }
        if not workspace.is_dir():
            return record | {"skipped": "workspace missing"}
        script = shell_body(item.get("command") or "")
        profile = codex_eval_sandbox_args(
            workspace,
            Path(options.codex_home),
            codex_executable=options.codex,
        )
        base_exit, base_out = sandboxed(
            workspace, script, ["-c", 'sandbox_mode="read-only"']
        )
        profile_exit, profile_out = sandboxed(workspace, script, profile)
        record |= {
            "base_exit": base_exit,
            "profile_exit": profile_exit,
            "same": base_exit == profile_exit and base_out == profile_out,
            "denied": _DENIED in profile_out and _DENIED not in base_out,
        }
        if not record["same"]:
            record |= {"base_tail": base_out[-300:], "profile_tail": profile_out[-300:]}
        return record

    items = list(recorded_commands(options.runs, options.runs_glob))
    if options.limit:
        items = items[: options.limit]
    with ThreadPoolExecutor(options.workers) as pool:
        rows = list(pool.map(replay, items))
    options.out.write_text("".join(json.dumps(row) + "\n" for row in rows))
    ran = [row for row in rows if "skipped" not in row]
    summary = {
        "commands": len(rows),
        "replayed": len(ran),
        "skipped": len(rows) - len(ran),
        "baseline_exit_matches_recorded": sum(
            row["base_exit"] == row["recorded_exit"] for row in ran
        ),
        "identical": sum(row["same"] for row in ran),
        "different": sum(not row["same"] for row in ran),
        "denied_only_with_profile": sum(row["denied"] for row in ran),
    }
    print(json.dumps(summary, indent=2))
    return 0 if summary["different"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
