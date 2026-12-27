"""EncodeBench reference set: one verification-only local encode, logged.

Usage: <runtime>/python/bin/python3.13 -I wrapper.py -- encode <citation> [args]

Runs the installed runtime's own ``axiom-encode encode`` in its built-in
verification-only mode (the caller passes the public keys of the runtime's
trust roots). It changes nothing in the encoder: no retry setting, no prompt,
no validator. It only observes:

* ``EB_LOG=<dir>``: ``calls.json`` (one entry per model call, with any
  error), ``raw/response-N.txt`` (model text before any cleanup), and
  ``eval-results.json`` (every ``EvalResult`` the encode built, in producer
  order; the last one is the result), written at exit.

Refused: ``--apply``; provider, sync, signing or CI names in the environment.
"""

import atexit
import dataclasses
import json
import os
import sys
import time
from pathlib import Path

_REFUSED_PREFIXES = ("OPENAI_", "ANTHROPIC_", "R2_", "AWS_")
_REFUSED_NAMES = ("CI", "GITHUB_ACTIONS", "CODEX_HOME")
bad = [
    k
    for k in os.environ
    if k.endswith(("_API_KEY", "_TOKEN"))
    or k.startswith(_REFUSED_PREFIXES)
    or "SUPABASE" in k
    or k in _REFUSED_NAMES
]
if bad:
    sys.exit(f"refusing: credential or CI names in the environment: {sorted(bad)}")
if any(a == "--apply" or a.startswith("--apply=") for a in sys.argv):
    sys.exit("refusing: --apply")
if len(sys.argv) < 3 or sys.argv[1] != "--" or sys.argv[2] != "encode":
    sys.exit(__doc__)

from axiom_encode import cli  # noqa: E402
from axiom_encode.harness import evals  # noqa: E402

log_dir = os.environ.get("EB_LOG")
_calls: list[dict] = []
_results: list = []


def _save(rel: str, text: str) -> None:
    if not log_dir:
        return
    try:
        path = Path(log_dir, rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    except OSError as exc:  # observation must never break a run
        print(f"reference log failed: {exc}", file=sys.stderr)


_orig_run = evals._run_prompt_eval


def _observed_run(*args, **kwargs):
    index = len(_calls) + 1
    _calls.append({"call": index, "started": time.time()})
    _save("calls.json", json.dumps(_calls))
    response = _orig_run(*args, **kwargs)
    raw = getattr(response, "text", None)
    _calls[-1].update(
        returned=True,
        ended=time.time(),
        text_chars=len(raw) if isinstance(raw, str) else None,
        timed_out=bool(getattr(response, "timed_out", False)),
        error=(getattr(response, "error", None) or None),
    )
    _save("calls.json", json.dumps(_calls))
    if isinstance(raw, str):
        _save(f"raw/response-{index}.txt", raw)
    return response


_orig_result_init = evals.EvalResult.__init__


def _capturing_init(self, *args, **kwargs):
    _orig_result_init(self, *args, **kwargs)
    _results.append(self)


def _dump_results() -> None:
    rows = []
    for result in _results:
        try:
            rows.append(dataclasses.asdict(result))
        except (TypeError, ValueError) as exc:
            rows.append({"_asdict_error": repr(exc)})
    _save("eval-results.json", json.dumps(rows, indent=1, default=str))


evals.EvalResult.__init__ = _capturing_init
evals._run_prompt_eval = _observed_run
atexit.register(_dump_results)
sys.argv = ["axiom-encode", *sys.argv[2:]]
sys.exit(cli.main() or 0)
