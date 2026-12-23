"""No test may start a real model program.

The reviewer and encoder code starts `codex` or `claude` when it finds one. On a
developer's machine that would run a real model on the signed-in account, and the
result of the test would depend on its answer. So a start is refused unless the
program is a stand-in that a test wrote to a temporary folder. The refusal looks
like a program that isn't installed, and `tests/conftest.py` then fails the test
by name, because the code under test may handle the error.

An audit hook sees every `subprocess` call of this process. It doesn't see what a
child process or a shell command starts.
"""

import os
import shutil
import sys
import tempfile
from pathlib import Path

MODEL_PROGRAMS = frozenset({"claude", "codex"})

_refused: list[str] = []
_installed = False


def _is_stand_in(program: str, search_path: str) -> bool:
    """Whether the start would run a file from a temporary folder."""
    if os.sep in program:
        found = program
    else:
        found = shutil.which(program, path=search_path)
    if found is None:
        return False
    return Path(found).resolve().is_relative_to(Path(tempfile.gettempdir()).resolve())


def _refuse_model_programs(event, arguments):
    # `arguments` holds the environment of the start, which no traceback may print.
    __tracebackhide__ = True
    if event != "subprocess.Popen":
        return
    program, _arguments, _folder, environment = arguments
    program = os.fsdecode(program)
    if os.path.basename(program) not in MODEL_PROGRAMS:
        return
    variables = os.environ if environment is None else environment
    if _is_stand_in(program, variables.get("PATH", os.defpath)):
        return
    _refused.append(program)
    raise FileNotFoundError(
        f"tests may not start the real `{program}`; give the test a stand-in"
    )


def install() -> None:
    """Add the hook once: Python can't take an audit hook away again."""
    global _installed
    if not _installed:
        sys.addaudithook(_refuse_model_programs)
        _installed = True


def take_refused() -> list[str]:
    """The programs refused since the last call."""
    refused = _refused[:]
    _refused.clear()
    return refused
