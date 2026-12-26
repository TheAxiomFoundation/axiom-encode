"""What main's own scripts write: a program's later year, a tariff chapter.

A script comes from main, never from the change, and runs from an empty folder with
an environment of its own. It reads the commit that it is given.
"""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from axiom_encode.program_check.change import Change, CheckError

YEARS_SCRIPT = "tools/extend_program_years.py"
CHAPTER_SCRIPT = "tools/generate_schedule_compositions.py"
TIMEOUT_SECONDS = 600

# The generator reads the tables too. Only its text for the program files is
# needed here, and that depends on the chapter and the imports of its rule file.
_CHAPTERS = """
import base64, importlib.util, json, sys

spec = importlib.util.spec_from_file_location("generator", sys.argv[1])
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)
written = {}
for chapter, imports in json.load(sys.stdin).items():
    if chapter in generator.EXPECTED_CHAPTERS:
        has_rate = chapter not in generator.CHAPTER_99_WITHOUT_COLUMN2_RATE
        text = generator.program_spec(chapter, imports, has_rate)
        written[chapter] = base64.b64encode(text).decode()
json.dump(written, sys.stdout)
"""


def _run(
    change: Change, script: str, folder: Path, args: Sequence[str], data: str = ""
) -> str:
    """Run main's ``script`` with ``args``; ``{script}`` stands for its path."""
    tools = [
        p for p in change.main.entries if p.startswith("tools/") and p.endswith(".py")
    ]
    if change.main.read(script) is None:
        raise CheckError(f"main has no {script}")
    change.main.fetch(tools)
    for path in tools:
        file = folder / "main" / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(change.main.read(path) or b"")
    place = str(folder / "main" / script)
    ran = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            *(place if arg == "{script}" else arg for arg in args),
        ],
        input=data,
        capture_output=True,
        text=True,
        cwd=folder,
        env={
            "PATH": os.environ.get("PATH", ""),
            "HOME": str(folder),
            "LC_ALL": "C.UTF-8",
        },
        timeout=TIMEOUT_SECONDS,
        check=False,
    )
    if ran.returncode:
        said = ran.stderr.strip().splitlines() or ["failed"]
        raise CheckError(f"{script} says: {said[-1]}")
    return ran.stdout


def later_years(
    change: Change,
    commit: str,
    programs: Sequence[str],
    pairs: Sequence[tuple[str, str]],
) -> dict[str, bytes]:
    """The files that the script for later years writes when it reads ``commit``."""
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name).resolve()
        out = folder / "out"
        joins = [word for pair in pairs for word in ("--join", *pair)]
        args = [
            "{script}",
            *programs,
            "--main",
            commit,
            "--root",
            str(change.root.resolve()),
        ]
        _run(change, YEARS_SCRIPT, folder, [*args, "--out", str(out), *joins])
        return {
            file.relative_to(out).as_posix(): file.read_bytes()
            for file in out.rglob("*")
            if file.is_file()
        }


def chapters(change: Change, imports: Mapping[str, Sequence[str]]) -> dict[str, bytes]:
    """The program file of each chapter, from the imports of the chapter's rule file."""
    with tempfile.TemporaryDirectory() as name:
        asked = json.dumps(
            {chapter: list(targets) for chapter, targets in imports.items()}
        )
        args = ["-c", _CHAPTERS, "{script}"]
        said = _run(change, CHAPTER_SCRIPT, Path(name).resolve(), args, asked)
        return {ch: base64.b64decode(text) for ch, text in json.loads(said).items()}
