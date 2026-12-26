"""Main's own scripts: what they say about later years, what they write for a chapter.

A script comes from main, never from the change, and runs from an empty folder with
an environment of its own. It reads the commits that it is given.
"""

from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from axiom_encode.program_check.change import Change, CheckError

YEARS_SCRIPT = "tools/extend_program_years.py"
CHAPTER_SCRIPT = "tools/generate_schedule_compositions.py"
TIMEOUT_SECONDS = 600
_TOOL = re.compile(r"tools/.+\.py")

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
    if change.main.read(script) is None:
        raise CheckError(f"main has no {script}")
    for path in filter(_TOOL.fullmatch, change.main.entries):
        file = folder / "main" / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_bytes(change.main.read(path) or b"")
    place = str(folder / "main" / script)
    line = [place if arg == "{script}" else arg for arg in args]
    path = os.environ.get("PATH", "")
    try:
        ran = subprocess.run(
            [sys.executable, "-I", "-B", *line],
            input=data,
            capture_output=True,
            text=True,
            cwd=folder,
            env={"PATH": path, "HOME": str(folder), "LC_ALL": "C.UTF-8"},
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise CheckError(f"{script} didn't finish") from None
    if ran.returncode:
        said = ran.stderr.strip().splitlines() or ["failed"]
        raise CheckError(f"{script} says: {said[-1]}")
    return ran.stdout


def years_check(change: Change, before: str, after: str) -> list[str]:
    """What main's script for later years has against the step between two commits."""
    with tempfile.TemporaryDirectory() as name:
        root = str(change.root.resolve())
        args = ["{script}", "--root", root, "--check", before, after]
        said = _run(change, YEARS_SCRIPT, Path(name).resolve(), args)
    try:
        found = json.loads(said)
    except ValueError:
        found = None
    if not isinstance(found, list) or not all(isinstance(f, str) for f in found):
        raise CheckError(f"{YEARS_SCRIPT} --check gave no list")
    return found


def chapters(change: Change, imports: Mapping[str, Sequence[str]]) -> dict[str, bytes]:
    """The program file of each chapter, from the imports of the chapter's rule file."""
    with tempfile.TemporaryDirectory() as name:
        asked = json.dumps(
            {chapter: list(targets) for chapter, targets in imports.items()}
        )
        args = ["-c", _CHAPTERS, "{script}"]
        said = _run(change, CHAPTER_SCRIPT, Path(name).resolve(), args, asked)
        return {ch: base64.b64decode(text) for ch, text in json.loads(said).items()}
