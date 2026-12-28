"""A trial, never merged: one guard of the head out at a time; which tests notice?

Arguments: the checkout, which is changed in copies only. It prints names and counts.
"""

import multiprocessing
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(sys.argv[1]).resolve()
TEST = "tests/test_answered_elsewhere.py"
GUARDS = [
    (
        "CONTROL",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "import calendar",
        "import calendar",
    ),
    (
        "capitals",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "_on_one_line(formula).lower()",
        "_on_one_line(formula)",
    ),
    (
        "the join is a plain rule",
        "src/axiom_encode/harness/answered_elsewhere.py",
        " or not all(_is_plain(rules[name]) for name in joins)",
        "",
    ),
    (
        "brackets round the join",
        "src/axiom_encode/harness/answered_elsewhere.py",
        'r"[ ()]+", " "',
        'r"[ ]+", " "',
    ),
    (
        "way is plain",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "        if not _is_plain(rules[name]):\n            return None\n",
        "",
    ),
    (
        "oracle_inputs asked again",
        "src/axiom_encode/harness/answered_elsewhere.py",
        'if key != "oracle_inputs"}',
        "if key}",
    ),
    (
        "every key with oracle left out",
        "src/axiom_encode/harness/answered_elsewhere.py",
        'if key != "oracle_inputs"}',
        'if "oracle" not in key}',
    ),
    (
        "every other key left out",
        "src/axiom_encode/harness/answered_elsewhere.py",
        'if key != "oracle_inputs"}',
        'if key in ("name","period","input","output","tables")}',
    ),
    (
        "no place in the note",
        "src/axiom_encode/harness/answered_elsewhere.py",
        'citation=row["citation_path"], span=f"{start}:{end}"',
        'citation=row["citation_path"]',
    ),
    (
        "finding keeps its first place",
        "src/axiom_encode/harness/source_completeness.py",
        "if 0 < len(still_open) < len(missing_exception_branches):",
        "if False:",
    ),
    (
        "question as before",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "This file may state the number as a parameter. Does any",
        "Does any",
    ),
    (
        "answers may be no list",
        "src/axiom_encode/harness/reviewed_readings.py",
        "isinstance(answers, list) and all(",
        "all(",
    ),
    (
        "a question may miss",
        "src/axiom_encode/harness/reviewed_readings.py",
        "all(one in answers for one in asked)",
        "any(one in answers for one in asked)",
    ),
    (
        "join",
        "src/axiom_encode/harness/answered_elsewhere.py",
        '        _right(str(by["join"]) in _CASES, "join")\n',
        "",
    ),
    (
        "effect",
        "src/axiom_encode/harness/answered_elsewhere.py",
        '        _right(str(by["effect"]) in ("raises", "lowers"), "effect")\n',
        "",
    ),
    (
        "two items",
        "src/axiom_encode/harness/answered_elsewhere.py",
        '        _right(len(items) > 1, "items")\n',
        "",
    ),
    (
        "mark",
        "src/axiom_encode/harness/answered_elsewhere.py",
        're.fullmatch(r"\\(\\w+\\)", mark) is not None\n                and ',
        "",
    ),
    (
        "item is an address",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "                and _is_address(rule)\n                and rule.startswith(own)\n",
        "",
    ),
    (
        "item in this file",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "                and rule.startswith(own)\n",
        "",
    ),
    (
        "each rule once",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "                and [*items.values()].count(rule) == 1,\n",
        "                ,\n",
    ),
    (
        "result is an address",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "            _is_address(result)\n            and result.startswith(own)\n            and ",
        "            ",
    ),
    (
        "result in this file",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "            and result.startswith(own)\n",
        "",
    ),
    (
        "result is no item",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "            and result not in items.values(),\n",
        "            ,\n",
    ),
    (
        "exactly three fields",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "    if by.keys() != _KEYS:\n",
        "    if by.keys() < _KEYS:\n",
    ),
    (
        "field is a text",
        "src/axiom_encode/harness/answered_elsewhere.py",
        '        _right(isinstance(by[field], str) and by[field].strip(" /"), field)\n',
        "        pass\n",
    ),
    (
        "demand",
        "src/axiom_encode/harness/answered_elsewhere.py",
        '    _right(by["demand"] in _QUESTIONS, "demand")\n',
        "",
    ),
    (
        "output is a name",
        "src/axiom_encode/harness/answered_elsewhere.py",
        '    _right(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", by["output"]) is not None, "output")\n',
        "",
    ),
    (
        "address of the other file",
        "src/axiom_encode/harness/answered_elsewhere.py",
        "        _is_address(address(row))\n        and ",
        "        ",
    ),
    (
        "another file",
        "src/axiom_encode/harness/answered_elsewhere.py",
        '\n        and _module(by["citation_path"]).casefold() != _module(cite).casefold(),',
        ",",
    ),
]


def look(job):
    number, (what, file, old, new) = job
    copy = ROOT.parent / f"copy-{multiprocessing.current_process().name}"
    if not copy.exists():
        for part in ("src", "tests", "scripts", "docs"):
            shutil.copytree(ROOT / part, copy / part)
        shutil.copy(ROOT / "pyproject.toml", copy)
    path = copy / file
    text = (ROOT / file).read_text("utf-8")
    assert text.count(old) == 1, what
    path.write_text(text.replace(old, new), "utf-8")
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-o", "addopts=", "--tb=no", TEST],
        cwd=copy,
        capture_output=True,
        text=True,
        env={
            "PYTHONPATH": "src",
            "PATH": "/usr/bin:/bin",
            "PYTHONDONTWRITEBYTECODE": "1",
        },
    )
    path.write_text(text, "utf-8")
    failed = re.findall(r"^FAILED \S+::(\S+)", run.stdout, re.M)
    last = run.stdout.strip().splitlines()[-1:]
    return number, what, failed, last


if __name__ == "__main__":
    with multiprocessing.get_context("fork").Pool(4) as pool:
        for number, what, failed, last in pool.imap(
            look, enumerate(GUARDS), chunksize=1
        ):
            said = f"noticed by {len(failed)}" if failed else "NOT NOTICED"
            print(f"{number:2} {what:34} {said:14} {last} {failed[:2]}", flush=True)
