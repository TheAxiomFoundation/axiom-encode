"""A small made-up rules repository for the tests of the program check."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

import yaml

from axiom_encode import cli
from axiom_encode.program_check.__main__ import refusals
from axiom_encode.program_check.change import changes
from tests.eval_evidence_fixtures import (
    TEST_APPLY_PRIVATE_KEY_B64,
    TEST_APPLY_PUBLIC_KEY_B64,
)
from tests.signing_broker_fixtures import SigningBrokerFixture

SNAP = "programs/us-zz/snap/fy-2026.yaml"
TANF = "programs/us-zz/tanf/fy-2026.yaml"
RECORD = ".axiom/program-years/us-zz/snap/fy-2026.json"
CHAPTER = "programs/us/us-tariff-schedule/ch01.yaml"
CHAPTER_RULES = "us/policies/cbp/us-tariff-schedule/generated/ch01/ch01.yaml"
SERIES = ".axiom/dated-rule-series.json"
YEARS_SCRIPT = "tools/extend_program_years.py"
CHAPTER_SCRIPT = "tools/generate_schedule_compositions.py"
AMOUNTS = "us/policies/amounts-2026.yaml"
RESIDENCE = "us/regulations/7-cfr/273/3.yaml"
PAGE = "us-zz/policies/manual/page-1.yaml"
OLD_PLACE = "us-mo/manual/old/block-1.yaml"
BROKER = SigningBrokerFixture(
    apply_private_key=TEST_APPLY_PRIVATE_KEY_B64,
    apply_public_key=TEST_APPLY_PUBLIC_KEY_B64,
)

#: What the real script does, in small. A later year is one more line in the program
#: and a record that names the commit and holds the amounts that were read there.
YEARS = """
import argparse, json, subprocess

parser = argparse.ArgumentParser()
parser.add_argument("--root")
parser.add_argument("--check", nargs=2)
args = parser.parse_args()
base, head = args.check
RECORDS = ".axiom/program-years/"
SERIES = ".axiom/dated-rule-series.json"
AMOUNTS = "us/policies/amounts-2026.yaml"


def git(*words):
    line = ["git", "-C", args.root, *words]
    ran = subprocess.run(line, capture_output=True, text=True)
    return None if ran.returncode else ran.stdout


def text(commit, path):
    return git("show", f"{commit}:{path}")


def later(commit, program):
    new, line = text(commit, program), "  - policies/amounts-2026\\n"
    if "2027" not in new:
        new = new.replace(line, line + line.replace("2026", "2027"))
    return new, json.dumps({"commit": commit, "amounts": text(commit, AMOUNTS)})


def problem(program, record):
    try:
        commit = json.loads(text(head, record))["commit"]
    except (TypeError, ValueError, KeyError):
        return "no record"
    if git("merge-base", "--is-ancestor", commit, head) is None:
        return "its commit isn't here"
    if text(commit, program) != text(base, program):
        return "main has another version"
    if (text(head, program), text(head, record)) != later(commit, program):
        return "the script writes something else"


found = []
changed = git("diff", "--name-only", "--no-renames", base, head).split()
programs = {path for path in changed if path.startswith("programs/")}
for path in changed:
    if path.startswith(RECORDS):
        programs.add(path.replace(RECORDS, "programs/").replace(".json", ".yaml"))
if programs and any(path.startswith("tools/") for path in changed):
    found.append("tools/ changes together with a program file")
for program in sorted(programs):
    record = program.replace("programs/", RECORDS).replace(".yaml", ".json")
    if said := problem(program, record):
        found.append(f"{program}: {said}")
if SERIES in changed and text(head, SERIES) != '{"series": ["right"]}':
    found.append(f"{SERIES}: the script writes something else")
for record in git("ls-tree", "-r", "--name-only", head, RECORDS).split():
    if json.loads(text(head, record))["amounts"] != text(head, AMOUNTS):
        moved = f"(changed since the record: {AMOUNTS})"
        found.append(f"{record}: doesn't fit the rule files {moved}")
print(json.dumps(found))
"""

CHAPTERS = """
EXPECTED_CHAPTERS = ("01", "02")
CHAPTER_99_WITHOUT_COLUMN2_RATE = {"99a"}


def program_spec(chapter, imports, has_rate):
    scope = "".join(f"  - {target}\\n" for target in imports)
    return f"program: us/ch{chapter}\\noutputs: [duty]\\nscope:\\n{scope}".encode()
"""


def program(name: str, *conditions: str) -> str:
    document = {
        "program": f"us-zz/{name}",
        "period": "2026-01",
        "outputs": [f"{name}_benefit"],
        "scope": {
            "federal": ["policies/amounts-2026", "regulations/7-cfr/273/3"],
            "state": ["policies/manual/page-1"],
        },
        "transformations": [
            {"name": "eligible", "pattern": "all_of", "conditions": list(conditions)}
        ],
    }
    return yaml.safe_dump(document, sort_keys=False, indent=2)


def rules(*names: str, imports: tuple[str, ...] = (), **metadata) -> str:
    """Rule files with one rule for each name; ``metadata`` goes to the first."""
    found = [{"name": name, "versions": [{"formula": "1"}]} for name in names]
    if metadata:
        found[0]["metadata"] = metadata
    document = {"format": "rulespec/v1", "imports": list(imports), "rules": found}
    return yaml.safe_dump(document, sort_keys=False)


MARK = {"requirement": {"benefit": "snap", "puts_out": "household", "quote": "x"}}


def record(files: dict[str, str], *, broker=BROKER, **other) -> str:
    """A signed record of an encoder run for these files."""
    payload = {
        "schema_version": cli.APPLIED_ENCODING_MANIFEST_SCHEMA,
        "tool": cli.APPLIED_ENCODING_MODEL_TOOL,
        "backend": "codex",
        "applied_files": [
            {"path": path, "sha256": hashlib.sha256(text.encode()).hexdigest()}
            for path, text in files.items()
        ],
        **other,
    }
    if broker:
        cli._sign_applied_encoding_manifest(payload, broker)
    return json.dumps(payload)


def record_path(path: str) -> str:
    return f".axiom/encoding-manifests/{path.removesuffix('.yaml')}.json"


FIRST = {
    "README.md": "Rules\n",
    ".github/workflows/checks.yml": "on: pull_request\n",
    ".axiom/workflow-toolchain.toml": 'axiom_encode_ref = "1"\n',
    SERIES: '{"series": []}',
    YEARS_SCRIPT: YEARS,
    CHAPTER_SCRIPT: CHAPTERS,
    SNAP: program("snap", "lives_here", "somebody"),
    TANF: program("tanf", "poor"),
    CHAPTER: "program: us/ch01\noutputs: [duty]\nscope:\n  - us:policies/table\n",
    CHAPTER_RULES: rules("duty", imports=("us:policies/table",)),
    AMOUNTS: rules("allotment"),
    RESIDENCE: rules("lives_here", **MARK),
    PAGE: rules("poor", imports=("us:regulations/7-cfr/273/3",)),
    OLD_PLACE: rules("old"),
}


class RulesRepo:
    """``main`` is a branch; ``refused`` asks about a pull request into it."""

    def __init__(self, root: Path, template: RulesRepo | None = None) -> None:
        self.root = root
        if template:
            shutil.copytree(template.root, root, symlinks=True)
            return
        root.mkdir(parents=True)
        self.git("init", "-q", "-b", "main")
        for name, value in (("user.name", "t"), ("user.email", "t@example.org")):
            self.git("config", name, value)
        self.write(FIRST)
        self.commit("first")
        self.write({SNAP: program("snap", "lives_here", "poor")})
        self.commit("one more test")

    def git(self, *args: str) -> str:
        line = ["git", "-C", str(self.root), *args]
        ran = subprocess.run(line, capture_output=True, text=True, check=True)
        return ran.stdout.strip()

    def write(self, files: dict[str, str | None]) -> None:
        for path, text in files.items():
            file = self.root / path
            if text is None:
                file.unlink()
                continue
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)

    def read(self, path: str) -> str:
        return (self.root / path).read_text()

    def commit(self, message: str = "change") -> str:
        self.git("add", "-A")
        self.git("commit", "-q", "--allow-empty", "-m", message)
        return self.git("rev-parse", "HEAD")

    def signed(self, files: dict[str, str], **other) -> None:
        """Write rule files, each with its own signed record."""
        for path, text in files.items():
            self.write({path: text, record_path(path): record({path: text}, **other)})

    def show(self, commit: str, path: str) -> str:
        line = ["git", "-C", str(self.root), "show", f"{commit}:{path}"]
        return subprocess.run(line, capture_output=True, text=True, check=True).stdout

    def later_year(self, name: str = "snap", commit: str = "main") -> None:
        """Write what the script writes for this program from ``commit``."""
        commit = self.git("rev-parse", commit)
        path, line = f"us-zz/{name}/fy-2026", "  - policies/amounts-2026\n"
        program = self.show(commit, f"programs/{path}.yaml")
        if "2027" not in program:
            program = program.replace(line, line + line.replace("2026", "2027"))
        made = {"commit": commit, "amounts": self.show(commit, AMOUNTS)}
        self.write({f"programs/{path}.yaml": program})
        self.write({f".axiom/program-years/{path}.json": json.dumps(made)})

    def merged(self, into: str = "main") -> str:
        """GitHub's merge of HEAD, which has all of ``into`` already."""
        parents = ("-p", into, "-p", "HEAD")
        return self.git("commit-tree", "HEAD^{tree}", *parents, "-m", "merge")

    def check(
        self, head: str, key: str | None = TEST_APPLY_PUBLIC_KEY_B64
    ) -> list[str]:
        steps = changes(self.root, head, "refs/heads/main")
        return [point for step in steps for point in refusals(step, key)]

    def refused(
        self,
        edit: dict[str, str | None] | Callable[[], object] | None = None,
        key: str | None = TEST_APPLY_PUBLIC_KEY_B64,
    ) -> list[str]:
        """What the check says to a pull request that makes this edit."""
        if self.git("rev-parse", "--abbrev-ref", "HEAD") == "main":
            self.git("switch", "-q", "--detach")
        if callable(edit):
            edit()
        elif edit:
            self.write(edit)
        self.commit()
        return self.check(self.merged(), key)

    def placed(self, path: str, mode: str = "100644", oid: str = "") -> list[str]:
        """As ``refused``, for an entry that a folder on this disk may not hold."""
        self.git("switch", "-q", "--detach")
        oid = oid or self.git("rev-parse", f"HEAD:{PAGE}")
        self.git("update-index", "--add", "--cacheinfo", f"{mode},{oid},{path}")
        self.git("commit", "-q", "-m", "placed")
        return self.check(self.merged())

    def again(self) -> None:
        """Start another pull request from main."""
        self.git("switch", "-q", "--detach", "main")

    def land(self) -> None:
        """What was changed becomes main."""
        self.git("branch", "-f", "main", "HEAD")
        self.git("switch", "-q", "main")
