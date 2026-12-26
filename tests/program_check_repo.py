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
from axiom_encode.program_check.change import Change
from tests.eval_evidence_fixtures import (
    TEST_APPLY_PRIVATE_KEY_B64,
    TEST_APPLY_PUBLIC_KEY_B64,
)
from tests.signing_broker_fixtures import SigningBrokerFixture

SNAP = "programs/us-zz/snap/fy-2026.yaml"
TANF = "programs/us-zz/tanf/fy-2026.yaml"
RECORD = "programs/us-zz/snap/fy-2026.years.json"
CHAPTER = "programs/us/us-tariff-schedule/ch01.yaml"
CHAPTER_RULES = "us/policies/cbp/us-tariff-schedule/generated/ch01/ch01.yaml"
SERIES = ".axiom/dated-rule-series.json"
YEARS_SCRIPT = "tools/extend_program_years.py"
CHAPTER_SCRIPT = "tools/generate_schedule_compositions.py"
RESIDENCE = "us/regulations/7-cfr/273/3.yaml"
PAGE = "us-zz/policies/manual/page-1.yaml"
OLD_PLACE = "us-mo/manual/old/block-1.yaml"
BROKER = SigningBrokerFixture(
    apply_private_key=TEST_APPLY_PRIVATE_KEY_B64,
    apply_public_key=TEST_APPLY_PUBLIC_KEY_B64,
)

#: Adds one line to a program and a record that names the commit, as the real one.
YEARS = """
import argparse, json, subprocess
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("specs", nargs="*")
parser.add_argument("--join", nargs=2, action="append", default=[])
for name in ("--main", "--root", "--out"):
    parser.add_argument(name)
args = parser.parse_args()


def text(path):
    place = f"{args.main}:{path}"
    line = ["git", "-C", args.root, "show", place]
    return subprocess.run(line, capture_output=True, text=True, check=True).stdout


def write(path, content):
    file = Path(args.out, path)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content)


for spec in args.specs:
    if "2027" in text(spec):
        raise SystemExit("error: nothing to add")
    line = "  - policies/amounts-2026\\n"
    write(spec, text(spec).replace(line, line + line.replace("2026", "2027")))
    write(spec.replace(".yaml", ".years.json"), json.dumps({"main": args.main}))
if args.join:
    series = json.loads(text(".axiom/dated-rule-series.json"))
    for old, new in args.join:
        periods = [{"modules": [old]}, {"modules": [new]}]
        series["series"].append({"id": f"{old} {new}", "periods": periods})
    write(".axiom/dated-rule-series.json", json.dumps(series))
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
    "us/policies/amounts-2026.yaml": rules("allotment"),
    RESIDENCE: rules("lives_here", **MARK),
    PAGE: rules("poor", imports=("us:regulations/7-cfr/273/3",)),
    OLD_PLACE: rules("old"),
}


class RulesRepo:
    """``main`` is a branch; ``change`` makes the commit that would be the next."""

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
        head = self.commit()
        return refusals(Change(self.root, head, "refs/heads/main"), key)

    def placed(self, path: str, mode: str = "100644", oid: str = "") -> list[str]:
        """As ``refused``, for an entry that a folder on this disk may not hold."""
        self.git("switch", "-q", "--detach")
        oid = oid or self.git("rev-parse", f"HEAD:{PAGE}")
        self.git("update-index", "--add", "--cacheinfo", f"{mode},{oid},{path}")
        self.git("commit", "-q", "-m", "placed")
        change = Change(self.root, "HEAD", "refs/heads/main")
        return refusals(change, TEST_APPLY_PUBLIC_KEY_B64)

    def land(self) -> None:
        """What was changed becomes main."""
        self.git("branch", "-f", "main", "HEAD")
        self.git("switch", "-q", "main")
