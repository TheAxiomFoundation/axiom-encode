"""Engine cases: the index, the bundle and the result of a case.

Modules and cases are invented, and a small function takes the place of the engine.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import encodebench_cli
from axiom_encode.harness import encodebench_engine_cases as ec
from axiom_encode.yaml_serialization import safe_dump_yaml

INDEX = Path(__file__).resolve().parents[1] / "benchmarks/encodebench_engine_cases.yaml"
FILE = "us-xx/policies/m/page-1.yaml"


def _sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _module(amount) -> str:
    return safe_dump_yaml({"format": "rulespec/v1", "amount": amount})


@pytest.fixture
def world(tmp_path):
    """A policy repository with a wrong and a cured module, a bundle and an index."""
    repo = tmp_path / "rulespec-us"
    (repo / FILE).parent.mkdir(parents=True)

    def git(*words):
        who = ("-c", "user.name=x", "-c", "user.email=x@example.org")
        run = ["git", "-C", str(repo), *who, *words]
        return subprocess.run(run, check=True, capture_output=True, text=True).stdout

    def land(text):
        (repo / FILE).write_text(text)
        git("add", "-A")
        git("commit", "-q", "-m", "x")
        return git("rev-parse", "HEAD").strip()

    git("init", "-q")
    wrong = land(_module(155))

    class World:
        commit = wrong
        bundle = tmp_path / "bundle"
        index = tmp_path / "index.yaml"

        def __init__(self):
            self.repo, self.land, self.git = repo, land, git
            self.write()

        def write(self, body=None, **over):
            self.bundle.mkdir(exist_ok=True)
            case = {
                "period": "2026-01",
                "inputs": {"earned": 600},
                "answers": [200],
                "module_answer": "155",
                "quote": "words of the text",
                "place": "page 1",
                **(body or {}),
            }
            raw = json.dumps(case).encode()
            (self.bundle / "case-1.json").write_bytes(raw)
            self.entry = {
                "id": "case-1",
                "file": FILE,
                "output": "countable_income",
                "status": "known_open",
                "inputs": {
                    "case_sha256": _sha(raw),
                    "module_sha256": _sha(_module(155).encode()),
                    "policy_commit": wrong,
                },
                "labels": {"from": "readers", "people": 2, "read_on": "2026-12-24"},
                **over,
            }
            self.save(self.entry)

        def save(self, *cases):
            data = {"schema": ec.INDEX_SCHEMA, "cases": list(cases)}
            self.index.write_text(safe_dump_yaml(data))

        def run(self, monkeypatch, capsys, *words, engines=("one",)):
            monkeypatch.setattr(encodebench_cli, "engine_runner", _engine)
            args = ["--index", str(self.index), "--bundle", str(self.bundle)]
            args += ["--policy-repo", str(repo)]
            for engine in engines:
                args += ["--engine", engine]
            code = encodebench_cli.main(["engine-cases", *args, *words])
            said = capsys.readouterr()
            lines = [json.loads(line) for line in said.out.splitlines()]
            return code, lines, said.err

    return World()


def _engine(name):
    """Answers with the amount of the module that stands in the tree."""

    def run(tree, path, output, period, inputs):
        assert path == tree / FILE
        assert (output, period) == ("countable_income", "2026-01")
        amount = yaml.safe_load(path.read_text())["amount"]
        if amount is None:
            return None, "does not run: no row"
        return str(amount + (1 if str(name) == "other" else 0)), None

    return run


def test_a_known_open_fault_is_counted_and_does_not_fail(world, monkeypatch, capsys):
    code, (line, total), _ = world.run(monkeypatch, capsys)
    assert code == 0
    assert (line["result"], line["answers"]) == (ec.OPEN, ["155"])
    assert line["module"] == "as in the index"
    assert total["results"] == {ec.OPEN: 1} and total["failed"] == []


def test_a_new_encode_that_cures_the_fault_must_change_the_index(
    world, monkeypatch, capsys
):
    # The module has no import: it must come from the asked commit all the same.
    cured = world.land(_module(200))
    code, (line, total), _ = world.run(monkeypatch, capsys, "--policy-commit", cured)
    assert code == 1 and line["result"] == ec.FIXED
    assert (line["module"], line["policy_commit"]) == ("changed", cured)
    assert total["failed"] == ["case-1"]
    world.save({**world.entry, "status": "active"})
    code, (line, _), _ = world.run(monkeypatch, capsys, "--policy-commit", cured)
    assert (code, line["result"]) == (0, ec.PASS)
    code, (line, _), _ = world.run(monkeypatch, capsys)
    assert (code, line["result"]) == (1, ec.FAIL)


def test_two_answers_when_the_text_leaves_both_open(world, monkeypatch, capsys):
    world.write({"answers": [200, 155]})
    assert world.run(monkeypatch, capsys)[1][0]["result"] == ec.FIXED


def test_two_engines_must_agree(world, monkeypatch, capsys):
    world.write({"answers": [156]})
    code, (line, _), _ = world.run(monkeypatch, capsys, engines=("one", "other"))
    assert (code, line["result"]) == (1, ec.DIFFER)
    assert line["answers"] == ["155", "156"]
    # Two wrong answers that are not equal also differ.
    world.write()
    code, (line, _), _ = world.run(monkeypatch, capsys, engines=("one", "other"))
    assert (code, line["result"]) == (1, ec.DIFFER)


def test_no_value_is_a_wrong_answer_only_where_the_case_says_so(
    world, monkeypatch, capsys
):
    empty = world.land(_module(None))
    digest = _sha(_module(None).encode())
    inputs = {"module_sha256": digest, "policy_commit": empty}
    for known, module_answer, code, result in (
        (True, None, 0, ec.OPEN),
        (True, "155", 1, ec.REWRITE),
        (False, None, 1, ec.REWRITE),
    ):
        world.write({"module_answer": module_answer})
        if known:
            world.save({**world.entry, "inputs": {**world.entry["inputs"], **inputs}})
        got, (line, _), _ = world.run(monkeypatch, capsys, "--policy-commit", empty)
        assert (got, line["result"]) == (code, result)
        assert "no row" in line["why"]


def test_a_module_that_is_gone_needs_a_new_case(world, monkeypatch, capsys):
    world.git("rm", "-q", FILE)
    world.git("commit", "-q", "-m", "x")
    gone = world.git("rev-parse", "HEAD").strip()
    code, (line, _), _ = world.run(monkeypatch, capsys, "--policy-commit", gone)
    assert (code, line["result"]) == (1, ec.REWRITE)


def test_wrong_files_and_commits_stop_the_run(world, monkeypatch, capsys):
    code, _, error = world.run(monkeypatch, capsys, "--policy-commit", "0" * 40)
    assert code == 2 and "no commit" in error
    changed = {**world.entry["inputs"], "module_sha256": "1" * 64}
    world.save({**world.entry, "inputs": changed})
    code, _, error = world.run(monkeypatch, capsys)
    assert code == 2 and "another module" in error
    world.save(world.entry)
    path = world.bundle / "case-1.json"
    path.write_bytes(path.read_bytes() + b"\n")
    code, _, error = world.run(monkeypatch, capsys)
    assert code == 2 and "another case" in error
    path.unlink()
    code, _, error = world.run(monkeypatch, capsys)
    assert code == 2 and "not in the bundle" in error
    code, _, error = world.run(monkeypatch, capsys, "--only", "none")
    assert code == 2 and "no case" in error


@pytest.mark.parametrize(
    "over",
    [
        {"id": "Case 1"},
        {"file": "us-xx/../secret.yaml"},
        {"file": "/us-xx/page.yaml"},
        {"output": "two words"},
        {"status": "open"},
        {"labels": {"from": "readers", "people": 1, "read_on": "2026-12-24"}},
        {"labels": {"from": "author", "people": 2, "read_on": "2026-12-24"}},
        {"labels": {"from": "readers", "people": 2, "read_on": "2026-13-24"}},
        {"inputs": {"case_sha256": "0" * 64, "module_sha256": "0" * 64}},
        {"answers": [200]},
    ],
)
def test_the_index_refuses_a_wrong_case(world, over):
    world.save({**world.entry, **over})
    with pytest.raises(ec.CheckCaseError):
        ec.load_index(world.index)


def test_one_case_stands_once(world):
    world.save(world.entry, world.entry)
    with pytest.raises(ec.CheckCaseError, match="stands twice"):
        ec.load_index(world.index)
    world.save(world.entry, {**world.entry, "id": "case-2"})
    with pytest.raises(ec.CheckCaseError, match="stands twice"):
        ec.load_index(world.index)


def test_the_stored_index_is_valid_and_holds_no_answer():
    index = ec.load_index(INDEX)
    assert len(index.cases) == 22
    assert {case.status for case in index.cases} == {ec.KNOWN_OPEN}
    stored = yaml.safe_load(INDEX.read_text())["cases"]
    names = {"id", "file", "output", "status", "inputs", "labels"}
    assert all(set(case) == names for case in stored)
