"""The contributor branch intake, on throwaway local git repositories.

No test uses the network: the owner checkout's remote URL is the canonical
GitHub URL, and ``url.<bare repo>.insteadOf`` sends every fetch to a local
bare repository. No test calls a model: the reviewer is scripted.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from axiom_encode import candidate_review_record as crr
from axiom_encode import cli
from axiom_encode.encode_queue import contrib_intake as intake
from axiom_encode.encode_queue import model
from axiom_encode.encode_queue.kit import branch_name

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/TheAxiomFoundation/rulespec-us.git"
LOGIN = "Contributor1"
CITATION = "us/statute/7/2015/f"
MODULE = model.target_path(CITATION)
COMPANION = MODULE.removesuffix(".yaml") + ".test.yaml"
COMPANION_BYTES = b"- name: case\n  output: {}\n"
PASS = '{"score": 9.5, "passed": true, "blocking_issues": []}'
CORPUS_REF = "1" * 40


def module_bytes(citation: str = CITATION, *, rules: bool = True) -> bytes:
    return (
        "format: rulespec/v1\n"
        "module:\n"
        "  source_verification:\n"
        f"    corpus_citation_path: {citation}\n"
        f"    source_sha256: {'a' * 64}\n"
        + ("rules:\n- name: amount\n  kind: parameter\n" if rules else "rules: []\n")
    ).encode()


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def git(cwd: Path, *argv: str) -> str:
    return subprocess.run(
        ["git", *argv], cwd=cwd, check=True, capture_output=True, text=True
    ).stdout.strip()


@pytest.fixture(autouse=True)
def plain_git(monkeypatch, tmp_path):
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for name in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{name}_NAME", "Test")
        monkeypatch.setenv(f"GIT_{name}_EMAIL", "test@example.invalid")


def review_record(tmp_path: Path, module: bytes, *, citation: str = CITATION) -> dict:
    """A passed record as ``review-record create`` builds it, reviewer scripted."""

    relative = Path(MODULE)
    with patch(
        "axiom_encode.harness.validator_pipeline.run_claude_code",
        side_effect=lambda prompt, **_kwargs: (PASS, 0),
    ):
        review, result = cli._promotion_generalist_review(
            source_text="authoritative source text\n",
            cwd=tmp_path,
            applied={relative: module, Path(COMPANION): COMPANION_BYTES},
            rulespec_relative=relative,
        )
    return crr.build_candidate_review_record(
        citation=citation,
        rulespec_path=MODULE,
        rulespec=module,
        companion=COMPANION_BYTES,
        reviewed_commit="c" * 40,
        encoder_version=cli.__version__,
        encoder_commit="e" * 40,
        generalist_review=review,
        issues=result.issues,
        calls=crr.review_calls(
            result.details,
            passed=result.passed,
            score=result.score,
            prompt_sha256=result.prompt_sha256,
        ),
        raw_output=result.raw_output,
        run_id="local:laptop-20261224T010203Z",
        attempt=1,
    )


class Repos:
    """A bare canonical repository, a publisher clone and an owner checkout."""

    def __init__(self, tmp_path: Path):
        self.tmp = tmp_path
        self.remote = tmp_path / "remote.git"
        self.work = tmp_path / "work"
        self.owner = tmp_path / "owner"
        self.out = tmp_path / "out"
        subprocess.run(
            ["git", "init", "-q", "--bare", "-b", "main", str(self.remote)], check=True
        )
        self.work.mkdir()
        git(self.work, "init", "-q", "-b", "main")
        git(self.work, "remote", "add", "origin", str(self.remote))
        self.write({"README.md": b"rulespec\n", intake.INDEX_PATH: b"{}\n"})
        git(self.work, "add", "-A")
        git(self.work, "commit", "-q", "-m", "main")
        git(self.work, "push", "-q", "origin", "main")
        self.owner.mkdir()
        git(self.owner, "init", "-q", "-b", "main")
        git(self.owner, "remote", "add", "origin", URL)
        git(self.owner, "config", f"url.{self.remote}.insteadOf", URL)

    def write(self, files: dict[str, bytes | None]) -> None:
        for path, data in files.items():
            target = self.work / path
            if data is None:
                target.unlink()
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)

    def commit_main(self, files: dict[str, bytes | None]) -> None:
        git(self.work, "checkout", "-q", "main")
        self.write(files)
        git(self.work, "add", "-A")
        git(self.work, "commit", "-q", "-m", "main change")
        git(self.work, "push", "-q", "origin", "main")

    def publish(
        self,
        files: dict[str, bytes | None] | None = None,
        *,
        citation: str = CITATION,
        login: str = LOGIN,
        orphan: bool = False,
    ) -> str:
        """Push a branch as ``contributor publish`` does; return its name."""

        branch = branch_name(login, citation)
        if files is None:
            files = {MODULE: module_bytes(citation), COMPANION: COMPANION_BYTES}
        if orphan:
            git(self.work, "checkout", "-q", "--orphan", branch)
            git(self.work, "rm", "-q", "-r", "--cached", ".")
        else:
            git(self.work, "checkout", "-q", "-B", branch, "main")
        self.write(files)
        git(self.work, "add", "-A")
        git(self.work, "commit", "-q", "-m", f"Add encoder candidate for {citation}")
        git(self.work, "push", "-q", "-f", "origin", branch)
        git(self.work, "checkout", "-q", "-f", "main")
        git(self.work, "clean", "-q", "-f", "-d")
        return branch

    def record_file(self, record: dict, name: str = "record.json") -> Path:
        path = self.tmp / name
        path.write_text(json.dumps(record))
        return path

    def run(self, *extra: str) -> int:
        return intake.main(
            [
                "--rulespec",
                str(self.owner),
                "--out",
                str(self.out),
                "--corpus-ref",
                CORPUS_REF,
                "--corpus",
                f"{CORPUS_REF}={self.tmp / 'corpus'}",
                *extra,
            ]
        )


@pytest.fixture
def repos(tmp_path):
    return Repos(tmp_path)


@pytest.fixture(scope="module")
def passed_record(tmp_path_factory):
    return review_record(tmp_path_factory.mktemp("review"), module_bytes())


def lines(capsys) -> list[str]:
    return capsys.readouterr().out.splitlines()


def refusal(repos, capsys, record: dict | None, *, expected: str) -> None:
    extra = ["--review-record", str(repos.record_file(record))] if record else []
    if not record:
        extra = ["--pr-bodies", str(repos.tmp / "bodies.json")]
        (repos.tmp / "bodies.json").write_text("[]")
    assert repos.run(*extra) == 1
    output = lines(capsys)
    assert output[0].startswith("refused contrib/"), output
    assert expected in output[0], output
    assert not repos.out.exists() or not any(repos.out.iterdir())


def test_accepted_branch_writes_the_intake_unit(repos, passed_record, capsys):
    branch = repos.publish()
    remote_refs = git(repos.remote, "for-each-ref")
    assert repos.run("--review-record", str(repos.record_file(passed_record))) == 0
    output = lines(capsys)
    key = f"u-us-statute-7-2015-f.{sha(module_bytes())[:12]}"
    assert output[0] == f"accepted {branch} {key}"
    unit = json.loads((repos.out / key / "unit.json").read_text())
    assert tuple(unit) == intake.UNIT_FIELDS
    main = git(repos.owner, "rev-parse", "refs/remotes/origin/main")
    assert unit["key"] == key
    assert unit["short"] == "u-us-statute-7-2015-f"
    assert unit["citation"] == CITATION
    assert (unit["path"], unit["companion"]) == (MODULE, COMPANION)
    assert unit["base"] == main
    assert unit["run"] == "laptop-20261224T010203Z"
    assert unit["encoder"] == cli.__version__
    assert unit["corpus_ref"] == CORPUS_REF
    assert unit["corpus"] == str((repos.tmp / "corpus").resolve())
    assert unit["source"] is None
    assert unit["program"] == "other"
    assert unit["jurisdiction"] == "us"
    assert unit["primary_sha256"] == sha(module_bytes())
    assert unit["companion_sha256"] == sha(COMPANION_BYTES)
    # The intake reads the bytes from ``generated`` and checks both digests.
    assert sha(Path(unit["generated"] + ".yaml").read_bytes()) == unit["primary_sha256"]
    assert (
        sha(Path(unit["generated"] + ".test.yaml").read_bytes())
        == unit["companion_sha256"]
    )
    provenance = json.loads((repos.out / key / "intake.json").read_text())
    assert provenance["branch"] == branch
    assert provenance["head"] == git(repos.remote, "rev-parse", branch)
    # Nothing was written to the canonical repository or to a local branch.
    assert git(repos.remote, "for-each-ref") == remote_refs
    assert git(repos.owner, "for-each-ref", "refs/heads") == ""


def test_record_from_the_pull_request_body(repos, passed_record, capsys):
    branch = repos.publish()
    bodies = repos.tmp / "bodies.json"
    body = "## Scope\n\n" + crr.render_block(passed_record)
    bodies.write_text(
        json.dumps(
            [
                {"headRefName": branch, "isCrossRepository": False, "body": body},
                # A fork's pull request with the same head name is ignored.
                {"headRefName": branch, "isCrossRepository": True, "body": "x"},
            ]
        )
    )
    assert repos.run("--pr-bodies", str(bodies)) == 0
    assert lines(capsys)[0].startswith(f"accepted {branch} ")


def test_a_modified_index_is_in_scope(repos, passed_record, capsys):
    repos.publish(
        {
            MODULE: module_bytes(),
            COMPANION: COMPANION_BYTES,
            intake.INDEX_PATH: b'{"x": 1}\n',
        }
    )
    assert repos.run("--review-record", str(repos.record_file(passed_record))) == 0
    assert lines(capsys)[0].startswith("accepted ")


def test_extra_file_is_refused(repos, passed_record, capsys):
    repos.publish(
        {MODULE: module_bytes(), COMPANION: COMPANION_BYTES, "notes.txt": b"x\n"}
    )
    refusal(repos, capsys, passed_record, expected="changes notes.txt, which belongs")


def test_modified_module_is_refused(repos, passed_record, capsys):
    repos.commit_main({MODULE: b"format: rulespec/v1\nrules: []\n"})
    repos.publish()
    refusal(repos, capsys, passed_record, expected=f"does not add {MODULE}")


def test_two_modules_are_refused(repos, passed_record, capsys):
    other = model.target_path("us/statute/7/2015/g")
    repos.publish(
        {
            MODULE: module_bytes(),
            COMPANION: COMPANION_BYTES,
            other: module_bytes("us/statute/7/2015/g"),
        }
    )
    refusal(repos, capsys, passed_record, expected="changes 2 modules, not one")


def test_missing_companion_is_refused(repos, passed_record, capsys):
    repos.publish({MODULE: module_bytes()})
    refusal(repos, capsys, passed_record, expected=f"lacks {COMPANION}")


def test_zero_rule_module_is_refused(repos, capsys):
    repos.publish({MODULE: module_bytes(rules=False), COMPANION: COMPANION_BYTES})
    refusal(repos, capsys, None, expected="the module has zero rules")


def test_module_without_source_verification_is_refused(repos, capsys):
    repos.publish(
        {
            MODULE: b"format: rulespec/v1\nrules:\n- name: a\n",
            COMPANION: COMPANION_BYTES,
        }
    )
    refusal(repos, capsys, None, expected="lacks source_verification")


def test_citation_mismatch_is_refused(repos, tmp_path, capsys):
    # The module sits at the path of /f and the record names /f, but the
    # module's own corpus_citation_path is /g.
    module = module_bytes("us/statute/7/2015/g")
    repos.publish({MODULE: module, COMPANION: COMPANION_BYTES})
    record = review_record(tmp_path, module)
    refusal(
        repos,
        capsys,
        record,
        expected="corpus_citation_path is us/statute/7/2015/g",
    )


def test_branch_without_a_record_is_refused(repos, capsys):
    repos.publish()
    refusal(repos, capsys, None, expected=f"no review record names {MODULE}")


def test_a_record_of_other_bytes_for_the_same_path_is_set_aside(
    repos, passed_record, tmp_path, capsys
):
    # Another contributor's record for the same unit, other bytes.
    other = review_record(tmp_path, module_bytes() + b"# other\n")
    repos.publish()
    code = repos.run(
        "--review-record",
        str(repos.record_file(other, "other.json")),
        "--review-record",
        str(repos.record_file(passed_record)),
    )
    assert code == 0
    assert lines(capsys)[0].startswith("accepted ")


def test_record_for_other_bytes_is_refused(repos, passed_record, capsys):
    repos.publish({MODULE: module_bytes(), COMPANION: b"- changed: 1\n"})
    refusal(repos, capsys, passed_record, expected="companion test changed")


def test_branch_with_its_own_history_is_refused(repos, passed_record, capsys):
    repos.publish(orphan=True)
    refusal(repos, capsys, passed_record, expected="root commit")


def test_unknown_corpus_ref_is_refused(repos, passed_record, capsys):
    repos.publish()
    record = repos.record_file(passed_record)
    assert (
        intake.main(
            [
                "--rulespec",
                str(repos.owner),
                "--out",
                str(repos.out),
                "--corpus-ref",
                "2" * 40,
                "--review-record",
                str(record),
            ]
        )
        == 1
    )
    assert f"unknown corpus ref {'2' * 40}" in lines(capsys)[0]


def test_bundle_gives_the_corpus_ref(repos, passed_record, capsys):
    repos.publish()
    bundle = repos.tmp / "bundle.json"
    bundle.write_text(
        json.dumps(
            {
                "schema": intake.BUNDLE_SCHEMA,
                "person": LOGIN,
                "corpus_ref": "3" * 40,
                "units": [{"citation": CITATION, "result": intake.CLEAN}],
            }
        )
    )
    code = repos.run(
        "--review-record",
        str(repos.record_file(passed_record)),
        "--bundle",
        str(bundle),
        "--corpus",
        f"{'3' * 40}={repos.tmp / 'corpus-3'}",
    )
    assert code == 0, lines(capsys)
    [unit] = [json.loads(p.read_text()) for p in repos.out.glob("*/unit.json")]
    assert unit["corpus_ref"] == "3" * 40


def test_repeated_run_is_idempotent(repos, passed_record, capsys):
    repos.publish()
    record = str(repos.record_file(passed_record))
    assert repos.run("--review-record", record) == 0
    [unit_file] = repos.out.glob("*/unit.json")
    first = unit_file.read_bytes()
    capsys.readouterr()
    assert repos.run("--review-record", record) == 0
    output = lines(capsys)
    assert output[0].startswith("harvested contrib/")
    assert "1 already harvested" in output[-1]
    assert unit_file.read_bytes() == first
    # A unit the owner's intake already holds is not written again either.
    seen = repos.tmp / "seen"
    seen.mkdir()
    unit_file.parent.rename(seen / unit_file.parent.name)
    assert repos.run("--review-record", record, "--seen", str(seen)) == 0
    assert not list(repos.out.glob("*/unit.json"))


def test_login_filter(repos, passed_record, capsys):
    repos.publish()
    record = str(repos.record_file(passed_record))
    assert repos.run("--review-record", record, "--login", "someone-else") == 0
    assert lines(capsys) == [
        "contrib-intake: 0 branches: 0 accepted, 0 already harvested, 0 refused"
    ]
    assert repos.run("--review-record", record, "--login", LOGIN.lower()) == 0
    assert lines(capsys)[0].startswith("accepted ")


def test_no_record_source_cannot_run(repos, capsys):
    assert repos.run() == 2
    assert "give --pr-bodies or --review-record" in capsys.readouterr().err


def test_a_fork_remote_cannot_run(repos, passed_record, capsys):
    git(repos.owner, "remote", "set-url", "origin", "https://github.com/x/rulespec-us")
    assert repos.run("--review-record", str(repos.record_file(passed_record))) == 2
    assert "not TheAxiomFoundation/rulespec-us" in capsys.readouterr().err


def test_script_entry_point(repos, passed_record):
    repos.publish()
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "contrib_branch_intake.py"),
            "--rulespec",
            str(repos.owner),
            "--out",
            str(repos.out),
            "--corpus-ref",
            CORPUS_REF,
            "--corpus",
            f"{CORPUS_REF}={repos.tmp / 'corpus'}",
            "--review-record",
            str(repos.record_file(passed_record)),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.startswith("accepted contrib/contributor1/")
