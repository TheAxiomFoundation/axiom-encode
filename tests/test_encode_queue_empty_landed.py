"""A landed module with zero rules blocks its own unit only.

A module on RuleSpec main keeps its own unit, every unit above it and every
unit below it from the queue (the tree rule), so an empty module (``rules:
[]``, often ``status: deferred``) closed the whole section above it and
every part below it although it encodes nothing. Now the citations that
only zero-rule modules name block their own unit only:

- the landed import writes them to a second file (``--empty-output``),
  published under the unit-only source ``rulespec-main-empty``;
- the build, the seed and the kit's re-check use the same rule
  (``build.scan_rulespec_landed``, ``build._on_main``).

A zero-rule module counts as empty only at the target path of its own
citation; one that cites a broader or a narrower citation than its file keeps
the tree rule, so the unit at its file stays blocked everywhere.

Known-bad on main: an empty landed parent blocks its ready child, an empty
landed child blocks its ready parent (the claim hands out nothing), and the
landed import has no ``--empty-output``. Every test here fails on main
through the new interface; ``test_main_reads_a_split_list_and_blocks_the_tree``
runs main's own code on a split list.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from axiom_encode.encode_queue import build, kit, landed, model
from axiom_encode.encode_queue.cli import read_results_file, seed_document
from axiom_encode.encode_queue.model import QueueError
from tests import test_encode_queue as base
from tests.environment_assertions import Names
from tests.test_encode_queue_landed import module, rulespec_repo

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")

clock = base.clock
github = base.github
store = base.store
make_queue, seed, claim, states = base.make_queue, base.seed, base.claim, base.states
V1 = base.V1
# The unit-only source. Code without the rule reads it as a plain source, so
# the label is a contract: a new name would need every reader to move first.
EMPTY = "rulespec-main-empty"

EMPTY_PARENT = "us/regulation/7/273/9"  # only an empty module names it
CHILD_OF_EMPTY = f"{EMPTY_PARENT}/a"
PARENT_OF_EMPTY = "us/regulation/7/273/10"  # an empty module names /b
EMPTY_CHILD = f"{PARENT_OF_EMPTY}/b"
RULED = "us/regulation/7/273/11"  # a module with rules names it
CHILD_OF_RULED = f"{RULED}/c"
PARENT_OF_RULED = "us/regulation/7/273/12"  # a module with rules names /d
MIXED = "us/regulation/7/273/13"  # an empty and a ruled module name it
CHILD_OF_MIXED = f"{MIXED}/a"
# A zero-rule module at the path of BROADER/a that cites BROADER (broader
# than its file), and one at the path of NARROWER that cites NARROWER/a
# (narrower). Both keep the tree rule.
BROADER = "us/regulation/7/273/14"
AT_BROADER_FILE, BESIDE_BROADER_FILE = f"{BROADER}/a", f"{BROADER}/b"
NARROWER = "us/regulation/7/273/15"

FREE = {CHILD_OF_EMPTY, PARENT_OF_EMPTY}
BLOCKED = {
    EMPTY_PARENT,
    CHILD_OF_RULED,
    PARENT_OF_RULED,
    CHILD_OF_MIXED,
    AT_BROADER_FILE,
    BESIDE_BROADER_FILE,
    NARROWER,
}
MEMBERS = [
    CHILD_OF_EMPTY,
    PARENT_OF_EMPTY,
    EMPTY_PARENT,
    CHILD_OF_RULED,
    PARENT_OF_RULED,
    CHILD_OF_MIXED,
    AT_BROADER_FILE,
    BESIDE_BROADER_FILE,
    NARROWER,
]
# The merge base of this change on main: its code reads a split list.
MAIN = "adc0517187e46bd194e29b46103b833299c3d2d0"
ROOT = Path(__file__).resolve().parents[1]


def zero(citation: str, body: str = "rules: []\n") -> str:
    return (
        "format: rulespec/v1\nmodule:\n  status: deferred\n"
        f"  source_verification:\n    corpus_citation_path: {citation}\n"
        "  deferred_outputs:\n    - output: x\n      reason: y\n" + body
    )


def at(citation: str) -> str:
    return model.target_path(citation)


def files() -> dict[str, str]:
    return {
        at(EMPTY_PARENT): zero(EMPTY_PARENT),
        at(EMPTY_CHILD): zero(EMPTY_CHILD),
        at(RULED): module(RULED),
        at(f"{PARENT_OF_RULED}/d"): module(f"{PARENT_OF_RULED}/d"),
        at(MIXED): zero(MIXED),
        "us/policies/snap/mixed.yaml": module(MIXED),
        at(AT_BROADER_FILE): zero(BROADER),
        at(NARROWER): zero(f"{NARROWER}/a"),
    }


def import_landed(tmp_path: Path, capsys, *, split: bool = True) -> list[tuple]:
    """The landed import of the files, as (label, path) for the publish."""

    repo = rulespec_repo(tmp_path, files())
    output = tmp_path / "landed.jsonl"
    argv = ["--rulespec", str(repo), "--ref", "main", "--output", str(output)]
    if split:
        argv += ["--empty-output", str(tmp_path / "landed-empty.jsonl")]
    assert landed.main(argv) == 0
    capsys.readouterr()
    labels = [(landed.DEFAULT_LABEL, output)]
    if split:
        labels.append((EMPTY, tmp_path / "landed-empty.jsonl"))
    return labels


def publish(queue, labels) -> dict:
    rows = []
    for label, path in labels:
        rows += read_results_file(path, label)[0]
    return queue.publish_attempts(
        {label: {"kind": model.ATTEMPT_KIND_LOCAL} for label, _ in labels},
        rows,
        person="alice",
    )


def test_the_import_writes_the_zero_rule_citations_to_their_own_file(tmp_path, capsys):
    assert landed.EMPTY_LABEL == EMPTY
    assert model.ATTEMPT_UNIT_ONLY_SOURCES == (EMPTY,)
    repo = rulespec_repo(tmp_path, files())
    output, empty = tmp_path / "landed.jsonl", tmp_path / "empty.jsonl"
    argv = ["--rulespec", str(repo), "--ref", "main", "--output", str(output)]
    assert landed.main([*argv, "--empty-output", str(empty)]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["counts"]["citations_zero_rules"] == 2
    assert summary["counts"]["modules_zero_rules"] == 5
    assert summary["counts"]["modules_zero_rules_off_target"] == 2
    cited = {json.loads(x)["citation"] for x in output.read_text().splitlines()}
    assert cited == {RULED, f"{PARENT_OF_RULED}/d", MIXED, BROADER, f"{NARROWER}/a"}
    names = [json.loads(x)["citation"] for x in empty.read_text().splitlines()]
    assert names == [PARENT_OF_EMPTY + "/b", EMPTY_PARENT]
    # Without the option every citation goes to one file, as before.
    assert landed.main(argv) == 0
    capsys.readouterr()
    assert len(output.read_text().splitlines()) == 7
    with pytest.raises(SystemExit):
        landed.main(
            ["--rulespec", str(repo), "--dry-run", "--empty-output", str(empty)]
        )
    with pytest.raises(SystemExit):
        landed.main([*argv, "--empty-output", str(output)])


@pytest.mark.parametrize(
    ("body", "empty"),
    [
        ("rules: []\n", True),
        ("", True),  # no rules key
        ("rules:\n", True),  # null
        ("inputs:\n  - name: a\nimports:\n  - b\nrules: []\n", True),
        ("rules:\n  - name: x\n    versions:\n      - formula: 1\n", False),
        ("rules: {}\n", False),  # not a list: fail closed
        ("rules: none\n", False),
    ],
)
def test_the_zero_rule_definition_is_one_in_the_import_and_the_build(
    tmp_path, capsys, body, empty
):
    """``status: deferred`` and ``deferred_outputs`` never decide: only the
    top-level ``rules`` does (every module here is deferred)."""

    citation = "us/statute/7/2014"
    repo = rulespec_repo(tmp_path, {at(citation): zero(citation, body)})
    result = landed.landed(repo, "main")
    assert (result["empty"] == [citation]) is empty
    assert (build.scan_rulespec_landed(repo)[2] == {citation}) is empty


def test_a_path_that_a_rule_uses_is_not_empty(tmp_path):
    """A zero-rule module names it, and a rule of another module takes its
    text: the tree rule stays, in the import and in the build."""

    repo = rulespec_repo(
        tmp_path,
        {
            at("us-zz/statute/1/2"): zero("us-zz/statute/1/2"),
            at(RULED): module(RULED),  # its rule uses 1/2
        },
    )
    assert landed.landed(repo, "main")["empty"] == []
    assert build.scan_rulespec_landed(repo)[2] == set()


def test_check_claim_status_and_export_agree_on_the_known_bad_cases(
    tmp_path, store, capsys
):
    """Known-bad on main: the claim hands out nothing (both FREE units are
    blocked by the tree rule)."""

    queue = make_queue(store)
    seed(queue, {"snap-us": MEMBERS})
    result = publish(queue, import_landed(tmp_path, capsys))
    # Below RULED, above RULED/d, below MIXED, the two at and beside the file
    # at BROADER/a, and NARROWER above its file's citation NARROWER/a.
    assert result["held_by_tree"] == 6
    shown = states(queue, encoder_version=V1)
    checked = {c: queue.check(c, encoder_version=V1)["free"] for c in MEMBERS}
    assert {c for c, state in shown.items() if state == model.READY} == FREE
    assert {c for c, free in checked.items() if free} == FREE
    # The empty unit itself stays blocked by its own attempt.
    own = queue.check(EMPTY_PARENT, encoder_version=V1)["attempts"]
    assert [(a["citation"], a["match"]) for a in own] == [(EMPTY_PARENT, "unit")]
    assert queue.central_attempts()["units"] == []  # no landed row is exported
    claimed = claim(queue, count=len(MEMBERS))
    assert {x["citation"] for x in claimed} == FREE
    exported = {r["citation"] for r in queue.central_attempts()["units"]}
    assert exported == FREE  # the export names what the claim took
    # A direct claim agrees with check: free below the empty parent,
    # refused below a module with rules.
    queue.init_claims(person="alice")
    queue.claim_citation(
        f"{EMPTY_PARENT}/z", machine="m2", person="bob", encoder_version=V1
    )
    with pytest.raises(QueueError):
        queue.claim_citation(
            f"{RULED}/z", machine="m2", person="bob", encoder_version=V1
        )


def test_without_the_split_every_landed_citation_blocks_the_tree(
    tmp_path, store, capsys
):
    queue = make_queue(store)
    seed(queue, {"snap-us": MEMBERS})
    publish(queue, import_landed(tmp_path, capsys, split=False))
    assert claim(queue, count=len(MEMBERS)) == []
    # The first split publish moves entries to the new source. None is
    # lost, but each moved entry blocks less (the tree rule -> its own unit),
    # a downgrade: the guard asks for --allow-shrink once.
    (tmp_path / "split").mkdir()
    labels = import_landed(tmp_path / "split", capsys)
    rows = [r for label, path in labels for r in read_results_file(path, label)[0]]
    sources = {label: {"kind": model.ATTEMPT_KIND_LOCAL} for label, _ in labels}
    with pytest.raises(QueueError, match="less blocking") as refused:
        queue.publish_attempts(sources, rows, person="alice")
    assert f"2 units less blocking ({EMPTY_CHILD}, {EMPTY_PARENT})" in str(
        refused.value
    )
    result = queue.publish_attempts(sources, rows, person="alice", allow_shrink=True)
    assert result["attempts"] == 7
    assert {x["citation"] for x in claim(queue, count=len(MEMBERS))} == FREE
    # The same split again changes nothing and needs no flag.
    assert queue.publish_attempts(sources, rows, person="alice")["changed"] is False


def test_a_wrong_split_is_refused_without_the_flag(tmp_path, store, capsys):
    """A regression that puts a ruled citation in the empty file (for
    example a has_rules bug) is a downgrade the guard shows."""

    queue = make_queue(store)
    seed(queue, {"snap-us": MEMBERS})
    labels = import_landed(tmp_path, capsys)
    publish(queue, labels)
    rows = [r for label, path in labels for r in read_results_file(path, label)[0]]
    for row in rows:
        if row["citation"] == RULED:
            row["source"] = EMPTY
    sources = {label: {"kind": model.ATTEMPT_KIND_LOCAL} for label, _ in labels}
    with pytest.raises(QueueError, match=f"1 units less blocking \\({RULED}\\)"):
        queue.publish_attempts(sources, rows, person="alice")
    assert claim(queue, count=len(MEMBERS), encoder_version=V1)[0]["citation"] in FREE


def test_code_without_the_rule_reads_the_list_and_blocks_more_never_less(
    tmp_path, store, capsys, monkeypatch: pytest.MonkeyPatch
):
    """No schema change: the new source is a plain ``local-runner`` source."""

    queue = make_queue(store)
    seed(queue, {"snap-us": MEMBERS})
    publish(queue, import_landed(tmp_path, capsys))
    document = queue.attempt_list()
    assert document["sources"][EMPTY] == {
        "kind": model.ATTEMPT_KIND_LOCAL,
        "named": 2,
    }
    model.validate_attempts(json.loads(json.dumps(document)))
    monkeypatch.setattr(model, "ATTEMPT_UNIT_ONLY_SOURCES", ())
    assert claim(queue, count=len(MEMBERS)) == []


@pytest.mark.parametrize(
    "entry",
    [
        {"sources": ["bulk.r1", EMPTY]},  # a runner names it too
        {"outcome": model.ATTEMPT_CANDIDATE},
        {"encoder_version": V1},
        {"sources": [landed.DEFAULT_LABEL]},
    ],
)
def test_only_a_versionless_blocked_entry_of_the_empty_source_is_unit_only(entry):
    base_entry = {
        "citation": EMPTY_PARENT,
        "encoder_version": "",
        "outcome": model.ATTEMPT_BLOCKED,
        "at": "2026-12-01T00:00:00Z",
        "sources": [EMPTY],
    }
    assert model.attempt_unit_only(base_entry)
    document = {**model.empty_attempts(), "attempts": [{**base_entry, **entry}]}
    index = model.AttemptIndex(document)
    assert [e["match"] for e in index.attempts_for(CHILD_OF_EMPTY)] == ["tree"]
    assert not model.attempt_unit_only({**base_entry, **entry})


@pytest.mark.parametrize(
    "record",
    [
        {"outcome": "clean_candidate", "encoder_version": V1},
        {"outcome": "already_cited_on_main", "encoder_version": V1},
        {"outcome": "refused"},
    ],
)
def test_the_empty_label_takes_only_the_landed_import(tmp_path, record):
    path = tmp_path / "results.jsonl"
    line = {
        "citation": EMPTY_PARENT,
        "ended_utc": "2026-12-01T00:00:00Z",
        "rulespec_commit": "a" * 40,
        "modules": [at(EMPTY_PARENT)],
        **record,
    }
    path.write_text(json.dumps(line) + "\n")
    with pytest.raises(QueueError, match="empty-output"):
        read_results_file(path, EMPTY)
    assert read_results_file(path, "bulk.r1")[1]["rows"] == 1


def test_the_empty_label_refuses_a_runner_skip_file(tmp_path, capsys):
    """Known-bad on the first head: a runner file of skips only (its
    ``already_cited_on_main`` lines, no version) published under the label
    made the runner's skips unit-only."""

    skip = {
        "schema": "axiom-encode-bulk/attempt/v1",
        "runner_version": "1",
        "citation": EMPTY_PARENT,
        "attempt": 0,
        "started_utc": "2026-12-01T00:00:00Z",
        "ended_utc": "2026-12-01T00:00:00Z",
        "outcome": "already_cited_on_main",
        "citing_modules": [at(EMPTY_PARENT)],
        "policy_repo_head": "a" * 40,
    }
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps(skip) + "\n")
    with pytest.raises(QueueError, match="empty-output"):
        read_results_file(path, EMPTY)
    assert read_results_file(path, "bulk.r1")[1]["rows"] == 1
    # The landed import's own file passes, with its two fields and no others.
    labels = import_landed(tmp_path, capsys)
    assert read_results_file(labels[1][1], EMPTY)[1]["rows"] == 2
    for extra in ({"runner_version": "1"}, {"citing_modules": []}):
        line = json.loads(labels[1][1].read_text().splitlines()[0])
        path.write_text(json.dumps({**line, **extra}) + "\n")
        with pytest.raises(QueueError, match="empty-output"):
            read_results_file(path, EMPTY)
    line = json.loads(labels[1][1].read_text().splitlines()[0])
    del line["modules"]
    path.write_text(json.dumps(line) + "\n")
    with pytest.raises(QueueError, match="empty-output"):
        read_results_file(path, EMPTY)


def _git(*argv: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(ROOT), *argv], capture_output=True, check=False
    )


def test_main_reads_a_split_list_and_blocks_the_tree(tmp_path, clock):
    """main's own code (``MAIN``, run from a git archive in a subprocess)
    reads a hand-written split list without a refusal and applies the tree
    rule to the new source: it blocks more, never less."""

    if _git("cat-file", "-e", f"{MAIN}^{{commit}}").returncode != 0:
        pytest.skip(f"the commit {MAIN} is not in this checkout")
    archive = tmp_path / "main"
    archive.mkdir()
    tar = _git("archive", "--format=tar", MAIN, "src")
    assert tar.returncode == 0, tar.stderr.decode()[:300]
    unpacked = subprocess.run(
        ["tar", "-x", "-C", str(archive)], input=tar.stdout, check=False
    )
    assert unpacked.returncode == 0
    from axiom_encode.encode_queue.store import LocalFileStore

    root = tmp_path / "queue"
    queue = make_queue(LocalFileStore(root, clock=clock))
    seed(queue, {"snap-us": MEMBERS})
    rows = [
        {
            "citation": citation,
            "encoder_version": "",
            "outcome": model.ATTEMPT_BLOCKED,
            "at": "2026-12-01T00:00:00Z",
            "source": source,
        }
        for citation, source in [(EMPTY_PARENT, EMPTY), (RULED, landed.DEFAULT_LABEL)]
    ]
    queue.publish_attempts(
        {
            label: {"kind": model.ATTEMPT_KIND_LOCAL}
            for label in (EMPTY, "rulespec-main")
        },
        rows,
        person="alice",
    )
    script = (
        "import json, sys; from pathlib import Path\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from axiom_encode.encode_queue.service import EncodeQueue\n"
        "from axiom_encode.encode_queue.store import LocalFileStore\n"
        "import axiom_encode.encode_queue.model as model\n"
        "assert model.__file__.startswith(sys.argv[1]), model.__file__\n"
        "queue = EncodeQueue(LocalFileStore(Path(sys.argv[2])))\n"
        "print(json.dumps({c: queue.check(c)['free'] for c in sys.argv[3:]}))\n"
    )
    env = Names({"PATH": os.environ.get("PATH", ""), "HOME": str(tmp_path)})
    ran = subprocess.run(
        [sys.executable, "-I", "-c", script, str(archive / "src"), str(root)]
        + [CHILD_OF_EMPTY, EMPTY_PARENT, CHILD_OF_RULED],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert ran.returncode == 0, ran.stderr[-500:]
    on_main = json.loads(ran.stdout)
    here = {c: queue.check(c)["free"] for c in on_main}
    assert on_main == {
        CHILD_OF_EMPTY: False,
        EMPTY_PARENT: False,
        CHILD_OF_RULED: False,
    }
    assert here == {CHILD_OF_EMPTY: True, EMPTY_PARENT: False, CHILD_OF_RULED: False}


def test_the_build_the_seed_and_the_kit_use_the_same_rule(tmp_path):
    """Known-bad on main: the build leaves out the parent and the child of
    an empty module."""

    repo = rulespec_repo(tmp_path, files())
    modules, cited, empty = build.scan_rulespec_landed(repo)
    assert empty == {EMPTY_PARENT, EMPTY_CHILD}  # not BROADER, not NARROWER/a
    assert {at(AT_BROADER_FILE), at(NARROWER)} <= modules
    assert build.scan_rulespec(repo) == (modules, cited)
    document, left_out = seed_document(
        "snap-us",
        [{"citation_path": c} for c in MEMBERS],
        worklist_sha256="1" * 64,
        main_modules=modules,
        main_cited=cited,
        main_empty=empty,
        open_prs={},
        now=base.START,
        inputs={},
    )
    assert {u["citation"] for u in document["units"]} == FREE
    assert set(left_out["on_main"]) == BLOCKED
    assert kit.units_on_main(repo, MEMBERS) == BLOCKED
    # Without ``main_empty`` the seed keeps the tree rule for every path.
    document, _ = seed_document(
        "snap-us",
        [{"citation_path": c} for c in MEMBERS],
        worklist_sha256="1" * 64,
        main_modules=modules,
        main_cited=cited,
        open_prs={},
        now=base.START,
        inputs={},
    )
    assert document["units"] == []


def test_the_build_keeps_the_parts_of_an_empty_row(tmp_path):
    """A row too long to be a unit, with an empty landed module on it: its
    parts are units, and a part of a ruled row is not."""

    repo = rulespec_repo(tmp_path, files())
    modules, cited, empty = build.scan_rulespec_landed(repo)
    rows = {EMPTY_PARENT: 5000, CHILD_OF_EMPTY: 500, RULED: 5000}
    rows |= {CHILD_OF_RULED: 500, PARENT_OF_EMPTY: 500, EMPTY_CHILD: 500}
    index = {c: {"chars": n, "heading": "h", "money": False} for c, n in rows.items()}
    bundle = {
        "layers": [
            {
                "jurisdiction": "us",
                "documents": [
                    {"key": "k", "scope": "in", "citation_path": "us/regulation/7/273"}
                ],
            }
        ]
    }
    document = build.derive_package(
        "snap",
        "us",
        bundle=bundle,
        corpus_index=index,
        main_modules=modules,
        main_cited=cited,
        main_empty=empty,
        open_prs={},
        now=base.START,
        inputs={},
    )
    assert {u["citation"] for u in document["units"]} == FREE
    assert document["on_main"] == 1  # CHILD_OF_RULED; EMPTY_CHILD is below a unit
