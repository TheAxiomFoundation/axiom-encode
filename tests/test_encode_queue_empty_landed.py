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

Known-bad on main: an empty landed parent blocks its ready child, an empty
landed child blocks its ready parent (the claim hands out nothing), and the
landed import has no ``--empty-output``.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from axiom_encode.encode_queue import build, kit, landed, model
from axiom_encode.encode_queue.cli import read_results_file, seed_document
from axiom_encode.encode_queue.model import QueueError
from tests import test_encode_queue as base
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

FREE = {CHILD_OF_EMPTY, PARENT_OF_EMPTY}
BLOCKED = {EMPTY_PARENT, CHILD_OF_RULED, PARENT_OF_RULED, CHILD_OF_MIXED}
MEMBERS = [
    CHILD_OF_EMPTY,
    PARENT_OF_EMPTY,
    EMPTY_PARENT,
    CHILD_OF_RULED,
    PARENT_OF_RULED,
    CHILD_OF_MIXED,
]


def zero(citation: str, body: str = "rules: []\n") -> str:
    return (
        "format: rulespec/v1\nmodule:\n  status: deferred\n"
        f"  source_verification:\n    corpus_citation_path: {citation}\n"
        "  deferred_outputs:\n    - output: x\n      reason: y\n" + body
    )


def files() -> dict[str, str]:
    return {
        "us/regulation/7/273/9.yaml": zero(EMPTY_PARENT),
        "us/regulation/7/273/10/b.yaml": zero(EMPTY_CHILD),
        "us/regulation/7/273/11.yaml": module(RULED),
        "us/regulation/7/273/12/d.yaml": module(f"{PARENT_OF_RULED}/d"),
        "us/regulation/7/273/13.yaml": zero(MIXED),
        "us/policies/snap/mixed.yaml": module(MIXED),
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
    assert summary["counts"]["modules_zero_rules"] == 3
    cited = [json.loads(x)["citation"] for x in output.read_text().splitlines()]
    assert cited == [RULED, f"{PARENT_OF_RULED}/d", MIXED]
    names = [json.loads(x)["citation"] for x in empty.read_text().splitlines()]
    assert names == [PARENT_OF_EMPTY + "/b", EMPTY_PARENT]
    # Without the option every citation goes to one file, as before.
    assert landed.main(argv) == 0
    capsys.readouterr()
    assert len(output.read_text().splitlines()) == 5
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
    repo = rulespec_repo(tmp_path, {"us/statute/7/2014.yaml": zero(citation, body)})
    result = landed.landed(repo, "main")
    assert (result["empty"] == [citation]) is empty
    assert (build.scan_rulespec_landed(repo)[2] == {citation}) is empty


def test_a_path_that_a_rule_uses_is_not_empty(tmp_path):
    """A zero-rule module names it, and a rule of another module takes its
    text: the tree rule stays, in the import and in the build."""

    repo = rulespec_repo(
        tmp_path,
        {
            "us-zz/statute/1/2.yaml": zero("us-zz/statute/1/2"),
            "us/regulation/7/273/11.yaml": module(RULED),  # its rule uses 1/2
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
    assert result["held_by_tree"] == 3  # below RULED, above RULED/d, below MIXED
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
    # The first split publish moves entries to the new source; none is
    # lost, but rulespec-main shrinks (here 5 -> 3), so the 20 percent
    # guard of a source asks for the shrink to be allowed.
    (tmp_path / "split").mkdir()
    labels = import_landed(tmp_path / "split", capsys)
    rows = [r for label, path in labels for r in read_results_file(path, label)[0]]
    sources = {label: {"kind": model.ATTEMPT_KIND_LOCAL} for label, _ in labels}
    with pytest.raises(QueueError, match="shrink"):
        queue.publish_attempts(sources, rows, person="alice")
    result = queue.publish_attempts(sources, rows, person="alice", allow_shrink=True)
    assert result["attempts"] == 5
    assert {x["citation"] for x in claim(queue, count=len(MEMBERS))} == FREE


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
    line = {"citation": EMPTY_PARENT, "ended_utc": "2026-12-01T00:00:00Z", **record}
    path.write_text(json.dumps(line) + "\n")
    with pytest.raises(QueueError, match="empty-output"):
        read_results_file(path, EMPTY)
    assert read_results_file(path, "bulk.r1")[1]["rows"] == 1


def test_the_build_the_seed_and_the_kit_use_the_same_rule(tmp_path):
    """Known-bad on main: the build leaves out the parent and the child of
    an empty module."""

    repo = rulespec_repo(tmp_path, files())
    modules, cited, empty = build.scan_rulespec_landed(repo)
    assert empty == {EMPTY_PARENT, EMPTY_CHILD}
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
