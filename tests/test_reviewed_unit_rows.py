"""Reviewed duty rows: what a row proves, and what it does not."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from axiom_encode import cli, yaml_anchor_limit
from axiom_encode import reviewed_unit_rows as rows
from axiom_encode.content_merge_guard import CONTROL_PLANE_ROOT_DIRECTORIES
from axiom_encode.corpus_resolver import resolve_local_corpus_source
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.unit_classification import SCHEMA
from axiom_encode.validation_waiver_scope import audit_unread_class
from tests.reviewed_row_fixtures import duty_rows
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_release,
)

DOCUMENT = "us/regulation/7/273"
UNIT = "us/regulation/7/273/90"
PATH = f"unit-classification/{DOCUMENT}.json"
VERSION = "2026-01-01-example"
DUTY_TEXT = "(a) The State agency must publish the plan and file one copy of it."
SOURCE = DUTY_TEXT + "\n\n(b) The allotment equals 30 percent of net income."


def _reader(verdict="DUTY", confidence="high", model="example-model"):
    return {
        "model": model,
        "date": "2026-12-24",
        "verdict": verdict,
        "confidence": confidence,
    }


def _row(branch="a", text=DUTY_TEXT, **changes):
    row = {
        "citation_path": UNIT,
        "branch": branch,
        "source_sha256": rows.text_sha256(SOURCE),
        "branch_sha256": rows.text_sha256(text),
        "corpus_row_version": VERSION,
        "status": "excluded",
        "class": "agency_or_staff_procedure",
        "reason": "The State agency publishes and files a plan.",
        "decided_by": "review",
        "evidence": {
            "packet_sha256": "0" * 64,
            "context": ["us/regulation/7/273"],
            "readers": [_reader(), _reader()],
        },
        "withdrawn": None,
    }
    row.update(changes)
    return row


def _file(*units, document=DOCUMENT):
    return json.dumps(
        {"schema": SCHEMA, "document": document, "units": list(units)}
    ).encode()


def _load(root, raw, *, path=PATH, version=VERSION, source=SOURCE):
    target = root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    return rows.load_unit_duty_rows(
        root,
        UNIT,
        source_sha256=rows.text_sha256(source),
        corpus_row_version=version,
    )


def _coverage(reviewed, *, source=SOURCE, branch="a", reason="No reason at all."):
    payload = {
        "module": {
            "deferred_outputs": [
                {
                    "output": f"us:regulations/7-cfr/273/90/{branch}#plan",
                    "reason": reason,
                }
            ]
        }
    }
    return sc._deferred_coverage(
        payload,
        corpus_citation_path=UNIT,
        source_text=source,
        branches=sc.recognize_source_structure(source, corpus_citation_path=UNIT),
        reviewed_duty_rows=reviewed,
    )


# -- the check ------------------------------------------------------------------


def test_the_row_alone_admits_the_duty(tmp_path):
    covered, issues = _coverage(_load(tmp_path, _file(_row())))
    assert (covered, issues) == ({("a",)}, [])


@pytest.mark.parametrize(
    "reason",
    [
        # The wording that the two word lists accepted before.
        "Cannot be computed until the plan document and filing event required by "
        "7 CFR 273.90(a) are encoded.",
        "us/regulation/7/273/90(a) requires a runtime capability to publish the plan.",
    ],
)
def test_no_wording_admits_a_duty_without_a_row(reason):
    covered, issues = _coverage(None, reason=reason)
    assert covered == set()
    assert [issue.check for issue in issues] == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]


# Real duty texts are followed by a clause that decides an outcome. Each class
# stopped the sentence grammar of an earlier attempt.
HIDDEN_RULES = {
    "outcome after and": "and the household is not eligible for that month.",
    "second verb with a benefit": "and shall double the allotment for the first month.",
    "document with an amount": "with 10 dollars for each member of the household.",
    "result in the condition": "unless the household has no income.",
    "terminating participle": ", ending the certification period of the household.",
    "one character": ".",
}


@pytest.mark.parametrize("clause", HIDDEN_RULES.values(), ids=HIDDEN_RULES)
def test_a_clause_added_to_a_reviewed_text_voids_the_row(tmp_path, clause):
    reviewed = _load(tmp_path, _file(_row()))
    changed = SOURCE.replace("one copy of it.", f"one copy of it {clause}")
    covered, issues = _coverage(reviewed, source=changed)
    assert covered == set()
    assert len(issues) == 1


@pytest.mark.parametrize("branch", ["b", "a/1", "c"])
def test_a_row_admits_no_other_branch(tmp_path, branch):
    covered, _issues = _coverage(_load(tmp_path, _file(_row())), branch=branch)
    assert covered == set()


def test_a_row_does_not_admit_a_stated_computation():
    # Also a (wrong) decision of the readers does not open this one.
    reviewed = duty_rows(UNIT, SOURCE, ("b",))
    covered, issues = _coverage(reviewed, branch="b")
    assert covered == set()
    assert len(issues) == 1


REPEATED = (
    "(a) The State agency must publish the plan and file one copy of the plan.\n\n"
    "(b) The State agency must keep a record.\n\n"
    "(a) A household that moves away is not eligible."
)


def test_a_repeated_label_needs_a_row_for_each_text():
    branches = sc.recognize_source_structure(REPEATED, corpus_citation_path=UNIT)
    first, second = (b.text for b in branches if b.path == ("a",))

    def covered(*texts):
        proven = {("a",): frozenset(map(rows.text_sha256, texts))}
        return _coverage(rows.UnitDutyRows(UNIT, proven), source=REPEATED)[0]

    assert covered(first) == covered(second) == set()
    assert covered(first, second) == {("a",)}


def test_a_descendant_outside_the_proven_text_keeps_the_branch_open():
    def branch(path, text, start):
        return sc.SourceStructureBranch(
            path, "outline", path[-1], text, start, start + len(text)
        )

    duty = branch(("a",), DUTY_TEXT, 0)
    inside = branch(("a", "1"), "publish the plan", 27)
    outside = branch(("a", "2"), "The household is not eligible.", 500)
    reviewed = rows.UnitDutyRows(
        UNIT, {("a",): frozenset({rows.text_sha256(DUTY_TEXT)})}
    )

    def covers(*branches):
        return sc._reviewed_duty_covers_branch(
            ("a",), branches=branches, reviewed_duty_rows=reviewed
        )

    assert covers(duty, inside)
    assert not covers(duty, inside, outside)


def test_a_whole_unit_row_admits_no_deferral(tmp_path):
    whole = _row(branch="", text=SOURCE)
    covered, _issues = _coverage(_load(tmp_path, _file(whole)))
    assert covered == set()


# -- the file -------------------------------------------------------------------


@pytest.mark.parametrize(
    "arguments", [{"version": "another"}, {"source": SOURCE + " "}]
)
def test_a_row_of_another_corpus_text_does_not_hold(tmp_path, arguments):
    assert _load(tmp_path, _file(_row()), **arguments) is None


def test_a_withdrawn_row_does_not_hold(tmp_path):
    assert _load(tmp_path, _file(_row(withdrawn="It states a rule."))) is None


def _evidence(**changes):
    return {**_row()["evidence"], **changes}


@pytest.mark.parametrize(
    "row",
    [
        _row(evidence=_evidence(readers=[_reader()])),
        _row(evidence=_evidence(readers=[_reader(), _reader(confidence="medium")])),
        _row(evidence=_evidence(readers=[_reader(confidence="medium")] * 3)),
        _row(evidence=_evidence(readers=[_reader(), _reader(), _reader("MIXED")])),
        _row(evidence=_evidence(context=[])),
        _row(evidence=_evidence(packet_sha256="")),
        _row(status="encode"),
        _row(**{"class": "glossary"}),
        _row(reason=" "),
        _row(branch="A"),
        _row(branch="a//1"),
        _row(branch=""),
        _row(citation_path="us/regulation/7/2731"),
        _row(citation_path=f"{UNIT}/"),
        _row(decided_by="Review"),
        _row(
            evidence=_evidence(readers=[_reader(), {**_reader(), "date": "2026-02-31"}])
        ),
        _row(branch_sha256="x"),
        _row(note="another field"),
    ],
)
def test_a_malformed_or_weak_row_voids_the_file(tmp_path, row):
    with pytest.raises(rows.ReviewedRowError):
        _load(tmp_path, _file(_row(branch="z"), row))


def test_a_third_reader_can_have_less_confidence(tmp_path):
    readers = [_reader(), _reader(confidence="medium"), _reader()]
    reviewed = _load(tmp_path, _file(_row(evidence=_evidence(readers=readers))))
    assert reviewed is not None and reviewed.proves(("a",), DUTY_TEXT)


@pytest.mark.parametrize(
    "raw",
    [
        b"[]",
        b"{",
        b"\xff",
        _file(_row(), _row()),
        _file(_row(), document="us/regulation/7/274"),
        b'{"schema": "' + SCHEMA.encode() + b'", "document": "x", "document": "y"}',
        b'{"schema": ' + b"1" * 5000 + b"}",
    ],
)
def test_an_unreadable_file_is_refused(tmp_path, raw):
    with pytest.raises(rows.ReviewedRowError):
        _load(tmp_path, raw)


def test_records_of_the_structural_classifier_prove_nothing(tmp_path):
    for decided_by in ("structure", None):
        assert _load(tmp_path, _file(_row(decided_by=decided_by))) is None


def test_two_documents_cannot_hold_one_unit(tmp_path):
    wide = "us/regulation/7"
    _load(
        tmp_path, _file(_row(), document=wide), path=f"unit-classification/{wide}.json"
    )
    with pytest.raises(rows.ReviewedRowError, match="has rows in"):
        _load(tmp_path, _file(_row()))


def test_a_linked_file_is_refused(tmp_path):
    _load(tmp_path, _file(_row()))
    target = tmp_path / PATH
    target.rename(tmp_path / "other.json")
    target.symlink_to(tmp_path / "other.json")
    with pytest.raises(rows.ReviewedRowError, match="symbolic link"):
        rows.load_unit_duty_rows(
            tmp_path, UNIT, source_sha256="0" * 64, corpus_row_version=VERSION
        )


# -- the guard ------------------------------------------------------------------


def _tree(files):
    return rows.RowFiles(
        files.get, lambda: [name for name, raw in files.items() if raw is not None]
    )


def _changes(before, after, path=PATH):
    issues = rows.classification_change_issues(
        path, _tree({path: before}), _tree({path: after})
    )
    assert {issue.check for issue in issues} <= {rows.CHECK_CHANGE.id}
    return issues


def test_a_row_can_be_added_and_withdrawn_only():
    base = _file(_row())
    other = _row(branch="c")
    withdrawn = _row(withdrawn="It states a rule.")

    assert _changes(None, base) == []
    assert _changes(base, _file(_row(), other)) == []
    assert _changes(base, _file(withdrawn)) == []
    assert "was deleted" in _changes(base, _file(other))[0]
    assert "was edited" in _changes(base, _file(_row(reason="Another.")))[0]
    assert "stays withdrawn" in _changes(_file(withdrawn), base)[0]
    assert "was deleted" in _changes(base, None)[0]
    assert _changes(base, b"{")
    assert _changes(None, b"", "unit-classification/x.yaml")
    assert _changes(None, base, PATH.replace("unit", "Unit"))


def test_a_base_file_that_cannot_be_read_refuses_the_change():
    assert "on the base cannot be read" in _changes(b"{", _file())[0]


def test_a_new_corpus_version_gets_a_new_row(tmp_path):
    base = _file(_row())
    both = _file(_row(), _row(corpus_row_version="next"))
    assert _changes(base, both) == []
    assert _load(tmp_path, both, version="next").proves(("a",), DUTY_TEXT)
    assert _load(tmp_path, both).proves(("a",), DUTY_TEXT)


def test_a_withdrawal_is_for_the_text_in_every_version():
    old = _row(withdrawn="It states a rule.")
    new = _row(corpus_row_version="next")
    assert "withdraw it as well" in _changes(_file(_row()), _file(old, new))[0]
    withdrawn = {**new, "withdrawn": "It states a rule."}
    assert _changes(_file(_row(), new), _file(old, withdrawn)) == []


def test_a_change_cannot_give_a_unit_rows_in_two_files():
    wide = "unit-classification/us/regulation/7.json"
    base = {PATH: _file(_row())}
    head = {**base, wide: _file(_row(branch="c"), document="us/regulation/7")}
    issues = rows.classification_change_issues(wide, _tree(base), _tree(head))
    assert len(issues) == 1 and "has rows in" in issues[0]


MODULE = "us/regulations/7-cfr/273/90.yaml"
MODULE_TEXT = f"""\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {UNIT}
  deferred_outputs:
    - output: us:regulations/7-cfr/273/90/a#plan
      reason: us/regulation/7/273/90(a) requires the agency to publish a plan.
rules: []
"""
WITHDRAWN = _row(withdrawn="It states a rule.")


def _git(root, *arguments):
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def _guard(root, monkeypatch, base_files, head_files, *, source=SOURCE, base=True):
    """The issues that the real guard returns for this change."""

    root = root / "rulespec-us"
    root.mkdir()
    _git(root, "init", "-q")
    for files in (base_files, head_files):
        for relative, raw in files.items():
            target = root / relative
            if raw is None:
                target.unlink()
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw if isinstance(raw, bytes) else raw.encode())
        if files is base_files or base:
            _git(root, "add", "-A")
            _git(root, "commit", "-q", "--allow-empty", "-m", "x")
    monkeypatch.setattr(cli, "load_rulespec_toolchain", lambda *_: None)
    monkeypatch.setattr(cli, "verify_rulespec_validation_waiver_set", lambda *_: "0")
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_: None)

    def resolve(_citation, _release):
        if source is None:
            raise ValueError("no such unit")
        return SimpleNamespace(
            body=source,
            resolved_text_sha256=rows.text_sha256(source),
            row=SimpleNamespace(version=VERSION),
            to_attestation=lambda: {},
        )

    monkeypatch.setattr(cli, "resolve_local_corpus_source", resolve)
    judged = []
    real = cli._guard_reviewed_row_issues

    def rows_check(*arguments, **options):
        judged.append((real(*arguments, **options), options["unparsed_modules"]))
        return judged[-1][0]

    monkeypatch.setattr(cli, "_guard_reviewed_row_issues", rows_check)
    issues = cli._guard_generated_change_issues(
        root,
        corpus_path=root,
        base_ref=_git(root, "rev-parse", "HEAD~1") if base else None,
        changed_files=sorted(head_files),
    )
    ((found, unparsed),) = judged
    # A finding ends the guard; without one the later checks run. A module that
    # is no YAML is refused beside their findings.
    assert issues[: len(unparsed)] == unparsed
    assert not found or issues == [*unparsed, *found]
    return [*unparsed, *found]


def test_the_guard_admits_a_module_with_its_row_on_the_base(tmp_path, monkeypatch):
    base = {PATH: _file(_row())}
    assert _guard(tmp_path, monkeypatch, base, {MODULE: MODULE_TEXT}) == []


def test_the_guard_refuses_a_module_with_its_own_row(tmp_path, monkeypatch):
    head = {PATH: _file(_row()), MODULE: MODULE_TEXT}
    (issue,) = _guard(tmp_path, monkeypatch, {}, head)
    assert issue.check == rows.CHECK_MODULE.id
    assert "land the rows first" in issue


def test_the_guard_admits_a_module_with_the_row_of_another_unit(tmp_path, monkeypatch):
    other = _row(citation_path="us/regulation/7/273/91")
    head = {PATH: _file(_row(), other), MODULE: MODULE_TEXT}
    assert _guard(tmp_path, monkeypatch, {PATH: _file(_row())}, head) == []


def test_the_guard_refuses_a_module_after_the_withdrawal(tmp_path, monkeypatch):
    base = {PATH: _file(WITHDRAWN)}
    (issue,) = _guard(tmp_path, monkeypatch, base, {MODULE: MODULE_TEXT})
    assert "branch a does not hold" in issue and "It states a rule." in issue


def test_a_valid_row_of_another_text_does_not_hide_a_withdrawal(tmp_path, monkeypatch):
    other = _row(branch_sha256="1" * 64)
    base = {PATH: _file(WITHDRAWN, other)}
    (issue,) = _guard(tmp_path, monkeypatch, base, {MODULE: MODULE_TEXT})
    assert "branch a does not hold" in issue and "It states a rule." in issue


def test_a_withdrawal_of_an_old_text_does_not_stop_the_new_text(tmp_path, monkeypatch):
    old = _row(branch_sha256="1" * 64, withdrawn="It states a rule.")
    base = {PATH: _file(old, _row())}
    assert _guard(tmp_path, monkeypatch, base, {MODULE: MODULE_TEXT}) == []


def test_a_withdrawal_does_not_stop_a_named_dependency(tmp_path, monkeypatch):
    text = "(a) A household is eligible under section 2014(c) of this title."
    module = MODULE_TEXT.replace(
        "us/regulation/7/273/90(a) requires the agency to publish a plan.",
        "Cannot be computed until 7 U.S.C. 2014(c) is encoded.",
    ).replace("us:regulations/7-cfr/273/90", "us:statutes/7/2099")
    unit = "us/statute/7/2099"
    row = _row(text=text, withdrawn="It states a rule.", citation_path=unit)
    base = {
        "unit-classification/us/statute/7.json": _file(row, document="us/statute/7")
    }
    head = {"us/statutes/7/2099.yaml": module.replace("us/regulation/7/273/90", unit)}
    assert _guard(tmp_path, monkeypatch, base, head, source=text) == []


# Branch (a) holds two items; the second one states a rule.
NESTED = (
    "(a) The State agency must publish the plan.\n\n(1) It files one copy.\n\n"
    "(2) The household is not eligible for that month.\n\n"
    "(b) The allotment equals 30 percent of net income."
)


def _nested_row(branch, source, **changes):
    (text,) = (
        found.text
        for found in sc.recognize_source_structure(source, corpus_citation_path=UNIT)
        if found.path == tuple(branch.split("/"))
    )
    digest = rows.text_sha256(source)
    return _row(branch=branch, text=text, source_sha256=digest, **changes)


@pytest.mark.parametrize("child_version", [VERSION, "older"])
def test_a_parent_row_does_not_cover_a_withdrawn_child(
    tmp_path, monkeypatch, child_version
):
    before = NESTED
    if child_version != VERSION:
        before = NESTED.replace("one copy", "two copies")
    child = _nested_row("a/2", before, corpus_row_version=child_version)
    withdrawn = {**child, "withdrawn": "It states a rule."}
    parent = _nested_row("a", NESTED)

    reviewed = _load(tmp_path, _file(parent), source=NESTED)
    assert _coverage(reviewed, source=NESTED)[0] == {("a",)}
    reviewed = _load(tmp_path, _file(parent, withdrawn), source=NESTED)
    assert _coverage(reviewed, source=NESTED)[0] == set()
    base = {PATH: _file(parent, withdrawn)}
    (issue,) = _guard(tmp_path, monkeypatch, base, {MODULE: MODULE_TEXT}, source=NESTED)
    assert "branch a does not hold" in issue and "a/2: It states a rule." in issue


def test_a_withdrawn_parent_does_not_stop_a_child_with_its_own_row(
    tmp_path, monkeypatch
):
    parent = _nested_row("a", NESTED, withdrawn="Item 2 states a rule.")
    base = {PATH: _file(parent, _nested_row("a/1", NESTED))}
    head = {MODULE: MODULE_TEXT.replace("/90/a#", "/90/a/1#")}
    assert _guard(tmp_path, monkeypatch, base, head, source=NESTED) == []


@pytest.mark.parametrize("wrong", ["parent", "slice"])
@pytest.mark.parametrize("own_file", [False, True])
def test_a_withdrawal_reaches_the_same_text_in_a_slice(
    tmp_path, monkeypatch, wrong, own_file
):
    # The resolver cuts paragraph (a) out of the stored section, so its item 2
    # is branch a/2 of the section and branch 2 of the slice.
    release, stored = _release(tmp_path, NESTED)
    names = {"parent": (UNIT, "a/2"), "slice": (f"{UNIT}/a", "2")}
    sources, texts, units = {}, {}, {}
    for name, (citation, branch) in names.items():
        sources[name] = source = resolve_local_corpus_source(citation, release)
        (texts[name],) = (
            found.text
            for found in sc.recognize_source_structure(
                source.body.strip(), corpus_citation_path=citation
            )
            if found.path == tuple(branch.split("/"))
        )
        units[name] = _row(
            branch,
            texts[name],
            citation_path=citation,
            source_sha256=source.resolved_text_sha256,
            corpus_row_version=source.row.version,
        )
    assert units["parent"]["branch_sha256"] == units["slice"]["branch_sha256"]
    used = "slice" if wrong == "parent" else "parent"
    citation, branch = names[used]

    def files(**changes):
        found = {**units, wrong: {**units[wrong], **changes}}
        if not own_file:
            return {PATH: _file(*found.values())}
        document = f"{UNIT}/a"
        return {
            PATH: _file(found["parent"]),
            f"unit-classification/{document}.json": _file(
                found["slice"], document=document
            ),
        }

    def proven(found):
        root = tmp_path / f"checkout-{len(list(tmp_path.iterdir()))}"
        for relative, raw in found.items():
            (root / relative).parent.mkdir(parents=True, exist_ok=True)
            (root / relative).write_bytes(raw)
        reviewed = rows.load_unit_duty_rows(
            root,
            citation,
            source_sha256=sources[used].resolved_text_sha256,
            corpus_row_version=sources[used].row.version,
        )
        return reviewed.proves(tuple(branch.split("/")), texts[used])

    assert proven(files())
    withdrawn = files(withdrawn="It states a rule.")
    assert not proven(withdrawn)
    tree = _tree(withdrawn)
    payload = {
        "module": {
            "deferred_outputs": [
                {
                    "output": "us:regulations/7-cfr/273/90/a/2#eligible",
                    "reason": "A staff duty.",
                }
            ]
        }
    }
    issues = rows.module_row_issues(
        MODULE,
        citation_path=citation,
        base=tree,
        head=tree,
        unproven_deferrals=lambda found: cli._guard_unproven_deferrals(
            payload, citation, release, found
        ),
    )
    assert len(issues) == 1 and "It states a rule." in issues[0]


@pytest.mark.parametrize(
    "unit", ["us/guidance/usda/fns/snap-memo-1", "us-az/policy/des/faa/manual-1"]
)
@pytest.mark.parametrize(
    "duty",
    [
        "file Schedule B, Computation of Net Income, with the report.",
        "keep the application/recertification file of the household.",
        "review the notice - verification file each month.",
    ],
)
def test_the_guard_reads_prose_in_the_scopes_of_the_validator(unit, duty):
    source = f"(a) The State agency must {duty}\n\n(b) It must keep one copy."
    payload = {
        "module": {
            "deferred_outputs": [
                {
                    "output": f"{sc._deferral_anchor_bases(unit)[0]}/a#duty",
                    "reason": "A staff duty.",
                }
            ]
        }
    }

    def unproven(reviewed):
        return sc.unproven_deferral_branches(
            payload,
            corpus_citation_path=unit,
            source_text=source,
            reviewed_duty_rows=reviewed,
        )

    assert unproven(duty_rows(unit, source, ("a",))) == []
    assert unproven(None) == [("a",)]


@pytest.mark.parametrize(
    "broken",
    [
        MODULE_TEXT + "module: {}\n",
        MODULE_TEXT + "date: 2026-02-30\n",
        MODULE_TEXT + "---\nsecond: document\n",
        MODULE_TEXT + "deep: " + "[" * 3000 + "]" * 3000 + "\n",
    ],
)
def test_a_module_that_cannot_be_read_is_refused(tmp_path, monkeypatch, broken):
    (issue,) = _guard(tmp_path, monkeypatch, {PATH: _file(WITHDRAWN)}, {MODULE: broken})
    assert issue.check == rows.CHECK_MODULE.id
    assert "cannot be read" in issue


def _nested_anchors(level: str) -> str:
    # Sixteen levels: a regression fails here and does not exhaust the memory.
    lines = ["a0: &a0 [x]"] if level != "merge" else ["a0: &a0 {x: 1}"]
    form = "{{<<: [*a{0}, *a{0}]}}" if level == "merge" else "[*a{0}, *a{0}]"
    lines += [f"a{n}: &a{n} {form.format(n - 1)}" for n in range(1, 17)]
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize(
    "module",
    [
        _nested_anchors("merge") + MODULE_TEXT + "last:\n  <<: *a16\n",
        _nested_anchors("list") + MODULE_TEXT + "last:\n  - {? *a16 : 1}\n",
        _nested_anchors("list") + MODULE_TEXT.replace(UNIT, "*a16", 1),
    ],
    ids=["merge-key", "mapping-key", "citation"],
)
def test_the_guard_refuses_nested_anchors_before_it_loads_them(
    tmp_path, monkeypatch, module
):
    monkeypatch.setattr(yaml_anchor_limit, "MAX_WRITTEN_OUT_BYTES", 2**17)
    (issue,) = _guard(tmp_path, monkeypatch, {PATH: _file(WITHDRAWN)}, {MODULE: module})
    assert issue.check == rows.CHECK_MODULE.id
    assert "cannot be read" in issue and "YAML anchors" in issue
    assert len(issue) < 500


def test_a_citation_that_is_no_text_is_refused_without_its_value(tmp_path, monkeypatch):
    module = _nested_anchors("list") + MODULE_TEXT.replace(UNIT, "*a12", 1)
    (issue,) = _guard(tmp_path, monkeypatch, {PATH: _file(WITHDRAWN)}, {MODULE: module})
    assert "is not named: list" in issue and len(issue) < 500


def test_a_linked_or_too_long_module_is_refused(tmp_path):
    target = tmp_path / MODULE
    target.parent.mkdir(parents=True)

    def refusals():
        return cli._guard_reviewed_row_issues(
            tmp_path,
            [MODULE],
            base_ref=None,
            head_ref="",
            roots=("regulations",),
            local_corpus_release=None,
            unparsed_modules=[],
        )

    target.write_text("# " + "x" * yaml_anchor_limit.MAX_WRITTEN_OUT_BYTES)
    assert "safety limit" in refusals()[0]
    target.unlink()
    (tmp_path / "elsewhere.yaml").write_text(MODULE_TEXT)
    target.symlink_to(tmp_path / "elsewhere.yaml")
    assert "Could not safely open" in refusals()[0]


def test_the_guard_reads_the_text_as_the_validator_does(tmp_path, monkeypatch):
    # The body of the corpus ends with a line break; the last branch of a bare
    # outline keeps it unless the text is stripped first.
    unit = "nz/statute/act/public/2018/0032/section/71"
    document = unit.rsplit("/", 1)[0]
    body = (
        "The secretary shall perform the following actions:—\n"
        "a\nThe secretary shall file an annual administration report;\n"
        "b\nThe secretary shall publish a copy of the plan.\n"
    )
    raw, stripped = (
        [
            branch.text
            for branch in sc.recognize_source_structure(text, corpus_citation_path=unit)
            if branch.path == ("b",)
        ]
        for text in (body, body.strip())
    )
    assert raw != stripped
    digest = rows.text_sha256(body)
    valid = _row("b", stripped[0], citation_path=unit, source_sha256=digest)
    old = {**valid, "branch_sha256": "1" * 64, "withdrawn": "It states a rule."}
    base = {
        f"unit-classification/{document}.json": _file(valid, old, document=document)
    }
    module = MODULE_TEXT.replace(UNIT, unit).replace(
        "us:regulations/7-cfr/273/90/a", "nz:statutes/act/public/2018/0032/section/71/b"
    )
    head = {"nz/statutes/act/public/2018/0032/section/71.yaml": module}
    assert _guard(tmp_path, monkeypatch, base, head, source=body) == []
    (tmp_path / "second").mkdir()
    changed = body.replace("the plan", "the plan and pay 10 dollars")
    assert _guard(tmp_path / "second", monkeypatch, base, head, source=changed)


def test_the_guard_passes_the_authenticated_act_name(monkeypatch):
    unit = "us-ms/statute/27-7-5"
    text = (
        "(a) For calendar year 2030 and later, except as otherwise provided in "
        "Section 2 of this act, the rate shall be three percent (3%)."
    )
    payload = {
        "module": {
            "deferred_outputs": [
                {
                    "output": "us-ms:statutes/27-7-5/a#rate",
                    "reason": f"{unit}(a) cannot be encoded because Section 2 of "
                    "the 2025 act is unavailable.",
                }
            ]
        }
    }
    vintage = {"law_vintage": {"bill": "House Bill 1", "legislature": "2025 Session"}}

    def unproven(metadata):
        source = SimpleNamespace(
            body=text,
            resolved_text_sha256="0" * 64,
            row=SimpleNamespace(version=VERSION),
            to_attestation=lambda: {"row": {"metadata": metadata}},
        )
        monkeypatch.setattr(cli, "resolve_local_corpus_source", lambda *_: source)
        return cli._guard_unproven_deferrals(payload, unit, None, ())

    assert unproven({}) == [("a",)]
    assert unproven(vintage) == []


def test_a_module_with_another_spelling_of_the_unit_is_refused(tmp_path, monkeypatch):
    base = {PATH: _file(WITHDRAWN)}
    head = {MODULE: MODULE_TEXT.replace(UNIT, f"/{UNIT}")}
    (issue,) = _guard(tmp_path, monkeypatch, base, head)
    assert "is not named" in issue


def test_only_classification_files_enter_the_folder():
    other = "unit-classification/README.md"
    assert "holds only" in _changes(None, b"text", other)[0]
    assert _changes(b"text", None, other) == []


def test_an_unreadable_unit_with_a_withdrawal_is_refused(tmp_path, monkeypatch):
    base = {PATH: _file(WITHDRAWN)}
    (issue,) = _guard(tmp_path, monkeypatch, base, {MODULE: MODULE_TEXT}, source=None)
    assert "no such unit" in issue


@pytest.mark.parametrize("base", [True, False])
def test_the_guard_refuses_a_deleted_file(tmp_path, base):
    # Without a base ref the work tree is compared with its own commit.
    with pytest.MonkeyPatch.context() as patch:
        before = {PATH: _file(_row())}
        (issue,) = _guard(tmp_path, patch, before, {PATH: None}, base=base)
    assert "was deleted" in issue


def test_the_guard_reads_no_row_for_a_module_without_deferrals(tmp_path, monkeypatch):
    plain = MODULE_TEXT.replace("deferred_outputs", "notes")
    head = {PATH: _file(_row()), MODULE: plain}
    assert _guard(tmp_path, monkeypatch, {}, head) == []


def test_a_failed_git_query_is_not_an_absent_row(tmp_path):
    for query in cli._guard_classification_reader(tmp_path, "0" * 40):
        with pytest.raises(rows.ReviewedRowError, match="Git cannot read"):
            query(*([PATH] if query.__name__ == "read" else []))


def test_the_folder_has_its_place_in_the_repository_models():
    assert audit_unread_class(PATH) == "tree unit-classification/"
    assert rows.CLASSIFICATION_ROOT in CONTROL_PLANE_ROOT_DIRECTORIES


def test_the_validator_reads_the_rows_of_its_own_checkout(tmp_path, monkeypatch):
    checkout = tmp_path / "rulespec-us"
    _load(checkout, _file(_row()))
    (checkout / "us/regulations").mkdir(parents=True)

    class Release:
        pass

    source = SimpleNamespace(
        resolved_text_sha256=rows.text_sha256(SOURCE),
        row=SimpleNamespace(version=VERSION),
    )
    monkeypatch.setattr(vp, "LocalCorpusRelease", Release)
    monkeypatch.setattr(vp, "resolve_local_corpus_source", lambda *_: source)
    pipeline = object.__new__(vp.ValidatorPipeline)
    pipeline.policy_repo_path = checkout / "us"
    pipeline.local_corpus_release = Release()

    reviewed = pipeline._complete_source_reviewed_duty_rows(UNIT)
    assert reviewed.proves(("a",), DUTY_TEXT)

    source.row.version = "another"
    assert pipeline._complete_source_reviewed_duty_rows(UNIT) is None
    (checkout / PATH).write_bytes(b"{")
    assert pipeline._complete_source_reviewed_duty_rows(UNIT) is None
    pipeline.local_corpus_release = None
    assert pipeline._complete_source_reviewed_duty_rows(UNIT) is None


def _release(tmp_path, body):
    release = _write_test_corpus_release(
        tmp_path, [{"citation_path": UNIT, "body": body}]
    )
    return release, resolve_local_corpus_source(UNIT, release)


@pytest.mark.parametrize("tail", ["", "\n"])
def test_the_complete_source_analysis_uses_the_rows(tmp_path, tail):
    release, source = _release(tmp_path, SOURCE + tail)
    root = _canonical_rulespec_content_root(tmp_path, "us")
    bound = {
        "source_sha256": source.resolved_text_sha256,
        "corpus_row_version": source.row.version,
    }
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path,
        local_corpus_release=release,
        enable_oracles=False,
        require_complete_source_unit=True,
    )

    def refused(row):
        checkout = vp._rulespec_checkout_root_for_active_path(root)
        (checkout / PATH).parent.mkdir(parents=True, exist_ok=True)
        (checkout / PATH).write_bytes(_file(row))
        with vp._authoritative_corpus_scope(release):
            analysis = pipeline._complete_source_unit_analysis(
                MODULE_TEXT, validation_source_texts=None, test_cases=[]
            )
        return [
            issue
            for issue in analysis.issues
            if getattr(issue, "check", None) == sc.CHECK_DEFERRAL_REASON_IMPRECISE.id
        ]

    assert refused(_row(**bound)) == []
    assert len(refused(_row(**bound, withdrawn="It states a rule."))) == 1
