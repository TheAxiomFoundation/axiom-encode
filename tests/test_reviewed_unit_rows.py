"""Reviewed duty rows: what a row proves, and what it does not."""

from __future__ import annotations

import json
import subprocess
from types import SimpleNamespace

import pytest

from axiom_encode import cli
from axiom_encode import reviewed_unit_rows as rows
from axiom_encode.content_merge_guard import CONTROL_PLANE_ROOT_DIRECTORIES
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.unit_classification import SCHEMA
from axiom_encode.validation_waiver_scope import audit_unread_class
from tests.reviewed_row_fixtures import duty_rows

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


def test_a_row_can_be_added_and_withdrawn_only():
    base = _file(_row())
    other = _row(branch="c")
    withdrawn = _row(withdrawn="It states a rule.")

    def issues(before, after):
        return rows.classification_change_issues(PATH, before, after)

    assert issues(None, base) == []
    assert issues(base, _file(_row(), other)) == []
    assert issues(base, _file(withdrawn)) == []
    assert "was deleted" in issues(base, _file(other))[0]
    assert "was edited" in issues(base, _file(_row(reason="Another.")))[0]
    assert "stays withdrawn" in issues(_file(withdrawn), base)[0]
    assert "not deleted" in issues(base, None)[0]
    assert issues(base, b"{") != []
    assert rows.classification_change_issues("unit-classification/x.yaml", None, b"")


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


def _git(root, *arguments):
    done = subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.org", *arguments],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )
    return done.stdout.strip()


def _guard(root, base_files, head_files):
    root.mkdir(exist_ok=True)
    _git(root, "init", "-q")
    for files in (base_files, head_files):
        for relative, raw in files.items():
            target = root / relative
            if raw is None:
                target.unlink()
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(raw if isinstance(raw, bytes) else raw.encode())
        _git(root, "add", "-A")
        _git(root, "commit", "-q", "--allow-empty", "-m", "x")
    return cli._guard_reviewed_row_issues(
        root,
        sorted(head_files),
        base_ref=_git(root, "rev-parse", "HEAD~1"),
        roots=("regulations", "statutes"),
    )


def test_the_guard_admits_a_module_with_its_row_on_the_base(tmp_path):
    assert _guard(tmp_path, {PATH: _file(_row())}, {MODULE: MODULE_TEXT}) == []


def test_the_guard_refuses_a_module_with_its_own_row(tmp_path):
    issues = _guard(tmp_path, {}, {PATH: _file(_row()), MODULE: MODULE_TEXT})
    assert len(issues) == 1 and "land the classification rows first" in issues[0]


def test_the_guard_refuses_a_module_after_the_withdrawal_of_its_row(tmp_path):
    base = {PATH: _file(_row(withdrawn="It states a rule."))}
    issues = _guard(tmp_path, base, {MODULE: MODULE_TEXT})
    assert len(issues) == 1 and "withdrawn: It states a rule." in issues[0]


def test_the_guard_refuses_a_deleted_row(tmp_path):
    issues = _guard(tmp_path, {PATH: _file(_row())}, {PATH: None})
    assert len(issues) == 1 and "not deleted" in issues[0]


def test_the_guard_reads_no_row_for_a_module_without_deferrals(tmp_path):
    plain = MODULE_TEXT.replace("deferred_outputs", "notes")
    assert _guard(tmp_path, {}, {PATH: _file(_row()), MODULE: plain}) == []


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
    monkeypatch.setattr(
        vp, "_rulespec_checkout_root_for_active_path", lambda path: path.parent
    )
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
