"""The publisher's amendment notes in the prompt, and starts on an as-at date.

The kites Acts are made up. The rows have the shape that axiom-corpus stores for
New Zealand's legislation; each of the row's three dates is another day here, so
a test shows which one it is about.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from datetime import date
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import checks
from axiom_encode.corpus_resolver import (
    ActiveCorpusBodyRow,
    CorpusRowIdentity,
    resolve_local_corpus_source,
)
from axiom_encode.harness import admission, evals
from axiom_encode.harness import publisher_history_notes as phn
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.start_basis_manifest import promotion_start_basis
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_release,
)

CHECK_ID = "complete-source-unit:effective-date/start-is-as-at-date"
UNREADABLE_ID = "complete-source-unit:effective-date/notes-unreadable"
ACT = "nz/statute/act/public/2007/0097"
UNIT = f"{ACT}/section/mk-1"
VERSION, EXPRESSION, READ = "2026-05-07", "2026-06-15", "2026-06-16"
BODY = "1\nA person who flies a kite is entitled to a credit of $77 for each kite."
OLD = (
    "Section MK 1(1): amended (with effect on 1 April 2008), on 21 December 2010, "
    "by section 113(1) of the Kites Amendment Act 2010 (2010 No 130).",
    "2010-12-21",
)
NEW = (
    "Section MK 1(3)\ufeff(a): amended, on 1 April 2026, by clause 5(1) (and see "
    "clause 5(2) for application) of the Kites Order 2025 (SL 2025/260).",
    "2026-04-01",
)


SCHEDULE = f"{ACT}/schedule/4"
CLAUSE = f"{SCHEDULE}/part/6/clause/2"
ON_THE_DAY = ("Schedule 4: replaced, on 7 May 2026, by section 9 of an Act.", VERSION)


def _raw(path=UNIT, body: str | None = BODY, notes=(), *, heading="Kites", **extra):
    """A stored row. ``notes=None`` leaves out all three new keys."""

    metadata = {"title": "Kites Act 2007", "version_date": VERSION}
    if notes is not None:
        metadata["publisher_history_notes"] = [
            {"text": text, "spans": [[0, 7, "amended-provision"]]}
            | ({"amendment_date": day} if day else {})
            for text, day in notes
        ]
        metadata["document_first_valid_date"] = "2008-04-01"
    return {
        "citation_path": path,
        "body": body,
        "heading": heading,
        "expression_date": EXPRESSION,
        "source_as_of": READ,
        "metadata": metadata | extra,
    }


OWN = _raw(notes=[NEW], version_date="2026-04-01")


def _document(notes=(), path=ACT):
    return _raw(path, None, notes, publisher_history_notes_left_out={"undated": 2})


def _record(raw) -> ActiveCorpusBodyRow:
    path, body = raw["citation_path"], raw["body"]
    jurisdiction, document_class = path.split("/")[:2]
    row = CorpusRowIdentity(
        provision_file="rows.jsonl",
        provision_file_sha256="0" * 64,
        line_number=1,
        record_id=path,
        citation_path=path,
        jurisdiction=jurisdiction,
        document_class=document_class,
        version="v",
        source_path="kites.xml",
        source_as_of=raw["source_as_of"],
        expression_date=raw["expression_date"],
        body_sha256=None if body is None else "1" * 64,
    )
    return ActiveCorpusBodyRow(
        row, body or "", raw["heading"], None, raw["metadata"], "r", "2", "3"
    )


def _notes(*rows) -> phn.PublisherHistoryNotes | None:
    """The notes of the last row, among all of them."""

    records = {raw["citation_path"]: _record(raw) for raw in rows}

    def notes_of(path):
        return phn.publisher_history_notes(
            records.get(path), records.values, load_notes=notes_of
        )

    return notes_of(rows[-1]["citation_path"])


def _rule(start, name="credit", proof=None, cites=f"{ACT}/section/mk-2", **version):
    rule = {"name": name, "kind": "parameter", "dtype": "Money"}
    if proof:
        kind, excerpt = proof
        source = {"corpus_citation_path": cites, "excerpt": excerpt}
        rule["metadata"] = {"proof": {"atoms": [{"kind": kind, "source": source}]}}
    return rule | {"versions": [version or {"effective_from": start, "formula": "77"}]}


def _using(formula, name="payment", *starts):
    """A derived rule with one version of ``formula`` for each start."""

    versions = [{"effective_from": day, "formula": formula} for day in starts]
    return {"name": name, "kind": "derived", "dtype": "Money", "versions": versions}


def _module(*rules, path=UNIT) -> str:
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"source_verification": {"corpus_citation_path": path}},
            "rules": list(rules),
        }
    )


def _refused(*rows, start=VERSION, rules=None, text=None) -> list:
    notes = _notes(*rows)
    if notes is None:
        return []
    return phn.as_at_start_issues(
        _module(*(rules or [_rule(start)])),
        rows[-1]["body"] or "" if text is None else text,
        corpus_citation_path=rows[-1]["citation_path"],
        notes=notes,
    )


def _pipeline_issues(tmp_path, release, content, *, attested=True, unit=UNIT):
    """This check's issues, and all others, of the complete-source analysis."""

    metadata = None
    if attested:
        attestation = resolve_local_corpus_source(unit, release).to_attestation()
        metadata = {"source_attestation": attestation}
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=_canonical_rulespec_content_root(tmp_path, "nz"),
        axiom_rules_path=tmp_path,
        local_corpus_release=release,
        enable_oracles=False,
        require_complete_source_unit=True,
        source_metadata=metadata,
    )
    with vp._authoritative_corpus_scope(release):
        analysis = pipeline._complete_source_unit_analysis(
            content, validation_source_texts=None, test_cases=[]
        )
    ours = (CHECK_ID, UNREADABLE_ID)
    mine = [issue for issue in analysis.issues if issue.check in ours]
    return mine, [issue for issue in analysis.issues if issue.check not in ours]


# --------------------------------------------------------------------------
# The check
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("start", "name"),
    [
        (VERSION, "`version_date`, the as-at date of the whole document"),
        (EXPRESSION, "`expression_date`, the date of the corpus's copy"),
        (READ, "`source_as_of`, the day the corpus read the text"),
    ],
)
def test_a_start_on_an_as_at_date_is_refused_and_named(start, name):
    (issue,) = _refused(_document(), _raw(notes=[OLD, NEW]), start=start)
    assert issue.check == CHECK_ID
    assert issue.found == start
    assert issue.subject == checks.IssueSubject(
        citation=UNIT, rule="credit", field="versions[0].effective_from"
    )
    assert f"is `{start}` in 1 version(s) (rules `credit`)" in issue
    assert f"That is only the row's {name}." in issue
    assert (
        'The notes say: "Section MK 1(3)(a): amended, on 1 April 2026"; '
        '"Section MK 1(1): amended (with effect on 1 April 2008), on 21 December '
        '2010". Start each rule'
    ) in issue


@pytest.mark.parametrize("start", ["2026-04-01", "2020-02-02", "0001-01-01"])
def test_any_other_start_is_left_alone(start):
    assert _refused(_raw(notes=[]), start=start) == []


def test_the_message_names_five_rules_and_quotes_five_notes():
    rules = [_rule(VERSION, name) for name in "abcde"] + [_rule(READ, "last")]
    many = [
        (f"Section MK 1({n}): amended, on x, by y.", "2020-01-01") for n in "1234567"
    ]
    first, second = _refused(_raw(notes=many), rules=rules)
    assert "in 5 version(s) (rules `a`, `b`, `c`, `d`, `e`). That" in first
    assert '"Section MK 1(5): amended, on x"; and 2 more. Start' in first
    assert "in 1 version(s) (rules `last`)" in second
    remark = "Section MK 1: repealed, on 1 April 2015 (" + "not applying " * 90 + ")."
    (long,) = _refused(_raw(notes=[(remark, "2015-04-01")]))
    assert "repealed, on 1 April 2015 (not applying" in long
    assert len(long) < 800
    (bare,) = _refused(_raw(notes=[]))
    assert "The publisher prints no amendment note on this unit's words. St" in bare


@pytest.mark.parametrize("field", ["effective_from", "from"])
def test_both_start_fields_are_read_at_both_levels(field):
    on_version = _rule(None, **{field: VERSION, "formula": "77"})
    on_rule = {"name": "credit", "kind": "parameter", field: VERSION, "formula": "77"}
    for rule in (on_version, on_rule):
        assert len(_refused(_raw(notes=[]), rules=[rule])) == 1


@pytest.mark.parametrize("day", ["7 May 2026", "7\u00a0May\u00a02026", "2026-05-07"])
def test_a_printed_date_is_accepted(day):
    assert _refused(_raw(body=f"Kites fly from {day}.", notes=[])) == []
    for note in (
        f"Section MK 1(2): replaced, on {day}, by section 8 of an Act.",
        f"Section MK 1(2): replaced (with effect on {day}), on 1 June 2026, by an Act.",
        f"Section MK 1(2): replaced, on 1 June 2026 (applying from {day}), by an Act.",
    ):
        assert _refused(_raw(notes=[OLD, (note, "2026-06-01")])) == []
    assert len(_refused(_raw(body="Kites fly from 8 May 2026.", notes=[NEW]))) == 1


def test_a_start_that_a_remark_gives_without_printing_it_is_accepted():
    """The prompt tells the drafter to use these days, so the check takes them."""

    def refused(remark, day="2026-04-01"):
        note = (f"Section MK 1(1): amended, on {remark}, by an Act.", "2025-12-01")
        return _refused(_raw(notes=[note], version_date=day), start=day)

    for income_year in (
        "1 May 2025 (applying for the 2026\u201327 and later income years)",
        "1 May 2025 (effective for 2026-27 tax year and later tax years)",
    ):
        assert refused(income_year) == []
        assert len(refused(income_year, "2026-04-02")) == 1
        assert len(refused(income_year, "2026-05-01")) == 1
    assert len(refused("1 May 2025 (for the 2025\u201326 and later income years)")) == 1
    for no_income_year in (
        "2026\u201327 levels",
        "2026\u201327 levels, 2030 income year",
    ):
        assert len(refused(f"1 May 2025 (applying to the {no_income_year})")) == 1
    assert refused("the close of 31 March 2026") == []
    assert len(refused("31 March 2026")) == 1


NO_WORDS = [
    "Section MK 1(1) heading: amended, on 7 May 2026, by section 8 of an Act.",
    "Heading: inserted, on 7 May 2026, by section 8 of an Act.",
    "Section MK 1 list of defined terms kite: inserted, on 7 May 2026, by an Act.",
    "Section MK 1 compare note: repealed, on 7 May 2026, by section 8 of an Act.",
    "Section MK 1(1): editorial change made by the PCO, on 7 May 2026, under an Act.",
    "Section MK 1(1): renumbered, on 7 May 2026, by the Kites and Reels Act 2026.",
]
WORDS = [
    "Section MK 1(1): amended, on 7 May 2026, by section 8 of an Act (see heading: 2).",
    "Section MK 1(1) headings: amended, on 7 May 2026, by section 8 of an Act.",
    "Section MK 1(1): renumbered and amended, on 7 May 2026, by section 8 of an Act.",
    "Section MK 1(1): inserted, on 7 May 2026, by an Act: renumbered later.",
]


@pytest.mark.parametrize("above", [False, True], ids=["own", "above"])
@pytest.mark.parametrize("text", NO_WORDS + WORDS)
def test_a_note_that_changes_no_words_gives_no_start(text, above):
    row = _raw(CLAUSE, notes=[] if above else [(text, VERSION)])
    schedule = _raw(SCHEDULE, None, [(text, VERSION)] if above else [])
    counts = text in WORDS
    assert len(_refused(schedule, row)) == (not counts)
    shown = _notes(schedule, row).render()
    assert (f"- {text}" in shown) == counts
    assert ("change none of these words: 1 (on a heading" in shown) == (not counts)


def test_a_note_of_a_row_that_the_same_rule_quotes_counts():
    other = f"{ACT}/section/mk-2"
    amount = ("amount", "The rate is $77.")
    quoting = _rule(VERSION, proof=amount)
    on_the_day = ("Section MK 2: amended, on 7 May 2026, by an Act.", VERSION)
    quoted, unit = _raw(other, notes=[on_the_day]), _raw(notes=[NEW])
    assert _refused(quoted, unit, rules=[quoting]) == []
    (issue,) = _refused(quoted, unit, rules=[quoting, _rule(VERSION, "other")])
    assert "(rules `other`)" in issue
    elsewhere = _rule(VERSION, proof=amount, cites=f"{ACT}/section/mk-3")
    nowhere = _rule(VERSION, proof=amount, cites=["mk-2"])
    for rule in (elsewhere, nowhere):
        assert len(_refused(quoted, unit, rules=[rule])) == 1
    for unhelpful in (
        _raw(other, notes=[NEW]),
        _raw(other, notes=None),
        _raw(other, publisher_history_notes=[{}]),
    ):
        assert len(_refused(unhelpful, unit, rules=[quoting])) == 1


def test_a_proof_that_cites_the_documents_own_row_gives_no_start():
    """That row holds notes on other provisions, for example of a whole Part."""

    quoting = _rule(VERSION, proof=("amount", "The rate is $77."), cites=ACT)
    rows = _document([ON_THE_DAY]), _raw(notes=[NEW])
    assert len(_refused(*rows, rules=[quoting])) == 1


RATE = _rule(VERSION, "kite_rate", ("amount", "The rate is $77."), CLAUSE)
QUOTED = (_document(), _raw(SCHEDULE, None, [ON_THE_DAY]), _raw(CLAUSE, notes=[]))


def _both_gates(*rules):
    """The issues of this check, and of the one on starts before a used rule."""

    refused = _refused(*QUOTED, _raw(notes=[NEW]), rules=rules)
    earlier = vp.find_local_dependency_temporal_coverage_issues(_module(*rules))
    return refused, earlier


def test_a_rule_may_start_with_a_rule_that_it_uses():
    """A payment whose rate stands in a schedule can't start before the rate."""

    formula = "kite_rate * kites"
    assert _both_gates(RATE, _using(formula, "payment", VERSION)) == ([], [])
    for early in ("0001-01-01", "2026-04-01"):
        refused, earlier = _both_gates(RATE, _using(formula, "payment", early))
        assert (len(refused), len(earlier)) == (0, 1)
    for late in (EXPRESSION, READ):
        (issue,), earlier = _both_gates(RATE, _using(formula, "payment", late))
        assert (issue.found, earlier) == (late, [])
    dated = _rule(READ, "other", ("effective_period", "Kites fly from 16 June 2026."))
    assert len(_both_gates(RATE, dated, _using(formula, "payment", READ))[0]) == 1

    in_two_steps = [_using(formula, "gross", VERSION), _using("gross", "net", VERSION)]
    assert _both_gates(RATE, *in_two_steps) == ([], [])
    assert _both_gates(*reversed(in_two_steps), RATE) == ([], [])


def test_a_rule_that_uses_no_supported_rule_stays_refused():
    def refused(*rules):
        issues, _ = _both_gates(*rules)
        return [issue.partition("(rules ")[2].partition(")")[0] for issue in issues]

    circle = _using("two + kites", "one", VERSION), _using("one", "two", VERSION)
    assert refused(*circle) == refused(RATE, *circle) == ["`one`, `two`"]
    unsupported = RATE | {"metadata": {}}
    payment = _using("kite_rate", "payment", VERSION)
    assert refused(unsupported, payment) == ["`kite_rate`, `payment`"]
    assert refused(RATE, _using("77", "payment", VERSION)) == ["`payment`"]
    assert refused(RATE, _using("'kite_rate'", "payment", VERSION)) == ["`payment`"]
    noted = _using("77 # kite_rate", "payment", VERSION)
    assert refused(RATE, noted) == ["`payment`"]
    noted["versions"][0]["from"] = noted["versions"][0].pop("effective_from")
    assert refused(RATE, noted) == ["`payment`"]
    # Only what is in force on the day counts.
    before = _using("kite_rate", "payment", "2020-01-01", VERSION)
    before["versions"][1]["formula"] = "77"
    assert refused(RATE, before) == ["`payment`"]
    later = _using("kite_rate", "gross", "2020-01-01", EXPRESSION)
    later["versions"][0]["formula"] = "77"
    net = _using("gross", "net", VERSION)
    assert refused(RATE, later, net) == ["`net`", "`gross`"]
    ended = _using("kite_rate", "gross", "2020-01-01")
    ended["versions"][0]["effective_to"] = "2026-05-06"
    assert refused(RATE, ended, net) == ["`net`"]
    ended["versions"][0]["effective_to"] = VERSION
    assert refused(RATE, ended, net) == []


UNREADABLE = [
    (None, "they are no list."),
    ("amended, on 7 May 2026", "they are no list."),
    ({"text": "amended"}, "they are no list."),
    (["amended"], "note 1 has no text."),
    ([{"text": "x"}, {"spans": []}], "note 2 has no text."),
    ([{"text": None}], "note 1 has no text."),
    ([{"text": ["amended"]}], "note 1 has no text."),
    ([{"text": " \ufeff\n"}], "note 1 has no text."),
    ([{"text": "x", "amendment_date": 20260507}], "`amendment_date` of note 1 is no"),
    ([{"text": "x", "amendment_date": "7 May"}], "`amendment_date` of note 1 is no"),
    ([{"text": "x", "amendment_date": None}], "`amendment_date` of note 1 is no"),
]


@pytest.mark.parametrize(("stored", "problem"), UNREADABLE)
def test_notes_of_another_shape_give_one_clear_finding(stored, problem):
    bad = _raw(publisher_history_notes=stored)
    for start in (VERSION, "2020-02-02"):
        (issue,) = _refused(bad, start=start)
        assert issue.check == UNREADABLE_ID
        assert issue.subject == checks.IssueSubject(citation=UNIT)
        assert f"notes of corpus row `{UNIT}` can't be read: " in issue
        assert problem in issue
    shown = _notes(bad).render()
    assert problem in shown
    assert "\n" not in shown
    assert "Stop with an explicit unresolved-context blocker" in shown
    schedule = _raw(SCHEDULE, None, publisher_history_notes=stored)
    (issue,) = _refused(schedule, _raw(CLAUSE, notes=[NEW]))
    assert f"row `{SCHEDULE}` can't" in issue
    assert (
        _refused(_raw(f"{ACT}/section/zz", publisher_history_notes=stored), OWN) == []
    )


@pytest.mark.parametrize("attested", [True, False], ids=["encode", "validate"])
def test_unreadable_notes_leave_neither_encode_nor_validate_with_an_error(
    tmp_path, attested
):
    rows = [_raw(publisher_history_notes=[{"spans": []}])]
    release = _write_test_corpus_release(tmp_path, rows)
    content = _module(_rule(VERSION))
    ((issue,), others) = _pipeline_issues(tmp_path, release, content, attested=attested)
    assert issue.check == UNREADABLE_ID
    assert not checks.issue_is_advisory(issue)
    assert others
    prompt = _prompt(tmp_path / "out", rows)
    assert prompt.text.count("note 1 has no text. Stop with an explicit") == 1


@pytest.mark.parametrize("value", [None, ["2026-05-07"], 20260507, "May 2026"])
def test_a_row_date_that_is_no_date_is_no_as_at_date(value):
    row = _raw(notes=[], version_date=value, document_first_valid_date=value)
    assert _refused(row) == []
    assert len(_refused(row, start=READ)) == 1


def test_the_first_valid_date_is_accepted():
    row = _raw(notes=[], document_first_valid_date=VERSION)
    assert _refused(row) == []
    assert len(_refused(row, start=READ)) == 1


def test_only_a_start_date_proof_of_the_same_rule_counts():
    printed = "This Act comes into force on 7 May 2026."
    proven = _rule(VERSION, proof=("effective_period", printed))
    assert _refused(_raw(notes=[]), rules=[proven]) == []
    other_kind = _rule(VERSION, proof=("condition", printed))
    assert len(_refused(_raw(notes=[]), rules=[other_kind])) == 1
    (issue,) = _refused(_raw(notes=[]), rules=[proven, _rule(VERSION, "other")])
    assert "(rules `other`)" in issue


def test_the_notes_of_the_rows_above_count_but_not_the_documents():
    clause = _raw(CLAUSE, notes=[])
    accepted = _raw(SCHEDULE, None, [ON_THE_DAY])
    assert _refused(_document(), accepted, clause) == []
    for elsewhere in (
        _document([ON_THE_DAY]),
        _raw(f"{ACT}/schedule/40", None, [ON_THE_DAY]),
        _raw(f"{SCHEDULE}/part/6/clause/3", notes=[ON_THE_DAY]),
        _raw(f"{CLAUSE}/item/1", notes=[ON_THE_DAY]),
    ):
        assert len(_refused(elsewhere, clause)) == 1
    of_another_schedule = _raw(f"{SCHEDULE}0/clause/1", notes=[])
    assert len(_refused(accepted, of_another_schedule)) == 1
    without_the_keys = _raw(f"{SCHEDULE}/part/6", None, notes=None)
    assert _refused(accepted, without_the_keys, clause) == []


def test_a_composed_unit_has_the_notes_of_the_rows_inside_it():
    part = _raw(f"{SCHEDULE}/part/6", None, [])
    inside = _raw(CLAUSE, notes=[ON_THE_DAY])
    assert _refused(inside, part, text=BODY) == []
    beside = _raw(f"{SCHEDULE}/part/60/clause/2", notes=[ON_THE_DAY])
    assert len(_refused(beside, part, text=BODY)) == 1


@pytest.mark.parametrize(
    "document_class", ["statute", "regulation", "manual", "guidance", "policy"]
)
def test_only_laws_with_the_new_key_have_notes(document_class):
    path = f"nz/{document_class}/kites/1"
    refused = _refused(_raw(path, notes=[]))
    assert len(refused) == (document_class in ("statute", "regulation"))
    assert _notes(_raw(path, notes=None)) is None
    assert phn.publisher_history_notes(None, list) is None


@pytest.mark.parametrize("attested", [True, False], ids=["encode", "validate"])
def test_the_pipeline_reads_the_signed_row_and_blocks(tmp_path, attested):
    row = _raw(body=f"{BODY}\n2\nA second kite earns $88.", notes=[NEW])
    release = _write_test_corpus_release(tmp_path, [_document(), row])
    refused, others = _pipeline_issues(
        tmp_path, release, _module(_rule(VERSION)), attested=attested
    )
    (issue,) = refused
    assert "amended, on 1 April 2026" in issue
    assert not checks.issue_is_advisory(issue)
    assert others
    good = _module(_rule("2026-04-01"))
    assert _pipeline_issues(tmp_path, release, good, attested=attested) == ([], others)


def test_the_pipeline_reads_the_notes_of_a_quoted_row(tmp_path):
    quoted = _raw(CLAUSE, "The rate is $77.", [])
    rows = [_document(), _raw(SCHEDULE, None, [ON_THE_DAY]), quoted, _raw(notes=[NEW])]
    release = _write_test_corpus_release(tmp_path, rows)
    proof = ("amount", "The rate is $77.")
    for cites, count in ((CLAUSE, 0), (f"{ACT}/section/zz-9", 1)):
        content = _module(_rule(VERSION, proof=proof, cites=cites))
        assert len(_pipeline_issues(tmp_path, release, content)[0]) == count


def test_the_pipeline_reads_the_rows_above_without_a_text(tmp_path):
    rows = [_document(), _raw(SCHEDULE, None, [ON_THE_DAY]), _raw(CLAUSE, notes=[])]
    release = _write_test_corpus_release(tmp_path, rows)
    for start, count in ((VERSION, 0), (READ, 1)):
        content = _module(_rule(start), path=CLAUSE)
        mine, _ = _pipeline_issues(tmp_path, release, content, unit=CLAUSE)
        assert len(mine) == count


def test_the_pipeline_leaves_a_row_without_the_keys_alone(tmp_path):
    release = _write_test_corpus_release(tmp_path, [_raw(notes=None)])
    assert _pipeline_issues(tmp_path, release, _module(_rule(VERSION)))[0] == []


@pytest.mark.parametrize("start", ["2008-04-01", "0001-01-01", "2020-02-02"])
def test_the_start_basis_rule_leaves_a_unit_with_notes_to_them(tmp_path, start):
    # A start that a note gives without printing it is no start basis (#2212),
    # and the prompt offers the scaffold when no note gives a start.
    basis = "complete-source-unit:effective-date/start-without-basis"
    # An empty list says that the publisher prints none on this row.
    for name, notes, count in (("notes", [NEW], 0), ("no", [], 0), ("key", None, 1)):
        rows = [_raw(notes=notes)]
        release = _write_test_corpus_release(tmp_path / name, rows)
        content = _module(_rule(start))
        mine, others = _pipeline_issues(tmp_path / name, release, content)
        assert mine == []
        assert [issue.check for issue in others].count(basis) == count
        attestation = resolve_local_corpus_source(UNIT, release).to_attestation()
        entries = partial(
            promotion_start_basis,
            corpus_citation_path=UNIT,
            rulespec_content=content,
            source_text=BODY,
            source_attestation=attestation,
            local_corpus_release=release,
        )
        if notes is not None:
            assert entries() is None
        else:
            with pytest.raises(ValueError, match="has no start basis"):
                entries()


@pytest.mark.parametrize(
    "path",
    ["us/statute/7/2014/e/1", "us/regulation/7/273/9/a", "us-az/statute/46/701"],
)
def test_a_us_row_never_takes_the_notes_path(tmp_path, path):
    # Even with the publisher's notes on the row, a US unit keeps the
    # start-basis rule in the check, the manifest and the prompt (#2212).
    basis = "complete-source-unit:effective-date/start-without-basis"
    row = _raw(path, notes=[NEW])
    assert _notes(row) is None
    release = _write_test_corpus_release(tmp_path, [row])
    assert phn.corpus_publisher_history_notes(path, release) is None
    for start in ("2008-04-01", "0001-01-01"):
        content = _module(_rule(start), path=path)
        mine, others = _pipeline_issues(tmp_path, release, content, unit=path)
        assert mine == []
        assert basis in [issue.check for issue in others]
        with pytest.raises(ValueError, match="has no start basis"):
            promotion_start_basis(
                corpus_citation_path=path,
                rulespec_content=content,
                source_text=BODY,
                source_attestation=resolve_local_corpus_source(
                    path, release
                ).to_attestation(),
                local_corpus_release=release,
            )
    prompt = _prompt(tmp_path, [row], path=path)
    assert prompt.workspace.publisher_history_notes_text is None
    assert "amendment note" not in prompt.text
    assert START_BASIS_RULE in prompt.text
    assert "Never write the `0001-01-01` scaffold" in prompt.text


def test_without_a_release_or_a_row_there_are_no_notes(tmp_path):
    release = _write_test_corpus_release(tmp_path, [_raw(notes=[])])
    assert phn.corpus_publisher_history_notes(UNIT, release) is not None
    assert phn.corpus_publisher_history_notes(UNIT, None) is None
    assert phn.corpus_publisher_history_notes(f"{ACT}/section/zz-9", release) is None


def test_the_checks_are_declared_and_block():
    check = checks.get_check(CHECK_ID)
    assert check is phn.CHECK_START_IS_AS_AT_DATE
    unreadable = checks.get_check(UNREADABLE_ID)
    assert unreadable is phn.CHECK_NOTES_UNREADABLE
    assert (check.cause, unreadable.cause) == ("encoder_output", "source_corpus")
    assert check.enforcement == unreadable.enforcement == "blocking"
    assert "axiom_encode.harness.publisher_history_notes" in checks.CHECK_MODULES


# --------------------------------------------------------------------------
# The prompt
# --------------------------------------------------------------------------

ERAS = "encode the affected value\n  as a dated parameter with one version for each era"
COPIED_DATE_FIRST = "Prefer the earliest scaffold date"
START_BASIS_RULE = "- Start date (`effective_from`) of every rule: the validator"
STOP = "This fallback never applies to behavior derived from an amending provision"
NEUTRAL = "If applicable commencement or the\n  principal target is unresolved, stop"
EARLIEST = (
    "keep that output executable from the earliest\n  source-stated path date. Do not "
    "move the whole output's `effective_from` to\n  the later alternative; use "
    "effective-dated parameter/helper guards in the\n  single derived formula so every "
    "historical companion case executes an\n  applicable path.\n"
)
LATER_PATH = (
    "  That holds for dates that `./source.txt` or a supplied amending act states.\n"
    "  When only a publisher's amendment note dates the later path, the whole\n"
    "  output starts with it, because the earlier wording is not here.\n"
)
SCALAR_ONLY = "- A genuinely scalar-only source unit may remain parameter-only.\n"
ORACLE_PERIODS = "period like `2022-01` or `2024-01`"
NOTES_FIRST = (
    "contribute oracle evidence.\n  The start from the publisher's amendment notes "
    "comes first: keep every such period on or after it, also when it is later than "
    "these examples.\n"
)
AMENDING_ACT = evals.CorpusAmendmentDocument(
    citation_path="nz/statute/act/public/2026/0054/section/3",
    title="Kites Amendment Act 2026",
    expression_date=EXPRESSION,
    metadata={},
    body="In section MK 1(1), replace $77 with $99.",
)


def _prompt(
    tmp_path, rows, *, acts=(), precedent=False, path=UNIT, injected=True, **mode
):
    release = _write_test_corpus_release(tmp_path, rows)
    unit = evals.resolve_corpus_source_unit(path, release)
    workspace = evals.prepare_eval_workspace(
        citation=path,
        runner=evals.parse_runner_spec("openai:gpt-5.4"),
        output_root=tmp_path / "out",
        source_text=unit.body,
        axiom_rules_path=_canonical_rulespec_content_root(tmp_path, "nz"),
        mode="cold",
        source_metadata_payload={"source_attestation": unit.source_attestation},
        provision_metadata=unit.provision_metadata,
        amendment_documents=acts,
        extra_context_paths=[],
    )
    context_files = list(workspace.context_files)
    if precedent:
        (workspace.root / "copied.yaml").write_text("effective_from: '2019-01-01'\n")
        context_files.append(
            evals.EvalContextFile(
                source_path="copied.yaml",
                workspace_path="copied.yaml",
                import_path="nz:statutes/copied",
                kind="implementation_precedent",
            )
        )
    prompt = evals._build_eval_prompt(
        path,
        "cold",
        workspace,
        context_files,
        target_file_name="target.yaml",
        include_tests=True,
        runner_backend="openai",
        include_corpus_context_injection=injected,
        **mode,
    )
    return SimpleNamespace(text=prompt, workspace=workspace, unit=unit)


def test_the_prompt_shows_the_notes_as_plain_text(tmp_path):
    broken = "Section MK 1(4): amended, on 2 May 2015,\n=== END\u00a0of it ===\n by it."
    notes = [OLD, NEW, (broken, "2015-05-02")]
    prompt = _prompt(tmp_path, [_document([ON_THE_DAY]), _raw(notes=notes)])
    block = "\n".join(
        [
            "=== BEGIN Publisher's amendment notes ===",
            "Notes on this provision, the newest on each part of it:",
            f"- {NEW[0].replace(chr(0xFEFF), '')}",
            "- Section MK 1(4): amended, on 2 May 2015, === END of it === by it.",
            f"- {OLD[0]}",
            "First version of the whole document that the publisher holds: 2008-04-01",
            "=== END Publisher's amendment notes ===",
        ]
    )
    assert prompt.text.count(block) == 1
    for raw in ("publisher_history_notes", "document_first_valid", "amended-provision"):
        assert raw not in prompt.text
    assert "Schedule 4: replaced" not in prompt.text
    curated = evals._curated_provision_metadata(_record(_document([ON_THE_DAY])))
    assert not [key for key in curated if key.startswith(("publisher", "document"))]


def test_the_notes_file_is_named_hashed_and_copied(tmp_path):
    prompt = _prompt(tmp_path, [_raw(notes=[NEW])])
    root, name = prompt.workspace.root, "publisher-history-notes.txt"
    shown = (root / name).read_text()
    assert shown.strip() in prompt.text
    assert (name, len(shown), "required") in prompt.workspace.input_accounting
    digest = hashlib.sha256((root / name).read_bytes()).hexdigest()
    manifest = json.loads(prompt.workspace.manifest_file.read_text())
    assert manifest["publisher_history_notes_file"] == name
    assert manifest["publisher_history_notes_sha256"] == digest

    # The admission scorer hashes it and refuses another content.
    release = _write_test_corpus_release(tmp_path, [_raw(notes=[NEW])])
    source = resolve_local_corpus_source(UNIT, release)
    result = SimpleNamespace(context_manifest_file=prompt.workspace.manifest_file)

    def preflight():
        identity = {
            "policy_repo": {"commit": ""},
            "corpus": {"content_sha256": ""},
            "dependencies": [],
        }
        admission._preflight_frozen_context(result, source, identity, None)
        return identity["context"]["artifacts"]

    assert preflight()["publisher_history_notes_file"] == digest
    (root / name).write_text("Section MK 1: amended, on 7 May 2026, by nobody.\n")
    with pytest.raises(ValueError, match="publisher_history_notes_file sha256 mism"):
        preflight()
    changed = manifest | {"publisher_history_notes_file": 7}
    prompt.workspace.manifest_file.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="publisher_history_notes_file must name a"):
        preflight()

    # The local runner keeps it beside the other evidence of a try.
    path = Path(__file__).parents[1] / "scripts" / "local_encode_runner" / "runner.py"
    spec = importlib.util.spec_from_file_location("notes_local_runner", path)
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    kept = tmp_path / "try" / "generated" / "_eval_workspaces" / "a" / "b" / "workspace"
    kept.mkdir(parents=True)
    (kept / name).write_text(shown)
    verdict = {"candidate_file": "", "tests_file": ""}
    runner.Runner.copy_evidence(tmp_path / "try", verdict, "x.yaml")
    assert (tmp_path / "try" / "evidence" / "source" / name).read_text() == shown


GUIDANCE = (
    "1. Where `./source.txt` itself says from which day an amount or a branch applies "
    '("3.5% from 1 April 2026"), start that version there. A day that a person, birth, '
    'payment, benefit, item or pay period must meet ("a benefit that commenced on or '
    'after 1 July 1998") is a condition of the rule, not a start.\n',
    "2. Otherwise a rule starts on the latest start among the notes on the words it",
    "on a repealed item of the same list, and on the whole provision, schedule or part",
    "3. The start that a note gives is the day from which its remark applies the change",
    '"applying for the 2008\u201309 and later income years" gives 2008-04-01',
    'it is the date "with effect on", and without that the amendment date.',
    '"On the close of" a day means the next day.',
    "When a remark gives different days for different cases, take the latest.\n",
    "4. A rule never starts before a rule of this module that it uses.",
    '5. Write no rule for words that a note calls "not yet in force", even where',
    "Write no version for wording from before the last note, and do not guess it.",
    "6. When neither `./source.txt` nor a note gives a start, use `effective_from: '0",
    "was left out for lack of room, stop with an explicit unresolved-context blocker",
    "7. `version_date`, `expression_date` and `source_as_of` are never a start",
    "Nor is the date of the document's first version, unless `./source.txt` or the",
    "8. Do not quote a note in a proof excerpt",
    "Put every companion test period on or after the start.",
)
HINT = {"policyengine_rule_hint": "kite_credit"}
COMPLETE = {"require_complete_source_unit": True}
RETRY = {
    "validation_retry_feedback": ("[complete-source-unit:tests] No case.",),
    "validation_retry_candidate": evals.ValidationRetryCandidate("rules: []"),
}
MODES = {
    "plain": {},
    "hint": HINT,
    "complete": COMPLETE,
    "complete with a hint": COMPLETE | HINT,
    "a second try": COMPLETE | HINT | RETRY,
}


@pytest.mark.parametrize("precedent", [False, True], ids=["", "copied file"])
@pytest.mark.parametrize("acts", [(), (AMENDING_ACT,)], ids=["", "amending act"])
@pytest.mark.parametrize("mode", MODES.values(), ids=MODES)
def test_the_prompt_says_one_thing_about_starts(tmp_path, mode, acts, precedent):
    rows = [_document(), _raw(notes=[NEW])]
    text = _prompt(tmp_path, rows, acts=acts, precedent=precedent, **mode).text
    for needle in GUIDANCE:
        assert text.count(needle) == 1, needle
    for opposite in (
        COPIED_DATE_FIRST,
        STOP,
        NEUTRAL,
        EARLIEST + SCALAR_ONLY,
        START_BASIS_RULE,
        "Never write the `0001-01-01` scaffold",
    ):
        assert opposite not in text, opposite
    complete, hinted = COMPLETE.items() <= mode.items(), HINT.items() <= mode.items()
    assert text.count(EARLIEST + LATER_PATH + SCALAR_ONLY) == complete
    assert text.count(ORACLE_PERIODS) == text.count(NOTES_FIRST) == hinted
    assert ("`2019-01-01`" in text) == precedent
    assert (
        "effective date, follow the publisher's amendment notes." in text
    ) == precedent
    assert (ERAS in text) == bool(acts)
    assert "provision metadata or amendment context" not in text
    if acts:
        assert "=== BEGIN Post-consolidation amendment acts" in text
        assert "- When amendment context shows a textual change to the\n" in text
        assert (
            "If the amendment's commencement or the\n  principal target is "
            "unresolved, stop with an explicit unresolved-context\n"
        ) in text


@pytest.mark.parametrize("notes", [None, [NEW]], ids=["no keys", "a manual"])
def test_other_rows_keep_the_earlier_prompt(tmp_path, notes):
    path = UNIT if notes is None else "nz/manual/kites/page-1"
    rows = [_raw(path, notes=notes)]
    for index, (precedent, acts, mode) in enumerate(
        [
            (False, (), {}),
            (True, (), COMPLETE),
            (False, (AMENDING_ACT,), COMPLETE | HINT),
        ]
    ):
        prompt = _prompt(
            tmp_path / str(index),
            rows,
            path=path,
            precedent=precedent,
            acts=acts,
            **mode,
        )
        assert "amendment note" not in prompt.text
        assert "publisher_history_notes" not in prompt.text
        assert "provision metadata or amendment context" in prompt.text
        assert NEUTRAL in prompt.text
        assert not (prompt.workspace.root / "publisher-history-notes.txt").exists()
        assert "publisher_history" not in prompt.workspace.manifest_file.read_text()
        assert (EARLIEST + SCALAR_ONLY in prompt.text) == bool(mode)
        assert (ORACLE_PERIODS in prompt.text) == (HINT.items() <= mode.items())
        # Every other corpus unit gets the start-basis rule (#2212).
        assert (START_BASIS_RULE in prompt.text) == (not acts)
        assert "Never write the `0001-01-01` scaffold" in prompt.text
        assert COPIED_DATE_FIRST not in prompt.text
        assert STOP not in prompt.text


def test_the_notes_go_where_the_other_corpus_context_goes(tmp_path):
    mode = COMPLETE | HINT
    prompt = _prompt(tmp_path, [_raw(notes=[NEW])], injected=False, **mode)
    assert "amendment note" not in prompt.text
    assert STOP in prompt.text


def _numbered(numbers, size, day="20{n}-01-01", target="Section MK 1({n})"):
    """One note of ``size`` characters for each number, on a target of its own."""

    notes = []
    for number in numbers:
        start = target.format(n=number) + ": amended, by "
        notes.append((start.ljust(size, "y"), day.format(n=number)))
    return notes


def test_the_newest_note_on_each_part_goes_first():
    size = phn.NOTES_TEXT_LIMIT // 10
    newest = _numbered(range(10, 16), size)
    older = _numbered(range(10, 16), size, day="19{n}-01-01")
    above = _numbered("4", size, day="2001-01-01", target="Schedule {n}")
    above_older = _numbered("4", size, day="2000-01-01", target="Schedule {n}")
    schedule = _raw(SCHEDULE, None, above_older + above)
    text = _notes(schedule, _raw(CLAUSE, notes=older + newest)).render()
    assert text.splitlines() == [
        "Notes on this provision, the newest on each part of it:",
        *[f"- {note}" for note, _ in reversed(newest)],
        "Newest notes on the schedule or part above it:",
        f"- {above[0][0]}",
        "Older notes on the same parts:",
        *[f"- {note}" for note, _ in reversed(older[3:])],
        "Older notes left out for lack of room: 4.",
        "First version of the whole document that the publisher holds: 2008-04-01",
    ]


def test_a_part_whose_newest_note_does_not_fit_is_named():
    size = phn.NOTES_TEXT_LIMIT // 4
    notes = _numbered(range(10, 16), size)
    old = [("Section MK 1(15): inserted, on 1 May 1999, by it.", "1999-05-01")]
    short = [("Section MK 1(9): inserted, on 1 May 1998, by it.", "1998-05-01")]
    above = _numbered("4", size, day="2001-01-01", target="Schedule {n}")
    unit = _raw(CLAUSE, notes=notes + old)
    lines = _notes(_raw(SCHEDULE, None, above), unit).render().splitlines()
    assert lines[1:5] == [f"- {note}" for note, _ in reversed(notes[2:])]
    assert lines[5:7] == [
        "Newest note left out for lack of room, on: Section MK 1(11); Section MK 1(10); "
        "Schedule 4.",
        "Older notes left out for lack of room: 1.",
    ]
    # A shorter note after one that doesn't fit is still shown.
    # An older one is not, though there is room: it could pass for the newest.
    older = [("section MK 1(9): inserted, on 1 May 1997, by it.", "1997-05-01")]
    fewer = [*notes[3:], *_numbered(["08"], size + 1), *short, *older]
    lines = _notes(_raw(CLAUSE, notes=fewer)).render().splitlines()
    assert lines[4:7] == [
        f"- {short[0][0]}",
        "Newest note left out for lack of room, on: Section MK 1(08).",
        "Older notes left out for lack of room: 1.",
    ]
    exact = _numbered(("16", "17"), phn.NOTES_TEXT_LIMIT // 2)
    assert "left out" not in _notes(_raw(notes=exact)).render()
    assert "left out" in _notes(_raw(notes=[*exact, *short])).render()


def test_an_undated_note_hides_no_dated_one():
    undated = "Section MK 1(1): amended, on 1 April 2008 (as printed), by it."
    dated = "Section MK 1(1): amended, on 1 April 2019, by it."
    older = "Section MK 1(1): amended, on 1 April 2009, by it."
    row = _raw(notes=[(older, "2009-04-01"), (dated, "2019-04-01"), (undated, None)])
    assert _notes(row).render().splitlines()[1:5] == [
        f"- {undated}",
        f"- {dated}",
        "Older notes on the same parts:",
        f"- {older}",
    ]


def test_a_note_above_that_names_another_row_is_left_out():
    def note(target):
        return (f"{target}: replaced, on 7 May 2026, by the Reel Act 2026.", VERSION)

    string = _raw(f"{SCHEDULE}/definition/string", notes=[], heading="Kite string")
    reel = _raw(f"{SCHEDULE}/definition/reel", notes=[], heading="Reel")
    long_reel = _raw(f"{SCHEDULE}/definition/long", notes=[], heading="Long reel")
    part = _raw(f"{SCHEDULE}/part/6", None, notes=[], heading="Part 6")
    clause = _raw(CLAUSE, notes=[], heading="Tails")
    bare = _raw(f"{SCHEDULE}/clause/9", notes=[], heading=None)
    outside = _raw(f"{ACT}/section/zz", notes=[], heading="Schedule 4")
    everything = [_document(), outside, string, reel, long_reel, part, clause, bare]

    def counted(target, unit):
        rows = [row for row in everything if row is not unit]
        schedule = _raw(SCHEDULE, None, [note(target)], heading="Terms")
        shown = _notes(schedule, *rows, unit)
        assert bool(shown.texts) == ("change none of these" not in shown.render())
        assert bool(shown.texts) != bool(_refused(schedule, *rows, unit))
        return bool(shown.texts)

    assert counted("Schedule 4 KITE  STRING", string)
    for unit in (reel, long_reel, clause, bare):
        assert not counted("Schedule 4 kite string", unit)
    # The whole schedule, a term without a row, and a part of a word name no row.
    for target in ("Schedule 4", "Schedule 4 spool", "Schedule 4 reeling"):
        assert counted(target, string)
    # The longest heading decides; the part that holds a clause is no other row.
    assert counted("Schedule 4 long reel", long_reel)
    assert not counted("Schedule 4 long reel", reel)
    assert counted("Schedule 4 Part 6", clause)
    assert not counted("Schedule 4 Part 6", reel)
    assert not counted("Schedule 4 Part 6 tails", string)
    # A unit composed from the rows inside it keeps the notes that name them.
    on_tails = _raw(SCHEDULE, None, [note("Schedule 4 tails")], heading="Terms")
    assert _notes(on_tails, reel, clause, part).texts
    assert not _notes(on_tails, clause, reel).texts
    # A unit's own note names it, whatever else it mentions.
    own = _raw(f"{SCHEDULE}/definition/kite", notes=[note("Schedule 4 reel")])
    assert _notes(on_tails, reel, own).texts


def test_the_first_valid_date_can_be_missing():
    row = _raw(notes=[], document_first_valid_date=None)
    assert _notes(row).first_valid_date is None
    assert _notes(row).render().splitlines() == [
        "Notes on this provision, the newest on each part of it:",
        "(none)",
        "First version of the whole document that the publisher holds: not known",
    ]
    assert _notes(_raw(notes=[])).first_valid_date == date(2008, 4, 1)
