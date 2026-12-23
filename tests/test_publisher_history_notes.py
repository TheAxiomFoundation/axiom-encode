"""The publisher's amendment notes in the prompt, and starts on an as-at date.

The kites Acts are made up. The rows have the shape that axiom-corpus stores for
New Zealand's legislation; each of the row's three dates is another day here, so
a test shows which one it is about.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import checks
from axiom_encode.corpus_resolver import (
    ActiveCorpusBodyRow,
    CorpusRowIdentity,
    resolve_local_corpus_source,
)
from axiom_encode.harness import evals
from axiom_encode.harness import publisher_history_notes as phn
from axiom_encode.harness import validator_pipeline as vp
from tests.test_evals import (
    _canonical_rulespec_content_root,
    _write_test_corpus_release,
)

CHECK_ID = "complete-source-unit:effective-date/start-is-as-at-date"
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

    records = [_record(raw) for raw in rows]
    return phn.publisher_history_notes(records[-1], lambda: records)


def _rule(start, name="credit", proof=None, **version):
    rule = {"name": name, "kind": "parameter", "dtype": "Money"}
    if proof:
        kind, excerpt = proof
        source = {"corpus_citation_path": f"{ACT}/section/mk-2", "excerpt": excerpt}
        rule["metadata"] = {"proof": {"atoms": [{"kind": kind, "source": source}]}}
    return rule | {"versions": [version or {"effective_from": start, "formula": "77"}]}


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
    mine = [issue for issue in analysis.issues if issue.check == CHECK_ID]
    return mine, [issue for issue in analysis.issues if issue.check != CHECK_ID]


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
    assert "The publisher prints no amendment note for this unit. Start" in bare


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


SCHEDULE = f"{ACT}/schedule/4"
CLAUSE = f"{SCHEDULE}/part/6/clause/2"
ON_THE_DAY = ("Schedule 4: replaced, on 7 May 2026, by section 9 of an Act.", VERSION)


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


def test_without_a_release_or_a_row_there_are_no_notes(tmp_path):
    release = _write_test_corpus_release(tmp_path, [_raw(notes=[])])
    assert phn.corpus_publisher_history_notes(UNIT, release) is not None
    assert phn.corpus_publisher_history_notes(UNIT, None) is None
    assert phn.corpus_publisher_history_notes(f"{ACT}/section/zz-9", release) is None


def test_the_check_is_declared_and_blocks():
    check = checks.get_check(CHECK_ID)
    assert check is phn.CHECK_START_IS_AS_AT_DATE
    assert check.enforcement == "blocking"
    assert "axiom_encode.harness.publisher_history_notes" in checks.CHECK_MODULES


# --------------------------------------------------------------------------
# The prompt
# --------------------------------------------------------------------------

ERAS = "encode the affected value\n  as a dated parameter with one version for each era"
COPIED_DATE_FIRST = "Prefer the earliest scaffold date"
STOP = "This fallback never applies to behavior derived from an amending provision"


def _prompt(tmp_path, rows, *, acts=(), precedent=False, path=UNIT, injected=True):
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
    )
    return SimpleNamespace(text=prompt, workspace=workspace)


def test_the_prompt_shows_the_notes_as_plain_text(tmp_path):
    prompt = _prompt(tmp_path, [_document([ON_THE_DAY]), _raw(notes=[OLD, NEW])])
    block = "\n".join(
        [
            "=== BEGIN Publisher's amendment notes ===",
            "Notes on this provision, newest first:",
            f"- {NEW[0].replace(chr(0xFEFF), '')}",
            f"- {OLD[0]}",
            "Notes on the schedule or part above it, those that name this provision "
            "first, then newest first:",
            "(none printed)",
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
    shown = (prompt.workspace.root / "publisher-history-notes.txt").read_text()
    assert shown.strip() in block
    assert ("publisher-history-notes.txt", len(shown), "required") in (
        prompt.workspace.input_accounting
    )


def test_the_prompt_says_one_thing_about_starts(tmp_path):
    rows = [_document(), _raw(notes=[NEW])]
    plain = _prompt(tmp_path / "a", rows).text
    for needle in (
        "`./source.txt` is today's wording.",
        '"(with effect on 1 April 2008), on 21 December 2010" gives 2008-04-01.',
        "Write no version for it and do not guess it.",
        "a note on the schedule or part above it that names it",
        "does not move the start of a rule that quotes none of its words",
        "`version_date`, `expression_date` and `source_as_of` are never a start",
        "is not a commencement date either",
        "use `effective_from: '0001-01-01'`",
        "Do not quote a note in a proof excerpt",
        "Put every companion test period on or after the start you choose.",
    ):
        assert plain.count(needle) == 1, needle
    copied = _prompt(tmp_path / "b", rows, precedent=True).text
    assert "`2019-01-01`" in copied
    assert "effective date, follow the publisher's amendment notes." in copied
    for text in (plain, copied):
        for opposite in (ERAS, COPIED_DATE_FIRST, STOP):
            assert opposite not in text, opposite


def test_an_amending_act_in_the_prompt_keeps_its_own_instructions(tmp_path):
    act = evals.CorpusAmendmentDocument(
        citation_path="nz/statute/act/public/2026/0054/section/3",
        title="Kites Amendment Act 2026",
        expression_date=EXPRESSION,
        metadata={},
        body="In section MK 1(1), replace $77 with $99.",
    )
    text = _prompt(tmp_path, [_raw(notes=[NEW])], acts=[act]).text
    assert "=== BEGIN Post-consolidation amendment acts" in text
    assert "- When amendment context shows a textual change to the\n" in text
    assert ERAS in text
    assert "provision metadata or amendment context" not in text
    assert "=== BEGIN Publisher's amendment notes ===" in text


@pytest.mark.parametrize("notes", [None, [NEW]], ids=["no keys", "a manual"])
def test_other_rows_keep_the_earlier_prompt(tmp_path, notes):
    path = UNIT if notes is None else "nz/manual/kites/page-1"
    for precedent in (False, True):
        rows = [_raw(path, notes=notes)]
        prompt = _prompt(
            tmp_path / str(precedent), rows, path=path, precedent=precedent
        )
        assert "amendment notes" not in prompt.text
        assert "publisher_history_notes" not in prompt.text
        assert "provision metadata or amendment context" in prompt.text
        assert not (prompt.workspace.root / "publisher-history-notes.txt").exists()
        if notes is None:
            assert (COPIED_DATE_FIRST if precedent else STOP) in prompt.text


def test_the_notes_go_where_the_other_corpus_context_goes(tmp_path):
    prompt = _prompt(tmp_path, [_raw(notes=[NEW])], injected=False)
    assert "amendment notes" not in prompt.text
    assert STOP in prompt.text


def test_the_limit_keeps_the_newest_and_counts_the_rest():
    long = [
        (f"Section MK 1({n}): amended, on x, by {'y' * 600}.", f"20{n}-01-01")
        for n in range(10, 30)
    ]
    undated = ("Section MK 1(99): amended, by an undated Act.", None)
    above = _raw(SCHEDULE, None, [ON_THE_DAY, OLD])
    text = _notes(above, _raw(CLAUSE, notes=[*long, undated])).render()
    lines = text.splitlines()
    assert lines[1] == f"- {undated[0]}"
    assert [line[15:17] for line in lines[2:11]] == [str(n) for n in range(29, 20, -1)]
    assert lines[11] == "(11 more don't fit and are left out here.)"
    assert lines[13] == "(2 more don't fit and are left out here.)"
    assert sum(len(line) - 2 for line in lines[1:11]) <= phn.NOTES_TEXT_LIMIT
    exact = [("n" * (phn.NOTES_TEXT_LIMIT - 1), "2020-01-01"), ("m", "2019-01-01")]
    assert "left out" not in _notes(_raw(notes=exact)).render()
    assert "(1 more " in _notes(_raw(notes=[*exact, ("k", "2018-01-01")])).render()


def test_a_note_above_that_names_the_unit_comes_first():
    named = "Schedule 4 Kite string: inserted, on 1 July 2023, by the Reel Act 2023."
    schedule = _raw(SCHEDULE, None, [(named, "2023-07-01"), ON_THE_DAY])
    unit = _raw(f"{SCHEDULE}/definition/kite-string", notes=[], heading="Kite string")
    notes = _notes(_document(), schedule, unit)
    assert notes.notes == ([], [named, ON_THE_DAY[0]])
    assert notes.render().splitlines()[:2] == [
        "Notes on this provision, newest first:",
        "(none printed)",
    ]
    # The amending Act's name doesn't count, and a unit's own notes keep their order.
    other = _raw(f"{SCHEDULE}/definition/reel", notes=[], heading="Reel")
    assert _notes(schedule, other).notes == ([], [ON_THE_DAY[0], named])
    own = _raw(notes=[(named, "2023-07-01"), NEW], heading="Kite string")
    assert _notes(own).notes[0][1] == named


def test_the_first_valid_date_can_be_missing():
    row = _raw(notes=[], document_first_valid_date=None)
    assert _notes(row).first_valid_date is None
    assert _notes(row).render().endswith("the publisher holds: not known")
    assert _notes(_raw(notes=[])).first_valid_date == date(2008, 4, 1)
