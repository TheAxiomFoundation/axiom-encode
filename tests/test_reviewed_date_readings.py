"""Reviewed readings of printed dates, for the start that a replacement carries.

Every citation, text and record here is made up for these tests.
"""

import json
import re
from datetime import date
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import cli
from axiom_encode import start_basis_manifest as sbm
from axiom_encode.harness import reviewed_date_readings as rdr
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.amendment_start_evidence import AmendmentStarts
from axiom_encode.harness.reviewed_alternative_lists import text_sha256
from tests import test_start_date_basis as basis_tests
from tests.test_start_date_basis import (
    FLOOR,
    SNAPSHOT_CHECK,
    WITHOUT,
    _candidate,
    _row,
    _write,
    evidence,
)

CITE = "us/statute/7/9012/j"
PARENT = "us/statute/7/9012"
# A module that needs no in-force statement for START.
PATH = "us/statutes/7/2012/j.yaml"
UNDECIDED = "us/statutes/7/9012/j.yaml"
RULE = "household_has_elderly_member"
START = "2008-10-01"
TEXT = (
    "The member gets an annuity under the Example Act of 1974, or a pension that "
    "the 1974 Act continued on July 5, 1994."
)
PRINTED = [(TEXT.index("1974"), "1974"), (TEXT.rindex("1974"), "1974")]
PRINTED += [(TEXT.index("July"), "July 5, 1994")]


def module(start=START, name=RULE):
    return f"""format: rulespec/v1
rules:
  - name: {name}
    kind: derived
    dtype: Boolean
    entity: Household
    period: Month
    versions:
      - effective_from: {start}
        formula: has_elderly_member
"""


def record(text=TEXT, printed=PRINTED, **change):
    return {
        "citation_path": CITE,
        "source_text_sha256": text_sha256(text),
        "rule": RULE,
        "dates": [
            {"physical_start": start, "text": found, "reason": "The name of an Act."}
            for start, found in printed
        ],
        "author": "Model A",
        "reviewer": "@reviewer-b",
        "reviewed_at": "2026-12-24",
        "review_evidence": "docs/validator-checks.md",
        **change,
    }


def use(monkeypatch, *records):
    raw = "\n".join(json.dumps(item) for item in records)
    monkeypatch.setattr(rdr, "load", lambda: rdr.parse(raw))


def refused(*, text=TEXT, start=START, path=PATH, replaced=True, name=RULE, **fields):
    """``(check, message)`` of every refused start of the candidate."""

    content = module(start, name)
    fields = {"unit_citation_paths": (CITE, PARENT), **fields}
    return [
        (issue.check, str(issue))
        for issue in sde.date_silent_start_issues(
            yaml.safe_load(content),
            text,
            corpus_citation_path=CITE,
            evidence=evidence(
                replaced_module=sde.ReplacedModule(path, content) if replaced else None,
                **fields,
            ),
            raw_content=content,
        )
    ]


def documents(*starts):
    """A unit with bound documents that state each of these commencement dates."""

    dates = tuple(date.fromisoformat(start) for start in starts)
    return {
        "amendment_context": True,
        "amendment_starts": AmendmentStarts(commencement_dates=dates),
    }


UNREAD = "no reviewed date reading of this rule covers every printed date"


def assert_unread(**arguments):
    [(check, message)] = refused(**arguments)
    assert check == WITHOUT
    assert UNREAD in message


# --------------------------------------------------------------------------
# Known good
# --------------------------------------------------------------------------


def test_a_full_record_carries_the_start(monkeypatch):
    assert_unread()
    use(monkeypatch, record())
    assert refused() == []
    # Outer whitespace is not part of the text.
    assert refused(text=f"\n  {TEXT}\n") == []


SILENT = "The member gets an annuity."
IN_FORCE = {"start": START, "statement": "The section printed it on that date."}
UNSTATED = "no reviewed record states that"


def test_the_default_date_of_2008_needs_a_statement(monkeypatch):
    """Earlier encodes wrote 2008-10-01 by default, also for later rules."""
    silent = {"text": SILENT, "printed": []}

    def message(**arguments):
        [(check, text)] = refused(**{"text": SILENT, "path": UNDECIDED, **arguments})
        assert check == WITHOUT
        return text

    assert UNSTATED in message()
    use(monkeypatch, record(**silent, in_force=IN_FORCE))
    assert refused(text=SILENT, path=UNDECIDED) == []
    # Another date, rule, text, a pending review or a date that the text does
    # not print: the record states nothing.
    for change in (
        {"in_force": {**IN_FORCE, "start": "2008-10-02"}},
        {"in_force": IN_FORCE, "rule": "another_rule"},
        {"in_force": IN_FORCE, "source_text_sha256": text_sha256(TEXT)},
        {"in_force": IN_FORCE, "reviewer": "pending-owner-review", "reviewed_at": None},
        {"in_force": IN_FORCE, "dates": record()["dates"]},
    ):
        use(monkeypatch, {**record(**silent), **change})
        assert UNSTATED in message()
    # The reading of the printed dates is no statement, and the reverse.
    use(monkeypatch, record())
    assert UNSTATED in message(text=TEXT)
    use(monkeypatch, record(printed=[], in_force=IN_FORCE))
    assert UNREAD in message(text=TEXT)
    use(monkeypatch, record(in_force=IN_FORCE))
    assert refused(path=UNDECIDED) == []
    # Another date needs no statement.
    use(monkeypatch)
    assert refused(text=SILENT, path=UNDECIDED, start="2009-10-01") == []


def test_amendment_documents_do_not_replace_the_statement(monkeypatch):
    unit = {"text": SILENT, **documents(START, "2009-10-01")}
    [(check, message)] = refused(**unit, path=UNDECIDED)
    assert check == WITHOUT and START in message
    # The message names the missing statement and offers the other date only.
    assert f"no reviewed record states that `{RULE}` was in force on it" in message
    assert "the `commencement_date` `2009-10-01`" in message
    assert f"the `commencement_date` `{START}`" not in message
    # Another date needs the document only.
    assert refused(**unit, path=UNDECIDED, start="2009-10-01") == []
    for path in sde.IN_FORCE_DECIDED_MODULES:
        assert refused(**unit, path=path) == []
    # A new module is not a replacement.
    assert refused(**unit, path=UNDECIDED, replaced=False) == []
    use(monkeypatch, record(text=SILENT, printed=[], in_force=IN_FORCE))
    assert refused(**unit, path=UNDECIDED) == []
    # Known bad: neither the statement nor the decision replaces the document.
    unit = {"text": SILENT, **documents("2011-05-01")}
    for path in (UNDECIDED, *sde.IN_FORCE_DECIDED_MODULES):
        assert [check for check, _ in refused(**unit, path=path)] == [WITHOUT]


def test_a_yearly_day_is_lifted_only_with_a_statement_for_that_start(monkeypatch):
    """7 USC 2014(c): "adjusted each October 1", in force on 1 October 2008."""

    def refusals(text, **fields):
        places = [(a, text[a:b]) for a, b in sde.carry_date_spans(text)]
        assert places
        use(monkeypatch, record(text=text, printed=places, **fields))
        return [message for _check, message in refused(text=text, path=UNDECIDED)]

    other = {**IN_FORCE, "start": "2009-10-01"}
    for yearly in ("each October 1", "October 1 of each year", "every October 1"):
        text = f"The standard is adjusted {yearly} and has a cap."
        assert refusals(text, in_force=IN_FORCE) == []
        # Known bad: no statement, or a statement for another start.
        assert len(refusals(text)) == len(refusals(text, in_force=other)) == 1
    # Known bad: a day that can be the start, or a year that nobody reads.
    for text in (
        "This subsection takes effect on October 1.",
        "This subsection is effective October 1.",
        "This subsection shall apply on and after October 1.",
        "Beginning October 1, the standard has a cap.",
        "The standard is adjusted October 1, '08.",
        "The standard is adjusted October 1, two thousand eight.",
        "The standard is adjusted in 2008.",
        "The standard is adjusted on Oct 08.",
        "The standard is adjusted for fiscal year 2009.",
    ):
        [message] = refusals(text, in_force=IN_FORCE)
        assert f"the rule has the start `{START}`" in message, text


def test_an_act_year_bars_the_carry_but_not_the_snapshot(monkeypatch):
    text = "The member gets benefits under the Food and Nutrition Act of 2008."
    assert sde.printed_date_spans(text) == ()
    assert [text[a:b] for a, b in sde.carry_date_spans(text)] == ["2008"]
    use(monkeypatch)
    assert_unread(text=text, start="1996-10-01")
    use(monkeypatch, record(text=text, printed=[(text.index("2008"), "2008")]))
    assert refused(text=text, start="1996-10-01") == []


def test_the_owner_decision_names_two_modules():
    assert sde.IN_FORCE_DECIDED_MODULES == {
        "us/statutes/7/2012/j.yaml",
        "us/statutes/7/2017/a.yaml",
    }
    for path in sde.IN_FORCE_DECIDED_MODULES:
        assert refused(text=SILENT, path=path) == []
        # The decision lifts no printed date.
        [(_check, message)] = refused(path=path)
        assert UNREAD in message
    assert refused(text=SILENT, path="us/statutes/7/2017/b.yaml") != []


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {"start": START},
        {**IN_FORCE, "start": "2008-10"},
        {**IN_FORCE, "start": "20081001"},
        {**IN_FORCE, "statement": " "},
        {**IN_FORCE, "statement": "two\nlines"},
        {**IN_FORCE, "extra": 1},
    ],
)
def test_a_malformed_statement_is_an_error(bad):
    good = record(in_force=IN_FORCE)
    assert len(rdr.parse(json.dumps(good))) == 1
    with pytest.raises((TypeError, ValueError, AssertionError)):
        rdr.parse(json.dumps({**good, "in_force": bad}))


def test_a_record_names_the_requested_unit_only(monkeypatch):
    # The stored section is no name for one of its paragraphs: a sibling with
    # the same words resolves to the same section.
    use(monkeypatch, record(citation_path=PARENT))
    assert_unread()
    use(monkeypatch, record())
    assert_unread(unit_citation_paths=("us/statute/7/9012/k", PARENT))
    assert_unread(unit_citation_paths=(PARENT, CITE))
    [(_check, message)] = refused(unit_citation_paths=())
    assert "requested corpus path" in message


def test_the_writer_signs_the_start_of_a_full_record(tmp_path, monkeypatch):
    release, attestation, body, _ev = _candidate(
        tmp_path, [_row(CITE, body=TEXT)], CITE
    )
    unit = (release, attestation, CITE, yaml.safe_load(module()), body)
    replaced = sde.ReplacedModule(PATH, module())
    with pytest.raises(ValueError, match="has no start basis"):
        _write(monkeypatch, *unit, replaced)
    use(monkeypatch, record())
    [entry] = _write(monkeypatch, *unit, replaced)[sbm.FIELD]
    assert (entry["effective_from"], entry["basis"]) == (START, "carried")
    with pytest.raises(ValueError, match="has no start basis"):
        _write(monkeypatch, *unit)


# --------------------------------------------------------------------------
# Known bad
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        {"rule": "another_rule"},
        {"citation_path": "us/statute/7/9012/k"},
        {"source_text_sha256": text_sha256(TEXT + ".")},
        # One printed date is not covered: each one, the second 1974 included.
        *({"printed": PRINTED[:i] + PRINTED[i + 1 :]} for i in range(3)),
        # The right words at a wrong place, a part of a date, and one wide span
        # over every date.
        {"printed": [PRINTED[0], (PRINTED[1][0] + 1, "1974"), PRINTED[2]]},
        {"printed": [*PRINTED[:2], (PRINTED[2][0], "July 5")]},
        {"printed": [(0, TEXT)]},
        # A place that prints no date.
        {"printed": [(0, "The"), *PRINTED]},
    ],
)
def test_another_or_a_partial_record_lifts_nothing(monkeypatch, change):
    use(monkeypatch, record(**change))
    assert_unread()


def test_a_changed_text_lifts_nothing(monkeypatch):
    use(monkeypatch, record())
    assert_unread(text=TEXT + " It ended in 1996.")
    assert_unread(text=TEXT.replace("member", "person", 1))


def test_a_pending_review_lifts_nothing(monkeypatch):
    for name in ("GITHUB_ACTIONS", "GITHUB_EVENT_NAME"):
        monkeypatch.delenv(name, raising=False)
    use(monkeypatch, record(reviewer="pending-owner-review", reviewed_at=None))
    assert len(rdr.load()) == 1
    assert_unread()
    # A run that requires the review refuses the whole file.
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    monkeypatch.setenv("GITHUB_EVENT_NAME", "push")
    with pytest.raises(ValueError):
        rdr.parse(json.dumps(record(reviewer="pending-owner-review", reviewed_at=None)))


@pytest.mark.parametrize("author", ["reviewer-b", "@Reviewer-B", " Reviewer-B"])
def test_a_reviewer_who_is_the_author_lifts_nothing(monkeypatch, author):
    # Also when the row did not come through the strict reader.
    monkeypatch.setattr(rdr, "load", lambda: (record(author=author),))
    assert_unread()


def test_the_reviewer_is_a_code_owner_of_the_file():
    codeowners = (rdr.readings.ROOT / ".github" / "CODEOWNERS").read_text("utf8")

    def problems(*rows, text=codeowners, required=True):
        return rdr.owner_review_problems(
            rows,
            codeowners_text=text,
            today=date.today(),
            review_required=required,
        )

    # Every committed record.
    committed = rdr.registry.owner_review_is_required()
    assert problems(*rdr.load(), required=committed) == []
    owner = record(reviewer="@MaxGhenis")
    assert problems(owner) == []
    assert len(problems(record(), owner)) == 1
    assert len(problems(record(reviewer="@MaxGhenis", reviewed_at="2999-01-01"))) == 1
    pending = record(reviewer="pending-owner-review", reviewed_at=None)
    assert (len(problems(pending)), problems(pending, required=False)) == (1, [])
    # The line of this file counts, and not the line of the sister registry.
    ours = "/src/axiom_encode/harness/data/reviewed_date_readings.jsonl"
    assert len(problems(owner, text=codeowners.replace(ours, "/other"))) == 1


def test_an_unreadable_or_malformed_file_lifts_nothing(monkeypatch):
    good = json.dumps(record())

    def missing():
        raise OSError

    monkeypatch.setattr(rdr, "load", missing)
    assert_unread()
    # One bad line switches off the good one.
    for bad in ("{", "[]", json.dumps(record(rule="other") | {"extra": 1}), good):
        monkeypatch.setattr(rdr, "load", lambda: rdr.parse(good + "\n" + bad))
        assert_unread()


@pytest.mark.parametrize(
    "fields",
    [
        {"publisher_heading": "Effective October 1, 2024"},
        {"row_heading": "Rules (effective March 2024)"},
        {"stated_metadata": sde.metadata_start_dates({"effective_date": "2024-10-01"})},
        {"stated_metadata": None},
        {"expression_date": date(2026, 1, 1)},
    ],
)
def test_no_record_lifts_another_barrier(monkeypatch, fields):
    use(monkeypatch, record())
    [(check, message)] = refused(**fields)
    assert check == WITHOUT
    assert "not silent on dates" in message
    assert UNREAD not in message


def test_no_record_lifts_an_amendment_document_or_a_proof_text(monkeypatch):
    use(monkeypatch, record())

    def refusal(**fields):
        return sde.replacement_carry_refusal(
            evidence(
                unit_citation_paths=(CITE,),
                replaced_module=sde.ReplacedModule(PATH, module()),
                **fields,
            ),
            source_text=TEXT,
            raw_content=module(),
            rule_name=RULE,
            field="versions[0].effective_from",
            start=date.fromisoformat(START),
        )

    assert refusal() is None
    assert "amendment" in refusal(amendment_context=True)
    dated = proven("Pub. L. 93-1, July 5, 1994")
    [(basis, message)] = bases(dated, dated, text=TEXT)
    assert basis is None and "proof text" in message


def proven(excerpt, cite=CITE, kind="effective_period", field="excerpt"):
    """The module whose rule has one start-date proof atom."""

    payload = yaml.safe_load(module())
    source = {field: excerpt} | ({"corpus_citation_path": cite} if cite else {})
    atom = {"path": "versions[0].effective_from", "kind": kind, "source": source}
    payload["rules"][0]["metadata"] = {"proof": {"atoms": [atom]}}
    return yaml.safe_dump(payload, sort_keys=False)


def bases(new, old, *, text="The member gets an annuity."):
    """``(basis, refusal)`` of each start, as the validator and the writer read."""

    return [
        (item.basis, item.carry_refusal)
        for item in sde.module_start_bases(
            yaml.safe_load(new),
            text,
            evidence=evidence(
                unit_citation_paths=(CITE, PARENT),
                replaced_module=sde.ReplacedModule(PATH, old),
            ),
            raw_content=new,
        )
    ]


@pytest.mark.parametrize("cite", [CITE, PARENT, CITE + "/note", "us/statute/7/1", None])
@pytest.mark.parametrize("field", ["excerpt", "quote"])
def test_a_dated_proof_text_bars_the_carry_whatever_it_cites(cite, field):
    # The author of a module chooses the citation of its proof atom.
    dated = proven("This takes effect on October 1, 2009.", cite, field=field)
    for new, old in ((dated, module()), (module(), dated), (dated, dated)):
        [(basis, message)] = bases(new, old)
        assert basis is None
        assert "proof text prints a date" in message
    # So does one that dates the start in words.
    [(basis, _)] = bases(proven("on the date of enactment", cite), module())
    assert basis is None


def test_a_module_whose_proof_texts_cannot_be_read_carries_nothing():
    # The start reader does not expand a merge key, so only the other reader fails.
    odd = proven("October 1, 2009") + "note:\n  <<: 1\n"
    for new, old in ((module(), odd), (odd, module())):
        assert "cannot be read" in sde.replacement_carry_refusal(
            evidence(
                unit_citation_paths=(CITE,),
                replaced_module=sde.ReplacedModule(PATH, old),
            ),
            source_text="The member gets an annuity.",
            raw_content=new,
            rule_name=RULE,
            field="versions[0].effective_from",
            start=date.fromisoformat(START),
        )


def test_an_undated_or_another_proof_text_does_not_bar_the_carry():
    # The dated text of the second rule says nothing about the first one.
    first, second = yaml.safe_load(module()), yaml.safe_load(proven("October 1, 2009"))
    second["rules"][0]["name"] = "another_rule"
    first["rules"] += second["rules"]
    two_rules = yaml.safe_dump(first, sort_keys=False)
    for new in (
        proven("The member gets an annuity."),
        proven("It takes effect on October 1, 2009.", kind="formula"),
        two_rules,
    ):
        assert bases(new, new)[0] == ("carried", None)


def test_a_doubtful_module_or_a_scaffold_is_not_carried(monkeypatch):
    use(monkeypatch, record())
    [(check, message)] = refused(path=sorted(sde.doubtful_start_modules())[0])
    assert check == WITHOUT
    assert "list of doubtful starts" in message
    [(check, message)] = refused(start="'0001-01-01'")
    assert check == WITHOUT
    assert "scaffold" in message


@pytest.mark.parametrize("start", ["2026-07-17", "2026-08-01"])
def test_a_capture_date_is_never_carried(monkeypatch, start):
    """``source_as_of`` and the floor, although the old module holds them."""
    source = {"source_as_of": date(2026, 7, 17), "expression_date": date(2026, 7, 17)}
    use(monkeypatch, record())
    [(check, message)] = refused(start=start, **source)
    assert check == SNAPSHOT_CHECK
    assert f"`{start}` is a capture date" in message
    # The record itself is good, and a silent text gives the snapshot basis.
    assert refused(**source) == []
    assert refused(start=start, text="The member gets an annuity.", **source) == []


@pytest.mark.parametrize(
    "path",
    [
        "us-dc/statutes/4/4-205/49.yaml",
        "us/statutes/26/3111/e.yaml",
        "us/statutes/26/3111/f.yaml",
    ],
)
def test_a_module_with_an_older_capture_date_is_on_the_list(monkeypatch, path):
    use(monkeypatch, record())
    [(check, message)] = refused(start="2026-01-01", path=path)
    assert check == WITHOUT
    assert "list of doubtful starts" in message


@pytest.mark.parametrize("path", ["us/statutes/42/1397jj/c/1.yaml", PATH])
@pytest.mark.parametrize("start", ["1974-01-01", "1990-01-01", "2024-01-01"])
def test_a_default_date_of_earlier_encodes_is_never_carried(monkeypatch, start, path):
    # 42 USC 1397jj(c)(1) is a law of 1997 that landed with 1974-01-01. It is
    # not on the list of modules, so the date itself must be refused.
    assert path not in sde.doubtful_start_modules()

    def assert_default(**arguments):
        [(check, message)] = refused(start=start, path=path, **arguments)
        assert check == WITHOUT
        assert f"earlier encodes wrote `{start}` by default" in message

    assert_default(text="The member gets an annuity.")
    assert_default()
    use(monkeypatch, record(in_force=IN_FORCE))
    assert refused(path=path) == []
    assert_default()


@pytest.mark.parametrize(
    "start", ["0001-01-01", "1974-01-01", "1990-01-01", "2024-01-01"]
)
def test_a_default_date_is_refused_beside_an_amendment_document(start):
    # Also when the document states the date: no label would show the old start.
    path = "us/statutes/42/1397jj/c/1.yaml"
    dated = {
        "start": f"'{start}'",
        "text": "A child.",
        **documents(start, "2009-04-01"),
    }
    [(check, message)] = refused(path=path, **dated)
    assert check == WITHOUT
    assert "An amendment document does not support this start" in message
    assert "the `commencement_date` `2009-04-01`" in message
    assert f"the `commencement_date` `{start}`" not in message
    # As before: a new module, and another date that the document states.
    assert len(refused(replaced=False, **dated)) == (start == "0001-01-01")
    assert refused(path=path, **dated | {"start": "2009-04-01"}) == []
    # A default date with a basis of its own stays.
    if start != "0001-01-01":
        words = f"A child, effective {start}."
        assert refused(path=path, **dated | {"text": words}) == []


def test_a_listed_module_keeps_no_start_beside_an_amendment_document():
    listed = "us/statutes/42/1397ff/e.yaml"
    assert listed in sde.doubtful_start_modules()

    def refusals(new, old=START, stated=(START, "2009-04-01")):
        return sde.start_basis_issues(
            yaml.safe_load(module(new)),
            "A child.",
            corpus_citation_path=CITE,
            evidence=evidence(
                **documents(*stated),
                unit_citation_paths=(CITE,),
                replaced_module=sde.ReplacedModule(listed, module(old)),
            ),
            raw_content=module(new),
        )

    [issue] = refusals(START)
    assert issue.found == START
    assert f"the replaced module already had `{START}`" in str(issue)
    assert f"the `commencement_date` `{START}`" not in str(issue)
    assert "the `commencement_date` `2009-04-01`" in str(issue)
    # A new date that the document states passes; one that it does not state fails.
    assert refusals("2009-04-01") == []
    assert [i.found for i in refusals("2009-04-01", stated=())] == ["2009-04-01"]


@pytest.mark.parametrize("start", ["1974-01-01", "1990-01-01", "2024-01-01", START])
def test_the_writer_stops_at_a_default_date_beside_an_amendment_document(
    tmp_path, monkeypatch, start
):
    release, attestation, body, _ev = _candidate(
        tmp_path, [_row(CITE, body="A child.")], CITE
    )
    monkeypatch.setattr(
        cli,
        "resolve_corpus_source_unit",
        lambda *_args: SimpleNamespace(amendment_documents=(object(),)),
    )
    unit = (release, attestation, CITE, yaml.safe_load(module(start)), body)
    replaced = sde.ReplacedModule("us/statutes/42/1397jj/c/1.yaml", module(start))
    assert sbm.FIELD not in _write(monkeypatch, *unit)
    with pytest.raises(ValueError, match="has no start basis"):
        _write(monkeypatch, *unit, replaced)
    # The date stays when the unit text prints it.
    printed = (*unit[:4], f"A child, effective {start}.")
    assert sbm.FIELD not in _write(monkeypatch, *printed, replaced)


def test_a_manual_unit_carries_nothing(monkeypatch):
    manual = "us-zz/manual/agency/page-9"
    use(monkeypatch, record(citation_path=manual))
    for text in ("The member gets an annuity.", TEXT):
        [(check, message)] = refused(text=text, unit_citation_paths=(manual,))
        assert check == WITHOUT
        assert "manual unit" in message


def test_a_later_validate_refuses_a_carried_start_only_in_a_manual_unit():
    """Why a manual unit carries nothing: `validate` has no replaced module."""

    def later(citation, text="The member gets an annuity."):
        return [
            issue.check
            for issue in sde.date_silent_start_issues(
                yaml.safe_load(module()),
                text,
                corpus_citation_path=citation,
                evidence=evidence(basis_rule=False, stated_metadata=None),
                raw_content=module(),
            )
        ]

    assert later("us-zz/manual/agency/page-9") == [sde.CHECK_START_UNSUPPORTED.id]
    for citation in (CITE, "us/regulation/7/9012", "us-zz/policy/agency/page-9"):
        assert later(citation) == later(citation, TEXT) == []


def places(text):
    return [(start, text[start:end]) for start, end in sde.carry_date_spans(text)]


def _refusal_with_record(monkeypatch, printed, new, old):
    text = f"The pension of the plan ({printed}) ended."
    assert places(text)
    use(monkeypatch, record(text, places(text)))
    return sde.replacement_carry_refusal(
        evidence(
            unit_citation_paths=(CITE,),
            replaced_module=sde.ReplacedModule(PATH, old),
        ),
        source_text=text,
        raw_content=new,
        rule_name=RULE,
        field="versions[0].effective_from",
        start=date.fromisoformat(START),
    )


@pytest.mark.parametrize(
    ("printed", "start"),
    [
        ("October 1, 2008", START),
        ("October 2008", START),
        ("10/1/2008-9/30/2009", START),
        # The start of the second version.
        ("March 5, 2011", "2011-03-05"),
        # The parts that are printed agree with the start.
        ("October 1 of each year", START),
        ("the first day of October", START),
        ("October first", START),
        ("effective in October", START),
        ("fiscal year 2009", START),
        ("fiscal years 2005 and 2009", START),
        ("FY 09", START),
        ("in 2008", START),
        ("2008-10", START),
        ("2007-08", START),
        ("2006-2008", START),
        ("Oct. '08", START),
        ("Oct. \u201908", START),
        ("Oct 08", START),
        ("Rev. 10/08", START),
        ("10.1.08", START),
        ("20081001", START),
        ("10012008", START),
        ("10-1-2008-9-30-2009", START),
        ("October 1, 20 08", START),
    ],
)
def test_a_record_that_denies_a_start_of_the_rule_lifts_nothing(
    monkeypatch, printed, start
):
    two = module() + module("2011-03-05").partition("versions:\n")[2]
    for new, old in ((two, two), (two, module()), (module(), two)):
        message = _refusal_with_record(monkeypatch, printed, new, old)
        assert f"the rule has the start `{start}`" in message


@pytest.mark.parametrize(
    "printed",
    [
        "July 5, 1994",
        "October 1, 1994",
        "September 30, 2008",
        "October 2 of each year",
        "the last day of June",
        "June thirtieth",
        "fiscal year 2010",
        "in 2009",
        "1994-95",
        "9/30/08",
        "19941001",
        "on the date of enactment",
        "take effect 10 days",
        # The year of a name is no date of the rule.
        "the Example Act of 2008",
        "the 2008 Act",
        "the Example Act Amendments of 2008",
    ],
)
def test_a_record_lifts_a_date_that_differs_from_the_start(monkeypatch, printed):
    assert _refusal_with_record(monkeypatch, printed, module(), module()) is None


def test_a_printed_start_of_another_rule_does_not_matter(monkeypatch):
    other = module() + module("2011-03-05", "other_rule").partition("rules:\n")[2]
    assert _refusal_with_record(monkeypatch, "March 5, 2011", other, other) is None


def test_a_new_module_gets_nothing_from_a_record(monkeypatch):
    use(monkeypatch, record())
    [(check, message)] = refused(replaced=False)
    assert check == WITHOUT
    assert "replaced module" not in message
    # The snapshot stays barred too: the record is no basis for the floor.
    assert [
        check for check, _message in refused(replaced=False, start=FLOOR.isoformat())
    ] == [SNAPSHOT_CHECK]


# --------------------------------------------------------------------------
# The file
# --------------------------------------------------------------------------


def test_the_committed_file_loads():
    """Strict: a pending record outside a draft, or a broken one, fails here."""

    path = rdr.Path(rdr.__file__).with_name("data") / "reviewed_date_readings.jsonl"
    assert rdr.load() == rdr.parse(path.read_text("utf8"))


@pytest.mark.parametrize(
    "change",
    [
        {"extra": 1},
        {"rule": ""},
        {"rule": "*"},
        {"citation_path": " "},
        {"source_text_sha256": "0"},
        {"dates": []},
        {"dates": [{"physical_start": 1, "text": "1974"}]},
        {"dates": [{"physical_start": -1, "text": "1974", "reason": "A name."}]},
        {"dates": [{"physical_start": True, "text": "1974", "reason": "A name."}]},
        {"dates": [{"physical_start": 1, "text": "", "reason": "A name."}]},
        {"dates": [{"physical_start": 1, "text": "1974", "reason": " "}]},
        {"printed": PRINTED[::-1]},
        {"printed": [PRINTED[0], PRINTED[0]]},
        {"author": "@Reviewer-B"},
        {"author": "Reviewer-B"},
        {"reviewer": "Model B"},
        {"reviewer": "pending review"},
        {"reviewed_at": None},
        {"reviewed_at": "2999-01-01"},
        {"review_evidence": "missing.md"},
        {"review_evidence": " "},
        {"review_evidence": "docs/../docs/validator-checks.md"},
    ],
)
def test_a_malformed_record_is_an_error(change):
    assert rdr.parse(json.dumps(record()))
    with pytest.raises(ValueError):
        rdr.parse(json.dumps(record(**change)))


# --------------------------------------------------------------------------
# The places are those of the detector
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "places"),
    [
        (TEXT, [found for _start, found in PRINTED]),
        (
            "From October 1, 2008 to\nOctober\n1, 2009.",
            ["October 1, 2008", "October\n1, 2009"],
        ),
        ("on October 1, 1998, 1999 and 2000", ["October 1, 1998", "1999", "2000"]),
        ("the 15th day of March, 2026", ["15th day of March, 2026"]),
        ("Rev.  10-24 and\n FFY25", ["10-24", "25"]),
        ("section 2015(d) of the Act of 1977", ["1977"]),
        ("before 3/1/26 (October 1)", ["3/1/26", "October 1"]),
        # The second place is a date only once the first one is blanked.
        ("Form 2008May 2", ["2008", "May 2"]),
        ("no later than 10 days", []),
        ("for the 1994-95 school year", ["1994-95"]),
        ("for 2008/2009", ["2008/2009"]),
        ("in the years 2008-2010", ["2008-2010"]),
    ],
)
def test_the_places_of_the_printed_dates(text, places):
    found = [text[start:end] for start, end in sde.printed_date_spans(text)]
    assert found == places
    assert bool(found) == sde.text_prints_any_date(text)


MISSED = [
    ("for the years 1994-97", ["1994-97"]),
    ("Rev. 20081001", ["20081001"]),
    ("on 10.1.08", ["10.1.08"]),
    ("(Oct. \u201908)", ["Oct. \u201908"]),
    ("BY MAY 1", ["MAY 1"]),
    ("on October first", ["October first"]),
    ("the first day of October", ["first day of October"]),
    ("by the last day of June", ["last day of June"]),
    ("the thirty-first of MAY", ["thirty-first of MAY"]),
    ("after the date of the enactment of this Act", ["date of the enactment"]),
    ("30 days after enactment", ["after enactment"]),
    ("It takes effect on the first day", ["takes effect on the first day"]),
    ("It took effect immediately", ["took effect immediately"]),
    ("It becomes effective upon passage", ["becomes effective upon passage"]),
    (
        "It shall apply to months beginning after the month",
        ["shall apply to months beginning after the month"],
    ),
    ("It is effective for the month", ["effective for the month"]),
    ("before the effective date of this Section", ["effective date of this Section"]),
    ("Beginning in October,", ["Beginning in October"]),
]


@pytest.mark.parametrize(("text", "found"), MISSED)
def test_the_carry_reads_what_the_date_reader_misses(monkeypatch, text, found):
    assert not sde.text_prints_any_date(text)
    assert [place for _start, place in places(text)] == found
    # It bars the carry, a full record lifts it, and a new module is as before.
    text += " in 1901"
    start = {"start": "2015-02-03", "text": text}
    assert_unread(**start)
    [year] = sde.printed_date_spans(text)
    use(monkeypatch, record(text, [(year[0], "1901")]))
    assert_unread(**start)
    use(monkeypatch, record(text, places(text)))
    assert refused(**start) == []


@pytest.mark.parametrize(
    ("saved", "carried"), [("2025-02-24T08:49:42-06:00", True), ("2026-07-18", False)]
)
def test_the_day_a_page_was_saved_bars_the_carry_as_it_bars_the_snapshot(
    saved, carried
):
    row = sde.metadata_start_dates(
        {"sitemap_lastmod": saved},
        source_as_of=date(2026, 7, 17),
        citation_path=CITE,
    )
    found = refused(text=SILENT, start="2009-10-01", stated_metadata=row)
    assert (found == []) is carried


def test_a_missed_form_alone_bars_the_carry_and_no_new_module(monkeypatch):
    for text, _found in MISSED:
        assert_unread(text=text)
        assert refused(text=text, replaced=False, start=FLOOR.isoformat()) == []


def test_a_date_inside_a_missed_form_is_one_place():
    for text, found in (
        ("October 1, 2008-2010", ["October 1", "2008-2010"]),
        ("October 1, 2008\u20132010", ["October 1, 2008\u20132010"]),
        # The date, and not the words around it.
        ("takes effect on October 1, 2009", ["October 1, 2009"]),
    ):
        assert [place for _start, place in places(text)] == found


@pytest.mark.parametrize(
    "text",
    [
        "The member gets an annuity within 10 days of a notice.",
        "The household may apply for the first month.",
        "the effective date of the closure",
        "The notice shall take effect only if the agency agrees.",
        "an effective plan to find work",
        "section 12015-20 of 5.7.1 and P.L. 97-35",
        "for the last month of the period",
        "calendar year nineteen hundred ninety-six",
        "in October",
    ],
)
def test_what_the_carry_reads_as_silent(text):
    """The last two are known gaps (docs/reviewed-readings.md)."""

    assert places(text) == []


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def test_the_detector_sees_no_date_outside_the_places():
    """Over every string that the date tests of the start basis use."""

    texts = {
        text
        for test in vars(basis_tests).values()
        for mark in getattr(test, "pytestmark", ())
        if mark.name == "parametrize"
        for text in _strings(mark.args[1])
    }
    dated = {text for text in texts if sde.text_prints_any_date(text)}
    assert len(dated) > 100 and texts - dated
    for text in [*sorted(texts), "\n\n".join(sorted(texts))]:
        places = sde.printed_date_spans(text)
        assert bool(places) == sde.text_prints_any_date(text), text
        assert all(re.search(r"\d", text[start:end]) for start, end in places)
        rest = text
        for start, end in places:
            rest = rest[:start] + "#" * (end - start) + rest[end:]
        assert not sde.text_prints_any_date(rest), text


def test_the_verb_may_is_not_the_month():
    """A State that may pay agrees with no start in May; the month does."""
    assert not list(sde._date_parts("a State may pay beginning in any month"))
    for printed in ("effective in May", "May 1", "may 1, 2008", "MAY 2008"):
        assert any(month == 5 for _year, month, _day in sde._date_parts(printed))
