"""The start basis of a new candidate (#2212, strict option A).

A start is supported only when code computes one of six bases for it from
the unit's own evidence: ``printed``, ``heading``, ``metadata``, ``revision``
or ``snapshot`` (``unchanged_since``: ``test_text_unchanged_since.py``). Every citation, text and date here is synthetic.
"""

from __future__ import annotations

import copy
import dataclasses
import json
import re
import time
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode import start_basis_manifest as sbm
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.amendment_start_evidence import AmendmentStarts
from axiom_encode.harness.start_date_evidence import (
    CHECK_SNAPSHOT_START_WITH_STATED_DATE,
    CHECK_START_WITHOUT_BASIS,
    MetadataStartDates,
    StartDateEvidence,
    date_silent_start_issues,
    metadata_start_dates,
    module_start_bases,
    start_basis,
)
from tests.test_encoder_manifest_ancestry import (  # noqa: F401 (fixtures)
    graph,
    manifest_fixture,
)

MANUAL = "us-zz/manual/agency/snap/block-3"
STATUTE = "us/statute/7/2014/d"
REGULATION = "us/regulation/7/273/9/d"
POLICY = "us-zz/policy/agency/tea/page-9"
SILENT = "The household receives the allowance when it pays the expense."
SNAPSHOT = date(2026, 7, 17)
FLOOR = date(2026, 8, 1)
WITHOUT = CHECK_START_WITHOUT_BASIS.id
SNAPSHOT_CHECK = CHECK_SNAPSHOT_START_WITH_STATED_DATE.id


def evidence(**kwargs) -> StartDateEvidence:
    values = {
        "source_as_of": SNAPSHOT,
        "expression_date": SNAPSHOT,
        "basis_rule": True,
        "stated_metadata": MetadataStartDates(),
        "unit_citation_paths": (MANUAL,),
        # Read and empty. Not read is the default, and it carries no start.
        "texts_above": (),
    }
    values.update(kwargs)
    return StartDateEvidence(**values)


def module(*starts: str, excerpt: str | None = None, cite: str | None = MANUAL) -> dict:
    rules = []
    for index, start in enumerate(starts):
        rule: dict = {
            "name": f"allowance_applies_{index}",
            "kind": "derived",
            "dtype": "Boolean",
            "entity": "Household",
            "period": "Month",
            "versions": [{"effective_from": start, "formula": "pays_expense"}],
        }
        if excerpt is not None:
            rule["metadata"] = {
                "proof": {
                    "atoms": [
                        {
                            "path": "versions[0].formula",
                            "kind": "effective_period",
                            "source": {
                                "excerpt": excerpt,
                                **({"corpus_citation_path": cite} if cite else {}),
                            },
                        }
                    ]
                }
            }
        rules.append(rule)
    return {"format": "rulespec/v1", "rules": rules}


def found(
    payload: dict,
    ev: StartDateEvidence,
    *,
    citation: str = MANUAL,
    text: str = SILENT,
    imported: tuple[tuple[str, str], ...] = (),
) -> list[tuple[str, str]]:
    return [
        (issue.check, issue.found)
        for issue in date_silent_start_issues(
            payload,
            text,
            corpus_citation_path=citation,
            evidence=ev,
            imported_symbol_contents=imported,
            raw_content=yaml.safe_dump(payload, sort_keys=False),
        )
    ]


# --------------------------------------------------------------------------
# Known bad: each refusal
# --------------------------------------------------------------------------


@pytest.mark.parametrize("citation", [STATUTE, REGULATION, MANUAL, POLICY])
def test_scaffold_is_refused_in_every_document_class(citation):
    assert found(module("0001-01-01"), evidence(), citation=citation) == [
        (WITHOUT, "0001-01-01")
    ]


def test_scaffold_has_no_basis_even_when_printed_or_stated():
    # A text or a metadata field that spells the scaffold out does not make
    # it a start.
    stated = evidence(
        stated_metadata=metadata_start_dates({"effective_date": "0001-01-01"})
    )
    text = "Placeholder date 0001-01-01 in the source."
    assert _basis(date(1, 1, 1), stated, text) is None
    assert found(module("0001-01-01"), stated, citation=STATUTE, text=text) == [
        (WITHOUT, "0001-01-01")
    ]


def test_scaffold_message_names_the_scaffold_and_the_bases():
    issue = date_silent_start_issues(
        module("0001-01-01"),
        SILENT,
        corpus_citation_path=STATUTE,
        evidence=evidence(),
    )[0]
    assert "the `0001-01-01` scaffold with no basis" in str(issue)
    assert "`snapshot`: the evidence floor `2026-08-01`" in issue.expected


def test_copied_context_module_date_on_a_statute_is_refused():
    # 7 USC 2014(d)-style: the body prints no date; 2008-10-01 is the start of
    # a context module. The match gives no support.
    assert found(module("2008-10-01"), evidence(), citation=STATUTE) == [
        (WITHOUT, "2008-10-01")
    ]


def test_an_imported_start_is_no_support_for_a_new_candidate():
    provider = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {
                    "name": "standard_allowance",
                    "versions": [{"effective_from": "2025-10-01", "formula": 1}],
                }
            ],
        }
    )
    payload = module("2025-10-01")
    payload["imports"] = ["us-zz:policies/other#standard_allowance"]
    imported = (("standard_allowance", provider),)
    assert found(payload, evidence(), imported=imported) == [(WITHOUT, "2025-10-01")]
    # The earlier rule of `validate` still counts it.
    legacy = dataclasses.replace(evidence(), basis_rule=False)
    assert found(payload, legacy, imported=imported) == []


def test_floor_is_refused_while_metadata_states_a_date():
    stated = evidence(
        expression_date=date(2024, 12, 16),
        stated_metadata=metadata_start_dates({"effective_date_printed": "2024-12-16"}),
    )
    assert found(module("2026-08-01"), stated) == [(SNAPSHOT_CHECK, "2026-08-01")]
    assert found(module("2026-07-17"), stated) == [(SNAPSHOT_CHECK, "2026-07-17")]
    assert found(module("2024-12-16"), stated) == []


def test_floor_is_refused_while_the_expression_date_differs():
    apart = evidence(expression_date=date(2026, 4, 2))
    assert found(module("2026-08-01"), apart) == [(SNAPSHOT_CHECK, "2026-08-01")]
    assert found(module("2026-04-02"), apart) == [(WITHOUT, "2026-04-02")]


def test_floor_is_refused_while_the_body_prints_a_date():
    text = "Income received before January 1, 1979 is excluded."
    assert found(module("2026-08-01"), evidence(), citation=STATUTE, text=text) == [
        (SNAPSHOT_CHECK, "2026-08-01")
    ]
    # A bare year also states a date (strict).
    assert found(
        module("2026-08-01"), evidence(), citation=STATUTE, text="The 1986 Code."
    ) == [(SNAPSHOT_CHECK, "2026-08-01")]


def test_floor_is_refused_while_the_heading_looks_dated():
    headed = evidence(publisher_heading="Standards (Rev. 10-24)")
    assert found(module("2026-08-01"), headed) == [(SNAPSHOT_CHECK, "2026-08-01")]


def test_floor_is_refused_while_the_heading_states_another_start():
    # A year-first start with one-digit parts is a stated start, not a dated
    # run (#2763): it still dates the text, so the snapshot is no basis.
    headed = evidence(publisher_heading="Effective: 2024-1-1")
    assert sde.heading_effective_date("Effective: 2024-1-1") == date(2024, 1, 1)
    assert not sde.heading_looks_dated("Effective: 2024-1-1")
    assert found(module("2026-08-01"), headed) == [(SNAPSHOT_CHECK, "2026-08-01")]
    assert found(module("2024-01-01"), headed) == []


@pytest.mark.parametrize(
    "problem",
    [
        {"stated_metadata": None},  # the row metadata was not read
        {"problems": ("source_attestation.expression_date is missing",)},
        {"stated_metadata": MetadataStartDates((), ("effective_date_note",))},
    ],
)
def test_snapshot_start_without_a_recorded_snapshot_basis_is_refused(problem):
    ev = evidence(**problem)
    assert found(module("2026-08-01"), ev) == [(SNAPSHOT_CHECK, "2026-08-01")]
    records = module_start_bases(module("2026-08-01"), SILENT, evidence=ev)
    assert [record.basis for record in records] == [None]
    with pytest.raises(ValueError, match="has no start basis"):
        sde.start_basis_manifest_entries(records)


def test_a_date_derived_from_a_printed_date_is_not_printed():
    text = "For months beginning after September 30, 2008, the amount is $10."
    assert found(module("2008-10-01"), evidence(), citation=STATUTE, text=text) == [
        (WITHOUT, "2008-10-01")
    ]
    assert found(module("2008-09-30"), evidence(), citation=STATUTE, text=text) == []


def test_unreadable_start_is_refused():
    payload = module("2026-08-01")
    payload["rules"][0]["versions"][0]["effective_from"] = "soon"
    assert found(payload, evidence()) == [(WITHOUT, "soon")]


# --------------------------------------------------------------------------
# Known good: each basis
# --------------------------------------------------------------------------


def _basis(start: date, ev: StartDateEvidence, text: str = SILENT, proofs=()):
    return start_basis(ev, start, source_text=text, proof_texts=proofs)


def test_printed_basis_in_the_body_and_in_a_proof_atom():
    text = "Effective October 1, 2008, the household receives the allowance."
    assert _basis(date(2008, 10, 1), evidence(), text) == "printed"
    assert found(module("2008-10-01"), evidence(), citation=STATUTE, text=text) == []
    quote = "current amounts effective 10/01/2025"
    assert _basis(date(2025, 10, 1), evidence(), proofs=(quote,)) == "printed"
    assert found(module("2025-10-01", excerpt=quote), evidence()) == []
    # A proof atom of another kind is not start-date evidence.
    other = module("2025-10-01", excerpt=quote)
    other["rules"][0]["metadata"]["proof"]["atoms"][0]["kind"] = "amount"
    assert found(other, evidence()) == [(WITHOUT, "2025-10-01")]


_ISSUED = "The agency pays the allowance. "


@pytest.mark.parametrize(
    ("text", "start"),
    [
        ("13 DE Reg. 1335 (04/01/10)", "2010-04-01"),
        ("13 DE Reg. 1335 (4/1/2010)", "2010-04-01"),
        ("9 DE Reg. 1076 (Final) (01/01/06)", "2006-01-01"),
        ("14 DE Reg. 304 (10/01/10) 15 DE Reg. 1498 (04/01/12)", "2010-10-01"),
        ("14 DE Reg. 304 (10/01/10) 15 DE Reg. 1498 (04/01/12)", "2012-04-01"),
        ("13 DE Reg.\n1335 (04/01/10)", "2010-04-01"),
        ("62 Fed. Reg. 61344 (Nov. 17, 1997)", "1997-11-17"),
        ("76 Fed. Reg. 9,976-77 (February 23, 2011)", "2011-02-23"),
        ("51 Federal Register 98 (May 21, 1986)", "1986-05-21"),
        ("67 Fed. Reg. 61956\u201361974 ( October 2, 2002 )", "2002-10-02"),
        ("84 FR 48820 (September 17, 2019)", "2019-09-17"),
        ("62 FR 61344, November 17, 1997", "1997-11-17"),
        ("[Amdt. 132, 43 FR 47889 , Oct. 17, 1978]", "1978-10-17"),
        ("41 Pa.B. 6999 (January 1, 2012)", "2012-01-01"),
        ("13 DE Reg. 1335, 1340 (04/01/10)", "2010-04-01"),
        ("90 FR 15041 (Apr. 7, \n2025)", "2025-04-07"),
        # A quote that lost the volume.
        ("DE Reg. 1335 (04/01/10)", "2010-04-01"),
        # The rule has its own date beside the issue.
        (
            "Repealed, effective October 11, 2019 23 DE Reg. 308 (10/01/19)",
            "2019-10-01",
        ),
    ],
)
def test_the_date_of_a_cited_register_issue_is_no_printed_start(text, start):
    text = _ISSUED + text
    day = date.fromisoformat(start)
    assert sde.text_prints_date(text, day)
    assert _basis(day, evidence(), text) is None
    assert _basis(day, evidence(), proofs=(text,)) is None
    (issue,) = sde.start_basis_issues(
        module(start), text, corpus_citation_path=REGULATION, evidence=evidence()
    )
    assert "the date of the register issue, not a start of the rule" in str(issue)
    # The date in the row metadata is a basis as before.
    stated = evidence(stated_metadata=metadata_start_dates({"effective_date": start}))
    assert _basis(day, stated, text) == "metadata"


@pytest.mark.parametrize(
    ("text", "start"),
    [
        (
            "Repealed, effective October 11, 2019 23 DE Reg. 308 (10/01/19)",
            "2019-10-11",
        ),
        ("Effective 10/01/19. 23 DE Reg. 308 (10/01/19)", "2019-10-01"),
        ("23 DE Reg. 308 (10/01/19) (effective October 1, 2019)", "2019-10-01"),
        # Words in the brackets say what the date is.
        ("23 DE Reg. 308 (effective 10/01/19)", "2019-10-01"),
        ("23 DE Reg. 308 (10/01/19, effective 10/11/19)", "2019-10-11"),
        ("23 DE Reg. 308, effective 10/11/19", "2019-10-11"),
        # No citation of a register that the list names.
        ("Form 23 Rev. 308 (10/01/19)", "2019-10-01"),
        ("The rate of DE Reg. (10/01/19)", "2019-10-01"),
        ("Section 308 (10/01/19)", "2019-10-01"),
        ("The FR 308 form, October 1, 2019", "2019-10-01"),
        ("Use form FR 308, October 1, 2019, for claims", "2019-10-01"),
        ("23 DE Reg. 308, October 1, 2019", "2019-10-01"),
        ("62 FR 61344, effective October 1, 2019", "2019-10-01"),
    ],
)
def test_another_print_of_the_date_is_still_a_start(text, start):
    assert _basis(date.fromisoformat(start), evidence(), _ISSUED + text) == "printed"


def test_the_issue_names_the_citation_only_when_nothing_else_prints_the_date():
    text = "Prior to 10/01/19, count the income. 23 DE Reg. 308 (10/01/19)"
    (issue,) = sde.start_basis_issues(
        module("2019-10-01"),
        text,
        corpus_citation_path=MANUAL,
        evidence=evidence(unit_citation_paths=(MANUAL,)),
    )
    assert "register issue" not in str(issue)


def test_heading_basis():
    headed = evidence(publisher_heading="Effective: October 1, 2024")
    assert _basis(date(2024, 10, 1), headed) == "heading"
    assert found(module("2024-10-01"), headed) == []


def test_metadata_basis_for_a_stated_field():
    stated = evidence(
        stated_metadata=metadata_start_dates(
            {"regulation_effective_date": "2026-04-05"}
        )
    )
    assert _basis(date(2026, 4, 5), stated) == "metadata"
    assert found(module("2026-04-05"), stated, citation=REGULATION) == []


# What an `expression_date` was in the corpus rows that carried one alone.
UNNAMED = date(2023, 7, 1)


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        {"expression_date_basis": "HTTP Last-Modified"},
        {"expression_date_note": "publisher Last-Modified of the file (2023-07-01)"},
        {"approval_date": "2023-07-01"},
        {"memo_date": "2023-07-01"},
        {"expression_date": "2023-07-01"},
        # A named field with another date does not name this one.
        {"effective_date": "2024-10-01"},
        # A named field without a full date names none.
        {"effective_date": "07/2023"},
    ],
)
def test_an_expression_date_that_no_field_names_supports_nothing(metadata):
    ev = evidence(
        expression_date=UNNAMED,
        stated_metadata=metadata_start_dates(metadata, source_as_of=SNAPSHOT),
    )
    assert _basis(UNNAMED, ev) is None
    assert found(module("2023-07-01"), ev) == [(WITHOUT, "2023-07-01")]
    assert ev.preferred_metadata_start != UNNAMED
    offered, _, refused = sde.available_start_bases_text(ev, SILENT).partition(
        "no basis by its corpus field"
    )
    assert "2023-07-01` (corpus" not in offered
    assert "2023-07-01` (corpus `expression_date`)" in refused
    # It still bars the snapshot.
    assert found(module("2026-08-01"), ev) == [(SNAPSHOT_CHECK, "2026-08-01")]


@pytest.mark.parametrize("name", sde.STATED_DATE_FIELDS)
def test_a_named_field_says_what_the_expression_date_is(name):
    ev = evidence(
        expression_date=UNNAMED,
        stated_metadata=metadata_start_dates(
            {name: "2023-07-01"}, source_as_of=SNAPSHOT
        ),
    )
    assert found(module("2023-07-01"), ev) == []
    assert ev.preferred_metadata_start == UNNAMED


@pytest.mark.parametrize("name", sde.STATED_DATE_FIELDS)
@pytest.mark.parametrize(
    ("printed", "stated"),
    [("2026-04", "2026-05-01"), ("2016-12", "2017-01-01"), ("2024-02", "2024-03-01")],
)
def test_a_printed_month_starts_on_the_first_day_of_the_next(name, printed, stated):
    ev = evidence(
        stated_metadata=metadata_start_dates(
            {name: stated, f"{name}_month_only": printed}, source_as_of=SNAPSHOT
        )
    )
    assert ev.stated_metadata == MetadataStartDates(
        ((name, date.fromisoformat(stated)),)
    )
    assert found(module(stated), ev) == []


@pytest.mark.parametrize("name", sde.STATED_DATE_FIELDS)
@pytest.mark.parametrize(
    ("printed", "stated"),
    [
        ("2026-04", "2026-04-01"),
        ("2026-04", "2026-05-02"),
        ("2026-04", "2026-06-01"),
        ("2025-04", "2026-05-01"),
        ("2026-4", "2026-05-01"),
        ("2026-13", "2026-05-01"),
        ("2026-04-01", "2026-05-01"),
        ("9999-12", "2026-05-01"),
        (True, "2026-05-01"),
        (None, "2026-05-01"),
        ("", "2026-05-01"),
    ],
)
def test_a_month_marker_that_does_not_fit_its_field_supports_nothing(
    name, printed, stated
):
    ev = evidence(
        stated_metadata=metadata_start_dates(
            {name: stated, f"{name}_month_only": printed}, source_as_of=SNAPSHOT
        )
    )
    assert (ev.stated_metadata.dates, ev.stated_metadata.unreadable_fields) == (
        (),
        (name,),
    )
    assert found(module(stated), ev) == [(WITHOUT, stated)]
    assert found(module("2026-08-01"), ev) == [(SNAPSHOT_CHECK, "2026-08-01")]


@pytest.mark.parametrize("component", [False, True])
def test_a_revision_date_with_a_wrong_month_marker_stays_a_revision_date(
    tmp_path, component
):
    # The page prints it as the revision date beside its effective date.
    text = "R. 10/1/2024 Effective October 1, 2025, " + SILENT
    metadata = {
        "manual_revision_date": "2024-10-01",
        "manual_revision_date_month_only": "2024-10",
    }
    path = PARENT + "/1" if component else PARENT
    rows = [_row(path, body=text, metadata=metadata)]
    if component:
        rows.append({**_row(PARENT, body=None), "body": None})
    body, ev = _candidate(tmp_path, rows, PARENT)[2:]
    assert ev.refused_revision_dates == (date(2024, 10, 1),)
    assert _basis(date(2024, 10, 1), ev, body) is None
    assert _basis(date(2025, 10, 1), ev, body) == "printed"


def test_a_month_marker_of_an_effective_date_alone_overrides_a_revision_date():
    ev = evidence(
        stated_metadata=metadata_start_dates(
            {
                "manual_revision_date": "2026-07-01",
                "effective_date_month_only": "2026-04",
            },
            source_as_of=SNAPSHOT,
        )
    )
    assert _basis(date(2026, 7, 1), ev) is None


def test_a_month_marker_without_its_field_bars_the_snapshot():
    ev = evidence(
        stated_metadata=metadata_start_dates(
            {"manual_effective_date_month_only": "2026-04"}, source_as_of=SNAPSHOT
        )
    )
    assert ev.stated_metadata.unreadable_fields == ("manual_effective_date_month_only",)
    assert found(module("2026-08-01"), ev) == [(SNAPSHOT_CHECK, "2026-08-01")]


def test_an_effective_date_in_the_text_overrides_a_revision_month():
    text = "Effective October 1, 2026, " + SILENT
    ev = evidence(
        stated_metadata=metadata_start_dates(
            {
                "manual_revision_date": "2026-05-01",
                "manual_revision_date_month_only": "2026-04",
            },
            source_as_of=SNAPSHOT,
        ),
        effective_phrases=sde.effective_date_phrases(text),
    )
    assert found(module("2026-05-01"), ev, text=text) == [(WITHOUT, "2026-05-01")]


def test_the_issue_says_that_an_unnamed_expression_date_is_no_start():
    ev = evidence(expression_date=UNNAMED)
    assert "the row does not state it as a start" in str(ev.snapshot_barriers(SILENT))
    named = dataclasses.replace(
        ev, stated_metadata=metadata_start_dates({"effective_date": "2023-07-01"})
    )
    assert "does not state it" not in str(named.snapshot_barriers(SILENT))


def test_an_unnamed_expression_date_that_the_text_prints_is_printed():
    text = "Beginning July 1, 2023, " + SILENT
    assert _basis(UNNAMED, evidence(expression_date=UNNAMED), text) == "printed"


def test_snapshot_basis_when_nothing_states_a_date():
    for start in (FLOOR, SNAPSHOT):
        assert _basis(start, evidence()) == "snapshot"
    for citation in (STATUTE, REGULATION, MANUAL, POLICY):
        assert (
            found(module("2026-08-01", "2026-07-17"), evidence(), citation=citation)
            == []
        )


def test_basis_order_prefers_printed_over_metadata_and_snapshot():
    text = "Rates effective August 1, 2026."
    stated = evidence(
        stated_metadata=metadata_start_dates({"effective_date": "2026-08-01"})
    )
    assert _basis(FLOOR, stated, text) == "printed"
    assert _basis(FLOOR, stated) == "metadata"
    assert _basis(FLOOR, evidence()) == "snapshot"


def test_amendment_context_refuses_a_start_that_nothing_supports():
    in_context = evidence(
        amendment_context=True,
        amendment_starts=AmendmentStarts(commencement_dates=(date(2019, 7, 1),)),
    )
    # A commencement date of the amendment can date the text...
    assert found(module("2019-07-01"), in_context, citation=STATUTE) == []
    assert found(module("2026-08-01"), in_context, citation=MANUAL) == []
    # ...but another day, or the scaffold, has no basis.
    assert found(module("2019-07-02"), in_context, citation=STATUTE) == [
        (WITHOUT, "2019-07-02")
    ]
    assert found(module("0001-01-01"), in_context, citation=STATUTE) == [
        (WITHOUT, "0001-01-01")
    ]
    assert found(module("0001-01-01", "2019-07-01"), in_context, citation=MANUAL) == [
        (WITHOUT, "0001-01-01")
    ]


def test_scope_leaves_non_corpus_citations_alone():
    assert found(module("0001-01-01"), evidence(), citation="26 USC 24(a)") == []


def test_validate_of_an_existing_module_keeps_the_earlier_rule():
    legacy = dataclasses.replace(evidence(), basis_rule=False)
    # Manual scaffold: still accepted; statute: out of scope.
    assert found(module("0001-01-01"), legacy) == []
    assert found(module("0001-01-01"), legacy, citation=STATUTE) == []
    assert sde.SCAFFOLD_START in legacy.supported_corpus_dates
    assert sde.SCAFFOLD_START not in evidence().supported_corpus_dates


# --------------------------------------------------------------------------
# Metadata reading and preference
# --------------------------------------------------------------------------


def test_metadata_start_dates_reads_only_stated_fields():
    read = metadata_start_dates(
        {
            "effective_date_printed": "2024-12-16",
            "source_document_effective_date": "2025-10-01T00:00:00Z",
            "effective_date_note": "Page says last revised 11/09/2026",
            "source_note": "Current consolidated rules.",
            "created_date": "2026-04-17",
            "source_last_modified": "2026-01-28",
            "memo_date": "2025-08-29",
            "program": "SNAP",
        }
    )
    assert read.dates == (("effective_date_printed", date(2024, 12, 16)),)
    # Any other field that holds an ISO date bars the snapshot too.
    assert read.unreadable_fields == (
        "source_document_effective_date",
        "effective_date_note",
        "created_date",
        "memo_date",
        "source_last_modified",
    )
    # Only the capture fields are exempt.
    assert (
        metadata_start_dates(
            {
                "retrieved_at": "2026-07-17T10:00:00Z",
                "fetched_at": "2026-07-17",
                "source_as_of": "2026-07-17",
                "expression_date": "2026-07-17",
                "program": "SNAP",
            }
        )
        == MetadataStartDates()
    )
    assert metadata_start_dates(None) == MetadataStartDates()


def test_the_preferred_metadata_start_is_a_stated_date_never_the_floor():
    # The prompt names the floor itself, and only when nothing bars it.
    assert evidence().preferred_metadata_start is None
    ssa = evidence(
        expression_date=date(2024, 12, 16),
        stated_metadata=metadata_start_dates({"effective_date_printed": "2024-12-16"}),
    )
    assert ssa.preferred_metadata_start == date(2024, 12, 16)
    two = evidence(
        stated_metadata=metadata_start_dates(
            {"effective_date": "2020-07-04", "manual_revision_date": "2026-07-01"}
        )
    )
    # An effective date comes before a revision or current-through date.
    assert two.preferred_metadata_start == date(2020, 7, 4)
    # An expression date alone does not say what it is.
    assert evidence(expression_date=UNNAMED).preferred_metadata_start is None


# --------------------------------------------------------------------------
# The signed start basis
# --------------------------------------------------------------------------


def test_manifest_entries_carry_rule_field_date_and_basis():
    payload = module("2026-08-01", "2026-07-17")
    records = module_start_bases(payload, SILENT, evidence=evidence())
    assert sde.start_basis_manifest_entries(records) == [
        {
            "rule": "allowance_applies_0",
            "field": "versions[0].effective_from",
            "effective_from": "2026-08-01",
            "basis": "snapshot",
            "kind": "snapshot",
        },
        {
            "rule": "allowance_applies_1",
            "field": "versions[0].effective_from",
            "effective_from": "2026-07-17",
            "basis": "snapshot",
            "kind": "snapshot",
        },
    ]


GOOD_ENTRY = {
    "rule": "allowance_applies_0",
    "field": "versions[0].effective_from",
    "effective_from": "2026-08-01",
    "basis": "snapshot",
}


@pytest.mark.parametrize(
    "value",
    [
        [],
        {},
        [dict(GOOD_ENTRY, basis="scaffold")],
        [dict(GOOD_ENTRY, basis=None)],
        [dict(GOOD_ENTRY, effective_from="2026-8-1")],
        [dict(GOOD_ENTRY, rule="")],
        [{**GOOD_ENTRY, "source": "model"}],
        [{k: v for k, v in GOOD_ENTRY.items() if k != "field"}],
    ],
)
def test_manifest_shape_refuses_a_malformed_start_basis(value):
    assert sbm.shape_problems(value)


def test_manifest_shape_admits_each_basis():
    for basis in sde.START_BASES:
        assert sbm.shape_problems([dict(GOOD_ENTRY, basis=basis)]) == []


# --------------------------------------------------------------------------
# What kind of date a start rests on (#2782)
# --------------------------------------------------------------------------


def _kind(start: str, ev: StartDateEvidence, text: str = SILENT, **kwargs):
    records = module_start_bases(module(start, **kwargs), text, evidence=ev)
    entry = sde.start_basis_manifest_entries(records)[0]
    assert sbm.shape_problems([entry]) == []
    return entry["basis"], entry["kind"]


UNLABELLED = "Applications of October 1, 2024 get the allowance."
_LABELLED = """
effective | Effective October 1, 2024, the limit is $50.
stamp | EFFECTIVE DATE: 10/01/2024 PAGE 3
stamp | Issue Date: 9/1/2024 Effective Date: 10/1/2024
stamp | The rule ends here.~~Effective Date: October 1, 2024
stamp | Source # 17 Effective Date: 10/01/2024
stamp | Effective Date October 1, 2024 1 of 4
stamp | Eff. Date: 10/1/2024
effective | The limit (effective October 2024) is $50.
effective | (a) Effective on and after October 1, 2024, the limit is $50.
effective | Section 5, eff. 10-1-24.
effective | Page 5 Effective~10/1/2024
both | ISSUE DATE 10/2024. Effective Date: 10/2024
effective | The form was revised. Effective October 1, 2024, the limit is $50.
stamp | Effective Dates: 10/1/2024 - 9/30/2025
effective | Effective Date: 9/1/2024 The limit is $5. Effective October 1, 2024, it is $6.
effective | Note: Effective October 1, 2024, groups that receive aid get the allowance.
effective | E. The resource limits are as follows: Effective October 1, 2024, the limit is $5.
effective | This memo supersedes Memo 7. Effective October 1, 2024, the limit is $50.
effective | Section 4 was repealed in 2019.~~Effective October 1, 2024, the limit is $5.
effective | Repealed, 10 SDR 82, effective 1/1/1984; 11 SDR 5, effective 10/1/2024
version | COMBINED MANUAL ISSUE DATE 10/2024 The household receives it.
version | COMBINED MANUAL~~ISSUE DATE 10/2024
version | Revision Date: October 1, 2024
version | Last revised 10/1/2024
version | Rev. 5, Issue Date 10/2024
unclear | Beginning October 1, 2024, the limit is $50.
unclear | Use Form 9 (Rev. 10/2024).
unclear | The change is effective October 1, 2024.
unclear | This is no longer effective October 1, 2024.
unclear | This is not (yet) effective October 1, 2024.
unclear | Prior Effective Date: 10/1/2024
unclear | [Repealed] Effective October 1, 2024
unclear | in-~effective 10/1/2024
unclear | Effective through October 1, 2024
unclear | Effective 7/1/2024 to 10/1/2024
unclear | Effective Date~~10/1/2024
unclear | Issue Date: Effective Date: 10/1/2024 11/1/2024
unclear | Issue Date ! Effective Date~10/1/2024 ! 11/1/2024
unclear | Issue Date~Effective Date~10/1/2024~11/1/2024
unclear | Published: Effective: 10/1/2024 11/1/2024
unclear | Supersedes: Effective Date: 10/1/2024
unclear | Published:~~Effective 10/1/2024
unclear | Footnote: Effective 10/1/2024
unclear | Published as noted: Effective 10/1/2024
unclear | Supersedes Chapter 7 of the SNAP Manual, Effective 10/1/2024
unclear | Superseded by Chapter 8 of the Manual (effective 10/1/2024)
unclear | [Removed (2024)] Effective October 1, 2024
unclear | Repealed. 2024, No. 186 (Adj. Sess.), s. 8(b), eff. October 1, 2024.
unclear | Revision 24-4; Effective Oct. 1, 2024 The household gets a notice.
unclear | Revision 24-4~~Effective October 1, 2024
unclear | Revision Notice No. 24-4 (Effective 10/1/2024)
unclear | Rev. 5, Effective 10/1/2024
unclear | Version 3.2 Effective 10/1/2024
unclear | Manual Transmittal 24-3, effective 10/1/2024
unclear | Supersedes Transmittal 23-1, effective 10/1/2024
unclear | Release Number: 24-3 Release Date: 10/01/2024 Effective Date: 10/01/2024
unclear | Page revised September 1, 2024, effective October 1, 2024
unclear | Last updated: 9/1/2024. Effective 10/1/2024
unclear | Prior version (effective 10/1/2024, superseded 1/1/2025)
unclear | Effective Dates: 10/01/2024 - Present
unclear | Effective October 1, 2024 to present
unclear | Effective 10/01/2024 through Present
unclear | Effective 10/01/2024 \u2013 Present
unclear | Effective 10/01/2024 \u2014 Present
unclear | Effective 10/01/2024 -~Present
unclear | Revision of manual 24-4; Effective 10/1/2024
effective | Revision of the manual 24-4; Effective 10/1/2024
"""
_DENIED = {
    "This is no longer effective October 1, 2024.",
    "Effective through October 1, 2024",
    "Effective 7/1/2024 to 10/1/2024",
}
_OTHER_LABELS = (
    "date dates effective eff eff. issue issued revised revision rev rev. version"
    " versions updated not never longer"
).split()
_ENDS = (
    "end ends ended cease ceases expired repealed rescinded revoked terminated"
    " discontinued deleted obsolete withdrawn suspended removed"
).split()
_STAMPS = "revision revised rev rev. version release updated transmittal".split()


@pytest.mark.parametrize("line", _LABELLED.strip().splitlines())
def test_the_label_in_front_of_a_printed_date_gives_its_kind(line):
    kind, _, text = line.partition(" | ")
    text = text.replace("~", "\n").replace("!", "|")
    # A bare "Effective Date" on a manual page can be the stamp of the page.
    manual = {"stamp": "unclear", "both": "version"}.get(kind, kind)
    other = {"stamp": "effective", "both": "effective"}.get(kind, kind)
    for paths, expected in (
        ((MANUAL,), manual),
        ((POLICY, MANUAL), manual),
        ((POLICY,), other),
        ((REGULATION,), other),
    ):
        ev = evidence(unit_citation_paths=paths)
        basis = start_basis(ev, date(2024, 10, 1), source_text=text)
        # The words of three lines deny a start, which counts in a manual (#2941). The
        # last day of something is no start in any class.
        denied = text in _DENIED and (MANUAL in paths or " through " in text)
        assert basis == (None if denied else "printed")
        kind = sde.start_kind(ev, date(2024, 10, 1), "printed", source_text=text)
        assert kind == expected


@pytest.mark.parametrize(
    "front",
    [f"{word}, " for word in _OTHER_LABELS + _ENDS]
    + [f"{word}{mark} " for word in _ENDS for mark in ".;"]
    + [f"{word} by Laws 2024, c. 5, " for word in ("repealed", "rescinded", "revoked")]
    + [f"{word} 24-3; " for word in _STAMPS]
    + ["not (yet) ", "Published: "],
)
def test_a_word_in_front_takes_the_label_from_the_date(front):
    text = f"{front}effective October 1, 2024"
    # Also as the first word of the unit text or of a proof text (#2782).
    for body in (text, f"The rule: {text}", text[0].upper() + text[1:]):
        assert _kind("2024-10-01", evidence(), body) == ("printed", "unclear")
        assert _kind("2024-10-01", evidence(), excerpt=body) == ("printed", "unclear")


def test_the_window_in_front_of_the_date_can_cut_the_word():
    # The label is seen in the last 64 characters: every place of the cut.
    policy = evidence(unit_citation_paths=(POLICY,))
    for front in ("This is no longer effective", "Repealed, effective"):
        for gap in range(70):
            text = f"{front}{' ' * gap} 10/1/2024"
            assert _kind("2024-10-01", policy, text) == ("printed", "unclear")


def test_a_joined_word_or_a_long_gap_gives_no_kind():
    long_gap = "Effective:" + " " * 99_999 + "10/1/2024"
    for text in (
        "in\u00adeffective 10/1/2024",
        "non\u2013effective 10/1/2024",
        long_gap,
    ):
        assert _kind("2024-10-01", evidence(), text) == ("printed", "unclear")


@pytest.mark.parametrize(
    ("field", "kind"),
    [
        ("effective_date", "effective"),
        ("effective_start", "effective"),
        # The date of a page version or of a whole book, on every row.
        ("effective_date_printed", "unclear"),
        ("source_document_effective_date", "unclear"),
        ("latest_register_effective_date", "unclear"),
        ("regulation_effective_date", "unclear"),
        ("rule_effective_date", "unclear"),
        ("manual_effective_date", "unclear"),
        ("compiled_through_date", "version"),
        ("nmac_current_through", "version"),
    ],
)
def test_the_metadata_field_gives_the_kind(field, kind):
    guidance = POLICY.replace("/policy/", "/guidance/")
    for path in (POLICY, guidance, MANUAL, REGULATION, STATUTE, None):
        ev = evidence(
            stated_metadata=metadata_start_dates({field: "2024-10-01"}),
            expression_date=date(2024, 10, 1),
            unit_citation_paths=(path,) if path else (),
        )
        # Only a row that is one instrument has the date of the rule itself.
        instrument = path in (POLICY, guidance)
        expected = "unclear" if kind == "effective" and not instrument else kind
        assert _kind("2024-10-01", ev) == ("metadata", expected)
        assert _kind("2024-10-01", ev, UNLABELLED) == ("printed", expected)


def test_a_rulemaking_row_is_an_instrument_and_a_mixed_unit_is_not():
    stated = metadata_start_dates({"effective_date": "2024-10-01"})
    rulemaking = POLICY.replace("/policy/", "/rulemaking/")
    for paths, kind in (
        ((rulemaking,), "effective"),
        ((POLICY, rulemaking), "effective"),
        ((POLICY, REGULATION), "unclear"),
    ):
        ev = evidence(stated_metadata=stated, unit_citation_paths=paths)
        assert _kind("2024-10-01", ev) == ("metadata", kind)


@pytest.mark.parametrize("field", ["effective_date", "effective_start"])
@pytest.mark.parametrize(
    ("subtype", "kind"),
    [
        ("state_plan", "unclear"),
        ("qc_technical_documentation", "unclear"),
        ("state_plan_amendment", "effective"),
        ("memorandum", "effective"),
        (["state_plan"], "effective"),
        (None, "effective"),
    ],
)
def test_the_first_day_of_a_plan_year_or_a_data_year_is_unclear(field, subtype, kind):
    row = {field: "2024-10-01", "document_subtype": subtype}
    ev = evidence(
        stated_metadata=metadata_start_dates(row), unit_citation_paths=(POLICY,)
    )
    assert _kind("2024-10-01", ev) == ("metadata", kind)
    # The words of the plan itself still show the start of a rule.
    text = "Effective October 1, 2024, the limit is $50."
    assert _kind("2024-10-01", ev, text) == ("printed", "effective")


def test_a_component_row_of_a_yearly_edition_makes_the_unit_one():
    def record(subtype):
        return SimpleNamespace(
            metadata={"effective_date": "2024-10-01", "document_subtype": subtype},
            source_url=None,
            heading=None,
            row=SimpleNamespace(
                citation_path=POLICY,
                source_as_of=SNAPSHOT.isoformat(),
                expression_date=SNAPSHOT.isoformat(),
            ),
        )

    for subtypes, kind in (
        (("memorandum", "memorandum"), "effective"),
        (("state_plan", "memorandum"), "unclear"),
        (("memorandum", "state_plan"), "unclear"),
    ):
        unit, component = map(record, subtypes)
        stated = sde._merged_metadata_start_dates(
            unit, [component], source_as_of=SNAPSHOT
        )
        ev = evidence(stated_metadata=stated, unit_citation_paths=(POLICY,))
        assert _kind("2024-10-01", ev) == ("metadata", kind)


def test_a_label_in_the_text_decides_beside_a_version_field():
    ev = evidence(
        stated_metadata=metadata_start_dates({"effective_date_printed": "2024-10-01"})
    )
    text = "Effective October 1, 2024, the limit is $50."
    assert _kind("2024-10-01", ev, text) == ("printed", "effective")


def test_the_other_bases_have_one_kind():
    headed = evidence(publisher_heading="Effective: October 1, 2024")
    assert _kind("2024-10-01", headed) == ("heading", "effective")
    assert _kind("2024-10-01", headed, UNLABELLED) == ("printed", "effective")
    assert _kind("2026-07-01", revision_evidence()) == ("revision", "version")
    assert _kind("2026-08-01", evidence()) == ("snapshot", "snapshot")


def test_an_excerpt_shows_the_label_only_with_the_text_in_front():
    whole, cut = "Amended, effective March 1, 2026.", "effective March 1, 2026."
    assert _kind("2026-03-01", evidence(), excerpt=whole) == ("printed", "effective")
    # Punctuation or a number in front does not show what was cut off.
    for text in (cut, f", {cut}", f"({cut}", f"-{cut}", f"2/1/2026 {cut}"):
        assert _kind("2026-03-01", evidence(), excerpt=text) == ("printed", "unclear")


def test_a_page_stamp_in_a_proof_text_is_unclear_on_a_manual_row():
    stamp = "The rule ends here. Effective Date: March 1, 2026"
    for path, kind in ((MANUAL, "unclear"), (POLICY, "effective")):
        ev = evidence(unit_citation_paths=(path,))
        found = _kind("2026-03-01", ev, excerpt=stamp, cite=path)
        assert found == ("printed", kind)


def test_the_writer_never_leaves_out_the_kind():
    (record,) = module_start_bases(module("2026-08-01"), SILENT, evidence=evidence())
    for kind in (None, "effective"):
        with pytest.raises(ValueError, match="has no kind of date"):
            sde.start_basis_manifest_entries([dataclasses.replace(record, kind=kind)])


def test_the_reader_still_reads_a_record_without_kinds():
    second = dict(GOOD_ENTRY, rule="other", basis="printed")
    assert sbm.shape_problems([GOOD_ENTRY, second]) == []
    # One writer computes every entry: a kind on some of them is malformed.
    (problem,) = sbm.shape_problems([GOOD_ENTRY, dict(second, kind="version")])
    assert problem.startswith("start_basis[0] must have exactly the fields")


def test_the_reader_ties_the_kind_to_the_basis():
    for basis in sde.START_BASES:
        for kind in ("effective", "version", "snapshot", "unclear", None, ["version"]):
            problems = sbm.shape_problems([dict(GOOD_ENTRY, basis=basis, kind=kind)])
            assert (problems == []) is (kind in sde.START_KINDS_OF_BASIS[basis])
    # A carried start has no stated date, so nothing shows its kind.
    carried = dict(GOOD_ENTRY, basis="carried", effective_from="2025-07-01")
    for kind in ("effective", "version", "snapshot", "unclear"):
        entry = [dict(carried, kind=kind)]
        admitted = sbm.shape_problems(entry, replacement=True) == []
        assert admitted is (kind == "unclear")
        assert sbm.shape_problems(entry)
    # The date of a version is never read as a stated effective date.
    assert "effective" not in sde.START_KINDS_OF_BASIS["revision"]
    assert sde.START_KINDS_OF_BASIS["unchanged_since"] == ("version",)


def test_writer_is_off_by_default():
    assert sbm.START_BASIS_WRITER_ENABLED is False
    assert sbm.writer_enabled() is False


def test_writer_off_leaves_the_promotion_payload_unchanged():
    from axiom_encode import cli

    payload = {"schema_version": cli.APPLIED_ENCODING_MANIFEST_SCHEMA}
    before = copy.deepcopy(payload)
    cli._add_promotion_start_basis(
        payload,
        citation=MANUAL,
        rulespec_bytes=b"format: rulespec/v1\n",
        normalized_source=SILENT,
        source_attestation={},
        local_corpus_release=None,
    )
    assert payload == before


# --------------------------------------------------------------------------
# The live verifier admits a signed start basis on a promotion only
# --------------------------------------------------------------------------


@pytest.fixture
def signed_promotion(manifest_fixture, graph):  # noqa: F811
    from tests.test_encoder_manifest_ancestry import (
        _expected,
        _reviewed_promotion,
        _set_producer,
    )

    _fixtures, repo, _rule, payload = manifest_fixture
    _set_producer(payload, graph.commits[1])
    return repo, payload, _reviewed_promotion(copy.deepcopy(payload)), _expected(graph)


def _verify(repo, payload, expected):
    from axiom_encode import cli
    from tests.test_cli import TEST_APPLY_SIGNING_BROKER
    from tests.test_encoder_manifest_ancestry import _load

    payload = copy.deepcopy(payload)
    payload.pop("signature", None)
    cli._sign_applied_encoding_manifest(payload, TEST_APPLY_SIGNING_BROKER)
    return _load(repo, payload, expected)


def test_verifier_admits_a_promotion_with_a_sound_start_basis(signed_promotion):
    repo, _model, promotion, expected = signed_promotion
    promotion[sbm.FIELD] = [GOOD_ENTRY]
    verified, _root, _digest, issues = _verify(repo, promotion, expected)
    assert issues == []
    assert verified[sbm.FIELD] == [GOOD_ENTRY]
    # Without the field the same promotion is still admitted.
    del promotion[sbm.FIELD]
    assert _verify(repo, promotion, expected)[3] == []


def test_verifier_refuses_a_malformed_start_basis(signed_promotion):
    repo, _model, promotion, expected = signed_promotion
    promotion[sbm.FIELD] = [dict(GOOD_ENTRY, basis="scaffold")]
    verified, _root, _digest, issues = _verify(repo, promotion, expected)
    assert verified is None
    assert any("start_basis[0].basis" in str(issue) for issue in issues)
    promotion[sbm.FIELD] = [dict(GOOD_ENTRY, kind="effective")]
    verified, _root, _digest, issues = _verify(repo, promotion, expected)
    assert verified is None
    assert any("start_basis[0].kind" in str(issue) for issue in issues)


def test_verifier_refuses_a_start_basis_on_a_model_manifest(signed_promotion):
    repo, model, _promotion, expected = signed_promotion
    model[sbm.FIELD] = [GOOD_ENTRY]
    verified, _root, _digest, issues = _verify(repo, model, expected)
    assert verified is None
    assert issues


# --------------------------------------------------------------------------
# The row metadata is read only for the attested row
# --------------------------------------------------------------------------


def _bound_release(tmp_path):
    from axiom_encode.corpus_resolver import resolve_local_corpus_source
    from tests.test_evals import _write_test_corpus_release

    release = _write_test_corpus_release(
        tmp_path,
        [
            {
                "citation_path": MANUAL,
                "body": SILENT,
                "source_as_of": "2026-07-17",
                "expression_date": "2026-07-17",
                "metadata": {"effective_date_printed": "2024-12-16"},
            }
        ],
    )
    return release, resolve_local_corpus_source(MANUAL, release).to_attestation()


def test_corpus_unit_metadata_reads_the_attested_row(tmp_path):
    release, attestation = _bound_release(tmp_path)
    read = sde.corpus_unit_metadata(MANUAL, release, attestation=attestation)
    assert read["effective_date_printed"] == "2024-12-16"
    ev = sde.candidate_start_date_evidence(
        MANUAL, {"source_attestation": attestation}, release
    )
    assert ev.basis_rule
    assert ev.stated_metadata.dates == (("effective_date_printed", date(2024, 12, 16)),)


@pytest.mark.parametrize(
    "tamper",
    [
        lambda a: a["row"].update(record_id="another-row"),
        lambda a: a["row"].update(provision_file_sha256="0" * 64),
        lambda a: a.update(corpus_release="another-release"),
        lambda a: a.update(corpus_release_content_sha256="0" * 64),
        lambda a: a.update(corpus_release_selector_sha256="0" * 64),
        lambda a: a.update(resolved_corpus_citation_path=STATUTE),
        lambda a: a["row"].update(citation_path=STATUTE),
        lambda a: a.pop("row"),
    ],
)
def test_corpus_unit_metadata_refuses_another_row_or_release(tmp_path, tamper):
    release, attestation = _bound_release(tmp_path)
    tampered = copy.deepcopy(attestation)
    tamper(tampered)
    assert sde.corpus_unit_metadata(MANUAL, release, attestation=tampered) is None
    ev = sde.candidate_start_date_evidence(
        MANUAL, {"source_attestation": tampered}, release
    )
    # Unread metadata never shows that nothing states a date.
    assert ev.stated_metadata is None
    assert "the unit's corpus row metadata was not read" in ev.snapshot_barriers(SILENT)


# --------------------------------------------------------------------------
# Review round 1: sliced units, row headings, proof atom paths, preference,
# date-valued metadata, the manifest shape and the writer path
# --------------------------------------------------------------------------

PARENT = "us-zz/statute/7/2014"
SLICE = PARENT + "/a"
PARENT_BODY = (
    "(a) The household receives the allowance when it pays the expense.\n"
    "(b) The agency pays it monthly."
)


def _row(path: str, *, body: str = SILENT, heading=None, metadata=None) -> dict:
    row = {
        "citation_path": path,
        "body": body,
        "source_as_of": "2026-07-17",
        "expression_date": "2026-07-17",
        "metadata": dict(metadata or {}),
    }
    if heading is not None:
        row["heading"] = heading
    return row


def _candidate(tmp_path, rows, citation):
    from axiom_encode.corpus_resolver import resolve_local_corpus_source
    from tests.test_evals import _write_test_corpus_release

    release = _write_test_corpus_release(tmp_path, rows)
    resolved = resolve_local_corpus_source(citation, release)
    attestation = resolved.to_attestation()
    return (
        release,
        attestation,
        resolved.body,
        sde.candidate_start_date_evidence(
            citation, {"source_attestation": attestation}, release
        ),
    )


def test_a_sliced_unit_reads_the_row_of_its_parent(tmp_path):
    _release, attestation, body, ev = _candidate(
        tmp_path, [_row(PARENT, body=PARENT_BODY)], SLICE
    )
    assert attestation["requested_corpus_citation_path"] == SLICE
    assert attestation["resolved_corpus_citation_path"] == PARENT
    # The parent row was read: it states no date, so the floor is a basis.
    assert ev.stated_metadata == MetadataStartDates()
    assert ev.unit_citation_paths == (SLICE, PARENT)
    assert found(module("2026-08-01"), ev, citation=SLICE, text=body) == []


def test_a_sliced_unit_takes_the_date_its_parent_row_states(tmp_path):
    rows = [_row(PARENT, body=PARENT_BODY, metadata={"effective_date": "2024-10-01"})]
    _release, _att, body, ev = _candidate(tmp_path, rows, SLICE)
    assert ev.stated_metadata.dates == (("effective_date", date(2024, 10, 1)),)
    assert found(module("2024-10-01"), ev, citation=SLICE, text=body) == []
    assert found(module("2026-08-01"), ev, citation=SLICE, text=body) == [
        (SNAPSHOT_CHECK, "2026-08-01")
    ]


def test_the_attestation_must_name_the_request(tmp_path):
    _release, attestation, _body, _ev = _candidate(
        tmp_path, [_row(PARENT, body=PARENT_BODY)], SLICE
    )
    release = _release
    other = copy.deepcopy(attestation)
    other["requested_corpus_citation_path"] = PARENT + "/b"
    assert sde.corpus_unit_metadata(SLICE, release, attestation=other) is None
    ev = sde.candidate_start_date_evidence(
        SLICE, {"source_attestation": other}, release
    )
    assert ev.stated_metadata is None
    assert ev.unit_citation_paths == (SLICE,)


def _sliced_workspace(tmp_path, release, citation):
    from axiom_encode.harness.evals import (
        _build_eval_prompt,
        parse_runner_spec,
        prepare_eval_workspace,
        resolve_corpus_source_unit,
    )
    from tests.test_evals import _canonical_rulespec_content_root

    unit = resolve_corpus_source_unit(citation, release)
    workspace = prepare_eval_workspace(
        citation=unit.requested,
        runner=parse_runner_spec("openai:gpt-5.4"),
        output_root=tmp_path / "out",
        source_text=unit.body,
        axiom_rules_path=_canonical_rulespec_content_root(tmp_path, "zz"),
        mode="cold",
        source_metadata_payload={"source_attestation": unit.source_attestation},
        provision_metadata=unit.provision_metadata,
        publisher_heading=unit.publisher_heading,
        witnessed_heading=unit.witnessed_heading,
        amendment_documents=unit.amendment_documents,
        extra_context_paths=[],
        local_corpus_release=release,
    )
    prompt = _build_eval_prompt(
        unit.requested,
        "cold",
        workspace,
        workspace.context_files,
        target_file_name="target.yaml",
        include_tests=True,
        runner_backend="openai",
    )
    return unit, workspace, prompt


def _validator_evidence(release, unit):
    from pathlib import Path

    from axiom_encode.harness import validator_pipeline as vp

    pipeline = vp.ValidatorPipeline(
        Path("/tmp/rulespec-us/us-zz"),
        Path("/tmp/unused"),
        enable_oracles=False,
        local_corpus_release=release,
        require_complete_source_unit=True,
        source_metadata={"source_attestation": unit.source_attestation},
    )
    return pipeline._complete_source_start_date_evidence(unit.requested)


FLOOR_OFFERED = "`snapshot`: the evidence floor `2026-08-01`"


@pytest.mark.parametrize(
    "rows, citation, floor_accepted",
    [
        # A sliced paragraph of a silent stored section.
        ([_row(PARENT, body=PARENT_BODY)], SLICE, True),
        # A composed container whose sole child carries a dated source note.
        (
            [
                {**_row(PARENT, body=None), "body": None},
                _row(
                    PARENT + "/1",
                    body=PARENT_BODY,
                    metadata={"source_note": "Amended effective October 1, 2024."},
                ),
            ],
            PARENT,
            False,
        ),
        # A composed container whose child states an effective date.
        (
            [
                {**_row(PARENT, body=None), "body": None},
                _row(
                    PARENT + "/1",
                    body=PARENT_BODY,
                    metadata={"effective_date": "2024-10-01"},
                ),
            ],
            PARENT,
            False,
        ),
        # A composed container whose children state nothing.
        (
            [
                {**_row(PARENT, body=None), "body": None},
                _row(PARENT + "/1", body=PARENT_BODY),
            ],
            PARENT,
            True,
        ),
    ],
    ids=["sliced", "composed-child-note", "composed-child-date", "composed-silent"],
)
def test_the_prompt_and_the_validator_read_the_same_evidence(
    tmp_path, rows, citation, floor_accepted
):
    from tests.test_evals import _write_test_corpus_release

    release = _write_test_corpus_release(tmp_path, rows)
    unit, workspace, prompt = _sliced_workspace(tmp_path, release, citation)
    validator = _validator_evidence(release, unit)
    assert workspace.start_date_evidence == validator
    accepted = (
        found(module("2026-08-01"), validator, citation=citation, text=unit.body) == []
    )
    assert accepted is floor_accepted
    assert (FLOOR_OFFERED in prompt) is floor_accepted


def test_a_composed_unit_takes_the_date_its_child_row_states(tmp_path):
    rows = [
        {**_row(PARENT, body=None), "body": None},
        _row(
            PARENT + "/1", body=PARENT_BODY, metadata={"effective_date": "2024-10-01"}
        ),
    ]
    _release, attestation, body, ev = _candidate(tmp_path, rows, PARENT)
    assert [row["citation_path"] for row in attestation["component_rows"]] == [
        PARENT + "/1"
    ]
    assert ev.stated_metadata.dates == (("effective_date", date(2024, 10, 1)),)
    assert (
        found(module("2024-10-01", cite=PARENT), ev, citation=PARENT, text=body) == []
    )


@pytest.mark.parametrize(
    ("child_dates", "dates", "unreadable"),
    [
        # The child's text is dated apart from the snapshot, by a date that does
        # not say what it is.
        (
            {"expression_date": "2024-10-01"},
            ((sde.COMPONENT_EXPRESSION_DATE_FIELD, date(2024, 10, 1)),),
            (),
        ),
        # The child is from another snapshot than the unit.
        (
            {"source_as_of": "2026-06-01", "expression_date": "2026-06-01"},
            (),
            (sde.COMPONENT_SOURCE_AS_OF_FIELD,),
        ),
        # Both.
        (
            {"source_as_of": "2026-06-01", "expression_date": "2024-10-01"},
            ((sde.COMPONENT_EXPRESSION_DATE_FIELD, date(2024, 10, 1)),),
            (sde.COMPONENT_SOURCE_AS_OF_FIELD,),
        ),
    ],
    ids=["expression-date", "source-as-of", "both"],
)
def test_the_dates_of_a_component_row_bar_the_snapshot(
    tmp_path, child_dates, dates, unreadable
):
    rows = [
        {**_row(PARENT, body=None), "body": None},
        {**_row(PARENT + "/1", body=PARENT_BODY), **child_dates},
    ]
    _release, attestation, body, ev = _candidate(tmp_path, rows, PARENT)
    assert attestation["source_as_of"] == "2026-07-17"
    assert ev.expression_date == ev.source_as_of == SNAPSHOT
    assert ev.stated_metadata == MetadataStartDates(dates, unreadable)
    assert ev.preferred_metadata_start is None
    assert "the unit's corpus row metadata states a date" in ev.snapshot_barriers(body)
    assert found(module("2026-08-01", cite=PARENT), ev, citation=PARENT, text=body) == [
        (SNAPSHOT_CHECK, "2026-08-01")
    ]
    assert found(module("2024-10-01", cite=PARENT), ev, citation=PARENT, text=body) == [
        (WITHOUT, "2024-10-01")
    ]


def test_component_rows_of_the_unit_snapshot_state_nothing():
    unit = SimpleNamespace(
        metadata={},
        source_url=None,
        heading=None,
        row=SimpleNamespace(citation_path=PARENT),
    )

    def child(source_as_of, expression_date):
        return SimpleNamespace(
            metadata={},
            source_url=None,
            heading=None,
            row=SimpleNamespace(
                citation_path=SLICE,
                source_as_of=source_as_of,
                expression_date=expression_date,
            ),
        )

    merged = sde._merged_metadata_start_dates
    assert merged(unit, [child("2026-07-17", "2026-07-17")], source_as_of=SNAPSHOT) == (
        MetadataStartDates()
    )
    # A component date that is missing or not one ISO date bars the snapshot.
    for source_as_of, expression_date, field in (
        (None, "2026-07-17", sde.COMPONENT_SOURCE_AS_OF_FIELD),
        ("2026-07-17", None, sde.COMPONENT_EXPRESSION_DATE_FIELD),
        ("2026-07-17", "2026-07-17T00:00:00", sde.COMPONENT_EXPRESSION_DATE_FIELD),
    ):
        assert merged(
            unit, [child(source_as_of, expression_date)], source_as_of=SNAPSHOT
        ) == MetadataStartDates((), (field,))
    # The unit's own snapshot must be known to compare with.
    assert merged(
        unit, [child("2026-07-17", "2026-07-17")], source_as_of=None
    ) == MetadataStartDates((), (sde.COMPONENT_SOURCE_AS_OF_FIELD,))
    # The unit's own row is not a component: its dates are read elsewhere.
    unit_row = SimpleNamespace(
        metadata={},
        source_url=None,
        heading=None,
        row=SimpleNamespace(
            citation_path=PARENT,
            source_as_of="2026-06-01",
            expression_date="2024-10-01",
        ),
    )
    assert merged(unit_row, [], source_as_of=SNAPSHOT) == MetadataStartDates()


def test_a_composed_unit_with_an_unread_component_reads_no_metadata(tmp_path):
    rows = [
        {**_row(PARENT, body=None), "body": None},
        _row(PARENT + "/1", body=PARENT_BODY),
    ]
    release, attestation, _body, _ev = _candidate(tmp_path, rows, PARENT)
    tampered = copy.deepcopy(attestation)
    tampered["component_rows"][0]["record_id"] = "another-row"
    ev = sde.candidate_start_date_evidence(
        PARENT, {"source_attestation": tampered}, release
    )
    assert ev.stated_metadata is None
    resolved = sde._attested_unit_resolution(PARENT, release, attestation)
    missing = dataclasses.replace(
        resolved,
        component_rows=(
            dataclasses.replace(resolved.component_rows[0], record_id="another-row"),
        ),
    )
    assert sde._attested_component_records(missing, release) is None


def test_a_component_row_the_release_cannot_read_bars_the_snapshot(
    tmp_path, monkeypatch
):
    # The attestation matches, but one component row cannot be read in the
    # bound release (for example a provision file that went missing): the
    # unit's metadata is unread, which never supports the snapshot.
    rows = [
        {**_row(PARENT, body=None), "body": None},
        _row(PARENT + "/1", body=PARENT_BODY),
    ]
    release, attestation, _body, ev = _candidate(tmp_path, rows, PARENT)
    assert ev.stated_metadata is not None
    monkeypatch.setattr(sde, "_attested_component_records", lambda *_: None)
    unread = sde.candidate_start_date_evidence(
        PARENT, {"source_attestation": attestation}, release
    )
    assert unread.stated_metadata is None
    assert "the unit's corpus row metadata was not read" in unread.snapshot_barriers(
        PARENT_BODY
    )


@pytest.mark.parametrize(
    "rows, citation",
    [
        # A regulation unit whose own row heading states an effective date.
        (
            [
                _row("us-zz/regulation/1/2", heading="Part 2"),
                _row("us-zz/regulation/1/2/3", heading="Effective: October 1, 2024"),
            ],
            "us-zz/regulation/1/2/3",
        ),
        # A manual unit whose dated heading is shared with a sibling, so it
        # is not witnessed as the unit's own heading.
        (
            [
                _row("us-zz/manual/agency/snap", heading="SNAP Manual"),
                _row(MANUAL, heading="Standards (Rev. 10-24)"),
                _row(
                    "us-zz/manual/agency/snap/block-4",
                    heading="Standards (Rev. 10-24)",
                ),
            ],
            MANUAL,
        ),
    ],
    ids=["regulation-effective-heading", "manual-shared-heading"],
)
def test_a_recorded_row_heading_that_dates_the_text_bars_the_snapshot(
    tmp_path, rows, citation
):
    _release, _att, body, ev = _candidate(tmp_path, rows, citation)
    assert ev.publisher_heading is None
    assert ev.row_heading == next(
        row["heading"] for row in rows if row["citation_path"] == citation
    )
    assert "the unit's recorded publisher heading dates the unit's text" in (
        ev.snapshot_barriers(body)
    )
    assert found(module("2026-08-01"), ev, citation=citation, text=body) == [
        (SNAPSHOT_CHECK, "2026-08-01")
    ]


def test_a_dateless_row_heading_leaves_the_snapshot(tmp_path):
    rows = [
        _row("us-zz/regulation/1/2", heading="Part 2"),
        _row("us-zz/regulation/1/2/3", heading="Standard deductions"),
    ]
    _release, _att, body, ev = _candidate(tmp_path, rows, "us-zz/regulation/1/2/3")
    assert ev.row_heading == "Standard deductions"
    assert (
        found(module("2026-08-01"), ev, citation="us-zz/regulation/1/2/3", text=body)
        == []
    )


def test_a_proof_atom_counts_only_when_it_cites_the_unit():
    quote = "applications filed after October 1, 2008"
    own = evidence(unit_citation_paths=(STATUTE,))
    assert (
        found(module("2008-10-01", excerpt=quote, cite=STATUTE), own, citation=STATUTE)
        == []
    )
    # A date quoted from another unit does not date this unit's text.
    assert found(
        module("2008-10-01", excerpt=quote, cite="us/statute/7/2012/a"),
        own,
        citation=STATUTE,
    ) == [(WITHOUT, "2008-10-01")]
    # Neither does an atom that names no unit.
    assert found(
        module("2008-10-01", excerpt=quote, cite=None), own, citation=STATUTE
    ) == [(WITHOUT, "2008-10-01")]
    # The legacy reader (validate) still reads every effective_period atom.
    rule = module("2008-10-01", excerpt=quote, cite=None)["rules"][0]
    assert sde.start_date_proof_texts(rule) == (quote,)
    assert sde.start_date_proof_texts(rule, citation_paths=(STATUTE,)) == ()


SIBLING_DATED_BODY = (
    "(a) The household receives the allowance when it pays the expense.\n"
    "(b) The agency pays it monthly, effective October 1, 2008."
)


def test_a_sliced_unit_takes_no_date_from_a_sibling_paragraph(tmp_path):
    _release, _att, body, ev = _candidate(
        tmp_path, [_row(PARENT, body=SIBLING_DATED_BODY)], SLICE
    )
    assert "2008" not in body
    sibling = "(b) The agency pays it monthly, effective October 1, 2008."
    # An atom that cites the stored parent counts only inside the slice body.
    assert found(
        module("2008-10-01", excerpt=sibling, cite=PARENT),
        ev,
        citation=SLICE,
        text=body,
    ) == [(WITHOUT, "2008-10-01")]
    # An atom that cites the slice itself is read as before (proof validation
    # authenticates its text against the slice).
    assert (
        found(
            module("2008-10-01", excerpt=sibling, cite=SLICE),
            ev,
            citation=SLICE,
            text=body,
        )
        == []
    )


def test_only_own_atom_evidence_from_outside_the_unit_body_counts():
    paths = (SLICE, PARENT)
    slice_text = "(a) The household receives the allowance when it pays the expense."
    history = "Amended effective October 1, 2008."
    # An atom of the stored parent is no support, inside the slice or not.
    for excerpt in ("pays the expense.", history):
        parent = module("2008-10-01", excerpt=excerpt, cite=PARENT)["rules"][0]
        assert (
            sde.start_date_proof_texts(
                parent, citation_paths=paths, unit_text=slice_text
            )
            == ()
        )
    # An atom that cites a third unit is no support either.
    other = module("2008-10-01", excerpt=history, cite="us/statute/7/2012/a")["rules"][
        0
    ]
    assert (
        sde.start_date_proof_texts(other, citation_paths=paths, unit_text=slice_text)
        == ()
    )
    # The unit's own atom: a text inside the unit body adds nothing (the unit
    # text is read already); a text from outside it (source history) counts.
    inside = module("2008-10-01", excerpt="  pays the\n expense. ", cite=SLICE)[
        "rules"
    ][0]
    assert (
        sde.start_date_proof_texts(inside, citation_paths=paths, unit_text=slice_text)
        == ()
    )
    own = module("2008-10-01", excerpt=history, cite=SLICE)["rules"][0]
    assert sde.start_date_proof_texts(
        own, citation_paths=paths, unit_text=slice_text
    ) == (history,)
    blank = module("2008-10-01", excerpt="   ", cite=SLICE)["rules"][0]
    assert (
        sde.start_date_proof_texts(blank, citation_paths=paths, unit_text=slice_text)
        == ()
    )


@pytest.mark.parametrize(
    ("body", "excerpt", "start"),
    [
        # A month-level fragment cut from a day-level date.
        ("The rate applies from 15 March 2026 on.", "March 2026", "2026-03-01"),
        ("The rate applies from 15/03/2026 on.", "03/2026", "2026-03-01"),
        # A fragment cut before a range: the text prints no single date.
        (
            "The rate holds for the 3/1/2026-27 season.",
            "for the 3/1/2026",
            "2026-03-01",
        ),
    ],
    ids=["month-name", "month-number", "range"],
)
def test_a_fragment_of_the_unit_text_prints_no_date(body, excerpt, start):
    ev = evidence(unit_citation_paths=(MANUAL,))
    assert excerpt in body
    assert found(module(start, excerpt=excerpt), ev, text=body) == [(WITHOUT, start)]


@pytest.mark.parametrize(
    ("excerpt", "printed"),
    [
        ("Amended, effective March 2026.", True),
        ("Effective March 1, 2026.", True),
        ("2026-03-01 amendment.", True),
        # A month with a year, or a day-first date, at the very start of an
        # excerpt may have lost its day number.
        ("March 2026 amendment.", False),
        ("03/2026 amendment.", False),
        ("1 March 2026 amendment.", False),
        ("May 2026 amendment.", False),
    ],
)
def test_source_history_evidence_reads_the_excerpt_alone(excerpt, printed):
    start = "2026-05-01" if excerpt.startswith("May") else "2026-03-01"
    ev = evidence(unit_citation_paths=(MANUAL,))
    result = found(module(start, excerpt=excerpt), ev)
    assert (result == []) is printed
    assert sde.excerpt_prints_date(excerpt, date.fromisoformat(start)) is printed


@pytest.mark.parametrize(
    "metadata, preferred",
    [
        # The effective date wins over the current-through date.
        (
            {"effective_date": "2020-07-04", "compiled_through_date": "2026-06-30"},
            date(2020, 7, 4),
        ),
        # Only a current-through date: it is named.
        ({"compiled_through_date": "2026-06-30"}, date(2026, 6, 30)),
        # Two effective-date fields agree.
        (
            {"effective_date": "2020-07-04", "effective_date_printed": "2020-07-04"},
            date(2020, 7, 4),
        ),
        # Two effective-date fields disagree: no single date is named.
        ({"effective_date": "2020-07-04", "rule_effective_date": "2021-01-01"}, None),
        # Two revision dates disagree, no effective date: none is named.
        (
            {
                "manual_revision_date": "2025-01-01",
                "nmac_current_through": "2026-01-01",
            },
            None,
        ),
    ],
)
def test_preferred_metadata_start_order(metadata, preferred):
    ev = evidence(stated_metadata=metadata_start_dates(metadata))
    assert ev.preferred_metadata_start == preferred
    # Every stated date is a basis, except a revision or current-through date
    # while an effective date is stated.
    effective = any(name in sde.EFFECTIVE_DATE_FIELDS for name in metadata)
    for name, value in ev.stated_metadata.dates:
        if effective and name in sde.CURRENCY_DATE_FIELDS:
            expected = None
        elif name == sde.REVISION_DATE_FIELD:
            expected = "revision"
        else:
            expected = "metadata"
        assert _basis(value, ev) == expected


@pytest.mark.parametrize(
    "effective",
    [
        {"effective_date": "October 1, 2024"},
        {"rule_effective_date": "2024-10-01T00:00:00"},
        {"effective_date_note": "Effective October 1, 2024."},
        {"effective_basis": "Amended 10/01/2024."},
    ],
    ids=["effective-text", "effective-timestamp", "effective-note", "effective-basis"],
)
def test_an_unreadable_effective_date_takes_the_basis_from_a_revision_date(
    effective,
):
    metadata = {**effective, "manual_revision_date": "2025-03-01"}
    ev = evidence(stated_metadata=metadata_start_dates(metadata))
    assert ev.stated_metadata.dates == (("manual_revision_date", date(2025, 3, 1)),)
    assert ev.metadata_basis_fields == ()
    assert ev.preferred_metadata_start is None
    assert _basis(date(2025, 3, 1), ev) is None
    assert ev.overridden_currency_dates == frozenset({date(2025, 3, 1)})
    # A note that is not about the effective date leaves the revision date
    # a basis.
    other = evidence(
        stated_metadata=metadata_start_dates(
            {"source_note": "Amended 10/01/2024.", "manual_revision_date": "2025-03-01"}
        )
    )
    assert _basis(date(2025, 3, 1), other) == "revision"
    assert other.preferred_metadata_start == date(2025, 3, 1)


REVISED = date(2026, 7, 1)


def revision_evidence(text: str = SILENT, **kwargs) -> StartDateEvidence:
    metadata = {"manual_revision_date": "2026-07-01", **kwargs.pop("metadata", {})}
    return evidence(
        stated_metadata=metadata_start_dates(metadata),
        effective_phrases=sde.effective_date_phrases(text),
        **kwargs,
    )


@pytest.mark.parametrize(
    "text",
    [
        SILENT,
        "SNAP MANUAL  R. 7/1/2026  " + SILENT,
        "Revised July 1, 2026. " + SILENT,
        # No full date directly behind "effective".
        "Effective May 1 the household receives the allowance.",
        "Changes are effective the month after the report of 10/1/2025.",
        "Benefits stay effective through June 30, 2024.",
    ],
    ids=["silent", "label", "revised", "no-year", "not-directly", "an-end"],
)
def test_a_revision_date_is_recorded_as_revision(text):
    ev = revision_evidence(text)
    assert ev.effective_phrases == ()
    assert _basis(REVISED, ev, text) == "revision"
    assert ev.preferred_metadata_start == REVISED
    assert found(module("2026-07-01"), ev, text=text) == []


def test_a_revision_date_that_something_states_as_effective_keeps_that_basis():
    text = "Effective July 1, 2026, " + SILENT
    assert _basis(REVISED, revision_evidence(text), text) == "printed"
    headed = revision_evidence(publisher_heading="Allowance Effective July 1, 2026")
    assert _basis(REVISED, headed) == "heading"
    stated = revision_evidence(metadata={"effective_date": "2026-07-01"})
    assert _basis(REVISED, stated) == "metadata"


@pytest.mark.parametrize(
    "phrase",
    [
        "Effective July 1, 2024",
        "Effective October 1, 2025",
        "Effective 10/1/08",
        "EFFECTIVE 12/19/09",
        "effective January 17, 1991",
        "Effective Date: 10/01/2025",
        "effective as of October 1, 2025",
        "effective on Oct. 1, 2025",
        "effective 2025-10-01",
        "Effective October 1,2018",
        "Effective, January 1, 2022",
        "EFFECTIVE DATE IS MAY 1, 2020",
        "effective from october 1, 2025",
        "effective 1 October 2025",
        "no longer effective October 1, 2024",
    ],
)
def test_an_effective_date_in_the_text_takes_the_basis_from_a_revision_date(phrase):
    # The shape of the pages that print when their own rule starts, and that
    # the corpus dates by the revision of the whole volume.
    text = f"R. 7/1/2026  {phrase}, the household receives the allowance."
    ev = revision_evidence(text)
    assert ev.effective_phrases == (phrase.removeprefix("no longer "),)
    assert _basis(REVISED, ev, text) is None
    assert ev.metadata_basis_fields == ()
    assert ev.metadata_dates == frozenset()
    assert ev.preferred_metadata_start is None
    assert sde.metadata_date_fields(ev) == {}
    assert found(module("2026-07-01"), ev, text=text) == [(WITHOUT, "2026-07-01")]


def test_a_line_break_or_a_range_does_not_hide_an_effective_date():
    phrases = sde.effective_date_phrases
    assert phrases("effective \n\t October\xa01, 2025.") == (
        "effective October 1, 2025",
    )
    assert phrases("Effective 03/01/2022-09/30/2022") == ("Effective 03/01/2022",)
    assert phrases("effective" + " " * 200_000 + "x") == ()
    # A long s is no "s" of a month name.
    assert phrases("effective \u017fept 1, 2026") == ()


def test_the_issue_does_not_offer_a_refused_revision_date_that_the_page_prints():
    text = "R. 7/1/2026  Effective October 1, 2025, " + SILENT
    ev = revision_evidence(text)
    issue = date_silent_start_issues(
        module("2026-07-01"), text, corpus_citation_path=MANUAL, evidence=ev
    )[0]
    note = sde.refused_revision_dates_text([REVISED])
    assert note.startswith("not a basis, also where the unit text prints it: `2026-")
    assert note in issue.expected
    for other in (revision_evidence(), evidence()):
        assert other.refused_revision_dates == ()
        assert "not a basis" not in sde.available_start_bases_text(other, SILENT)


@pytest.mark.parametrize("printed", [True, False], ids=["effective-text", "silent"])
def test_prompt_and_validator_read_the_same_revision_date(tmp_path, printed):
    text = "R. 7/1/2026 " + ("Effective October 1, 2025, " if printed else "") + SILENT
    release, _attestation, body, ev = _candidate(
        tmp_path,
        [_row(MANUAL, body=text, metadata={"manual_revision_date": "2026-07-01"})],
        MANUAL,
    )
    unit, _workspace, prompt = _sliced_workspace(tmp_path, release, MANUAL)
    assert _validator_evidence(release, unit) == ev
    assert _basis(REVISED, ev, body) == (None if printed else "revision")
    note = "Not a basis, also where the unit text prints it: `2026-07-01`"
    offered = (
        "`metadata`: a date the corpus metadata states for this unit: `2026-07-01`"
    )
    assert (note in prompt) is printed
    assert (offered in prompt) is not printed
    assert ("use `2026-07-01`" in prompt) is not printed


def test_the_printed_effective_date_is_the_start():
    text = "Effective October 1, 2025, " + SILENT
    ev = revision_evidence(text)
    assert found(module("2025-10-01"), ev, text=text) == []
    issue = date_silent_start_issues(
        module("2026-07-01"),
        text,
        corpus_citation_path=MANUAL,
        evidence=ev,
    )[0]
    assert "the revision date of the corpus metadata" in str(issue)
    assert "`Effective October 1, 2025`" in str(issue)


def test_several_effective_dates_leave_no_start_for_the_whole_page():
    # A list of countries, each with its own date: no date fits the page.
    text = (
        "Refugees of A, effective January 17, 1991, of B, effective January 1, "
        "2003, and of C, effective March 19, 2003, are eligible."
    )
    ev = revision_evidence(text)
    assert len(ev.effective_phrases) == 3
    assert ev.preferred_metadata_start is None
    assert found(module("2026-07-01"), ev, text=text) == [(WITHOUT, "2026-07-01")]


def test_an_expression_date_that_repeats_the_revision_date_is_no_way_around():
    text = "Effective October 1, 2025, " + SILENT
    ev = revision_evidence(text, expression_date=REVISED)
    assert _basis(REVISED, ev, text) is None
    other = revision_evidence(text, expression_date=date(2026, 5, 1))
    assert _basis(date(2026, 5, 1), other, text) is None
    stated = dataclasses.replace(other, expression_states_a_start=True)
    assert _basis(date(2026, 5, 1), stated, text) == "metadata"


def test_a_composed_unit_does_not_get_a_component_revision_date_back(tmp_path):
    # The rows of these manuals repeat the revision date as `expression_date`.
    def composed(name, text):
        page = _row(
            PARENT + "/1", body=text, metadata={"manual_revision_date": "2026-07-01"}
        )
        rows = [
            {**_row(PARENT, body=None), "body": None},
            {**page, "expression_date": "2026-07-01"},
        ]
        (tmp_path / name).mkdir()
        _release, _attestation, body, ev = _candidate(tmp_path / name, rows, PARENT)
        assert {field for field, _value in ev.stated_metadata.dates} == {
            "manual_revision_date",
            sde.COMPONENT_EXPRESSION_DATE_FIELD,
        }
        return ev, body

    ev, body = composed("dated", "R. 7/1/2026 Effective October 1, 2025, " + SILENT)
    assert _basis(REVISED, ev, body) is None
    assert ev.preferred_metadata_start is None
    assert ev.refused_revision_dates == (REVISED,)
    ev, body = composed("silent", "R. 7/1/2026 " + SILENT)
    assert _basis(REVISED, ev, body) == "revision"


@pytest.mark.parametrize(
    "phrase",
    [
        "Effective July 1, 2026",
        "Effective July 1,2026",
        "effective july 1, 2026",
        "effective 1 july 2026",
        "effective 1st day of July, 2026",
        "EFFECTIVE DATE IS JULY 1, 2026",
        "Effective 7/1/26",
        "Effective 07-01-2026",
        "effective 2026-07-01",
        "Effective 7/1/2026-6/30/2027",
    ],
)
def test_a_revision_date_printed_as_effective_in_any_read_form_is_kept(phrase):
    text = f"{phrase}, " + SILENT
    ev = revision_evidence(text)
    assert ev.effective_phrases
    assert ev.revision_dates == frozenset()
    assert _basis(REVISED, ev, text) in ("printed", "metadata")


@pytest.mark.parametrize(
    "phrase", ["Effective 7/1/16", "Effective 1/7/2026", "Effective June 1, 2026"]
)
def test_another_effective_date_is_not_the_revision_date(phrase):
    ev = revision_evidence(f"{phrase}, " + SILENT)
    assert ev.refused_revision_dates == (REVISED,)


def test_an_effective_date_in_the_text_leaves_other_metadata_dates_alone():
    text = "Effective October 1, 2025, " + SILENT
    for field in ("compiled_through_date", "nmac_current_through", "effective_date"):
        ev = evidence(
            stated_metadata=metadata_start_dates({field: "2026-07-01"}),
            effective_phrases=sde.effective_date_phrases(text),
        )
        assert _basis(REVISED, ev, text) == "metadata"


def test_a_date_that_another_metadata_field_states_too_keeps_that_basis():
    text = "Effective October 1, 2025, " + SILENT
    ev = revision_evidence(text, metadata={"compiled_through_date": "2026-07-01"})
    assert _basis(REVISED, ev, text) == "metadata"


def test_a_current_through_date_is_no_basis_beside_an_effective_date():
    metadata = {"effective_date": "2020-07-04", "compiled_through_date": "2026-06-30"}
    ev = evidence(stated_metadata=metadata_start_dates(metadata))
    assert _basis(date(2020, 7, 4), ev) == "metadata"
    assert _basis(date(2026, 6, 30), ev) is None
    assert ev.overridden_currency_dates == frozenset({date(2026, 6, 30)})
    issues = date_silent_start_issues(
        module("2026-06-30"),
        SILENT,
        corpus_citation_path=MANUAL,
        evidence=ev,
        raw_content=yaml.safe_dump(module("2026-06-30"), sort_keys=False),
    )
    assert [(i.check, i.found) for i in issues] == [(WITHOUT, "2026-06-30")]
    assert "no basis while the metadata also states an effective date" in str(issues[0])
    # The bases the unit offers name only the effective date.
    assert "2026-06-30" not in issues[0].expected
    # Without an effective date, the current-through date is a basis.
    alone = evidence(
        stated_metadata=metadata_start_dates({"compiled_through_date": "2026-06-30"})
    )
    assert _basis(date(2026, 6, 30), alone) == "metadata"


@pytest.mark.parametrize(
    "metadata",
    [
        {"commencement_date": "2027-04-01"},
        {"revision_date": "2025-03-01"},
        {"amendments": [{"effective": "2024-10-01"}]},
        {"expression_date": "2025-01-01", "source_as_of": "2026-07-17"},
    ],
)
def test_any_metadata_field_with_an_iso_date_bars_the_snapshot(metadata):
    read = metadata_start_dates(metadata, source_as_of=SNAPSHOT)
    assert read.dates == () and read.unreadable_fields
    ev = evidence(stated_metadata=read)
    assert "the unit's corpus row metadata states a date" in ev.snapshot_barriers(
        SILENT
    )
    assert found(module("2026-08-01"), ev) == [(SNAPSHOT_CHECK, "2026-08-01")]
    # Such a field supports nothing: its date is no basis.
    assert found(module("2027-04-01"), ev) == [(WITHOUT, "2027-04-01")]


@pytest.mark.parametrize(
    "metadata",
    [
        {"source_credit": "(Pub. L. 88-525, Aug. 31, 1964)"},
        {"history": "Amended effective October 1, 2024."},
        {"approved": "10/01/2024"},
        {"pdf_blob_name": "475 NAC 1 (12-24-2025).pdf"},
        {"stamps": ["Rev. 10-24"]},
        {"blocks": [{"caption": "Revised March 2025"}]},
        {"title": "Income Limits FY 2026"},
        # The snapshot date inside other text is not an exact echo.
        {"verified": "verified 2026-07-17"},
        # An ISO date joined to other words by dashes or slashes.
        {"pdf_url": "https://example.invalid/notice-2025-10-01.pdf"},
        # A slash date with a two-digit year, and a month with a year joined
        # by a dash or a slash.
        {"approved": "3/1/26"},
        {"approved": "12/31/99"},
        {"form": "SNAP-1 (03-2026)"},
        {"form": "SNAP-1 (March-2026)"},
        {"form": "SNAP-1 Mar/2026"},
        {"form": "SNAP-1 May-2026"},
    ],
    ids=[
        "source-credit",
        "note",
        "numeric",
        "file-name",
        "short-stamp",
        "nested",
        "fy",
        "echo-in-text",
        "joined-iso",
        "m-d-yy",
        "m-d-yy-end-of-year",
        "month-dash-year",
        "month-name-dash-year",
        "month-name-slash-year",
        "may-dash-year",
    ],
)
def test_a_metadata_string_that_prints_a_date_bars_the_snapshot(metadata):
    read = metadata_start_dates(metadata, source_as_of=SNAPSHOT)
    assert read.dates == () and read.unreadable_fields == tuple(metadata)
    ev = evidence(stated_metadata=read)
    assert found(module("2026-08-01"), ev) == [(SNAPSHOT_CHECK, "2026-08-01")]


@pytest.mark.parametrize(
    "metadata",
    [
        # Section numbers, identifiers and paths are not dates.
        {"section": "2014", "identifier": "/us/usc/t7/s2014/d/12"},
        {"parent_citation_path": "us/statute/7/2014/d"},
        {"references_to": ["us/statute/7/2015", "us/statute/7/2020"]},
        {
            "statute_reference": "7 USC 2015(f)",
            "heading": "Food and Nutrition Act of 2008",
        },
        # Memo and outline numbers in a page title.
        {"title": "PM 06-24-07 Premiums and Co-Pays"},
        {"title": "WAG 03-16-02: Meeting the SNAP Work Requirement"},
        # A slash run that is no valid month and day, or a dash run that is
        # no month with a year.
        {"ratio": "13/1/26", "part": "3/32/26"},
        {"code": "13-2026", "part": "10-1999x", "id": "A10-2024"},
        # Exactly the ISO snapshot date restates the snapshot.
        {"verified": " 2026-07-17 "},
    ],
    ids=[
        "section",
        "parent-path",
        "references",
        "act-name",
        "memo-number",
        "outline-number",
        "no-valid-short-date",
        "no-month-year",
        "exact-echo",
    ],
)
def test_numbers_and_an_exact_snapshot_echo_leave_the_snapshot(metadata):
    read = metadata_start_dates(metadata, source_as_of=SNAPSHOT)
    assert read == MetadataStartDates()
    assert found(module("2026-08-01"), evidence(stated_metadata=read)) == []


def test_a_us_code_row_whose_other_field_prints_a_date_is_still_barred():
    metadata = dict(CREATED, source_credit="(Pub. L. 88-525, Aug. 31, 1964)")
    read = metadata_start_dates(
        metadata, source_as_of=SNAPSHOT, source_url="https://uscode.house.gov/x"
    )
    assert read.unreadable_fields == ("source_credit",)


@pytest.mark.parametrize(
    "metadata",
    [
        # A renderer provenance block: its retrieval timestamp is a capture
        # field at any depth, and its URL carries only the snapshot date.
        {
            "paragraph_evidence": {
                "renderer_url": "https://example.test/renderer/2026-07-17/title-7",
                "retrieved": "2026-12-03",
            }
        },
        {"verified": "2026-07-17", "source_as_of": "2026-07-17"},
        {"capture": [{"fetched_at": "2026-12-03T10:00:00Z"}]},
        {"retrieved_at": "2026-12-03T10:00:00Z", "fetch_date": "2026-12-04"},
    ],
)
def test_capture_dates_and_the_snapshot_date_leave_the_snapshot(metadata):
    read = metadata_start_dates(metadata, source_as_of=SNAPSHOT)
    assert read == MetadataStartDates()
    assert found(module("2026-08-01"), evidence(stated_metadata=read)) == []


# TOUCHED_BEFORE is a value of Missouri's SNAP manual: 463 of its stored sections
# were last saved before the snapshot. 76 come from a web archive's copy of the
# snapshot day and were saved again later; ARCHIVED is one of them, moved to the
# snapshot of this file.
TOUCHED_BEFORE = {"sitemap_lastmod": "2025-02-24T08:49:42-06:00"}
ARCHIVED = {
    "sitemap_lastmod": "2026-08-02T15:42:42-06:00",
    "archive_timestamp": "20260717082733",
}


@pytest.mark.parametrize(
    "metadata",
    [
        TOUCHED_BEFORE,
        {"sitemap_lastmod": "2025-02-24"},
        {"sitemap_lastmod": "2026-07-17T23:59:59Z"},
    ],
)
def test_a_page_last_saved_before_the_snapshot_leaves_it(metadata):
    read = metadata_start_dates(metadata, source_as_of=SNAPSHOT)
    assert read == MetadataStartDates()
    ev = evidence(stated_metadata=read)
    assert _basis(SNAPSHOT, ev) == "snapshot"
    assert found(module("2026-08-01"), ev) == []
    # The date itself is no start, and another stated date still bars.
    assert _basis(date(2025, 2, 24), ev) is None
    both = metadata_start_dates(
        {**metadata, "created_date": "2026-04-17"}, source_as_of=SNAPSHOT
    )
    assert both.unreadable_fields == ("created_date",)
    stated = metadata_start_dates(
        {**metadata, "effective_date": "2025-10-01"}, source_as_of=SNAPSHOT
    )
    assert stated.dates == (("effective_date", date(2025, 10, 1)),)
    # A page that prints a date keeps the snapshot barred.
    printed = "Rates effective October 1, 2025."
    assert _basis(SNAPSHOT, ev, printed) is None


@pytest.mark.parametrize(
    "metadata",
    [
        {"sitemap_lastmod": "2026-07-18T00:00:01Z"},
        ARCHIVED,
        # Every copy from a web archive bars, whenever the page was saved: here
        # before the copy, after it on the same day, and with a copy of a day
        # before the last change.
        {**TOUCHED_BEFORE, "archive_timestamp": "20260717082733"},
        {**ARCHIVED, "sitemap_lastmod": "2026-07-17T15:42:42-06:00"},
        {**TOUCHED_BEFORE, "archive_timestamp": "20240101000000"},
        {**TOUCHED_BEFORE, "archive_timestamp": None},
        # Not the form of a sitemap, no calendar date, or not a top-level key.
        {"sitemap_lastmod": "2025-02-24, for rules from 2025-10-01"},
        {"sitemap_lastmod": "2025-02-30"},
        {"sitemap_lastmod": ["2025-02-24"]},
        {"page": TOUCHED_BEFORE},
    ],
)
def test_a_later_day_or_an_archived_copy_bars_the_snapshot(metadata):
    read = metadata_start_dates(metadata, source_as_of=SNAPSHOT)
    assert read.unreadable_fields == (next(iter(metadata)),)
    assert _basis(SNAPSHOT, evidence(stated_metadata=read)) is None


def test_without_a_snapshot_day_the_day_of_saving_bars():
    assert metadata_start_dates(TOUCHED_BEFORE).unreadable_fields == (
        "sitemap_lastmod",
    )
    echoed = {**TOUCHED_BEFORE, "source_as_of": "2026-07-17"}
    assert metadata_start_dates(echoed) == MetadataStartDates()


def test_a_file_creation_date_without_a_source_url_bars_the_snapshot():
    # Without a US Code `source_url`, `created_date` is a stated date: it dates
    # the text apart from the snapshot.
    read = metadata_start_dates({"created_date": "2026-04-17"}, source_as_of=SNAPSHOT)
    assert read.unreadable_fields == ("created_date",)
    ev = evidence(stated_metadata=read, unit_citation_paths=(STATUTE,))
    assert found(module("2026-08-01"), ev, citation=STATUTE) == [
        (SNAPSHOT_CHECK, "2026-08-01")
    ]


# --------------------------------------------------------------------------
# `created_date` on US Code rows: a capture date, scoped by the exact host of
# the row's `source_url` (the US Code ingest writes the date its USLM file was
# made; another ingest writes an enactment date under the same name)
# --------------------------------------------------------------------------

USC_UNIT = "us/statute/7/2014/e"
US_CODE_URL = "https://uscode.house.gov/download/releasepoints/us/pl/119/1/usc07.xml"
CREATED = {"created_date": "2026-04-17"}


def _usc_row(source_url, metadata) -> dict:
    row = _row(USC_UNIT, metadata=metadata)
    if source_url is not None:
        row["source_url"] = source_url
    return row


def test_a_us_code_row_with_only_created_date_keeps_the_snapshot(tmp_path):
    rows = [_usc_row(US_CODE_URL, CREATED)]
    _release, _att, body, ev = _candidate(tmp_path, rows, USC_UNIT)
    assert ev.stated_metadata == MetadataStartDates()
    assert ev.snapshot_barriers(body) == ()
    start = module("2026-08-01", cite=USC_UNIT)
    assert found(start, ev, citation=USC_UNIT, text=body) == []


def test_a_us_code_row_with_a_real_effective_date_is_still_barred(tmp_path):
    rows = [_usc_row(US_CODE_URL, dict(CREATED, effective_date="2024-10-01"))]
    _release, _att, body, ev = _candidate(tmp_path, rows, USC_UNIT)
    # `created_date` is skipped; the effective date still states the start.
    assert ev.stated_metadata == MetadataStartDates(
        (("effective_date", date(2024, 10, 1)),)
    )
    assert (
        found(module("2024-10-01", cite=USC_UNIT), ev, citation=USC_UNIT, text=body)
        == []
    )
    assert found(
        module("2026-08-01", cite=USC_UNIT), ev, citation=USC_UNIT, text=body
    ) == [(SNAPSHOT_CHECK, "2026-08-01")]


def test_a_public_law_row_with_created_date_is_still_barred(tmp_path):
    # A public-law script writes the enactment date into `created_date`.
    url = "https://www.govinfo.gov/content/pkg/PLAW-119publ21/uslm/PLAW-119publ21.xml"
    rows = [_usc_row(url, {"created_date": "2025-07-04"})]
    _release, _att, body, ev = _candidate(tmp_path, rows, USC_UNIT)
    assert ev.stated_metadata.unreadable_fields == ("created_date",)
    assert found(
        module("2026-08-01", cite=USC_UNIT), ev, citation=USC_UNIT, text=body
    ) == [(SNAPSHOT_CHECK, "2026-08-01")]


@pytest.mark.parametrize(
    "source_url",
    [
        None,
        "",
        "https://uscode.house.gov.example.test/usc07.xml",
        "https://example.test/uscode.house.gov/usc07.xml",
        "https://uscode.house.gov@example.test/usc07.xml",
        "https://notuscode.house.gov/usc07.xml",
        "https://house.gov/usc07.xml",
        "uscode.house.gov/download/usc07.xml",
        "https://example.test/?host=uscode.house.gov",
        "https://[uscode.house.gov/usc07.xml",
        # Malformed locations that a lenient reader takes for the host.
        "https://evil.example\\@uscode.house.gov/usc07.xml",
        "https://user@uscode.house.gov/usc07.xml",
        "https://uscode.house.gov\\.example.test/usc07.xml",
        "https://uscode.house.gov:abc/usc07.xml",
        "https://uscode.house.gov:99999/usc07.xml",
        "https://uscode.house.gov:/usc07.xml",
        "https://uscode.house.gov./usc07.xml",
        "https://www.uscode.house.gov/usc07.xml",
    ],
)
def test_a_look_alike_host_keeps_created_date_a_stated_date(tmp_path, source_url):
    assert not sde.is_us_code_source_url(source_url)
    rows = [_usc_row(source_url, CREATED)]
    _release, _att, body, ev = _candidate(tmp_path, rows, USC_UNIT)
    assert ev.stated_metadata.unreadable_fields == ("created_date",)
    assert found(
        module("2026-08-01", cite=USC_UNIT), ev, citation=USC_UNIT, text=body
    ) == [(SNAPSHOT_CHECK, "2026-08-01")]


@pytest.mark.parametrize(
    "source_url",
    ["ftp://uscode.house.gov/usc07.xml", "//uscode.house.gov/usc07.xml"],
)
def test_the_us_code_host_needs_an_http_scheme(source_url):
    assert not sde.is_us_code_source_url(source_url)
    read = metadata_start_dates(CREATED, source_as_of=SNAPSHOT, source_url=source_url)
    assert read.unreadable_fields == ("created_date",)


@pytest.mark.parametrize(
    "source_url",
    [
        US_CODE_URL,
        "http://uscode.house.gov/view.xhtml",
        "https://USCODE.house.gov:443/x",
    ],
)
def test_the_exact_us_code_host_is_read_from_the_parsed_url(source_url):
    assert sde.is_us_code_source_url(source_url)


def test_the_us_code_exemption_is_only_created_date_at_the_top_level():
    read = metadata_start_dates(
        {
            "created_date": "2026-04-17",
            "enacted_date": "2025-07-04",
            "history": {"created_date": "2025-07-04"},
        },
        source_as_of=SNAPSHOT,
        source_url=US_CODE_URL,
    )
    assert read.unreadable_fields == ("enacted_date", "history")


@pytest.mark.parametrize(
    "value",
    [
        "Effective October 1, 2008",
        "2026-04-17T10:00:00Z",
        "2026-04-31",
        "04/17/2026",
        "Created 2026-04-17",
        {"date": "2026-04-17"},
        ["2026-04-17"],
    ],
)
def test_only_an_iso_created_date_is_a_capture_date(value):
    read = metadata_start_dates(
        {"created_date": value}, source_as_of=SNAPSHOT, source_url=US_CODE_URL
    )
    assert read.unreadable_fields == ("created_date",)


def test_a_field_that_repeats_the_created_date_is_a_stated_date():
    # The exemption is for the field, not for its value.
    read = metadata_start_dates(
        {**CREATED, "publication_date": CREATED["created_date"]},
        source_as_of=SNAPSHOT,
        source_url=US_CODE_URL,
    )
    assert read.unreadable_fields == ("publication_date",)


def test_the_resolver_carries_source_url_beside_the_row_identity(tmp_path):
    from axiom_encode.corpus_resolver import (
        CorpusRowIdentity,
        iter_active_local_corpus_rows,
        resolve_local_corpus_source,
    )
    from tests.test_evals import _write_test_corpus_release

    release = _write_test_corpus_release(tmp_path, [_usc_row(US_CODE_URL, CREATED)])
    resolved = resolve_local_corpus_source(USC_UNIT, release)
    assert resolved.selected_record.source_url == US_CODE_URL
    [active] = list(iter_active_local_corpus_rows(release))
    assert active.source_url == US_CODE_URL
    assert "source_url" not in {f.name for f in dataclasses.fields(CorpusRowIdentity)}


# The JSON bytes of the source attestation of this fixture row, computed with
# the resolver before `source_url` was read. The new field is never bound.
ATTESTATION_SHA256 = "128272e87c2083d6e823ae27470ead88ad7acc4e188e715b88a24ac6d0129a32"


def test_the_source_attestation_bytes_do_not_change(tmp_path):
    import hashlib
    import json

    from axiom_encode.corpus_resolver import resolve_local_corpus_source
    from tests.test_evals import _write_test_corpus_release

    release = _write_test_corpus_release(tmp_path, [_usc_row(US_CODE_URL, CREATED)])
    attestation = resolve_local_corpus_source(USC_UNIT, release).to_attestation()
    raw = json.dumps(attestation, sort_keys=True, separators=(",", ":"))
    assert "source_url" not in raw
    assert hashlib.sha256(raw.encode()).hexdigest() == ATTESTATION_SHA256


@pytest.mark.parametrize(
    "entry, problem",
    [
        (dict(GOOD_ENTRY, effective_from="2024-02-30"), "effective_from"),
        (dict(GOOD_ENTRY, field="metadata.note"), ".field"),
        (dict(GOOD_ENTRY, field="versions[01].effective_from"), ".field"),
        (dict(GOOD_ENTRY, field=""), ".field"),
    ],
)
def test_manifest_shape_refuses_a_bad_date_or_field(entry, problem):
    problems = sbm.shape_problems([entry])
    assert problems and all(problem in item for item in problems)


def test_manifest_shape_refuses_a_repeated_start():
    problems = sbm.shape_problems([GOOD_ENTRY, dict(GOOD_ENTRY, basis="printed")])
    assert problems == [
        f"{sbm.FIELD}[1] repeats the start of `{GOOD_ENTRY['rule']}` "
        f"{GOOD_ENTRY['field']}"
    ]


@pytest.mark.parametrize(
    "field",
    [
        "versions[0].effective_from",
        "versions[12].from",
        "effective_from",
        "from",
        "versions[0].effective_from/from",
    ],
)
def test_manifest_shape_admits_each_start_field(field):
    assert sbm.shape_problems([dict(GOOD_ENTRY, field=field)]) == []


# --------------------------------------------------------------------------
# The writer path, switched on for the test
# --------------------------------------------------------------------------


def _write(
    monkeypatch,
    release,
    attestation,
    citation,
    payload_module,
    source,
    replaced_module=None,
):
    from axiom_encode import cli

    monkeypatch.setattr(sbm, "START_BASIS_WRITER_ENABLED", True)
    payload: dict = {}
    cli._add_promotion_start_basis(
        payload,
        citation=citation,
        rulespec_bytes=yaml.safe_dump(payload_module, sort_keys=False).encode(),
        normalized_source=source,
        source_attestation=attestation,
        local_corpus_release=release,
        replaced_module=replaced_module,
    )
    return payload


def test_writer_computes_the_basis_of_each_start(tmp_path, monkeypatch):
    release, attestation = _bound_release(tmp_path)
    payload = _write(
        monkeypatch, release, attestation, MANUAL, module("2024-12-16"), SILENT
    )
    assert payload[sbm.FIELD] == [
        {
            "rule": "allowance_applies_0",
            "field": "versions[0].effective_from",
            "effective_from": "2024-12-16",
            "basis": "metadata",
            # The row's field is ``effective_date_printed``.
            "kind": "unclear",
        }
    ]
    assert sbm.shape_problems(payload[sbm.FIELD]) == []


def test_writer_reads_a_sliced_unit_as_the_validator_does(tmp_path, monkeypatch):
    release, attestation, body, _ev = _candidate(
        tmp_path, [_row(PARENT, body=PARENT_BODY)], SLICE
    )
    payload = _write(
        monkeypatch, release, attestation, SLICE, module("2026-08-01"), body
    )
    assert [entry["basis"] for entry in payload[sbm.FIELD]] == ["snapshot"]


def test_writer_stops_a_start_without_a_basis_before_signing(tmp_path, monkeypatch):
    release, attestation = _bound_release(tmp_path)
    with pytest.raises(ValueError, match="has no start basis"):
        _write(monkeypatch, release, attestation, MANUAL, module("0001-01-01"), SILENT)


def test_writer_leaves_a_unit_with_amendment_context_alone(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from axiom_encode import cli

    release, attestation = _bound_release(tmp_path)
    monkeypatch.setattr(
        cli,
        "resolve_corpus_source_unit",
        lambda *_args, **_kwargs: SimpleNamespace(amendment_documents=(object(),)),
    )
    payload = _write(
        monkeypatch, release, attestation, MANUAL, module("0001-01-01"), SILENT
    )
    assert sbm.FIELD not in payload


def test_verifier_admits_the_signed_output_of_the_writer(
    tmp_path, monkeypatch, signed_promotion
):
    (tmp_path / "writer").mkdir()
    release, attestation = _bound_release(tmp_path / "writer")
    written = _write(
        monkeypatch, release, attestation, MANUAL, module("2024-12-16"), SILENT
    )
    repo, _model, promotion, expected = signed_promotion
    promotion[sbm.FIELD] = written[sbm.FIELD]
    verified, _root, _digest, issues = _verify(repo, promotion, expected)
    assert issues == []
    assert verified[sbm.FIELD] == written[sbm.FIELD]


# --------------------------------------------------------------------------
# Repair and replacement lanes (owner decision 2026-12-21): a reviewed repair
# carries a start byte-equal to its signed predecessor's start of the same
# rule and version; a reviewed replacement is a new encode (its one exception,
# the carried start of the replaced module, has its own section below).
# --------------------------------------------------------------------------

# The shape of 7 CFR 273.7 on main: two starts the unit's evidence does not
# support.
PREDECESSOR = """format: rulespec/v1
rules:
  - name: work_requirement_applies
    kind: derived
    dtype: Boolean
    entity: Person
    period: Month
    versions:
      - effective_from: 2025-07-04
        formula: is_able_bodied
      - effective_from: 2025-10-01
        formula: is_able_bodied and not exempt
  - name: exemption_applies
    kind: derived
    dtype: Boolean
    entity: Person
    period: Month
    versions:
      - effective_from: 2025-10-01
        formula: exempt
"""
REGULATION_UNIT = "us/regulation/7/273/7"


def _repair_issues(candidate: str, predecessor: str | None):
    ev = evidence(unit_citation_paths=(REGULATION_UNIT,))
    ev = dataclasses.replace(ev, predecessor_rulespec=predecessor)
    return [
        (issue.check, issue.found)
        for issue in date_silent_start_issues(
            yaml.safe_load(candidate),
            SILENT,
            corpus_citation_path=REGULATION_UNIT,
            evidence=ev,
            raw_content=candidate,
        )
    ]


def test_a_repair_that_keeps_its_predecessor_starts_passes():
    # The formula changes; every start is byte-equal at its rule and version.
    candidate = PREDECESSOR.replace("is_able_bodied and not exempt", "is_able_bodied")
    assert _repair_issues(candidate, PREDECESSOR) == []


def test_a_repair_that_changes_one_digit_of_a_start_is_refused():
    candidate = PREDECESSOR.replace(
        "      - effective_from: 2025-07-04", "      - effective_from: 2025-07-05"
    )
    assert _repair_issues(candidate, PREDECESSOR) == [(WITHOUT, "2025-07-05")]


def test_a_start_that_moves_to_another_rule_is_refused():
    # The 2025-07-04 start leaves the first rule and appears on the second.
    candidate = PREDECESSOR.replace(
        """      - effective_from: 2025-07-04
        formula: is_able_bodied
      - effective_from: 2025-10-01
        formula: is_able_bodied and not exempt
""",
        """      - effective_from: 2025-10-01
        formula: is_able_bodied and not exempt
""",
    ).replace(
        """      - effective_from: 2025-10-01
        formula: exempt
""",
        """      - effective_from: 2025-07-04
        formula: exempt
""",
    )
    assert _repair_issues(candidate, PREDECESSOR) == [
        (WITHOUT, "2025-07-04"),
        (WITHOUT, "2025-10-01"),
    ]


def test_a_start_that_moves_to_another_version_is_refused():
    # The same start, written the same way, at another version index.
    candidate = PREDECESSOR.replace(
        """    versions:
      - effective_from: 2025-10-01
        formula: exempt
""",
        """    versions:
      - effective_from: 2025-07-04
        formula: never
      - effective_from: 2025-10-01
        formula: exempt
""",
    )
    assert _repair_issues(candidate, PREDECESSOR) == [
        (WITHOUT, "2025-07-04"),
        (WITHOUT, "2025-10-01"),
    ]


def test_a_respelled_start_is_not_byte_equal():
    candidate = PREDECESSOR.replace(
        "      - effective_from: 2025-07-04", "      - effective_from: '2025-07-04'"
    )
    assert _repair_issues(candidate, PREDECESSOR) == [(WITHOUT, "2025-07-04")]


def test_a_repair_without_a_signed_predecessor_gets_no_exemption():
    assert _repair_issues(PREDECESSOR, None) == [
        (WITHOUT, "2025-07-04"),
        (WITHOUT, "2025-10-01"),
    ]
    # A predecessor that cannot be read carries nothing.
    assert sde.carried_start_sites(PREDECESSOR, "rules: [") == frozenset()
    assert sde.carried_start_sites(PREDECESSOR, "- not a mapping") == frozenset()


def test_carried_sites_need_one_scalar_start_key():
    repeated = PREDECESSOR.replace(
        "      - effective_from: 2025-07-04\n",
        "      - effective_from: 2025-07-04\n        from: 2025-07-04\n",
    )
    assert (0, "versions[0].effective_from") in (
        sde.carried_start_sites(PREDECESSOR, PREDECESSOR)
    )
    assert sde._start_scalar_texts(repeated)[
        (0, "work_requirement_applies", "versions[0].effective_from/from")
    ] == (
        ("2025-07-04", None, "tag:yaml.org,2002:timestamp"),
        ("2025-07-04", None, "tag:yaml.org,2002:timestamp"),
    )
    assert sde._node_value(yaml.compose("a: 1\na: 2\n"), "a") is None


_EXEMPTION_RULE = PREDECESSOR[PREDECESSOR.index("  - name: exemption_applies") :]
_WORK_RULE = PREDECESSOR[
    PREDECESSOR.index("  - name: work_requirement_applies") : PREDECESSOR.index(
        "  - name: exemption_applies"
    )
]
_UNNAMED_RULE = """  - kind: derived
    dtype: Boolean
    entity: Person
    period: Month
    versions:
      - effective_from: 2025-10-01
        formula: exempt
"""


def test_a_repeated_rule_name_carries_nothing():
    # A new rule under the name of a carried one (before it, or after it)
    # would take its exemption: with a repeated label nothing is carried, in
    # the candidate or in the predecessor.
    header = "format: rulespec/v1\nrules:\n"
    for candidate in (
        header + _EXEMPTION_RULE + _WORK_RULE + _EXEMPTION_RULE,
        PREDECESSOR + _EXEMPTION_RULE,
    ):
        assert sde._start_scalar_texts(candidate) is None
        assert sde.carried_start_sites(candidate, PREDECESSOR) == frozenset()
        assert sde.carried_start_sites(PREDECESSOR, candidate) == frozenset()
        assert _repair_issues(candidate, PREDECESSOR) == [
            (WITHOUT, "2025-07-04"),
            (WITHOUT, "2025-10-01"),
        ]
    assert sde.carried_start_sites(PREDECESSOR, PREDECESSOR + _EXEMPTION_RULE) == (
        frozenset()
    )


def test_a_rule_name_equal_to_an_index_label_carries_nothing():
    # An unnamed rule is labelled by its index: a rule named ``rules[2]``
    # would share the label of the unnamed rule at index 2.
    predecessor = PREDECESSOR + _UNNAMED_RULE
    assert (2, "versions[0].effective_from") in sde.carried_start_sites(
        predecessor, predecessor
    )
    named = _EXEMPTION_RULE.replace("name: exemption_applies", 'name: "rules[2]"')
    candidate = predecessor + named
    assert sde._start_scalar_texts(candidate) is None
    assert sde.carried_start_sites(candidate, predecessor) == frozenset()
    assert sde.carried_start_sites(predecessor, candidate) == frozenset()
    # A rule named ``rules[2]`` at another index does not take the place of
    # the unnamed rule at index 2.
    moved = "format: rulespec/v1\nrules:\n" + named + _WORK_RULE + _EXEMPTION_RULE
    assert sde.carried_start_sites(moved, predecessor) == frozenset()


def test_a_rule_that_moves_carries_nothing():
    # The same rule at another index is a changed site: its start is judged.
    moved = "format: rulespec/v1\nrules:\n" + _EXEMPTION_RULE + _WORK_RULE
    assert sde.carried_start_sites(moved, PREDECESSOR) == frozenset()
    assert _repair_issues(moved, PREDECESSOR) == [
        (WITHOUT, "2025-07-04"),
        (WITHOUT, "2025-10-01"),
    ]


def test_a_validator_without_a_replaced_module_carries_nothing():
    # The validator gets no repair predecessor and no replaced module unless
    # its caller gives one: a start of an older module is then refused like
    # any other.
    from pathlib import Path

    from axiom_encode.harness import validator_pipeline as vp

    pipeline = vp.ValidatorPipeline(
        Path("/tmp/rulespec-us/us"),
        Path("/tmp/unused"),
        enable_oracles=False,
        local_corpus_release=None,
        require_complete_source_unit=True,
        source_metadata={"source_attestation": {}},
    )
    assert pipeline.repair_predecessor_rulespec is None
    assert (
        pipeline._complete_source_start_date_evidence(
            REGULATION_UNIT
        ).predecessor_rulespec
        is None
    )
    assert _repair_issues(PREDECESSOR, None) != []
    repair = vp.ValidatorPipeline(
        Path("/tmp/rulespec-us/us"),
        Path("/tmp/unused"),
        enable_oracles=False,
        local_corpus_release=None,
        require_complete_source_unit=True,
        source_metadata={"source_attestation": {}},
        repair_predecessor_rulespec=PREDECESSOR,
    )
    assert (
        repair._complete_source_start_date_evidence(
            REGULATION_UNIT
        ).predecessor_rulespec
        == PREDECESSOR
    )
    with pytest.raises(TypeError):
        vp.ValidatorPipeline(
            Path("/tmp/rulespec-us/us"),
            Path("/tmp/unused"),
            enable_oracles=False,
            local_corpus_release=None,
            repair_predecessor_rulespec=PREDECESSOR.encode(),
        )


def test_the_replacement_lane_validates_with_no_repair_predecessor(
    tmp_path, monkeypatch
):
    # The reviewed-candidate validation of both promotion lanes (new module and
    # replacement) passes no repair predecessor. The replaced module travels
    # on the result, and only when the caller gives it.
    from pathlib import Path
    from types import SimpleNamespace

    from axiom_encode import cli

    relative = Path("us/regulation/7/273/7.yaml")
    companion = relative.with_name("7.test.yaml")
    (tmp_path / relative).parent.mkdir(parents=True)
    (tmp_path / relative).write_text(PREDECESSOR)
    (tmp_path / companion).write_text("[]\n")
    seen = []

    def validate(result, **kwargs):
        seen.append((kwargs, vars(result).get(cli._REPLACED_MODULE_ATTR)))
        return False, ["fixture stop"], {}

    monkeypatch.setattr(
        cli, "_manifest_primary_source_verifications", lambda **_: ([], "us")
    )
    monkeypatch.setattr(
        cli,
        "resolve_corpus_source_unit",
        lambda *_: SimpleNamespace(
            body=SILENT, amendment_documents=(), source_attestation={}
        ),
    )
    monkeypatch.setattr(cli, "_run_generated_encoding_overlay_validation", validate)
    replaced = sde.ReplacedModule(relative.as_posix(), PREDECESSOR)
    for baseline, given in (
        (None, None),
        (tmp_path / "base", None),
        (tmp_path / "base", replaced),
    ):
        with pytest.raises(RuntimeError, match="fixture stop"):
            cli._validate_reviewed_candidate_unit(
                repo_path=tmp_path,
                citation=REGULATION_UNIT,
                rulespec_relative=relative,
                companion_relative=companion,
                before={relative: PREDECESSOR.encode()},
                local_corpus_release=None,
                axiom_rules_path=tmp_path,
                axiom_compose_path=None,
                dependency_roots=(),
                replacement_baseline_root=baseline,
                replaced_module=given,
            )
    assert [module for _kwargs, module in seen] == [None, None, replaced]
    assert all("repair_predecessor_rulespec" not in kwargs for kwargs, _ in seen)
    assert _repair_issues(PREDECESSOR, None) == [
        (WITHOUT, "2025-07-04"),
        (WITHOUT, "2025-10-01"),
    ]


# --------------------------------------------------------------------------
# A reviewed replacement carries the replaced module's start when the source
# states no date (owner decision 2026-12-24). The signed manifest labels it.
# --------------------------------------------------------------------------

REPLACED_PATH = "us/regulations/7-cfr/273/7.yaml"


def _replacement_issues(
    candidate: str, replaced=PREDECESSOR, *, path=REPLACED_PATH, source=SILENT, **fields
):
    fields = {"unit_citation_paths": (REGULATION_UNIT,), **fields}
    ev = evidence(
        replaced_module=(
            None if replaced is None else sde.ReplacedModule(path, replaced)
        ),
        **fields,
    )
    return date_silent_start_issues(
        yaml.safe_load(candidate),
        source,
        corpus_citation_path=REGULATION_UNIT,
        evidence=ev,
        raw_content=candidate,
    )


def _refused(issues) -> list[str]:
    assert all(issue.check == WITHOUT for issue in issues)
    return sorted(issue.found for issue in issues)


BOTH = ["2025-07-04", "2025-10-01"]


def test_a_replacement_carries_the_start_of_the_same_rule():
    assert _refused(_replacement_issues(PREDECESSOR, None)) == BOTH
    assert _replacement_issues(PREDECESSOR) == []
    # New formulas and a new order of the rules change no start.
    encoded = "format: rulespec/v1\nrules:\n" + _EXEMPTION_RULE + _WORK_RULE
    encoded = encoded.replace("formula: exempt", "formula: is_exempt")
    assert _replacement_issues(encoded) == []


def test_the_carried_basis_is_named_only_where_the_source_gives_none():
    text = PREDECESSOR + _EXEMPTION_RULE.replace(
        "exemption_applies", "new_rule"
    ).replace("2025-10-01", FLOOR.isoformat())
    records = module_start_bases(
        yaml.safe_load(text),
        SILENT,
        evidence=evidence(
            replaced_module=sde.ReplacedModule(REPLACED_PATH, PREDECESSOR),
            unit_citation_paths=(REGULATION_UNIT,),
        ),
        raw_content=text,
    )
    assert [(r.effective_from, r.basis) for r in records] == [
        ("2025-07-04", "carried"),
        ("2025-10-01", "carried"),
        ("2025-10-01", "carried"),
        (FLOOR.isoformat(), "snapshot"),
    ]


@pytest.mark.parametrize(
    ("candidate", "refused"),
    [
        # Another rule name.
        (PREDECESSOR.replace("exemption_applies", "exemption_holds"), ["2025-10-01"]),
        # The date moved by one day: the other version of the rule is refused
        # too, because the old start is gone.
        (
            PREDECESSOR.replace("from: 2025-07-04", "from: 2025-07-05"),
            ["2025-07-05", "2025-10-01"],
        ),
        # The start of one rule on another rule.
        (
            PREDECESSOR.replace(
                "from: 2025-10-01\n        formula: exempt",
                "from: 2025-07-04\n        formula: exempt",
            ),
            ["2025-07-04"],
        ),
        # Two rules with one name: the name does not name one rule.
        (PREDECESSOR + _EXEMPTION_RULE, BOTH),
    ],
)
def test_a_replacement_carries_no_other_start(candidate, refused):
    assert candidate != PREDECESSOR
    assert _refused(_replacement_issues(candidate)) == refused


_FIRST_VERSION = """      - effective_from: 2025-07-04
        formula: is_able_bodied
"""
_SECOND_VERSION = """      - effective_from: 2025-10-01
        formula: is_able_bodied and not exempt
"""


def test_a_dropped_version_bars_the_carry_of_the_others():
    """One version from the first start would give today's content to the period
    of the old first version."""
    assert _FIRST_VERSION + _SECOND_VERSION in PREDECESSOR
    one = PREDECESSOR.replace(_FIRST_VERSION, "").replace("2025-10-01", "2025-07-04", 1)
    assert "2025-07-04" in _refused(_replacement_issues(one))
    # A new version after the old ones drops nothing.
    added = PREDECESSOR.replace(
        _SECOND_VERSION,
        _SECOND_VERSION
        + f"      - effective_from: {FLOOR.isoformat()}\n        formula: exempt\n",
    )
    assert _replacement_issues(added) == []


def test_the_refusal_names_the_dropped_start():
    refusal = sde.replacement_carry_refusal(
        evidence(
            replaced_module=sde.ReplacedModule(REPLACED_PATH, PREDECESSOR),
            unit_citation_paths=(REGULATION_UNIT,),
        ),
        source_text=SILENT,
        raw_content=PREDECESSOR.replace(_SECOND_VERSION, ""),
        rule_name="work_requirement_applies",
        field="versions[0].effective_from",
        start=date(2025, 7, 4),
    )
    assert "another start of `work_requirement_applies` (`2025-10-01`)" in str(refusal)


def _with_end(text, line):
    return text.replace("from: 2025-07-04\n", f"from: 2025-07-04\n        {line}\n", 1)


@pytest.mark.parametrize("key", ["effective_to", "to"])
def test_a_dropped_or_moved_end_bars_the_carry(key):
    """Without the old end, today's content covers a time after the rule ended."""
    old = _with_end(PREDECESSOR, f"{key}: 2025-08-31")
    both = ["2025-07-04", "2025-10-01"]
    assert _refused(_replacement_issues(PREDECESSOR, old)) == both
    for line in ("effective_to: 2025-09-30", "effective_to: 2025-08-01"):
        assert _refused(_replacement_issues(_with_end(PREDECESSOR, line), old)) == both
    # The same end carries, in either spelling.
    for line in ("effective_to: 2025-08-31", "to: '2025-08-31'"):
        assert _replacement_issues(_with_end(PREDECESSOR, line), old) == []
    # A new end is refused as well: when the later version ends, the open earlier
    # one applies again.
    assert _refused(_replacement_issues(old, PREDECESSOR)) == both
    ended = PREDECESSOR.replace(
        _SECOND_VERSION, _SECOND_VERSION + "        effective_to: 2025-10-01\n"
    )
    assert _refused(_replacement_issues(ended, PREDECESSOR)) == both


@pytest.mark.parametrize(
    "end",
    [
        "effective_to: 2025-08-31\n        to: 2025-08-31",
        "effective_to: August 2025",
    ],
)
def test_an_end_that_is_no_date_bars_the_carry(end):
    """Two unreadable ends can have the same text and mean different days."""
    module = _with_end(PREDECESSOR, end)
    issues = _replacement_issues(module, module)
    assert _refused(issues) == ["2025-07-04", "2025-10-01"]
    assert "whose end is no readable date" in str(issues)


@pytest.mark.parametrize(
    "start",
    [
        "effective_from: April 2015",
        "effective_from: 2015-04-01\n        from: 2015-04-01",
    ],
)
def test_an_old_start_that_is_no_date_bars_the_carry_of_the_others(start):
    old = PREDECESSOR.replace("effective_from: 2025-07-04", start, 1)
    assert old != PREDECESSOR
    assert "2025-10-01" in _refused(_replacement_issues(PREDECESSOR, old))


def test_a_replaced_module_with_a_repeated_name_carries_nothing():
    assert (
        _refused(_replacement_issues(PREDECESSOR, PREDECESSOR + _EXEMPTION_RULE))
        == BOTH
    )


def test_a_rule_without_a_name_carries_nothing():
    unnamed = PREDECESSOR + _UNNAMED_RULE
    start = yaml.safe_load(unnamed)["rules"][2]["versions"][0]["effective_from"]
    assert str(start) in _refused(_replacement_issues(unnamed, unnamed))
    # An old rule that is named like the index label is not that rule.
    named = PREDECESSOR + _EXEMPTION_RULE.replace(
        "name: exemption_applies", 'name: "rules[2]"'
    )
    assert _refused(_replacement_issues(unnamed, named))


@pytest.mark.parametrize(
    "fields",
    [
        {"source": "The allowance applies from October 1, 2024."},
        {"publisher_heading": "Effective October 1, 2024"},
        {"stated_metadata": metadata_start_dates({"effective_date": "2024-10-01"})},
        # Metadata that nobody read counts as metadata that states a date.
        {"stated_metadata": None},
        {"amendment_context": True},
    ],
)
def test_a_source_that_states_a_date_bars_the_carried_start(fields):
    fields = {"source": SILENT, **fields}
    source = fields.pop("source")
    refusal = sde.replacement_carry_refusal(
        evidence(
            replaced_module=sde.ReplacedModule(REPLACED_PATH, PREDECESSOR),
            unit_citation_paths=(REGULATION_UNIT,),
            **fields,
        ),
        source_text=source,
        raw_content=PREDECESSOR,
        rule_name="exemption_applies",
        field="versions[0].effective_from",
        start=date(2025, 10, 1),
    )
    assert "not silent on dates" in str(refusal)


def test_a_dated_proof_text_bars_the_carried_start():
    arguments = {
        "source_text": SILENT,
        "raw_content": PREDECESSOR,
        "rule_name": "exemption_applies",
        "field": "versions[0].effective_from",
        "start": date(2025, 10, 1),
    }
    ev = evidence(
        replaced_module=sde.ReplacedModule(REPLACED_PATH, PREDECESSOR),
        unit_citation_paths=(REGULATION_UNIT,),
    )
    assert sde.replacement_carry_refusal(ev, **arguments) is None
    payload = yaml.safe_load(PREDECESSOR)
    [rule] = [r for r in payload["rules"] if r["name"] == "exemption_applies"]
    rule["proof"] = {
        "atoms": [
            {
                "kind": "effective_period",
                "source": {"excerpt": "effective October 1, 2024"},
            }
        ]
    }
    arguments["raw_content"] = yaml.safe_dump(payload)
    assert "proof text prints a date" in str(
        sde.replacement_carry_refusal(ev, **arguments)
    )


def test_the_carry_needs_a_replaced_module_and_the_start_in_the_new_one():
    def refusal(raw_content, replaced):
        return sde.replacement_carry_refusal(
            evidence(replaced_module=replaced, unit_citation_paths=(REGULATION_UNIT,)),
            source_text=SILENT,
            raw_content=raw_content,
            rule_name="exemption_applies",
            field="versions[0].effective_from",
            start=date(2025, 10, 1),
        )

    replaced = sde.ReplacedModule(REPLACED_PATH, PREDECESSOR)
    assert refusal(PREDECESSOR, replaced) is None
    assert "no replaced module" in refusal(PREDECESSOR, None)
    moved = PREDECESSOR.replace("2025-10-01", "2025-10-02")
    assert "does not write this start" in refusal(moved, replaced)


def test_the_scaffold_is_never_carried():
    scaffold = PREDECESSOR.replace("2025-07-04", "'0001-01-01'")
    issues = _replacement_issues(scaffold, scaffold)
    assert _refused(issues) == ["0001-01-01"]
    assert "scaffold is no date" in str(issues[0])


def test_a_known_doubtful_start_is_never_carried():
    # 42 USC 1397ff(e) landed with 2024-01-01, which nothing supports.
    listed = "us/statutes/42/1397ff/e.yaml"
    assert listed in sde.doubtful_start_modules()
    assert REPLACED_PATH not in sde.doubtful_start_modules()
    issues = _replacement_issues(PREDECESSOR, path=listed)
    assert _refused(issues) == BOTH
    assert all("list of doubtful starts" in str(issue) for issue in issues)


def test_the_list_of_doubtful_starts_is_sound():
    payload = json.loads(
        (Path(sde.__file__).parents[1] / "data" / "doubtful_starts.json").read_text()
    )
    assert set(payload) == {"schema", "modules"}
    assert list(payload["modules"]) == sorted(payload["modules"])
    for path, starts in payload["modules"].items():
        assert re.fullmatch(r"us(-[a-z]{2})?/[a-z0-9/._-]+\.yaml", path)
        assert starts and all(date.fromisoformat(item) for item in starts)


def test_an_unreadable_list_of_doubtful_starts_raises(monkeypatch):
    sde.doubtful_start_modules.cache_clear()
    monkeypatch.setattr(sde.json, "loads", lambda _text: {"schema": "other"})
    try:
        with pytest.raises(ValueError, match="doubtful starts"):
            sde.doubtful_start_modules()
    finally:
        sde.doubtful_start_modules.cache_clear()


def test_the_pipeline_takes_a_replaced_module_or_a_repair_predecessor():
    from axiom_encode.harness import validator_pipeline as vp

    def pipeline(**kwargs):
        return vp.ValidatorPipeline(
            Path("rulespec-us/us"),
            Path("unused"),
            enable_oracles=False,
            local_corpus_release=None,
            source_metadata={"source_attestation": {}},
            **kwargs,
        )

    replaced = sde.ReplacedModule(REPLACED_PATH, PREDECESSOR)
    given = pipeline(replaced_module=replaced)
    assert (
        given._complete_source_start_date_evidence(REGULATION_UNIT).replaced_module
        == replaced
    )
    assert (
        pipeline()._complete_source_start_date_evidence(REGULATION_UNIT).replaced_module
        is None
    )
    with pytest.raises(TypeError):
        pipeline(replaced_module=PREDECESSOR)
    with pytest.raises(ValueError):
        pipeline(replaced_module=replaced, repair_predecessor_rulespec=PREDECESSOR)


def test_no_label_no_carried_start(monkeypatch):
    # While the signed manifest cannot label the start, the replacement lane
    # gives validation no replaced module.
    from axiom_encode import cli

    primary, raw = Path(REPLACED_PATH), PREDECESSOR.encode()
    assert cli._replaced_module_for_starts(primary, raw) is None
    monkeypatch.setattr(sbm, "START_BASIS_WRITER_ENABLED", True)
    assert cli._replaced_module_for_starts(primary, raw) == sde.ReplacedModule(
        REPLACED_PATH, PREDECESSOR
    )


def test_only_a_replacement_manifest_may_name_a_carried_start():
    entry = dict(GOOD_ENTRY, basis="carried")
    assert sbm.shape_problems([entry], replacement=True) == []
    assert sbm.shape_problems([entry])
    assert sbm.shape_problems([dict(entry, basis="scaffold")], replacement=True)
    for start in ([], {}, None, 20081001):  # Reported, not raised.
        malformed = dict(entry, effective_from=start)
        assert sbm.shape_problems([malformed], replacement=True)


@pytest.mark.parametrize("receipt_on", [True, False])
def test_the_reader_admits_a_carried_start_only_beside_a_receipt(
    tmp_path, monkeypatch, receipt_on
):
    from axiom_encode import cli
    from axiom_encode import reviewed_replacement_receipt as receipt
    from tests.test_reviewed_replacement_receipt import Replacement

    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", True)
    payload = Replacement(tmp_path, "v1-manual").payload()
    payload[sbm.FIELD] = [dict(GOOD_ENTRY, basis="carried")]
    monkeypatch.setattr(receipt, "REVIEWED_REPLACEMENT_RECEIPT_ENABLED", receipt_on)

    def issues():
        return cli._applied_manifest_exact_schema_issues(payload, manifest_label="m")

    def basis_is_refused():
        return any("start_basis[0].basis" in str(issue) for issue in issues())

    assert (issues() == []) is receipt_on
    assert basis_is_refused() is not receipt_on
    for start in ("0001-01-01", "1974-01-01", "1990-01-01", "2024-01-01"):
        payload[sbm.FIELD] = [dict(GOOD_ENTRY, basis="carried", effective_from=start)]
        assert issues()
        assert any("never `carried`" in str(issue) for issue in issues()) is receipt_on
        payload[sbm.FIELD] = [dict(GOOD_ENTRY, basis="printed", effective_from=start)]
        assert not any("start_basis" in str(issue) for issue in issues())
    payload[sbm.FIELD] = [dict(GOOD_ENTRY, basis="carried")]
    del payload[receipt.BINDING_FIELD]
    assert basis_is_refused()


def test_the_log_line_reads_a_rule_name_with_outer_spaces():
    old = PREDECESSOR.replace("name: exemption_applies", 'name: " exemption_applies"')
    entry = dict(GOOD_ENTRY, basis="carried", rule="exemption_applies")
    entry["field"] = "versions[0].effective_from"
    for new, changed in ((PREDECESSOR, False), (old.replace("exempt\n", "x\n"), True)):
        [line] = sbm.carried_start_lines(
            [entry], rulespec_content=new, replaced_content=old
        )
        assert ("formula of the rule changed" in line) is changed


def test_verifier_refuses_a_carried_start_on_a_new_module(signed_promotion):
    repo, _model, promotion, expected = signed_promotion
    promotion[sbm.FIELD] = [dict(GOOD_ENTRY, basis="carried")]
    verified, _root, _digest, issues = _verify(repo, promotion, expected)
    assert verified is None
    assert any("start_basis[0].basis" in str(issue) for issue in issues)


def test_the_writer_signs_and_logs_a_carried_start(tmp_path, monkeypatch):
    import io

    release, attestation, body, _ev = _candidate(
        tmp_path, [_row(REGULATION_UNIT)], REGULATION_UNIT
    )
    unit = (release, attestation, REGULATION_UNIT, yaml.safe_load(PREDECESSOR), body)
    log = io.StringIO()
    monkeypatch.setattr("sys.stderr", log)
    entries = _write(
        monkeypatch, *unit, sde.ReplacedModule(REPLACED_PATH, PREDECESSOR)
    )[sbm.FIELD]
    assert [entry["basis"] for entry in entries] == ["carried"] * 3
    assert log.getvalue().count("carried start: ") == 3
    assert "formula of the rule changed" not in log.getvalue()
    # The log names the start whose formula is not the replaced module's.
    log = io.StringIO()
    monkeypatch.setattr("sys.stderr", log)
    old = PREDECESSOR.replace("formula: exempt", "formula: is_exempt")
    _write(monkeypatch, *unit, sde.ReplacedModule(REPLACED_PATH, old))
    [changed] = [line for line in log.getvalue().splitlines() if "changed" in line]
    assert "`exemption_applies` versions[0].effective_from = 2025-10-01" in changed
    assert sbm.shape_problems(entries, replacement=True) == []
    # The writer of a new module gets no replaced module.
    with pytest.raises(ValueError, match="has no start basis"):
        _write(monkeypatch, *unit)


# --------------------------------------------------------------------------
# Automatic repairs copy the source start (no scaffold fallback)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        ({"versions": [{"effective_from": "2025-10-01"}]}, "2025-10-01"),
        ({"versions": [{"from": "2025-10-01"}]}, "2025-10-01"),
        ({"versions": [{"from": date(2025, 10, 1)}]}, "2025-10-01"),
        ({"versions": [{"formula": "x"}, {"from": "2025-10-01"}]}, "2025-10-01"),
        # A rule with no versions is its own implicit version.
        ({"effective_from": date(2025, 10, 1), "formula": "x"}, "2025-10-01"),
        ({"from": "2025-10-01", "formula": "x"}, "2025-10-01"),
        ({"versions": [], "from": "2025-10-01"}, "2025-10-01"),
        # Explicit versions replace the rule-level fields.
        ({"versions": [{"formula": "x"}], "from": "2025-10-01"}, "0001-01-01"),
        # Both keys, or neither: no start to copy.
        (
            {"versions": [{"effective_from": "2025-10-01", "from": "2025-10-01"}]},
            "0001-01-01",
        ),
        ({"formula": "x"}, "0001-01-01"),
    ],
)
def test_a_helper_rule_starts_where_its_source_rule_starts(rule, expected):
    from axiom_encode import cli

    assert cli._first_effective_from(rule) == expected


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ({"effective_from": "2025-10-01", "formula": "x * 6"}, "2025-10-01"),
        ({"from": "2025-10-01", "formula": "x * 6"}, "2025-10-01"),
        ({"from": date(2025, 10, 1), "formula": "x * 6"}, "2025-10-01"),
        ({"formula": "x * 6"}, "0001-01-01"),
    ],
)
def test_an_extracted_parameter_starts_where_its_source_version_starts(
    version, expected
):
    from axiom_encode import cli

    rule = cli._embedded_scalar_parameter_rule(
        {"name": "amount", "source": "s"},
        name="max_size",
        literal="6",
        dtype="Count",
        unit=None,
        source_version=version,
        source_atom={"kind": "value"},
    )
    assert rule["versions"] == [{"effective_from": expected, "formula": "6"}]


# --------------------------------------------------------------------------
# Review round 4: date readers
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "Effective the 15th day of March, 2026.",
        "Amended effective 15th of March, 2026.",
        "Effective 15 of March 2026.",
        "Effective the 15th day of March 2026.",
    ],
)
def test_a_day_first_date_with_of_prints_that_day_not_the_month(text):
    assert not sde.text_prints_date(text, date(2026, 3, 1))
    assert sde.text_prints_date(text, date(2026, 3, 15))
    assert not sde.excerpt_prints_date(text, date(2026, 3, 1))
    assert sde.excerpt_prints_date(text, date(2026, 3, 15))
    # The unit text, end to end: no printed basis for the first of the month.
    ev = evidence()
    assert found(module("2026-03-01"), ev, text=text) == [(WITHOUT, "2026-03-01")]
    assert found(module("2026-03-15"), ev, text=text) == []
    # Cut from the front of an outside excerpt, the day-first form is dropped.
    assert not sde.excerpt_prints_date(
        "15th day of March, 2026 amendment.", date(2026, 3, 15)
    )


@pytest.mark.parametrize(
    ("text", "value"),
    [
        # A number in front of "of", and the day or a number after the month.
        ("Presidential Policy Directive 21 of February 12, 2013", date(2012, 2, 21)),
        ("Presidential Policy Directive 21 of February 12, 2013", date(1912, 2, 21)),
        ("Sec. 16 of Oct. 29 Sp. Sess.", date(2029, 10, 16)),
        ("Sec. 16 of Oct. 29 Sp. Sess.", date(1929, 10, 16)),
        # With "of" a two-digit year is not read at all.
        ("Paid on the 15th of April, 57.", date(1957, 4, 15)),
        ("Paid on the 15th day of April 57.", date(1957, 4, 15)),
        ("Paid on the 15 day of Apr. 57.", date(1957, 4, 15)),
        # A longer number is no year.
        ("Paid on the 15th of April, 19571.", date(1957, 4, 15)),
    ],
)
def test_a_day_first_date_with_of_needs_a_four_digit_year(text, value):
    assert not sde.text_prints_date(text, value)
    assert not sde.excerpt_prints_date(text, value)
    assert found(module(value.isoformat()), evidence(), text=text) == [
        (WITHOUT, value.isoformat())
    ]


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Paid on the 15th of April, 1957.", date(1957, 4, 15)),
        ("Paid on the 15 of April 1957.", date(1957, 4, 15)),
        ("Paid on the 15th day of April, 1957.", date(1957, 4, 15)),
        ("Paid on the 1st day of Aug. 1952.", date(1952, 8, 1)),
        # The month-first date in the same text is still read.
        ("under Policy Directive 21 of February 12, 2013", date(2013, 2, 12)),
        # Without "of" the two-digit year is read, as before.
        ("Rev. 18 Nov 25 MTL 22/25", date(2025, 11, 18)),
    ],
)
def test_a_day_first_date_prints_its_day(text, value):
    assert sde.text_prints_date(text, value)
    assert sde.excerpt_prints_date(text, value)
    assert found(module(value.isoformat()), evidence(), text=text) == []


@pytest.mark.parametrize(
    ("text", "value", "printed"),
    [
        # The verb "may" is no month.
        ("Benefits may 2026 be reduced.", date(2026, 5, 1), False),
        ("The State agency may, 2026 notwithstanding, act.", date(2026, 5, 1), False),
        ("Each member may 1, 2026 apply.", date(2026, 5, 1), False),
        ("Any 2 may 1 2026 be excluded.", date(2026, 5, 1), False),
        # In a heading in capitals, "MAY" is the verb too.
        ("THE HOUSEHOLD MAY 1, 2026 REPORT A CHANGE", date(2026, 5, 1), False),
        # The month May, capitalized.
        ("Effective May 2026.", date(2026, 5, 1), True),
        ("Effective May 1, 2026.", date(2026, 5, 1), True),
        ("Effective 1 May 2026.", date(2026, 5, 1), True),
        # Other months: capitalized or all capitals; lower case is no month.
        ("EFFECTIVE MARCH 1, 2026", date(2026, 3, 1), True),
        ("Effective Mar. 1, 2026.", date(2026, 3, 1), True),
        ("effective march 1, 2026", date(2026, 3, 1), False),
    ],
)
def test_month_names_are_read_with_their_capital(text, value, printed):
    assert sde.text_prints_date(text, value) is printed
    assert sde.excerpt_prints_date(text, value) is printed


@pytest.mark.parametrize(
    "text",
    [
        "Rev. 10-24 Standards for the household.",
        "Effective 1/26 the standard is $200.",
        "Effective Jan '26 the standard is $200.",
        "Jan '26 standards apply.",
        "Effective SFY26 the standard is $200.",
        "SFY26 standards apply.",
        "Effective 01-Jan-2026 the standard is $200.",
        "Standards in force from 01-Jan-2026.",
        "10/24 VOLUME V, PART VI, PAGE 1\\nThe household pays the expense.",
        "The household pays the expense.\\n10/24",
        "Effective 1.1.2026 the standard is $200.",
        "Standards in force from 1.1.2026.",
        "Effective 2026.01.01 the standard is $200.",
        "Standards in force from 2026.01.01.",
        # Without a temporal label: only the date form itself is read.
        "The 1.1.2026 standards apply.",
        "The 15.03.2026 standards apply.",
        "The 01-Jan-2026 standards apply.",
        "The 01-Jan-26 standards apply.",
        "The household pays the expense. 10/24",
    ],
)
def test_the_unit_text_reads_the_metadata_date_forms(text):
    text = text.replace("\\n", "\n")
    assert sde.text_prints_any_date(text)
    assert sde.metadata_text_prints_date(text)
    ev = evidence()
    assert "the unit text prints a date" in ev.snapshot_barriers(text)
    assert found(module("2026-08-01"), ev, text=text) == [
        (SNAPSHOT_CHECK, "2026-08-01")
    ]


@pytest.mark.parametrize(
    "text",
    [
        # A fraction, a section number and an outline number are no dates.
        "The household counts 1/12 of the annual income.",
        "See section 2410.10.00 and 1.1.2 of the manual.",
        "Follow WAG 03-16-02 for the work requirement.",
    ],
)
def test_numbers_in_metadata_stay_no_dates(text):
    assert not sde.metadata_text_prints_date(text)


@pytest.mark.parametrize(
    "text",
    [
        "Amended the fifteenth day of March, 2026.",
        "Effective the fifteenth (15th) day of March, 2026.",
        "Effective the last day of March, 2026.",
        "The limit applies from the end of March 2026.",
        "Effective mid-March 2026.",
        "Effective the 15th day of the month of March, 2026.",
        "Effective on the 15th day in March 2026.",
        "Effective the 15th, March 2026.",
        "Effective 15-March 2026.",
        "Effective 15. March 2026.",
        "Effective the fifteenth (March 2026).",
        "Effective the fifteenth (03/2026).",
        "Effective the 15th day (03/2026).",
        "The limit expired (03/2026).",
        "The limit applies through (03/2026).",
        "The change of the limit (March 2026)",
        "Effective the 15 (March 2026)",
        "Effective at the end of 03/2026.",
        "Within 10 days from March 2026 the household applies.",
        "One year from March 2026 the household applies.",
        "The limit applies from March 2026.",
        # A word in front of the dating word can turn its meaning.
        "The limit is no longer effective March 2026.",
        "The limit is not effective March 2026.",
        "The limit no longer\neffective March 2026 was $50.",
        "The non-effective March 2026 limit.",
        "The limit was last revised March 2026.",
        "The limit ends as of March 2026.",
        # The window that the reader looks back does not open a clause.
        "The limit no longer" + " " * 80 + "effective March 2026.",
        # A word that names no start opens its clause and still dates nothing.
        "From March 2026 the limit is $50.",
        "Since March 2026 the limit is $50.",
        "On or after March 2026 the limit is $50.",
        "Through March 2026 the limit is $50.",
        "Until March 2026 the limit is $50.",
        # A plain parenthesis is no dating text.
        "The limit is repealed (03/2026).",
        "The report is due (03/2026).",
        "The limit was withdrawn (03/2026).",
        "The household reports no later than (03/2026).",
        "The household reports by (03/2026).",
        "The household reports to (03/2026).",
        "The household reports before (03/2026).",
        "Under Pub. L. No. 99-576, (03/2026) the limit is $50.",
        "Page 258 (03/2026)",
        "Acting on reported changes (03/2026)",
        # A date label dates only the month that stands directly after it.
        "Issue Date: the end of March 2026",
        "Issue Date: mid-March 2026",
        "Revision Date 15-March 2026",
        "Effective Date: the fifteenth day of March, 2026",
        "Effective Date: 15/03/2026",
        # Forms without a reading in the published corpus.
        "Eff. March 2026.",
        "Revision March 2026.",
        "Amended March 2026.",
        "Amended effective March 2026.",
        "Effective dates March 2026.",
        "Effective (March 2026)",
        "Effective on March 2026.",
        "Beginning month of March 2026.",
        # "As of" and "for the month of" date a fact or a month, not a start.
        "As of March 2026, the limit is $50.",
        "The limit is $50 as of March 2026.",
        "For the month of March 2026, the limit is $50.",
        "The limit for the month of March 2026 is $50.",
        # "Benefit month of" must open its clause too.
        "The limit applies through the benefit month of 03/2026.",
        "The claim ends in the benefit month of 03/2026.",
        "Income is added for the benefit month of 03/2026.",
        # Another label is no start and no version date.
        "Expiration Date: March 2026",
        "Due Date: 03/2026",
        "Signature Date March 2026",
        # The end of a period, and a month that dates no start.
        "The limit applies through March 2026.",
        "The limit applies until March 2026.",
        "The household applied in March 2026.",
        "March 2026",
        # Month names are read with their capital.
        "Effective march 2026 the limit is $50.",
        "Effective may 2026 be the month",
    ],
)
def test_a_month_level_date_needs_a_text_that_dates_a_start(text):
    assert not sde.text_prints_date(text, date(2026, 3, 1))
    assert not sde.excerpt_prints_date(text, date(2026, 3, 1))
    assert found(module("2026-03-01"), evidence(), text=text) == [
        (WITHOUT, "2026-03-01")
    ]


@pytest.mark.parametrize(
    "text",
    [
        "Effective March 2026 the limit is $50.",
        "EFFECTIVE DATE: MARCH 2026",
        "Effective in March 2026 the limit is $50.",
        "Effective for the month of March 2026.",
        "Beginning with March 2026 the limit is $50.",
        "The limit is effective March 2026.",
        "The limit is $50, effective March 2026.",
        "The limit is $50.\n\nEffective March 2026",
        "Limits of the allowance\n\nEffective March 2026",
        "Page 15 Rev. 3/2026 Q.",
        "For the benefit month of 03/2026 and ongoing",
        "Benefit month of 03/2026.",
    ],
)
def test_a_month_level_date_after_a_dating_text_prints_the_first(text):
    assert sde.text_prints_date(text, date(2026, 3, 1))
    assert not sde.text_prints_date(text, date(2026, 3, 2))


# Every word that may stand directly in front of a month-level date: the good
# text, and the same word after a word that turns or changes its meaning.
_MONTH_LEVEL_CASES = {
    "effective": (
        "The limit is $50, effective March 2026.",
        "The limit is no longer effective March 2026.",
    ),
    "revised": (
        "Section 5. Revised: March 2026",
        "The limit was never revised March 2026.",
    ),
    "rev": ("Page 15 Rev. 3/2026 Q.", "The page has no rev. 3/2026 stamp."),
    "updated": (
        "Outreach flyer (updated March 2026)",
        "The limit was not updated March 2026.",
    ),
    "issued": (
        "The transmittal was issued in March 2026.",
        "The transmittal was never issued in March 2026.",
    ),
    "dated": (
        "Form 4025, dated 3/2026, is the form.",
        "The form is not dated 3/2026.",
    ),
    "beginning": (
        "Beginning in March 2026, the limit is $50.",
        "The limit is no longer beginning in March 2026.",
    ),
    "starting": (
        "Starting March 2026, the limit is $50.",
        "The limit is not starting March 2026.",
    ),
    "commencing": (
        "The limit is $50, commencing in March 2026.",
        "The limit is not commencing in March 2026.",
    ),
}


def test_every_month_level_word_has_its_cases():
    assert set(sde._MONTH_LEVEL_WORDS) == set(_MONTH_LEVEL_CASES)


@pytest.mark.parametrize("word", _MONTH_LEVEL_CASES)
def test_a_month_level_word_prints_only_where_it_opens_its_clause(word):
    good, bad = _MONTH_LEVEL_CASES[word]
    assert sde.text_prints_date(good, date(2026, 3, 1))
    assert found(module("2026-03-01"), evidence(), text=good) == []
    assert not sde.text_prints_date(bad, date(2026, 3, 1))
    assert found(module("2026-03-01"), evidence(), text=bad) == [
        (WITHOUT, "2026-03-01")
    ]


@pytest.mark.parametrize("word", _MONTH_LEVEL_CASES)
def test_a_text_with_a_month_level_word_needs_that_word(word):
    good, _ = _MONTH_LEVEL_CASES[word]
    pattern = re.compile(rf"\b{word}\b\.?:?", re.IGNORECASE)
    assert pattern.search(good)
    assert not sde.text_prints_date(pattern.sub("the", good), date(2026, 3, 1))


@pytest.mark.parametrize(
    "front", ["is", "are", "was", "were", "shall be", "become", "becomes", "became"]
)
def test_each_form_of_be_or_become_may_stand_before_the_word(front):
    text = f"The limits of the allowance {front} effective March 2026."
    assert sde.text_prints_date(text, date(2026, 3, 1))


@pytest.mark.parametrize(
    ("text", "wrong", "right"),
    [
        ("Payment 2 June 15, 2026", "2015-06-02", "2026-06-15"),
        ("VerDate Sep 11 2014 10:09 Oct 18, 2018 Jkt", "2018-10-09", "2018-10-18"),
        ("Procedure Changes 580.6 July 26, 2010 OPS", "2026-07-06", "2010-07-26"),
        ("Payment 4 January 15,2027.", "2015-01-04", None),
        ("12.12 December 31,1989 12.40", "2031-12-12", None),
        ("Payment 2 June 15 2026", "2015-06-02", "2026-06-15"),
        ("Payment 2 June 15th, 2026", "2015-06-02", "2026-06-15"),
        ("Payment 2 June 15 , 2026", "2015-06-02", None),
        ("Payment 2 June 15,\n2026", "2015-06-02", "2026-06-15"),
        ("Payment 2 June 15\n  2026", "2015-06-02", "2026-06-15"),
        ("Payment 2nd June 15, 2026", "2015-06-02", "2026-06-15"),
    ],
)
def test_two_digits_before_a_four_digit_year_are_a_day(text, wrong, right):
    wrong = date.fromisoformat(wrong)
    assert not sde.text_prints_date(text, wrong)
    assert not sde.text_prints_date(text, wrong.replace(year=wrong.year - 100))
    assert found(module(wrong.isoformat()), evidence(), text=text) == [
        (WITHOUT, wrong.isoformat())
    ]
    if right:
        assert sde.text_prints_date(text, date.fromisoformat(right))


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("Manual 18 Nov 25 MTL 22/25", "2025-11-18"),
        ("Rev. 15 Mar 26", "2026-03-15"),
        ("Rev. 15 Mar 26, page 3", "2026-03-15"),
        ("Rev. 15 Mar 26, 1500 households", "2026-03-15"),
        ("Rev. 15 Mar 26, 20261 cases", "2026-03-15"),
        ("Rev. 15 Mar 26\n\n2026 standards", "2026-03-15"),
        ("due June 15, 2026", "2026-06-15"),
        ("Rev. 15 March 2026", "2026-03-15"),
    ],
)
def test_a_two_digit_year_without_a_four_digit_year_after_it_prints(text, value):
    assert sde.text_prints_date(text, date.fromisoformat(value))


@pytest.mark.parametrize(
    ("text", "value"),
    [
        # The first two digits of a four-digit year are no year.
        ("Rev. 15 March 2026", "2020-03-15"),
        ("Rev. 15 Mar 265 cases", "2026-03-15"),
        # Nor are the first four digits of a longer number.
        ("Rev. 15 March 20261 cases", "2026-03-15"),
    ],
)
def test_the_first_digits_of_a_longer_number_are_no_year(text, value):
    assert not sde.text_prints_date(text, date.fromisoformat(value))


@pytest.mark.parametrize("front", ["been", "being", "last", "has"])
def test_only_a_form_of_be_or_become_may_stand_before_the_word(front):
    text = f"The limit {front} revised March 2026."
    assert not sde.text_prints_date(text, date(2026, 3, 1))


@pytest.mark.parametrize(
    "label",
    [
        "ISSUE DATE",
        "Issue Date",
        "Issue date:",
        "EFFECTIVE DATE",
        "Effective Date:",
        "effective date:",
        "Revision Date",
        "REVISION DATE:",
        # Whatever stands in front of the label.
        "COMBINED MANUAL\n\nISSUE DATE",
        "Section 5 Last Revision Date:",
        "Section 5 Last Effective Date:",
    ],
)
@pytest.mark.parametrize(
    "month", ["03/2026", "3/2026", "March 2026", "Mar. 2026", "MARCH, 2026"]
)
def test_a_month_after_an_explicit_date_label_prints_the_first(label, month):
    text = f"{label} {month}\n\nThe household receives the allowance."
    assert sde.text_prints_date(text, date(2026, 3, 1))
    assert not sde.text_prints_date(text, date(2026, 3, 2))
    assert not sde.text_prints_date(text, date(2026, 2, 1))
    assert found(module("2026-03-01"), evidence(), text=text) == []


def test_a_month_after_a_date_label_is_read_in_any_case():
    # "MAY" directly after a date label is the month, not the verb.
    assert sde.text_prints_date("ISSUE DATE MAY 2026", date(2026, 5, 1))
    assert not sde.text_prints_date("THE HOUSEHOLD MAY 2026", date(2026, 5, 1))


@pytest.mark.parametrize(
    "excerpt",
    [
        "day of March, 2026, by notice.",
        "of March, 2026, by notice.",
        "the month of March, 2026, by notice.",
        "for the month of March, 2026, by notice.",
        "for the month of 03/2026, by notice.",
        "for the benefit month of 03/2026, by notice.",
        "(March, 2026), by notice.",
        "from March, 2026 the household applies.",
        "(03/2026), by notice.",
        "(1 March 2026), by notice.",
        "1 day of March, 2026, by notice.",
    ],
)
def test_an_excerpt_cut_between_the_day_and_the_month_prints_nothing(excerpt):
    assert not sde.excerpt_prints_date(excerpt, date(2026, 3, 1))
    payload = module("2026-03-01", excerpt=excerpt)
    assert found(payload, evidence(), text="The household receives it.") == [
        (WITHOUT, "2026-03-01")
    ]


def test_an_excerpt_that_starts_with_a_month_of_may_prints_nothing():
    excerpt = "for the benefit month of May, 2026 the household applies."
    assert sde.text_prints_date(excerpt, date(2026, 5, 1))
    assert not sde.excerpt_prints_date(excerpt, date(2026, 5, 1))


# The day after the printed end of a period is a derived date. It has no basis,
# also when the rule's version before it starts at the period's first date: the
# code cannot show that the period is this provision's (review round 5, B1).


def _versions_module(*starts: str) -> dict:
    return {
        "format": "rulespec/v1",
        "rules": [
            {
                "name": "exemption_applies",
                "kind": "derived",
                "dtype": "Boolean",
                "entity": "Household",
                "period": "Month",
                "versions": [
                    {"effective_from": start, "formula": "true"} for start in starts
                ],
            }
        ],
    }


@pytest.mark.parametrize(
    ("text", "starts", "derived"),
    [
        (
            "The State was exempt from the requirement 1/01/2009 through 12/31/2018.",
            ("2009-01-01", "2019-01-01"),
            "2019-01-01",
        ),
        (
            "The TANF pilot ran 1/1/2025 through 12/31/2025. SNAP households "
            "receive the allowance.",
            ("2025-01-01", "2026-01-01"),
            "2026-01-01",
        ),
        (
            "For example, a household certified 1/1/2025 through 12/31/2025 must "
            "recertify.",
            ("2025-01-01", "2026-01-01"),
            "2026-01-01",
        ),
        (
            "Certification period: 1/1/2025 through 12/31/2025. The deduction is $50.",
            ("2025-01-01", "2026-01-01"),
            "2026-01-01",
        ),
        (
            "The limit was not suspended January 1, 2025 through December 31, 2025.",
            ("2025-01-01", "2026-01-01"),
            "2026-01-01",
        ),
        (
            "Revised January 1, 2025\n\nThrough December 31, 2025, workers may use "
            "the old form.",
            ("2025-01-01", "2026-01-01"),
            "2026-01-01",
        ),
        # "until January 1, 2026" ends the day before it: one day late.
        (
            "The allowance is $50 from January 1, 2025 until January 1, 2026.",
            ("2025-01-01", "2026-01-02"),
            "2026-01-02",
        ),
        # Three fixed periods, then an invented version after the last one.
        (
            "The three-year periods are: November 1, 2025 through October 31, 2028 "
            "November 1, 2028 through October 31, 2031 November 1, 2031 through "
            "October 31, 2034",
            ("2025-11-01", "2028-11-01", "2031-11-01", "2034-11-01"),
            "2034-11-01",
        ),
    ],
    ids=[
        "own-period",
        "other-program",
        "example",
        "certification-period",
        "negated",
        "two-paragraphs",
        "exclusive-until",
        "after-three-periods",
    ],
)
def test_the_day_after_a_printed_period_has_no_basis(text, starts, derived):
    assert found(_versions_module(*starts), evidence(), text=text) == [
        (WITHOUT, derived)
    ]


@pytest.mark.parametrize(
    ("fragment", "source", "fragment_date"),
    [
        ("1/15/2026 amendment", "Amended 11/15/2026 amendment notice.", "2026-01-15"),
        ("Amended 2026-11-1", "Amended 2026-11-15 by notice.", "2026-11-01"),
        ("th March 2026", "Amended the 15th March 2026 by notice.", "2026-03-01"),
    ],
)
def test_a_fragment_cut_inside_a_token_gives_no_printed_basis(
    fragment, source, fragment_date
):
    # Read alone, a day-level fragment prints a date that the source does not (a
    # month-level fragment needs a text in front that dates a start).
    assert sde.excerpt_prints_date(
        fragment, date.fromisoformat(fragment_date)
    ) is not fragment.startswith("th March")
    assert not text_prints_date_in(source, fragment_date)
    payload = module(fragment_date, excerpt=fragment)
    # Proof validation refuses the atom: its excerpt is not a bounded span of
    # the cited source (no cut inside a word or a number).
    from axiom_encode.harness.proof_validator import find_rulespec_proof_issues

    issues = find_rulespec_proof_issues(
        yaml.safe_dump(payload, sort_keys=False), source_texts={MANUAL: source}
    )
    assert any("Proof source evidence not found" in issue for issue in issues)
    # The start-basis rule gives it nothing either: the fragment lies inside
    # the unit text, which is read for printed dates as a whole.
    assert found(payload, evidence(), text=source) == [(WITHOUT, fragment_date)]


def text_prints_date_in(text: str, value: str) -> bool:
    return sde.text_prints_date(text, date.fromisoformat(value))


# --------------------------------------------------------------------------
# The year of an Act's name or a public law is a stated year (review round 6)
# --------------------------------------------------------------------------


def _bars_the_snapshot(text: str) -> None:
    assert sde.text_prints_any_date(text)
    # The bare-year reader sees it without the help of the metadata reader.
    assert sde._legacy_text_prints_any_date(text)
    ev = evidence()
    assert "the unit text prints a date" in ev.snapshot_barriers(text)
    assert found(module("2026-08-01"), ev, text=text) == [
        (SNAPSHOT_CHECK, "2026-08-01")
    ]


def test_7_usc_2016_f_3_an_act_that_sets_the_date_bars_the_snapshot():
    # The shape of 7 USC 2016(f)(3): the enactment of the Act is the date.
    _bars_the_snapshot(
        "(3) Prohibition\nEffective on the date of enactment of the Food, "
        "Conservation, and Energy Act of 2008, no State may issue a coupon."
    )


@pytest.mark.parametrize(
    "text",
    [
        # Also where the year only names a law, outside the accepted forms.
        "Benefits under Public Law 93-647 (1974) are excluded.",
        "Benefits under Pub. L. 93-647 (1974) are excluded.",
        # The Act dates the provision.
        "This section takes effect under Subch. B of the Food and Nutrition Act of "
        "2008.",
        "This section takes effect under subch. B of the Food and Nutrition Act of "
        "2008.",
        "This rule entered into force with the Food and Nutrition Act of 2008.",
        "By the Food and Nutrition Act of 2008, the limit is now 130 percent.",
        "The limit applies for the first time under the Agricultural Act of 2014.",
        "The amendments made by section 201(a) of the Tax Reform Act of 1986 apply.",
        "From Public Law 110-246 (2008), the limit is 130 percent.",
        "From the Agricultural Act of 2014, the limit is 130 percent.",
        "Effective date. The amendments made by the Food and Nutrition Act of 2008 "
        "apply.",
        "Effective date.\u2014The amendments made by the Food and Nutrition Act of "
        "2008 apply.",
        "Effective Date\n\nThe Food and Nutrition Act of 2008",
        "It applies upon enactment! The Food and Nutrition Act of 2008 sets it.",
        "It applies upon enactment? The Food and Nutrition Act of 2008 sets it.",
        # No Act name.
        "Following Act of 1996, the limit is $50.",
        "October Act of 2008 sets the limit.",
        "As amended by an act of 2008, the exclusion applies.",
        # Another year, or a range, beside the Act's name.
        "The Budget Act of 2024\u20132025 amounts apply.",
        "The Budget Act of 2024 (October 1) sets the limit.",
        "The Budget Act of 2024, 1 October, sets the limit.",
        "The Railroad Retirement Act of 1974 was amended in 2008 to add the exclusion.",
        "The limits in sections 1802 and 2015 apply.",
    ],
)
def test_an_act_or_public_law_year_bars_the_snapshot(text):
    _bars_the_snapshot(text)


@pytest.mark.parametrize(
    "text",
    [
        # Something is paid, run or required under the Act.
        "Benefits under section 3 of the Railroad Retirement Act of 1974 are excluded.",
        "Assistance under the Food and Nutrition Act of 2008 is excluded.",
        "(ii) A program under section 236 of the Trade Act of 1974 (19 U.S.C. 2296);",
        "Training allowances under Workforce Investment Act of 1998 are income.",
        "Payments under Title I (VISTA, University Year for Action, etc.) of the "
        "Domestic Volunteer Service Act of 1973 are excluded.",
        "The person is exempt from work requirements under section 6(d)(2) of the "
        "Food and Nutrition Act of 2008.",
        # The Act defines or describes something.
        "A course (as defined in section 3 of the Carl D. Perkins Career and "
        "Technical Education Act of 2006) counts.",
        "A worker described in section 246(a)(3)(B) of the Trade Act of 1974 counts.",
        "Payments under the Agricultural Act of 2014 are excluded.",
        # Something accords with a section of the Act.
        "The agency must act in accordance with section 6(i) of the Food and "
        "Nutrition Act of 2008.",
    ],
)
def test_a_year_that_only_names_an_act_is_no_stated_date(text):
    assert sde._legacy_text_prints_any_date(text)
    ev = evidence()
    assert ev.snapshot_barriers(text) == ()
    assert found(module("2026-08-01"), ev, text=text) == []


# A page of a manual where the Act only identifies a thing.
_IDENTIFIES = (
    "Tenants of housing built under Section 202 of the Housing Act of 1959 can apply."
)


@pytest.mark.parametrize(
    "text",
    [
        _IDENTIFIES,
        "1. Residents of subsidized housing for the elderly, built under either "
        "Section 202 of the Housing Act of 1959 or Section 236 of the National "
        "Housing Act.",
        "The training wages mandated by the Fair Labor Standards Act of 1989 shall be "
        "substituted for the minimum wage.",
        "Temporary leave from a paid position of employment pursuant to the provisions "
        "of the Family Medical Leave Act of 1993.",
        "The student is in one of these: a) A program under the W I A of 1998. b) A "
        "program under Section 236 of the Trade Act of 1974.",
        "A program under the WIA of 1998 counts.",
        "Do not count payments made under the Claims Resolution Act of 2010.",
    ],
)
def test_an_act_that_identifies_a_thing_in_a_manual_dates_nothing(text):
    ev = evidence()
    assert sde.text_prints_any_date(text)
    assert ev.snapshot_barriers(text) == ()
    assert found(module("2026-08-01"), ev, text=text) == []


@pytest.mark.parametrize(
    ("case", "policy"),
    [
        # The event of a case beside the same words about the policy.
        ("He quit 30 days prior to the date of application.", "It paid prior to 2."),
        ("The case closes until reapplication.", "This holds until revoked."),
        (
            "Apply for SSI prior to their release from a home.",
            "This applies upon release.",
        ),
        (
            "He was served at the time of the quit or cut.",
            "It was set at the time of the Act.",
        ),
        (
            "Upon determination that a household quit, act.",
            "It counted prior to the determination.",
        ),
        ("Show proof before an exemption may be granted.", "Before 2 it was $20."),
        ("Call them prior to adding the member back.", "Prior to it none counted."),
        (
            "Return it prior to the effective date of the adverse action.",
            "Return it prior to the effective date of the adverse action policy.",
        ),
        (
            "He cures it prior to the effective date of the disqualification, so pay.",
            "The effective date of the disqualification rule is the first.",
        ),
        (
            "The disqualification action is effective the month following the expiration of the notice.",
            "The disqualification action is effective now.",
        ),
        ("Count ten days from the date the form was handed over.", "From the date on."),
        (
            "Count from the date the county department mailed the form.",
            "The limit holds from the date the county department mailed the policy.",
        ),
        (
            "Changes Not Required To Be Reported Those persons may wait.",
            "Changes to the exclusion",
        ),
        (
            "He lost it due to any change in circumstances.",
            "This rule reflects a change in circumstances in the program.",
        ),
        ("Register when the change is reported.", "The change is in the limit."),
        (
            "The household member reporting the change acts.",
            "The State is reporting the change.",
        ),
        (
            "He takes new employment at a like wage.",
            "The new employment, training and work rules apply to adults.",
        ),
        ("He loses the new job, the quit counts.", "The new job pay test applies."),
        ("Work at the new site has not actually begun.", "The new site rule holds."),
        (
            "Ask the previous or current employer.",
            "The previous employer verification policy asked for two pay stubs.",
        ),
        (
            "Leaving the previous employment shall not count.",
            "The previous employment rule counted these wages.",
        ),
        (
            "The earlier quit will not count.",
            "The earlier quit penalty lasted six months.",
        ),
        (
            "He agrees to begin employment within 30 days.",
            "The State will begin employment tests.",
        ),
        ("He has not yet begun to receive it.", "The exclusion has begun."),
        ("Termination of a self-employment enterprise counts.", "It was terminated."),
        ("The participant is being terminated.", "The program is being terminated."),
        (
            "Say that termination can be avoided.",
            "The termination of the limit is set.",
        ),
        ("The case was denied or terminated.", "The limit was terminated."),
        (
            "The student eligibility shall begin with the month in which the school term begins or the month work study is approved, whichever is later. Once begun, the student eligibility shall continue until the end of the month in which the school term ends.",
            "The exclusion applies when the school term begins.",
        ),
        ("The work study must be approved for the term.", "It must be approved."),
        (
            "He must anticipate actually working during this time.",
            "It is law during this time.",
        ),
        ("If it becomes known that the student left, act.", "It becomes law."),
        ("It lasts to the end of the leave period.", "It is the end of the program."),
        (
            "The individual becomes exempt from work registration which ends the disqualification.",
            "The Act, which ends the disqualification for drug felons, applies here.",
        ),
        (
            "Add him on a determination that the disqualification is no longer appropriate.",
            "A lifetime disqualification is no longer appropriate.",
        ),
        ("He is no longer residing there.", "It is no longer countable income."),
        (
            "The child qualifies for another exemption at that time.",
            "The exclusion counts at that time.",
        ),
        ("They apply at the same time they apply for SSI.", "It is of the same time."),
        ("Care is available, but is not currently being provided.", "Currently $20."),
        ("He lost it through no fault of his own.", "It is law through the Act."),
        ("One natural, adoptive or stepparent lives there.", "The county adopted it."),
        ("They get their meals through a meal plan.", "It is set through the Act."),
        (
            "He is in higher education through or in compliance with a plan.",
            "He is in higher education through 2.",
        ),
    ],
)
def test_a_dating_word_counts_unless_it_speaks_of_a_case(case, policy):
    ev = evidence()
    assert ev.snapshot_barriers(f"{_IDENTIFIES} {case}") == ()
    # Anywhere on the page: no sentence end or blank line shields the Act.
    _bars_the_snapshot(f"{_IDENTIFIES} {policy}")
    _bars_the_snapshot(f"{policy}\n\n{_IDENTIFIES}")
    _bars_the_snapshot(f"{case} {policy} {_IDENTIFIES}")


@pytest.mark.parametrize("years", ["2014-15", "1998/99", "2014 - 2015", "2014\u201315"])
def test_a_range_of_years_behind_an_act_in_a_manual_still_bars(years):
    text = f"Housing built under the Budget Act of {years} counts."
    assert "the unit text prints a date" in evidence().snapshot_barriers(text)


@pytest.mark.parametrize("path", ["us/statute/7/2015", "us-zz/regulation/1/2"])
def test_an_act_that_identifies_a_thing_counts_outside_a_manual(path):
    for paths in ((path,), (MANUAL, path), ()):
        ev = evidence(unit_citation_paths=paths)
        assert "the unit text prints a date" in ev.snapshot_barriers(_IDENTIFIES)


@pytest.mark.parametrize(
    "text",
    [
        # Shapes of stored manual pages where the Act is the start of the rule or
        # tells what it did.
        "With passage of the Fostering Success Act of 2008, the old criteria for "
        "redeterminations was eliminated.",
        "Prior to the passage of the Protection Act of 2004, the agency had limited "
        "authority to collect.",
        "The Work Opportunity Act of 1996 provides that payments go to the person.",
        "Under section 53103(b)(2) of the BBA of 2018 the requirement to count "
        "winnings applies only to the person who won.",
        "Under the Recovery Act of 2009, some veterans receive a payment.",
        "Section 1002 of the Recovery Act of 2009 set up the fund.",
        "The additional compensation of $25 a week enacted through the Recovery Act "
        "of 2009.",
        "Weekly additional payments authorized by the Recovery Act of 2009 are exempt.",
        # The Act is the ground of the rule.
        "Deny benefits to a fleeing felon, as required by the Work Opportunity Act of "
        "1996.",
        "The agency must verify citizenship as mandated by the Deficit Reduction Act "
        "of 2005.",
        "The limit, prescribed by the Balanced Budget Act of 1997, is $2,000.",
        "The payments required by the Work Opportunity Act of 1996 count.",
        "The benefit authorized under the Recovery Act of 2009 is exempt.",
        "The benefit paid under the Recovery Act of 2009 is exempt.",
        "The agency denies benefits pursuant to the Work Opportunity Act of 1996.",
        "Members must leave the program pursuant to the Work Opportunity Act of 1996.",
        "The limits provided under the Balanced Budget Act of 1997 apply.",
        "The rules made under the Balanced Budget Act of 1997 apply.",
        "The requirements funded under the Balanced Budget Act of 1997 apply.",
        # A noun for a rule stands between the thing and its participle.
        "The benefit limit provided under the Balanced Budget Act of 1997 is $50.",
        "The payment standard provided under the Deficit Reduction Act of 2005 is $3.",
        "Program rules made under the Work Opportunity Act of 1996 apply.",
        "Deny assistance to a felon, a bar provided under the Work Opportunity Act of "
        "1996.",
        "Pursuant to Title VI of the Civil Rights Act of 1964, the agency serves all.",
        # A verb stands between the thing and its participle.
        "The program was created and funded under the Recovery Act of 2009.",
        "The program was funded under the Recovery Act of 2009.",
        "The benefit is one that was made under the Recovery Act of 2009.",
        "Payments count. Those made under the Recovery Act of 2009 are exempt.",
        "The benefit remains funded under the Recovery Act of 2009.",
        "Benefits will go to those that funds provided under the Recovery Act of 2009 "
        "reach not, but payments that must be made under the Recovery Act of 2009 do.",
        "The payments a State must count and made under the Recovery Act of 2009 "
        "count.",
        "The payments that people like and made under the Recovery Act of 2009 count.",
        # More than ten words stand between them.
        "Benefits go to people in small homes in one town by one river on one side of "
        "one hill in town funded under the Recovery Act of 2009.",
        # The lead-in of a list, a blank line and an abbreviation shield nothing.
        "The following are now excluded as income: 1. Payments received under the "
        "Maine Indian Settlement Act of 1980. 2. Loans.",
        "NEW POLICY\n\nPayments made under the Claims Resolution Act of 2010 are "
        "excluded.",
        "Since Chap. 7 took over, wages mandated by the Fair Labor Standards Act of "
        "1989 count.",
        # What another sentence says about the Act.
        _IDENTIFIES + " The Act created this exclusion.",
        _IDENTIFIES + " This exclusion was established by the Act.",
        _IDENTIFIES + " The Act requires the State to exclude these payments.",
        _IDENTIFIES + " The Claims Resolution Act requires the State to exclude them.",
        _IDENTIFIES + " Under the Act, States exclude them.",
        _IDENTIFIES + " Under this law, these payments do not count.",
        _IDENTIFIES + " The State counted these payments prior to the application of "
        "this rule.",
        _IDENTIFIES + " The law allows States to exclude these payments.",
        _IDENTIFIES + " Because of the Act, these payments do not count.",
        _IDENTIFIES + " ARRA increased the weekly benefit by $25.",
        _IDENTIFIES + " PRWORA replaced AFDC with TANF.",
        _IDENTIFIES + " The Farm Bill raised the limit to $175.",
        _IDENTIFIES + " The exclusion has applied ever since.",
        # Another Act or another date on the page, a recent Act, a range.
        _IDENTIFIES + " The Trade Act of 1974 sets the limit.",
        _IDENTIFIES + " The 2025 limit is $50.",
        _IDENTIFIES + " (October 1)",
        _IDENTIFIES + " (10-98)",
        _IDENTIFIES + " (Rev. 10/98)",
        "Tenants of housing built under Section 202 of the Housing Act of 2021 apply.",
        "A program under the WIA of 2014 counts.",
        "Housing built under the Budget Act of 2014\u20132015 counts.",
        # Letters that name no listed program.
        "Benefits provided under the COLA of 2009 are $674.",
        "Payments received under the VA of 1998 count.",
        "Housing built under the Act of 1959 counts.",
        "Housing built. Under the Housing Act of 1959 tenants can apply.",
        "Housing built\n\nunder the Housing Act of 1959 counts.",
    ],
)
def test_an_act_that_can_date_a_manual_page_still_bars(text):
    _bars_the_snapshot(text)


@pytest.mark.parametrize(
    "word",
    """
    created|establishes|introduced|implemented|implementation|instituted|approved
    authorized by law|launched|expanded|extended|eliminated|abolished|rescinded
    superseded|modified|updated|switched|formerly|former|originally|historically
    recent|recently|currently|today|ever|initially|that time|that date|same year
    restored|lowered|discontinued|revoked|deleted|lifted|rose|renamed|reauthorized
    promulgated|used to be|used to count|following year|in the past|at first|old policy
    was authorized to|made permanent|went up|took hold|came into|arose|dropped|stopped
    cut to|converted|finalized|announced|published|Federal Register|policy was
    this month|which day|such date|Congress|legislation|legislature
    effective|enacted|passage|since|before|previously|until|begins|commenced|started
    ended|no longer|expired|in force|operative|retroactively|amended|repealed|revised
    replaced|changed|raised|increased|new|now
    """.strip()
    .replace("\n", "|")
    .split("|"),
)
def test_each_word_that_can_date_counts_anywhere_on_a_manual_page(word):
    _bars_the_snapshot(f"{_IDENTIFIES}\n\nCounted ({word.strip()}) by the county.")


@pytest.mark.parametrize(
    "noun",
    """
    limit|limits|limitation|rule|rules|bar|ban|option|standard|requirement|requirements
    exclusion|exclusions|exemption|policy|policies|provision|provisions|restriction
    disregard|rate|amount|test|cap|level|period|ceiling|criteria|formula|deduction
    maximum|minimum|eligibility
    """.strip()
    .replace("\n", "|")
    .split("|"),
)
def test_a_noun_for_a_rule_behind_a_thing_keeps_the_act_year(noun):
    _bars_the_snapshot(
        f"The benefit {noun.strip()} provided under the Budget Act of 1997 applies."
    )


def test_a_carried_start_still_sees_the_act_year():
    assert sde.without_identifying_act_years(_IDENTIFIES) != _IDENTIFIES
    assert [_IDENTIFIES[a:b] for a, b in sde.carry_date_spans(_IDENTIFIES)] == ["1959"]


def test_the_manual_act_reader_is_fast_on_a_long_page():
    for piece in (
        "housing built under Section 202 of the National and Community ",
        "housing for the elderly and others ",
        "W I A of ",
        "wages mandated by the Fair Labor Standards Act of ",
        "prior to the effective date of the ",
    ):
        text = piece * (200_000 // len(piece))
        started = time.perf_counter()
        sde.without_identifying_act_years(text + _IDENTIFIES)
        assert time.perf_counter() - started < 5


_NAMES_AN_ACT = "Benefits under the Food and Nutrition Act of 2008 are excluded."


@pytest.mark.parametrize(
    "text",
    [
        # The text has a date of its own.
        "Amended October 1, 2025. " + _NAMES_AN_ACT,
        "(10/01/2025) " + _NAMES_AN_ACT,
        _NAMES_AN_ACT + " The 2025 limit is $50.",
        _NAMES_AN_ACT + " (October 1)",
        # A word anywhere in the unit can make the Act date the text.
        _NAMES_AN_ACT + "\n\nThis paragraph takes effect with that Act.",
        "Effective Date\n\n" + _NAMES_AN_ACT,
        "Upon enactment, payments under the Agricultural Act of 2014 are excluded.",
        "These rules first apply to payments under the Agricultural Act of 2014.",
        "The section was reenacted in accordance with section 5 of the Agricultural "
        "Act of 2014.",
        "Since payments under the Agricultural Act of 2014 the limit is $50.",
        "This applies for the first time to payments under the Agricultural Act of "
        "2014.",
        "The limit, as amended in accordance with section 5 of the Agricultural Act "
        "of 2014, is $50.",
        "The limit begins in accordance with section 5 of the Agricultural Act of 2014.",
        "The limit is now set in accordance with section 5 of the Agricultural Act of "
        "2014.",
        # A second Act stands outside the forms.
        _NAMES_AN_ACT + " The Agricultural Act of 2014 sets the limit.",
        # The name does not run over a sentence end or a line without one.
        "The person receives benefits under SNAP. The Agricultural Act of 2014 sets "
        "the limit.",
        "The person receives benefits under SNAP. Agricultural Act of 2014 rules set "
        "the limit.",
        "Assistance under TANF\nThe Personal Responsibility and Work Opportunity "
        "Reconciliation Act of 1996 created this program.",
        "Do not count payments under SSI. Under Title I of the Trade Act of 1974 a "
        "limit applies.",
        # A recent Act can be the start of the rule.
        "Persons aged 55 to 64 must meet the work requirements under the One Big "
        "Beautiful Bill Act of 2025.",
        "The age limit is 54 in accordance with section 311 of the Fiscal "
        "Responsibility Act of 2023.",
        "Benefits under the Families First Act of 2020 are excluded.",
        # No name, no locator where the form needs one, or a range of years.
        "Benefits under the Act of 2008 are excluded.",
        "Benefits under an act of 2008 are excluded.",
        "The limit accords with, and is in accordance with the Agricultural Act of "
        "2014.",
        "A course as defined in the Higher Education Act of 1965 counts.",
        "Benefits under the Budget Act of 2014\u20132015 are excluded.",
        "Subprograms under the\u00a0\u00a0Act of 2008 are excluded.",
        "Benefits under the\n\nFood and Nutrition Act of 2008 are excluded.",
        # Another relation to the Act.
        "Benefits set by the Food and Nutrition Act of 2008 are excluded.",
        "The exclusion under the Food and Nutrition Act of 2008 applies.",
    ],
)
def test_an_act_name_beside_anything_that_can_date_still_bars(text):
    _bars_the_snapshot(text)


@pytest.mark.parametrize(
    "word",
    """
    effect|effects|effective|effectively|eff|enact|enacted|enactment|re-enacted|passage
    enacting|enacts|reenacted|passed|passes|passing|became|become|becomes|becoming|adopt|adopted|adopts|adoption|adopting
    signed|signing|signature|since|after|afterward|afterwards|thereafter|hereafter|before|prior
    previous|previously|earlier|later|until|till|through|thru|upon|as of|time of|wake of
    first time|first apply|first applies|first applied|first applicable|begin|begins|beginning|began|begun|commence
    commences|commenced|commencing|commencement|start|starts|started|starting|end|ends
    ended|ending|cease|ceases|ceased|no longer|expire|expires|expired|expiration|expiring|sunset
    sunsets|sunsetting|terminate|terminates|terminated|termination|date|dates|dated|in force
    operative|retroactive|retroactively|amend|amends|amended|amending|amendment
    amendments|repeal|repealed|repeals|revise|revised|revises|revision|revisions|replace|replaced
    replaces|replacing|replacement|change|changed|changes|changing|raise|raised|raises|raising|increase|increased
    increases|increasing|decrease|decreased|added|new|now|fiscal year|fiscal years|calendar year|calendar years
    tax year|tax years|taxable year|taxable years|plan year|plan years|program year
    program years
    """.strip()
    .replace("\n", "|")
    .split("|"),
)
def test_each_word_that_can_date_keeps_the_act_year(word):
    _bars_the_snapshot(f"({word.strip().upper()}) {_NAMES_AN_ACT}")


@pytest.mark.parametrize(
    "note",
    [
        "Amended by the Food and Nutrition Act of 2008.",
        "Effective upon enactment of the Agricultural Act of 2014.",
        "Public Law 110-246 (2008)",
        "Section 2015(d) of this title.",
        # A form that only the metadata reader knows.
        "Revised 10.05.2020.",
    ],
)
def test_a_date_or_citation_year_in_a_metadata_note_dates_the_text(note):
    metadata = {"effective_date_note": note, "manual_revision_date": "2025-03-01"}
    stated = metadata_start_dates(metadata, source_as_of=date(2026, 7, 17))
    assert stated.unreadable_fields == ("effective_date_note",)
    # The note overrides the revision date, so that is no basis either.
    ev = evidence(stated_metadata=stated)
    assert found(module("2025-03-01"), ev) == [(WITHOUT, "2025-03-01")]
    assert [check for check, _ in found(module("2026-08-01"), ev)] == [SNAPSHOT_CHECK]


@pytest.mark.parametrize(
    "text",
    [
        "The adjustment (October 1) applies.",
        "The adjustment (Oct. 1) applies.",
        "The adjustment (May 1) applies.",
        "The adjustment (OCTOBER 1) applies.",
        "The adjustment (October 1st) applies.",
        "The adjustment on 1 October applies.",
        "The adjustment on 1 May applies.",
        "The adjustment on the 1st of October applies.",
        "The adjustment on the 15th day of March applies.",
        "The adjustment on 31 Dec. applies.",
    ],
)
def test_a_day_of_a_month_without_a_year_bars_the_snapshot(text):
    assert "the unit text prints a date" in evidence().snapshot_barriers(text)
    assert found(module("2026-08-01"), evidence(), text=text) == [
        (SNAPSHOT_CHECK, "2026-08-01")
    ]
    # The earlier reader of `validate` stays as it was.
    assert not sde._legacy_text_prints_any_date(text)
    # In a metadata note it dates the text too.
    stated = metadata_start_dates({"effective_date_note": text}, source_as_of=SNAPSHOT)
    assert stated.unreadable_fields == ("effective_date_note",)


@pytest.mark.parametrize(
    "text",
    [
        "A household may 1 time ask for a review.",
        "The household (may 1 member) applies.",
        "FORM MAY 1 is used.",
        "The limit is $1 May apply.",
        "The Marchand 1 form is used.",
        "The list 2.1 May be used.",
        "The 40 October forms are used.",
    ],
)
def test_text_that_is_no_day_of_a_month_does_not_bar(text):
    assert not sde.text_prints_any_date(text)


# --------------------------------------------------------------------------
# A section number that looks like a year (approved in this form only)
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text",
    [
        "A household disqualified under section 2015(d) is excluded.",
        "A household disqualified under section\n2015(d)(1) of this title is excluded.",
        "Section 2020(e)(6) does not apply.",
        "Section 2020(aa) does not apply.",
        "The allotment under section 2017 of this title is excluded.",
        "Aid under section 2024 of the Social Security Act is excluded.",
        "Aid under section 2024 of the Food, Conservation, and Energy Act is excluded.",
        # A whole closed list of sections (7 USC 2014(a) prints the first one).
        "Except for sections 2015, 2025(e)(1), and section 2012(m)(4) of this title.",
        "The limits in sections 2014 and 2015 of this title apply.",
        "It implements sections 1902(a)(10)(E)(ii) and 1905(s) of the Act.",
        "It implements sections 408(a)(11)(B) and 1931(c)(1) of the Act.",
        "It implements sections 1137 and 1902(a) of the Act.",
        "It implements sections 1137, 1902(a)(4), 1902(ee), and 1903(r) of the Act.",
        "Under section 1886(c)(5)(F) or section 1923 of the Act, aid is excluded.",
        "Under sections 1915 and 1916 of the Social Security Act, aid is excluded.",
        # A U.S. Code citation.
        "A person is disabled, as defined by 7 USC 2012(j).",
        "See the program (7 U.S.C. 2011 et seq.) and its rules.",
        "See 7 U.S.C. \u00a7 2020(e)(9) and its rules.",
        "The definition of food in 7 USCA 2012(k)(1) applies.",
    ],
)
def test_a_section_number_is_no_stated_year(text):
    assert not sde.text_prints_any_date(text)
    assert found(module("2026-08-01"), evidence(), text=text) == []


@pytest.mark.parametrize(
    "text",
    [
        "The limit applies in 2015, the first year.",
        "The limit applies in fiscal year 2015.",
        "The limit applies in fiscal year 2015(d).",
        "The limit applies in 2015(d).",
        "The limit of 2015 (as amended) applies.",
        "The limit of October 2015 applies.",
        "Under this section October 2015(d) aid is excluded.",
        "Under section 2015 October aid is excluded.",
        "The limit is in section 2015",
        "The limit is in section 2015.",
        "The limit is in section 2015, as amended.",
        "The limit in section 2015 (as amended) applies.",
        "The limit in section 2024 (COLA) applies.",
        "The limit in section 2024(COLA) applies.",
        "The limit in section 2026 (beginning in January) applies.",
        "The limit in section 2015 (d) applies.",
        "The limit in section 2015 of the plan applies.",
        "The limit in section 2015 of the Act applies.",
        "The limit in section 2015 of that title applies.",
        "The limit in section 2015 of title 7 applies.",
        "The limit in this section 2015(d) applies.",
        "The limit in THIS section 2015(d) applies.",
        "The limit in that section 2015(d) applies.",
        "The limit in such section 2015(d) applies.",
        "The limit in each section 2015(d) applies.",
        "THE LIMIT IN SECTION 2015(d) APPLIES.",
        "Under this section\n\n2015(d) The limit applies.",
        "As stated in the section\n\n2015 of this title",
        "As stated in section 2015\n\nof this title",
        # A list that no title or Act closes, or with a year beside its numbers.
        "The limits in sections 2015 and 2016 apply.",
        "The limits in sections 2015 and 2016 of the Act apply.",
        "Under section 5, 2026 and section 6 of this title aid is excluded.",
        "Under sections 5 and 6, 2026, and section 7 of this title aid is excluded.",
        "Rates under sections 7(a) and 9(b), 2026, and section 8(b) of this title apply.",
        "Rates in sections 1601 and 1602, 2024, and section 1603 of this title apply.",
        "Rates in sections 5(a), 2026 and 2027 of the Act apply.",
        "Rates in sections 1a and 2b, 2026, and 3c of this title apply.",
        "Under sections 5 and 6 of the Act of 2008 aid is excluded.",
        "Under sections 2014 and 2015 of this title, effective 2026, aid is excluded.",
        "Under this section 2015 and 2016 of this title aid is excluded.",
        "Under these sections 2025 and 2026 of this title aid is excluded.",
        "Under those  sections 2025 and 2026 of this title aid is excluded.",
        "Under that section 2024 and 2025 of this title aid is excluded.",
        "Under this" + " " * 60 + "section 2024 and 2025(a) of this title.",
        "See the Internal Revenue Code (26 U.S.C. 1986).",
        "See Title 7 U.S.C. 2018.",
        "Since 1996, sections 5 and 6 of this title apply.",
        "Under sections 2015(FY) and 2016(FY) of this title aid is excluded.",
        "See 7 U.S.C. 2015, 2020 edition.",
        "See 7 U.S.C. 2014 in 2026.",
        "See 7 U.S.C. 2014(d) (2018).",
        "See 7 U.S.C. 2014(FY) and its rules.",
        # Another number that looks like a year is not proven to be none.
        "The 2026 standard is $209.",
        "Effective 2026 the limit is $209.",
        "See Pub. L. 2026, c. 5.",
        "Send Form 2024 to the office.",
        "Under the Food and Nutrition Act of 2008 aid is excluded.",
        "The limit in subsection 2015(d) applies.",
        "The limit in paragraph 2015(d) applies.",
        "Aid under section 2015(d) paid in 2008 is excluded.",
        # Only a letter, or the same letter twice, is a subsection label.
        "Income section 2026(1) maximum allotments",
        "Manual Section 2024(10) issue",
        "Section 2024(100) issue",
        "Section 2024(FY) issue",
        "Section 2024(D) issue",
        "Section 2024(Oc) issue",
        "Section 2024(rev) issue",
        "Section 2024(ab) issue",
        "Section 2024(aaa) issue",
    ],
)
def test_a_year_that_is_no_tight_section_number_bars_the_snapshot(text):
    _bars_the_snapshot(text)
    # The bare-year reader sees it after the section numbers are blanked.
    assert sde._legacy_text_prints_any_date(sde._without_name_and_section_years(text))


@pytest.mark.parametrize("day", ["by March 3", "(October 1)"])
def test_another_date_beside_a_section_list_bars_the_snapshot(day):
    _bars_the_snapshot(f"Under sections 2015(a) and 2016(b) of this title {day} aid.")


def test_a_section_number_in_a_metadata_note_dates_the_text():
    # Every year of a note counts: the note says where the text's date is from.
    stated = metadata_start_dates(
        {"effective_date_note": "See section 2015(d) of this title."},
        source_as_of=SNAPSHOT,
    )
    assert stated.unreadable_fields == ("effective_date_note",)


# --------------------------------------------------------------------------
# Capture notes and the row's own section number state no date of the text
# --------------------------------------------------------------------------


@pytest.mark.parametrize("field", ["discovered_via", "access_note"])
@pytest.mark.parametrize(
    "note",
    [
        "program-bundle-gaps-2026-10-06 wave 6 health; bundle address fetched from "
        "the official publisher",
        "wave6 program-bundle gaps 2026-10-06 (group federal)",
        "gap list 2026-10-06 (wave 6, group benefits, row 201)",
        "manual-review:queue; needs-closure-2026-09-11 X-1",
        "manual-review:agent-queue batch 3; index confirmed by agent 2026-09-10",
        "manual-review:medicaid-agent-queue batch 8 (2026-09-15 wave-5 closure)",
        "manual-review 2026-09-24",
        "forms list (read 2026-09-14)",
        "source-staleness triage 2026-12-09",
        "browser client; see docs/ingest-runs/2026-09-14-tax-statutes.md",
    ],
)
def test_a_capture_note_keeps_the_snapshot(tmp_path, field, note):
    # Without the rule the note alone bars.
    assert sde._states_another_date(note, SNAPSHOT)
    rows = [_row(MANUAL, metadata={field: note})]
    _release, _att, body, ev = _candidate(tmp_path, rows, MANUAL)
    assert ev.stated_metadata == MetadataStartDates()
    assert found(module("2026-08-01"), ev, text=body) == []


@pytest.mark.parametrize(
    "metadata",
    [
        # Another date or year in the note.
        {"discovered_via": "manual-review 2026-09-24; FY 2027 allotments"},
        {"discovered_via": "gap list 2026-10-06; rates of October 2025"},
        {"discovered_via": "gap list 2026-10-06; memo of 10/1/2025"},
        {"discovered_via": "gap list 2026-10-06; 2025 allotment table"},
        {"discovered_via": "gap list 2026-10-06; TY2026 table"},
        {"discovered_via": "gap list 2026-10-06; FY26 table"},
        {"discovered_via": "gap list 2026-10-06; the 2025-26 school year"},
        {"access_note": "see docs/ingest-runs/2026-09-14-standards-fy2026.md"},
        {"discovered_via": "gap list 2026-13-45"},
        {"discovered_via": "a letter dated November 13, 2026"},
        # An ISO date without a lead of the ingest.
        {"discovered_via": "2025-10-01"},
        {"discovered_via": "gap list 2026-10-06; standards effective 2025-10-01"},
        {"discovered_via": "gap list 2026-10-06; current through 2025-10-01"},
        {"discovered_via": "gap list 2026-10-06; the table as of 2025-10-01"},
        {"discovered_via": "publisher file snap-standards-2025-10-01.pdf"},
        {"access_note": "publisher index; revised 2025-10-01"},
        # Only a top-level string under these two names is a capture note.
        {"source": {"discovered_via": "gap list 2026-10-06"}},
        {"discovered_via": ["gap list 2026-10-06"]},
        {"found_via": "gap list 2026-10-06"},
        {"source_history": ["Amended 2017, No. 4, eff. Jan. 1, 2018."]},
        {"source_history": "L. 2024, ch. 1, June 27, 2024"},
        {"download_url": "https://example.test/FNS-340-Deductions_12.1.2025-1.pdf"},
        {"title": "Chapter 101 (October 2017 file)"},
        # A capture note does not hide the date of another field.
        {"discovered_via": "gap list 2026-10-06", "note": "Revised 2025-09-01"},
        # The title prints a year that no other reader sees.
        {"discovered_via": "gap list 2026-10-06", "title": "Comparison chart (2025)"},
    ],
)
def test_a_note_that_can_date_the_document_still_bars(tmp_path, metadata):
    rows = [_row(MANUAL, metadata=metadata)]
    _release, _att, body, ev = _candidate(tmp_path, rows, MANUAL)
    assert len(ev.stated_metadata.unreadable_fields) == 1
    assert found(module("2026-08-01"), ev, text=body) == [
        (SNAPSHOT_CHECK, "2026-08-01")
    ]


@pytest.mark.parametrize(
    ("path", "heading", "url"),
    [
        (MANUAL, "2024 Premium Chart", None),
        (MANUAL, None, "https://example.test/uploads/2024/chart.pdf"),
        ("us-ia/guidance/hhs/income-guidelines/2026/page-2", None, None),
    ],
)
def test_a_capture_note_bars_beside_a_year_that_names_the_document(
    tmp_path, path, heading, url
):
    row = _row(
        path, heading=heading, metadata={"discovered_via": "gap list 2026-10-06"}
    )
    if url is not None:
        row["source_url"] = url
    _release, _att, _body, ev = _candidate(tmp_path, [row], path)
    assert ev.stated_metadata.unreadable_fields == ("discovered_via",)


def test_the_snapshot_date_in_a_path_is_no_year_of_the_document():
    note = {"discovered_via": "gap list 2026-10-06"}
    for url, fields in (
        (f"https://example.test/{SNAPSHOT.isoformat()}/chart.pdf", ()),
        ("https://example.test/2026-07-16/chart.pdf", ("discovered_via",)),
    ):
        read = metadata_start_dates(
            note, source_as_of=SNAPSHOT, source_url=url, citation_path=MANUAL
        )
        assert read.unreadable_fields == fields


def test_a_capture_note_of_an_unknown_row_still_bars():
    # A caller that has only the metadata cannot see the row's heading or URL.
    note = {"discovered_via": "gap list 2026-10-06"}
    read = metadata_start_dates(note, source_as_of=SNAPSHOT)
    assert read.unreadable_fields == ("discovered_via",)


def test_a_capture_note_is_read_beside_the_heading_of_its_own_row(tmp_path):
    parent = _row(MANUAL, heading="Premium chart")
    child = _row(
        f"{MANUAL}/a",
        heading="2024 Premium Chart",
        metadata={"discovered_via": "gap list 2026-10-06"},
    )
    parent["body"] = None
    _release, _att, _body, ev = _candidate(tmp_path, [parent, child], MANUAL)
    assert ev.stated_metadata.unreadable_fields == ("discovered_via",)


@pytest.mark.parametrize(
    ("path", "field", "value"),
    [
        ("us-sc/statute/12-6-1110", "section", "12-6-1110"),
        ("us-mt/statute/15-1-1001", "display_number", "15-1-1001"),
        ("us-co/statute/39/39-22-1001", "section", "39-22-1001"),
        ("us-az/regulation/aac/article-49/R6-5-4901", "section_label", "R6-5-4901"),
    ],
)
def test_the_section_number_of_the_row_is_no_date(path, field, value):
    # The value alone reads as a date.
    bare = metadata_start_dates({field: value}, source_as_of=SNAPSHOT)
    assert bare.unreadable_fields == (field,)
    read = metadata_start_dates(
        {field: value}, source_as_of=SNAPSHOT, citation_path=path
    )
    assert read == MetadataStartDates()


@pytest.mark.parametrize(
    ("path", "value"),
    [
        # Another number than the row's own, or only a part of the path.
        ("us-sc/statute/12-6-1110", "12-6-1120"),
        ("us-sc/statute/12-6-1110/a", "12-6-1110"),
        ("us-sc/statute/A12-6-1110", "12-6-1110"),
        # A last number that can be a year.
        ("us-sc/statute/12-6-2010", "12-6-2010"),
        ("us-sc/regulation/10-01-2025", "10-01-2025"),
        # A date in the path.
        ("us-sc/statute/2025-10-01", "2025-10-01"),
        (
            "us-md/statute/schedule-effective-2026-01-01",
            "schedule-effective-2026-01-01",
        ),
        # Another document class.
        ("us-md/guidance/dhs/12-6-1110", "12-6-1110"),
        ("us-md/manual/statute/12-6-1110", "12-6-1110"),
        ("statute/12-6-1110", "12-6-1110"),
        (None, "12-6-1110"),
    ],
)
def test_a_value_that_is_not_the_rows_section_number_still_bars(path, value):
    read = metadata_start_dates(
        {"section": value}, source_as_of=SNAPSHOT, citation_path=path
    )
    assert read.unreadable_fields == ("section",)


def test_the_candidate_reads_the_section_number_against_its_own_row(tmp_path):
    path = "us-sc/statute/12-6-1110"
    rows = [_row(path, metadata={"section": "12-6-1110"})]
    _release, _att, body, ev = _candidate(tmp_path, rows, path)
    assert ev.stated_metadata == MetadataStartDates()
    other = [_row(path, metadata={"section": "12-6-1120"})]
    _release, _att, body, ev = _candidate(tmp_path / "other", other, path)
    assert ev.stated_metadata.unreadable_fields == ("section",)
