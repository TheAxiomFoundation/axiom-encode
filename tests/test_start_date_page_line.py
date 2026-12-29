"""The start basis ``page_line``: the last line of an Arizona manual page.

The last block of such a page can print ``last revised <date> effective
<date>``. A rule of another block of that page may start on the effective date
when a proof atom quotes the line under the last block's path. Every page,
text and date here is synthetic; the pages go through a real test release and
the evidence is what the validator builds.
"""

from __future__ import annotations

import copy
import dataclasses
import json
from datetime import date

import pytest
import yaml

from axiom_encode import start_basis_manifest as sbm
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness import surrounding_context as sc
from axiom_encode.harness.eval_prompt_surface import render_start_basis_guidance
from axiom_encode.harness.proof_validator import validate_rulespec_proofs
from axiom_encode.harness.start_date_evidence import (
    CHECK_SNAPSHOT_START_WITH_STATED_DATE,
    CHECK_START_WITHOUT_BASIS,
    ReplacedModule,
    date_silent_start_issues,
    module_start_bases,
)
from tests.test_start_date_basis import (
    SILENT,
    _candidate,
    _row,
    _sliced_workspace,
    _validator_evidence,
    _write,
)

PAGE = "us-az/manual/des/faa5/sample-page"
UNIT = f"{PAGE}/block-2"
LAST = f"{PAGE}/block-3"
LINE = "last revised 04/13/2026 effective 03/01/2026"
SEMICOLON = "last revised 04/13/2026; effective 03/01/2026"
REVISED = "last revised 04/13/2026"
START = "2026-03-01"
WITHOUT = CHECK_START_WITHOUT_BASIS.id
SNAPSHOT = CHECK_SNAPSHOT_START_WITH_STATED_DATE.id


def page(
    *footer: str,
    path: str = PAGE,
    unit: str = SILENT,
    first: str = "This page is about the allowance.",
    metadata: dict | None = None,
    **fields,
) -> list[dict]:
    """A page of three blocks; ``footer`` is the end of the last block."""

    bodies = (first, unit, "\n".join(("The agency keeps the record.", "", *footer)))
    return [
        {
            **_row(
                f"{path}/block-{number}",
                body=body,
                metadata={"block_count": len(bodies), **(metadata or {})},
            ),
            **fields,
        }
        for number, body in enumerate(bodies, start=1)
    ]


def atom(excerpt: str = LINE, cite: str | None = LAST, kind="effective_period") -> dict:
    source = {"excerpt": excerpt}
    if cite is not None:
        source["corpus_citation_path"] = cite
    return {"path": "versions[0].effective_from", "kind": kind, "source": source}


def rules(start: str = START, *atoms: dict) -> dict:
    rule = {
        "name": "allowance_applies",
        "kind": "derived",
        "dtype": "Boolean",
        "entity": "Household",
        "period": "Month",
        "versions": [{"effective_from": start, "formula": "pays_expense"}],
        "metadata": {"proof": {"atoms": list(atoms)}},
    }
    return {"format": "rulespec/v1", "rules": [rule]}


def outcome(evidence, payload: dict, text: str = SILENT, unit: str = UNIT):
    """The basis of the one start, and the validator's check for it."""

    raw = yaml.safe_dump(payload, sort_keys=False)
    [record] = module_start_bases(payload, text, evidence=evidence, raw_content=raw)
    issues = date_silent_start_issues(
        payload,
        text,
        corpus_citation_path=unit,
        evidence=evidence,
        imported_symbol_contents=(),
        raw_content=raw,
    )
    return record.basis, [issue.check for issue in issues]


def checked(tmp_path, rows, payload, unit: str = UNIT):
    _release, _attestation, body, evidence = _candidate(tmp_path, rows, unit)
    return outcome(evidence, payload, body, unit)


NO_BASIS = (None, [WITHOUT])
ACCEPTED = ("page_line", [])


# --------------------------------------------------------------------------
# Known good
# --------------------------------------------------------------------------


@pytest.mark.parametrize("line", [LINE, SEMICOLON])
@pytest.mark.parametrize("chapter", ["faa5", "faa3"])
def test_the_effective_date_of_the_last_line_is_a_start(tmp_path, line, chapter):
    path = PAGE.replace("faa5", chapter)
    payload = rules(START, atom(line, f"{path}/block-3"))
    assert checked(tmp_path, page(line, path=path), payload, f"{path}/block-2") == (
        ACCEPTED
    )


def test_the_effective_date_may_be_the_snapshot_day(tmp_path):
    line = "last revised 04/13/2026 effective 07/17/2026"
    assert checked(tmp_path, page(line), rules("2026-07-17", atom(line))) == ACCEPTED


def test_the_quote_is_compared_as_proof_validation_compares_it(tmp_path):
    # A line wrap is no difference; the reader is `collapse_evidence_whitespace`.
    wrapped = LINE.replace(" effective", "\neffective")
    assert checked(tmp_path, page(LINE), rules(START, atom(wrapped))) == ACCEPTED


# --------------------------------------------------------------------------
# Known bad: the page
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "footer",
    [
        # Two different effective dates, in one line or in two.
        (LINE, "last revised 04/13/2026 effective 04/01/2026"),
        ("last revised 04/13/2026 effective 04/01/2026", LINE),
        (f"{LINE} effective 04/01/2026",),
        # Two lines with the same date.
        (LINE, LINE),
        # "effective" in another form.
        ("last revised 04/13/2026 Effective 03/01/2026",),
        ("last revised 04/13/2026 eff. 03/01/2026",),
        ("last revised 04/13/2026 effective date 03/01/2026",),
        ("last revised 04/13/2026, effective 03/01/2026",),
        ("last revised 04/13/2026 effective March 1, 2026",),
        ("last revised 04/13/2026 effective 3/1/2026",),
        ("last revised 04/13/2026 effective 03/01/2026.",),
        ("last revised 04/13/2026", "effective 03/01/2026"),
        ("effective 03/01/2026", "last revised 04/13/2026"),
        ("effective 03/01/2026 last revised 04/13/2026",),
        ("Policy effective 03/01/2026", "last revised 04/13/2026"),
        ("effective 03/01/2026", "The agency files it.", "last revised 04/13/2026"),
        ("last revised 04/13/2026 eff. March 1",),
        ("revised 04/13/2026 effective 03/01/2026",),
        ("last updated 04/13/2026 effective 03/01/2026",),
        ("Rev. 04/13/2026 eff. 03/01/2026",),
        ("Revision date 04/13/2026 effective 03/01/2026",),
        ("last revised by the Assistance office 04/13/2026 effective 03/01/2026",),
        ("last revised 04/13/2026 (03/01/2026 effective)",),
        ("last revised, effective 03/01/2026",),
        ("last\u200brevised 04/13/2026 effective 03/01/2026",),
        # A second effective date above the exact line.
        ("effective 04/01/2026", LINE),
        ("Last Revised 04/13/2026", LINE),
        ("Last Revised 04/13/2026 effective 03/01/2026",),
        # Text after the line, or in front of it.
        (LINE, "The agency reviews this page each year."),
        (f"Page {LINE}",),
        # A date that does not exist.
        ("last revised 13/13/2026 effective 03/01/2026",),
        # A date in the future of the captured text (source_as_of 2026-07-17).
        ("last revised 04/13/2026 effective 07/18/2026",),
    ],
)
def test_a_page_with_another_form_gives_no_start_and_no_snapshot(tmp_path, footer):
    rows = page(*footer)
    _release, _attestation, body, evidence = _candidate(tmp_path, rows, UNIT)
    assert evidence.page_line.start is None
    assert evidence.page_line.refusal
    quoted = [atom(text) for text in footer]
    for start in (START, "2026-07-18", "2026-04-01"):
        assert outcome(evidence, rules(start, *quoted), body) == NO_BASIS
    for snapshot in ("2026-07-17", "2026-08-01"):
        assert outcome(evidence, rules(snapshot, *quoted), body) == (None, [SNAPSHOT])


def test_a_page_with_only_a_revision_date_stays_as_it_is(tmp_path):
    rows = page(REVISED)
    assert checked(tmp_path / "a", rows, rules(START, atom(REVISED))) == NO_BASIS
    # As today: the revision date gives no start, and the snapshot is a basis.
    assert checked(tmp_path / "b", rows, rules("2026-04-13", atom(REVISED))) == NO_BASIS
    assert checked(tmp_path / "c", rows, rules("2026-08-01")) == ("snapshot", [])


@pytest.mark.parametrize(
    "footer",
    [
        ("The form was last revised to be effective.",),
        ("last revised 04/13/2026", "The change has effect."),
        ("last revised 04/13/2026", "The change is effective. The agency files it."),
        ("The change is effective.", "last revised 04/13/2026"),
        ("Notice of the effective change", "last revised 04/13/2026"),
        ("last revised 04/13/2026", "Effective under AAC R6-12-704"),
    ],
)
def test_words_without_an_effective_date_are_no_barrier(tmp_path, footer):
    assert checked(tmp_path, page(*footer), rules("2026-08-01")) == ("snapshot", [])


def test_an_effective_date_without_a_revision_date_is_no_barrier(tmp_path):
    rows = page("The page ends here.", first="Effective 05/01/2026 the page applies.")
    assert checked(tmp_path, rows, rules("2026-08-01")) == ("snapshot", [])


SECOND_STARTS = [
    "Effective 05/01/2026, the rules below apply.",
    "Effective 10/1 the household is paid.",
    "Effective 5.1.26 the household is paid.",
    "Eff. October 1 the household is paid.",
    "Beginning next October the household is paid.",
    "Payment starts in October.",
    "Effective with the COLA, the household is paid.",
    "Starting with the new federal fiscal year, the household is paid.",
    "As of FFY 27 the household is paid.",
    "On and after May 1 the household is paid.",
    "On or after 05/01/2026 the household is paid.",
    "eff. oct 1 the household is paid.",
    "Effective for each application and renewal that the office receives, 10/1.",
    "The change takes effect\non 5\u20111.",
    "Effec\u200btive 10/1 the household is paid.",
    "05/01/2026 is the effective date of these rules.",
    "New rules (05/01/2026 effective).",
    "Effective under 7 CFR 273.9, on 05/01/2026 the household is paid.",
    "Effective for U.S. citizens 05/01/2026.",
    "Effective for U.S. Citizens 05/01/2026.",
    "Effective at 8 a.m. 10/1 the household is paid.",
    "ON OR AFTER 05/01/2026 the household is paid.",
    "Effective 10-1 the household is paid.",
]


@pytest.mark.parametrize("text", SECOND_STARTS)
def test_a_second_start_on_the_page_refuses_the_line(tmp_path, text):
    # In another block, in the unit itself, and in the last block.
    pages = (
        page(LINE, first=text),
        page(LINE, unit=text),
        page(text, LINE),
    )
    for index, rows in enumerate(pages):
        _release, _attestation, body, evidence = _candidate(
            tmp_path / str(index), rows, UNIT
        )
        assert "the page also prints a start in" in evidence.page_line.refusal
        assert outcome(evidence, rules(START, atom()), body) == NO_BASIS
        assert outcome(evidence, rules("2026-08-01"), body) == (None, [SNAPSHOT])


@pytest.mark.parametrize("path", [f"{PAGE}/block-1", LAST, PAGE])
def test_a_second_start_in_a_heading_refuses_the_line(tmp_path, path):
    rows = [{**_row(PAGE, body=""), "heading": "Sample page"}, *page(LINE)]
    assert checked(tmp_path / "a", rows, rules(START, atom())) == ACCEPTED
    [row] = [row for row in rows if row["citation_path"] == path]
    row["heading"] = "Allowance (effective 10/1)"
    assert checked(tmp_path / "b", rows, rules(START, atom())) == NO_BASIS


AMOUNTS = [
    "The interview starts 10-15 minutes after the call.",
    "The period begins within 30-60 days.",
    "The period begins within 3-5 business days.",
    "The approval begins when the household has 3-5 members.",
]
SECTIONS = [
    "The rule is effective under AAC R6-12-704.",
    "The rule is effective under section 6-12-704.",
]


@pytest.mark.parametrize(
    "text",
    [
        # Dates that start nothing, and start words without a date.
        "A person paroled on or after 04/21/1980 under the act of 1980.",
        "The approval period begins with the first month of the claim.",
        "The change became effective. October taxes are due.",
        "As of the request, the household pays $612/12 a month.",
        "The rule is effective under AAC R6-12.",
        "The rule is effective under ARS 46-29.",
        "The change became effective.\n2026 wages count.",
        "The household may start work. May wages count.",
        *AMOUNTS,
        *SECTIONS,
    ],
)
def test_other_dates_in_another_block_keep_the_line(tmp_path, text):
    assert checked(tmp_path, page(LINE, first=text), rules(START, atom())) == ACCEPTED


@pytest.mark.parametrize("text", AMOUNTS + SECTIONS)
def test_an_amount_or_a_section_in_the_unit_does_not_refuse_the_page(tmp_path, text):
    _release, _attestation, body, evidence = _candidate(
        tmp_path, page(LINE, unit=text), UNIT
    )
    assert evidence.page_line.refusal is None
    # The wide reader of the unit's own text takes a section number for a date.
    expected = NO_BASIS if text in SECTIONS else ACCEPTED
    assert outcome(evidence, rules(START, atom()), body) == expected


def test_the_line_in_another_block_than_the_last_gives_no_start(tmp_path):
    rows = page("The agency files it.", first=f"About the allowance.\n\n{LINE}")
    payload = rules(START, atom(cite=f"{PAGE}/block-1"))
    assert checked(tmp_path / "a", rows, payload) == NO_BASIS
    assert checked(tmp_path / "b", rows, rules("2026-08-01")) == (None, [SNAPSHOT])


def test_another_block_that_prints_last_revised_refuses_the_line(tmp_path):
    rows = page(LINE, first="The form was last revised by the agency.")
    assert checked(tmp_path, rows, rules(START, atom())) == NO_BASIS


def test_the_line_of_another_page_never_counts(tmp_path):
    other = "us-az/manual/des/faa5/sample-page-two"
    rows = [*page("The agency files it."), *page(LINE, path=other)]
    payload = rules(START, atom(cite=f"{other}/block-3"))
    assert checked(tmp_path / "a", rows, payload) == NO_BASIS
    # The unit's page has no line, so its snapshot stays a basis.
    assert checked(tmp_path / "b", rows, rules("2026-08-01")) == ("snapshot", [])


def _last_block(rows, **change) -> list[dict]:
    return [*rows[:2], {**rows[2], **change}]


@pytest.mark.parametrize(
    "rows",
    [
        # The last block stands in another provisions file.
        _last_block(page(LINE), version="2026-02-02"),
        # A block is not in the corpus: the end of the page is not known.
        [
            page(LINE)[0],
            page(LINE)[1],
            {**page(LINE)[2], "citation_path": f"{PAGE}/block-4"},
        ],
        [{**row, "metadata": {"block_count": 4}} for row in page(LINE)],
        [{**row, "metadata": {}} for row in page(LINE)],
    ],
)
def test_a_page_that_is_not_whole_in_one_file_gives_no_start(tmp_path, rows):
    payload = rules(START, atom(cite=rows[2]["citation_path"]))
    assert checked(tmp_path / "a", rows, payload) == NO_BASIS
    assert checked(tmp_path / "b", rows, rules("2026-08-01")) == (None, [SNAPSHOT])


@pytest.mark.parametrize(
    "path",
    [
        "us-nm/manual/des/faa5/sample-page",  # another State
        "us-az/manual/other/faa5/sample-page",  # another manual
        "us-az/manual/des/ccap/sample-page",  # another part of the manual
        "us-az/statute/des/faa5/sample-page",
        "us-az/regulation/des/faa5/sample-page",
        "us/regulation/7/273/9",
    ],
)
def test_the_same_line_outside_the_arizona_manual_gives_no_start(tmp_path, path):
    rows = page(LINE, path=path)
    unit = f"{path}/block-2"
    payload = rules(START, atom(cite=f"{path}/block-3"))
    assert checked(tmp_path / "a", rows, payload, unit) == NO_BASIS
    # Nothing else changes for such a unit.
    assert checked(tmp_path / "b", rows, rules("2026-08-01"), unit) == ("snapshot", [])


@pytest.mark.parametrize(
    "tamper",
    [
        lambda a: a.update(corpus_release="another-release"),
        lambda a: a.update(corpus_release_content_sha256="0" * 64),
        lambda a: a["row"].update(record_id="another-row"),
        lambda a: a["row"].update(provision_file_sha256="0" * 64),
    ],
)
def test_the_line_of_another_release_or_row_never_counts(tmp_path, tamper):
    release, attestation, body, _evidence = _candidate(tmp_path, page(LINE), UNIT)
    tampered = copy.deepcopy(attestation)
    tamper(tampered)
    evidence = sde.candidate_start_date_evidence(
        UNIT, {"source_attestation": tampered}, release
    )
    assert evidence.page_line.start is None
    assert outcome(evidence, rules(START, atom()), body) == NO_BASIS


# --------------------------------------------------------------------------
# Known bad: the rule and its atom
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "atoms",
    [
        (),
        (atom(cite=f"{PAGE}/block-1"),),  # another block
        (atom(cite=UNIT),),  # the unit's own path
        (atom(cite="us-az/manual/des/faa5/sample-page-two/block-3"),),
        (atom(cite=PAGE),),
        (atom(cite=None),),
        (atom(kind="condition"),),
        # One character of the text is changed, left out or added.
        (atom(LINE.replace("04/13", "04/12")),),
        (atom(LINE.replace("last", "Last")),),
        (atom(SEMICOLON),),
        (atom(LINE + "."),),
        (atom(LINE[1:]),),
        # A part of the line, or more than the line.
        (atom("effective 03/01/2026"),),
        (atom("The agency keeps the record.\n\n" + LINE),),
        (atom("effective 03/01/2026", cite=UNIT),),
    ],
)
def test_a_start_without_the_exact_atom_has_no_basis(tmp_path, atoms):
    assert checked(tmp_path, page(LINE), rules(START, *atoms)) == NO_BASIS


def test_an_atom_of_another_rule_does_not_count(tmp_path):
    _release, _attestation, body, evidence = _candidate(tmp_path, page(LINE), UNIT)
    payload = rules(START, atom())
    other = copy.deepcopy(payload["rules"][0])
    other["name"] = "allowance_ends"
    other["metadata"]["proof"]["atoms"] = []
    payload["rules"].append(other)
    records = module_start_bases(payload, body, evidence=evidence)
    assert [record.basis for record in records] == ["page_line", None]


@pytest.mark.parametrize(
    "start", ["2026-02-28", "2026-03-02", "2026-04-13", "2025-03-01"]
)
def test_a_start_that_is_not_the_effective_date_has_no_basis(tmp_path, start):
    assert checked(tmp_path, page(LINE), rules(start, atom())) == NO_BASIS


@pytest.mark.parametrize(
    "default", ["01/01/1974", "01/01/1990", "01/01/2024", "01/01/0001"]
)
def test_a_default_date_never_has_this_basis(tmp_path, default):
    line = f"last revised 04/13/2026 effective {default}"
    month, day, year = default.split("/")
    payload = rules(f"{year}-{month}-{day}", atom(line))
    assert checked(tmp_path, page(line), payload) == NO_BASIS


@pytest.mark.parametrize(
    "text",
    [
        "Effective 05/01/2026, the household receives the allowance.",
        "The household receives the allowance under the 1986 act.",
        "The allowance takes effect on the first day of the month.",
    ],
)
def test_a_date_that_the_block_prints_goes_first(tmp_path, text):
    rows = page(LINE, unit=text)
    assert checked(tmp_path / "a", rows, rules(START, atom())) == NO_BASIS
    if "05/01/2026" in text:
        assert checked(tmp_path / "b", rows, rules("2026-05-01")) == ("printed", [])


def test_a_dated_heading_of_the_block_goes_first(tmp_path):
    rows = page(LINE)
    rows[1]["heading"] = "Allowance (Rev. 05/2026)"
    assert checked(tmp_path, rows, rules(START, atom())) == NO_BASIS


def test_a_part_of_a_block_gets_no_start_from_the_line(tmp_path):
    # The rest of the block may print another start.
    _release, _attestation, body, evidence = _candidate(tmp_path, page(LINE), UNIT)
    part = dataclasses.replace(evidence, unit_citation_paths=(f"{UNIT}/a", UNIT))
    assert outcome(part, rules(START, atom()), body) == NO_BASIS


def test_the_last_block_itself_prints_the_date(tmp_path):
    assert checked(tmp_path, page(LINE), rules(START), LAST) == ("printed", [])


# --------------------------------------------------------------------------
# Known bad: the line is a barrier for every other source
# --------------------------------------------------------------------------


def test_the_snapshot_is_no_basis_on_a_page_with_the_line(tmp_path):
    for index, start in enumerate(("2026-07-17", "2026-08-01")):
        for atoms in ((), (atom(),)):
            folder = tmp_path / f"{index}-{len(atoms)}"
            assert checked(folder, page(LINE), rules(start, *atoms)) == (
                None,
                [SNAPSHOT],
            )


@pytest.mark.parametrize("footer", [LINE, "last revised 04/13/2026 eff. 03/01/2026"])
def test_the_expression_date_is_no_basis_on_a_page_with_the_line(tmp_path, footer):
    dated = {
        "expression_date": "2026-04-13",
        "metadata": {"expression_date_kind": "section-effective"},
    }
    rows = page(footer, **dated)
    assert checked(tmp_path / "a", rows, rules("2026-04-13", atom())) == NO_BASIS
    # Without the effective date the same expression date is a basis, because the
    # row says that it is a start.
    rows = page(REVISED, **dated)
    assert checked(tmp_path / "b", rows, rules("2026-04-13")) == ("metadata", [])


@pytest.mark.parametrize("footer", [LINE, "last revised 04/13/2026 eff. 03/01/2026"])
def test_the_rows_revision_date_is_no_basis_on_a_page_with_the_line(tmp_path, footer):
    # The last block prints the day, so only the effective date takes it away.
    dated = {
        "manual_revision_date": "2026-04-13",
        sde.SECTION_DATE_TEXT_FIELD: REVISED,
        sde.SECTION_DATE_CITATION_FIELD: LAST,
    }
    rows = page(footer, metadata=dated)
    assert checked(tmp_path / "a", rows, rules("2026-04-13", atom())) == NO_BASIS
    _release, _attestation, _body, evidence = _candidate(tmp_path / "b", rows, UNIT)
    assert evidence.preferred_metadata_start is None  # the prompt names no such date
    # Without the effective date it stays a basis.
    rows = page(REVISED, metadata=dated)
    assert checked(tmp_path / "c", rows, rules("2026-04-13")) == ("revision", [])


def test_the_line_dates_the_page_also_beside_a_revision_date(tmp_path):
    rows = page(LINE, metadata={"manual_revision_date": "2026-04-13"})
    assert checked(tmp_path / "a", rows, rules(START, atom())) == ACCEPTED
    # The same day: the start still needs the atom of the line.
    line = "last revised 03/01/2026 effective 03/01/2026"
    rows = page(line, metadata={"manual_revision_date": START})
    assert checked(tmp_path / "b", rows, rules(START, atom(line))) == ACCEPTED
    assert checked(tmp_path / "c", rows, rules(START)) == NO_BASIS


@pytest.mark.parametrize("prints", ["the last block", "the unit"])
def test_a_printed_revision_date_of_the_row_is_no_basis_beside_the_line(
    tmp_path, prints
):
    """The row says which printed date is the revision date; the line overrides it."""
    dated = {"manual_revision_date": "2026-04-13"}
    if prints == "the last block":
        rows, unit = page(LINE, metadata=dated), LAST
    else:
        rows, unit = (
            page(LINE, unit=SILENT + " Updated 04/13/2026.", metadata=dated),
            UNIT,
        )
    assert checked(tmp_path / "a", rows, rules("2026-04-13"), unit) == NO_BASIS


@pytest.mark.parametrize("start", ["2026-04-13", START])
@pytest.mark.parametrize("footer", [LINE, "last revised 04/13/2026 eff. 03/01/2026"])
def test_the_issue_names_the_line_that_overrides_the_revision_date(
    tmp_path, start, footer
):
    rows = page(footer, metadata={"manual_revision_date": start})
    _release, _attestation, body, evidence = _candidate(tmp_path, rows, UNIT)
    [issue] = sde.start_basis_issues(
        rules(start), body, corpus_citation_path=UNIT, evidence=evidence
    )
    assert f"no basis here: {evidence.page_line.barrier}" in str(issue)
    assert "the unit text prints an effective date" not in str(issue)
    assert "the metadata also states an effective date" not in str(issue)


def test_no_start_is_carried_on_a_page_with_the_line(tmp_path):
    _release, _attestation, body, evidence = _candidate(tmp_path, page(LINE), UNIT)
    payload = rules("2025-10-01", atom())
    replaced = ReplacedModule(
        "us-az/policies/sample.yaml", yaml.safe_dump(payload, sort_keys=False)
    )
    evidence = dataclasses.replace(evidence, replaced_module=replaced)
    assert outcome(evidence, payload, body) == NO_BASIS
    # Also without the general refusal of a manual unit, the line bars it.
    unscoped = dataclasses.replace(
        evidence, unit_citation_paths=("us/statute/7/2014",), texts_above=()
    )
    refusal = sde.replacement_carry_refusal(
        unscoped,
        source_text=body,
        raw_content=replaced.content,
        rule_name="allowance_applies",
        field="versions[0].effective_from",
        start=date(2025, 10, 1),
    )
    assert "the last line of the unit's manual page" in refusal
    # A replacement may start on the date of the line.
    assert outcome(evidence, rules(START, atom()), body) == ACCEPTED


def test_the_issue_names_the_date_and_the_atom(tmp_path):
    _release, _attestation, body, evidence = _candidate(tmp_path, page(LINE), UNIT)
    [issue] = date_silent_start_issues(
        rules("2026-08-01"), body, corpus_citation_path=UNIT, evidence=evidence
    )
    # The message that the encoder reads; the recorded field has a length limit.
    message = str(issue)
    assert f"`page_line`: `{START}`" in message
    assert f"cites `{LAST}` and quotes exactly its last line `{LINE}`" in message
    assert f"`page_line`: `{START}`" in issue.expected


# --------------------------------------------------------------------------
# A landed module: no check changes
# --------------------------------------------------------------------------


def _pipeline(release, **kwargs):
    from pathlib import Path

    from axiom_encode.harness import validator_pipeline as vp

    return vp.ValidatorPipeline(
        Path("/tmp/rulespec-us/us-az"),
        Path("/tmp/unused"),
        enable_oracles=False,
        local_corpus_release=release,
        require_complete_source_unit=True,
        **kwargs,
    )


def _start_checks(pipeline, payload, texts) -> list[str]:
    issues = pipeline._complete_source_unit_issues(
        yaml.safe_dump(payload, sort_keys=False),
        validation_source_texts=texts,
        test_cases=[],
    )
    return [
        issue.check
        for issue in issues
        if "effective-date" in str(getattr(issue, "check", ""))
    ]


def _landed(start: str, *atoms) -> dict:
    payload = rules(start, *atoms)
    payload["module"] = {"source_verification": {"corpus_citation_path": UNIT}}
    return payload


def test_the_validator_of_a_candidate_applies_the_basis(tmp_path):
    release, attestation, body, _evidence = _candidate(tmp_path, page(LINE), UNIT)
    pipeline = _pipeline(release, source_metadata={"source_attestation": attestation})
    texts = {UNIT: body, LAST: page(LINE)[2]["body"]}
    assert _start_checks(pipeline, _landed(START, atom()), texts) == []
    assert _start_checks(pipeline, _landed(START), texts) == [WITHOUT]
    assert _start_checks(pipeline, _landed("2026-08-01"), texts) == [SNAPSHOT]


def test_the_validator_of_a_landed_module_never_reads_the_line(tmp_path, monkeypatch):
    release, _attestation, body, _evidence = _candidate(tmp_path, page(LINE), UNIT)

    def refuse(*_args, **_kwargs):
        raise AssertionError("a landed module read the page line")

    monkeypatch.setattr(sde, "corpus_page_line", refuse)
    pipeline = _pipeline(release)
    evidence = pipeline._complete_source_start_date_evidence(UNIT)
    assert evidence.page_line is None
    assert evidence.basis_rule is False
    texts = {UNIT: body, LAST: page(LINE)[2]["body"]}
    # The starts that a landed module may have today: the snapshot, the
    # scaffold and a date that its own start-date proof prints.
    for start, atoms in (
        ("2026-07-17", ()),
        ("2026-08-01", ()),
        ("0001-01-01", ()),
        (START, (atom(),)),
    ):
        assert _start_checks(pipeline, _landed(start, *atoms), texts) == []
    assert _start_checks(pipeline, _landed(START), texts) == [
        sde.CHECK_START_UNSUPPORTED.id
    ]


# --------------------------------------------------------------------------
# No other check refuses the atom, and nothing wider is admitted
# --------------------------------------------------------------------------


def _proof_module(*atoms) -> str:
    payload = _landed(START, *atoms)
    payload["module"]["proof_validation"] = {"required": True}
    payload["rules"][0]["dtype"] = "Judgment"
    payload["rules"][0]["source"] = "sample page"
    payload["rules"][0]["metadata"]["proof"]["atoms"].insert(
        0,
        {
            "path": "versions[0].formula",
            "kind": "formula",
            "source": {"corpus_citation_path": UNIT, "excerpt": SILENT},
        },
    )
    return yaml.safe_dump(payload, sort_keys=False)


def test_proof_validation_takes_the_atom_under_the_last_block_only():
    texts = {row["citation_path"]: row["body"] for row in page(LINE)}

    def issues(*atoms):
        found = validate_rulespec_proofs(_proof_module(*atoms), source_texts=texts)
        return [str(issue).partition(":")[0] for issue in found.issues]

    assert issues(atom()) == []
    for wrong in (atom(cite=UNIT), atom(LINE.replace("04/13", "04/12"))):
        assert issues(wrong) == ["Proof source evidence not found"]


# --------------------------------------------------------------------------
# The signed manifest
# --------------------------------------------------------------------------

ENTRY = {
    "rule": "allowance_applies",
    "field": "versions[0].effective_from",
    "effective_from": START,
    "basis": "page_line",
}


def test_the_manifest_reader_admits_the_basis_except_for_a_default_date():
    for replacement in (False, True):
        assert sbm.shape_problems([ENTRY], replacement=replacement) == []
        for default in ("0001-01-01", "1974-01-01", "1990-01-01", "2024-01-01"):
            entry = {**ENTRY, "effective_from": default}
            assert sbm.shape_problems([entry], replacement=replacement) == [
                f"start_basis[0]: the start {default} is never `page_line`"
            ]


def test_only_the_present_writer_switch_writes_the_basis(tmp_path, monkeypatch):
    assert sbm.START_BASIS_WRITER_ENABLED is False
    release, attestation, body, _evidence = _candidate(tmp_path, page(LINE), UNIT)
    written = _write(
        monkeypatch, release, attestation, UNIT, rules(START, atom()), body
    )
    # The line dates a version of the page, not the beginning of the rule.
    assert written == {sbm.FIELD: [{**ENTRY, "kind": "unclear"}]}
    with pytest.raises(ValueError, match="has no start basis"):
        _write(monkeypatch, release, attestation, UNIT, rules(START), body)


# --------------------------------------------------------------------------
# The encoder prompt
# --------------------------------------------------------------------------


def _prompt(folder, rows, unit: str = UNIT) -> str:
    folder.mkdir()
    release, _attestation, _body, _evidence = _candidate(folder, rows, unit)
    resolved, workspace, _prompt_text = _sliced_workspace(folder, release, unit)
    # The encoder and the validator hold the same evidence.
    if not workspace.amendment_documents:
        assert workspace.start_date_evidence == _validator_evidence(release, resolved)
    from axiom_encode.harness.evals import _build_eval_prompt

    workspace = dataclasses.replace(
        workspace, surrounding_context=sc.surrounding_context(unit, release)
    )
    return _build_eval_prompt(
        unit,
        "cold",
        workspace,
        workspace.context_files,
        target_file_name="target.yaml",
        include_tests=True,
        runner_backend="openai",
    )


ATOM_TEXT = (
    "`path: versions[0].effective_from`, `kind: effective_period`, "
    f"`source.corpus_citation_path: {LAST}` and `source.excerpt: {json.dumps(LINE)}`"
)


def test_the_prompt_names_the_date_and_the_atom(tmp_path):
    prompt = _prompt(tmp_path / "a", page(LINE))
    assert f"`page_line`: `{START}`" in prompt
    assert ATOM_TEXT in prompt
    assert f"Use `{START}` with the `page_line` atom." in prompt
    assert "Code reads no date and no dated start words in this unit's" in prompt
    assert f"gives a start: `{LINE}` under\n  `{LAST}`" in prompt
    assert "`snapshot`: the evidence floor" not in prompt


@pytest.mark.parametrize(
    ("start", "months"),
    [(date(2025, 9, 2), "`2025-10` for `2025-09-02`"), (date(2026, 3, 1), None)],
)
def test_the_first_test_month_of_the_line_is_named(start, months):
    """The month's first day has no version yet when the page starts inside it."""

    text = render_start_basis_guidance(
        source_as_of=None, evidence_floor=None, page_line=(start, LAST, LINE)
    )
    assert ("first test period" in text) is (months is not None)
    if months:
        assert text.endswith(
            f"The first test period of a `period: Month` rule is {months}.\n"
        )


def _notice(target: str) -> dict:
    path = "us-az/manual/des/archived-policy/sample-notice"
    row = _row(
        path,
        body="The allowance changed. (Updated as of 04/13/2026; Effective 03/01/2026)",
        metadata={
            "amendment_targets": [target],
            "document_type": "policy change notice (amendment)",
            "title": "Sample notice",
        },
    )
    return {**row, "source_path": "sources/us-az/manual/sample-notice.pdf"}


def test_a_unit_with_amendment_documents_gets_the_line_too(tmp_path):
    # The commencement of the notice goes first, then the line.
    prompt = _prompt(tmp_path / "a", [*page(LINE), _notice(UNIT)])
    assert "Never write the `0001-01-01` scaffold as a start date" in prompt
    assert "that the amendment context gives for a rule goes first" in prompt
    assert ATOM_TEXT in prompt
    assert "The bases for this unit are" not in prompt


OFF_PAGE = {
    "only a revision date": (page(REVISED), UNIT),
    "no line": (page("The agency files it."), UNIT),
    "another State": (
        page(LINE, path=PAGE.replace("us-az", "us-nm")),
        UNIT.replace("us-az", "us-nm"),
    ),
    "another part of the manual": (
        page(LINE, path=PAGE.replace("faa5", "ccap")),
        UNIT.replace("faa5", "ccap"),
    ),
    "a regulation": (
        page(LINE, path="us/regulation/7/273/9"),
        "us/regulation/7/273/9/block-2",
    ),
    "a notice": ([*page(REVISED), _notice(UNIT)], UNIT),
}


@pytest.mark.parametrize("case", sorted(OFF_PAGE))
def test_a_unit_off_such_a_page_gets_a_byte_identical_prompt(
    tmp_path, monkeypatch, case
):
    rows, unit = OFF_PAGE[case]
    prompt = _prompt(tmp_path / "with", rows, unit)
    # The prompt without this basis: no page is ever read.
    monkeypatch.setattr(sde, "corpus_page_line", lambda *_args, **_kwargs: None)
    before = _prompt(tmp_path / "without", rows, unit)
    assert prompt.encode() == before.encode()
    for word in ("page_line", "page's last line", "last line of", "gives a start"):
        assert word not in prompt


def test_a_block_whose_text_prints_a_date_is_not_offered_the_line(tmp_path):
    rows = page(LINE, unit="The household reports the event of 05/01/2026.")
    prompt = _prompt(tmp_path / "a", rows)
    assert "`page_line`" not in prompt
    # The rule names the line as no basis and does not repeat its date.
    [rule] = [part for part in prompt.split("\n- ") if part.startswith("Start date (")]
    assert "that line is no basis for this unit either (the unit's own text" in rule
    for words in (START, "03/01/2026", LINE, "states an effective date"):
        assert words not in rule


def test_the_last_block_keeps_the_line_in_its_text(tmp_path):
    # Its own line is a printed start there, so the text must not call it no basis.
    _release, _attestation, body, evidence = _candidate(tmp_path, page(LINE), LAST)
    assert evidence.page_line.barrier in evidence.snapshot_barriers(body)
    assert not any("no basis" in item for item in evidence.snapshot_barriers(body))
    assert outcome(evidence, rules(START), body, LAST) == ("printed", [])


def test_a_default_date_is_not_repeated(tmp_path):
    line = "last revised 04/13/2026 effective 01/01/2024"
    _release, _attestation, body, evidence = _candidate(tmp_path, page(line), UNIT)
    [barrier] = [item for item in evidence.snapshot_barriers(body) if "line" in item]
    assert "by default" in barrier
    assert "2024" not in barrier


def test_the_line_bars_the_unchanged_since_date(tmp_path):
    since = date(2026, 5, 2)
    for footer, expected in ((REVISED, since), (LINE, None)):
        _release, _attestation, body, evidence = _candidate(
            tmp_path / footer[-4:], page(footer), UNIT
        )
        stated = dataclasses.replace(evidence.stated_metadata, unchanged_since=since)
        proved = dataclasses.replace(evidence, stated_metadata=stated)
        assert proved.unchanged_since_start(body) == expected


def test_the_issue_does_not_repeat_the_date_of_a_line_that_gives_no_start(tmp_path):
    unit = "The household reports the event of 05/01/2026."
    rows = page(LINE, unit=unit, metadata={"manual_revision_date": "2026-04-13"})
    _release, _attestation, body, evidence = _candidate(tmp_path, rows, UNIT)
    for start in (START, "2026-04-13"):
        issues = sde.start_basis_issues(
            rules(start), body, corpus_citation_path=UNIT, evidence=evidence
        )
        [issue] = [str(item) for item in issues]
        assert "that line is no basis for this unit either" in issue
        assert "03/01/2026" not in issue
        assert issue.count(START) == (1 if start == START else 0)


@pytest.mark.parametrize("where", ["first", "unit"])
@pytest.mark.parametrize("notice", [False, True])
def test_the_prompt_of_a_refused_page_does_not_name_the_line(tmp_path, where, notice):
    rows = page(LINE, **{where: "Effective 10/1 the household is paid."})
    prompt = _prompt(tmp_path / "a", [*rows, *([_notice(UNIT)] if notice else [])])
    for words in ("`page_line`", "One line of this text", START, "Code reads no date"):
        assert words not in prompt
    if not notice:
        assert "the page also prints a start in `Effective 10/1`" in prompt
