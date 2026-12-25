"""Starts of a unit whose run binds amendment documents (#2212).

The case is an Arizona manual block that a change notice amends: the notice
and two pages of another section of the same manual state the dates. Before,
such a unit accepted every start but the scaffold. The texts are shortened.
"""

from __future__ import annotations

from datetime import date
from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness.amendment_start_evidence import (
    amendment_starts,
    prints_effective_date,
)
from axiom_encode.harness.start_date_evidence import (
    CHECK_START_WITHOUT_BASIS,
    MetadataStartDates,
    StartDateEvidence,
    date_silent_start_issues,
)

ROOT = "us-zz/manual/agency"
UNIT = f"{ROOT}/part5/categorical-eligibility/block-4"
NOTICE = f"{ROOT}/archive/whats-changed/document-1"
OLD_PAGE = f"{ROOT}/part6/old-standard/block-1"
NEW_PAGE = f"{ROOT}/part6/new-standard/block-1"
SOURCE = "Gross income does not exceed 200% of the current poverty level."
TEXTS = {
    NOTICE: (
        "Change: Units\n\nThe manual has been updated as of 03/23/2026. Effective "
        "01/23/2026, the two units have merged.\n\nChange: Eligibility EFFECTIVE "
        "DATE: For the benefit month of 03/2026 and ongoing the limit has changed "
        "from 185% to 200%.\n\nPart 5 (Updated as of 03/23/2026; Effective "
        "03/01/2026)"
    ),
    OLD_PAGE: (
        "Previous Years\n\nEffective 10/01/2025\n\nThe maximum income (185%) may "
        "not exceed the following amounts:"
    ),
    NEW_PAGE: (
        "200% of the level is used for:\n\n\u25cf Effective 03/01/2026, the maximum "
        "income of eligible units.\n\n\u25cf Effective 10/01/2025, determining the "
        "overpayment compromise.\n\nThe limit is no longer effective 06/30/2024."
    ),
    "us-zz/manual/other-agency/page-1": "Effective 07/01/2025, the limit applies.",
    "us-zz/policy/agency/page-1": "Effective 07/01/2025, the limit applies.",
}
WITHOUT = CHECK_START_WITHOUT_BASIS.id


def bound(
    *, required: bool = True, tier: str = "structured", **metadata
) -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            citation_path=NOTICE,
            body=TEXTS[NOTICE],
            metadata=metadata,
            required_for_target=required,
            match_tier=tier,
        )
    ]


def refused(
    *versions: tuple[str, str | None, str | None],
    documents=None,
    page_text=TEXTS.get,
    paths: tuple[str | None, ...] | None = None,
    kind: str = "effective_period",
) -> list[str]:
    """The refused starts of a rule with (start, cited page, quote) versions."""

    atoms = [
        {
            "path": paths[index] if paths else f"versions[{index}].effective_from",
            "kind": kind,
            "source": {"corpus_citation_path": page, "excerpt": quote},
        }
        for index, (_start, page, quote) in enumerate(versions)
        if page is not None
    ]
    payload = {
        "format": "rulespec/v1",
        "rules": [
            {
                "name": "limit_rate",
                "kind": "parameter",
                "dtype": "Rate",
                "metadata": {"proof": {"atoms": atoms}},
                "versions": [
                    {"effective_from": start, "formula": "2"}
                    for start, _page, _quote in versions
                ],
            }
        ],
    }
    day = date(2026, 7, 17)
    issues = date_silent_start_issues(
        payload,
        SOURCE,
        corpus_citation_path=UNIT,
        evidence=StartDateEvidence(
            source_as_of=day,
            expression_date=day,
            basis_rule=True,
            stated_metadata=MetadataStartDates(),
            unit_citation_paths=(UNIT,),
            amendment_context=True,
            amendment_starts=amendment_starts(
                bound() if documents is None else documents, {}, page_text
            ),
        ),
        raw_content=yaml.safe_dump(payload, sort_keys=False),
    )
    assert {issue.check for issue in issues} <= {WITHOUT}
    return [issue.found for issue in issues]


OLD = ("2025-10-01", OLD_PAGE, "Effective 10/01/2025")
NEW = ("2026-03-01", NEW_PAGE, "Effective 03/01/2026, the maximum income")


def test_the_dates_that_the_pages_of_the_manual_state_pass():
    # Another section of the same manual ("part6") counts.
    assert refused(OLD, NEW) == []


@pytest.mark.parametrize(
    "quote",
    [
        "(Updated as of 03/23/2026; Effective 03/01/2026)",
        "EFFECTIVE DATE: For the benefit month of 03/2026 and ongoing",
        "For the benefit month of 03/2026 and ongoing",
    ],
)
def test_the_notice_dates_a_start_also_by_a_printed_month(quote):
    assert refused(("2026-03-01", NOTICE, quote)) == []


def test_the_wrong_start_of_the_real_case_is_refused():
    # A day that nothing prints: without a proof, and with the proof of
    # another day.
    assert refused(("2025-07-01", None, None), NEW) == ["2025-07-01"]
    assert refused(("2025-07-01", OLD_PAGE, "Effective 10/01/2025"), NEW) == [
        "2025-07-01"
    ]


def test_a_right_date_needs_its_proof():
    assert refused(("2026-03-01", None, None)) == ["2026-03-01"]
    assert refused(("2026-03-01", NOTICE, "the limit has changed")) == ["2026-03-01"]
    assert refused(NEW, kind="parameter") == ["2026-03-01"]


@pytest.mark.parametrize(
    ("start", "page", "quote"),
    [
        # The date of the notice, not of the change.
        ("2026-03-23", NOTICE, "The manual has been updated as of 03/23/2026."),
        # Another agency's manual, and another document class.
        ("2025-07-01", "us-zz/manual/other-agency/page-1", "Effective 07/01/2025"),
        ("2025-07-01", "us-zz/policy/agency/page-1", "Effective 07/01/2025"),
        # A page that the release does not have, and a quote that the page
        # does not print.
        ("2025-07-01", f"{ROOT}/part6/missing", "Effective 07/01/2025"),
        ("2025-07-01", OLD_PAGE, "Effective 07/01/2025"),
        # An end, also when the quote cuts "no longer" away.
        ("2024-06-30", NEW_PAGE, "The limit is no longer effective 06/30/2024."),
        ("2024-06-30", NEW_PAGE, "effective 06/30/2024."),
        ("2024-06-30", NEW_PAGE, "Effective 06/30/2024."),
        # No day of the calendar.
        ("2025-13-01", OLD_PAGE, "Effective 10/01/2025"),
        ("20251001", OLD_PAGE, "Effective 10/01/2025"),
        ("0001-01-01", NOTICE, "Effective 03/01/2026"),
    ],
)
def test_a_proof_that_states_no_start_for_the_unit_is_refused(start, page, quote):
    assert refused((start, page, quote)) == [start]


def test_a_proof_supports_its_own_version_only():
    first, second = "versions[0].effective_from", "versions[1].effective_from"
    # Both proofs name the first version.
    assert refused(OLD, NEW, paths=(first, first)) == ["2026-03-01"]
    assert refused(OLD, NEW, paths=(second, first)) == ["2025-10-01", "2026-03-01"]
    # A proof without an index: one version only.
    assert refused(NEW, paths=("effective_from",)) == []
    assert refused(OLD, NEW, paths=("effective_from", second)) == ["2025-10-01"]
    # The proof of an end is no proof of the start.
    for path in ("versions[0].effective_to", "versions[0].to"):
        assert refused(NEW, paths=(path,)) == ["2026-03-01"]


def test_the_commencement_date_of_a_bound_document_passes():
    documents = bound(commencement_date="2025-07-01")
    assert refused(("2025-07-01", None, None), documents=documents) == []
    assert refused(("2025-07-02", None, None), documents=documents) == ["2025-07-02"]
    for bad in ("2025", "2025-13-01", None, 2025):
        documents = bound(commencement_date=bad)
        assert refused(("2025-07-01", None, None), documents=documents) == [
            "2025-07-01"
        ]


def test_the_commencement_date_of_another_provision_does_not_count():
    start = ("2025-07-01", None, None)
    for documents in (
        bound(required=False, commencement_date="2025-07-01"),
        bound(tier="name", commencement_date="2025-07-01"),
    ):
        assert refused(start, documents=documents) == ["2025-07-01"]


def test_the_scaffold_never_passes():
    notice = [
        SimpleNamespace(
            citation_path=NOTICE,
            body="Effective 1/1/01, the limit applies.",
            metadata={"commencement_date": "0001-01-01"},
            required_for_target=True,
            match_tier="structured",
        )
    ]
    quote = "Effective 1/1/01, the limit applies."
    assert refused(("0001-01-01", NOTICE, quote), documents=notice) == ["0001-01-01"]
    assert refused(("1901-01-01", NOTICE, quote), documents=notice) == ["1901-01-01"]
    assert refused(("2001-01-01", NOTICE, quote), documents=notice) == []


def test_only_manual_pages_and_never_the_parent_of_the_unit():
    starts = amendment_starts(bound(), {}, lambda path: "Effective 07/01/2025")
    assert starts.text_of(OLD_PAGE, (UNIT,)) is not None
    parent = UNIT.rpartition("/")[0]
    assert starts.text_of(parent, (UNIT, parent)) is None
    policy = "us-zz/policy/agency/page-1"
    assert starts.text_of(policy, ("us-zz/policy/agency/page-2",)) is None


def test_without_a_release_only_the_bound_documents_count():
    assert refused(OLD, page_text=None) == ["2025-10-01"]
    notice = ("2026-03-01", NOTICE, "Effective 03/01/2026")
    assert refused(notice, page_text=None) == []


def test_known_limit_the_date_of_another_rule_on_the_page_passes():
    # The page dates the overpayment rule by this day, not the income limit.
    # The code cannot see it; the proof shows it to the reader.
    quote = "Effective 10/01/2025, determining the overpayment compromise."
    assert refused(("2025-10-01", NEW_PAGE, quote)) == []


@pytest.mark.parametrize(
    ("text", "states"),
    [
        ("Effective 03/01/2026", True),
        ("The limit is effective March 1, 2026.", True),
        ("Effective\n03/01/2026", True),
        ("Effective 03/2026", True),
        ("Effective 3/1/26", True),
        ("The limit shall be effective 03/01/2026.", True),
        ("Effective for the month of March 2026", True),
        ("For the benefit month of March 2026 and ongoing", True),
        ("not effective 03/01/2026", False),
        ("non-effective 03/01/2026", False),
        ("The rule will no longer be effective 03/01/2026", False),
        ("The rule shall cease to be effective 03/01/2026", False),
        ("The rule will not be effective 03/01/2026", False),
        ("The rule is repealed, effective 03/01/2026", False),
        ("Discontinued (effective 03/01/2026)", False),
        ("The rule is no longer\n\neffective 03/01/2026", False),
        ("Income Limits Effective March 1, 2026", False),
        ("The limit is no longer 130% F.P.L. effective 03/01/2026", False),
        ("Part 5 (Updated; Effective 03/01/2026)", True),
        ("The rule takes effect March 1, 2026", False),
        ("until the benefit month of 03/2026 and ongoing", False),
        ("for the benefit month of 03/2026", False),
        ("Effective 15/03/2026", False),
        ("Revised 03/01/2026", False),
        ("03/01/2026", False),
    ],
)
def test_the_printed_forms(text, states):
    assert prints_effective_date(text, date(2026, 3, 1)) is states


def test_the_issue_names_what_the_documents_can_support():
    day = date(2026, 7, 17)
    payload = {"rules": [{"name": "r", "versions": [{"effective_from": "2025-07-01"}]}]}
    (issue,) = date_silent_start_issues(
        payload,
        SOURCE,
        corpus_citation_path=UNIT,
        evidence=StartDateEvidence(
            source_as_of=day,
            expression_date=day,
            basis_rule=True,
            amendment_context=True,
            amendment_starts=amendment_starts(
                bound(commencement_date="2026-03-01"), {}, None
            ),
        ),
    )
    assert "the `commencement_date` `2026-03-01`" in issue
    assert "versions[N].effective_from" in issue


def test_the_pipeline_reads_pages_of_the_bound_release_only(monkeypatch):
    from axiom_encode.harness import amendment_start_evidence as reader
    from axiom_encode.harness import validator_pipeline as vp

    pipeline = object.__new__(vp.ValidatorPipeline)
    pipeline.local_corpus_release = None
    assert pipeline._release_page_text(OLD_PAGE) is None

    class Release:
        pass

    monkeypatch.setattr(reader, "LocalCorpusRelease", Release)
    pipeline.local_corpus_release = Release()

    def resolve(path, release):
        assert release is pipeline.local_corpus_release
        if path != OLD_PAGE:
            raise vp.CorpusResolutionError("no such row")
        return SimpleNamespace(body=TEXTS[OLD_PAGE])

    monkeypatch.setattr(reader, "resolve_local_corpus_source", resolve)
    assert pipeline._release_page_text(OLD_PAGE) == TEXTS[OLD_PAGE]
    assert pipeline._release_page_text(NEW_PAGE) is None

    # The evidence of a run carries the bound documents and this reader.
    pipeline.source_metadata = {}
    pipeline.repair_predecessor_rulespec = None
    pipeline.replaced_module = None
    pipeline.amendment_documents = tuple(bound(commencement_date="2026-03-01"))
    pipeline.amendment_source_texts = {NOTICE: TEXTS[NOTICE]}
    monkeypatch.setattr(
        vp,
        "candidate_start_date_evidence",
        lambda *_args, amendment_context, **_kwargs: StartDateEvidence(
            None, None, amendment_context=amendment_context, basis_rule=True
        ),
    )
    starts = pipeline._complete_source_start_date_evidence(UNIT).amendment_starts
    assert starts.commencement_dates == (date(2026, 3, 1),)
    assert starts.text_of(NOTICE, (UNIT,)) == TEXTS[NOTICE]
    assert starts.text_of(OLD_PAGE, (UNIT,)) == TEXTS[OLD_PAGE]
    pipeline.amendment_documents = ()
    pipeline.amendment_source_texts = {}
    evidence = pipeline._complete_source_start_date_evidence(UNIT)
    assert evidence.amendment_starts is None
