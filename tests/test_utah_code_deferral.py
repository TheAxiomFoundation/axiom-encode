from pathlib import Path

import pytest
import yaml

from axiom_encode.harness.source_completeness import (
    _deferred_coverage,
    analyze_complete_source_unit,
    recognize_source_structure,
)
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)

SECTION = "us-ut/statute/59-10-1043"
SOURCE = (
    "(2) Except as provided in Section 59-10-1002.2, a claimant who receives "
    "military retirement pay may claim a nonrefundable tax credit."
)
OUTPUT = "us-ut:statutes/59-10-1043/2#apportioned_military_retirement_credit"
REASON = "Cannot be computed until us-ut/statute/59-10-1002.2 is encoded."


def _coverage(reason: str, source: str = SOURCE, output: str = OUTPUT):
    source_text = "(1) The first subsection.\n" + source + "\n(3) The third subsection."
    clauses = []
    covered, issues = _deferred_coverage(
        {"module": {"deferred_outputs": [{"output": output, "reason": reason}]}},
        corpus_citation_path=SECTION,
        source_text=source_text,
        branches=recognize_source_structure(source_text, corpus_citation_path=SECTION),
        deferred_clauses=clauses,
    )
    return covered, issues, clauses


@pytest.mark.parametrize(
    "citation", ("us-ut/statute/59-10-1002.2", "Utah Code § 59-10-1002.2")
)
def test_utah_deferral_matches_the_complete_linked_section(citation: str):
    covered, issues, clauses = _coverage(
        f"Cannot be computed until {citation} is encoded."
    )

    assert covered == set()
    assert issues == []
    assert [(clause.path, clause.text) for clause in clauses] == [
        (("2",), "(2) Except as provided in Section 59-10-1002.2,")
    ]


def test_utah_deferral_binds_only_to_the_child_that_states_the_exception():
    source = "(2)\n" + SOURCE.replace("(2)", "(2)(a)", 1)
    child_output = OUTPUT.replace("/2#", "/2/a#")

    covered, issues, clauses = _coverage(REASON, source, child_output)
    assert covered == set()
    assert issues == []
    assert [clause.path for clause in clauses] == [("2", "a")]
    assert _coverage(REASON, source)[2] == []


def test_utah_exception_is_not_deferred_without_a_clause_collector():
    source_text = "(1) First subsection.\n" + SOURCE + "\n(3) Third subsection."
    covered, issues = _deferred_coverage(
        {"module": {"deferred_outputs": [{"output": OUTPUT, "reason": REASON}]}},
        corpus_citation_path=SECTION,
        source_text=source_text,
        branches=recognize_source_structure(source_text, corpus_citation_path=SECTION),
    )

    assert covered == set()
    assert len(issues) == 1
    assert "does not name an exact missing dependency" in issues[0]


@pytest.mark.parametrize(
    "reason,source",
    [
        ("Cannot be computed until us-ut/statute/59-10-1002 is encoded.", SOURCE),
        ("Cannot be computed until us-ut/statute/59-10-1002.20 is encoded.", SOURCE),
        ("Cannot be computed until us-id/statute/59-10-1002.2 is encoded.", SOURCE),
        (
            "Cannot be computed until the apportionment requirements are encoded.",
            SOURCE,
        ),
        (
            "Cannot be computed until us-ut/statute/59-10-1043 is encoded.",
            SOURCE.replace("59-10-1002.2", "59-10-1043"),
        ),
        (
            "Cannot be computed until us-ut/statute/59-10-1002.2 is encoded.",
            SOURCE.replace("Except as provided in", "For background, see"),
        ),
        (
            "Cannot be computed until us-ut/statute/59-10-1002.2 is encoded. "
            "That provision is already implemented.",
            SOURCE,
        ),
    ],
)
def test_utah_deferral_rejects_missing_or_inexact_source_link(reason: str, source: str):
    covered, issues, clauses = _coverage(reason, source)

    assert covered == set()
    assert len(issues) == 1
    assert "does not name an exact missing dependency" in issues[0]
    assert clauses == []


@pytest.mark.parametrize("cue", ["Subject to", "Except as provided in"])
@pytest.mark.parametrize(
    "continuation",
    [
        "Section 59-10-1003, and Section 59-10-1004, ",
        "or Section 59-10-1003, ",
        "59-10-1003, ",
        "and 59-10-1003, ",
        "§ 59-10-1003, ",
        "and subject to Subsection (3), ",
    ],
)
def test_one_section_cannot_defer_a_compound_condition(cue, continuation):
    source = SOURCE.replace("Except as provided in", cue).replace(
        ", a claimant", f", {continuation}a claimant"
    )
    covered, issues, clauses = _coverage(REASON, source)
    assert not covered and not clauses
    assert len(issues) == 1
    assert "does not name an exact missing dependency" in issues[0]


@pytest.mark.parametrize("cue", ["Subject to", "Except as provided in"])
def test_utah_deferral_preserves_independent_product_obligations(cue):
    source = (
        "(1) Definitions.\n"
        + SOURCE.replace("Except as provided in", cue).removesuffix(".")
        + " equal to the product of:\n"
        "(2)(a) the percentage listed in Subsection 59-10-104(2); and\n"
        "(2)(b) the amount of military retirement pay that is included in adjusted gross income.\n"
        "(3) A claimant may not carry forward excess credit."
    )
    candidate = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "source_verification": {"corpus_citation_path": SECTION},
                "deferred_outputs": [{"output": OUTPUT, "reason": REASON}],
            },
            "rules": [],
        }
    )
    result = analyze_complete_source_unit(
        candidate,
        source,
        corpus_citation_path=SECTION,
        test_cases=[],
        extract_numeric_occurrences=extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
    )

    uncovered = {
        issue.subject.branch
        for issue in result.issues
        if issue.check == "complete-source-unit:structure/branch-unencoded"
    }
    assert {"2", "2/a", "2/b"} <= uncovered
    assert not any("complete-source-unit:deferral" in issue for issue in result.issues)


@pytest.mark.parametrize(
    "fixture",
    ["local-ut-earned-income-credit-e551d1f4", "local-ut-military-retirement-a9ed18ac"],
)
def test_saved_deferrals_release_only_the_leading_clause(fixture):
    root = Path(__file__).parent / "fixtures" / fixture
    source = (root / "source.txt").read_text()
    payload = yaml.safe_load((root / "candidate.yaml").read_text())
    unit = payload["module"]["source_verification"]["corpus_citation_path"]
    clauses = []
    paths, issues = _deferred_coverage(
        payload,
        corpus_citation_path=unit,
        source_text=source,
        branches=recognize_source_structure(source, corpus_citation_path=unit),
        deferred_clauses=clauses,
    )
    assert paths == set()
    assert issues == []
    (clause,) = clauses
    assert clause.path == ("2",)
    assert source[clause.start : clause.end] == clause.text
    assert clause.text in {
        "(2) Subject to Section 59-10-1002.2,",
        "(2) Except as provided in Section 59-10-1002.2,",
    }


@pytest.mark.parametrize(
    "other",
    [
        "59",
        "59-10-1002",
        "59-10-1002.20",
        "59-10-1002.2(a)",
        "59-10-1002.2-2",
        "59-10-1002.2a",
        "59-10-1002.2.1",
    ],
)
@pytest.mark.parametrize("change_source", [True, False])
def test_subject_to_requires_the_complete_identity_on_both_sides(other, change_source):
    source = SOURCE.replace("Except as provided in", "Subject to")
    reason = REASON.replace("us-ut/statute/", "Section ")
    if change_source:
        source = source.replace("59-10-1002.2", other)
    else:
        reason = reason.replace("59-10-1002.2", other)
    assert _coverage(reason, source)[1]


@pytest.mark.parametrize(
    "reason",
    [
        "Section 59-10-1002.2 is already encoded.",
        "Cannot be computed until Section 59-10-1002.2 is encoded. It already is.",
        "Cannot be computed until Idaho Code Section 59-10-1002.2 is encoded.",
    ],
)
def test_a_missing_external_utah_dependency_is_required(reason):
    assert _coverage(reason, SOURCE.replace("Except as provided in", "Subject to"))[1]


@pytest.mark.parametrize(
    "change",
    [
        "foreign",
        "self",
        "blocked_by",
        "no_output",
        "fragment",
        "whole",
        "duplicate",
        "background",
        "child",
    ],
)
def test_unproven_section_links_cannot_credit_a_clause(change):
    unit = SECTION
    source = "(1) First.\n" + SOURCE + "\n(3) Last."
    record = {"output": OUTPUT, "reason": REASON}
    if change == "foreign":
        unit = unit.replace("us-ut", "us-id")
        record["output"] = OUTPUT.replace("us-ut", "us-id")
    if change == "self":
        source = source.replace("59-10-1002.2", "59-10-1043")
        record["reason"] = REASON.replace("59-10-1002.2", "59-10-1043")
    if change == "blocked_by":
        record["blocked_by"] = []
    if change == "no_output":
        record["output"] = OUTPUT.split("#")[0]
    if change == "fragment":
        record["output"] = OUTPUT + "#other"
    if change == "whole":
        record["output"] = OUTPUT.replace("/2#", "#")
    if change == "duplicate":
        source += "\n" + SOURCE
    if change == "background":
        source = source.replace("Except as provided in", "See also")
    if change == "child":
        record["output"] = OUTPUT.replace("/2#", "/2/a#")
    clauses = []
    paths, issues = _deferred_coverage(
        {"module": {"deferred_outputs": [record]}},
        corpus_citation_path=unit,
        source_text=source,
        branches=recognize_source_structure(source, corpus_citation_path=unit),
        deferred_clauses=clauses,
    )
    assert not paths and not clauses


def test_saved_candidate_retains_test_obligation_for_a_list_of_sections():
    from dataclasses import replace

    from scripts.replay_us_failure_bundles import load_fixture, replay_case

    case = load_fixture(
        Path(__file__).parent
        / "fixtures/us_replay_benchmark/local-ut-earned-income-credit-e551d1f4"
    )
    one = replay_case(case)
    compound = case.source.replace(
        "1002.2,", "1002.2, Section 59-10-1003, and Section 59-10-1004,", 1
    )
    many = replay_case(replace(case, source=compound))
    assert one["error"] is None and many["error"] is None
    for rule in ("complete-source-unit:deferral", "complete-source-unit:tests"):
        assert rule not in one["rules"]
        assert many["rules"][rule] == 1
