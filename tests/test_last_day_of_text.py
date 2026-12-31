"""A rule ends on the last day that the corpus row states for its text."""

from __future__ import annotations

from datetime import date

import pytest
import yaml

from axiom_encode import dated_rule_join
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness.last_day_of_text import (
    CHECK_NO_LAST_DAY,
    CHECK_OTHER_LAST_DAY,
    TextPeriod,
    last_day_issues,
    text_period,
)
from axiom_encode.harness.proof_validator import validate_rulespec_proofs
from axiom_encode.harness.validator_pipeline import (
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    numeric_value_is_grounded,
)
from tests.test_start_date_basis import (
    PARENT,
    PARENT_BODY,
    SLICE,
    _candidate,
    _row,
    _validator_evidence,
)

UNIT = "us-zz/guidance/agency/yearly-amounts/page-1"
TEXT = "The household receives an allowance of $41 when it pays the expense."
DAYS = {"effective_start": "2026-10-01", "effective_end": "2027-09-30"}
FIRST, LAST = date(2026, 10, 1), date(2027, 9, 30)
YEAR = (FIRST, LAST)
NONE, OTHER = CHECK_NO_LAST_DAY.id, CHECK_OTHER_LAST_DAY.id


def _module(*rules, start="effective_from", end="effective_to") -> str:
    """One rule for each argument, a list of ``(first day, last day)``."""
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {
                    "name": f"allowance_{index}",
                    "kind": "parameter",
                    "dtype": "Money",
                    "unit": "USD",
                    "versions": [
                        {
                            start: str(first),
                            **({end: str(last)} if last else {}),
                            "formula": "41",
                        }
                        for first, last in versions
                    ],
                }
                for index, versions in enumerate(rules)
            ],
        },
        sort_keys=False,
    )


def _found(content: str, metadata=DAYS) -> list[str]:
    return [
        issue.check
        for issue in last_day_issues(
            content, text_period(metadata), corpus_citation_path=UNIT
        )
    ]


# The six encoded pages whose row states both days, by their number of rules.
@pytest.mark.parametrize("rules", [30, 16, 27, 22, 12, 1])
def test_a_page_that_ends_with_its_text_passes(rules):
    assert _found(_module(*[[YEAR]] * rules)) == []


def test_a_version_without_a_last_day_is_refused():
    assert _found(_module([(FIRST, None)])) == [NONE]
    # One open rule among closed ones is enough, and all are listed at once.
    [issue] = last_day_issues(
        _module([YEAR], [(FIRST, None)], [(FIRST, None)]),
        TextPeriod(*YEAR),
        corpus_citation_path=UNIT,
    )
    text = str(issue)
    assert "2 version(s) have no `effective_to`" in text
    assert "`allowance_1` at `versions[0]" in text
    assert "`allowance_2` at `versions[0]" in text
    assert "allowance_0" not in text
    assert " more" not in text
    assert "`effective_to: '2027-09-30'`" in text
    assert issue.expected == "2027-09-30"


@pytest.mark.parametrize(
    "last", ["2027-10-01", "2028-09-30", "2027-09-29", "2026-10-31", "September 2027"]
)
def test_another_last_day_is_refused(last):
    assert _found(_module([(FIRST, last)])) == [OTHER]


def test_the_finding_says_which_day_it_saw():
    [issue] = last_day_issues(
        _module([(FIRST, "2028-09-30")]), TextPeriod(*YEAR), corpus_citation_path=UNIT
    )
    assert (issue.found, issue.expected) == ("2028-09-30", "2027-09-30")


def test_both_faults_are_reported():
    assert _found(_module([(FIRST, None)], [(FIRST, "2028-09-30")])) == [NONE, OTHER]


def test_the_newest_version_ends_with_the_text():
    first_half = (FIRST, "2027-03-31")
    assert _found(_module([first_half, ("2027-04-01", LAST)])) == []
    # The order in the file says nothing.
    assert _found(_module([("2027-04-01", LAST), first_half])) == []
    assert _found(_module([first_half, ("2027-04-01", "2027-08-31")])) == [OTHER]


def test_an_older_version_does_not_go_on_after_the_text():
    assert _found(_module([(FIRST, "2028-09-30"), ("2027-04-01", LAST)])) == [OTHER]


def test_each_rule_is_read_alone():
    assert _found(_module([(FIRST, "2027-03-31")], [YEAR])) == [OTHER]


def test_a_long_list_is_cut():
    [issue] = last_day_issues(
        _module(*[[(FIRST, None)]] * 7), TextPeriod(*YEAR), corpus_citation_path=UNIT
    )
    assert "7 version(s)" in str(issue)
    assert "allowance_4" in str(issue)
    assert "allowance_5" not in str(issue)
    assert "and 2 more" in str(issue)


def test_an_older_version_that_the_page_prints_again():
    before = ("2025-10-01", "2026-09-30")
    assert _found(_module([before, YEAR])) == []
    assert _found(_module([before])) == []
    # It may have run for one day only.
    assert _found(_module([("2025-10-01", "2025-10-01"), YEAR])) == []
    # An open older version answers again when the new one ends.
    assert _found(_module([("2025-10-01", None), YEAR])) == [NONE]
    # A last day on the first day of the text is a day of the text.
    assert _found(_module([("2025-10-01", FIRST)])) == [OTHER]


def test_a_version_that_ends_before_it_starts_is_no_older_amount():
    # A slip in the year: 2026-09-30 for 2027-09-30.
    assert _found(_module([(FIRST, "2026-09-30")])) == [OTHER]
    assert _found(_module([YEAR, ("2027-04-01", "2026-09-30")])) == [OTHER]


def test_every_version_of_the_newest_start_is_read():
    assert _found(_module([YEAR, (FIRST, "2026-12-31")])) == [OTHER]
    assert _found(_module([(FIRST, "2026-12-31"), YEAR])) == [OTHER]


def test_two_rules_of_one_name_are_read_alone():
    payload = yaml.safe_load(_module([(FIRST, "2027-03-31")], [("2027-04-01", LAST)]))
    for rule in payload["rules"]:
        rule["name"] = "allowance"
    assert _found(yaml.safe_dump(payload)) == [OTHER]


def test_the_engine_names_of_the_days_are_read():
    assert _found(_module([YEAR], start="from", end="to")) == []
    assert _found(_module([(FIRST, None)], start="from")) == [NONE]


@pytest.mark.parametrize(
    "metadata",
    [
        None,
        {},
        # A plan for one year states no first day of its text.
        {"effective_end": "2027-09-30", "document_subtype": "state_plan"},
        {"effective_start": "2026-10-01"},
        {**DAYS, "effective_end": ""},
        {**DAYS, "effective_end": "September 30, 2027"},
        {**DAYS, "effective_end": "2027-9-30"},
        {**DAYS, "effective_end": "20270930"},
        {**DAYS, "effective_end": "2026-09-30"},
        {**DAYS, "effective_start": 20261001},
    ],
)
def test_a_row_without_two_readable_days_asks_for_nothing(metadata):
    assert text_period(metadata) is None
    assert _found(_module([(FIRST, None)]), metadata) == []


def test_a_text_of_one_day_has_a_period():
    day = {"effective_start": "2026-10-01", "effective_end": "2026-10-01"}
    assert text_period(day) == TextPeriod(FIRST, FIRST)


# --------------------------------------------------------------------------
# The route from the corpus row to the finding
# --------------------------------------------------------------------------


def _gate(content: str, evidence, citation=UNIT, text=TEXT) -> list[str]:
    issues = sc.analyze_complete_source_unit(
        content,
        text,
        corpus_citation_path=citation,
        test_cases=[],
        extract_numeric_occurrences=extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        start_date_evidence=evidence,
    ).issues
    return [issue.check for issue in issues if issue.check in (NONE, OTHER)]


def test_the_gate_reads_the_row_of_a_new_candidate(tmp_path):
    row = _row(UNIT, body=TEXT, metadata=DAYS)
    _release, _attestation, body, evidence = _candidate(tmp_path, [row], UNIT)
    assert evidence.text_period == TextPeriod(*YEAR)
    assert _gate(_module([YEAR]), evidence, text=body) == []
    assert _gate(_module([(FIRST, None)]), evidence, text=body) == [NONE]
    assert _gate(_module([(FIRST, "2028-09-30")]), evidence, text=body) == [OTHER]


def test_the_gate_says_nothing_about_a_row_without_the_days(tmp_path):
    row = _row(UNIT, body=TEXT, metadata={"effective_start": "2026-10-01"})
    _release, _attestation, body, evidence = _candidate(tmp_path, [row], UNIT)
    assert evidence.text_period is None
    assert _gate(_module([(FIRST, None)]), evidence, text=body) == []


def test_a_part_of_a_row_takes_the_days_of_that_row(tmp_path):
    row = _row(PARENT, body=PARENT_BODY, metadata=DAYS)
    _release, _attestation, body, evidence = _candidate(tmp_path, [row], SLICE)
    assert _gate(_module([(FIRST, None)]), evidence, SLICE, body) == [NONE]


def test_a_unit_whose_start_comes_from_history_notes_is_read_too(tmp_path, monkeypatch):
    monkeypatch.setattr(sc, "as_at_start_issues", lambda *_args, **_kwargs: [])
    row = _row(UNIT, body=TEXT, metadata=DAYS)
    _release, _attestation, body, evidence = _candidate(tmp_path, [row], UNIT)
    issues = sc.analyze_complete_source_unit(
        _module([(FIRST, None)]),
        body,
        corpus_citation_path=UNIT,
        test_cases=[],
        extract_numeric_occurrences=extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        start_date_evidence=evidence,
        history_notes=object(),
    ).issues
    assert NONE in [issue.check for issue in issues]


def test_a_unit_made_of_its_children_takes_the_days_of_its_own_row(tmp_path):
    rows = [
        {**_row(PARENT, body=None, metadata=DAYS), "body": None},
        _row(PARENT + "/1", body=PARENT_BODY, metadata=DAYS),
    ]
    _release, _attestation, _body, evidence = _candidate(tmp_path, rows, PARENT)
    assert evidence.text_period == TextPeriod(*YEAR)


def test_an_existing_module_is_not_held_to_the_days(tmp_path):
    from pathlib import Path
    from types import SimpleNamespace

    from axiom_encode.harness import validator_pipeline as vp

    row = _row(UNIT, body=TEXT, metadata=DAYS)
    release, attestation, body, _evidence = _candidate(tmp_path, [row], UNIT)
    unit = SimpleNamespace(source_attestation=attestation, requested=UNIT)
    candidate = _validator_evidence(release, unit)
    existing = vp.ValidatorPipeline(
        Path("/tmp/rulespec-us/us-zz"),
        Path("/tmp/unused"),
        enable_oracles=False,
        local_corpus_release=release,
        require_complete_source_unit=True,
    )._complete_source_start_date_evidence(UNIT)
    # Both know the days: an end that the row states is right in both.
    assert candidate.text_period == existing.text_period == TextPeriod(*YEAR)
    still_open = _module([(FIRST, None)])
    assert _gate(still_open, candidate, text=body) == [NONE]
    assert _gate(still_open, existing, text=body) == []


# --------------------------------------------------------------------------
# What else reads a last day
# --------------------------------------------------------------------------


def test_a_last_day_that_only_the_row_states_needs_no_proof():
    """The text prints no last day, so no excerpt can support it; none is asked."""
    payload = yaml.safe_load(_module([YEAR]))
    payload["rules"][0]["source"] = UNIT
    payload["rules"][0]["metadata"] = {
        "proof": {
            "atoms": [
                {
                    "path": "versions[0].formula",
                    "kind": "amount",
                    "source": {
                        "corpus_citation_path": UNIT,
                        "excerpt": "an allowance of $41",
                    },
                }
            ]
        }
    }
    results = []
    for last in (str(LAST), None):
        if last is None:
            del payload["rules"][0]["versions"][0]["effective_to"]
        results.append(
            validate_rulespec_proofs(
                yaml.safe_dump(payload, sort_keys=False),
                require_policy_proofs=True,
                source_texts={UNIT: TEXT},
            ).issues
        )
    assert results[0] == results[1] == []


def test_a_replacement_is_not_told_to_keep_the_open_end(tmp_path):
    """The prompt says to add no end to a carried version. For such a row it lists
    none, because ``effective_start`` is a stated date and bars every carry."""
    old = sde.ReplacedModule("us-zz/policies/a.yaml", _module([("2025-10-01", None)]))
    offered = {}
    for name, metadata in (("dated", DAYS), ("silent", {})):
        root = tmp_path / name
        root.mkdir()
        release, attestation, body, _evidence = _candidate(
            root, [_row(UNIT, body=TEXT, metadata=metadata)], UNIT
        )
        evidence = sde.candidate_start_date_evidence(
            UNIT, {"source_attestation": attestation}, release, replaced_module=old
        )
        offered[name] = sde.offered_carried_starts(evidence, body)
    assert offered["dated"] == ()
    # The same module over a row without days is offered, so the row decides it.
    assert [end for *_, end in offered["silent"]] == [None]


def test_a_rule_that_a_dated_series_carries_forward():
    """The series wants no last day for it, and this check wants one."""
    second = (date(2027, 10, 1), date(2028, 9, 30))

    def pages(cost_ends):
        first = yaml.safe_load(_module([YEAR], [(FIRST, LAST if cost_ends else None)]))
        first["rules"][1]["name"] = "cost"
        return {
            "us-zz:policies/one": first,
            "us-zz:policies/two": yaml.safe_load(_module([second])),
        }

    series = dated_rule_join.parse_series(
        {
            "format": dated_rule_join.SERIES_FORMAT,
            "series": [
                {
                    "id": "yearly",
                    "periods": [
                        {
                            "from": str(FIRST),
                            "to": str(LAST),
                            "source": "page 1",
                            "modules": ["us-zz:policies/one"],
                            "carried_forward": {"cost": "Page 2 doesn't print it."},
                        },
                        {
                            "from": str(second[0]),
                            "to": str(second[1]),
                            "source": "page 2",
                            "modules": ["us-zz:policies/two"],
                        },
                    ],
                }
            ],
        }
    )
    carried = pages(cost_ends=False)
    dated_rule_join.join_dated_rules(series, list(carried), carried)
    assert _found(yaml.safe_dump(carried["us-zz:policies/one"])) == [NONE]

    ended = pages(cost_ends=True)
    assert _found(yaml.safe_dump(ended["us-zz:policies/one"])) == []
    with pytest.raises(dated_rule_join.DatedRuleJoinError, match="has an end date"):
        dated_rule_join.join_dated_rules(series, list(ended), ended)
