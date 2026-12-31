"""A rule ends on the last day that the corpus row states for its text."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest
import yaml

from axiom_encode import dated_rule_join
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import start_date_evidence as sde
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.last_day_of_text import (
    CHECK_NO_LAST_DAY,
    CHECK_OTHER_LAST_DAY,
    TextPeriod,
    carried_forward_rules,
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
    assert _found(_module([("2025-10-01", "2025-10-01")])) == []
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


# --------------------------------------------------------------------------
# A rule that a dated series carries forward
# --------------------------------------------------------------------------

NEXT = (date(2027, 10, 1), date(2028, 9, 30))
THIS, LATER = "us-zz:policies/one", "us-zz:policies/two"


def _series(*, carried=None, first=None, second=None, other=None) -> dict:
    """The file of a repository: two years, and in the first one a carried rule."""

    def period(days, modules, **more):
        return {
            "from": str(days[0]),
            "to": str(days[1]),
            "source": "a page",
            "modules": modules,
            **more,
        }

    reasons = {"cost": "The next page doesn't print it."}
    periods = [
        period(YEAR, [THIS], carried_forward=reasons if carried is None else carried)
        | (first or {}),
        period(NEXT, [LATER]) | (second or {}),
    ]
    return {
        "format": dated_rule_join.SERIES_FORMAT,
        "series": [{"id": "yearly", "periods": periods}, *(other or ())],
    }


def _pages(*cost) -> dict:
    """The modules of the two years. The first one has an ended rule and ``cost``."""

    first = yaml.safe_load(_module([YEAR], list(cost)))
    first["rules"][1]["name"] = "cost"
    return {THIS: first, LATER: yaml.safe_load(_module([NEXT]))}


def _checked(
    tmp_path,
    content,
    *,
    series=None,
    raw=None,
    place="policies/one.yaml",
    jurisdiction="us-zz",
    predecessor=None,
):
    """The two checks on a new candidate in a checkout with this file of series."""

    checkout = tmp_path / "rulespec-us"
    file = checkout / jurisdiction / place
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(content)
    path = checkout / dated_rule_join.SERIES_PATH
    path.parent.mkdir(exist_ok=True)
    if raw is not None or series is not None:
        path.write_text(json.dumps(series) if raw is None else raw)
    return _pipeline_checks(tmp_path, checkout / jurisdiction, file, predecessor)


def _pipeline_checks(tmp_path, root, file, predecessor=None):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    row = _row(UNIT, body=TEXT, metadata=DAYS)
    release, attestation, _body, _evidence = _candidate(corpus, [row], UNIT)
    pipeline = vp.ValidatorPipeline(
        root,
        Path("/tmp/unused"),
        enable_oracles=False,
        local_corpus_release=release,
        source_metadata={"source_attestation": attestation},
        source_citation_path=UNIT,
        require_complete_source_unit=True,
        repair_predecessor_rulespec=predecessor,
    )
    analysis = pipeline._complete_source_unit_analysis(
        file.read_text(),
        validation_source_texts={UNIT: TEXT},
        test_cases=[],
        rules_file=file,
    )
    return [issue.check for issue in analysis.issues if issue.check in (NONE, OTHER)]


OPEN_COST = _pages((FIRST, None))


def test_the_join_and_the_check_agree_on_a_carried_rule(tmp_path):
    """The join wants the listed rule open, and the check lets it be open."""

    series = dated_rule_join.parse_series(_series())
    dated_rule_join.join_dated_rules(series, list(OPEN_COST), OPEN_COST)
    content = yaml.safe_dump(OPEN_COST[THIS])
    assert _checked(tmp_path, content, series=_series()) == []

    ended = _pages(YEAR)
    assert _found(yaml.safe_dump(ended[THIS])) == []
    with pytest.raises(dated_rule_join.DatedRuleJoinError, match="has an end date"):
        dated_rule_join.join_dated_rules(series, list(ended), ended)


def test_an_earlier_version_of_a_carried_rule_ends(tmp_path):
    earlier = (date(2025, 10, 1), date(2026, 9, 30))
    content = yaml.safe_dump(_pages(earlier, (FIRST, None))[THIS])
    assert _checked(tmp_path, content, series=_series()) == []


def test_a_carried_rule_may_change_within_the_year(tmp_path):
    """The amount changed in April. Only the last version goes on."""

    split = _pages((FIRST, "2027-03-31"), ("2027-04-01", None))
    series = dated_rule_join.parse_series(_series())
    dated_rule_join.join_dated_rules(series, list(split), split)
    assert _checked(tmp_path, yaml.safe_dump(split[THIS]), series=_series()) == []


def test_an_open_newest_version_gives_one_finding():
    split = _module([(FIRST, "2027-03-31"), ("2027-04-01", None)])
    assert _found(split) == [NONE]


@pytest.mark.parametrize(
    "late", [("2027-10-01", LAST), ("2027-11-01", "2027-10-15"), ("2027-11-01", None)]
)
def test_a_version_after_the_text_does_not_hide_an_earlier_end(late):
    assert OTHER in _found(_module([(FIRST, "2027-03-31"), late]))
    assert OTHER in _found(_module([late, (FIRST, "2027-03-31")]))


def test_an_ended_old_amount_does_not_hide_a_wrong_end():
    versions = [("2025-10-01", "2027-03-31"), ("2026-01-01", "2026-09-30")]
    assert _found(_module(versions)) == [OTHER]
    assert _found(_module(versions[::-1])) == [OTHER]


def test_a_lone_version_after_the_text_is_refused():
    assert _found(_module([("2027-11-01", "2027-08-01")])) == [OTHER]


def test_the_series_of_a_national_module(tmp_path):
    content = yaml.safe_dump(OPEN_COST[THIS])
    named = _series(first={"modules": ["us:policies/one"]})
    assert _checked(tmp_path, content, series=named, jurisdiction="us") == []
    again = tmp_path / "again"
    again.mkdir()
    assert _checked(again, content, series=_series(), jurisdiction="us") == [NONE]


REPAIRS = [
    # The repair leaves the open version, or a wrong end, as the signed module has it.
    ([(FIRST, None)], [(FIRST, None)], []),
    ([(FIRST, "2027-03-31")], [(FIRST, "2027-03-31")], []),
    # It changes the start or the end, or adds a version.
    (
        [("2025-10-01", "2026-09-30"), (FIRST, None)],
        [("2025-10-01", "2026-09-30"), ("2026-11-01", None)],
        [NONE],
    ),
    ([(FIRST, None)], [("2026-11-01", None)], [NONE]),
    ([YEAR], [(FIRST, None)], [NONE]),
    ([(FIRST, None)], [(FIRST, "2027-03-31")], [OTHER]),
    ([(FIRST, None)], [(FIRST, "2027-03-31"), ("2027-04-01", None)], [NONE]),
    ([(FIRST, None)], [(FIRST, None), ("2027-04-01", None)], [NONE]),
    ([(FIRST, None)], [YEAR], []),
    (None, [(FIRST, None)], [NONE]),
]


@pytest.mark.parametrize("signed, repaired, found", REPAIRS)
def test_a_reviewed_repair_answers_for_what_it_changes(
    tmp_path, signed, repaired, found
):
    before = None if signed is None else _module(signed)
    checks = _checked(tmp_path, _module(repaired), predecessor=before)
    assert checks == found


def test_a_rule_that_a_repair_adds_is_read(tmp_path):
    signed = _module([(FIRST, None)])
    assert _checked(
        tmp_path, _module([(FIRST, None)], [(FIRST, None)]), predecessor=signed
    ) == [NONE]


def test_a_late_version_with_another_end_is_refused_beside_a_right_one():
    assert _found(_module([YEAR, ("2027-11-01", "2027-08-01")])) == [OTHER]


@pytest.mark.parametrize(
    "series",
    [
        None,
        # The name is not listed, or it is listed for another period or module.
        _series(carried={}),
        _series(carried={"allowance_0": "Another rule."}),
        _series(
            first={"modules": ["us-zz:policies/other"]},
        ),
        _series(first={"modules": ["us-yy:policies/one"]}),
        _series(first={"modules": ["us-zz:policies/one-more"]}),
        _series(
            carried={},
            other=[
                {
                    "id": "another",
                    "periods": _series(first={"modules": ["us-zz:policies/three"]})[
                        "series"
                    ][0]["periods"][:1]
                    + _series(second={"modules": ["us-zz:policies/four"]})["series"][0][
                        "periods"
                    ][1:],
                }
            ],
        ),
        # The period ends on another day than the text.
        _series(
            first={"to": "2027-08-31"},
            second={"from": "2027-09-01"},
        ),
        _series(
            first={"to": "2027-10-31"},
            second={"from": "2027-11-01"},
        ),
        # The file is not valid as a whole.
        _series(carried={"cost": ""}),
        _series(second={"carried_forward": {"later": "Nothing follows."}}),
        _series() | {"format": "rulespec-dated-rule-series/v0"},
        _series(second={"from": "2027-10-02"}),
    ],
)
def test_a_rule_that_the_series_does_not_carry_is_refused(tmp_path, series):
    content = yaml.safe_dump(OPEN_COST[THIS])
    assert _checked(tmp_path, content, series=series) == [NONE]


@pytest.mark.parametrize("raw", ["", "{", "[]", "null", '{"series": []}'])
def test_a_file_that_cannot_be_read_carries_nothing(tmp_path, raw):
    content = yaml.safe_dump(OPEN_COST[THIS])
    assert _checked(tmp_path, content, raw=raw) == [NONE]


def test_bytes_that_are_no_text_carry_nothing(tmp_path):
    path = tmp_path / dated_rule_join.SERIES_PATH
    path.parent.mkdir()
    path.write_bytes(b"\xff\xfe")
    assert carried_forward_rules(tmp_path, THIS, LAST) == frozenset()


def test_a_linked_file_carries_nothing(tmp_path):
    checkout, real = tmp_path / "rulespec-us", tmp_path / "real.json"
    real.write_text(json.dumps(_series()))
    path = checkout / dated_rule_join.SERIES_PATH
    path.parent.mkdir(parents=True)
    path.symlink_to(real)
    assert carried_forward_rules(checkout, THIS, LAST) == frozenset()
    path.unlink()
    path.write_text(json.dumps(_series()))
    assert carried_forward_rules(checkout, THIS, LAST) == {"cost"}
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / ".axiom").symlink_to(checkout / ".axiom")
    assert carried_forward_rules(linked, THIS, LAST) == frozenset()


def test_only_the_listed_rule_may_be_open(tmp_path):
    page = yaml.safe_load(_module([(FIRST, None)], [(FIRST, None)]))
    page["rules"][1]["name"] = "cost"
    assert _checked(tmp_path, yaml.safe_dump(page), series=_series()) == [NONE]


def test_the_listed_rule_in_another_module_is_refused(tmp_path):
    content = yaml.safe_dump(OPEN_COST[THIS])
    found = _checked(tmp_path, content, series=_series(), place="policies/two.yaml")
    assert found == [NONE]


def test_the_series_of_another_repository_carries_nothing(tmp_path):
    """The file lists the rule, but it stands beside another repository's modules."""

    other = tmp_path / "other" / "rulespec-us"
    path = other / dated_rule_join.SERIES_PATH
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(_series()))
    (other / "us-zz").mkdir()
    content = yaml.safe_dump(OPEN_COST[THIS])
    assert _checked(tmp_path, content) == [NONE]
    # Validated with that repository as the root, the module isn't one of its files.
    file = tmp_path / "rulespec-us/us-zz/policies/one.yaml"
    again = tmp_path / "again"
    again.mkdir()
    assert _pipeline_checks(again, other / "us-zz", file) == [NONE]


CARRIED = frozenset({"cost"})


def _found_carried(content, last=LAST):
    return [
        issue.check
        for issue in last_day_issues(
            content,
            TextPeriod(FIRST, last),
            corpus_citation_path=UNIT,
            carried_forward=CARRIED,
        )
    ]


@pytest.mark.parametrize(
    "versions",
    [
        # An older version is open, alone or beside the newest one.
        [("2025-10-01", None), YEAR],
        [("2025-10-01", None), (FIRST, None)],
        [(FIRST, None), (FIRST, None)],
        [YEAR, (FIRST, None)],
        [(FIRST, None), ("2025-10-01", None)],
        # It begins after the text.
        [("2027-10-01", None)],
        [("next year", None)],
        [("2025-10-01", "2026-09-30"), ("next year", None)],
    ],
)
def test_only_the_newest_version_of_the_listed_rule_may_be_open(versions):
    assert NONE in _found_carried(yaml.safe_dump(_pages(*versions)[THIS]))


def test_an_earlier_version_of_the_listed_rule_is_still_read():
    late = [("2025-10-01", "2028-09-30"), (FIRST, None)]
    assert _found_carried(yaml.safe_dump(_pages(*late)[THIS])) == [OTHER]


def test_two_rules_of_the_listed_name_are_refused():
    page = yaml.safe_load(_module([(FIRST, None)], [YEAR]))
    for rule in page["rules"]:
        rule["name"] = "cost"
    assert _found_carried(yaml.safe_dump(page)) == [NONE]


def test_a_listed_rule_may_begin_on_the_last_day():
    split = [(FIRST, "2027-09-29"), (LAST, None)]
    assert _found_carried(yaml.safe_dump(_pages(*split)[THIS])) == []


def test_a_file_nested_too_deep_carries_nothing(tmp_path):
    path = tmp_path / dated_rule_join.SERIES_PATH
    path.parent.mkdir()
    path.write_text("[" * 200_000)
    assert carried_forward_rules(tmp_path, THIS, LAST) == frozenset()


def test_a_listed_rule_may_also_end():
    assert _found_carried(yaml.safe_dump(_pages(YEAR)[THIS])) == []


def test_an_existing_module_reads_no_series(monkeypatch):
    monkeypatch.setattr(vp, "carried_forward_rules", lambda *_: pytest.fail("read"))
    pipeline = object.__new__(vp.ValidatorPipeline)
    evidence = sde.StartDateEvidence(None, None, (), text_period=TextPeriod(*YEAR))
    assert not evidence.basis_rule
    for given in (evidence, None):
        found = pipeline._complete_source_carried_forward(Path("one.yaml"), given)
        assert found == frozenset()
