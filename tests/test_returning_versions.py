"""A rule must not answer with an older version after a later one has ended.

Every rule here is made up. The days are read as the engine reads them:
``tests/test_derived_version_coverage.py`` runs the engine on such a rule.
"""

from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import validator_pipeline as vp


def _versions(*dates, short=False, table=False):
    """One version for each ``(first day, last day or None)``."""
    first, last = ("from", "to") if short else ("effective_from", "effective_to")
    versions = []
    for number, (start, end) in enumerate(dates, start=1):
        value = {"values": {1: number, 2: number}} if table else {"formula": number}
        versions.append({first: start, **({last: end} if end else {}), **value})
    return versions


def _module(*rules):
    """Each rule is ``(name, kind, versions)``."""
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "rules": [
                {"name": name, "kind": kind, "versions": versions}
                for name, kind, versions in rules
            ],
        }
    )


def _issues(*dates, **form):
    return vp.find_returning_version_issues(
        _module(("amount", "parameter", _versions(*dates, **form)))
    )


# (older version, first day on which it answers again, version that ended, its last day)
RETURNS = {
    "the newest version ends": (
        [("2024-10-01", None), ("2025-10-01", "2026-09-30")],
        ("2024-10-01", "2026-10-01", "2025-10-01", "2026-09-30"),
    ),
    "a gap before a later version": (
        [("2024-10-01", None), ("2025-10-01", "2026-09-30"), ("2027-01-01", None)],
        ("2024-10-01", "2026-10-01", "2025-10-01", "2026-09-30"),
    ),
    "the older version ends later": (
        [("2024-10-01", "2027-12-31"), ("2025-10-01", "2026-09-30")],
        ("2024-10-01", "2026-10-01", "2025-10-01", "2026-09-30"),
    ),
    "only the oldest of three is open": (
        [
            ("2023-10-01", None),
            ("2024-10-01", "2025-09-30"),
            ("2025-10-01", "2026-09-30"),
        ],
        ("2023-10-01", "2026-10-01", "2025-10-01", "2026-09-30"),
    ),
    "two older versions are open": (
        [("2023-10-01", None), ("2024-10-01", None), ("2025-10-01", "2026-09-30")],
        ("2024-10-01", "2026-10-01", "2025-10-01", "2026-09-30"),
    ),
    "two versions start on the same day": (
        [("2025-10-01", None), ("2025-10-01", "2026-09-30")],
        ("2025-10-01", "2026-10-01", "2025-10-01", "2026-09-30"),
    ),
    "the end is in the middle of a month": (
        [("2024-10-01", None), ("2025-10-01", "2026-02-14")],
        ("2024-10-01", "2026-02-15", "2025-10-01", "2026-02-14"),
    ),
}


@pytest.mark.parametrize("table", [False, True], ids=["formula", "table"])
@pytest.mark.parametrize("short", [False, True], ids=["effective_to", "to"])
@pytest.mark.parametrize(("dates", "named"), RETURNS.values(), ids=RETURNS)
def test_the_older_version_is_named_with_its_first_day(dates, named, short, table):
    older, first_day, ended, last_day = named
    [issue] = _issues(*dates, short=short, table=table)
    assert issue == (
        f"[rulespec:version] Rule `amount`: the version from {older} is in force "
        f"again on {first_day}, after the version from {ended} ended on {last_day}. "
        "End every version of the rule, or none of them."
    )
    assert issue.check == "rulespec:version/older-returns"
    assert issue.subject.rule == "amount"


@pytest.mark.parametrize(
    "dates",
    [
        # The older version ends and the newest is open.
        [("2024-10-01", "2025-09-30"), ("2025-10-01", None)],
        # Every version ends.
        [("2024-10-01", "2025-09-30"), ("2025-10-01", "2026-09-30")],
        # None ends.
        [("2024-10-01", None), ("2025-10-01", None)],
        # An open version behind an ended one that the next follows at once.
        [
            ("2006-01-01", None),
            ("2008-01-01", "2024-12-31"),
            ("2025-01-01", None),
        ],
        # A gap on purpose: no version holds July 2025.
        [("0001-01-01", "2025-06-30"), ("2025-08-01", None)],
        # An exception ends, and a version of its own states the older value.
        [("2024-10-01", None), ("2025-10-01", "2026-09-30"), ("2026-10-01", None)],
        [("2025-10-01", "2026-09-30")],
        [("2025-10-01", None)],
    ],
)
@pytest.mark.parametrize("short", [False, True], ids=["effective_to", "to"])
def test_no_older_version_answers(dates, short):
    assert _issues(*dates, short=short) == []


def test_the_order_in_the_file_does_not_matter():
    dates, _named = RETURNS["the newest version ends"]
    assert _issues(*reversed(dates)) == _issues(*dates)


def test_each_rule_is_named_once_and_derived_rules_too():
    dates = [
        ("2017-10-01", None),
        ("2018-10-01", "2019-09-30"),
        ("2020-10-01", "2021-09-30"),
    ]
    issues = vp.find_returning_version_issues(
        _module(
            ("allowance", "derived", _versions(*dates)),
            ("allowance_with_heat", "parameter", _versions(*dates)),
            ("other", "parameter", _versions(("2017-10-01", None))),
        )
    )
    assert [issue.subject.rule for issue in issues] == [
        "allowance",
        "allowance_with_heat",
    ]
    assert all("is in force again on 2019-10-01" in issue for issue in issues)


def test_entries_with_one_name_are_one_rule():
    old = ("amount", "parameter", _versions(("2024-10-01", None)))
    new = ("amount", "parameter", _versions(("2025-10-01", "2026-09-30")))
    [issue] = vp.find_returning_version_issues(_module(old, new))
    assert "the version from 2024-10-01 is in force again on 2026-10-01" in issue
    other = ("another", *new[1:])
    assert vp.find_returning_version_issues(_module(old, other)) == []


@pytest.mark.parametrize(
    "content",
    [
        "",
        "- a list",
        "rules: none",
        "rules: [text, {name: a}, {name: b, versions: text}]",
        # Another check names a date that can't be read.
        "rules: [{name: a, versions: [{effective_from: soon}, {to: '2026-09-30'}]}]",
    ],
)
def test_what_has_no_dated_versions_is_left_alone(content):
    assert vp.find_returning_version_issues(content) == []


def test_the_ci_step_refuses_the_rule(tmp_path, monkeypatch):
    """The real step; only the engine is a stand-in that accepts every file."""
    monkeypatch.setattr(
        vp.ValidatorPipeline,
        "_compile_rulespec_to_artifact",
        lambda *_: (SimpleNamespace(returncode=0, stdout="", stderr=""), {}),
    )
    root = tmp_path / "rulespec-us" / "us-zz"
    rules_file = root / "policies/snap/page-1.yaml"
    rules_file.parent.mkdir(parents=True)
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=root,
        axiom_rules_path=tmp_path / "nonexistent-engine",
        local_corpus_release=None,
        enable_oracles=False,
    )

    def findings(*dates):
        rules_file.write_text(_module(("amount", "parameter", _versions(*dates))))
        issues = pipeline._run_rulespec_ci_impl(rules_file).issues
        checks = [getattr(issue, "check", None) for issue in issues]
        return checks.count("rulespec:version/older-returns")

    dates, _named = RETURNS["the newest version ends"]
    assert findings(*dates) == 1
    assert findings(("2024-10-01", "2025-09-30"), dates[1]) == 0


def test_the_next_try_is_told_what_to_do():
    dates, _named = RETURNS["the newest version ends"]
    [issue] = _issues(*dates)
    feedback = evals._format_validation_retry_feedback([issue])
    assert issue in feedback
    assert "state it in a version of its own from that day" in feedback
