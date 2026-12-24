"""A pair from an ended version counts only while the last version keeps its effect.

Made-up law and rules (#2840). A rule that drops an exception in its last
version passed on a pair of cases from the version before.
"""

from __future__ import annotations

import pytest
import yaml

from scripts.replay_us_failure_bundles import ReplayCase, replay_case

CITATION = "us/statute/7/9999/a"
MODULE = "us:statutes/7/9999/a"
LAW = (
    "A resident is entitled to the supplement unless the resident is confined "
    "to a public institution."
)
CONFINED = "is_confined_to_public_institution"
RIGHT = f"if {CONFINED}: false else: is_resident"
SECOND = "2026-01-01"


def _findings(rules, cases, source=LAW, numbers=()):
    """The exception-pair findings; a rule is name -> (dtype, [(start, formula, quote)])."""

    names = sorted({name for _day, facts, _out in cases for name in facts})
    module = {
        "format": "rulespec/v1",
        "module": {
            "summary": "Made-up law.",
            "source_verification": {"corpus_citation_path": CITATION},
        },
        "inputs": [
            {
                "name": name,
                "entity": "Person",
                "dtype": "Money" if name in numbers else "Boolean",
                "period": "Year",
            }
            for name in names
        ],
        "rules": [
            {
                "name": name,
                "kind": "derived",
                "entity": "Person",
                "dtype": dtype,
                "period": "Year",
                "source": CITATION,
                "metadata": {
                    "proof": {
                        "atoms": [
                            {
                                "path": f"versions[{index}].formula",
                                "kind": "formula",
                                "source": {
                                    "corpus_citation_path": CITATION,
                                    "excerpt": quote,
                                },
                            }
                            for index, (_start, _formula, quote) in enumerate(versions)
                        ]
                    }
                },
                "versions": [
                    {"effective_from": start, "formula": formula}
                    for start, formula, _quote in versions
                ],
            }
            for name, (dtype, versions) in rules.items()
        ],
    }
    truth = {True: "holds", False: "not_holds"}
    tests = [
        {
            "name": f"case_{index}",
            "period": day,
            "input": {f"{MODULE}#input.{name}": v for name, v in facts.items()},
            "output": {
                f"{MODULE}#{name}": truth[v] if isinstance(v, bool) else v
                for name, v in out.items()
            },
        }
        for index, (day, facts, out) in enumerate(cases)
    ]
    report = replay_case(
        ReplayCase(
            case_id="made-up",
            run_id="made-up",
            citation=CITATION,
            module_path="statutes/7/9999/a.yaml",
            candidate=yaml.safe_dump(module, sort_keys=False),
            tests=yaml.safe_dump(tests, sort_keys=False),
            source=source,
            source_metadata=None,
            policy_prefix="us",
        )
    )
    assert report["error"] is None
    return [i for i in report["issues"] if "paired positive/blocking" in i]


def _pair(day, output="entitled", values=(True, False)):
    return [
        (day, {"is_resident": True, CONFINED: confined}, {output: value})
        for confined, value in zip((False, True), values, strict=True)
    ]


def _rule(second, quote=LAW):
    return {
        "entitled": ("Judgment", [("2020-01-01", RIGHT, LAW), (SECOND, second, quote)])
    }


WRONG = pytest.mark.parametrize(
    "second",
    [
        "is_resident",
        "true",
        f"is_resident or {CONFINED}",
        f"if {CONFINED}: is_resident else: false",
    ],
)


@WRONG
def test_a_dropped_or_reversed_exception_is_refused(second):
    (finding,) = _findings(_rule(second), _pair("2021"))
    assert f"switches `{CONFINED}` lies in an ended version" in finding
    assert f"the version from {SECOND}" in finding


@pytest.mark.parametrize(
    "second", [RIGHT, f"is_resident and not {CONFINED}", f"not {CONFINED}"]
)
def test_an_old_pair_counts_while_the_last_version_keeps_the_exception(second):
    assert _findings(_rule(second), _pair("2021")) == []


def test_a_pair_in_the_last_version_counts():
    assert _findings(_rule(RIGHT), _pair("2026")) == []
    # The first version may have lacked the exception.
    rule = {
        "entitled": (
            "Judgment",
            [("2020-01-01", "is_resident", LAW), (SECOND, RIGHT, LAW)],
        )
    }
    assert _findings(rule, _pair("2026")) == []


def test_a_last_version_that_quotes_another_sentence_leaves_the_old_pair():
    other = "From 2026 every resident is entitled to the supplement."
    source = f"{LAW}\n\n{other}"
    assert _findings(_rule("is_resident", other), _pair("2021"), source) == []
    # Part of the same sentence is the same sentence.
    part = "A resident is entitled to the supplement"
    assert _findings(_rule("is_resident", part), _pair("2021"))


@pytest.mark.parametrize(
    ("second", "refused"),
    [("false", True), (CONFINED, False), (f"not {CONFINED}", True)],
)
def test_a_helper_that_drops_the_exception_is_refused(second, refused):
    helper = "confined_to_public_institution_bar"
    rules = {
        helper: ("Judgment", [("2020-01-01", CONFINED, LAW), (SECOND, second, LAW)]),
        "entitled": (
            "Judgment",
            [("2020-01-01", f"is_resident and not {helper}", LAW)],
        ),
    }
    cases = [
        (day, facts, {**out, helper: facts[CONFINED]})
        for day, facts, out in _pair("2021")
    ]
    assert bool(_findings(rules, cases)) is refused


@pytest.mark.parametrize(
    ("second", "refused"),
    [
        (f"if {CONFINED}: 0 else: 60", False),
        (f"if {CONFINED}: 60 else: 60", True),
        (f"if {CONFINED}: 60 else: 0", True),
        ("60", True),
    ],
)
def test_an_amount_keeps_its_exception(second, refused):
    rules = {
        "supplement": (
            "Money",
            [("2020-01-01", f"if {CONFINED}: 0 else: 50", LAW), (SECOND, second, LAW)],
        )
    }
    cases = _pair("2021", "supplement", (50, 0))
    assert bool(_findings(rules, cases)) is refused


LIMIT = "A person is entitled to the supplement unless the income of the person exceeds $1,000."


@pytest.mark.parametrize(
    ("second", "refused"),
    [("not (income > 1200)", False), ("true", True), ("income > 1200", True)],
)
def test_a_new_limit_keeps_the_pair_at_the_old_limit(second, refused):
    rules = {
        "entitled": (
            "Judgment",
            [("2020-01-01", "not (income > 1000)", LIMIT), (SECOND, second, LIMIT)],
        )
    }
    cases = [
        ("2021", {"income": income}, {"entitled": income <= 1000})
        for income in (1000, 1001)
    ]
    findings = _findings(rules, cases, LIMIT, numbers=("income",))
    assert bool(findings) is refused
