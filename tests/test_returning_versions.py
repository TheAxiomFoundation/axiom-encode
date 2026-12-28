"""A rule must not answer with an earlier version after a later one has ended.

Every rule here is made up. The engine says which versions a rule has, and from when to
when. So the tests with ``real_engine`` go through the step that compiles a file and
checks it. The others hand in what the engine writes.
"""

from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import returning_versions as returning
from axiom_encode.harness import validator_pipeline as vp

PAGE = "us-zz:policies/snap/page-1"
RETURNS = "rulespec:version/older-returns"
OTHER_DAY = "rulespec:version/other-day"
ADVICE = (
    "Give the amount that came back its own version if the source says that it applies "
    "again; otherwise the earlier version needs its last day. If the source gives no "
    "day, stop and say so."
)


def _said(earlier, day, later, last_day, rule="fee"):
    return (
        f"[rulespec:version] Rule `{rule}`: the version from {earlier} is in force "
        f"again on {day}, after the version from {later} ended on {last_day}. {ADVICE}"
    )


def _rule(*days, name="fee", page=PAGE, **more):
    """One rule as the engine writes it, with a version for each (first, last day)."""
    versions = [
        {"effective_from": first, **({"effective_to": last} if last else {})}
        for first, last in days
    ]
    return {
        "name": name,
        **({"id": f"{page}#{name}"} if page else {}),
        "versions": versions,
        **more,
    }


def _issues(*parameters, derived=(), written=None, address=f"{PAGE}#"):
    """What is said about these compiled rules, and a file that states their days."""
    rules = [*parameters, *derived]
    return returning.find_returning_version_issues(
        {"program": {"parameters": parameters, "derived": derived}},
        yaml.safe_dump({"rules": rules}) if written is None else written,
        address,
    )


@pytest.mark.parametrize(
    ("days", "named"),
    [
        # The newest version ends.
        (
            [("2024-10-01", None), ("2025-10-01", "2026-09-30")],
            ("2024-10-01", "2026-10-01", "2025-10-01", "2026-09-30"),
        ),
        # A gap before a later version.
        (
            [
                ("2024-10-01", None),
                ("2025-10-01", "2026-09-30"),
                ("2027-01-01", None),
            ],
            ("2024-10-01", "2026-10-01", "2025-10-01", "2026-09-30"),
        ),
        # The earlier version ends too, but later.
        (
            [("2024-10-01", "2027-12-31"), ("2025-10-01", "2026-09-30")],
            ("2024-10-01", "2026-10-01", "2025-10-01", "2026-09-30"),
        ),
        # Only the oldest of three has no last day. The first return is named.
        (
            [
                ("2023-10-01", None),
                ("2024-10-01", "2025-09-30"),
                ("2026-10-01", "2027-09-30"),
            ],
            ("2023-10-01", "2025-10-01", "2024-10-01", "2025-09-30"),
        ),
        # Two earlier versions have none: the later of them is back.
        (
            [
                ("2023-10-01", None),
                ("2024-10-01", None),
                ("2025-10-01", "2026-09-30"),
            ],
            ("2024-10-01", "2026-10-01", "2025-10-01", "2026-09-30"),
        ),
        # A leap day, and a year that Python has no date for.
        (
            [("0000-01-01", None), ("2024-02-01", "2024-02-29")],
            ("0000-01-01", "2024-03-01", "2024-02-01", "2024-02-29"),
        ),
        # In a table, the engine takes a year of five digits.
        (
            [
                ("2022-01-01", None),
                ("2023-01-01", "+10000-12-31"),
                ("2024-01-01", "2024-12-31"),
            ],
            ("2023-01-01", "2025-01-01", "2024-01-01", "2024-12-31"),
        ),
    ],
)
@pytest.mark.parametrize("table", ["parameters", "derived"])
def test_the_first_return_is_named(days, named, table):
    rule = _rule(*days)
    [issue] = _issues(rule) if table == "parameters" else _issues(derived=[rule])
    assert issue == _said(*named)
    assert issue.check == RETURNS
    assert issue.subject.rule == "fee"
    # The engine picks by the days, not by the order of the list.
    turned = {**rule, "versions": rule["versions"][::-1]}
    assert _issues(turned) == [issue]


@pytest.mark.parametrize(
    "days",
    [
        [("2025-10-01", None)],
        [("2025-10-01", "2026-09-30")],
        # The earlier version ends, and the newest has no last day.
        [("2024-10-01", "2025-09-30"), ("2025-10-01", None)],
        [("2024-10-01", "2025-09-30"), ("2025-10-01", "2026-09-30")],
        [("2024-10-01", None), ("2025-10-01", None)],
        # The next version begins at once.
        [("2006-01-01", None), ("2008-01-01", "2024-12-31"), ("2025-01-01", None)],
        # No version holds in July 2025.
        [("0001-01-01", "2025-06-30"), ("2025-08-01", None)],
        # An inner version ends while a later one is in force.
        [("2020-01-01", None), ("2021-01-01", "2023-12-31"), ("2022-01-01", None)],
        # No day comes after this one.
        [("2024-10-01", None), ("2025-10-01", "9999-12-31")],
        [("2024-10-01", "2025-09-30"), ("+10000-01-01", None)],
        [],
    ],
)
def test_no_earlier_version_is_in_force_again(days):
    assert _issues(_rule(*days)) == []


def test_only_the_rules_of_the_file_itself_are_judged():
    days = [("2024-10-01", None), ("2025-10-01", "2026-09-30")]
    others = [
        _rule(*days, page="us-zz:policies/snap/page-2"),
        _rule(*days, page="us-zz:policies/snap/page-10"),
        _rule(*days, page="us:policies/snap/page-1"),
        # The composer writes rules of its own into a program.
        _rule(*days, page=None),
    ]
    assert _issues(*others, written="rules: []") == []
    assert len(_issues(*others, _rule(*days, name="own"))) == 1
    # Outside a rules repository the engine writes no address.
    assert len(_issues(*others, address=None)) == 1


@pytest.mark.parametrize(
    ("written", "read", "other"),
    [
        ("+2023-01-01", "2023-01-01", True),
        ("2023 - 01 - 01", "2023-01-01", True),
        ("23-1-1", "0023-01-01", True),
        ("2023-1-1", "2023-01-01", False),
        (" 2023-01-01 ", "2023-01-01", False),
        ("0000-01-01", "0000-01-01", False),
    ],
)
@pytest.mark.parametrize("field", ["effective_from", "from"])
def test_a_day_that_the_engine_reads_otherwise(written, read, other, field):
    in_file = f"rules: [{{name: fee, versions: [{{{field}: '{written}'}}]}}]"
    issues = _issues(_rule((read, None)), written=in_file)
    if not other:
        assert issues == []
        return
    [issue] = issues
    assert issue == (
        f"[rulespec:version] Rule `fee`: the engine reads the day {read}, which the "
        "file writes in another way. Write each first and last day as YYYY-MM-DD, as "
        "the source states it."
    )
    assert issue.check == OTHER_DAY


def test_a_last_day_and_the_days_beside_a_formula_are_read_too():
    rule = _rule(("2023-01-01", "2023-12-31"))
    beside = "rules: [{{name: fee, formula: 17, from: 2023-01-01, to: '{}'}}]"
    assert _issues(rule, written=beside.format("2023-12-31")) == []
    [issue] = _issues(rule, written=beside.format("+2023-12-31"))
    assert "the engine reads the day 2023-12-31, which" in issue


def test_the_next_try_gets_the_advice():
    [issue] = _issues(_rule(("2024-10-01", None), ("2025-10-01", "2026-09-30")))
    feedback = evals._format_validation_retry_feedback([issue])
    _before, fixes = feedback.split("=== BEGIN CHECK FIXES")
    assert ADVICE in " ".join(fixes.split())


# --- the step that compiles a file and checks it --------------------------------------


def _step(tmp_path, engine=None):
    """Compile and check a file with these rules: the findings on versions, and whether
    it compiled."""
    root = tmp_path / "rulespec-us"
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=root / "us-zz",
        axiom_rules_path=engine.root if engine else tmp_path / "no-engine",
        local_corpus_release=None,
        enable_oracles=False,
        enforce_repository_layout=False,
    )

    def run(rules, page="policies/snap/page-1", head=""):
        file = root / "us-zz" / f"{page}.yaml"
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"format: rulespec/v1\n{head}rules:\n{rules}")
        issues = pipeline._run_rulespec_ci_impl(file).issues
        checks = [str(getattr(issue, "check", None)) for issue in issues]
        found = [
            (check.removeprefix("rulespec:version/"), str(issue))
            for check, issue in zip(checks, issues, strict=True)
            if check in (RETURNS, OTHER_DAY)
        ]
        return found, not any(check.startswith("compile:") for check in checks)

    return run


def _fee(*versions, name="fee", about="kind: parameter, dtype: Integer"):
    listed = ", ".join(f"{{{version}}}" for version in versions)
    return f"  - {{name: {name}, {about}, versions: [{listed}]}}\n"


OPEN = "from: 2022-01-01, formula: 17"
FOR_A_YEAR = "from: 2023-01-01, to: 2023-12-31, formula: {}"
TABLE = "kind: parameter, dtype: Integer, indexed_by: age"
FREE = "kind: derived, dtype: Integer"
COMPUTED = "kind: derived, entity: Household, dtype: Integer, period: Month"
BACK = ("2022-01-01", "2024-01-01", "2023-01-01", "2023-12-31")

#: Rules of a file, and what is said: a return, another day, or nothing.
FILES = {
    "a formula": (_fee(OPEN, FOR_A_YEAR.format(21)), [_said(*BACK)]),
    "a computed formula": (
        _fee(
            "from: 2022-01-01, formula: income * 2",
            FOR_A_YEAR.format("income * 3"),
            about=COMPUTED,
        ),
        [_said(*BACK)],
    ),
    "a table whose last version is empty": (
        _fee(
            "from: 2022-01-01, values: {1: 17}",
            "from: 2023-01-01, to: 2023-12-31, values: {1: 21}",
            "from: 2024-01-01, values: {}",
            about=TABLE,
        ),
        [_said(*BACK)],
    ),
    "a table whose later version is empty": (
        _fee(
            "from: 2022-01-01, values: {1: 17}",
            "from: 2023-01-01, to: 2023-12-31, values: {}",
            about=TABLE,
        ),
        [],
    ),
    "a parameter and a rule without an entity are one": (
        _fee(OPEN) + _fee(FOR_A_YEAR.format(17), about=FREE),
        [_said(*BACK)],
    ),
    "a rule without an entity gives the amount again": (
        _fee(OPEN, FOR_A_YEAR.format(21))
        + _fee("from: 2024-01-01, formula: 17", about=FREE),
        [],
    ),
    "one name, plain twice": (
        _fee(OPEN, name="NULL") + _fee(FOR_A_YEAR.format(17), name="NULL"),
        [_said(*BACK, rule="NULL")],
    ),
    "one name, plain and in quotes": (
        _fee(OPEN, name="NULL") + _fee(FOR_A_YEAR.format(17), name="'NULL'"),
        [_said(*BACK, rule="NULL")],
    ),
    "two names": (
        _fee(OPEN, name="yes") + _fee(FOR_A_YEAR.format(17), name="on"),
        [],
    ),
    "a relation has no versions": (
        "  - {name: members, kind: data_relation,"
        " data_relation: {arity: 2, arguments: [Person, Person]},"
        " versions: [{from: 2022-01-01}, {from: 2023-01-01, to: 2023-12-31}]}\n",
        [],
    ),
    "the days beside a formula": (
        "  - {name: fee, kind: parameter, dtype: Integer, from: 2022-01-01,"
        " formula: 17}\n" + _fee(FOR_A_YEAR.format(17)),
        [_said(*BACK)],
    ),
    "a version of its own": (
        _fee(OPEN, FOR_A_YEAR.format(21), "from: 2024-01-01, formula: 17"),
        [],
    ),
    "a version of its own, its day with a sign": (
        _fee(OPEN, FOR_A_YEAR.format(21), "from: '+2024-01-01', formula: 17"),
        ["the engine reads the day 2024-01-01, which the file writes"],
    ),
    "a version of its own, its day with spaces": (
        _fee(OPEN, FOR_A_YEAR.format(21), "from: '2024 - 01 - 01', formula: 17"),
        ["the engine reads the day 2024-01-01, which the file writes"],
    ),
    "a short year": (
        _fee("from: '23-1-1', formula: 17"),
        ["the engine reads the day 0023-01-01, which the file writes"],
    ),
    "a table with a year of five digits": (
        _fee(
            "from: 2022-01-01, to: 2022-12-31, values: {1: 17}",
            "from: '+10000-01-01', values: {1: 21}",
            about=TABLE,
        ),
        [],
    ),
    "the year 0": (_fee("from: '0000-01-01', formula: 17"), []),
    "the year 0, and it comes back": (
        _fee("from: '0000-01-01', formula: 17", FOR_A_YEAR.format(21)),
        [_said("0000-01-01", *BACK[1:])],
    ),
}


@pytest.mark.parametrize(("rules", "said"), FILES.values(), ids=FILES)
def test_what_the_engine_keeps_decides(real_engine, tmp_path, rules, said):
    found, compiled = _step(tmp_path, real_engine)(rules)
    assert compiled
    assert len(found) == len(said)
    for (_check, issue), words in zip(found, said, strict=True):
        assert words in issue


@pytest.mark.parametrize(
    "rules",
    [
        # Two versions of one rule with one first day, and a day that doesn't exist.
        _fee("from: 2023-01-01, formula: 17", FOR_A_YEAR.format(17)),
        _fee(OPEN, "from: '2023-02-30', to: 2023-12-31, formula: 21"),
        _fee(OPEN, FOR_A_YEAR.format(21), "from: '22-02-30', formula: 17"),
    ],
)
def test_a_file_that_does_not_compile_is_left_to_that_step(
    real_engine, tmp_path, rules
):
    assert _step(tmp_path, real_engine)(rules) == ([], False)


def test_an_imported_file_is_judged_on_its_own(real_engine, tmp_path):
    run = _step(tmp_path, real_engine)
    [(check, _issue)], compiled = run(
        _fee(OPEN, FOR_A_YEAR.format(21)), page="policies/snap/page-2"
    )
    assert compiled and check == "older-returns"
    reads = _fee("from: 2022-01-01, formula: fee * 2", name="double", about=COMPUTED)
    imports = "imports: ['us-zz:policies/snap/page-2#fee']\n"
    assert run(reads, head=imports) == ([], True)


@pytest.mark.parametrize(("code", "said"), [(0, ["older-returns"]), (1, [])])
def test_the_step_asks_only_with_a_compiled_program(tmp_path, monkeypatch, code, said):
    """Only the engine is a stand-in here."""
    days = [("2022-01-01", None), ("2023-01-01", "2023-12-31")]
    program = {"program": {"parameters": [_rule(*days)], "derived": []}}
    done = SimpleNamespace(returncode=code, stdout="", stderr="no")
    monkeypatch.setattr(
        vp.ValidatorPipeline,
        "_compile_rulespec_to_artifact",
        lambda *_: (done, program if code == 0 else None),
    )
    found, _compiled = _step(tmp_path)(_fee(OPEN, FOR_A_YEAR.format(21)))
    assert [check for check, _issue in found] == said
