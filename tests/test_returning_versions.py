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
    "If the source says that the earlier amount applies again, give it a version from "
    "the day that the source states. If that leaves days before it, the earlier "
    "version needs its last day too. If the source states no day, stop and say so. If "
    "the amount doesn't apply again, the earlier version needs its last day, as the "
    "law gives it. If the law gives none and a newer version replaces the amount, "
    "that's the day before the newer one begins. If nothing replaces it, stop and say "
    "so."
)


def _said(earlier, day, later, last_day, rule="fee"):
    return (
        f"[rulespec:version] Rule `{rule}`: the version from {earlier} is in force "
        f"again on {day}, after the version from {later} ended on {last_day}. {ADVICE}"
    )


def _writes(day):
    return (
        f"the file writes the day `{day}`. Write each first and last day as YYYY-MM-DD, "
        "as the source states it. The checks read the years 0001 to 9999. Of the year 0, "
        "only the first day 0000-01-01 is allowed. If the source needs another day, stop "
        "and say so."
    )


def _rule(*days, name="fee", page=PAGE, **more):
    """One rule as the engine writes it, with a version for each (first, last day)."""
    versions = [
        {"effective_from": first, **({"effective_to": last} if last else {})}
        for first, last in days
    ]
    return {
        "name": name,
        "kind": "parameter",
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
        # Two begin on one day. The one that goes on was never replaced by the other.
        [("2023-01-01", None), ("2023-01-01", "2023-12-31")],
        [("2023-01-01", "2023-12-31"), ("2023-01-01", None)],
        # No day comes after this one.
        [("2024-10-01", None), ("2025-10-01", "9999-12-31")],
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
        ("+10000-01-01", "+10000-01-01", True),
        ("2023-1-1", "2023-01-01", False),
        (" 2023-01-01 ", "2023-01-01", False),
        ("0000-01-01", "0000-01-01", False),
        ("0000-01-01 ", "0000-01-01", True),
        (" 0000-01-01", "0000-01-01", True),
        ("0000-1-1", "0000-01-01", True),
        ("+0000-01-01", "0000-01-01", True),
        ("0000-10-01", "0000-10-01", True),
    ],
)
@pytest.mark.parametrize("field", ["effective_from", "from"])
def test_a_day_that_the_checks_cannot_read(written, read, other, field):
    in_file = (
        f"rules: [{{name: fee, kind: derived, versions: [{{{field}: '{written}'}}]}}]"
    )
    issues = _issues(_rule((read, None)), written=in_file)
    if not other:
        assert issues == []
        return
    [issue] = issues
    assert issue == f"[rulespec:version] Rule `fee`: {_writes(written)}"
    assert issue.check == OTHER_DAY


@pytest.mark.parametrize("nothing", ["", "~", "null"])
def test_a_last_day_and_the_days_beside_a_formula_are_read_too(nothing):
    rule = _rule(("2023-01-01", "2023-12-31"))
    beside = (
        "rules: [{{name: fee, kind: parameter, formula: 17, from: 2023-01-01, to: {}}}]"
    )
    assert _issues(rule, written=beside.format("2023-12-31")) == []
    [issue] = _issues(rule, written=beside.format("+2023-12-31"))
    assert _writes("+2023-12-31") in issue
    open_ended = _rule(("2023-01-01", None))
    assert _issues(open_ended, written=beside.format(nothing)) == []


def test_the_year_0_is_no_last_day():
    written = (
        "rules: [{name: fee, kind: parameter,"
        " versions: [{from: 0000-01-01, to: 0000-01-01}]}]"
    )
    [issue] = _issues(_rule(("0000-01-01", "0000-01-01")), written=written)
    assert _writes("0000-01-01") in issue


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
        [_writes("+2024-01-01")],
    ),
    "a day with a sign, and another rule writes it without": (
        _fee(OPEN, FOR_A_YEAR.format(21), "from: '+2024-01-01', formula: 17")
        + _fee("from: 2024-01-01, formula: 3", name="other"),
        [_writes("+2024-01-01")],
    ),
    "a version of its own, its day with spaces": (
        _fee(OPEN, FOR_A_YEAR.format(21), "from: '2024 - 01 - 01', formula: 17"),
        [_writes("2024 - 01 - 01")],
    ),
    "a short year": (
        _fee("from: '23-1-1', formula: 17"),
        [_writes("23-1-1")],
    ),
    "a table with a year of five digits": (
        _fee(
            "from: 2022-01-01, to: 2022-12-31, values: {1: 17}",
            "from: '+10000-01-01', values: {1: 21}",
            about=TABLE,
        ),
        [_writes("+10000-01-01")],
    ),
    "days beside a list of versions": (
        "  - {name: fee, kind: parameter, dtype: Integer, from: '+2022-01-01',"
        f" versions: [{{{OPEN}}}, {{{FOR_A_YEAR.format(21)}}}]}}\n",
        [_said(*BACK)],
    ),
    "one first day for two versions": (
        _fee("from: 2023-01-01, formula: 17") + _fee(FOR_A_YEAR.format(17)),
        [],
    ),
    "one first day for two versions, turned": (
        _fee(FOR_A_YEAR.format(17)) + _fee("from: 2023-01-01, formula: 17"),
        [],
    ),
    "the year 0": (_fee("from: '0000-01-01', formula: 17"), []),
    "the year 0 with a space": (
        _fee("from: '0000-01-01 ', formula: 17", FOR_A_YEAR.format(21)),
        [_writes("0000-01-01 ")],
    ),
    "the year 0 in short": (
        _fee("from: '0000-1-1', formula: 17", FOR_A_YEAR.format(21)),
        [_writes("0000-1-1")],
    ),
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


SETS = (
    "  - {name: takes_it, kind: source_relation, source_relation: {type: sets,"
    " authority: state, basis: {delegation: 'us:regulations/7-cfr/900/2#other'},"
    " target: 'us-zz:policies/snap/page-1#fee',"
    " value: 'us:regulations/7-cfr/900/2#other'}}\n"
)
VALUE = ", value: 'us:regulations/7-cfr/900/2#other'"
OTHER = _fee("from: 2019-01-01, formula: 3", name="other")
USES = _fee("from: 2019-01-01, formula: other * 1", name="uses", about=COMPUTED)

#: The file's own rules, those of the file that it imports, and what is said.
SHARED = {
    "the imported file has the later years": (
        _fee("from: 2019-01-01, to: 2021-12-31, formula: 9") + USES,
        _fee("from: 2022-01-01, formula: 17") + OTHER,
        [],
    ),
    "the imported file has the amount since an earlier day": (
        _fee("from: 2024-10-01, formula: 17") + USES,
        _fee("from: 2008-01-01, formula: 17") + OTHER,
        [],
    ),
    "only the version of the imported file is open": (
        _fee("from: 2024-10-01, to: 2025-09-30, formula: 17") + USES,
        _fee("from: 2008-01-01, formula: 17") + OTHER,
        [],
    ),
    "a rule of the imported file is set for it": (
        _fee("from: 2024-10-01, formula: 17") + SETS,
        OTHER,
        [],
    ),
    "a rule that comes back is set for it": (
        _fee("from: 2024-10-01, formula: 17") + SETS,
        _fee(
            "from: 2019-01-01, formula: 3",
            "from: 2020-01-01, to: 2020-12-31, formula: 4",
            name="other",
        ),
        [],
    ),
    "both histories begin on the same days": (
        _fee(
            "from: 2019-01-01, to: 2019-12-31, formula: 17",
            "from: 2020-01-01, formula: 18",
        )
        + SETS,
        _fee(
            "from: 2019-01-01, formula: 3",
            "from: 2020-01-01, to: 2020-12-31, formula: 4",
            name="other",
        ),
        [],
    ),
    "both histories have the same days": (
        _fee(
            "from: 2019-01-01, formula: 17",
            "from: 2020-01-01, to: 2020-12-31, formula: 18",
        )
        + SETS,
        _fee(
            "from: 2019-01-01, formula: 3",
            "from: 2020-01-01, to: 2020-12-31, formula: 4",
            name="other",
        ),
        [],
    ),
    "a rule with an odd day is set for it": (
        _fee("from: '+2023-01-01', formula: 17") + SETS,
        OTHER,
        [],
    ),
    # A limit: the engine sets the first declaration, and keeps the second one.
    "a second declaration of a rule that is set isn't looked at": (
        _fee("from: 2018-01-01, to: 2018-12-31, formula: 9")
        + _fee(OPEN, FOR_A_YEAR.format(21))
        + SETS,
        _fee("from: 2019-01-01, to: 2019-12-31, formula: 3", name="other"),
        [],
    ),
    "a source relation of the same name has no version": (
        _fee(FOR_A_YEAR.format(17))
        + SETS.replace("takes_it", "fee, from: 2022-01-01")
        .replace("sets", "delegates")
        .replace("us-zz:policies/snap/page-1#fee", "us:regulations/7-cfr/900/2#other")
        .replace(VALUE, "")
        + USES,
        _fee(OPEN) + OTHER,
        [],
    ),
    "a table of the file without a row is no version of its own": (
        _fee(
            "from: 2022-01-01, values: {}",
            "from: 2023-01-01, to: 2023-12-31, values: {1: 17}",
            about=TABLE,
        )
        + USES,
        _fee("from: 2022-01-01, values: {1: 17}", about=TABLE) + OTHER,
        [],
    ),
    "an imported table without a row changes nothing": (
        _fee(
            "from: 2022-01-01, values: {1: 17}",
            "from: 2023-01-01, to: 2023-12-31, values: {1: 21}",
            about=TABLE,
        )
        + USES,
        _fee(
            "from: 2019-01-01, to: 2019-12-31, values: {1: 3}",
            "from: 2022-01-01, values: {}",
            about=TABLE,
        )
        + OTHER,
        [_said(*BACK)],
    ),
    "the version that ends begins like an imported one": (
        _fee(OPEN, "from: 2023-01-01, to: 2023-06-30, formula: 17") + USES,
        _fee(FOR_A_YEAR.format(17)) + OTHER,
        [],
    ),
    "a relation of another type sets nothing": (
        _fee(OPEN, FOR_A_YEAR.format(21)) + SETS.replace("sets", "delegates"),
        OTHER,
        [_said(*BACK)],
    ),
    "a relation with the rule's own address sets nothing": (
        _fee(OPEN, FOR_A_YEAR.format(21))
        + SETS.replace(VALUE, ", value: 'us-zz:policies/snap/page-1#fee'"),
        OTHER,
        [_said(*BACK)],
    ),
    "a relation without a value sets nothing": (
        _fee(OPEN, FOR_A_YEAR.format(21)) + SETS.replace(VALUE, ""),
        OTHER,
        [_said(*BACK)],
    ),
    "a last day of the file is the first day of the imported version": (
        _fee(
            "from: 2018-01-01, to: 2019-01-01, formula: 17",
            "from: 2020-01-01, to: 2020-12-31, formula: 17",
        )
        + USES,
        _fee("from: 2019-01-01, formula: 17") + OTHER,
        [],
    ),
    "the imported version that is back begins like one of the file": (
        _fee(
            "from: 2018-01-01, to: 2018-12-31, formula: 17",
            "from: 2020-01-01, to: 2020-12-31, formula: 17",
        )
        + USES,
        _fee("from: 2018-01-01, formula: 17") + OTHER,
        [],
    ),
    "another rule of the file begins like the imported version": (
        _fee("from: 2018-01-01, formula: 17") + USES,
        _fee("from: 2019-01-01, to: 2019-12-31, formula: 17") + OTHER,
        [],
    ),
    "only the later version stands in the imported file": (
        _fee("from: 2020-01-01, formula: 17") + USES,
        _fee("from: 2021-01-01, to: 2021-12-31, formula: 17") + OTHER,
        [],
    ),
    "the file's own return comes after one of the imported file": (
        _fee(
            "from: 2018-01-01, to: 2018-12-31, formula: 17",
            "from: 2020-01-01, formula: 17",
            "from: 2021-01-01, to: 2021-12-31, formula: 21",
        )
        + USES,
        _fee("from: 2010-01-01, to: 2019-12-31, formula: 17") + OTHER,
        [_said("2020-01-01", "2022-01-01", "2021-01-01", "2021-12-31")],
    ),
}


@pytest.mark.parametrize(("rules", "imported", "said"), SHARED.values(), ids=SHARED)
def test_a_return_is_named_if_both_versions_stand_in_the_file(
    real_engine, tmp_path, rules, imported, said
):
    """The engine joins the versions of one name, also those of an imported file."""
    page = tmp_path / "rulespec-us/us/regulations/7-cfr/900/2.yaml"
    page.parent.mkdir(parents=True)
    page.write_text(f"format: rulespec/v1\nrules:\n{imported}")
    head = "imports: ['us:regulations/7-cfr/900/2#other']\n"
    found, compiled = _step(tmp_path, real_engine)(rules, head=head)
    assert compiled
    assert [issue for _check, issue in found] == said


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
