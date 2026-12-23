"""Counts of weeks, and names that hold "family". All law texts here are made up."""

import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as v
from tests.test_evals_complete_source_occurrence_text import _metrics

NZ = "nz/statute/act/public/2090/0001/section/8"
US = "us/statute/99/777"
GUIDANCE = "us/guidance/agency/program/standards-memo/page-3"
HYPHENS = ("-", "\u2010", "\u2011")

PAID = "The credit is $50 and is paid for {}."
WORKED = "The credit is $50 if the person has worked for at least {}."


def rule(name, formula, path, text, **fields):
    fields = {"kind": "parameter", "dtype": "Count"} | fields
    source = {"corpus_citation_path": path, "excerpt": text}
    atom = {"path": "versions[0].formula", "kind": "formula", "source": source}
    return {
        "name": name,
        **fields,
        "source": path,
        "metadata": {"proof": {"atoms": [atom]}},
        "versions": [{"effective_from": "2020-01-01", "formula": str(formula)}],
    }


def module(text, counts, formula, path=US, rules=(), **count_fields):
    """A credit of $50, with these constants and this formula."""
    credit = {"kind": "derived", "dtype": "Money", "unit": "USD", "entity": "Person"}
    return {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": path}},
        "rules": [
            rule("credit_amount", 50, path, text, dtype="Money", unit="USD"),
            *(rule(n, value, path, text, **count_fields) for n, value in counts),
            *(rule(n, f, path, text, kind="derived", **more) for n, f, more in rules),
            rule("kite_credit", formula, path, text, period="Year", **credit),
        ],
    }


def findings(text, payload, inputs=(), path=US):
    """The findings of the complete-unit analysis, with one case per input set."""
    root = path.replace("/", ":", 1).replace(":statute/", ":statutes/")
    cases = [
        {
            "name": f"case_{i}",
            "period": "2024",
            "input": {f"{root}#input.{name}": n for name, n in values.items()},
            "output": {
                f"{root}#{name}": n
                for name, n in {"kite_credit": amount, **dict(others)}.items()
            },
        }
        for i, (values, amount, *others) in enumerate(inputs)
    ]
    content = yaml.safe_dump(payload)
    bindings = sc.collect_artifact_numeric_bindings(
        content, extract_named_scalars=v.extract_named_scalar_occurrences
    )
    profile = v._numeric_profile_for_citation_path(path)
    analysis = sc.analyze_complete_source_unit(
        content,
        text,
        corpus_citation_path=path,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            v.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            v.extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=v.extract_named_scalar_occurrences,
        numeric_value_is_grounded=v.numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
    )
    return [str(issue) for issue in analysis.issues]


def unnamed(found):
    """The numbers that numeric recall says no constant holds."""
    marker = "Authoritative corpus numeric value "
    return sorted(
        float(issue.split(marker)[1].split()[0]) for issue in found if marker in issue
    )


def counted(text, unit, count, path=US):
    """The findings on a module that counts to this number in this unit."""
    name, limit = f"{unit}_worked", f"minimum_{unit}"
    at_least = "at least" in text
    formula = f"if {name} {'>=' if at_least else '<='} {limit}: credit_amount else: 0"
    cases = [
        ({name: n}, 50 if n == count or (n > count) is at_least else 0)
        for n in (count - 1, count, count + 1)
    ]
    payload = module(text, [(limit, count)], formula, path)
    return findings(text, payload, cases, path)


COUNTS = [
    ("26 weeks", 26),
    ("6 weeks", 6),
    ("six weeks", 6),
    ("1 week", 1),
    ("one week", 1),
    *((f"twenty{hyphen}six weeks", 26) for hyphen in HYPHENS),
    ("twenty six weeks", 26),
    ("ninety-one weeks", 91),
    ("one hundred and four weeks", 104),
]


@pytest.mark.parametrize("path", [US, NZ])
@pytest.mark.parametrize("sentence", [PAID, WORKED])
@pytest.mark.parametrize("printed,count", COUNTS)
def test_a_count_in_weeks_meets_a_count_of_weeks(path, sentence, printed, count):
    text = sentence.format(printed)
    assert counted(text, "weeks", count, path) == []
    # The same number of days is another rule, and so is another number of weeks.
    assert unnamed(counted(text, "days", count, path))[-1:] == [count * 7]
    assert unnamed(counted(text, "weeks", count + 1, path))[-1:] == [count * 7]


@pytest.mark.parametrize("sentence", [PAID, WORKED])
def test_days_meet_a_count_of_weeks_as_before(sentence):
    # 1 is a number that recall never asks for, so 7 days are enough.
    assert counted(sentence.format("one week"), "days", 7) == []
    assert unnamed(counted(sentence.format("26 weeks"), "days", 182)) == [26]


def test_a_module_that_names_the_days_too_is_read_in_days():
    text = WORKED.format("26 weeks")
    payload = module(
        text,
        [("minimum_weeks", 26), ("minimum_days", 182)],
        "if days_worked >= minimum_days: credit_amount else: 0",
        rules=[("weeks_shown", "minimum_weeks", {"entity": "Person"})],
    )
    cases = [
        ({"days_worked": days}, 50 * (days >= 182), ("weeks_shown", 26))
        for days in (181, 182, 183)
    ]
    assert findings(text, payload, cases) == []


def only(text, counts, path=US, **fields):
    """A module of constants alone, which has no formula to use them."""
    rules = [rule(name, value, path, text, **fields) for name, value in counts]
    return {"format": "rulespec/v1", "module": {}, "rules": rules}


@pytest.mark.parametrize(
    "text,counts,formula,cases,days",
    [
        (
            "The credit is $50 if the child is under 6 and the person has worked "
            "for at least 6 weeks.",
            [("age_limit", 6)],
            "if child_age < age_limit: credit_amount else: 0",
            [({"child_age": 5}, 50), ({"child_age": 6}, 0), ({"child_age": 7}, 0)],
            42,
        ),
        (
            "The credit for one child is $50 and is paid for one week.",
            [("required_children", 1)],
            "if children == required_children: credit_amount else: 0",
            [({"children": 0}, 0), ({"children": 1}, 50), ({"children": 2}, 0)],
            7,
        ),
        # A hyphen after a word that is no number doesn't hide the count.
        *(
            (f"The credit is $50. {words} weeks.", [], "credit_amount", [({}, 50)], n)
            for words, n in [
                ("Maximum\u201026", 182),
                ("Maximum\u201126", 182),
                ("Waiting period-six", 42),
                ("Section A\u20116", 42),
            ]
        ),
        (
            "The credit is $50. Waiting period-one week.",
            [],
            "credit_amount",
            [({}, 50)],
            7,
        ),
        # A range. Its plain hyphen reads as a minus, as it always has.
        ("The credit is $50 for 4-6 weeks.", [], "credit_amount", [({}, 50)], -42),
        ("The credit is $50 for 4\u20116 weeks.", [], "credit_amount", [({}, 50)], 42),
    ],
)
def test_a_count_of_weeks_that_is_left_out_is_missed(
    text, counts, formula, cases, days
):
    assert days in unnamed(findings(text, module(text, counts, formula), cases))


def test_a_whole_number_word_is_one_number():
    for hyphen in HYPHENS:
        text = f"Kept for twenty{hyphen}six weeks."
        found = v.extract_typed_numeric_inventory_occurrences_from_text(text)
        assert sorted(item.value for item in found) in ([26, 182], [182])
        grounds = v.extract_typed_numeric_occurrences_from_text(text)
        assert v.numeric_value_is_grounded(26, grounds)
        assert v.numeric_value_is_grounded(182, grounds)
        for wrong in (6, 20, 42):
            assert not v.numeric_value_is_grounded(wrong, grounds)


@pytest.mark.parametrize(
    "name,count,fields,counts_weeks",
    [
        ("maximum_weeks_paid", 26, {}, True),
        ("weeks_per_qualifying_period", 26, {}, True),
        ("maximum_weeks_per_year", 26, {}, True),
        ("maximum_weeks_paid", 26, {"unit": "weeks"}, True),
        ("waiting_week", 1, {}, True),
        ("kite_count", 26, {}, False),
        ("maximum_days_paid", 26, {}, False),
        ("days_in_two_weeks", 26, {}, False),
        ("hours_per_week", 26, {}, False),
        ("weekly_limit", 26, {}, False),
        ("visits_per_week", 1, {}, False),
        ("visits_in_one_week", 1, {}, False),
        ("week_limit", 26, {}, False),
        ("maximum_weeks_paid", 26, {"unit": "days"}, False),
        ("maximum_weeks_paid", 26, {"dtype": "Money", "unit": "USD"}, False),
        ("maximum_weeks_paid", 26, {"dtype": "Rate"}, False),
    ],
)
def test_the_name_has_to_count_weeks(name, count, fields, counts_weeks):
    text = f"The kite is kept for {count} week{'' if count == 1 else 's'}."
    missing = unnamed(findings(text, only(text, [(name, count)], **fields)))
    assert (missing == []) is counts_weeks
    assert missing in ([], [count * 7])


WEEKS = [("maximum_weeks_paid", 26)]


@pytest.mark.parametrize(
    "formula,rules,meets",
    [
        ("if weeks_paid <= maximum_weeks_paid: credit_amount else: 0", [], True),
        # Another unit in another condition is no matter.
        (
            "if child_age_years < 6 and weeks_paid <= maximum_weeks_paid: "
            "credit_amount else: 0",
            [],
            True,
        ),
        # Nothing uses the constant.
        ("credit_amount", [], False),
        # The constant is compared with days.
        ("if days_paid <= maximum_weeks_paid: credit_amount else: 0", [], False),
        ("if (days_paid\n <= maximum_weeks_paid): credit_amount else: 0", [], False),
        (
            "if (if paid: days_paid else: 0) <= maximum_weeks_paid: "
            "credit_amount else: 0",
            [],
            False,
        ),
        ("if days_paid <= paid_limit: credit_amount else: 0", ["paid_limit"], False),
        ("if weeks_paid <= paid_limit: credit_amount else: 0", ["paid_limit"], True),
    ],
)
def test_the_formulas_have_to_use_it_as_weeks(formula, rules, meets):
    text = PAID.format("26 weeks")
    passed_on = [(name, "maximum_weeks_paid", {"entity": "Person"}) for name in rules]
    found = findings(text, module(text, WEEKS, formula, rules=passed_on))
    assert (182 not in unnamed(found)) is meets


@pytest.mark.parametrize(
    "text,constants,missing",
    [
        ("The kite is kept for 6 weeks. The string is kept for six weeks.", 2, 42),
        ("The kite is kept for two weeks. The string is kept for two weeks.", 2, 14),
        # One constant of 6 meets both printed 6s, so the 42 stays asked for.
        ("A child under 6 may keep the kite for 6 weeks.", 2, 42),
        ("The kite is kept for 6 weeks, or for 6 days in May.", 2, 42),
        # Nothing ever asks for the 1 child.
        ("One kite for 1 child is kept for 1 week.", 1, None),
    ],
)
def test_each_place_asks_for_a_constant(text, constants, missing):
    count = missing // 7 if missing else 1
    names = [("kite_weeks", count), ("string_weeks", count)]
    assert unnamed(findings(text, only(text, names[:constants]))) == []
    if missing:
        assert unnamed(findings(text, only(text, names[:1]))) == [missing]


def test_a_constant_in_days_is_not_the_second_count_of_weeks():
    text = "The kite is kept for 6 weeks. The string is kept for six weeks."
    counts = [("kite_weeks", 6), ("string_days", 6)]
    assert unnamed(findings(text, only(text, counts))) == [42]


NOTICE = "The claim lapses after 1 week. A notice is given 7 days before."


def test_a_printed_number_of_days_is_no_count_of_weeks():
    week, days = ("weeks_before_lapse", 1), ("notice_days", 7)
    assert unnamed(findings(NOTICE, only(NOTICE, [week]))) == [7]
    assert unnamed(findings(NOTICE, only(NOTICE, [week, days]))) == []


@pytest.mark.parametrize("complete", [True, False])
@pytest.mark.parametrize(
    "text,counts,days",
    [
        (NOTICE, [("weeks_before_lapse", 1)], [7]),
        (NOTICE, [("weeks_before_lapse", 1), ("notice_days", 7)], []),
        ("The kite is kept for 26 weeks.", [("weeks_kept", 26)], []),
        ("The kite is kept for 26 weeks.", [("days_kept", 26)], [182]),
        ("The kite is kept for twenty-six weeks.", [("weeks_kept", 26)], []),
        ("The kite is kept for twenty-six weeks.", [("kite_count", 26)], [182]),
    ],
)
def test_the_count_of_source_numbers_reads_weeks_alike(
    tmp_path, complete, text, counts, days
):
    payload = only(text, counts, GUIDANCE)
    payload["module"] = {"source_verification": {"corpus_citation_path": GUIDANCE}}
    metrics = _metrics(tmp_path, text, yaml.safe_dump(payload), complete=complete)
    assert metrics.numeric_occurrence_issues == [
        f"Source numeric value {value} appears 1 time(s), but only 0 named scalar "
        "definition(s) with that value were found."
        for value in days
    ]


def test_the_finding_says_how_to_name_the_weeks():
    text = PAID.format("one week")
    [found] = findings(text, module(text, [], "credit_amount"), [({}, 50)])
    assert "The text prints 1 week, which is 7 days." in found
    assert "names 1 in a constant whose own name holds `weeks`" in found
    text = "The kite is kept for 6 weeks. The string is kept for six weeks."
    [found] = findings(text, only(text, [("age_limit", 6)]))
    assert "one for each of the 2 places. Any other 6 in the text" in found
    text = "The credit is $50. The notice is 7 days."
    [found] = findings(text, module(text, [], "credit_amount"), [({}, 50)])
    assert "week" not in found


def scope_issues(excerpt, path=NZ, entity="Person", second=None):
    atoms = [
        {
            "path": "versions[0].formula",
            "kind": "formula",
            "source": {"excerpt": text}
            | ({} if path is None else {"corpus_citation_path": path}),
        }
        for text in (excerpt, second)
        if text
    ]
    credit = {
        "name": "kite_credit",
        "kind": "derived",
        "entity": entity,
        "dtype": "Money",
        "unit": "NZD",
        "period": "Year",
        "versions": [{"effective_from": "2020-01-01", "formula": "amount"}],
        "metadata": {"proof": {"atoms": atoms}},
    }
    return v.find_source_scope_consistency_issues(
        yaml.safe_dump({"format": "rulespec/v1", "rules": [credit]})
    )


NAMES = [
    "The credit is reduced by the family scheme income of the person.",
    "A person's Family Scheme Income is their income for the year.",
    "The family tax credit is worked out before the income test.",
    "Both family tax credits stop at that income.",
]
PERSON = "The person is eligible for the credit."
HOUSEHOLD = "The household is eligible for the credit."


@pytest.mark.parametrize("text", NAMES)
def test_a_name_that_holds_family_names_no_unit_for_a_person(text):
    assert scope_issues(text) == []
    # Only a New Zealand citation gives the words that meaning.
    assert scope_issues(text, path=US)
    assert scope_issues(text, path=None)


@pytest.mark.parametrize("text", NAMES)
def test_a_rule_about_a_unit_reads_the_name_as_before(text):
    for entity in ("Family", "Household", "TaxUnit"):
        for second in (None, PERSON, HOUSEHOLD):
            as_before = scope_issues(text, path=US, entity=entity, second=second)
            assert scope_issues(text, entity=entity, second=second) == as_before
    assert scope_issues(text, entity="Household")
    assert scope_issues(text, entity="Family", second=PERSON) == []


@pytest.mark.parametrize(
    "text",
    [
        "The family is eligible for the credit.",
        "Family income determines eligibility for the credit.",
        "The family scheme pays each household a benefit.",
        "A family is eligible if the family scheme income is low.",
        "A household is eligible if the family tax credit was paid.",
        "The family income test applies.",
        # Neither of the two names.
        "The family scheme entitlement determines eligibility for the credit.",
        "The family tax income is reduced by the credit.",
    ],
)
def test_a_real_unit_beside_or_without_the_name_still_counts(text):
    assert scope_issues(text)


def test_the_name_only_takes_a_unit_reading_away():
    text = "No person is eligible unless their family scheme income is low."
    plain = "No person is eligible unless their income is low."
    # Mixed today, so no scope. Without the name it would read as a person's.
    assert v._classify_source_scope(text) is None
    assert v._classify_source_scope(plain) == "person"
    assert scope_issues(text, entity="Family") == []
    assert scope_issues(plain, entity="Family")


def test_another_excerpt_still_gives_the_scope():
    assert scope_issues(NAMES[0], second="The family is eligible for the credit.")
    # The name no longer offsets a household's excerpt.
    assert scope_issues(NAMES[0], second=HOUSEHOLD)
    assert scope_issues(NAMES[0], path=US, second=HOUSEHOLD) == []
