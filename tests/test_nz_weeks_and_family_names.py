"""Counts of weeks, and names that hold "family". All law texts here are made up."""

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as v

NZ = "nz/statute/act/public/2090/0001/section/8"
US = "us/statute/99/777"


def recall_misses(text, values, path):
    """The numbers of the text that a module with these scalars still lacks."""
    rules = [
        {
            "name": f"kite_count_{i}",
            "kind": "parameter",
            "dtype": "Count",
            "source": path,
            "versions": [{"effective_from": "2020-01-01", "formula": str(value)}],
            "metadata": {
                "proof": {
                    "atoms": [
                        {
                            "path": "versions[0].formula",
                            "kind": "parameter",
                            "source": {"corpus_citation_path": path, "excerpt": text},
                        }
                    ]
                }
            },
        }
        for i, value in enumerate(values)
    ]
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump({"format": "rulespec/v1", "module": {}, "rules": rules}),
        text,
        corpus_citation_path=path,
        test_cases=[],
        extract_numeric_occurrences=v.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=v.extract_named_scalar_occurrences,
        numeric_value_is_grounded=v.numeric_value_is_grounded,
    )
    return [str(issue) for issue in analysis.issues if "numeric-recall" in str(issue)]


@pytest.mark.parametrize("path", [NZ, US])
@pytest.mark.parametrize(
    "text,values,met",
    [
        ("The kite is kept for 1 week.", [1], True),
        ("The kite is kept for one week.", [1], True),
        ("The kite is kept for 26 weeks.", [26], True),
        # Days still count, beside the printed number.
        ("The kite is kept for 26 weeks.", [26, 182], True),
        ("The kite is kept for one week.", [7], True),
        ("The kite is kept for 26 weeks.", [], False),
        ("The kite is kept for 26 weeks.", [27], False),
        ("The kite is kept for 26 weeks.", [182], False),
        ("The kite is kept for one week.", [], False),
        # "six weeks" isn't in this text.
        ("The kite is kept for twenty-six weeks.", [26], True),
        ("The kite is kept for twenty-six weeks.", [42], False),
        ("The kite is kept for six weeks.", [6], True),
        ("The kite is kept for six weeks.", [], False),
    ],
)
def test_the_printed_count_of_weeks_is_enough(path, text, values, met):
    assert (recall_misses(text, values, path) == []) is met


def test_days_ground_a_count_of_weeks_and_nothing_near_it():
    found = v.extract_typed_numeric_occurrences_from_text("Kept for 26 weeks.")
    assert v.numeric_value_is_grounded(182, found)
    assert v.numeric_value_is_grounded(26, found)
    assert not v.numeric_value_is_grounded(42, found)
    found = v.extract_typed_numeric_occurrences_from_text("Kept for twenty-six weeks.")
    assert not v.numeric_value_is_grounded(42, found)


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
    rule = {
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
        yaml.safe_dump({"format": "rulespec/v1", "rules": [rule]})
    )


NAMES = [
    "The credit is reduced by the family scheme income of the person.",
    "A person's Family Scheme Income is their income for the year.",
    "The family tax credit is worked out before the income test.",
    "Both family tax credits stop at that income.",
]


@pytest.mark.parametrize("text", NAMES)
def test_a_name_that_holds_family_names_no_unit(text):
    assert scope_issues(text) == []
    # Only a New Zealand citation gives the words that meaning.
    assert scope_issues(text, path=US)
    assert scope_issues(text, path=None)


@pytest.mark.parametrize(
    "text",
    [
        "The family is eligible for the credit.",
        "Family income determines eligibility for the credit.",
        "The family scheme pays each household a benefit.",
        "A family is eligible if the family scheme income is low.",
        "A household is eligible if the family tax credit was paid.",
        "The family income test applies.",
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
    assert scope_issues(NAMES[0], entity="Family") == []
