"""Amounts that a page repeats from a signed rule, read at their place (#3182).

The tables are short pieces of California's ACIN I-40-26 and of the federal
amounts that it repeats. The changed amounts and the other pages are made up.
"""

import functools
import hashlib
import json
import re
import time
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.non_computational import zero_rule_admission_refusal
from axiom_encode.harness.restated_amounts import (
    CHECK_RESTATED_AMOUNT_NOT_CONFIRMED,
    read_restated_amounts,
    restated_amounts_guidance,
    signed_rule,
)
from axiom_encode.harness.restated_rules import later_start, prints_start
from tests.test_complete_source_generation_guidance import _prompt
from tests.test_evals import _write_test_corpus_release

PAGE = "us-ca/guidance/example/letter"
START = "2026-10-01"
DATED = "The amounts are effective October 1, 2026.\n\n"

DEDUCTION = (
    "Household Size Standard Deduction\n"
    "1 to 3 persons $217\n4 persons $229\n5 persons $268\n6 or more persons $308"
)
DEDUCTION_ROWS = DEDUCTION.partition("\n")[2]
DEDUCTION_KEYS = [[1, 2, 3], 4, 5, 6]
DEDUCTION_LINE = (
    "Standard Deduction $217 (HH size 1-3) $229 (HH size 4) $268 (HH size 5) "
    "$308 (HH size 6+)\nMaximum Shelter Deduction $769\nSUA $686"
)
ALLOTMENTS = (
    "Household Size Allotment\n1 $306\n2 $562\n3 $808\n4 $1,023\n5 $1,217\n"
    "6 $1,463\n7 $1,616\n8 $1,841\n9-17 $225 per additional member\n18+ $3,887"
)
ALLOTMENT_ROWS = ALLOTMENTS.partition("\n")[2].partition("\n9-17")[0]
ALLOTMENT_LINES = (
    "1 2 3 4 5 6 7 8 9-17 18+\n"
    "$306 $562 $808 $1,023 $1,217 $1,463 $1,616 $1,841 $225 per additional member "
    "$3,887"
)
LIMITS = (
    "HOUSEHOLD RESOURCE LIMIT ELDERLY/DISABLED HOUSEHOLD RESOURCE LIMIT\n\n"
    "$3,000 $4,750"
)
SWAPPED_LIMITS = LIMITS.replace("$3,000 $4,750", "$4,750 $3,000")
LIMIT_COLUMNS = [
    "HOUSEHOLD RESOURCE LIMIT",
    "ELDERLY/DISABLED HOUSEHOLD RESOURCE LIMIT",
]
SIZE_COLUMNS = [f"HH SIZE {size}" for size in range(1, 9)] + [
    "Household Size Each Additional Person",
    "HH SIZE 18+",
]
ONE_ROW = (
    "The max allotments are:\n" + " ".join(SIZE_COLUMNS) + "\n\n"
    "Max $306 $562 $808 $1,023 $1,217 $1,463 $1,616 $1,841 $225 $3,887"
)
CHANGE = "The maximum shelter deduction increased from $744 to $769."
DOUBLED = "Household Size Net Income\n1 $2,660\n2 $3,608\n3 $4,554"
SHELTER = "Maximum Shelter Deduction $769"

THIS_YEAR = "policies/example/amounts-2027"
LAST_YEAR = "policies/example/amounts-2026"
AREAS = "policies/example/amounts-of-areas"
BOTH_YEARS = "policies/example/grants"
THRESHOLDS_OF = "policies/example/thresholds"
EVERYWHERE = ("maximum", "minimum", "income", "assistance", "benefit", "deduction")
SIZES = list(range(1, 9))
MAXIMUMS = [306, 562, 808, 1023, 1217, 1463, 1616, 1841]
THRESHOLDS = [1729, 2345, 2960, 3575, 4191, 4806, 5421, 6037]


def _parameter(name, amount, unit="USD", start=START, end="2027-09-30"):
    version = {"effective_from": start}
    if end:
        version["effective_to"] = end
    if isinstance(amount, dict):
        version["values"] = amount
    else:
        version["formula"] = str(amount)
    return {"name": name, "kind": "parameter", "unit": unit, "versions": [version]}


def _versions(name, *starts, ends=None):
    rule = {"name": name, "kind": "parameter", "unit": "USD", "versions": []}
    for start, amount in starts:
        rule["versions"] += _parameter(name, amount, start=start, end=None)["versions"]
    if ends:
        rule["versions"][0]["effective_to"] = ends
    return rule


FEDERAL = {
    THIS_YEAR: [
        _parameter(
            "standard_deduction_table", {1: 217, 2: 217, 3: 217, 4: 229, 5: 268, 6: 308}
        ),
        _parameter("maximum_shelter_deduction", 769),
        _parameter("homeless_shelter_deduction", 205.66),
        _parameter("asset_limit_elderly_or_disabled_member", 4750),
        _parameter("asset_limit_elderly_member_minimum_age", 60, unit=None),
        _parameter("asset_limit_other_households", 3000),
        _parameter("maximum_allotment_table", dict(zip(SIZES, MAXIMUMS, strict=True))),
        _parameter("maximum_allotment_additional_member", 225),
        _parameter("additional_member_minimum_household_size", 9, unit=None),
        _parameter("additional_member_maximum_household_size", 17, unit=None),
        _parameter("maximum_allotment_cap", 3887),
        _parameter("maximum_allotment_cap_minimum_household_size", 18, unit=None),
        _parameter(
            "gross_income_limit_table", dict(zip(SIZES, THRESHOLDS, strict=True))
        ),
        _parameter("net_income_limit_table", {1: 1330, 2: 1804, 3: 2277}),
        _parameter("net_income_limit_additional_member", 474),
        _parameter("maximum_shelter_deduction_alaska", 1229),
        _parameter("no_amount", "standard_deduction_table[1]"),
        {**_parameter("derived_amount", 769), "kind": "derived"},
    ],
    # As in the signed files of fiscal year 2026, no version has an end.
    LAST_YEAR: [
        _parameter(name, amount, start="2025-10-01", end=None)
        for name, amount in (
            ("maximum_shelter_deduction", 744),
            ("asset_limit_elderly_or_disabled_member", 4500),
            ("standard_deduction_table", {1: 209, 2: 209, 3: 209, 4: 223, 5: 261}),
        )
    ],
    AREAS: [
        _parameter("shelter_cap_48_states_dc", 769),
        _parameter("shelter_cap_alaska", 1229),
        _parameter("pantry_limit_48_states_dc", 500),
        _parameter("maximum_allotment_alaska_urban_table", {1: 400, 2: 700}),
    ],
    THRESHOLDS_OF: [_parameter(f"{word}_threshold", 2000) for word in EVERYWHERE],
    # Rules that keep their former versions.
    BOTH_YEARS: [
        _versions("rent_grant", ("2024-10-01", 700), ("2025-10-01", 744), (START, 769)),
        _versions("heat_grant", ("2024-10-01", 744), (START, 769), ends="2025-09-30"),
        _versions(
            "family_grant_table",
            ("2025-10-01", {1: 209, 2: 209, 3: 223}),
            (START, {1: 217, 2: 217, 3: 229}),
        ),
    ],
}


def write_rules(checkout: Path, *, signed=True) -> Path:
    for relative, rules in FEDERAL.items():
        module = f"us/{relative}.yaml"
        path = checkout / module
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = yaml.safe_dump(
            {"format": "rulespec/v1", "module": {}, "rules": rules}
        ).encode()
        path.write_bytes(raw)
        manifest = checkout / ".axiom/encoding-manifests" / module
        manifest = manifest.with_suffix(".json")
        manifest.parent.mkdir(parents=True, exist_ok=True)
        applied = [{"path": module, "sha256": hashlib.sha256(raw).hexdigest()}]
        signature = {"signature": {"algorithm": "ed25519-domain-v1"}} if signed else {}
        manifest.write_text(
            json.dumps(
                {
                    "schema_version": "axiom-encode/applied-rulespec/v5",
                    "applied_files": applied,
                    **signature,
                }
            )
        )
    return checkout


def _reader(checkout: Path):
    def read(target):
        path, _, name = target.partition(":")[2].partition("#")
        relative = Path(f"{path}.yaml")
        return signed_rule(checkout / "us" / relative, relative, name)

    return read


@pytest.fixture(scope="module")
def checkout(tmp_path_factory):
    return write_rules(tmp_path_factory.mktemp("restated") / "rulespec-us")


def pointer(rule, *entries, file=THIS_YEAR, effective=START, **relation):
    return {
        "name": f"restates_{rule}",
        "kind": "source_relation",
        "source_relation": {
            "type": "restates",
            "target": f"us:{file}#{rule}",
            **relation,
        },
        "verification": {"effective": effective, "printed": list(entries)},
    }


def entry(excerpt, keys=None, columns=None):
    parts = {"excerpt": excerpt, "keys": keys, "columns": columns}
    return {key: value for key, value in parts.items() if value is not None}


def _read(checkout, text, *records, corpus_date=None, page=PAGE):
    result = read_restated_amounts(
        {"rules": list(records)},
        text,
        corpus_citation_path=page,
        read_rule=_reader(checkout),
        corpus_date=corpus_date,
    )
    assert all(
        issue.check == CHECK_RESTATED_AMOUNT_NOT_CONFIRMED.id for issue in result.issues
    )
    return [text[start:end] for start, end in result.spans], list(result.issues)


ELDERLY = "asset_limit_elderly_or_disabled_member"
OTHER = "asset_limit_other_households"
DEDUCTIONS = "standard_deduction_table"
SHELTER_MAXIMUM = "maximum_shelter_deduction"
OTHERS = ["other"] * 8
NET = (
    "Household Size Net Income\n1 $1,330\n2 $1,804\n3 $2,277\nEach Additional Member "
    "+$474"
)
NET_ROWS = NET.partition("\n")[2].partition("\nEach")[0]
ADDITIONAL = ["other", "other", "other", "this"]


@pytest.mark.parametrize(
    ("text", "record", "owned"),
    [
        pytest.param(
            DEDUCTION,
            pointer("standard_deduction_table", entry(DEDUCTION_ROWS, DEDUCTION_KEYS)),
            "1 to 3|$217|4|$229|5|$268|6 or more|$308",
            id="sizes-before",
        ),
        pytest.param(
            DEDUCTION_LINE,
            pointer(
                "standard_deduction_table",
                entry(DEDUCTION_LINE.partition("\n")[0], DEDUCTION_KEYS),
            ),
            "$217|1-3|$229|4|$268|5|$308|6+",
            id="sizes-behind",
        ),
        pytest.param(
            DEDUCTION_LINE,
            pointer("maximum_shelter_deduction", entry(SHELTER)),
            "$769",
            id="one-amount-with-its-words",
        ),
        pytest.param(
            ALLOTMENTS,
            pointer("maximum_allotment_table", entry(ALLOTMENT_ROWS, SIZES)),
            "1|$306|2|$562|3|$808|4|$1,023|5|$1,217|6|$1,463|7|$1,616|8|$1,841",
            id="rows-of-one-table",
        ),
        pytest.param(
            "Maximum allotment\n9-17 $225\n18+ $3,887",
            pointer(
                "maximum_allotment_additional_member",
                entry("Maximum allotment\n9-17 $225"),
            ),
            "9-17|$225",
            id="sizes-that-the-file-holds",
        ),
        pytest.param(
            ALLOTMENTS,
            pointer("maximum_allotment_cap", entry("18+ $3,887")),
            "18+|$3,887",
            id="open-size-that-the-file-holds",
        ),
        pytest.param(
            f"FFY 2027 Maximum Allotment by Household Size:\n\n{ALLOTMENT_LINES}",
            pointer(
                "maximum_allotment_table",
                entry(ALLOTMENT_LINES, [*SIZES, "other", "other"]),
            ),
            "1|2|3|4|5|6|7|8|$306|$562|$808|$1,023|$1,217|$1,463|$1,616|$1,841",
            id="sizes-in-the-line-above",
        ),
        pytest.param(
            ALLOTMENT_LINES,
            pointer(
                "maximum_allotment_cap",
                entry(ALLOTMENT_LINES, [*OTHERS, "other", "this"]),
            ),
            "18+|$3,887",
            id="one-amount-below-its-size",
        ),
        pytest.param(
            LIMITS,
            pointer(
                "asset_limit_elderly_or_disabled_member",
                entry(LIMITS, ["other", "this"], LIMIT_COLUMNS),
            ),
            "$4,750",
            id="second-column",
        ),
        pytest.param(
            LIMITS,
            pointer(
                "asset_limit_other_households",
                entry(LIMITS, ["this", "other"], LIMIT_COLUMNS),
            ),
            "$3,000",
            id="first-column",
        ),
        *(
            pytest.param(
                ONE_ROW,
                pointer(rule, entry(ONE_ROW.partition("\n")[2], keys, SIZE_COLUMNS)),
                owned,
                id=f"columns-{rule}",
            )
            for rule, keys, owned in (
                (
                    "maximum_allotment_table",
                    [*SIZES, "other", "other"],
                    "1|2|3|4|5|6|7|8|$306|$562|$808|$1,023|$1,217|$1,463|$1,616|$1,841",
                ),
                (
                    "maximum_allotment_additional_member",
                    [*OTHERS, "this", "other"],
                    "$225",
                ),
                ("maximum_allotment_cap", [*OTHERS, "other", "this"], "18+|$3,887"),
            )
        ),
        pytest.param(
            NET,
            pointer("net_income_limit_table", entry(NET_ROWS, [1, 2, 3])),
            "1|$1,330|2|$1,804|3|$2,277",
            id="heading-in-the-line-above",
        ),
        pytest.param(
            NET,
            pointer("net_income_limit_additional_member", entry(NET, ADDITIONAL)),
            "$474",
            id="row-with-words-in-place-of-a-size",
        ),
        pytest.param(
            "Standard deduction\n1 or 2 $217\n3 $217\n6 persons or more $308",
            pointer(
                "standard_deduction_table",
                entry(
                    "Standard deduction\n1 or 2 $217\n3 $217\n6 persons or more $308",
                    [[1, 2], 3, 6],
                ),
            ),
            "1 or 2|$217|3|$217|6 persons or more|$308",
            id="other-forms-of-a-size",
        ),
        pytest.param(
            CHANGE,
            pointer("maximum_shelter_deduction", entry(CHANGE, ["other", "this"])),
            "$769",
            id="new-amount-of-a-change",
        ),
        pytest.param(
            "The resource limit for households remains at $3,000. The limit where one "
            "person is age 60 or older increased to $4,750.",
            pointer(
                "asset_limit_other_households",
                entry("The resource limit for households remains at $3,000."),
            ),
            "$3,000",
            id="sentence",
        ),
        pytest.param(
            "The resource limit for households remains at $3,000. The limit where one "
            "person is age 60 or older increased to $4,750.",
            pointer(
                "asset_limit_elderly_or_disabled_member",
                entry(
                    "The limit where one person is age 60 or older increased to $4,750."
                ),
            ),
            "$4,750",
            id="sentence-behind-another-amount",
        ),
        *(
            pytest.param(
                text, pointer(SHELTER_MAXIMUM, entry(text)), "$769", id=text[:28]
            )
            for text in (
                "Effective Oct. 1, 2026, the maximum shelter deduction is $769.",
                "Maximum shelter deduction for October 2026 - September 2027: $769",
                "FFY 2027 maximum shelter deduction $769",
            )
        ),
    ],
)
def test_an_amount_that_equals_the_rule_at_its_place_is_owned(
    checkout, text, record, owned
):
    spans, issues = _read(checkout, DATED + text, record)
    assert issues == []
    assert sorted(spans) == sorted(owned.split("|"))


LAST_ROWS = "1 to 3 persons $209\n4 persons $223\n5 persons $261"
LIMIT = "The resource limit for households remains at $3,000."
FLORIDA = (
    "AG'S Without Elderly or Disabled Member $4,750\n"
    "AG'S With an Elderly or Disabled Member** $3,000"
)
AGED = "Households with a member age 60 or over\nAll other households\n$3,000 $4,750"
AGED_COLUMNS = AGED.splitlines()[:2]
NEW_YEAR = "10/1/2025 | 10/1/2026\n$769 | $744"
SIZE_ROW = "1 2 3\nGross $1,330 $1,804 $2,277\nNet $1,729 $2,345 $2,960"
GROSS = SIZE_ROW.partition("\nNet")[0]


def _size_words(words):
    text = f"Standard deduction\n1 to 3 persons $217\n{words} $229"
    return text, entry(text, [[1, 2, 3], 4])


# Name, page, rule, entry and reason. The first ones are swapped limits.
WRONG_WORDS = [
    (
        "without",
        FLORIDA,
        ELDERLY,
        entry(FLORIDA.splitlines()[0]),
        '"without" beside the amount',
    ),
    (
        "cut-behind-without",
        FLORIDA,
        ELDERLY,
        entry("Elderly or Disabled Member $4,750"),
        '"without" beside the amount',
    ),
    (
        "other-rule-without-its-words",
        FLORIDA,
        OTHER,
        entry(FLORIDA.splitlines()[1]),
        "no word that names `asset_limit_other_households` stands beside",
    ),
    (
        "heading-with-a-size",
        AGED,
        OTHER,
        entry(AGED, ["this", "other"], AGED_COLUMNS),
        "don't tell `asset_limit_other_households` from `asset_limit_elderly",
    ),
    (
        "other-heading",
        AGED,
        ELDERLY,
        entry(AGED, ["other", "this"], AGED_COLUMNS),
        '"other" beside the amount',
    ),
    (
        "condition-on-households",
        "Households with seniors $3,000",
        OTHER,
        entry("Households with seniors $3,000"),
        "no word that names `asset_limit_other_households` stands beside",
    ),
    (
        "contraction",
        "For those who don't rent: maximum shelter deduction $769",
        SHELTER_MAXIMUM,
        entry("maximum shelter deduction $769"),
        '"not" beside the amount',
    ),
    (
        "condition-behind-a-line-break",
        f"{SHELTER}\nunless the household is homeless",
        SHELTER_MAXIMUM,
        entry(SHELTER),
        '"unless" behind the amount',
    ),
    (
        "row-of-the-opposite",
        SIZE_ROW,
        "net_income_limit_table",
        entry(GROSS, [1, 2, 3], ["1", "2", "3"]),
        '"gross" beside the amount',
    ),
    (
        "row-label-below-sizes",
        SIZE_ROW,
        "net_income_limit_table",
        entry(GROSS, [1, 2, 3]),
        "not every amount has one printed household size",
    ),
    (
        "title-of-the-opposite",
        "Gross Income Limits\n\n1 $1,330\n2 $1,804\n3 $2,277",
        "net_income_limit_table",
        entry("1 $1,330\n2 $1,804\n3 $2,277", [1, 2, 3]),
        '"gross" beside the amount',
    ),
    (
        "heading-of-another-year",
        f"Maximum shelter deduction\n{NEW_YEAR}",
        SHELTER_MAXIMUM,
        entry(NEW_YEAR, ["this", "other"], ["10/1/2025", "10/1/2026"]),
        "print another date or year than 2026-10-01",
    ),
    (
        "sentence-of-another-year",
        "In FFY 2026 the maximum shelter deduction is $769.",
        SHELTER_MAXIMUM,
        entry("In FFY 2026 the maximum shelter deduction is $769."),
        "print another date or year than 2026-10-01",
    ),
    (
        "two-rules-in-the-words",
        "Homeless and maximum shelter deduction $769",
        SHELTER_MAXIMUM,
        entry("Homeless and maximum shelter deduction $769"),
        "don't tell `maximum_shelter_deduction` from `homeless_shelter_deduction`",
    ),
    (
        "amount-without-words",
        "$769",
        SHELTER_MAXIMUM,
        entry("$769"),
        "no word that names `maximum_shelter_deduction` stands beside",
    ),
    (
        "heading-of-the-other-rule",
        LIMITS,
        ELDERLY,
        entry(LIMITS, ["this", "other"], LIMIT_COLUMNS),
        "don't tell `asset_limit_elderly_or_disabled_member` from",
    ),
    # Sizes with words that open or limit them, or none.
    *(
        (words, text, DEDUCTIONS, quote, reason)
        for words, reason in (
            ("4 persons or more", r"the sizes \[4\] aren't those printed"),
            ("4 persons and over", r"the sizes \[4\] aren't those printed"),
            ("4 (or more) persons", r"the sizes \[4\] aren't those printed"),
            ("4 plus persons", r"the sizes \[4\] aren't those printed"),
            ("More than 4 persons", "words beside the size 4 change it"),
            ("Fewer than 4 persons", "words beside the size 4 change it"),
            ("4 or fewer persons", "words beside the size 4 change it"),
            ("4 to 5 or more", "words beside the size 4 change it"),
            ("4 or 6", "words beside the size 4 change it"),
        )
        for text, quote in [_size_words(words)]
    ),
    (
        "table-without-a-size",
        CHANGE.replace("shelter", "standard"),
        DEDUCTIONS,
        entry(CHANGE.replace("shelter", "standard"), ["other", [1, 2, 3]]),
        "not every amount has one printed household size",
    ),
    (
        "number-that-is-no-size",
        "Standard deduction\n4 persons $229\nof 150 percent, 5 persons $268",
        DEDUCTIONS,
        entry("4 persons $229\nof 150 percent, 5 persons $268", [4, 5]),
        "a number that is no household size stands between the amounts",
    ),
    # Headings.
    (
        "one-heading",
        LIMITS,
        ELDERLY,
        entry(LIMITS, ["other", "this"], [LIMIT_COLUMNS[0]]),
        "must list two or more printed headings",
    ),
    (
        "two-rows-below-headings",
        f"{LIMITS}\n\nOld $3,000 $4,500",
        ELDERLY,
        entry(
            f"{LIMITS}\n\nOld $3,000 $4,500",
            ["other", "this", "other", "other"],
            LIMIT_COLUMNS,
        ),
        "needs one heading for each of the 4 amounts",
    ),
    (
        "two-sizes-in-a-heading",
        "Size 1 and 2\nSize 3\nStandard deduction $217 $217",
        DEDUCTIONS,
        entry(
            "Size 1 and 2\nSize 3\nStandard deduction $217 $217",
            [1, 3],
            ["Size 1 and 2", "Size 3"],
        ),
        "a heading of `columns` holds two household sizes",
    ),
    (
        "size-in-the-row-and-the-column",
        "Size 1\nSize 3\nStandard deduction 4 $217 $217",
        DEDUCTIONS,
        entry(
            "Size 1\nSize 3\nStandard deduction 4 $217 $217",
            [1, 3],
            ["Size 1", "Size 3"],
        ),
        "other words or numbers stand in the row below the headings",
    ),
    (
        "words-between-the-columns",
        "Size 1\nSize 3\nStandard deduction $217 up to $217",
        DEDUCTIONS,
        entry(
            "Size 1\nSize 3\nStandard deduction $217 up to $217",
            [1, 3],
            ["Size 1", "Size 3"],
        ),
        "other words or numbers stand in the row below the headings",
    ),
    (
        "heading-without-a-size",
        "Standard deduction\nSize 1\nBig\n$217 $217",
        DEDUCTIONS,
        entry("Size 1\nBig\n$217 $217", [1, 3], ["Size 1", "Big"]),
        "no household size is printed for",
    ),
    # Keys.
    (
        "keys-without-the-rule",
        DEDUCTION,
        DEDUCTIONS,
        entry(DEDUCTION, ["other"] * 4),
        "`keys` must name the rule's amount",
    ),
    (
        "keys-with-a-word",
        DEDUCTION,
        DEDUCTIONS,
        entry(DEDUCTION, [[1, 2, 3], 4, 5, "this"]),
        "or the household sizes of the rule's table",
    ),
    (
        "keys-with-a-size-for-a-single-amount",
        CHANGE,
        SHELTER_MAXIMUM,
        entry(CHANGE, ["other", 1]),
        "is `other`, or `this`",
    ),
    (
        "two-keys-for-a-single-amount",
        CHANGE,
        SHELTER_MAXIMUM,
        entry(CHANGE, ["this", "this"]),
        "`keys` must name the rule's amount once",
    ),
    (
        "row-cut-in-front",
        LIMITS,
        ELDERLY,
        entry("$4,750"),
        "another amount stands directly beside the excerpt",
    ),
]


@pytest.mark.parametrize(
    ("text", "record", "reason"),
    [
        pytest.param(
            DEDUCTION.replace("$229", "$228"),
            pointer(
                "standard_deduction_table",
                entry(DEDUCTION_ROWS.replace("$229", "$228"), DEDUCTION_KEYS),
            ),
            r"prints \$228 there, and `standard_deduction_table` has 229",
            id="one-number-changed",
        ),
        pytest.param(
            DEDUCTION,
            pointer(
                "standard_deduction_table", entry(DEDUCTION_ROWS, [[1, 2], 3, 4, 5])
            ),
            r"sizes \[1, 2\] aren't those printed for \$217",
            id="other-sizes-than-printed",
        ),
        pytest.param(
            SWAPPED_LIMITS,
            pointer(
                "asset_limit_elderly_or_disabled_member",
                entry(SWAPPED_LIMITS, ["other", "this"], LIMIT_COLUMNS),
            ),
            r"prints \$3,000 there, and .* has 4750",
            id="page-swaps-the-limits",
        ),
        pytest.param(
            SWAPPED_LIMITS,
            pointer(
                "asset_limit_elderly_or_disabled_member",
                entry(
                    SWAPPED_LIMITS,
                    ["this", "other"],
                    [
                        "HOUSEHOLD RESOURCE LIMIT ELDERLY/DISABLED",
                        "HOUSEHOLD RESOURCE LIMIT",
                    ],
                ),
            ),
            "page must show where each one begins",
            id="headings-cut-at-another-word",
        ),
        pytest.param(
            LIMITS,
            pointer(
                "asset_limit_other_households", entry(LIMITS.removesuffix(" $4,750"))
            ),
            "another amount stands directly beside the excerpt",
            id="row-cut-short",
        ),
        pytest.param(
            "The limits are $3,000. $4,750 is the higher one.",
            pointer("asset_limit_other_households", entry("The limits are $3,000")),
            "another amount stands directly beside the excerpt",
            id="no-words-behind-the-sentence",
        ),
        pytest.param(
            DOUBLED,
            pointer("net_income_limit_table", entry(DOUBLED, [1, 2, 3])),
            r"prints \$2,660 there, and .* has 1330 .* multiplied",
            id="multiple",
        ),
        pytest.param(
            "Homeless Household Shelter Allowance $206",
            pointer(
                "homeless_shelter_deduction",
                entry("Homeless Household Shelter Allowance $206"),
            ),
            r"prints \$206 there, and .* has 205\.66 .* [Rr]ounded",
            id="rounded",
        ),
        # Last year's rule has no end; it doesn't count on this year's page.
        pytest.param(
            "The resource limit for an elderly or disabled member is $4,500.",
            pointer(
                "asset_limit_elderly_or_disabled_member",
                entry(
                    "The resource limit for an elderly or disabled member is $4,500."
                ),
                file=LAST_YEAR,
            ),
            "the day on which a version of the rule .* starts",
            id="amount-of-last-year",
        ),
        pytest.param(
            f"Standard deduction\n{LAST_ROWS}",
            pointer(
                "standard_deduction_table",
                entry(f"Standard deduction\n{LAST_ROWS}", [[1, 2, 3], 4, 5]),
                file=LAST_YEAR,
            ),
            "the day on which a version of the rule .* starts",
            id="table-of-last-year",
        ),
        pytest.param(
            "Maximum Shelter Deduction $744",
            pointer(
                "maximum_shelter_deduction",
                entry("Maximum Shelter Deduction $744"),
                file=LAST_YEAR,
                effective="2025-10-01",
            ),
            "the page doesn't print `effective`, 2025-10-01, as a start",
            id="date-that-the-page-does-not-print",
        ),
        pytest.param(
            "The maximum shelter deduction, effective October 1, 2025, is $744.",
            pointer(
                "maximum_shelter_deduction",
                entry(
                    "The maximum shelter deduction, effective October 1, 2025, is $744."
                ),
                file=LAST_YEAR,
                effective="2025-10-01",
            ),
            "the page has a later date, 2026-10-01",
            id="former-date-of-the-page",
        ),
        pytest.param(
            CHANGE,
            pointer("maximum_shelter_deduction", entry(CHANGE, ["this", "other"])),
            r"\$744 stands there as the former amount; mark it `former`",
            id="former-amount-of-a-change",
        ),
        pytest.param(
            CHANGE.replace("$744 to $769", "$769 to $780"),
            pointer(
                "maximum_shelter_deduction",
                entry("The maximum shelter deduction increased from $769"),
            ),
            r"\$769 stands there as the former amount",
            id="former-amount-alone",
        ),
        # Amounts at the wrong words.
        *(
            pytest.param(text, pointer(rule, quote), reason, id=name)
            for name, text, rule, quote, reason in WRONG_WORDS
        ),
        pytest.param(
            DEDUCTION,
            pointer(
                "standard_deduction_table", entry(DEDUCTION_ROWS, [[1, 2, 3], 4, 5])
            ),
            "prints 4 amounts; `keys` needs one item for each",
            id="too-few-keys",
        ),
        pytest.param(
            DEDUCTION,
            {
                **pointer("x", entry(DEDUCTION_ROWS, DEDUCTION_KEYS)),
                "source_relation": {"type": "cites", "target": f"us:{THIS_YEAR}#x"},
            },
            "only a record of type `restates`",
            id="other-relation",
        ),
        pytest.param(
            "Households of any size $217 $217 $217",
            pointer(
                "standard_deduction_table",
                entry("Households of any size $217 $217 $217", [1, 2, 3]),
            ),
            "not every amount has one printed household size",
            id="no-printed-sizes",
        ),
        pytest.param(
            "9-17 $225 per additional member of 2 homes, or 3 $217",
            pointer(
                "standard_deduction_table",
                entry(
                    "9-17 $225 per additional member of 2 homes, or 3 $217",
                    ["other", 3],
                ),
            ),
            "not every amount has one printed household size",
            id="two-sizes-between-amounts",
        ),
        pytest.param(
            f"{SHELTER}\n{SHELTER}",
            pointer("maximum_shelter_deduction", entry(SHELTER)),
            "stands 2 times on the page",
            id="place-not-unique",
        ),
        pytest.param(
            f"{SHELTER}.50",
            pointer("maximum_shelter_deduction", entry(SHELTER)),
            "stands 0 times on the page",
            id="amount-cut-short",
        ),
        pytest.param(
            "The budget of the program is $769 million.",
            pointer(
                "maximum_shelter_deduction",
                entry("The budget of the program is $769 million."),
            ),
            "whole amounts with a dollar sign",
            id="scaled-amount",
        ),
        *(
            pytest.param(
                f"Maximum Shelter Deduction $769{scale}",
                pointer("maximum_shelter_deduction", quote),
                "whole amounts with a dollar sign",
                id=f"amount-with{scale}",
            )
            for scale, quote in (
                ("K", entry("Maximum Shelter Deduction $769K")),
                (" M", entry("Maximum Shelter Deduction $769")),
            )
        ),
        pytest.param(
            "The threshold is 769 dollars.",
            pointer(
                "maximum_shelter_deduction", entry("The threshold is 769 dollars.")
            ),
            "whole amounts with a dollar sign",
            id="no-dollar-sign",
        ),
        pytest.param(
            "Shelter maximum for 7+ $769",
            pointer("maximum_shelter_deduction", entry("7+ $769")),
            "has no rule for the number 7 beside the amount",
            id="size-that-the-file-lacks",
        ),
        pytest.param(
            SHELTER,
            pointer("maximum_shelter_deduction", {"excerpt": SHELTER, "amount": 769}),
            "an entry has `excerpt`",
            id="amount-in-the-entry",
        ),
        pytest.param(
            SHELTER,
            pointer("maximum_shelter_deduction"),
            "`printed` must be a list of entries",
            id="no-entry",
        ),
        *(
            pytest.param(
                SHELTER, pointer(name, entry(SHELTER)), "can't be compared", id=name
            )
            for name in (
                "derived_amount",
                "additional_member_minimum_household_size",
                "missing",
            )
        ),
        pytest.param(
            SHELTER,
            pointer("no_amount", entry(SHELTER)),
            "a version of the rule with a plain amount or table",
            id="rule-with-a-formula",
        ),
        pytest.param(
            SHELTER,
            pointer("x", entry(SHELTER), target="us-ca:policies/example/amounts#x"),
            "must be a rule of the country",
            id="rule-of-a-state",
        ),
    ],
)
def test_an_amount_that_is_not_the_rules_is_refused(checkout, text, record, reason):
    spans, [issue] = _read(checkout, DATED + text, record)
    assert spans == []
    assert issue.startswith('[complete-source-unit:restated-amount] "restates_')
    assert re.search(reason, issue), issue


def test_the_corpus_date_can_be_the_start(checkout):
    record = pointer("standard_deduction_table", entry(DEDUCTION_ROWS, DEDUCTION_KEYS))
    _spans, [issue] = _read(checkout, DEDUCTION, record)
    assert "the page doesn't print `effective`, 2026-10-01, as a start" in issue
    spans, issues = _read(checkout, DEDUCTION, record, corpus_date=date(2026, 10, 1))
    assert issues == [] and "$268" in spans
    # A later corpus date is a later start.
    text = f"{DATED}{DEDUCTION}"
    _spans, [issue] = _read(checkout, text, record, corpus_date=date(2027, 10, 1))
    assert "the page has a later date, 2027-10-01" in issue


@pytest.mark.parametrize(
    ("page", "rule", "text", "reason"),
    [
        (PAGE, "maximum_shelter_deduction_alaska", "Shelter $1,229", "another area"),
        (PAGE, "maximum_shelter_deduction", f"Alaska {SHELTER}", '"alaska" beside'),
        ("us-ak/manual/snap/1", "maximum_shelter_deduction", SHELTER, "another area"),
        (
            "us-ak/manual/snap/1",
            "maximum_shelter_deduction_alaska",
            "Alaska maximum shelter deduction $1,229",
            None,
        ),
        # A national rule beside rules of areas.
        ("us-ak/manual/snap/1", "asset_limit_other_households", LIMIT, None),
        ("us-gu/manual/snap/1", "maximum_shelter_deduction", SHELTER, None),
    ],
)
def test_a_rule_of_an_area_counts_there_only(checkout, page, rule, text, reason):
    spans, issues = _read(checkout, DATED + text, pointer(rule, entry(text)), page=page)
    if reason is None:
        assert issues == [] and len(spans) == 1
    else:
        assert spans == [] and reason in issues[0]


@pytest.mark.parametrize(
    ("page", "rule", "text", "confirmed"),
    [
        # The mainland's rule names its States, and a letter from there doesn't.
        (PAGE, "shelter_cap_48_states_dc", "Shelter cap $769", True),
        ("us-ak/manual/snap/1", "shelter_cap_48_states_dc", "Shelter cap $769", False),
        # The mainland's rule has no counterpart for the area.
        (PAGE, "pantry_limit_48_states_dc", "Pantry limit $500", True),
        (
            "us-ak/manual/snap/1",
            "pantry_limit_48_states_dc",
            "Pantry limit $500",
            False,
        ),
        # A page of Alaska has to name it, because the file has both rules.
        ("us-ak/manual/snap/1", "shelter_cap_alaska", "Shelter cap $1,229", False),
        (
            "us-ak/manual/snap/1",
            "shelter_cap_alaska",
            "Alaska shelter cap $1,229",
            True,
        ),
    ],
)
def test_the_words_tell_the_rules_of_two_areas_apart(
    checkout, page, rule, text, confirmed
):
    record = pointer(rule, entry(text), file=AREAS)
    spans, issues = _read(checkout, DATED + text, record, page=page)
    assert (len(spans), issues == []) == (int(confirmed), confirmed)
    if not confirmed:
        assert re.search("don't tell `shelter_cap_alaska` from|another area", issues[0])


def test_the_rule_of_an_area_can_stand_in_another_file(checkout):
    record = pointer(
        "maximum_allotment_table", entry(ALLOTMENTS, [*SIZES, *["other"] * 2])
    )
    spans, issues = _read(checkout, DATED + ALLOTMENTS, record)
    assert issues == [] and "$306" in spans
    spans, [issue] = _read(
        checkout, DATED + ALLOTMENTS, record, page="us-ak/manual/snap/1"
    )
    assert (
        spans == [] and "`maximum_allotment_table` is a rule of another area" in issue
    )


@pytest.mark.parametrize("change", ["unsigned", "edited", "no-manifest"])
def test_only_a_rule_with_a_signed_manifest_counts(tmp_path, change):
    checkout = write_rules(tmp_path / "rulespec-us", signed=change != "unsigned")
    if change == "edited":
        path = checkout / f"us/{THIS_YEAR}.yaml"
        path.write_text(path.read_text() + "# edited\n")
    if change == "no-manifest":
        (checkout / f".axiom/encoding-manifests/us/{THIS_YEAR}.json").unlink()
    record = pointer("maximum_shelter_deduction", entry(SHELTER))
    spans, [issue] = _read(checkout, DATED + DEDUCTION_LINE, record)
    assert spans == [] and "the rule can't be compared: its file" in issue


@pytest.mark.parametrize(
    ("text", "starts"),
    [
        ("EFFECTIVE OCTOBER 1, 2026", True),
        ("the period of October 1, 2026, through September 30, 2027", True),
        ("Effective Date: 10/1/2026", True),
        ("Beginning October 2026, the limit is higher.", True),
        ("effective 10/1/26", True),
        ("effective Oct. 1, 2026", True),
        ("effective October 1st, 2026", True),
        ("effective 10-1-2026", True),
        ("the 1st day of October, 2026", True),
        ("no longer effective October 1, 2026", False),
        ("from 10/1/2025 to 10/1/2026", False),
        ("10/1/2025 - 10/1/2026", False),
        ("households with 10 or 12 members", False),
    ],
)
def test_a_start_is_read_in_every_printed_form(text, starts):
    day = date(2026, 10, 1)
    assert prints_start(text, day) is starts
    later = later_start(f"Effective October 1, 2025. {text}", date(2025, 10, 1))
    assert later == (str(day) if starts else None)
    assert later_start(text, day) is None


@pytest.mark.parametrize(
    ("text", "later"),
    [
        ("FFY 2027 amounts", "fiscal year 2027"),
        ("FY 2026-27 amounts", "fiscal year 2027"),
        ("FFY 2027 - 12 months", "fiscal year 2027"),
        ("FY\u201927 amounts", "fiscal year 2027"),
        ("The 2027 amounts", "2027"),
        ("The 2029 amounts", "2029"),
        ("8 1841 6037 4644\n9 2066 6653 5118", None),
        ("October first, 2026", "2026-10-01"),
        ("October 2026 changes", "2026-10-01"),
        ("Changes of 11/2026", "2026-11-01"),
        ("Until September 30, 2026, call us. In FFY 2026 nothing changes.", None),
        ("Call 2027 of 2,027 people; $2027 or 2027% is no year.", "2027"),
        ("$2027 or 2027% is no year.", None),
    ],
)
def test_a_later_year_is_a_later_date(text, later):
    dated = f"Effective October 1, 2025. {text}"
    assert later_start(dated, date(2025, 10, 1)) == later


def test_the_search_for_later_dates_reads_the_page_once():
    text = "\n".join(
        f"Call by {month}/{day}/{year}."
        for year in range(2030, 2036)
        for month in range(1, 13)
        for day in range(1, 13)
    )
    assert len(text) > 15_000
    began = time.process_time()
    assert later_start(text, date(2026, 10, 1)) is None
    assert time.process_time() - began < 3


GRANT = "The rent grant increased from $744 to $769."
OCTOBER = date(2026, 10, 1)


@pytest.mark.parametrize(
    ("text", "rule", "keys", "columns", "owned"),
    [
        (GRANT, "rent_grant", ["former", "this"], None, ["$744", "$769"]),
        (
            "The rent grant is $769 from $744.",
            "rent_grant",
            ["this", "former"],
            None,
            ["$744", "$769"],
        ),
        (
            "Rent grant $769\nRent grant before $744",
            "rent_grant",
            ["this", "former"],
            None,
            ["$744", "$769"],
        ),
        (
            "Family grant\nOld: 1 to 2 persons\nNew: 1 to 2 persons\n$209 $217",
            "family_grant_table",
            [{"former": [1, 2]}, [1, 2]],
            ["Old: 1 to 2 persons", "New: 1 to 2 persons"],
            ["$209", "$217", "1 to 2", "1 to 2"],
        ),
    ],
)
def test_a_marked_former_amount_is_the_version_directly_before(
    checkout, text, rule, keys, columns, owned
):
    quote = text if columns is None else text.partition("\n")[2]
    record = pointer(rule, entry(quote, keys, columns), file=BOTH_YEARS)
    spans, issues = _read(checkout, text, record, corpus_date=OCTOBER)
    assert issues == [] and sorted(spans) == sorted(owned)


@pytest.mark.parametrize(
    ("text", "rule", "keys", "dated", "reason"),
    [
        # Before the new version starts, the former amount is still in force.
        (
            GRANT,
            "rent_grant",
            ["former", "this"],
            date(2026, 8, 31),
            "is dated 2026-08-31",
        ),
        (GRANT, "rent_grant", ["former", "this"], None, "has no date"),
        # Another amount than the version directly before.
        (
            GRANT.replace("744", "700"),
            "rent_grant",
            ["former", "this"],
            OCTOBER,
            "has 744 directly before",
        ),
        (
            GRANT.replace("744", "745"),
            "rent_grant",
            ["former", "this"],
            OCTOBER,
            "has 744 directly before",
        ),
        (
            GRANT.replace("769", "770"),
            "rent_grant",
            ["former", "this"],
            OCTOBER,
            "has 769 from",
        ),
        # The version before ended a year earlier, or there is none.
        (
            GRANT.replace("rent", "heat"),
            "heat_grant",
            ["former", "this"],
            OCTOBER,
            "no plain amount for it directly before",
        ),
        (
            CHANGE,
            SHELTER_MAXIMUM,
            ["former", "this"],
            OCTOBER,
            "no plain amount for it directly before",
        ),
        # It needs the new amount beside it, for the same sizes.
        (
            GRANT,
            "rent_grant",
            ["former", "other"],
            OCTOBER,
            "must name the rule's amount",
        ),
        (
            "Family grant\n1 person $209\n2 persons $217\n3 persons $229",
            "family_grant_table",
            [{"former": 1}, 2, 3],
            OCTOBER,
            "needs the new one of its sizes beside it",
        ),
        (
            "Family grant\n1 person $209\n3 persons $223\n1 person $217\n3 persons $229",
            "family_grant_table",
            [{"former": 3}, {"former": 1}, 1, 3],
            OCTOBER,
            r"the sizes \[3\] aren't those printed for \$209",
        ),
        (GRANT, "rent_grant", [{"former": 1}, "this"], OCTOBER, "`this` or `former`"),
        # A range that begins with the rule's amount.
        (
            "The rent grant is $769 to $900.",
            "rent_grant",
            ["this", "other"],
            OCTOBER,
            '"to" behind the amount',
        ),
    ],
)
def test_any_other_former_amount_stays_asked(checkout, text, rule, keys, dated, reason):
    file = THIS_YEAR if rule == SHELTER_MAXIMUM else BOTH_YEARS
    record = pointer(rule, entry(text, keys), file=file)
    spans, [issue] = _read(checkout, DATED + text, record, corpus_date=dated)
    assert spans == [] and re.search(reason, issue), issue


# The examples of the reviews of this check, each beside the date of the rule.
CONFIRMED_BY_CHANCE = [
    (
        "Households are required to report if any member of the FNS unit receives "
        "lottery/gambling winnings of $4,750 or more.",
        ELDERLY,
        "$4,750",
    ),
    ("The county pays $3,000 per household for burial costs.", OTHER, "$3,000"),
    (
        "The state supplement is $225 per member.",
        "maximum_allotment_additional_member",
        "$225",
    ),
    ("Maximum utility allowance $769", SHELTER_MAXIMUM, "$769"),
    ("Maximum child care deduction $769", SHELTER_MAXIMUM, "$769"),
    ("Maximum income $769", SHELTER_MAXIMUM, "$769"),
    ("Cap on burial costs $3,887", "maximum_allotment_cap", "$3,887"),
    ("Additional child $225", "maximum_allotment_additional_member", "$225"),
    ("Report within 60 days. Winnings within 60 days: $4,750", ELDERLY, "$4,750"),
]
WITH_A_CONDITION = [
    f"The maximum shelter deduction is $769 {condition}."
    for condition in (
        "for households that pay rent",
        "when the household pays rent",
        "if the household pays rent",
        "that renters get",
        "\nfor renters",
        "\nHouseholds that rent get it",
        "per week",
        "a week",
        "each quarter",
        "to renters",
        "once the household pays rent",
        "plus utilities",
        "or more",
        "*",
        "(only renters)",
    )
] + [
    "Twice the maximum shelter deduction: $769",
    "200% of the maximum shelter deduction: $769",
    "1/2 of the maximum shelter deduction: $769",
    "Last maximum shelter deduction: $769",
    "Half of the maximum shelter deduction is $769.",
    "If the household pays rent, the maximum shelter deduction is $769.",
    "The maximum shelter deduction is $769 for U.S. Citizens.",
    "Households without U.S. Citizens: maximum shelter deduction $769",
]
OF_ANOTHER_YEAR = [
    "Maximum shelter deduction FFY 2026\n$769",
    "Maximum shelter deduction 2026\n$769",
    "October 1, 2026: maximum shelter deduction FY2025-26 $769",
    "On October 1, 2026, the maximum shelter deduction of October 2025 is $769.",
]


@pytest.mark.parametrize(
    ("text", "rule", "amount"),
    [
        *CONFIRMED_BY_CHANCE,
        *(
            (text, SHELTER_MAXIMUM, "$769")
            for text in WITH_A_CONDITION + OF_ANOTHER_YEAR
        ),
    ],
)
def test_the_examples_of_the_reviews_are_refused_and_asked_for(
    checkout, text, rule, amount
):
    quotes = {
        text,
        text.partition("\n")[2] or text,
        text[: text.index(amount)] + amount,
    }
    for quote in sorted(quotes):
        record = pointer(rule, entry(quote))
        analysis = _analysis(module(OWN, record), DATED + text, _reader(checkout))
        assert analysis.restated_amount_spans == ()
        assert float(amount[1:].replace(",", "")) in _missing(analysis)


@pytest.mark.parametrize(
    "text",
    [
        "Beginning January 2030 the limit will increase from $500 to $1,000.",
        "On January 1 2030 the limit will increase from $500 to $1,000.",
        "Next year the limit will increase from $500 to $1,000.",
        "On approval by the department the grant is automatically increased from $500 "
        "to $1,000.",
        "Provided the State agrees the grant increased from $500 to $1,000.",
        "The grant is hereby increased from $500 to $1,000.",
        "If both spouses apply:\n(a) the limit increased from $500 to $1,000; and",
        "For couples:\n\n- the limit increased from $500 to $1,000.",
        "The limit increased from $500 to $1,000 (Table 3, couples only).",
        "The limit increased from $500 to $1,000.",
    ],
)
def test_every_former_amount_without_a_record_is_asked_for(checkout, text):
    analysis = _analysis(module(_parameter("limit", 1000)), text, _reader(checkout))
    assert _missing(analysis) & {500.0, 1000.0} == {500.0}


@pytest.mark.parametrize("word", EVERYWHERE)
def test_a_word_of_every_program_names_no_rule_alone(checkout, word):
    record = pointer(f"{word}_threshold", entry(f"{word} $2,000"), file=THRESHOLDS_OF)
    spans, [issue] = _read(checkout, f"{DATED}The {word} $2,000", record)
    assert spans == [] and f"no word that names `{word}_threshold` stands" in issue
    text = f"{word} threshold $2,000"
    record = pointer(f"{word}_threshold", entry(text), file=THRESHOLDS_OF)
    assert _read(checkout, DATED + text, record) == (["$2,000"], [])


def test_a_module_of_confirmed_pointers_alone_does_not_land(checkout):
    record = pointer(SHELTER_MAXIMUM, entry(SHELTER))
    assert _read(checkout, DATED + SHELTER, record) == (["$769"], [])
    refusal = zero_rule_admission_refusal(module(record))
    assert "[admission:zero-rule-module/pointers-only]" in refusal
    assert zero_rule_admission_refusal(module(OWN, record)) is None


# -- numeric recall ------------------------------------------------------------

_MISSING = re.compile(r"numeric value (\S+) has no named scalar representation")
AMOUNTS = {217.0, 229.0, 268.0, 308.0}


def module(*records, citation=PAGE, **more):
    verification = {"corpus_citation_path": citation}
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {"source_verification": verification, **more},
            "rules": list(records),
        },
        sort_keys=False,
    )


def _analysis(content, text, read_rule=None):
    return sc.analyze_complete_source_unit(
        content,
        text,
        corpus_citation_path=PAGE,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text,
            profile=vp._numeric_profile_for_citation_path(PAGE),
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        read_restated_rule=read_rule,
    )


def _missing(analysis):
    found = (_MISSING.search(issue) for issue in analysis.issues)
    return {float(match[1]) for match in found if match}


OWN = _parameter("calfresh_minimum_benefit", 25)
TABLE = pointer("standard_deduction_table", entry(DEDUCTION_ROWS, DEDUCTION_KEYS))


def test_numeric_recall_asks_no_rule_for_a_confirmed_table(checkout):
    text = f"\n {DATED}{DEDUCTION}"
    content = module(OWN, TABLE)
    before = _analysis(content, text)
    assert AMOUNTS <= _missing(before) and before.restated_amount_spans == ()
    after = _analysis(content, text, _reader(checkout))
    assert not AMOUNTS & _missing(after)
    assert _missing(after) < _missing(before)
    stripped = text.strip()
    owned = [stripped[start:end] for start, end in after.restated_amount_spans]
    assert owned[:2] == ["1 to 3", "$217"]


def test_one_changed_number_leaves_the_table_without_an_owner(checkout):
    changed = DEDUCTION.replace("$229", "$228")
    record = pointer(
        "standard_deduction_table", entry(changed.partition("\n")[2], DEDUCTION_KEYS)
    )
    analysis = _analysis(module(OWN, record), DATED + changed, _reader(checkout))
    assert {217.0, 228.0, 268.0, 308.0} <= _missing(analysis)
    checks = [getattr(issue, "check", None) for issue in analysis.issues]
    assert checks.count(CHECK_RESTATED_AMOUNT_NOT_CONFIRMED.id) == 1


def test_an_equal_number_elsewhere_keeps_its_demand(checkout):
    text = f"{DATED}{DEDUCTION}\n\nA county may keep $268 of each repayment."
    analysis = _analysis(module(OWN, TABLE), text, _reader(checkout))
    assert _missing(analysis) & AMOUNTS == {268.0}


@pytest.mark.parametrize(
    "verification",
    [None, {"values": {"maximum_shelter_deduction": 769}}, {"effective": START}],
)
def test_a_record_without_quoted_places_is_read_as_before(checkout, verification):
    record = pointer("maximum_shelter_deduction")
    del record["verification"]
    if verification is not None:
        record["verification"] = verification
    text = f"{DATED}The minimum is $25. {SHELTER}"
    content = module(OWN, record)
    assert _analysis(content, text, _reader(checkout)) == _analysis(content, text)


# -- the pipeline, the metrics and the instructions ----------------------------


@pytest.fixture
def bound(tmp_path):
    """A checkout with the federal files, and a release that holds the page."""

    checkout = write_rules(tmp_path / "rulespec-us")
    body = f"\n{DATED}{DEDUCTION}"
    release = _write_test_corpus_release(
        tmp_path, [{"citation_path": PAGE, "body": body}]
    )
    return checkout, release, body


def test_the_pipeline_finds_the_rule_in_the_checkout(tmp_path, bound):
    checkout, release, _body = bound
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=checkout / "us-ca",
        axiom_rules_path=tmp_path,
        local_corpus_release=release,
        enable_oracles=False,
        require_complete_source_unit=True,
    )

    def missing():
        with vp._authoritative_corpus_scope(release):
            return _missing(
                pipeline._complete_source_unit_analysis(
                    module(OWN, TABLE), validation_source_texts=None, test_cases=[]
                )
            )

    assert not AMOUNTS & missing()
    (checkout / f".axiom/encoding-manifests/us/{THIS_YEAR}.json").unlink()
    assert AMOUNTS <= missing()


def test_a_target_that_the_checkout_lacks_is_named(checkout):
    def read(target):
        return vp.signed_rule_in_checkout(target, policy_repo_path=checkout / "us")

    assert read(f"us:{THIS_YEAR}#maximum_shelter_deduction").name == (
        "maximum_shelter_deduction"
    )
    assert "isn't in this checkout" in read("us:policies/none#x")
    assert "names no rule" in read(f"us:{THIS_YEAR}")
    assert "names no rule" in read("us:../outside#x")


def test_the_occurrence_count_leaves_out_the_same_places(tmp_path, bound):
    checkout, release, body = bound
    content = module(OWN, TABLE)
    artifact = tmp_path / "policies" / "example.yaml"
    artifact.parent.mkdir()
    artifact.write_text(content)
    spans = _analysis(content, body, _reader(checkout)).restated_amount_spans

    def missing(details):
        passed = vp.ValidationResult("ci", True, issues=[], details=details)
        with (
            patch.object(
                vp.ValidatorPipeline,
                "_run_compile_check",
                return_value=vp.ValidationResult("compile", True, issues=[]),
            ),
            patch.object(vp.ValidatorPipeline, "_run_ci", return_value=passed),
        ):
            metrics = evals.evaluate_artifact(
                rulespec_file=artifact,
                policy_repo_root=checkout / "us-ca",
                axiom_rules_path=tmp_path,
                source_text=body,
                source_citation_path=PAGE,
                local_corpus_release=release,
                require_complete_source_unit=True,
                skip_reviewers=True,
            )
        return " ".join(metrics.numeric_occurrence_issues)

    assert "value 217 appears" in missing({})
    assert "value 217 appears" not in missing({"restated_amount_spans": list(spans)})


def test_the_instructions_show_the_form_that_the_check_reads(tmp_path):
    guidance = restated_amounts_guidance("The grant is $411.", PAGE)
    example = guidance.partition("```yaml\n")[2].partition("  ```")[0]
    [record] = yaml.safe_load(example)
    [quoted] = record["verification"]["printed"]
    table = _parameter(
        "family_grant_table",
        {1: 411, 2: 411, 3: 411, 4: 426, 5: 470},
        start="2030-10-01",
        end=None,
    )
    with patch.dict(FEDERAL, {"policies/example-agency/2031-amounts": [table]}):
        checkout = write_rules(tmp_path / "rulespec-us")
    text = f"Effective October 1, 2030:\n\n{quoted['excerpt']}"
    spans, issues = _read(checkout, text, record)
    assert issues == [] and "$470" in spans


def test_the_instructions_are_given_only_where_they_can_apply(tmp_path):
    heading = "Amounts that this page repeats from a rule of the country"
    text = "The minimum is $25."

    def prompt(citation=PAGE, *, source_text=text, complete=True):
        return _prompt(
            tmp_path,
            complete=complete,
            source_text=source_text,
            corpus_citation_path=citation,
        )

    assert heading in prompt()
    assert "target: us:policies/example-agency" in prompt()
    assert heading not in prompt(complete=False)
    assert heading not in prompt(source_text="The minimum is unchanged.")
    assert heading not in prompt("us/guidance/example/memo")
