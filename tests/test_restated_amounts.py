"""Amounts that a page repeats from a signed rule, read at their place (#3182).

The tables are short pieces of California's ACIN I-40-26 and of the federal
amounts that it repeats. The changed amounts and the other pages are made up.
"""

import functools
import hashlib
import json
import re
from datetime import date
from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.restated_amounts import (
    CHECK_RESTATED_AMOUNT_NOT_CONFIRMED,
    read_restated_amounts,
    restated_amounts_guidance,
    signed_rule,
    start_dates,
)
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
TWO_ROWS = (
    " ".join(SIZE_COLUMNS) + "\n\n"
    "Max $306 $562 $808 $1,023 $1,217 $1,463 $1,616 $1,841 $225 $3,887\n\n"
    "IRT $1,729 $2,345 $2,960 $3,575 $4,191 $4,806 $5,421 $6,037 $616 $12,197"
)
CHANGE = "The maximum shelter deduction increased from $744 to $769."
DOUBLED = "Household Size Gross Income\n1 $2,660\n2 $3,608\n3 $4,554"
SHELTER = "Maximum Shelter Deduction $769"

THIS_YEAR = "policies/example/amounts-2027"
LAST_YEAR = "policies/example/amounts-2026"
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


FEDERAL = {
    THIS_YEAR: [
        _parameter(
            "standard_deduction_table", {1: 217, 2: 217, 3: 217, 4: 229, 5: 268, 6: 308}
        ),
        _parameter("maximum_shelter_deduction", 769),
        _parameter("homeless_shelter_deduction", 205.66),
        _parameter("asset_limit_elderly_or_disabled_member", 4750),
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
        _parameter("no_amount", "standard_deduction_table[1]"),
        {**_parameter("derived_amount", 769), "kind": "derived"},
    ],
    LAST_YEAR: [
        _parameter(
            "maximum_shelter_deduction", 744, start="2025-10-01", end="2026-09-30"
        )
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


def _read(checkout, text, *records, corpus_date=None):
    result = read_restated_amounts(
        {"rules": list(records)},
        text,
        corpus_citation_path=PAGE,
        read_rule=_reader(checkout),
        corpus_date=corpus_date,
    )
    assert all(
        issue.check == CHECK_RESTATED_AMOUNT_NOT_CONFIRMED.id for issue in result.issues
    )
    return [text[start:end] for start, end in result.spans], list(result.issues)


OTHERS = ["other"] * 8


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
            ALLOTMENTS,
            pointer(
                "maximum_allotment_additional_member",
                entry("9-17 $225 per additional member"),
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
            ALLOTMENT_LINES,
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
        pytest.param(
            TWO_ROWS,
            pointer(
                "gross_income_limit_table",
                entry(
                    TWO_ROWS,
                    [*OTHERS, "other", "other", *SIZES, "other", "other"],
                    SIZE_COLUMNS,
                ),
            ),
            "1|2|3|4|5|6|7|8|$1,729|$2,345|$2,960|$3,575|$4,191|$4,806|$5,421|$6,037",
            id="second-row-below-headings",
        ),
        pytest.param(
            TWO_ROWS,
            pointer(
                "maximum_allotment_additional_member",
                entry(
                    TWO_ROWS.partition("\n\nIRT")[0],
                    [*OTHERS, "this", "other"],
                    SIZE_COLUMNS,
                ),
            ),
            "$225",
            id="heading-without-a-size",
        ),
        pytest.param(
            CHANGE,
            pointer("maximum_shelter_deduction", entry(CHANGE, ["other", "this"])),
            "$769",
            id="new-amount-of-a-change",
        ),
        pytest.param(
            CHANGE,
            pointer(
                "maximum_shelter_deduction",
                entry(CHANGE, ["this", "other"]),
                file=LAST_YEAR,
            ),
            "$744",
            id="former-amount-of-a-change",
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
    ],
)
def test_an_amount_that_equals_the_rule_at_its_place_is_owned(
    checkout, text, record, owned
):
    spans, issues = _read(checkout, DATED + text, record)
    assert issues == []
    assert sorted(spans) == sorted(owned.split("|"))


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
            LIMITS,
            pointer(
                "asset_limit_elderly_or_disabled_member",
                entry(LIMITS, ["this", "other"], LIMIT_COLUMNS),
            ),
            "the heading `HOUSEHOLD RESOURCE LIMIT` isn't the one of",
            id="other-column",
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
            "must show where each one begins",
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
            DOUBLED,
            pointer(
                "net_income_limit_table", entry(DOUBLED.partition("\n")[2], [1, 2, 3])
            ),
            r"prints \$2,660 there, and .* has 1330 .* multiplied",
            id="multiple",
        ),
        pytest.param(
            "Homeless Household Shelter Allowance $206",
            pointer(
                "homeless_shelter_deduction",
                entry("Homeless Household Shelter Allowance $206"),
            ),
            r"prints \$206 there, and .* has 205\.66 .* rounded",
            id="rounded",
        ),
        pytest.param(
            "Maximum Shelter Deduction $744",
            pointer(
                "maximum_shelter_deduction",
                entry("Maximum Shelter Deduction $744"),
                file=LAST_YEAR,
            ),
            "has no amount in force on 2026-10-01",
            id="rule-of-another-year",
        ),
        pytest.param(
            "Maximum Shelter Deduction $744",
            pointer(
                "maximum_shelter_deduction",
                entry("Maximum Shelter Deduction $744"),
                file=LAST_YEAR,
                effective="2025-10-01",
            ),
            "`effective` must be a date that the page prints as a start",
            id="date-that-the-page-does-not-print",
        ),
        pytest.param(
            "The amounts effective October 1, 2025, end. Maximum Shelter Deduction $744",
            pointer(
                "maximum_shelter_deduction",
                entry("Maximum Shelter Deduction $744"),
                file=LAST_YEAR,
                effective="2025-10-01",
            ),
            "prints a later start, 2026-10-01",
            id="former-date-of-the-page",
        ),
        pytest.param(
            CHANGE,
            pointer("maximum_shelter_deduction", entry(CHANGE, ["this", "other"])),
            "has no amount in force on 2026-09-30",
            id="new-rule-for-the-former-amount",
        ),
        pytest.param(
            CHANGE.replace("$744 to $769", "$769 to $780"),
            pointer(
                "maximum_shelter_deduction",
                entry("The maximum shelter deduction increased from $769"),
            ),
            "quote the former and the new amount together",
            id="former-amount-alone",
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
            "9-17 $225 per additional member of 2 homes or 3 $217",
            pointer(
                "standard_deduction_table",
                entry(
                    "9-17 $225 per additional member of 2 homes or 3 $217",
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
        pytest.param(
            "The threshold is 769 dollars.",
            pointer(
                "maximum_shelter_deduction", entry("The threshold is 769 dollars.")
            ),
            "whole amounts with a dollar sign",
            id="no-dollar-sign",
        ),
        pytest.param(
            "Household of 7+ $769",
            pointer("maximum_shelter_deduction", entry("7+ $769")),
            "has no rule for the household size printed for \\$769",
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
            "`no_amount` has no amount in force",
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
    assert issue.startswith("[complete-source-unit:restated-amount] `restates_")
    assert re.search(reason, issue), issue


def test_an_entry_with_the_former_date_in_it_is_read(checkout):
    quoted = "Effective October 1, 2025, the maximum shelter deduction was set at $744."
    record = pointer(
        "maximum_shelter_deduction",
        entry(quoted),
        file=LAST_YEAR,
        effective="2025-10-01",
    )
    assert _read(checkout, DATED + quoted, record) == (["$744"], [])


def test_the_corpus_date_can_be_the_start(checkout):
    record = pointer("standard_deduction_table", entry(DEDUCTION_ROWS, DEDUCTION_KEYS))
    _spans, [issue] = _read(checkout, DEDUCTION, record)
    assert "`effective` must be a date that the page prints as a start" in issue
    spans, issues = _read(checkout, DEDUCTION, record, corpus_date=date(2026, 10, 1))
    assert issues == [] and "$268" in spans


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
    ("text", "dates"),
    [
        ("EFFECTIVE OCTOBER 1, 2026", ["2026-10-01"]),
        ("the period of October 1, 2026, through September 30, 2027", ["2026-10-01"]),
        ("Effective Date: 10/1/2026", ["2026-10-01"]),
        ("from 10/1/2025 to 9/30/2026", ["2025-10-01"]),
        ("inform all households on or before October 1, 2026, of the amounts", []),
        ("no later than October 1, 2026.", []),
        ("no longer effective October 1, 2025", []),
        ("dated August 28, 2026", []),
        ("effective February 30, 2026", []),
    ],
)
def test_the_dates_that_a_page_prints_as_a_start(text, dates):
    assert start_dates(text) == {date.fromisoformat(value) for value in dates}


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
