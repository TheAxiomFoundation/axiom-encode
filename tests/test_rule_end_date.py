"""An end date for named rules of one file, and nothing else (#3138).

The modules, sources and amounts here are made up.
"""

import copy
import hashlib
import json
import os
import re
from datetime import date, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import axiom_encode.cli as cli
from axiom_encode import (
    reviewed_replacement_pin_cascade,
    rule_end_date,
    validation_waiver_migration,
)
from axiom_encode.dated_rule_join import SERIES_FORMAT, SERIES_PATH
from axiom_encode.harness import start_date_evidence, validator_pipeline
from axiom_encode.retired_source_metadata import (
    PLAN_SCHEMA,
    PLAN_SCHEMA_END_DATE,
    RECEIPT_DIR,
    RetiredSourceMetadataError,
    build_migration,
    canonical_json_bytes,
    load_plan_bytes,
    receipt_identity_sha256,
    verify_migration_replay,
)
from axiom_encode.rules_engine_compat import run_rulespec_compile
from scripts.enforce_attempt_budget import is_retired_source_metadata_plan
from scripts.expand_source_bundle_input import compact, expand
from tests.environment_assertions import Names
from tests.test_cli import TestGuardGenerated as _GuardFixtures
from tests.test_cli import _bind_test_corpus_release
from tests.test_retired_source_metadata_cli import (
    BROKER,
    ENCODER,
    PRIVATE,
    PROVENANCE,
    git,
    repository_bytes,
)
from tests.test_retired_source_metadata_legacy_owner import (
    changed,
    guard,
    owner_path,
    write_owner,
)
from tests.test_retired_source_metadata_waiver_transition import (
    ENGINE_PIN,
    ENGINE_PIN_FILE,
    LEDGER,
    engine_at,
    ledger_text,
    measured,
    record,
)

MODULE = "us/policies/example/income-limits.yaml"
COMPANION = "us/policies/example/income-limits.test.yaml"
# Holds a hash pin of the module and reads none of its rules.
PINNER = "us/policies/example/overview.yaml"
READER = "us/policies/example/eligibility.yaml"
CITATION = "us/statute/26/1"
OLD_TABLE = "The limit for pregnant people is 160 percent of the poverty line."
FIRST_DAY = "This amendment takes effect on January 1, 2024."
NEW_AMOUNT = "The limit for pregnant people is 185 percent of the poverty line."
CHANGED = "The State replaced this group with a new one for all adults."
NEW_TABLE = "One person: $1,150. Two persons: $1,500."
BODY = "\n".join(
    (OLD_TABLE, "Older people keep 90 percent.", FIRST_DAY, NEW_AMOUNT, CHANGED)
)

RULES = """rules:
  - name: pregnant_limit
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2023-12-01'
        formula: '1.60'
  - name: pregnant_effective_limit
    kind: derived
    entity: Person
    dtype: Rate
    period: Month
    versions:
      - effective_from: '2023-12-01'
        formula: pregnant_limit + 0.05
  - name: aged_limit
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2021-01-01'
        effective_to: '2022-12-31'
        formula: '0.80'
      - effective_from: '2023-01-01'
        formula: '0.90'
"""
HEAD = f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {CITATION}
"""
TEXT = HEAD + RULES
END = "        effective_to: '2023-12-31'\n"
ENDED = TEXT.replace("        formula: '1.60'\n", END + "        formula: '1.60'\n")
ENDED = ENDED.replace(
    "        formula: pregnant_limit + 0.05\n",
    END + "        formula: pregnant_limit + 0.05\n",
)
CASES = """- name: december
  period: 2023-12
  input: {}
  output:
    us:policies/example/income-limits#pregnant_limit: 1.6
- name: another rule later
  period: 2024-06
  input: {}
  output:
    us:policies/example/income-limits#aged_limit: 0.9
"""
READER_TEXT = f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {CITATION}
imports:
  - us:policies/example/income-limits#pregnant_effective_limit
rules:
  - name: is_eligible
    kind: derived
    entity: Person
    dtype: Judgment
    period: Month
    versions:
      - effective_from: '2023-12-01'
        formula: income_share <= pregnant_effective_limit
"""
AMOUNT = {
    "rule": "pregnant_limit",
    "amount": "1.85",
    "corpus_citation_path": CITATION,
    "quote": NEW_AMOUNT,
}


def program_changed(*readers):
    return {
        "kind": "program-changed",
        "corpus_citation_path": CITATION,
        "quote": CHANGED,
        "readers": [{"path": path, "rule": rule} for path, rule in readers],
    }


PROGRAM_CHANGED = program_changed()
READER_RULE = (READER, "is_eligible")


def section(**changes):
    return {
        "rules": ["pregnant_limit", "pregnant_effective_limit"],
        "last_day": "2023-12-31",
        "first_new_day": {"corpus_citation_path": CITATION, "quote": FIRST_DAY},
        "new_state": {"kind": "amounts", "amounts": [dict(AMOUNT)]},
        **changes,
    }


def payload(base="a" * 40, **changes):
    return {
        "schema_version": PLAN_SCHEMA_END_DATE,
        "base_commit": base,
        "modules": [MODULE],
        "end_date": section(**changes),
    }


def build(text=TEXT, files=None, **changes):
    """The planned migration over virtual base files."""

    base_files = {MODULE: text.encode(), COMPANION: CASES.encode()}
    base_files.update({path: raw.encode() for path, raw in (files or {}).items()})
    plan = load_plan_bytes(json.dumps(payload(**changes)).encode())
    return build_migration(plan, base_tree="b" * 40, base_files=base_files), base_files


def refusal(*args, **kwargs):
    with pytest.raises(RetiredSourceMetadataError) as error:
        build(*args, **kwargs)
    return str(error.value)


# --- the edit --------------------------------------------------------------------


def test_the_edit_adds_the_end_of_the_named_rules_and_nothing_else():
    migration, _ = build()
    [item] = migration.files
    assert item.after.decode() == ENDED
    [primary] = migration.receipt["primaries"]
    assert [
        (entry["rule"], entry["version_index"], entry["effective_to"])
        for entry in primary["ended_rules"]
    ] == [
        ("pregnant_limit", 0, "2023-12-31"),
        ("pregnant_effective_limit", 0, "2023-12-31"),
    ]
    # The receipt says what changed: the plan is part of it.
    assert migration.receipt["plan"]["end_date"]["new_state"]["amounts"] == [AMOUNT]
    assert primary["cited_sources"] == [CITATION]


@pytest.mark.parametrize("quote", ["'", '"', ""])
def test_the_end_is_written_as_the_start_is(quote):
    start = f"      - effective_from: {quote}2023-12-01{quote}\n"
    text = TEXT.replace("      - effective_from: '2023-12-01'\n", start)
    migration, _ = build(text)
    written = f"        effective_to: {quote or chr(39)}2023-12-31{quote or chr(39)}\n"
    after = migration.files[0].after.decode()
    assert after.count(start + written) == 2
    assert after.replace(written, "") == text


def test_a_rule_with_an_ended_earlier_version_gets_its_end():
    changes = {
        "rules": ["aged_limit"],
        "new_state": {
            "kind": "amounts",
            "amounts": [{**AMOUNT, "rule": "aged_limit"}],
        },
    }
    without_later_case = CASES.split("- name: another")[0]
    migration, _ = build(files={COMPANION: without_later_case}, **changes)
    after = yaml.safe_load(migration.files[0].after)["rules"][2]["versions"]
    assert [version.get("effective_to") for version in after] == [
        "2022-12-31",
        "2023-12-31",
    ]


def test_the_answers_are_compared_day_by_day():
    def rule(*spans):
        return {
            "name": "limit",
            "versions": [
                {"effective_from": first, **({"effective_to": last} if last else {})}
                for first, last in spans
            ],
        }

    last = date(2023, 12, 31)
    before = rule(("2020-01-01", "2022-12-31"), ("2023-01-01", None))
    after = rule(("2020-01-01", "2022-12-31"), ("2023-01-01", "2023-12-31"))
    rule_end_date.require_same_answers(before, after, last)
    for wrong in (
        before,
        rule(("2020-01-01", None), ("2023-01-01", "2023-12-31")),
        rule(("2020-01-01", "2022-12-31"), ("2023-01-01", "2023-11-30")),
        rule(("2020-01-01", "2022-12-31"), ("2023-02-01", "2023-12-31")),
    ):
        with pytest.raises(RetiredSourceMetadataError, match="another answer"):
            rule_end_date.require_same_answers(before, wrong, last)


# --- each refusal that the issue lists ---------------------------------------------


@pytest.mark.parametrize(
    ("quote", "reason"),
    [
        (
            "This amendment takes effect on January 2, 2024.",
            "does not state 2024-01-01",
        ),
        ("This amendment takes effect in 2024.", "does not state 2024-01-01"),
        (
            "Approved October 3, 2023. This takes effect on January 1, 2024.",
            "also states 2023-10-03",
        ),
        ("in effect 1/1/2024 to 6/30/2024", "also states 2024-06-30"),
        ("Effective January 2024 through June 2024.", "also states 2024-06-01"),
        ("The March 2023 notice is effective January 2024.", "also states 2023-03-01"),
        ("January 1, 2024", "holds nothing but the date"),
        ("", "quote must be a text"),
    ],
)
def test_the_quote_states_the_day_after_the_last_one(quote, reason):
    first = {"corpus_citation_path": CITATION, "quote": quote}
    assert reason in refusal(first_new_day=first)


@pytest.mark.parametrize(
    "quote",
    [
        "Effective 1/1/2024",
        "effective 2024-01-01",
        "takes effect on the 1st day of January, 2024",
        "effective Jan. 1, 2024",
        "Effective January 2024",
        "are effective in January 2024",
        "for quarters beginning January 2024",
        "for quarters beginning in January, 2024",
        "for months beginning with January 2024",
        "starting Jan. 2024",
        "starting in\n  January 2024",
    ],
)
def test_other_printed_forms_of_the_day_count(quote):
    first = {"corpus_citation_path": CITATION, "quote": quote}
    assert build(first_new_day=first)[0].files


@pytest.mark.parametrize(
    "quote",
    [
        "January 2024",
        "The new limits apply in January 2024",
        "applies after January 2024",
        "before January 2024",
        "through January 2024",
        "until January 2024",
        "by January 2024",
        "takes effect at the end of January 2024",
        "takes effect on the fifteenth day of January, 2024",
        "beginning on the fifteenth day of January, 2024",
        "Form 12 (January 2024) replaces the table",
        "Effective Date: January 2024",
        "effective after January 2024",
        "ineffective January 2024",
        "non-effective January 2024",
        "effective June 30, 2023 January 2024",
    ],
)
def test_a_month_is_a_day_only_right_after_an_opening_word(quote):
    first = {"corpus_citation_path": CITATION, "quote": quote}
    assert "quote does not state 2024-01-01" in refusal(first_new_day=first)


def test_a_date_that_does_not_count_joins_no_words():
    quote, last = "effective 4/1/2023 January 2024", date(2023, 12, 31)
    reason = rule_end_date.quote_states_end(quote, last, jurisdiction="uk")
    assert "does not state" in reason


def last_days(quote, jurisdiction="us"):
    """Every day around the end of September 2026 that the quote gives as the last."""

    days = [date(2026, 9, 1) + timedelta(days=number) for number in range(70)]
    return [
        day.isoformat()[5:]
        for day in days
        if rule_end_date.quote_states_end(quote, day, jurisdiction=jurisdiction) is None
    ]


@pytest.mark.parametrize(
    ("quote", "last"),
    [
        ("The limit applies through September 30, 2026.", "09-30"),
        ("in effect until and including September 30, 2026", "09-30"),
        ("for the fiscal year ending September 30, 2026", "09-30"),
        ("for months ending on September 30, 2026", "09-30"),
        ("This table ends September 30, 2026.", "09-30"),
        ("These tables end on September 30, 2026.", "09-30"),
        ("The waiver expires\n  September 30, 2026.", "09-30"),
        ("The new limit applies after September 30, 2026.", "09-30"),
        ("The new limit applies after October 1, 2026.", "10-01"),
        ("for taxable years beginning after September 30, 2026", "09-30"),
        ("The limit applies through 9/30/2026.", "09-30"),
        ("effective through the 30th day of September, 2026", "09-30"),
        ("in effect until October 1, 2026", "09-30"),
        ("applications filed before October 1, 2026", "09-30"),
        ("Effective October 1, 2026", "09-30"),
        ("Effective Date: 10/1/2026", "09-30"),
        ("with an effective date(s) of October 01, 2026", "09-30"),
        ("shall take effect on October 1, 2026", "09-30"),
        ("goes into effect October 1, 2026", "09-30"),
        ("comes into force on 1 October 2026", "09-30"),
        ("for periods beginning on October 1, 2026", "09-30"),
        ("starting October 1, 2026", "09-30"),
        ("for claims filed on or after October 1, 2026", "09-30"),
        ("the limits as of October 1, 2026", "09-30"),
        ("effective October 2026", "09-30"),
    ],
)
def test_the_words_before_the_day_say_which_day_is_the_last_one(quote, last):
    assert last_days(quote) == [last]


@pytest.mark.parametrize(
    ("quote", "words"),
    [
        ("The new limits apply from October 1, 2026.", "new limits apply from"),
        ("The new limits apply on October 1, 2026.", "new limits apply on"),
        ("The table dated October 1, 2026 applies.", "The table dated"),
        ("The new period begins October 1, 2026.", "The new period begins"),
        ("for claims filed on and after October 1, 2026", "filed on and after"),
        ("from and after October 1, 2026", "from and after"),
        ("claims filed on or before October 1, 2026", "filed on or before"),
        ("It takes effect 30 days after October 1, 2026.", "effect 30 days after"),
        ("the month after October 1, 2026", "the month after"),
        ("the Monday after October 1, 2026", "the Monday after"),
        ("10 days before October 1, 2026", "10 days before"),
        ("for months before October 1, 2026", "for months before"),
        ("The limit does not end on October 1, 2026.", "does not end on"),
        ("It doesn't expire October 1, 2026.", "It doesn't expire"),
        ("for months beginning after October 1, 2026", "for months beginning after"),
        ("October 1, 2026: new limits", ""),
    ],
)
def test_any_other_word_before_the_day_is_refused_and_named(quote, words):
    assert last_days(quote) == []
    for last in (date(2026, 9, 30), date(2026, 10, 1)):
        reason = rule_end_date.quote_states_end(quote, last, jurisdiction="us")
        assert f'{words}", which leaves open whether' in reason
    # One right word doesn't excuse another one.
    quote = f"Effective October 1, 2026. {quote}"
    assert last_days(quote) == []


def test_a_quote_with_two_readings_is_refused():
    both = "Valid until October 1, 2026. The new limit applies after October 1, 2026."
    month = "Beginning October 2026; the old limit applies through October 1, 2026."
    for quote in (both, month):
        assert last_days(quote) == []
    first = {
        "corpus_citation_path": CITATION,
        "quote": "applies through January 1, 2024",
    }
    text = refusal(first_new_day=first)
    assert (
        '2024-01-01 after "through", which makes it the last valid day itself' in text
    )
    before = "applies before December 31, 2023"
    text = refusal(first_new_day={**first, "quote": before})
    assert '"before", which makes it the day after the last one' in text


@pytest.mark.parametrize(
    "name", ["Table 1", "Page 1", "Section 12.1", "Form A-1", "§ 1"]
)
def test_a_number_that_belongs_to_a_name_is_no_day(name):
    # The month has no day of its own, so it states none.
    for quote in (f"{name} October 2026 replaces it", f"effective {name} October 2026"):
        assert last_days(quote) == []
        reason = rule_end_date.quote_states_end(
            quote, date(2026, 9, 30), jurisdiction="us"
        )
        assert reason.startswith("does not state 2026-10-01")
    # Beside a day it counts as any month: the same first day, or another date.
    assert last_days(f"{name} October 2026 is effective October 1, 2026") == ["09-30"]
    assert last_days(f"{name} October 2026 is effective October 5, 2026") == []
    # What was refused as another day stays refused, and so does another month.
    assert last_days("Table 5 October 2026 is effective October 1, 2026") == []
    assert last_days("Table 5 October 2026 is effective October 5, 2026") == []
    # Only a number before the month can belong to a name.
    assert last_days("Form 10/1/2026 is effective October 1, 2026") == []
    # A number of its own is a day.
    assert last_days("The table is effective 1 October 2026") == ["09-30"]


def test_a_quote_that_was_refused_passes_only_for_the_last_day_itself():
    """Every opening with every ending of the date, against the printed day alone."""

    openings = (
        "through|until and including|after|ends|ending on|expires|until|before|as of|on|"
        "on or after|on and after|or before|effective|effective on|beginning|starting|"
        "days after|not after|from|by|Table"
    ).split("|")
    itself = {"through", "until and including", "after", "ends", "ending on", "expires"}
    for opening in openings:
        for printed in (
            "October 1, 2026",
            "1 October 2026",
            "the 1st day of October 2026",
        ):
            if opening == "Table" and not printed.startswith("October"):
                continue
            found = last_days(f"The present limit applies {opening} {printed}.")
            assert found in ([], ["10-01"] if opening in itself else ["09-30"])
            assert (found == ["10-01"]) == (opening in itself)


def test_a_numeric_date_counts_only_where_the_month_comes_first():
    last, quote = date(2024, 1, 3), "effective 1/4/2024"
    assert rule_end_date.quote_states_end(quote, last, jurisdiction="us-ny") is None
    assert rule_end_date.quote_states_end(quote, last, jurisdiction="uk")


@pytest.mark.parametrize(
    ("body", "found"),
    [(BODY.replace("takes effect", "applies"), 0), (BODY + "\n" + FIRST_DAY, 2)],
)
def test_the_quote_stands_once_in_the_stored_text(body, found):
    migration, _ = build()
    assert (
        rule_end_date.require_quotes_in_corpus(
            migration, {CITATION: BODY.replace("takes effect", "takes\n  effect")}.get
        )
        is None
    )
    for text in ({CITATION: body}, {}):
        with pytest.raises(RetiredSourceMetadataError, match="exactly once") as error:
            rule_end_date.require_quotes_in_corpus(migration, text.get)
        assert f"stands {found if text else 0} times" in str(error.value)


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        ({}, "must give the new amounts"),
        ({"kind": "amounts", "amounts": []}, "must name the new amount"),
        (
            {"kind": "program-changed", "statement": "The amounts are different now."},
            "must contain exactly corpus_citation_path, kind, quote, readers",
        ),
        ({**PROGRAM_CHANGED, "quote": "from 2024 on"}, "how the program changed"),
        ({**PROGRAM_CHANGED, "readers": None}, "must be a list"),
        (
            {"kind": "amounts", "amounts": [{**AMOUNT, "rule": "aged_limit"}]},
            "names a rule that this plan does not end",
        ),
        (
            {
                "kind": "amounts",
                "amounts": [{**AMOUNT, "rule": "pregnant_effective_limit"}],
            },
            "gives nothing new for pregnant_limit",
        ),
        (
            {"kind": "amounts", "amounts": [{**AMOUNT, "amount": "1.90"}]},
            "does not state the amount 1.90",
        ),
        (
            {
                "kind": "amounts",
                "amounts": [{**AMOUNT, "amount": "1.6", "quote": OLD_TABLE}],
            },
            "is its present amount 1.60",
        ),
    ],
)
def test_the_receipt_says_what_changed(state, reason):
    assert reason in refusal(new_state=state)


TABLE_TEXT = TEXT.replace(
    "    dtype: Rate\n    versions:\n      - effective_from: '2023-12-01'\n"
    "        formula: '1.60'\n",
    "    dtype: Money\n    indexed_by: size\n    versions:\n"
    "      - effective_from: '2023-12-01'\n        values:\n"
    "          1: 1100\n          2: 1500\n",
)


def new_table(quote=NEW_TABLE):
    entry = {"rule": "pregnant_limit", "corpus_citation_path": CITATION, "quote": quote}
    return {"kind": "tables", "tables": [entry]}


def test_a_table_has_a_kind_of_its_own():
    assert "is of the kind tables" in refusal(TABLE_TEXT)
    migration, _ = build(TABLE_TEXT, new_state=new_table())
    assert migration.receipt["primaries"][0]["cited_sources"] == [CITATION]
    assert "is of the kind amounts" in refusal(new_state=new_table())


@pytest.mark.parametrize(
    "quote", ["One person: $1,100.", "New table for 2024", "none", "1500 is 150,000%"]
)
def test_the_quote_of_a_table_prints_an_amount_that_the_old_one_lacks(quote):
    assert "prints no amount" in refusal(TABLE_TEXT, new_state=new_table(quote))


def test_an_amount_that_looks_like_a_year_counts_with_a_currency():
    quote = "One person: $2,024. Two persons: $1950."
    assert build(TABLE_TEXT, new_state=new_table(quote))[0].files


def test_a_changed_table_keeps_the_refusal_for_readers_in_other_files():
    text = refusal(TABLE_TEXT, files={READER: READER_TEXT}, new_state=new_table())
    assert f"{READER} (is_eligible)" in text


def test_a_reader_in_the_same_file_ends_on_the_same_day():
    text = refusal(rules=["pregnant_limit"])
    assert "must end with it: pregnant_effective_limit" in text


def test_a_reader_of_a_reader_is_named_too():
    third = TEXT + (
        "  - name: pregnant_income_limit\n    kind: derived\n    entity: Person\n"
        "    dtype: Money\n    period: Month\n    versions:\n"
        "      - effective_from: '2023-12-01'\n"
        "        formula: pregnant_effective_limit * poverty_line\n"
    )
    assert "must end with it: pregnant_effective_limit, pregnant_income_limit" in (
        refusal(third, rules=["pregnant_limit"])
    )


def test_a_reader_in_another_file_needs_the_new_rule_in_the_same_change():
    text = refusal(files={READER: READER_TEXT})
    assert f"{READER} (is_eligible)" in text
    assert "the new rule must land in the same change" in text


def test_a_changed_program_names_exactly_the_readers_that_lose_their_answer():
    files = {READER: READER_TEXT}
    migration, _ = build(files=files, new_state=program_changed(READER_RULE))
    [primary] = migration.receipt["primaries"]
    assert primary["readers_in_other_files"] == [
        {"path": READER, "rule": "is_eligible"}
    ]
    assert primary["files_that_name_the_module"] == [READER]
    assert f"missing: {READER} (is_eligible)" in refusal(
        files=files, new_state=program_changed()
    )
    extra = program_changed(READER_RULE, (READER, "another_rule"))
    assert f"not a reader: {READER} (another_rule)" in refusal(
        files=files, new_state=extra
    )
    assert "names a rule twice" in refusal(
        files=files, new_state=program_changed(READER_RULE, READER_RULE)
    )


def test_the_corpus_must_hold_the_quote_of_a_changed_program():
    migration, _ = build(new_state=PROGRAM_CHANGED)
    rule_end_date.require_quotes_in_corpus(migration, {CITATION: BODY}.get)
    with pytest.raises(RetiredSourceMetadataError, match="stands 0 times"):
        rule_end_date.require_quotes_in_corpus(
            migration, {CITATION: BODY.replace("replaced", "kept")}.get
        )


def test_the_corpus_must_hold_the_quote_of_a_table():
    migration, _ = build(TABLE_TEXT, new_state=new_table())
    rule_end_date.require_quotes_in_corpus(
        migration, {CITATION: f"{BODY} {NEW_TABLE}"}.get
    )
    with pytest.raises(RetiredSourceMetadataError, match="stands 0 times"):
        rule_end_date.require_quotes_in_corpus(migration, {CITATION: BODY}.get)


SECOND = "us/policies/example/benefit.yaml"


def test_a_reader_through_another_file_is_found():
    text = (
        READER_TEXT.replace("income-limits#pregnant_effective_limit", "eligibility")
        .replace("is_eligible", "benefit")
        .replace("income_share <= pregnant_effective_limit", "is_eligible")
    )
    readers = program_changed(READER_RULE, (SECOND, "benefit"))
    assert build(files={READER: READER_TEXT, SECOND: text}, new_state=readers)[0].files


def test_a_file_that_only_names_the_module_is_listed_and_no_reason_to_refuse():
    text = READER_TEXT.replace(
        "income_share <= pregnant_effective_limit", "income_share <= 1"
    )
    migration, _ = build(files={READER: text})
    [primary] = migration.receipt["primaries"]
    assert primary["files_that_name_the_module"] == [READER]
    assert primary["readers_in_other_files"] == []
    # A proof names it too, on a line of its own or in a pair of braces.
    for target in ("target: {}\n", "{{target: {}, hash: x}}\n"):
        proof = target.format("us:policies/example/income-limits#pregnant_limit")
        text = HEAD + f"rules:\n  - name: overview\n    metadata:\n      {proof}"
        migration, _ = build(files={PINNER: text})
        [primary] = migration.receipt["primaries"]
        assert primary["files_that_name_the_module"] == [PINNER]


PROGRAM = "programs/us-xx/medical/fy-2026.yaml"
PROGRAM_TEXT = """program: us-xx/medical
period: 2026-01
outputs:
  - aged_limit
scope:
  federal:
    - policies/example/income-limits
"""
JOINING_PROGRAM = PROGRAM_TEXT + "    - policies/example/eligibility\n"


COMPUTED = """  - name: pregnant_limit_percent
    kind: parameter
    dtype: Rate
    versions:
      - effective_from: '2023-12-01'
        formula: pregnant_limit * 100
"""


@pytest.mark.parametrize(
    "rule",
    [
        COMPUTED,
        COMPUTED.replace("kind: parameter", "kind: derived_relation"),
        COMPUTED.replace("kind: parameter", "kind: a_later_kind"),
        "  - name: pregnant_limit_percent\n    kind: parameter\n    dtype: Rate\n"
        "    formula: pregnant_limit * 100\n",
        COMPUTED.replace("formula: pregnant_limit * 100", "values: {1: pregnant_limit}"),
        COMPUTED.replace("    versions", "    indexed_by: pregnant_limit\n    versions")
        .replace("formula: pregnant_limit * 100", "values: {1: 5}"),
        COMPUTED.replace("pregnant_limit * 100", "'\"\\x70regnant_limit\" * 100'")
        .replace("'\"\\x70", '"\\x70').replace('limit" * 100\'', 'limit * 100"'),
    ],
    ids=["parameter", "relation", "any-kind", "no-versions", "cell", "index", "escape"],
)  # fmt: skip
def test_a_reader_of_any_kind_counts(rule):
    text = refusal(TEXT + rule)
    assert "must end with it: pregnant_limit_percent" in text
    # The same rule in a file that only a program joins.
    alone = READER_TEXT.split("imports:")[0] + "rules:\n" + rule
    files = {READER: alone, PROGRAM: JOINING_PROGRAM}
    assert f"{READER} (pregnant_limit_percent)" in refusal(files=files)


def test_a_repeated_key_hides_no_reader():
    text = READER_TEXT + "    versions: []\n"
    assert f"cannot read {READER}" in refusal(files={READER: text})


def test_two_rules_with_one_name_hide_no_reader():
    text = READER_TEXT + READER_TEXT.split("rules:\n")[1].replace(
        "pregnant_effective_limit", "1"
    )
    assert f"{READER} has two rules with the name is_eligible" in refusal(
        files={READER: text}
    )


@pytest.mark.parametrize(
    "written",
    [
        "us:policies/example/./income-limits#pregnant_effective_limit",
        "us:/policies/example/income-limits.yaml#pregnant_effective_limit",
        '"us: policies/example/income-limits"',
        '"us:policies/example/income\\x2dlimits"',
    ],
)
def test_every_spelling_that_the_engine_reads_joins_the_files(written):
    alone = READER_TEXT.replace(
        "imports:\n  - us:policies/example/income-limits#pregnant_effective_limit\n", ""
    )
    third = HEAD + (
        f"imports:\n  - {written}\n  - us:policies/example/eligibility\nrules: []\n"
    )
    assert f"{READER} (is_eligible)" in refusal(files={READER: alone, SECOND: third})


IMPORTS = "imports:\n  - us:policies/example/income-limits#pregnant_effective_limit\n"


@pytest.mark.parametrize(
    "written",
    [
        "imports: [us:policies/example/income-limits]\n",
        "imports: [us:policies/example/benefit,us:policies/example/income-limits#a]\n",
        "imports: ['us:policies/example/income-limits']\n",
        "imports: [\n  us:policies/example/income-limits,\n]\n",
        "? imports\n: [us:policies/example/income-limits]\n",
        '"\\x69mports": [us:policies/example/income-limits]\n',
    ],
)
def test_a_list_of_imports_on_one_line_is_read(written):
    text = READER_TEXT.replace(IMPORTS, written)
    assert text != READER_TEXT
    files = {READER: text, SECOND: HEAD + "rules: []\n"}
    assert f"{READER} (is_eligible)" in refusal(files=files)


@pytest.mark.parametrize(
    "written",
    [
        "imports: us:policies/example/income-limits\n",
        "imports: {file: us:policies/example/income-limits}\n",
        "imports:\n  - [us:policies/example/income-limits]\n",
        "imports:\n  - us:policies/example/income-limits\n  - 12\n",
        "imports: 0\n",
    ],
)
def test_imports_that_are_no_list_of_texts_refuse_the_plan(written):
    # The file holds no ended name, but it could put two others together.
    text = HEAD + written + "rules: []\n"
    assert f"cannot read the imports of {SECOND}" in refusal(files={SECOND: text})


@pytest.mark.parametrize(
    ("written", "escaped"),
    [
        (
            "income_share <= pregnant_effective_limit",
            '"income_share <= \\x70regnant_effective_limit"',
        ),
        (
            "imports:\n  - us:policies/example/income-limits\n",
            '"\\x69mports": ["us:policies/example/income\\x2dlimits"]\n',
        ),
        ("format: rulespec/v1", 'format: "rulespec\\/v1"'),
    ],
    ids=["name", "imports", "format"],
)
def test_an_escape_hides_no_reader(written, escaped):
    text = READER_TEXT.replace("#pregnant_effective_limit", "")
    assert text.count(written) == 1
    text = text.replace(written, escaped)
    assert f"{READER} (is_eligible)" in refusal(files={READER: text})


def test_a_rule_file_without_imports_or_with_an_empty_key_is_read():
    files = {SECOND: HEAD + "imports:\nrules: []\n", OTHER: HEAD + "imports: []\n"}
    assert build(files=files)[0].files


@pytest.mark.parametrize(
    "path", ["us/statutes/47:294.yaml", "us/regulations/he-w-700/He-W 704/04.yaml"]
)
def test_a_colon_or_a_space_in_a_path_hides_no_import(path):
    alone = READER_TEXT.replace(IMPORTS, "")
    first = HEAD + "imports:\n  - us:policies/example/income-limits\nrules: []\n"
    reference = path.removesuffix(".yaml").replace("/", ":", 1)
    joins = HEAD + (
        f"imports:\n  - {reference}\n  - us:policies/example/eligibility\nrules: []\n"
    )
    files = {READER: alone, path: first, SECOND: joins}
    assert f"{READER} (is_eligible)" in refusal(files=files)


# As in the Missouri manual: the engine's format in a folder of its own.
MANUAL = "us-mo/manual/dss/snap/1115-035-25/block-1.yaml"


@pytest.mark.parametrize(
    "path", [MANUAL, "limits.yaml", "programs/us-xx/limits.yaml", ".drafts/limits.yaml"]
)
def test_a_rule_file_outside_the_usual_folders_is_searched(path):
    assert f"{path} (is_eligible)" in refusal(files={path: READER_TEXT})
    # A file that isn't in the engine's format holds no rule.
    other = READER_TEXT.replace("format: rulespec/v1\n", "")
    assert build(files={path: other})[0].files


@pytest.mark.parametrize(
    "formula", ["0.90 # as pregnant_limit", "'\"pregnant_limit\"'"]
)
def test_a_comment_or_a_string_excuses_no_missing_amount(formula):
    text = TEXT.replace("formula: '0.90'", f"formula: |-\n          {formula}")
    without_later_case = {COMPANION: CASES.split("- name: another")[0]}
    assert "gives nothing new for aged_limit" in refusal(
        text, files=without_later_case, rules=[*section()["rules"], "aged_limit"]
    )


def test_a_named_computed_parameter_needs_no_amount_of_its_own():
    rules = [*section()["rules"], "pregnant_limit_percent"]
    migration, _ = build(TEXT + COMPUTED, rules=rules)
    assert len(migration.receipt["primaries"][0]["ended_rules"]) == 3


def test_an_ended_version_that_read_the_rule_excuses_no_missing_amount():
    first = COMPUTED.replace(
        "        formula", "        effective_to: '2023-12-15'\n        formula"
    )
    text = (
        TEXT
        + first
        + ("      - effective_from: '2023-12-16'\n        formula: '160'\n")
    )
    rules = [*section()["rules"], "pregnant_limit_percent"]
    assert "gives nothing new for pregnant_limit_percent" in refusal(text, rules=rules)


NOT_READING = "        formula: income_share <= 1\n"
VERSIONS = {
    "ends on the last day": (
        "        effective_to: '2023-12-31'\n",
        "      - effective_from: '2024-01-01'\n" + NOT_READING,
        False,
    ),
    "replaced for good": (
        "",
        "      - effective_from: '2023-12-20'\n" + NOT_READING,
        False,
    ),
    "comes back later": (
        "",
        "      - effective_from: '2023-12-20'\n        effective_to: '2025-06-30'\n"
        + NOT_READING,
        True,
    ),
    "starts later": (
        "        effective_to: '2023-12-31'\n",
        "      - effective_from: '2026-01-01'\n"
        "        formula: income_share <= pregnant_limit\n",
        True,
    ),
    "a day that can't be read": ("        effective_to: soon\n", "", True),
}


@pytest.mark.parametrize("label", VERSIONS)
def test_only_versions_after_the_last_day_make_a_reader(label):
    end, later, reads = VERSIONS[label]
    text = READER_TEXT.replace(
        "        formula: income", end + "        formula: income"
    )
    files = {READER: text + later}
    if reads:
        assert f"{READER} (is_eligible)" in refusal(files=files)
    else:
        assert build(files=files)[0].files


OTHER = "us/policies/example/other-limits.yaml"


def test_a_reader_that_only_another_file_or_a_program_joins_counts():
    alone = READER_TEXT.replace(
        "imports:\n  - us:policies/example/income-limits#pregnant_effective_limit\n", ""
    )
    joins = READER_TEXT.replace("eligible", "benefit").replace(
        "imports:\n", "imports:\n  - us:policies/example/eligibility\n"
    ).replace("income_share <= pregnant_effective_limit", "1")  # fmt: skip
    for third in ({SECOND: joins}, {PROGRAM: JOINING_PROGRAM}):
        assert f"{READER} (is_eligible)" in refusal(files={READER: alone, **third})
    # Nothing puts the two files together, so the name can't be this rule.
    assert build(files={READER: alone})[0].files


def test_a_second_rule_with_the_name_in_a_joined_file_excuses_no_reader():
    other = HEAD + (
        "rules:\n  - name: pregnant_effective_limit\n    kind: parameter\n"
        "    dtype: Rate\n    versions:\n      - effective_from: '2020-01-01'\n"
        "        formula: '2.00'\n"
    )
    elsewhere = READER_TEXT.replace("income-limits#", "other-limits#")
    same = f"{OTHER} (pregnant_effective_limit)"
    third = HEAD + (
        "imports:\n  - us:policies/example/eligibility\n"
        "  - us:policies/example/income-limits\nrules: []\n"
    )
    for joins in ({PROGRAM: JOINING_PROGRAM}, {SECOND: third}):
        text = refusal(files={READER: elsewhere, OTHER: other, **joins})
        assert f"{READER} (is_eligible)" in text
        assert same in text
    # A rule with the name in the reader's own file excuses it no more.
    own = READER_TEXT.replace(IMPORTS, "") + other.split("rules:\n")[1]
    text = refusal(files={READER: own, **joins})
    assert f"{READER} (is_eligible)" in text
    assert f"{READER} (pregnant_effective_limit)" in text
    # Nothing puts these files together with the ended one.
    assert build(files={READER: elsewhere, OTHER: other})[0].files
    assert build(files={READER: own})[0].files
    # An import that isn't in the tree could bring in anything.
    unknown = elsewhere.replace("rules:", "  - uk:policies/unknown\nrules:")
    assert f"{READER} (is_eligible)" in refusal(files={READER: unknown, OTHER: other})


def test_a_case_of_the_same_name_in_a_joined_file_counts_too():
    companion = OTHER.replace(".yaml", ".test.yaml")
    cases = (
        "- name: too late\n  period: 2024-03\n  output:\n"
        "    us:policies/example/other-limits#pregnant_limit: 1.6\n"
    )
    joined = TEXT.replace(
        "rules:\n", "imports:\n  - us:policies/example/income-limits\nrules:\n"
    )
    readers = program_changed(
        (OTHER, "pregnant_limit"), (OTHER, "pregnant_effective_limit")
    )
    files = {OTHER: joined, companion: cases}
    assert f"{companion} case too late" in refusal(files=files, new_state=readers)


FEDERAL = "us/regulations/1-cfr/1/1.yaml"
OPTION = "us:regulations/1-cfr/1/1#allowance_state_option"
SETS = f"""  - name: allowance_setting
    kind: source_relation
    source_relation:
      type: sets
      target: {OPTION}
      value: us:policies/example/income-limits#pregnant_effective_limit
"""
FEDERAL_TEXT = (
    HEAD
    + """rules:
  - name: allowance_state_option
    kind: parameter
    dtype: Rate
  - name: allowance
    kind: derived
    entity: Person
    dtype: Rate
    period: Month
    versions:
      - effective_from: '2020-01-01'
        formula: allowance_state_option * 2
"""
)


def test_a_rule_that_another_file_sets_and_its_readers_count():
    files = {FEDERAL: FEDERAL_TEXT}
    text = refusal(TEXT + SETS, files=files)
    assert f"{FEDERAL} (allowance), {FEDERAL} (allowance_state_option)" in text
    readers = program_changed(
        (FEDERAL, "allowance"), (FEDERAL, "allowance_state_option")
    )
    assert build(TEXT + SETS, files=files, new_state=readers)[0].files


def test_a_set_rule_loses_its_answer_only_where_the_ended_file_is_included():
    """Another State sets the federal rule for itself."""

    another = HEAD + (
        "imports:\n  - us:regulations/1-cfr/1/1\nrules:\n  - name: benefit\n"
        "    kind: derived\n    entity: Person\n    dtype: Rate\n    period: Month\n"
        "    versions:\n      - effective_from: '2020-01-01'\n"
        "        formula: allowance_state_option\n"
    )
    files = {FEDERAL: FEDERAL_TEXT, "us-ga/policies/example/benefit.yaml": another}
    readers = program_changed(
        (FEDERAL, "allowance"), (FEDERAL, "allowance_state_option")
    )
    assert build(TEXT + SETS, files=files, new_state=readers)[0].files


@pytest.mark.parametrize(
    "text",
    [
        PROGRAM_TEXT.replace("- aged_limit", "- pregnant_effective_limit"),
        PROGRAM_TEXT.replace("- aged_limit", "- us:x#pregnant_effective_limit"),
        PROGRAM_TEXT + "transformations:\n  - pattern: derived_formula\n"
        "    name: aged_limit\n    formula: pregnant_effective_limit * 2\n",
        PROGRAM_TEXT + "transformations:\n  - pattern: all_of\n"
        "    name: bridged_input\n    conditions:\n      - pregnant_effective_limit\n",
        PROGRAM_TEXT.replace("/income-limits", "").replace("- aged", "- pregnant"),
    ],
    ids=["output", "full-output", "formula", "pattern", "folder"],
)
def test_no_program_may_show_an_ended_rule(text):
    assert f"the program {PROGRAM} shows pregnant" in refusal(files={PROGRAM: text})


def test_a_program_that_includes_the_file_is_listed_and_another_is_not():
    other = PROGRAM.replace("us-xx", "us-yy")
    files = {
        PROGRAM: PROGRAM_TEXT,
        other: PROGRAM_TEXT.replace("income-limits", "elsewhere").replace(
            "aged", "pregnant"
        ),
    }
    migration, _ = build(files=files)
    assert migration.receipt["primaries"][0]["programs_that_include_the_module"] == [
        PROGRAM
    ]
    # A program that includes a file which imports the module includes the module.
    files[other] = files[other].replace("elsewhere", "overview")
    files[PINNER] = (
        HEAD + "imports:\n  - us:policies/example/income-limits\nrules: []\n"
    )
    assert f"the program {other} shows pregnant_limit" in refusal(files=files)


def test_no_companion_of_any_file_asks_for_a_later_day():
    quiet = READER_TEXT.replace("income_share <= pregnant_effective_limit", "1")
    case = "- name: too late\n  period: 2024-03\n  output:\n    {}pregnant_limit: 1.6\n"
    companion = READER.replace(".yaml", ".test.yaml")
    for key in ("us:policies/example/income-limits#", ""):
        files = {READER: quiet, companion: case.format(key)}
        assert f"{companion} case too late" in refusal(files=files)
    # The same name of another file is another rule.
    files = {
        READER: quiet,
        companion: case.format("us:policies/example/other-limits#"),
        OTHER: TEXT,
    }
    assert build(files=files)[0].files


def test_no_earlier_version_comes_back_into_force():
    changes = {
        "rules": ["aged_limit"],
        "new_state": {
            "kind": "amounts",
            "amounts": [{**AMOUNT, "rule": "aged_limit"}],
        },
    }
    text = TEXT.replace("        effective_to: '2022-12-31'\n", "")
    assert "would be in force again after that day" in refusal(text, **changes)


@pytest.mark.parametrize(
    "period", ["2024-01", "{start: 2024-02-01, end: 2024-02-29}", "?"]
)
@pytest.mark.parametrize("name", ["pregnant_limit", "pregnant_effective_limit"])
def test_no_case_asks_an_ended_rule_for_a_later_day(period, name):
    later = CASES + (
        f"- name: too late\n  period: {period if period != '?' else 'soon'}\n"
        f"  output:\n    us:policies/example/income-limits#{name}: 1.6\n"
    )
    assert f"{COMPANION} case too late asks an ended rule" in refusal(
        files={COMPANION: later}
    )


def test_no_case_of_a_reader_asks_for_a_later_day():
    cases = (
        "- name: too late\n  period: 2024-03\n  output:\n"
        "    us:policies/example/eligibility#is_eligible: holds\n"
    )
    files = {READER: READER_TEXT, READER.replace(".yaml", ".test.yaml"): cases}
    assert "eligibility.test.yaml case too late" in refusal(
        files=files, new_state=program_changed(READER_RULE)
    )


@pytest.mark.parametrize(
    ("before", "after", "reason"),
    [
        (
            "        formula: '1.60'\n",
            "        effective_to: '2025-12-31'\n        formula: '1.60'\n",
            "already ends on 2025-12-31",
        ),
        ("'2023-12-01'\n        formula: '1.60'", "'2024-05-01'\n        formula: '1.60'", "after the last day"),
        ("name: pregnant_limit", "name: another_limit", "0 rules with the name"),
        (
            "        formula: '1.60'\n",
            "        formula: '1.60'\n      - effective_from: '2023-12-01'\n"
            "        formula: '1.70'\n",
            "two versions that start on 2023-12-01",
        ),
        ("name: aged_limit", "name: pregnant_limit", "2 rules with the name"),
        (
            "      - effective_from: '2023-12-01'\n        formula: '1.60'\n",
            "      - {effective_from: '2023-12-01', formula: '1.60'}\n",
            "plain block versions",
        ),
        (
            "      - effective_from: '2023-12-01'\n        formula: '1.60'\n",
            "      - from: '2023-12-01'\n        formula: '1.60'\n",
            "without plain effective_from",
        ),
        ("formula: '1.60'", "formula: &a '1.60'", "anchor or alias"),
        ("    kind: parameter\n", "    kind: relation\n", "no parameter and no derived"),
        ("format: rulespec/v1", "format: rulespec/v0", "no rulespec/v1 module"),
    ],
)  # fmt: skip
def test_a_shape_that_the_edit_cannot_prove_is_refused(before, after, reason):
    assert before in TEXT
    assert reason in refusal(TEXT.replace(before, after, 1))


@pytest.mark.parametrize(
    "change",
    [
        {"modules": [MODULE, PINNER]},
        {"modules": []},
        {"waiver_transition": {}},
        {"note": "also change the amount"},
        {"end_date": {**section(), "effective_from": "2020-01-01"}},
        {"end_date": section(last_day="2023-13-31")},
        {"end_date": section(last_day="9999-12-31")},
        {"end_date": section(rules=[])},
        {"end_date": section(rules=["pregnant_limit", "pregnant_limit"])},
        {"end_date": section(rules=["../x"])},
        {"schema_version": PLAN_SCHEMA},
    ],
)
def test_a_plan_has_one_exact_shape(change):
    with pytest.raises(RetiredSourceMetadataError):
        load_plan_bytes(json.dumps({**payload(), **change}).encode())


# --- the command and the guard --------------------------------------------------------


def make_checkout(
    tmp_path,
    monkeypatch,
    *,
    owner="legacy",
    waived=None,
    files=None,
    body=BODY,
    **changes,
):
    repo = tmp_path / "rulespec-us"
    repo.mkdir()
    git(repo, "init")
    git(repo, "config", "user.name", "End date test")
    git(repo, "config", "user.email", "end-date@example.com")
    corpus = tmp_path / "axiom-corpus"
    release = _bind_test_corpus_release(repo, corpus, body=body)
    (repo / MODULE).parent.mkdir(parents=True)
    (repo / MODULE).write_text(TEXT)
    (repo / COMPANION).write_text(CASES)
    (repo / PINNER).write_text(f"""{HEAD}rules:
  - name: overview
    metadata:
      proof:
        atoms:
          - kind: import
            import:
              target: us:policies/example/income-limits#pregnant_limit
              hash: sha256:{hashlib.sha256(TEXT.encode()).hexdigest()}
""")
    for path, text in (files or {}).items():
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_text(text)
    write_owner(repo, MODULE, [MODULE, COMPANION], owner, _GuardFixtures())
    ledger = (repo / LEDGER).read_bytes()
    if waived:
        ledger = ledger_text(
            {path: record("active", mark) for path, mark in waived.items()}
        ).encode()
        (repo / LEDGER).write_bytes(ledger)
        toolchain = repo / ".axiom/toolchain.toml"
        toolchain.write_bytes(
            validation_waiver_migration.toolchain_postimage(
                toolchain.read_bytes(), ledger
            )
        )
        (repo / ENGINE_PIN_FILE).write_text(
            f'[workflow_toolchain]\naxiom_rules_engine_ref = "{ENGINE_PIN}"\n'
        )
        monkeypatch.setattr(
            cli, "_git_checkout_execution_identity", engine_at(ENGINE_PIN)
        )
    git(repo, "add", "-A")
    git(repo, "commit", "-m", "base")
    base = git(repo, "rev-parse", "HEAD")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps(payload(base, **changes)))
    monkeypatch.setattr(cli, "load_rulespec_local_corpus_release", lambda *_: release)
    monkeypatch.setattr(
        cli,
        "verify_rulespec_validation_waiver_set",
        lambda *_: hashlib.sha256(ledger).hexdigest(),
    )
    monkeypatch.setattr(
        cli, "_applied_encoding_manifest_verifier", lambda: PRIVATE.public_key()
    )
    monkeypatch.setattr(
        cli, "_current_guard_encoder_execution_identity", lambda: ENCODER
    )
    monkeypatch.setattr(
        cli, "_read_only_guard_encoder_execution_identity", lambda *_: ENCODER
    )
    monkeypatch.setattr(
        cli, "_require_clean_axiom_encode_git_provenance", lambda: PROVENANCE
    )
    signer = SimpleNamespace(asked=0)

    def require_signer():
        signer.asked += 1
        return BROKER

    monkeypatch.setattr(
        cli, "_require_applied_encoding_manifest_signer", require_signer
    )
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    cli._RETIRED_SOURCE_METADATA_BASE_BLOB_CACHE.clear()
    return SimpleNamespace(
        repo=repo,
        base=base,
        signer=signer,
        args=SimpleNamespace(
            policy_repo_path=repo, corpus_path=corpus, plan=plan, dry_run=False
        ),
    )


def prepare(checkout, capsys):
    cli.cmd_migrate_rule_end_date(checkout.args)
    return json.loads(capsys.readouterr().out)


def sign(checkout, capsys):
    """What the signing run would do with the plan, with a test key."""
    cli.cmd_migrate_retired_source_metadata(checkout.args)
    return json.loads(capsys.readouterr().out)


def command_refuses(checkout, match):
    before = repository_bytes(checkout.repo)
    with pytest.raises((SystemExit, RuntimeError), match=match):
        cli.cmd_migrate_rule_end_date(checkout.args)
    assert repository_bytes(checkout.repo) == before
    assert checkout.signer.asked == 0


def test_the_command_writes_the_file_the_receipt_and_the_pins_and_signs_nothing(
    tmp_path, monkeypatch, capsys
):
    checkout = make_checkout(tmp_path, monkeypatch)
    before = repository_bytes(checkout.repo)
    report = prepare(checkout, capsys)
    after = repository_bytes(checkout.repo)

    assert after[MODULE].decode() == ENDED
    new_hash = hashlib.sha256(ENDED.encode()).hexdigest()
    old_hash = hashlib.sha256(TEXT.encode()).hexdigest()
    assert after[PINNER].decode() == before[PINNER].decode().replace(old_hash, new_hash)
    assert {path for path in after if after[path] != before.get(path)} == {
        MODULE,
        PINNER,
        report["receipt_path"],
    }
    assert before.keys() <= after.keys()
    assert checkout.signer.asked == 0
    assert report["signed"] is False
    assert "must confirm" in report["to_confirm"]
    receipt = json.loads(after[report["receipt_path"]])
    [bound] = receipt["corpus_binding"]["primaries"]
    assert bound["corpus_citation_path"] == CITATION
    # Without a signature the guard admits nothing.
    assert guard(checkout, changed(report))


@pytest.mark.parametrize("owner", ["legacy", "absent"])
def test_the_guard_admits_the_signed_edit_as_one_whole_change(
    tmp_path, monkeypatch, capsys, owner
):
    checkout = make_checkout(tmp_path, monkeypatch, owner=owner)
    report = sign(checkout, capsys)
    assert (checkout.repo / MODULE).read_text() == ENDED
    paths = changed(report)
    assert (
        cli._retired_source_metadata_change_set_issues(
            checkout.repo, paths, base_ref=checkout.base
        )
        == []
    )
    # It must land alone, whole, and on its own base.
    (checkout.repo / READER).write_text("format: rulespec/v1\nrules: []\n")
    assert cli._retired_source_metadata_change_set_issues(
        checkout.repo, [*paths, READER], base_ref=checkout.base
    )
    (checkout.repo / READER).unlink()
    assert cli._retired_source_metadata_change_set_issues(
        checkout.repo,
        [path for path in paths if path != PINNER],
        base_ref=checkout.base,
    )


def _resign(checkout, path):
    """Bind the file's present bytes in a manifest with a valid signature."""

    target = checkout.repo / owner_path(path)
    manifest = json.loads(target.read_text())
    for entry in manifest["applied_files"]:
        entry["sha256"] = hashlib.sha256(
            (checkout.repo / entry["path"]).read_bytes()
        ).hexdigest()
    del manifest["signature"]
    cli._sign_applied_encoding_manifest(manifest, BROKER)
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def _rewrite_receipt(checkout, report, path, raw, **changes):
    """Name other bytes in a receipt with a right identity, and bind it."""

    old = checkout.repo / report["receipt_path"]
    receipt = json.loads(old.read_bytes())
    for item in receipt["files"]:
        if item["path"] == path:
            item["after_sha256"] = hashlib.sha256(raw).hexdigest()
    receipt.update(changes)
    receipt["identity_sha256"] = receipt_identity_sha256(receipt)
    data = canonical_json_bytes(receipt) + b"\n"
    old.unlink()
    relative = RECEIPT_DIR / f"{receipt['identity_sha256']}.json"
    (checkout.repo / relative).write_bytes(data)
    for item in receipt["files"]:
        target = checkout.repo / owner_path(item["path"])
        manifest = json.loads(target.read_text())
        manifest["retired_source_metadata"] = {
            "receipt_path": relative.as_posix(),
            "receipt_sha256": hashlib.sha256(data).hexdigest(),
        }
        target.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        _resign(checkout, item["path"])
    paths = [item for item in changed(report) if item != report["receipt_path"]]
    return sorted([*paths, relative.as_posix()])


# (the file, what it holds after the edit, what a signed change puts there)
OTHER_CHANGES = {
    "the amount": (MODULE, "'1.60'", "'1.85'"),
    "the formula": (MODULE, "limit + 0.05", "limit + 0.10"),
    "the start day": (MODULE, "'2023-12-01'", "'2022-12-01'"),
    "the source": (MODULE, f": {CITATION}", ": us/statute/26/2"),
    "an earlier version": (MODULE, "'0.80'", "'0.85'"),
    "an earlier end": (MODULE, "'2022-12-31'", "'2022-11-30'"),
    "another last day": (MODULE, "'2023-12-31'", "'2024-12-31'"),
    "the end of one rule only": (MODULE, END, ""),
    "another file": (PINNER, "name: overview", "name: summary"),
    "the companion": (COMPANION, ": 1.6", ": 1.7"),
}


@pytest.mark.parametrize("with_receipt", [False, True])
def test_the_guard_refuses_every_other_difference_even_when_it_is_signed(
    tmp_path, monkeypatch, capsys, with_receipt
):
    """Each change alone: the file's manifest, and also the receipt, bind it."""

    checkout = make_checkout(tmp_path, monkeypatch)
    report = sign(checkout, capsys)
    signed = repository_bytes(checkout.repo)

    def admitted(paths):
        cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
        return (
            cli._retired_source_metadata_change_set_issues(
                checkout.repo, paths, base_ref=checkout.base
            )
            == []
        )

    # The control: the untouched change, written and signed again, is admitted.
    if with_receipt:
        same = _rewrite_receipt(checkout, report, MODULE, signed[MODULE])
        assert same == changed(report)
    _resign(checkout, MODULE)
    assert admitted(changed(report))

    wrongly_admitted = []
    for label, (path, before, after) in OTHER_CHANGES.items():
        text = signed[path].decode()
        assert before in text, label
        (checkout.repo / path).write_text(text.replace(before, after, 1))
        paths = sorted({*changed(report), path})
        if with_receipt:
            raw = (checkout.repo / path).read_bytes()
            paths = _rewrite_receipt(checkout, report, path, raw)
        _resign(checkout, MODULE if path == COMPANION else path)
        if admitted(paths) or guard(checkout, paths) == []:
            wrongly_admitted.append(label)
        for extra in repository_bytes(checkout.repo).keys() - signed.keys():
            (checkout.repo / extra).unlink()
        for name, raw in signed.items():
            (checkout.repo / name).write_bytes(raw)
    assert wrongly_admitted == []


def test_the_guard_refuses_a_signed_receipt_without_its_corpus_rows(
    tmp_path, monkeypatch, capsys
):
    """The rows are the only trace of the quotes that a replay can see."""

    checkout = make_checkout(tmp_path, monkeypatch)
    report = sign(checkout, capsys)
    raw = (checkout.repo / MODULE).read_bytes()
    paths = _rewrite_receipt(checkout, report, MODULE, raw, corpus_binding=None)
    cli._RETIRED_SOURCE_METADATA_REPLAY_CACHE.clear()
    issues = cli._retired_source_metadata_change_set_issues(
        checkout.repo, paths, base_ref=checkout.base
    )
    assert any("no corpus release binding" in str(issue) for issue in issues)
    assert guard(checkout, paths)


STORED = Path(__file__).parent / "fixtures/rule_end_date/receipts-v1.json"


def stored_receipts():
    for case in json.loads(STORED.read_text()):
        base_files = {path: text.encode() for path, text in case["base_files"].items()}
        yield case["name"], case["receipt"].encode(), base_files


def test_a_stored_receipt_replays_whatever_the_validator_reads(monkeypatch):
    """A landed receipt can't be edited, so its verdict must not move.

    If this fails, the change needs a new plan version. Never write the fixture new.
    """

    for name in (
        "_blank_formula_strings_and_comments",
        "_formula_local_identifiers",
        "_rule_effective_intervals",
        "local_rule_uses",
    ):
        monkeypatch.setattr(validator_pipeline, name, None)
    monkeypatch.setattr(start_date_evidence, "text_prints_date", None)
    monkeypatch.setattr(reviewed_replacement_pin_cascade, "import_closure", None)
    names = []
    for name, receipt, base_files in stored_receipts():
        migration = verify_migration_replay(receipt, base_files=base_files)
        assert migration.receipt_bytes == receipt
        names.append(name)
    assert names == ["amounts", "tables", "program-changed"]


def test_the_two_scripts_before_the_signing_run_know_the_plan():
    raw = json.dumps(payload())
    assert is_retired_source_metadata_plan(raw)
    assert expand(compact(raw.encode()).encode()) == raw.encode()


def test_the_plan_reads_files_without_the_validator():
    source = Path(rule_end_date.__file__).read_text()
    assert not re.search(r"^\s*(?:from|import)\s.*(?:harness|cascade)", source, re.M)


def test_a_replay_refuses_a_plan_that_no_longer_fits_the_receipt():
    migration, base_files = build()
    assert (
        verify_migration_replay(migration.receipt_bytes, base_files=base_files).files
        == migration.files
    )
    for change in ("last_day", "rules"):
        receipt = copy.deepcopy(dict(migration.receipt))
        plan = receipt["plan"]["end_date"]
        plan[change] = {"last_day": "2023-11-30", "rules": ["pregnant_limit"]}[change]
        receipt["identity_sha256"] = receipt_identity_sha256(receipt)
        with pytest.raises(RetiredSourceMetadataError):
            verify_migration_replay(
                canonical_json_bytes(receipt) + b"\n", base_files=base_files
            )


def test_the_command_refuses_a_quote_that_the_corpus_does_not_hold(
    tmp_path, monkeypatch
):
    checkout = make_checkout(tmp_path, monkeypatch, body=BODY.replace("185", "195"))
    command_refuses(checkout, "stands 0 times in the stored text")


def test_the_command_refuses_a_source_that_the_release_does_not_hold(
    tmp_path, monkeypatch
):
    first = {"corpus_citation_path": "us/statute/26/99", "quote": FIRST_DAY}
    checkout = make_checkout(tmp_path, monkeypatch, first_new_day=first)
    command_refuses(checkout, "us/statute/26/99")


def test_the_command_refuses_another_validator_finding(tmp_path, monkeypatch):
    checkout = make_checkout(tmp_path, monkeypatch)
    real = cli.static_ci_findings

    def one_more(module, **kwargs):
        ended = "effective_to: '2023-12-31'" in module.read_text()
        return [*real(module, **kwargs), *([{"message": "new"}] if ended else [])]

    monkeypatch.setattr(cli, "static_ci_findings", one_more)
    command_refuses(checkout, "changes the module's validator findings: 1 gained")


FAILS = "sha256:" + "1" * 64
FAILS_OTHERWISE = "sha256:" + "2" * 64


def test_a_waived_file_must_fail_as_before(tmp_path, monkeypatch, capsys):
    checkout = make_checkout(tmp_path, monkeypatch, waived={MODULE: FAILS})
    command_refuses(checkout, "needs --axiom-rules-engine-path")

    checkout.args.axiom_rules_path = tmp_path / "engine"
    for observed in (FAILS_OTHERWISE, None):
        monkeypatch.setattr(
            cli,
            "_fingerprint_validation_waiver_modules",
            measured({MODULE: observed, PINNER: None}),
        )
        command_refuses(checkout, "active record|must be retired")

    monkeypatch.setattr(
        cli,
        "_fingerprint_validation_waiver_modules",
        measured({MODULE: FAILS, PINNER: None}),
    )
    report = prepare(checkout, capsys)
    assert report["waived_files_measured"] == [MODULE]
    assert LEDGER not in {item["path"] for item in report["files"]}


def test_a_waived_reader_in_another_file_must_fail_as_before(tmp_path, monkeypatch):
    checkout = make_checkout(
        tmp_path,
        monkeypatch,
        waived={READER: FAILS},
        files={READER: READER_TEXT},
        new_state=program_changed(READER_RULE),
    )
    command_refuses(checkout, f"needs --axiom-rules-engine-path: .*{READER}")
    checkout.args.axiom_rules_path = tmp_path / "engine"
    monkeypatch.setattr(
        cli,
        "_fingerprint_validation_waiver_modules",
        measured({MODULE: None, PINNER: None, READER: FAILS_OTHERWISE}),
    )
    command_refuses(checkout, "active record")


def test_a_member_of_a_dated_series_is_refused(tmp_path, monkeypatch):
    series = {
        "format": SERIES_FORMAT,
        "series": [
            {
                "id": "limits",
                "periods": [
                    {
                        "from": first,
                        "to": last,
                        "source": "made up",
                        "modules": [module],
                    }
                    for first, last, module in (
                        ("2023-01-01", "2023-12-31", MODULE),
                        ("2024-01-01", "2024-12-31", PINNER),
                    )
                ],
            }
        ],
    }
    for period in series["series"][0]["periods"]:
        period["modules"] = [
            item.removesuffix(".yaml").replace("/", ":", 1)
            for item in period["modules"]
        ]
    checkout = make_checkout(
        tmp_path, monkeypatch, files={SERIES_PATH.as_posix(): json.dumps(series)}
    )
    command_refuses(checkout, "is a member of the dated series limits")


def test_the_command_and_the_guard_read_programs_and_every_rule_file(
    tmp_path, monkeypatch, capsys
):
    shown = PROGRAM_TEXT.replace("aged", "pregnant")
    checkout = make_checkout(
        tmp_path, monkeypatch, files={PROGRAM: shown, MANUAL: READER_TEXT}
    )
    command_refuses(checkout, re.escape(f"{MANUAL} (is_eligible)"))

    (checkout.repo / MANUAL).write_text(
        READER_TEXT.replace("income_share <= pregnant_effective_limit", "1")
    )
    git(checkout.repo, "commit", "-am", "the manual reads another rule")
    checkout.base = git(checkout.repo, "rev-parse", "HEAD")
    plan = json.loads(checkout.args.plan.read_text())
    checkout.args.plan.write_text(json.dumps({**plan, "base_commit": checkout.base}))
    command_refuses(checkout, f"the program {PROGRAM} shows pregnant_limit")

    (checkout.repo / PROGRAM).write_text(PROGRAM_TEXT)
    git(checkout.repo, "commit", "-am", "another output")
    checkout.base = git(checkout.repo, "rev-parse", "HEAD")
    plan = json.loads(checkout.args.plan.read_text())
    checkout.args.plan.write_text(json.dumps({**plan, "base_commit": checkout.base}))
    report = sign(checkout, capsys)
    receipt = json.loads((checkout.repo / report["receipt_path"]).read_bytes())
    [primary] = receipt["primaries"]
    assert primary["programs_that_include_the_module"] == [PROGRAM]
    assert primary["files_that_name_the_module"] == [MANUAL, PINNER]
    assert (
        cli._retired_source_metadata_change_set_issues(
            checkout.repo, changed(report), base_ref=checkout.base
        )
        == []
    )


def test_the_command_takes_only_an_end_date_plan(tmp_path, monkeypatch):
    checkout = make_checkout(tmp_path, monkeypatch)
    checkout.args.plan.write_text(
        json.dumps(
            {
                "schema_version": PLAN_SCHEMA,
                "base_commit": checkout.base,
                "modules": [MODULE],
            }
        )
    )
    command_refuses(checkout, "migrate-rule-end-date takes only an end date plan")


# --- the answers --------------------------------------------------------------------


def test_real_engine_answers_the_same_up_to_the_last_day(real_engine, tmp_path):
    """December gives the old amount, January is refused, the other rule goes on."""

    answers = {}
    for label, text in (("before", TEXT), ("after", ENDED)):
        root = tmp_path / label / "rulespec-us"
        module = root / MODULE
        module.parent.mkdir(parents=True)
        module.write_text(text)
        artifact = tmp_path / f"{label}.json"
        compiled = run_rulespec_compile(
            binary=real_engine.binary,
            program=module,
            rulespec_roots=[root],
            output=artifact,
            cwd=real_engine.root,
            env=Names(os.environ),
        )
        assert compiled.returncode == 0, compiled.stderr or compiled.stdout
        name = "us:policies/example/income-limits#pregnant_effective_limit"
        for month in ("2023-12", "2024-01"):
            test_file = module.with_suffix(".test.yaml")
            test_file.write_text(
                yaml.safe_dump(
                    [
                        {
                            "name": "x",
                            "period": month,
                            "input": {},
                            "output": {name: 1.65},
                        }
                    ]
                )
            )
            result = cli._execute_rulespec_test_file(
                test_file,
                binary=real_engine.binary,
                axiom_rules_path=real_engine.root,
                env=Names(os.environ),
                rulespec_roots=[root],
                tmp_path=tmp_path,
                compiled_cache={module: (artifact, json.loads(artifact.read_text()))},
                policy_repo_path=root / "us",
            )
            answers[label, month] = result["failures"] == []
    assert answers == {
        ("before", "2023-12"): True,
        ("before", "2024-01"): True,
        ("after", "2023-12"): True,
        ("after", "2024-01"): False,
    }
