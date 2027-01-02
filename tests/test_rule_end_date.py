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
    stated_day,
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
from tests.test_cli import _write_active_corpus_row, _write_test_rulespec_toolchain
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
# The row after it in the same file of the law release.
NEXT = "us/statute/26/2"
NEXT_TEXT = "Nobody pays a fee."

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
}


def program_changed(*readers):
    return {
        "kind": "program-changed",
        "corpus_citation_path": CITATION,
        "readers": [{"path": path, "rule": rule} for path, rule in readers],
    }


PROGRAM_CHANGED = program_changed()
READER_RULE = (READER, "is_eligible")


def day(claim="first-new-day", **choice):
    return {"corpus_citation_path": CITATION, "printed_day_is": claim, **choice}


def stored_row(path, stands, text, heading=None):
    return {
        "corpus_citation_path": path,
        "heading": heading,
        "stands": stands,
        "text": text,
    }


def section(body=BODY, **changes):
    return {
        "rules": ["pregnant_limit", "pregnant_effective_limit"],
        "last_day": "2023-12-31",
        "day": day(),
        "new_state": {"kind": "amounts", "amounts": [dict(AMOUNT)]},
        "stored_text": [
            stored_row(CITATION, "day", body),
            stored_row(NEXT, "after", NEXT_TEXT),
        ],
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


BOTH = "In force from April 1, 2026 until March 31, 2027."


@pytest.mark.parametrize(
    ("text", "claim", "last_day", "choice"),
    [
        ("The limit applies through March 31, 2027.", "last-day", "2027-03-31", {}),
        # "Until" can mean both days: the plan claims one, and a person confirms it.
        ("The limit applies until March 31, 2027.", "last-day", "2027-03-31", {}),
        ("The limit applies until March 31, 2027.", "first-new-day", "2027-03-30", {}),
        ("Effective April 1, 2027", "first-new-day", "2027-03-31", {}),
        ("It takes effect on 4/1/2027.", "first-new-day", "2027-03-31", {}),
        ("Effective 2027-04-01", "first-new-day", "2027-03-31", {}),
        ("Effective the 1st day of April, 2027", "first-new-day", "2027-03-31", {}),
        (BOTH, "last-day", "2027-03-31", {"printed_day": "2027-03-31"}),
        (BOTH, "first-new-day", "2026-03-31", {"printed_day": "2026-04-01"}),
        # The same date twice is one date.
        ("April 1, 2027 (4/1/2027) is the start.", "first-new-day", "2027-03-31", {}),
    ],
)
def test_the_last_day_follows_from_the_printed_day_and_the_claim(
    text, claim, last_day, choice
):
    changes = {"day": day(claim, **choice), "body": f"{text}\n\n{NEW_AMOUNT}"}
    migration, _ = build(last_day=last_day, **changes)
    [ended, _] = migration.receipt["primaries"][0]["ended_rules"]
    assert ended["effective_to"] == last_day
    for wrong in range(-2, 3):
        other = (date.fromisoformat(last_day) + timedelta(days=wrong)).isoformat()
        if wrong:
            assert f"last_day can't be {other}" in refusal(last_day=other, **changes)


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (BOTH, "prints 2026-04-01, 2027-03-31; printed_day must say which one counts"),
        ("Effective January 2024", "prints no date with day, month and year"),
        ("This amendment takes effect in 2024.", "prints no date with day"),
        # The day has to be a whole number.
        ("Section 12.1 January 2024 replaces it.", "prints no date with day"),
        ("It pays $1 January 2024.", "prints no date with day"),
        ("See docket 2024-01-01-77.", "prints no date with day"),
        ("It takes effect on January 32, 2024.", "prints no date with day"),
    ],
)
def test_a_row_without_one_full_date_is_refused(text, reason):
    assert reason in refusal(body=f"{text}\n\n{NEW_AMOUNT}")


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"printed_day": "2024-01-02"}, "does not print 2024-01-02"),
        ({"printed_day": "January 1, 2024"}, "printed_day must be a calendar day"),
        ({"printed_day_is": "until"}, "must be last-day or first-new-day"),
        ({"printed_day_is": ["last-day"]}, "must be last-day or first-new-day"),
        ({"corpus_citation_path": [CITATION]}, "must be the path of a row"),
        # A plan has no words of its own.
        ({"quote": FIRST_DAY}, "day must contain exactly"),
    ],
)
def test_a_choice_and_a_claim_have_one_shape(changes, reason):
    assert reason in refusal(day={**day(), **changes})


def test_a_numeric_date_counts_twice_where_the_day_can_come_first():
    read = stated_day.printed_days
    assert read("from 1/4/2024", "us-ny") == {date(2024, 1, 4)}
    assert read("from 1/4/2024", "uk") == {date(2024, 1, 4), date(2024, 4, 1)}
    assert read("from 13/4/2024", "uk") == {date(2024, 4, 13)}


def test_a_last_day_before_the_rule_starts_is_refused():
    changes = {"body": f"Effective December 1, 2023\n{NEW_AMOUNT}"}
    assert "starts on 2023-12-01, after the last day" in refusal(
        last_day="2023-11-30", **changes
    )


# --- the stored law ------------------------------------------------------------------


def law(*rows):
    """A law release: path, text, and the heading, parent and ordinal if any."""

    found = [
        SimpleNamespace(
            row=SimpleNamespace(citation_path=path),
            body=text or "",
            **{
                "heading": None,
                "parent_citation_path": None,
                "ordinal": None,
                **dict(*more),
            },
        )
        for path, text, *more in rows
    ]
    return lambda _citation: found


RELEASE = law((CITATION, BODY), (NEXT, NEXT_TEXT))


def around(release, path=CITATION, **changes):
    """Which rows a person sees for a day that stands in this one."""

    plan = section(day={**day(), "corpus_citation_path": path}, **changes)
    found = rule_end_date.stored_text(plan, release)
    return [(row["corpus_citation_path"], row["stands"]) for row in found]


def test_the_plan_holds_the_whole_rows_of_the_release():
    assert rule_end_date.stored_text(section(), RELEASE) == section()["stored_text"]
    migration, _ = build()
    assert rule_end_date.require_stored_text(migration, RELEASE) is None


@pytest.mark.parametrize(
    "change",
    [
        lambda rows: rows[0].update(text=rows[0]["text"][:-1]),
        lambda rows: rows[0].update(text=rows[0]["text"].replace("\n", " ")),
        lambda rows: rows[0].update(heading="A heading"),
        lambda rows: rows[1].update(text=None),
        lambda rows: rows[1].update(text="Nobody pays."),
        lambda rows: rows[1].update(stands="before"),
        lambda rows: rows.pop(),
        lambda rows: rows.append(stored_row("us/statute/26/3", "parent", "More.")),
        lambda rows: rows.insert(1, stored_row("us/statute/26/3", "before", "More.")),
    ],
)
def test_every_other_text_is_refused(change):
    rows = section()["stored_text"]
    change(rows)
    migration, _ = build(stored_text=rows)
    with pytest.raises(RetiredSourceMetadataError, match="not what the law release"):
        rule_end_date.require_stored_text(migration, RELEASE)


def test_the_rows_above_and_beside_the_day_are_always_there():
    page = "us-xx/manual/limits"
    release = law(
        (page, None, {"heading": "Limits"}),
        (f"{page}/1", "This increase does not apply to:"),
        (f"{page}/2", f"(1) Benefits issued after January 1, 2024. {NEW_AMOUNT}"),
        (f"{page}/3", "unless the State renews the old one."),
        (f"{page}/4", "Another subject."),
        (CITATION, BODY),
    )
    assert around(release, f"{page}/2") == [
        (f"{page}/2", "day"),
        (page, "parent"),
        (f"{page}/1", "before"),
        (f"{page}/3", "after"),
        # The new amount stands in a row of its own.
        (CITATION, "new-state"),
    ]
    assert around(release, f"{page}/1")[1:3] == [
        (page, "parent"),
        (f"{page}/2", "after"),
    ]
    # The new state can stand in a row that is there already.
    state = {**PROGRAM_CHANGED, "corpus_citation_path": f"{page}/3"}
    assert around(release, f"{page}/2", new_state=state)[-1] == (f"{page}/3", "after")


def test_two_orders_of_a_release_give_the_neighbours_of_both():
    """A file that is sorted by name has page 10 before page 2."""

    pages = [
        (f"us-xx/manual/{number}", f"Page {number}.", {"ordinal": number})
        for number in (1, 10, 11, 2, 3)
    ]
    found = around(law(*pages, (CITATION, BODY)), "us-xx/manual/2")
    assert found[1:-1] == [
        ("us-xx/manual/11", "before"),
        ("us-xx/manual/1", "before"),
        ("us-xx/manual/3", "after"),
    ]
    # The release can name another parent than the path does.
    above = {"parent_citation_path": "us-xx/manual/3"}
    moved = law(*pages[:-1], ("us-xx/manual/3", "Page 3."), (CITATION, BODY, above))
    assert around(moved) == [(CITATION, "day"), ("us-xx/manual/3", "parent")]


def test_a_row_is_named_whole():
    below = f"{CITATION}/a"
    held = law(
        (CITATION, BODY), (below, FIRST_DAY.replace(" ", "\n")), (NEXT, NEXT_TEXT)
    )
    assert around(held) == [(CITATION, "day"), (NEXT, "after")]
    for release, reason in (
        (
            law((CITATION, BODY), (below, "unless renewed")),
            "hold text that this row lacks",
        ),
        (law((CITATION, " ")), "holds no row us/statute/26/1 with its own text"),
        (law((NEXT, BODY)), "holds no row us/statute/26/1 with its own text"),
    ):
        with pytest.raises(RetiredSourceMetadataError, match=reason):
            around(release)


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ([], "must list the rows"),
        ([stored_row(NEXT, "after", "x")], "must hold every row that the plan names"),
        ([stored_row(CITATION, "parent", BODY)], "must hold every row"),
        (
            [stored_row(CITATION, "day", BODY), stored_row(NEXT, "day", "x")],
            "must hold every row",
        ),
        (
            [stored_row(CITATION, "day", BODY), stored_row(NEXT, "new-state", "x")],
            "must hold every row",
        ),
        ([stored_row(CITATION, "day", BODY)] * 2, "names no row of its own"),
        ([stored_row(CITATION, "beside", BODY)], "no known place"),
        ([stored_row(CITATION, "day", " ")], "has no text of its own"),
        ([stored_row(CITATION, "day", 3)], "must be text or null"),
        ([{**stored_row(CITATION, "day", BODY), "cut": 1}], "must contain exactly"),
        (
            [stored_row(CITATION, "day", BODY + " " * 6000)],
            f"has {len(BODY) + 6000} characters; the page shows 6000 at most, so name a "
            "smaller row",
        ),
        (
            [stored_row(CITATION, "day", BODY), stored_row(NEXT, "after", "x" * 6001)],
            "has 6001 characters; the page shows 6000 at most, so a day beside this row "
            "needs a new encoding",
        ),
    ],
)
def test_the_list_of_texts_has_one_shape(rows, reason):
    assert reason in refusal(stored_text=rows)


@pytest.mark.parametrize(
    ("state", "reason"),
    [
        ({}, "must give the new amounts"),
        ({"kind": "amounts", "amounts": []}, "must name the new amount"),
        (
            {"kind": "program-changed", "statement": "The amounts are different now."},
            "must contain exactly corpus_citation_path, kind, readers",
        ),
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
            "does not print 1.90",
        ),
        # A part of a printed number is no number: 18 in 185 percent.
        (
            {"kind": "amounts", "amounts": [{**AMOUNT, "amount": "18"}]},
            "does not print 18",
        ),
        (
            {"kind": "amounts", "amounts": [{**AMOUNT, "amount": "1.6"}]},
            "has the amount 1.6 already",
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


def new_table(amount="1150"):
    entry = {**AMOUNT, "amount": amount}
    return {"kind": "amounts", "amounts": [entry]}


TABLE = {"new_state": new_table(), "body": f"{FIRST_DAY}\n{NEW_TABLE}"}


def test_the_new_amount_of_a_table_is_one_that_the_old_one_lacks():
    assert build(TABLE_TEXT, **TABLE)[0].files
    for amount in ("1100", "1500"):
        changes = {**TABLE, "new_state": new_table(amount)}
        changes["body"] += " A child: $1,100."
        assert f"has the amount {amount} already" in refusal(TABLE_TEXT, **changes)


def test_a_changed_table_keeps_the_refusal_for_readers_in_other_files():
    text = refusal(TABLE_TEXT, files={READER: READER_TEXT}, **TABLE)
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
    for path, text in ((CITATION, body), (NEXT, NEXT_TEXT)):
        release = _write_active_corpus_row(corpus, path, text)
    _write_test_rulespec_toolchain(repo, release_content_sha256=release.content_sha256)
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
            policy_repo_path=repo,
            corpus_path=corpus,
            plan=plan,
            dry_run=False,
            add_stored_text=False,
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
    """The rows are the only trace of the law release that a replay can see."""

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


def test_the_command_writes_the_stored_text_into_the_plan(
    tmp_path, monkeypatch, capsys
):
    checkout = make_checkout(tmp_path, monkeypatch, body=BODY.replace("185", "186"))
    command_refuses(checkout, "not what the law release holds.*: us/statute/26/1$")
    plan = json.loads(checkout.args.plan.read_text())
    del plan["end_date"]["stored_text"]
    checkout.args.plan.write_text(json.dumps(plan))
    command_refuses(checkout, "must contain exactly")

    checkout.args.add_stored_text = True
    before = repository_bytes(checkout.repo)
    cli.cmd_migrate_rule_end_date(checkout.args)
    assert repository_bytes(checkout.repo) == before
    [row, after] = json.loads(checkout.args.plan.read_text())["end_date"]["stored_text"]
    assert row["text"] == BODY.replace("185", "186")
    assert after == stored_row(NEXT, "after", NEXT_TEXT)
    checkout.args.add_stored_text = False
    # The new text prints another amount than the plan names.
    command_refuses(checkout, "does not print 1.85")
    plan = checkout.args.plan
    plan.write_text(plan.read_text().replace('"1.85"', '"1.86"'))
    assert prepare(checkout, capsys)["receipt_path"]


def test_the_command_refuses_a_row_that_the_release_does_not_hold(
    tmp_path, monkeypatch
):
    path = "us/statute/26/99"
    rows = [stored_row(path, "day", BODY)]
    state = {**PROGRAM_CHANGED, "corpus_citation_path": path}
    source = {**day(), "corpus_citation_path": path}
    checkout = make_checkout(
        tmp_path, monkeypatch, day=source, new_state=state, stored_text=rows
    )
    command_refuses(checkout, path)
    checkout.args.add_stored_text = True
    command_refuses(checkout, f"holds no row {path}")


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
