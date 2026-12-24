"""Reviewed readings of the dates that a unit text prints.

A reviewed replacement may keep the start of the replaced module only while
the source states no date. A text can print a date that starts nothing, such
as the year in the name of an Act. The code cannot tell the two apart, so a
person reads the text. A record holds that reading for one rule and one exact
text: every date that the text prints, at its offset, with the reason why it is
no start of the rule.

A record can also hold ``in_force``: the reviewer's statement that the rule was
in force on one date. Some dates need it before a replacement carries them
(``start_date_evidence.IN_FORCE_STATEMENT_STARTS``). Such a record may be about
a text that prints no date.

The only reader is ``start_date_evidence.replacement_carry_refusal``. It
compares the dates of a record with the dates that its own detector finds. A
record gives no start and no basis, and it lifts no other barrier.
"""

import json
from datetime import date
from functools import cache
from pathlib import Path
from types import SimpleNamespace

from . import reviewed_alternative_lists as registry
from . import reviewed_readings as readings

FIELDS = set(
    "citation_path source_text_sha256 rule dates author reviewer reviewed_at review_evidence".split()
)
DATE_FIELDS = {"physical_start", "text", "reason"}
IN_FORCE_FIELDS = {"start", "statement"}


def parse(raw):
    """The records of the file. One malformed or repeated record is an error."""

    records = {}
    for line in raw.splitlines():
        if not line:
            continue
        row = json.loads(
            line, object_pairs_hook=registry._object_without_duplicate_keys
        )
        readings.require(isinstance(row, dict) and set(row) - {"in_force"} == FIELDS)
        if "in_force" in row:
            stated = row["in_force"]
            readings.require(
                isinstance(stated, dict) and set(stated) == IN_FORCE_FIELDS
            )
            registry._literal(stated["start"], "start")
            readings.require(
                date.fromisoformat(stated["start"]).isoformat() == stated["start"]
            )
            registry._one_line(stated["statement"], "statement")
        for field in ("citation_path", "rule"):
            registry._literal(row[field], field)
            readings.require(row[field].strip() == row[field])
        registry._digest(row["source_text_sha256"], "digest")
        # Without a printed date a record holds only the in-force statement.
        readings.require(isinstance(row["dates"], list))
        readings.require(row["dates"] or "in_force" in row)
        end = 0
        for item in row["dates"]:
            readings.require(isinstance(item, dict) and set(item) == DATE_FIELDS)
            start, text = item["physical_start"], item["text"]
            readings.require(isinstance(text, str) and text.strip() == text != "")
            # In source order, and no date inside another one.
            readings.require(type(start) is int and start >= end)
            end = start + len(text)
            registry._one_line(item["reason"], "reason")
        readings.check_review(row)
        # As in the registry of alternative lists: a person answers for it.
        readings.require(
            row["reviewer"] == registry.PENDING_REVIEWER
            or registry._GITHUB_LOGIN.fullmatch(row["reviewer"])
        )
        key = (row["citation_path"], row["source_text_sha256"], row["rule"])
        readings.require(key not in records)
        records[key] = row
    return tuple(records.values())


@cache
def load():
    """Load the packaged file, strictly. Tests and CI call this."""

    return parse(
        Path(__file__)
        .with_name("data")
        .joinpath("reviewed_date_readings.jsonl")
        .read_text("utf8")
    )


def lookup(citation_path, text, rule):
    """The reviewed record of this rule and this exact text, or ``None``.

    ``citation_path`` is the unit's requested corpus path. A pending review is
    no review. A file that cannot be read has no records.
    """

    try:
        return next(
            (
                row
                for row in load()
                if row["citation_path"] == citation_path
                and row["source_text_sha256"] == registry.text_sha256(text)
                and row["rule"] == rule
                and row["reviewer"] != registry.PENDING_REVIEWER
                and not readings.reviews_itself(row)
            ),
            None,
        )
    except Exception:
        # Fail closed on any load error, a RecursionError from a hostile line
        # included.
        return None


def owner_review_problems(rows, **arguments):
    """What is wrong with the owner reviews: the rule of the sister registry.

    The reviewer must be a code owner of this file. The tests check it: an
    installed package has no CODEOWNERS.
    """

    return registry.owner_review_problems(
        tuple(SimpleNamespace(**row) for row in rows),
        registry_path="data/reviewed_date_readings.jsonl",
        **arguments,
    )


def recorded_dates(row):
    """``(offset, text)`` of every date that a record covers."""

    return {(item["physical_start"], item["text"]) for item in row["dates"]}


def states_in_force(row, start):
    """Whether the reviewer states that the rule was in force on this date."""

    return row is not None and row.get("in_force", {}).get("start") == start.isoformat()
