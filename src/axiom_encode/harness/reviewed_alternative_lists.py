"""Reviewed exceptions for bulleted lists of alternatives, bound to exact text.

There is deliberately no source interpretation here. The gates-collapsed check
reads every bullet under a condition cue as one more simultaneous fact. For a
list of alternatives that reading is wrong. A registry entry records, for one
source unit and one exact text, the clause that a reviewer read as a list of
alternatives. For that clause the check is switched off: it verifies nothing
about the clause, and the entry says in plain words what it no longer verifies
and what the approving owner verified instead.

An entry applies only when the citation, the SHA-256 of the text and every
recorded line at its recorded offset match. Offsets count Python Unicode
characters; hashes cover UTF-8.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import UTC, date, datetime
from functools import lru_cache
from importlib.resources import files
from typing import Any, Mapping

REGISTRY_PATH = "data/reviewed_alternative_lists.jsonl"

# How the reviewer read one physical line after the chapeau.
#   alternative        one alternative of the list
#   outside_condition  text after the list that is not part of the condition
READINGS = frozenset({"alternative", "outside_condition"})

# ``reviewer`` is the owner who checked every recorded line against the source
# text: a GitHub login. Until an owner has done that, it is this marker and
# ``reviewed_at`` is null. The approving owner replaces both in the pull
# request that adds the entry, before merge.
PENDING_REVIEWER = "pending-owner-review"
_GITHUB_LOGIN = re.compile(r"@[A-Za-z0-9](?:[A-Za-z0-9-]{0,37}[A-Za-z0-9])?")


_REVIEW_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
# The registry did not exist before this date.
_FIRST_REVIEW_DATE = date(2026, 1, 1)


def _review_date(value: str) -> date:
    """Parse ``reviewed_at``: exactly YYYY-MM-DD, not before the registry."""

    if not _REVIEW_DATE.fullmatch(value):
        raise ValueError("reviewed_at must have the form YYYY-MM-DD")
    parsed = date.fromisoformat(value)
    if parsed < _FIRST_REVIEW_DATE:
        raise ValueError(f"reviewed_at is before {_FIRST_REVIEW_DATE.isoformat()}")
    return parsed


def utc_today() -> date:
    """The day that a review's date is compared with: the UTC day, on every machine."""

    return datetime.now(UTC).date()


def scanned_source_text(source_text: str) -> str:
    """Return the text that the check scans and that the digest covers.

    ``analyze_complete_source_unit`` strips the unit text before any check
    reads it. Offsets count characters of this stripped text.
    """

    return source_text.strip()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _literal(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value or any(c in value for c in "*?[]"):
        raise ValueError(f"{field} must be a nonempty literal without wildcards")
    return value


def _digest(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(c not in "0123456789abcdef" for c in value)
    ):
        raise ValueError(f"{field} must be a lowercase sha256")
    return value


def _one_line(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or "\n" in value
        or "\r" in value
    ):
        raise ValueError(f"{field} must be one nonblank physical line")
    return value


@dataclass(frozen=True)
class ReviewedLine:
    """One physical source line at an exact character offset."""

    physical_start: int
    line: str
    reading: str

    @property
    def physical_end(self) -> int:
        return self.physical_start + len(self.line)

    @classmethod
    def from_mapping(cls, value: Any, field: str, *, chapeau: bool) -> ReviewedLine:
        fields = {"physical_start", "line"} | (set() if chapeau else {"reading"})
        if not isinstance(value, Mapping) or set(value) != fields:
            raise ValueError(f"{field} has missing or unknown fields")
        start = value["physical_start"]
        if type(start) is not int or start < 0:
            raise ValueError(f"{field}.physical_start must be an integer >= 0")
        reading = "chapeau" if chapeau else value["reading"]
        if not chapeau and reading not in READINGS:
            raise ValueError(f"{field}.reading is unknown")
        return cls(start, _one_line(value["line"], f"{field}.line"), reading)

    def is_in(self, source_text: str) -> bool:
        """The line stands at its offset and is a whole physical line."""

        return (
            source_text[self.physical_start : self.physical_end] == self.line
            and (
                self.physical_start == 0 or source_text[self.physical_start - 1] == "\n"
            )
            and (
                self.physical_end == len(source_text)
                or source_text[self.physical_end] == "\n"
            )
        )


@dataclass(frozen=True)
class ReviewedAlternativeList:
    citation_path: str
    source_text_sha256: str
    chapeau: ReviewedLine
    lines: tuple[ReviewedLine, ...]
    reason: str
    not_examined: tuple[str, ...]
    owner_must_verify: tuple[str, ...]
    author: str
    reviewer: str
    reviewed_at: str | None

    @classmethod
    def from_mapping(cls, value: Any) -> ReviewedAlternativeList:
        if not isinstance(value, Mapping) or set(value) != set(
            cls.__dataclass_fields__
        ):
            raise ValueError("reviewed alternative list has missing or unknown fields")
        _literal(value["citation_path"], "citation_path")
        _digest(value["source_text_sha256"], "source_text_sha256")
        chapeau = ReviewedLine.from_mapping(value["chapeau"], "chapeau", chapeau=True)
        raw_lines = value["lines"]
        if not isinstance(raw_lines, (list, tuple)):
            raise ValueError("lines must be a list")
        lines = tuple(
            ReviewedLine.from_mapping(line, f"lines[{index}]", chapeau=False)
            for index, line in enumerate(raw_lines)
        )
        in_list = [line for line in lines if line.reading == "alternative"]
        if len(in_list) < 2:
            raise ValueError("a list of alternatives needs at least two alternatives")
        if any(line.reading != "alternative" for line in lines[: len(in_list)]):
            raise ValueError(
                "outside_condition lines may only follow the last line of the list"
            )
        previous = chapeau
        for line in lines:
            if line.physical_start <= previous.physical_end:
                raise ValueError("lines must follow the chapeau in source order")
            previous = line
        statements = {}
        for field in ("not_examined", "owner_must_verify"):
            raw = value[field]
            if not isinstance(raw, (list, tuple)) or not raw:
                raise ValueError(f"{field} must be a nonempty list")
            statements[field] = tuple(
                _one_line(item, f"{field}[{index}]") for index, item in enumerate(raw)
            )
        for field in ("reason", "author"):
            _one_line(value[field], field)
        reviewer, reviewed_at = value["reviewer"], value["reviewed_at"]
        if reviewer == PENDING_REVIEWER:
            if reviewed_at is not None:
                raise ValueError("a pending review has no reviewed_at")
        elif not isinstance(reviewer, str) or not _GITHUB_LOGIN.fullmatch(reviewer):
            raise ValueError(
                f"reviewer must be a GitHub login (@name) or {PENDING_REVIEWER!r}"
            )
        elif not isinstance(reviewed_at, str):
            raise ValueError("reviewed_at is required with a reviewer")
        else:
            _review_date(reviewed_at)
        return cls(
            value["citation_path"],
            value["source_text_sha256"],
            chapeau,
            lines,
            value["reason"],
            statements["not_examined"],
            statements["owner_must_verify"],
            value["author"],
            value["reviewer"],
            value["reviewed_at"],
        )

    @property
    def key(self) -> tuple[str, str, int]:
        return (
            self.citation_path,
            self.source_text_sha256,
            self.chapeau.physical_start,
        )

    def matches(self, citation_path: str, source_text: str) -> bool:
        """Citation, text digest and every recorded line agree with the source."""

        return (
            citation_path == self.citation_path
            and text_sha256(source_text) == self.source_text_sha256
            and self.chapeau.is_in(source_text)
            and all(line.is_in(source_text) for line in self.lines)
        )


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """Build one JSON object; a repeated key is an error, not a last-wins value."""

    value = dict(pairs)
    if len(value) != len(pairs):
        raise ValueError("a registry line repeats a JSON key")
    return value


def parse_reviewed_alternative_lists(raw: str) -> tuple[ReviewedAlternativeList, ...]:
    """Parse registry text. Any malformed or duplicate entry is an error."""

    entries = tuple(
        ReviewedAlternativeList.from_mapping(
            json.loads(line, object_pairs_hook=_object_without_duplicate_keys)
        )
        for line in raw.splitlines()
        if line
    )
    if len({entry.key for entry in entries}) != len(entries):
        raise ValueError("duplicate reviewed alternative list key")
    return entries


@lru_cache(maxsize=1)
def load_reviewed_alternative_lists() -> tuple[ReviewedAlternativeList, ...]:
    """Load the packaged registry, strictly. Tests and CI call this."""

    return parse_reviewed_alternative_lists(
        files("axiom_encode.harness")
        .joinpath(REGISTRY_PATH)
        .read_text(encoding="utf-8")
    )


def reviewed_alternative_lists_for(
    citation_path: str | None,
    source_text: str,
    *,
    entries: tuple[ReviewedAlternativeList, ...] | None = None,
) -> tuple[ReviewedAlternativeList, ...]:
    """Return the entries that are bound to this citation and this exact text.

    This fails closed: without a citation, with an unreadable or malformed
    registry, or on any mismatch, there is no entry and the check keeps every
    gate. ``tests/test_reviewed_alternative_lists.py`` makes a malformed
    committed registry fail loudly.
    """

    if not citation_path:
        return ()
    if entries is None:
        try:
            entries = load_reviewed_alternative_lists()
        except Exception:
            # Fail closed on any load error, a RecursionError from a hostile
            # line included.
            return ()
    return tuple(
        entry for entry in entries if entry.matches(citation_path, source_text)
    )


def owner_review_is_required(environ: Mapping[str, str] | None = None) -> bool:
    """Say whether a pending owner review must fail in this run.

    A local run may hold pending entries, and so may a draft pull request, so
    that the author can show the effect first. Every other run in GitHub
    Actions requires the owner review: a pull request that is ready for
    review, the merge queue, a push, and a manually dispatched run (which
    attaches its checks to the branch head like a pull request run). A pull
    request whose event payload cannot be read counts as ready.
    """

    environ = os.environ if environ is None else environ
    event = environ.get("GITHUB_EVENT_NAME", "")
    if environ.get("GITHUB_ACTIONS") != "true" and not event:
        return False
    if event not in {"pull_request", "pull_request_target"}:
        return True
    try:
        with open(environ["GITHUB_EVENT_PATH"], encoding="utf-8") as handle:
            draft = json.load(handle)["pull_request"]["draft"]
    except Exception:
        return True
    return draft is not True


def registry_code_owners(
    codeowners_text: str, registry_path: str = REGISTRY_PATH
) -> frozenset[str]:
    """Return the logins on the registry file's CODEOWNERS line.

    The result is empty when the file has no line for the registry, so that no
    reviewer can then count as an owner.
    """

    path = "/src/axiom_encode/harness/" + registry_path
    owners: frozenset[str] = frozenset()
    for line in codeowners_text.splitlines():
        fields = line.split("#", 1)[0].split()
        if fields and fields[0] == path:
            # The last matching line wins, as in GitHub.
            owners = frozenset(
                field for field in fields[1:] if _GITHUB_LOGIN.fullmatch(field)
            )
    return owners


def owner_review_problems(
    entries: tuple[ReviewedAlternativeList, ...],
    *,
    codeowners_text: str,
    today: date,
    review_required: bool,
    registry_path: str = REGISTRY_PATH,
) -> list[str]:
    """List what is wrong with the owner reviews of the entries.

    A review counts only when ``reviewer`` is a code owner of the registry
    file and ``reviewed_at`` is not in the future. A pending review is a
    problem only when ``review_required`` is true.
    """

    owners = registry_code_owners(codeowners_text, registry_path)
    problems = []
    for entry in entries:
        if entry.reviewer == PENDING_REVIEWER:
            if review_required:
                problems.append(
                    f"{entry.citation_path}: an owner must check the entry against "
                    "the source text and write their GitHub login into `reviewer`"
                )
        elif entry.reviewer not in owners:
            problems.append(
                f"{entry.citation_path}: reviewer {entry.reviewer} is not a code "
                "owner of the registry file"
            )
        elif entry.reviewed_at is None or _review_date(entry.reviewed_at) > today:
            problems.append(
                f"{entry.citation_path}: reviewed_at {entry.reviewed_at} is missing "
                "or in the future"
            )
    return problems


def main(argv: list[str] | None = None) -> int:
    """Print the digest and the line offsets that an entry must record."""

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("source", help="file that holds the unit text")
    args = parser.parse_args(argv)
    with open(args.source, encoding="utf-8") as handle:
        text = scanned_source_text(handle.read())
    print(f"source_text_sha256 {text_sha256(text)}")
    offset = 0
    for line in text.split("\n"):
        if line.strip():
            print(f"{offset}\t{json.dumps(line, ensure_ascii=False)}")
        offset += len(line) + 1
    return 0
