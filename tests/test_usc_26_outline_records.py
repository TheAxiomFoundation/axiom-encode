"""Subsections and paragraphs of 26 U.S.C. 24 and 32 on the list of U.S. Code outlines.

``usc_26_24_32_outline_places.jsonl`` names each listed text by its citation path, digest
and length, with the place of every label in it: where the label stands, and its printed
path below the row's own citation. The texts themselves are not in this repository. They
are those of the Office of the Law Revision Counsel, in axiom-corpus version
``2026-12-26-usc-119-162-sections-24-32-152-title-26``. The places were compared with the
separately stored paragraphs of the same provisions.

Somebody other than the author compares the places of a row with the printed Code before
the row joins the list, and answers these questions for each label:

1. Does it stand below the label that the Code prints above it, and at that level?
2. Is a label of the printed text missing, or does the list name one that the Code only
   refers to?

The tests read a made-up text for each row: filler words, with the row's labels where the
fixture puts them.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from pathlib import Path

import pytest

from axiom_encode.harness import source_completeness as completeness
from axiom_encode.harness import validator_pipeline as vp

FIXTURES = Path(__file__).parent / "fixtures" / "source_completeness"
ROWS = {
    row["citation_path"]: row
    for row in map(
        json.loads,
        (FIXTURES / "usc_26_24_32_outline_places.jsonl")
        .read_text(encoding="utf-8")
        .splitlines(),
    )
}
XX = "us/statute/42/1396a/xx"


def _branches(text: str, citation: str) -> tuple:
    return completeness.recognize_source_structure(text, corpus_citation_path=citation)


def _places(text: str, citation: str) -> list[list]:
    """``[start, printed path]`` for each label that the check reads in a text."""

    return [
        [branch.start, "".join(f"({label})" for label in branch.display_path)]
        for branch in _branches(text, citation)
        if branch.kind in ("paragraph", "letter")
    ]


def _record(text: str, citation: str) -> tuple[str, str, int]:
    return citation, hashlib.sha256(text.encode()).hexdigest(), len(text)


def _list(patch, *records: tuple[str, str, int]) -> None:
    patch.setattr(completeness, "_US_CODE_OUTLINE_RECORDS", records)


def _filler(citation: str) -> str:
    """A made-up text of the row's length with the row's labels at their places."""

    row = ROWS[citation]
    text = ("words " * row["length"])[: row["length"] - 1] + "."
    for start, path in row["places"]:
        label = path[path.rindex("(") :]
        line = f"{label} The rule"
        text = f"{text[: start - 1]}\n" * (start > 0) + line + text[start + len(line) :]
    return text


# -- the listed rows ----------------------------------------------------------


def test_every_record_has_its_places_in_the_tests():
    first, *others = completeness._US_CODE_OUTLINE_RECORDS
    # tests/test_parenthesized_outline_us_code_levels.py holds the places of the first.
    assert first[0] == XX
    assert others == [
        (r["citation_path"], r["sha256"], r["length"]) for r in ROWS.values()
    ]
    assert len(others) == 12


@pytest.mark.parametrize("citation", ROWS)
def test_the_places_fit_together(citation):
    starts, places = zip(*ROWS[citation]["places"], strict=True)
    assert list(starts) == sorted(set(starts))
    assert starts[-1] < ROWS[citation]["length"]
    paths = [re.findall(r"\w+", place) for place in places]
    levels = [r"\d+", "[A-Z]", "[ivx]+", "[IVX]+"][citation.count("/") - 4 :]
    for place, labels in zip(places, paths, strict=True):
        assert place == "".join(f"({label})" for label in labels)
        assert paths.count(labels) == 1
        assert labels[:-1] in [[], *paths]
        for label, level in zip(labels, levels, strict=False):
            assert re.fullmatch(level, label), place


@pytest.mark.parametrize("citation", ROWS)
def test_labels_at_these_places_are_read_there(monkeypatch, citation):
    text, places = _filler(citation), ROWS[citation]["places"]
    assert len(text) == ROWS[citation]["length"]
    _list(monkeypatch)
    before = _branches(text, citation)
    assert _places(text, citation) != places
    _list(monkeypatch, _record(text, citation))
    assert _places(text, citation) == places
    # No label that is read without the list gets lost.
    starts = {start for start, _path in places}
    assert {branch.start for branch in before if branch.path} <= starts
    listed = [branch for branch in _branches(text, citation) if not branch.path]
    assert listed == [branch for branch in before if not branch.path]


# -- every other text ---------------------------------------------------------


@pytest.mark.parametrize("citation", ROWS)
def test_another_text_or_path_reads_as_without_the_list(monkeypatch, citation):
    text = _filler(citation)
    others = [
        (text.replace("words", "Words", 1), citation),
        (text[:-1], citation),
        (text, citation.replace("/26/", "/25/")),
        (text, f"{citation}/A"),
        (text, citation.rpartition("/")[0]),
    ]
    _list(monkeypatch)
    before = [_branches(*other) for other in others]

    def reader(*_args, **_kwargs):
        raise AssertionError("only a listed text gets this reader")

    _list(monkeypatch, _record(text, citation))
    monkeypatch.setattr(completeness, "_us_code_outline_readings", reader)
    assert [_branches(*other) for other in others] == before
    with pytest.raises(AssertionError, match="only a listed text"):
        _branches(text, citation)


# -- a list between (A) and (B) -----------------------------------------------

RULE = """\
(A) Grant A person gets a grant who—
(i) has a child at the school, or
(ii) has no child at the school, if—
(I) she lives in the district, and
(II) she works at the school.
(B) Limit No grant is made to a person who is in default."""
PLACES = "(A) (A)(i) (A)(ii) (A)(ii)(I) (A)(ii)(II) (B)".split()
UNIT = "us/statute/20/9999/z/1"


def _listed(monkeypatch, text: str) -> list[str]:
    with monkeypatch.context() as patch:
        _list(patch, _record(text, UNIT))
        return [path for _start, path in _places(text, UNIT)]


def test_subclauses_may_stand_between_the_first_two_subparagraphs(monkeypatch):
    assert _listed(monkeypatch, RULE) == PLACES
    assert [path for _start, path in _places(RULE, UNIT)] != PLACES


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A label that stands twice or is skipped.
        ("(B) Limit", "(A) Limit"),
        ("(B) Limit", "(C) Limit"),
        ("(II) she works", "(I) she works"),
        ("in default.", "in default.\n(B) Loans No loan is made."),
        # A label inside a quotation.
        ("is in default.", "signs “I owe\n(C) nothing”."),
        ("if—\n(I) she lives in the", "if she signs “—\n(I) I live in this”"),
    ],
)
def test_an_unproven_outline_keeps_the_earlier_reading(monkeypatch, old, new):
    assert RULE.count(old) == 1
    text = RULE.replace(old, new)
    earlier = [path for _start, path in _places(text, UNIT)]
    assert _listed(monkeypatch, text) == earlier


# -- the finding --------------------------------------------------------------


def _missed(cited: list[str]) -> list[str]:
    """What the check says of the parts that a file with these citations misses."""

    module = "us:statutes/20/9999/z/1"
    rules = "".join(
        f"""\
  - name: rule_{number}
    kind: derived
    dtype: Judgment
    source: 20 U.S.C. 9999(z)(1){place}
    versions:
      - effective_from: '2026-01-01'
        formula: is_student
"""
        for number, place in enumerate(cited)
    )
    case = {
        "name": "student",
        "period": "2026",
        "input": {f"{module}#input.is_student": True},
        "output": {f"{module}#rule_{n}": "holds" for n in range(len(cited))},
    }
    result = completeness.analyze_complete_source_unit(
        f"""format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {UNIT}
rules:
{rules}""",
        RULE,
        corpus_citation_path=UNIT,
        test_cases=[case],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [str(x) for x in result.issues if "neither encoded nor" in str(x)]


def test_a_file_that_cites_the_printed_places_misses_nothing(monkeypatch):
    _list(monkeypatch, _record(RULE, UNIT))
    assert _missed(PLACES) == []


@pytest.mark.parametrize("left_out", ["(A)(ii)(I)", "(A)(ii)(II)"])
def test_a_finding_names_the_printed_place_of_a_subclause(monkeypatch, left_out):
    _list(monkeypatch, _record(RULE, UNIT))
    [finding] = _missed([place for place in PLACES if place != left_out])
    assert f"at provision {left_out} of {UNIT} is neither" in finding
    assert f"write `20 U.S.C. 9999(z)(1){left_out.lower()}`" in finding
