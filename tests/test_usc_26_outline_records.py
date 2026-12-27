"""Subsections and paragraphs of 26 U.S.C. 24 and 32 on the list of U.S. Code outlines.

``usc_26_24_32_outline_places.jsonl`` names each listed text by its citation path, digest
and length, with the place of every label in it: where the label stands, and its printed
path below the row's own citation. ``closing`` names the sentences without a label that
follow a list: where they start, the label before them, and the provision that the Code
prints them at (``""`` is the row itself). The texts themselves are not in this
repository. They are those of the Office of the Law Revision Counsel, in axiom-corpus
version
``2026-12-26-usc-119-162-sections-24-32-152-title-26``. The places were compared with the
separately stored paragraphs of the same provisions.

Somebody other than the author compares the places of a row with the printed Code before
the row joins the list, and answers these questions for each label:

1. Does it stand below the label that the Code prints above it, and at that level?
2. Is a label of the printed text missing, or does the list name one that the Code only
   refers to?
3. Does a sentence without a label follow a list, and at which level is it printed?

``COMPARED`` is the digest of the places that were compared. A change of the places needs
a new comparison and then its digest.

The tests read a made-up text for each row: filler words, with the row's labels where the
fixture puts them.
"""

from __future__ import annotations

import functools
import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from axiom_encode.harness import source_completeness as completeness
from axiom_encode.harness import validator_pipeline as vp

FIXTURES = Path(__file__).parent / "fixtures" / "source_completeness"
PLACES_FILE = (FIXTURES / "usc_26_24_32_outline_places.jsonl").read_text("utf-8")
COMPARED = "fe1ebbd152a1f379b4c3f1b092ecef5231c04423d540615beb4d39508f33d686"
ROWS = {row["citation_path"]: row for row in map(json.loads, PLACES_FILE.splitlines())}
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


def _list(patch, *records: tuple[str, str, int], closing: tuple = ()) -> None:
    patch.setattr(completeness, "_US_CODE_OUTLINE_RECORDS", records)
    patch.setattr(completeness, "_US_CODE_CLOSING_SENTENCES", closing)


def _path(place: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", place.lower()))


def _closing(citation: str) -> tuple:
    """The entry for the sentences that close a list in a row, if it has any."""

    if "closing" not in ROWS[citation]:
        return ()
    _start, label, owner = ROWS[citation]["closing"]
    return ((citation, _path(label), _path(owner)),)


def _filler(citation: str) -> str:
    """A made-up text of the row's length with the row's labels at their places."""

    row = ROWS[citation]
    text = ("words " * row["length"])[: row["length"] - 1] + "."
    for start, path in row["places"]:
        label = path[path.rindex("(") :]
        line = f"{label} The rule"
        text = f"{text[: start - 1]}\n" * (start > 0) + line + text[start + len(line) :]
    for start, *_ in [row["closing"]] if "closing" in row else []:
        text = f"{text[: start - 1]}\nThe words close{text[start + 15 :]}"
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
    closing = tuple(entry for citation in ROWS for entry in _closing(citation))
    assert completeness._US_CODE_CLOSING_SENTENCES == closing
    assert len(closing) == 4


def test_the_places_are_those_that_were_compared():
    assert hashlib.sha256(PLACES_FILE.encode()).hexdigest() == COMPARED


@pytest.mark.parametrize("paragraph", [c for c in ROWS if c.count("/") == 5])
def test_a_paragraph_and_its_subsection_have_the_same_places(paragraph):
    subsection, _, number = paragraph.rpartition("/")
    above = f"({number})"
    inside = [place for _start, place in ROWS[subsection]["places"]]
    below = [f"{above}{place}" for _start, place in ROWS[paragraph]["places"]]
    assert [place for place in inside if place.startswith(above)] == [above, *below]
    closing = [ROWS[row].get("closing", [])[1:] for row in (paragraph, subsection)]
    assert closing[1] == [f"{above}{place}" for place in closing[0]]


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
    for start, label, owner in [ROWS[citation].get("closing", (0, "", ""))]:
        before = [place for at, place in zip(starts, places, strict=True) if at < start]
        assert before[-1:] == [label] * (start > 0)
        assert label.startswith(owner) and owner in ("", *places)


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


@pytest.mark.parametrize("citation", [c for c in ROWS if "closing" in ROWS[c]])
def test_a_label_ends_where_the_closing_sentences_start(monkeypatch, citation):
    text = _filler(citation)
    start, label, owner = ROWS[citation]["closing"]
    _list(monkeypatch, _record(text, citation), closing=_closing(citation))
    assert _places(text, citation) == ROWS[citation]["places"]
    branches = {branch.path: branch for branch in _branches(text, citation)}
    for path, branch in branches.items():
        if branch.start < start < branch.end:
            assert path == _path(owner)
    assert branches[_path(label)].end == start
    assert branches[_path(owner)].text.endswith(text[start:].split("\n(")[0].strip())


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
        # A label that only the reading without the list has.
        ("in default.", "in default.\n(C) (LLC) This is a limited company."),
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


@pytest.mark.parametrize("change", [None, {"start": 9}, {"path": ("d",)}])
def test_a_record_keeps_each_label_at_its_place(monkeypatch, change):
    """A reading that leaves (B) out, moves it or renames it does not count."""

    earlier, read = (
        _branches(RULE, UNIT),
        completeness._us_code_outline_source_structure,
    )

    def reader(*args, **kwargs):
        found = read(*args, **kwargs)
        assert found[-1].path == ("b",)
        return (*found[:-1], *([replace(found[-1], **change)] if change else []))

    _list(monkeypatch, _record(RULE, UNIT))
    assert _branches(RULE, UNIT) != earlier
    monkeypatch.setattr(completeness, "_us_code_outline_source_structure", reader)
    assert _branches(RULE, UNIT) == earlier


# -- the findings -------------------------------------------------------------


def _findings(text: str, unit: str, cited: list[str], quote: str = "") -> list[str]:
    """What the check says of a file whose rules cite these places of a unit.

    With a quote, one more rule quotes it. Its citation is that of another unit.
    """

    module = unit.replace("us/statute", "us:statutes")
    section = {UNIT: "20 U.S.C. 9999(z)(1)", ABOVE: "20 U.S.C. 9999(z)"}[unit]
    sources = [f"{section}{place}" for place in cited]
    sources += ["20 U.S.C. 9998"] * bool(quote)
    source = {"corpus_citation_path": unit, "excerpt": quote}
    atom = {"path": "versions[0].formula", "kind": "formula", "source": source}
    rules = [
        {
            "name": f"rule_{number}",
            "kind": "derived",
            "dtype": "Judgment",
            "source": place,
            "versions": [{"effective_from": "2026-01-01", "formula": "is_student"}],
        }
        for number, place in enumerate(sources)
    ]
    if quote:
        rules[-1]["metadata"] = {"proof": {"atoms": [atom]}}
    case = {
        "name": "student",
        "period": "2026",
        "input": {f"{module}#input.is_student": True},
        "output": {f"{module}#{rule['name']}": "holds" for rule in rules},
    }
    file = {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": unit}},
        "rules": rules,
    }
    result = completeness.analyze_complete_source_unit(
        yaml.safe_dump(file, sort_keys=False),
        text,
        corpus_citation_path=unit,
        test_cases=[case],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [str(issue) for issue in result.issues]


def _missed(*args) -> list[str]:
    return [x for x in _findings(*args) if ":structure]" in x]


def test_a_file_that_cites_the_printed_places_misses_nothing(monkeypatch):
    _list(monkeypatch, _record(RULE, UNIT))
    assert _missed(RULE, UNIT, PLACES) == []


@pytest.mark.parametrize("left_out", ["(A)(ii)(I)", "(A)(ii)(II)"])
def test_a_finding_names_the_printed_place_of_a_subclause(monkeypatch, left_out):
    _list(monkeypatch, _record(RULE, UNIT))
    [finding] = _missed(RULE, UNIT, [place for place in PLACES if place != left_out])
    assert f"at provision {left_out} of {UNIT} is neither" in finding
    assert f"write `20 U.S.C. 9999(z)(1){left_out.lower()}`" in finding


# -- sentences that close a list ----------------------------------------------

ABOVE = "us/statute/20/9999/z"
GRANT = """\
(A) Limit No grant is made to a teacher.
(B) Grant A person gets a grant who—
(i) has a child at the school, or
(ii) has no child at the school, and—
(I) lives in the district, and
(II) works at the school.
If the school is closed, the grant is 25 dollars."""
WITHIN = "(A) (B) (B)(i) (B)(ii) (B)(ii)(I) (B)(ii)(II)".split()
CLOSED = {
    # The sentence belongs to the row itself, and to paragraph (1) of a longer row.
    "row": (GRANT, UNIT, "", WITHIN, f"{UNIT} [source unit]"),
    "paragraph": (
        f"(1) Grants {GRANT}\n(2) Loans A loan bears no interest.",
        ABOVE,
        "(1)",
        [*(f"(1){place}" for place in WITHIN), "(2)"],
        f"provision (1) of {ABOVE}",
    ),
}


def _close(patch, name: str) -> tuple[str, str, str, list[str], str]:
    text, unit, owner, places, _place = CLOSED[name]
    entry = (unit, _path(f"{owner}(B)(ii)(II)"), _path(owner))
    _list(patch, _record(text, unit), closing=(entry,))
    return CLOSED[name]


@pytest.mark.parametrize("name", CLOSED)
def test_a_condition_and_a_number_of_a_closing_sentence_stay_asked_for(
    monkeypatch, name
):
    text, unit, owner, places, place = _close(monkeypatch, name)
    findings = _findings(text, unit, [*places, owner])
    [number, pair] = findings
    assert "numeric value 25 has no named scalar" in number and place in number
    assert "paired positive/blocking" in pair
    assert f"{place} [change]: `If the school is closed" in pair
    assert not any("(II)" in finding for finding in findings)


@pytest.mark.parametrize("name", CLOSED)
def test_a_closing_sentence_does_not_count_for_the_last_label(monkeypatch, name):
    text, unit, owner, places, _place = _close(monkeypatch, name)
    last = f"{owner}(B)(ii)(II)"
    others = [place for place in places if place != last]
    quote = "If the school is closed, the grant is 25 dollars."
    [finding] = _missed(text, unit, [*others, owner], quote)
    assert f"at provision {last} of {unit} is neither" in finding
    assert _missed(text, unit, [*others, owner], "(II) works at the school.") == []


@pytest.mark.parametrize("name", CLOSED)
def test_the_provision_above_the_list_is_asked_for_once(monkeypatch, name):
    text, unit, _owner, places, place = _close(monkeypatch, name)
    [finding] = _missed(text, unit, places)
    assert f"at {place} is neither" in finding


@pytest.mark.parametrize(
    ("label", "owner"),
    [
        # No such label, no such provision, one beside the label, the label itself.
        ("(B)(ii)(III)", ""),
        ("(B)(ii)(II)", "(C)"),
        ("(B)(ii)(II)", "(A)"),
        ("(B)(ii)(II)", "(B)(ii)(II)"),
        # No sentence follows the line of this label.
        ("(B)(ii)(I)", ""),
        ("(B)(ii)", ""),
    ],
)
def test_a_record_with_a_wrong_entry_does_not_apply(monkeypatch, label, owner):
    text, unit, *_ = CLOSED["row"]
    _list(monkeypatch)
    before = _branches(text, unit)
    record = _record(text, unit)
    _list(monkeypatch, record, closing=((unit, _path(label), _path(owner)),))
    assert _branches(text, unit) == before
    # An entry for another text changes nothing.
    _list(monkeypatch, record, closing=((ABOVE, _path(label), _path(owner)),))
    listed = _branches(text, unit)
    _list(monkeypatch, record)
    assert _branches(text, unit) == listed != before
