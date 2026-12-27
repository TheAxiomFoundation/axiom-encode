"""The texts of 26 U.S.C. 24 and 32 that are read with the U.S. Code's own levels.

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
# The one text of the older list, _US_CODE_OUTLINE_RECORDS.
XX = "us/statute/42/1396a/xx"
XX_BODY = (FIXTURES / "usc_42_1396a_xx_body.txt").read_bytes().decode("utf-8")
SPELLINGS = {
    "CR": lambda text: text.replace("\n", "\r"),
    "CRLF": lambda text: text.replace("\n", "\r\n"),
    "blanks before": lambda text: f"  {text}",
    "blanks before, CR": lambda text: "  " + text.replace("\n", "\r"),
    "line end behind": lambda text: f"{text}\n",
}


def _branches(text: str, citation: str) -> tuple:
    return completeness.recognize_source_structure(text, corpus_citation_path=citation)


def _places(text: str, citation: str) -> list[list]:
    """``[start, printed path]`` for each label that the check reads in a text."""

    return [
        [branch.start, "".join(f"({label})" for label in branch.display_path)]
        for branch in _branches(text, citation)
        if branch.kind in ("paragraph", "letter")
    ]


def _record(text: str, citation: str, *closing: str) -> tuple:
    """An entry of the list. ``closing`` is a label and the provision above its list."""

    digest = hashlib.sha256(text.encode()).hexdigest()
    entry = tuple(_path(place) for place in closing) or None
    return citation, digest, len(text), entry


def _list(patch, *records: tuple) -> None:
    patch.setattr(completeness, "_US_CODE_EXACT_RECORDS", records)


def _path(place: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", place.lower()))


def _row(citation: str) -> tuple:
    """The entry for the made-up text of a row."""

    return _record(_filler(citation), citation, *ROWS[citation].get("closing", [])[1:])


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
    expected = []
    for citation, row in ROWS.items():
        closing = tuple(_path(place) for place in row.get("closing", [])[1:]) or None
        expected.append((citation, row["sha256"], row["length"], closing))
    assert completeness._US_CODE_EXACT_RECORDS == tuple(expected)
    assert len(ROWS) == 12
    assert len([row for row in ROWS.values() if "closing" in row]) == 4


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
    _list(monkeypatch, _row(citation))
    assert _places(text, citation) == places
    # No label that is read without the list gets lost.
    starts = {start for start, _path in places}
    assert {branch.start for branch in before if branch.path} <= starts


@pytest.mark.parametrize("citation", [c for c in ROWS if "closing" in ROWS[c]])
def test_a_label_ends_where_the_closing_sentences_start(monkeypatch, citation):
    text = _filler(citation)
    start, label, owner = ROWS[citation]["closing"]
    _list(monkeypatch, _row(citation))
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
        (text.replace("\n", "\n  "), citation),
        *((spell(text), citation) for spell in SPELLINGS.values()),
    ]
    _list(monkeypatch)
    before = [_branches(*other) for other in others]

    def reader(*_args, **_kwargs):
        raise AssertionError("only a listed text gets this reader")

    _list(monkeypatch, _row(citation))
    monkeypatch.setattr(completeness, "_us_code_outline_readings", reader)
    assert [_branches(*other) for other in others] == before
    with pytest.raises(AssertionError, match="only a listed text"):
        _branches(text, citation)


@pytest.mark.parametrize("spelling", SPELLINGS)
def test_the_text_of_the_older_list_reads_as_before(monkeypatch, spelling):
    """All 111 provisions in every spelling, with or without the list of this file."""

    text = SPELLINGS[spelling](XX_BODY)
    listed = _branches(text, XX)
    paths = [branch.path for branch in listed]
    assert paths == [branch.path for branch in _branches(XX_BODY, XX)]
    assert len(set(paths)) == len(paths) == 111
    _list(monkeypatch)
    assert _branches(text, XX) == listed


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


# -- a sentence that closes a list --------------------------------------------

ABOVE = "us/statute/20/9999/z"
GRANT = """\
(A) Limit No grant is made to a teacher.
(B) Grant A person gets a grant who—
(i) has a child at the school, or
(ii) has no child at the school, and—
(I) lives in the district, and
(II) works at the school.
"""
CLOSING = "If the school is closed, the grant under section 26(a) ends."
WITHIN = "(A) (B) (B)(i) (B)(ii) (B)(ii)(I) (B)(ii)(II)".split()
CLOSED = {
    # The sentence belongs to the row itself, and to paragraph (1) of a longer row.
    "row": (
        f"The grants are—\n{GRANT}{CLOSING}",
        UNIT,
        "",
        WITHIN,
        f"{UNIT} [source unit]",
    ),
    "paragraph": (
        f"(1) Grants {GRANT}{CLOSING}\n(2) Loans A loan bears no interest.",
        ABOVE,
        "(1)",
        [*(f"(1){place}" for place in WITHIN), "(2)"],
        f"provision (1) of {ABOVE}",
    ),
}


def _close(patch, name: str) -> tuple[str, str, str, list[str], str]:
    text, unit, owner, _places, _place = CLOSED[name]
    _list(patch, _record(text, unit, f"{owner}(B)(ii)(II)", owner))
    return CLOSED[name]


@pytest.mark.parametrize("name", CLOSED)
def test_a_condition_of_a_closing_sentence_stays_asked_for(monkeypatch, name):
    text, unit, owner, places, place = _close(monkeypatch, name)
    [pair] = _findings(text, unit, [*places, owner])
    assert "paired positive/blocking" in pair and "(II)" not in pair
    assert f"{place} [change]: `If the school is closed" in pair


@pytest.mark.parametrize("name", CLOSED)
def test_a_closing_sentence_does_not_count_for_the_last_label(monkeypatch, name):
    text, unit, owner, places, _place = _close(monkeypatch, name)
    last = f"{owner}(B)(ii)(II)"
    others = [place for place in places if place != last]
    [finding] = _missed(text, unit, [*others, owner], CLOSING)
    assert f"at provision {last} of {unit} is neither" in finding
    assert _missed(text, unit, [*others, owner], "(II) works at the school.") == []


@pytest.mark.parametrize("name", CLOSED)
def test_the_provision_above_the_list_is_asked_for_once(monkeypatch, name):
    text, unit, _owner, places, place = _close(monkeypatch, name)
    [finding] = _missed(text, unit, places)
    assert f"at {place} is neither" in finding


def _refused(monkeypatch, text: str, unit: str, label: str, owner: str) -> bool:
    """Whether an entry leaves the whole text as it is read without the list."""

    _list(monkeypatch)
    before = _branches(text, unit)
    _list(monkeypatch, _record(text, unit))
    assert _branches(text, unit) != before
    _list(monkeypatch, _record(text, unit, label, owner))
    return _branches(text, unit) == before


def test_only_a_whole_reading_gets_a_closing_sentence():
    text, _unit, owner, *_ = CLOSED["paragraph"]
    branches = completeness._us_code_outline_source_structure(
        text, sentence_markers=False
    )

    def cut(found) -> tuple:
        places = _path(f"{owner}(B)(ii)(II)"), _path(owner)
        return completeness._with_closing_sentence(tuple(found), text, *places)

    assert len(cut(branches)) == len(branches)
    # The provision above the list is missing, or a label stands in the sentence.
    assert cut(branch for branch in branches if branch.path != _path(owner)) == ()
    inside = replace(branches[-1], start=text.index("the grant under"))
    assert cut([*branches, inside]) == ()


REFUSED = {
    "a number": "Income must be less than 500 dollars.",
    "a number beside a section's": "Under section 26 the grant is $1.",
    "a fraction": "The grant is ½ of the wages.",
    "a number in words": "The grant is paid for twelve months.",
    "a second line behind": f"{CLOSING}\nThe board decides.",
    "a second line before": f"The board decides.\n\n{CLOSING}",
    "a bracket first": "(LLC) This is a limited company.",
}


@pytest.mark.parametrize("name", CLOSED)
@pytest.mark.parametrize("sentence", REFUSED)
def test_a_record_with_another_closing_sentence_does_not_count(
    monkeypatch, name, sentence
):
    text, unit, owner, *_ = CLOSED[name]
    label = f"{owner}(B)(ii)(II)"
    assert not _refused(monkeypatch, text, unit, label, owner)
    changed = text.replace(CLOSING, REFUSED[sentence])
    assert _refused(monkeypatch, changed, unit, label, owner)


@pytest.mark.parametrize(
    ("name", "old", "new"),
    [
        # The provision above the list has no words of its own.
        ("row", "The grants are—\n", ""),
        ("paragraph", "(1) Grants ", "(1)\n"),
        # No line behind the label's own.
        *((name, f"\n{CLOSING}", "") for name in CLOSED),
        *((name, f"\n{CLOSING}", f" {CLOSING}") for name in CLOSED),
    ],
)
def test_a_record_of_another_list_does_not_count(monkeypatch, name, old, new):
    text, unit, owner, *_ = CLOSED[name]
    assert text.count(old) == 1
    changed = text.replace(old, new)
    assert _refused(monkeypatch, changed, unit, f"{owner}(B)(ii)(II)", owner)


@pytest.mark.parametrize(
    ("label", "owner"),
    [
        # No such label, no such provision, one beside the label, the label itself.
        ("(B)(ii)(III)", ""),
        ("(B)(ii)(II)", "(C)"),
        ("(B)(ii)(II)", "(A)"),
        ("(B)(ii)(II)", "(B)(ii)(II)"),
        # Another label of the list, whose line isn't the last one.
        ("(B)(ii)(I)", ""),
        ("(B)(ii)", ""),
        ("(A)", ""),
    ],
)
def test_a_record_with_a_wrong_place_does_not_count(monkeypatch, label, owner):
    text, unit, *_ = CLOSED["row"]
    assert _refused(monkeypatch, text, unit, label, owner)
    # Also where other words stand between two labels.
    text = text.replace("(I) lives", "see below:\n(I) lives")
    assert _refused(monkeypatch, text, unit, label, owner)
