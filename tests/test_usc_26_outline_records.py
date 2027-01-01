"""The texts of 26 U.S.C. 24, 32 and 642 read with the U.S. Code's own levels.

``usc_26_24_32_outline_places.jsonl`` names each listed text by its citation path, digest
and length, with the place of every label in it: where the label stands, and its printed
path below the row's own citation. ``closing`` names the passage without a label that
follows a list: where it starts, the label before it, and the provision that the Code
prints it at (``""`` is the row itself). The texts themselves are not in this
repository. They are those of the Office of the Law Revision Counsel, in axiom-corpus
versions ``2026-12-26-usc-119-162-sections-24-32-152-title-26`` for sections 24 and 32
and ``2026-12-26-usc-119-162-sections-151-642-title-26`` for section 642.
The places were compared with the separately stored paragraphs of the same provisions.

Somebody other than the author compares the places of a row with the printed Code before
the row joins the list, and answers these questions for each label:

1. Does it stand below the label that the Code prints above it, and at that level?
2. Is a label of the printed text missing, or does the list name one that the Code only
   refers to?
3. Does a passage without a label follow a list, and at which level is it printed?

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
COMPARED = "d435d414e711bbd8dd3e4998ae81a5b111462d4f795f5cb29107ca41eebdf254"
ROWS = {row["citation_path"]: row for row in map(json.loads, PLACES_FILE.splitlines())}
# The one text of the older list, _US_CODE_OUTLINE_RECORDS.
XX = "us/statute/42/1396a/xx"
# The stored texts of these rows have two line ends before the closing passage.
TWO_LINE_ENDS = ("us/statute/26/24/d/1", "us/statute/26/32/i/2")
XX_BODY = (FIXTURES / "usc_42_1396a_xx_body.txt").read_bytes().decode("utf-8")
SPELLINGS = {
    "CR": lambda text: text.replace("\n", "\r"),
    "CRLF": lambda text: text.replace("\n", "\r\n"),
    "blanks before": lambda text: f"  {text}",
    "blanks before, CR": lambda text: "  " + text.replace("\n", "\r"),
    "line end behind": lambda text: f"{text}\n",
    "blank behind": lambda text: f"{text} ",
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


def _record(text: str, citation: str, start: int = 0, owner: str = "") -> tuple:
    """An entry of the list, with the start and the owner of a closing passage."""

    digest = hashlib.sha256(text.encode()).hexdigest()
    return citation, digest, len(text), (start, _path(owner)) if start else None


def _list(patch, *records: tuple) -> None:
    patch.setattr(completeness, "_US_CODE_EXACT_RECORDS", records)


def _path(place: str) -> tuple[str, ...]:
    return tuple(re.findall(r"\w+", place.lower()))


def _row(citation: str) -> tuple:
    """The entry for the made-up text of a row."""

    start, _label, owner = ROWS[citation].get("closing", (0, "", ""))
    return _record(_filler(citation), citation, start, owner)


def _filler(citation: str) -> str:
    """A made-up text of the row's length with the row's labels at their places."""

    row = ROWS[citation]
    text = ("words " * row["length"])[: row["length"] - 1] + "."
    lines = [(at, path[path.rindex("(") :] + " The rule") for at, path in row["places"]]
    lines += [(row["closing"][0], "The words close")] if "closing" in row else []
    for at, line in lines:
        ends = "\n" * (1 + (line.startswith("The") and citation in TWO_LINE_ENDS))
        before = text[: at - len(ends)] + ends if at else ""
        text = before + line + text[at + len(line) :]
    return text


# -- the listed rows ----------------------------------------------------------


def test_every_record_has_its_places_in_the_tests():
    expected = []
    for citation, row in ROWS.items():
        start, _label, owner = row.get("closing", (0, "", ""))
        closing = (start, _path(owner)) if start else None
        expected.append((citation, row["sha256"], row["length"], closing))
    assert completeness._US_CODE_EXACT_RECORDS == tuple(expected)
    assert len(ROWS) == 14
    assert len([row for row in ROWS.values() if "closing" in row]) == 6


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
def test_a_label_ends_where_the_closing_passage_starts(monkeypatch, citation):
    text = _filler(citation)
    start, label, owner = ROWS[citation]["closing"]
    ends = 1 + (citation in TWO_LINE_ENDS)
    assert re.fullmatch(rf"[^\n]\n{{{ends}}}The", text[start - ends - 1 : start + 3])
    _list(monkeypatch, _row(citation))
    branches = {branch.path: branch for branch in _branches(text, citation)}
    held = {path for path, b in branches.items() if b.start < start < b.end}
    assert held == {_path(owner)[:n] for n in range(1, len(_path(owner)) + 1)}
    # Without its entry the passage stands in labels below its provision. They end where
    # it starts, and every other label, the provision too, ends where it did.
    _list(monkeypatch, (*_row(citation)[:3], None))
    for branch in _branches(text, citation):
        end = branches[branch.path].end
        assert end == (start if start < branch.end != end else branch.end)
    assert branches[_path(label)].end == start
    assert branches[_path(owner)].text.endswith(text[start:].split("\n(")[0].strip())


# -- all or nothing -----------------------------------------------------------


@pytest.mark.parametrize(
    ("citation", "change"),
    [
        ("us/statute/26/24/k/3", {1: "0" * 64}),
        ("us/statute/26/24/k/3", {2: 1612}),
        ("us/statute/26/24/k/3", {2: 1614}),
        # A passage at a provision that isn't above the last label or doesn't exist, in
        # another label, or behind the text.
        ("us/statute/26/32/i", {3: (1240, ("2", "e", "ii"))}),
        ("us/statute/26/32/i", {3: (1240, ("1",))}),
        ("us/statute/26/32/i", {3: (1240, ("3",))}),
        ("us/statute/26/32/i", {3: (900, ("2",))}),
        ("us/statute/26/32/i", {3: (1349, ("2",))}),
        ("us/statute/26/32/i/2", {3: (900, ())}),
        ("us/statute/26/32/i/2", {3: (1145, ())}),
    ],
)
def test_a_record_with_a_wrong_part_does_not_count(monkeypatch, citation, change):
    text, record = _filler(citation), _row(citation)
    _list(monkeypatch)
    before = _branches(text, citation)
    _list(monkeypatch, record)
    assert _branches(text, citation) != before
    _list(monkeypatch, tuple(change.get(n, part) for n, part in enumerate(record)))
    assert _branches(text, citation) == before


def test_a_record_with_another_outline_does_not_count(monkeypatch):
    """Also its closing passage stays where it is read without the list."""

    citation = "us/statute/26/32/i/2"
    start, _label, owner = ROWS[citation]["closing"]
    text = _filler(citation)
    for old, new in (("(II) The", "(III) Te"), ("(E) The", "(D) The")):
        assert text.count(old) == 1
        changed = text.replace(old, new)
        _list(monkeypatch)
        before = _branches(changed, citation)
        _list(monkeypatch, _record(changed, citation, start, owner))
        assert _branches(changed, citation) == before


# -- every other text ---------------------------------------------------------


@pytest.mark.parametrize("citation", ROWS)
def test_another_text_or_path_reads_as_without_the_list(monkeypatch, citation):
    text = _filler(citation)
    others = [
        (text.replace("words", "Words", 1), citation),
        (text[:-1], citation),
        (text, citation.replace("/26/", "/25/")),
        (text, f"{citation}/A"),
        (type("Text", (str,), {})(text), citation),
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


@pytest.mark.parametrize(
    "spelling", ["blanks before", "line end behind", "blank behind"]
)
def test_the_whole_check_reads_only_the_stored_text(monkeypatch, spelling):
    """The check strips the text before it reads the outline."""

    text = SPELLINGS[spelling](RULE)
    before, places = _missed(text, UNIT, PLACES), ["(A)(ii)(I)", "(A)(ii)(II)"]
    assert before == _missed(RULE, UNIT, PLACES) != []
    _list(monkeypatch, _record(RULE, UNIT))
    assert _missed(RULE, UNIT, PLACES) == []
    assert _missed(text, UNIT, PLACES) == before
    # The scope ends with the check.
    assert [path for _at, path in _places(RULE, UNIT)] == PLACES
    # What the check reads without a list is the same in both texts.
    _list(monkeypatch)
    left = [place for place in PLACES if place not in places]
    assert _missed(text, UNIT, left) == _missed(RULE, UNIT, left)


def test_a_text_of_another_class_reads_as_without_the_list(monkeypatch):
    """Also one that says it equals every other text."""

    equal = {"__eq__": lambda *_: True, "__hash__": str.__hash__}
    before = _missed(RULE, UNIT, PLACES)
    _list(monkeypatch, _record(RULE, UNIT))
    assert _missed(RULE, UNIT, PLACES) == [] != before
    for text, methods in ((RULE, {}), (f"{RULE}\n", equal)):
        other = type("Text", (str,), methods)(text)
        assert _missed(other, UNIT, PLACES) == before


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
    # The reader of the older list goes no further there.
    assert completeness._us_code_outline_readings(RULE) == ((), ())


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

    earlier, read = _branches(RULE, UNIT), completeness._recognize_source_structure

    def reader(*args, qualified_markers=None, **kwargs):
        found = read(*args, qualified_markers=qualified_markers, **kwargs)
        if qualified_markers is None:
            return found
        assert found[-1].path == ("b",)
        return (*found[:-1], *([replace(found[-1], **change)] if change else []))

    _list(monkeypatch, _record(RULE, UNIT))
    assert _branches(RULE, UNIT) != earlier
    monkeypatch.setattr(completeness, "_recognize_source_structure", reader)
    assert _branches(RULE, UNIT) == earlier


def test_each_label_has_a_path_of_its_own(monkeypatch):
    earlier, read = _branches(RULE, UNIT), completeness._recognize_source_structure

    def reader(*args, qualified_markers=None, **kwargs):
        found = read(*args, qualified_markers=qualified_markers, **kwargs)
        return found if qualified_markers is None else (*found, found[-1])

    _list(monkeypatch, _record(RULE, UNIT))
    monkeypatch.setattr(completeness, "_recognize_source_structure", reader)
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


def test_a_file_that_cites_the_printed_places_misses_no_provision(monkeypatch):
    _list(monkeypatch, _record(RULE, UNIT))
    assert _missed(RULE, UNIT, PLACES) == []


@pytest.mark.parametrize("left_out", ["(A)(ii)(I)", "(A)(ii)(II)"])
def test_a_finding_names_the_printed_place_of_a_subclause(monkeypatch, left_out):
    _list(monkeypatch, _record(RULE, UNIT))
    [finding] = _missed(RULE, UNIT, [place for place in PLACES if place != left_out])
    assert f"at provision {left_out} of {UNIT} is neither" in finding
    assert f"write `20 U.S.C. 9999(z)(1){left_out.lower()}`" in finding


# -- a passage that closes a list ---------------------------------------------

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
    # The passage belongs to the row itself, and to paragraph (1) of a longer row.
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
    _list(patch, _record(text, unit, text.index(CLOSING), owner))
    return CLOSED[name]


@pytest.mark.parametrize("name", CLOSED)
def test_a_condition_of_a_closing_passage_stays_asked_for(monkeypatch, name):
    text, unit, owner, places, place = _close(monkeypatch, name)
    [pair] = _findings(text, unit, [*places, owner])
    assert "paired positive/blocking" in pair and "(II)" not in pair
    assert f"{place} [change]: `If the school is closed" in pair


@pytest.mark.parametrize("name", CLOSED)
def test_a_closing_passage_does_not_count_for_the_last_label(monkeypatch, name):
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


CHAIN = """\
(A) Grants The school makes grants.
(B) Term Each grant lasts a year.
(C) Costs A grant covers—
(i) books for—
(I) reading, and
(II) writing,
(ii) supplies for—
(I) art, and
(II) music,
(iii) travel to—
(I) classes, and
(II) concerts, and
(iv) meals.
(D) Limit Each student gets one grant."""


def test_four_clauses_stand_together_after_successive_lists(monkeypatch):
    paths = (
        "(A) (B) (C) (C)(i) (C)(i)(I) (C)(i)(II) (C)(ii) (C)(ii)(I) (C)(ii)(II) "
        "(C)(iii) (C)(iii)(I) (C)(iii)(II) (C)(iv) (D)"
    ).split()
    labels = re.finditer(r"(?m)^\(", CHAIN)
    expected = [[m.start(), path] for m, path in zip(labels, paths, strict=True)]
    _list(monkeypatch)
    assert [] != _places(CHAIN, UNIT) != expected
    _list(monkeypatch, _record(CHAIN, UNIT))
    assert _places(CHAIN, UNIT) == expected


@pytest.mark.parametrize(
    "text",
    [
        CHAIN.replace("(iii)", "(ii)"),
        CHAIN.replace("(iv)", "(v)").replace("(iii)", "(iv)"),
        CHAIN.replace("(iv)", "(v)"),
        CHAIN.replace("\n(I) art, and\n(II) music,", ""),
    ],
    ids=["repeated-ii", "missing-iii", "missing-iv", "no-subclauses-under-ii"],
)
def test_a_break_between_clauses_keeps_the_earlier_reading(monkeypatch, text):
    _list(monkeypatch)
    earlier = _branches(text, UNIT)
    _list(monkeypatch, _record(text, UNIT))
    assert _branches(text, UNIT) == earlier
