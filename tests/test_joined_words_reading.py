"""Exact SNAP clauses and synthetic controls for joined words."""

import json
import re
from pathlib import Path

import pytest

from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.coverage_index import format_coverage_index
from tests.test_reviewed_numbers import demands

SOURCES = [
    json.loads(line)
    for line in (Path(__file__).parent / "fixtures/joined_words/texts.jsonl")
    .read_text()
    .splitlines()
]
CITE = "us/statute/99/777/a"
PAIR = "heating/cooling"
FIRST = "The heating/cooling allowance is $900."
SECOND = "The heating/cooling allowance is available."


def entry(text, **changes):
    return (
        dict(
            citation_path=CITE,
            source_text_sha256=rr.text_sha256(text),
            physical_start=0,
            text=text,
            reading="joined_words",
            pairs=[PAIR],
            reason="Synthetic",
            not_examined=["Meaning"],
            reviewer_must_verify=["Meaning"],
            author="A",
            reviewer="B",
            reviewed_at="2026-01-01",
            review_evidence="docs/reviewed-readings.md",
        )
        | changes
    )


def install(monkeypatch, *rows):
    parsed = rr.parse("\n".join(map(json.dumps, rows)))
    monkeypatch.setattr(rr, "load", lambda: parsed)


def formulas(text, cite=CITE, positions=None):
    with sc._us_manual_prose_scope(cite, unit_source_text=text):
        branches = sc.recognize_source_structure(text, corpus_citation_path=cite)
        return sc._source_formula_branches(
            text,
            corpus_citation_path=cite,
            branches=branches,
            active_branches=branches,
            deferred_paths=set(),
            **({"joined_positions": positions} if positions is not None else {}),
        )


def test_exact_registry():
    expected = []
    for source in SOURCES:
        text = source["text"]
        assert rr.text_sha256(text) == source["sha256"]
        for a, b, pairs in source["clauses"]:
            expected.append(
                (source["citation_path"], source["sha256"], a, text[a:b], pairs)
            )
    rows = [r for r in rr.load() if r["reading"] == "joined_words"]
    assert len(rows) == len(expected) == 16
    assert sorted(
        (
            r["citation_path"],
            r["source_text_sha256"],
            r["physical_start"],
            r["text"],
            r["pairs"],
        )
        for r in rows
    ) == sorted(expected)


@pytest.mark.parametrize("source,count", zip(SOURCES, [7, 5, 1, 1, 1, 1], strict=True))
def test_real_places(monkeypatch, source, count):
    text, cite = source["text"], source["citation_path"]
    assert formulas(text, cite) == ()
    assert formulas(" \n" + text + "  ", cite) == ()
    if source is SOURCES[0]:
        assert "formula_coordinates=0;" in format_coverage_index(text, cite)
    monkeypatch.setattr(rr, "load", lambda: ())
    found = formulas(text, cite)
    assert len(found) == count
    assert [(f.start, f.end, f.text) for f in found] == [
        (a, b, text[a:b]) for a, b, _ in source["clauses"]
    ]
    if source is SOURCES[0]:
        assert "formula_coordinates=7;" in format_coverage_index(text, cite)


def analyze(text, amount=900):
    rules = []
    cases = []
    if amount is not None:
        rules = [
            dict(
                name="award",
                kind="derived",
                dtype="Money",
                entity="Person",
                period="Year",
                source="99 USC 777(a)",
                versions=[dict(effective_from="2020-01-01", formula=str(amount))],
                metadata=dict(
                    proof=dict(
                        atoms=[
                            dict(
                                path="versions[0].formula",
                                kind="formula",
                                source=dict(corpus_citation_path=CITE, excerpt=text),
                            )
                        ]
                    )
                ),
            )
        ]
        cases = [dict(period="2021", input={}, output=dict(award=amount))]
    return sc.analyze_complete_source_unit(
        json.dumps({"format": "rulespec/v1", "rules": rules}),
        text,
        corpus_citation_path=CITE,
        test_cases=cases,
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues


def test_unit(monkeypatch):
    assert any(
        i.check == sc.CHECK_TESTS_FORMULA_BRANCH_UNWITNESSED.id for i in analyze(FIRST)
    )
    install(monkeypatch, entry(FIRST))
    assert analyze(FIRST) == ()
    assert any(
        i.check == sc.CHECK_NUMERIC_RECALL_VALUE_UNNAMED.id for i in analyze(FIRST, 800)
    )
    assert not any(
        i.check == sc.CHECK_FORMULA_UNIT_WITHOUT_OUTPUT.id for i in analyze(FIRST, None)
    )


def test_binding(monkeypatch):
    text = FIRST + " " + SECOND
    first = entry(text) | dict(text=FIRST)
    second = entry(text, physical_start=len(FIRST) + 1) | dict(text=SECOND)
    original = formulas(text)
    assert len(original) == 2
    install(monkeypatch, first, second)
    assert formulas(text) == ()
    assert formulas(text, CITE + "b") == original
    assert len(formulas(text.replace(". ", ".  "))) == 2
    install(monkeypatch, first)
    assert formulas(text) == original[1:]
    install(monkeypatch, second)
    assert formulas(text) == original[:1]
    for row in [
        first | dict(physical_start=1),
        first | dict(text="The heating/cooling"),
        entry(text, pairs=[PAIR, PAIR]),
        first | dict(text=FIRST.upper(), pairs=[PAIR.upper()]),
    ]:
        install(monkeypatch, row)
        assert formulas(text) == original


def test_other_computation(monkeypatch):
    text = "The allowance is the heating/cooling costs / household size."
    before = formulas(text)
    assert len(before) == 1
    install(monkeypatch, entry(text))
    positions = set()
    assert formulas(text, positions=positions) == before
    assert positions == set()


def test_noncomputing_clause(monkeypatch):
    install(monkeypatch, entry(SECOND))
    monkeypatch.setattr(
        sc, "source_states_explicit_computation", lambda *a, **kw: False
    )
    positions = set()
    assert not formulas(SECOND, positions=positions)
    assert not positions


def test_bare_punctuation(monkeypatch):
    text = f"a\n{SECOND}\nb\nThe other allowance is available."
    assert sc.bare_outline(text)
    assert len(formulas(text)) == 1
    install(monkeypatch, entry(text, physical_start=2) | dict(text=SECOND))
    assert formulas(text) == ()


def test_mask_only_pairs(monkeypatch):
    text = "The heating/cooling allowance covers heating and/or cooling."
    install(monkeypatch, entry(text))
    positions = set()
    assert formulas(text, positions=positions) == ()
    assert positions == {text.index("/")}
    assert sc._mask_joined(text, positions) == text.replace("/", sc._TYPOGRAPHY_MASK, 1)


def test_broken_list(monkeypatch):
    monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(entry(FIRST)) + "\n{"))
    assert len(formulas(FIRST)) == 1


def test_separate_from_case_readings(monkeypatch):
    install(monkeypatch, entry(FIRST))
    assert rr.lookup(CITE, FIRST) == ()
    rows = rr.matching(CITE, FIRST, joined=True)
    assert not rr.numeric(rows)
    assert len(rows) == 1
    branch = sc.SourceStructureBranch((), "clause", "", FIRST, 0, len(FIRST))
    assert rr.needs_pair(branch, FIRST, rows)
    assert not rr.inventory_positions(CITE, FIRST)
    proven = entry(FIRST) | dict(reading="names_a_class")
    monkeypatch.setattr(rr.proven_readings, "rows", lambda *_: [proven])
    assert rr.lookup(CITE, FIRST) == (proven,)


@pytest.mark.parametrize(
    "text",
    [
        "The first $50 per month of heating/cooling costs shall be disregarded.",
        "The first [$50] $60 of heating/cooling costs is disregarded.",
        "The heating/cooling allowance is $20 for each member.",
        "The heating/cooling allowance is $900, less the rent.",
        "The heating/cooling allowance is $900 to $950.",
        "The heating/cooling allowance is 3 percent.",
        "The first $50 per month of current child/spousal support shall be disregarded.",
        "The limit is income/household size.",
        "The heating/cooling allowance is $20 per person/month.",
        "his/her heating/cooling costs are available.",
        "The heating/cooling/water allowance is available.",
        "The amount in column A/B for heating/cooling is $30.",
        "Pay 0.5 of the heating/cooling costs.",
        "Heating/Cooling SUA Phone SUA 945 66 77",
        "The amount is 1/2 of the heating/cooling costs.",
        "Pay 50/50 the heating/cooling costs.",
        "The heating/cooling allowance is a percent of the rent.",
        "The heating/cooling allowance is a per cent of the rent.",
        "The heating/cooling allowance is % of the rent.",
        "The heating/cooling allowance is $945. The telephone allowance is $66.",
        "Heating/cooling costs of $900.",
        "The heating/cooling allowance is $900.more",
        "The heating/cooling allowance is [$900].",
        "heating/cooling/and/or",
        "heating/cooling//water",
        "The heating/cooling allowance is $900; $",
        "The heating/cooling allowance is $900",
    ],
)
def test_refused(text):
    pairs = re.findall("[a-zA-Z]+/[a-zA-Z]+", text)
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(text, pairs=pairs)))


@pytest.mark.parametrize(
    "change",
    [
        dict(pairs=[]),
        dict(pairs=["Elderly/Disabled", PAIR]),
        dict(pairs=[PAIR, "emergency/proposed"]),
        dict(pairs=[PAIR]),
        dict(operand_words=[["blue", "gain"]]),
        dict(citation_path="a[b]"),
        dict(review_evidence="[x]"),
    ],
)
def test_fields(change):
    with pytest.raises(ValueError):
        rr.parse(
            json.dumps(
                entry(
                    "heating/cooling Elderly/Disabled", pairs=[PAIR, "Elderly/Disabled"]
                )
                | change
            )
        )


@pytest.mark.parametrize("text", ["", " ", None, "and/or"])
def test_no_pair(text):
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(FIRST, pairs=[]) | dict(text=text)))


def test_other_literal():
    row = entry("gain [25]", reading="names_a_class", operand_words=[["blue", "gain"]])
    del row["pairs"]
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row))


def test_only_review_can_catch_worded_computations_and_continuations():
    for text in [
        "The first fifty dollars of heating/cooling costs shall be disregarded.",
        "The heating/cooling allowance is shared equally by the households.",
        "The heating/cooling allowance for each member is $20.",
        "The heating/cooling allowance is $900; for each further member, it is $20.",
    ]:
        assert rr.parse(
            json.dumps(
                entry(text)
                | dict(text=text.split("; ")[0] + (";" if ";" in text else ""))
            )
        )


def test_line_break_and_positions():
    text = "heating/\ncooling and/or Elderly/Disabled"
    assert rr.parse(json.dumps(entry(text, pairs=[PAIR, "Elderly/Disabled"])))
    assert list(rr.joined_slashes(text)) == [
        (7, PAIR),
        (text.rindex("/"), "Elderly/Disabled"),
    ]


TABLE = (
    "Allowances October 1, 2026\n\n"
    "Kind City Old City New Nassau/ Suffolk Old Nassau/Suffolk New\n"
    "Heat & Air Conditioning $1,062 $1,100 $988 $1023\n"
    "Phone $32 $33 $32 $33\n\n"
    "These changes may affect the amount that you get."
)
COUNTIES = ["Nassau/Suffolk"] * 2


def test_a_table_loses_only_the_slashes_of_its_head(monkeypatch):
    before = formulas(TABLE)
    assert [(found.start, found.end) for found in before] == [(0, len(TABLE))]
    asked = demands(TABLE)
    assert {1062, 1100, 988, 1023, 32, 33} <= set(asked[1])

    install(monkeypatch, entry(TABLE, pairs=COUNTIES))

    positions = set()
    assert formulas(TABLE, positions=positions) == ()
    assert positions == {i for i, sign in enumerate(TABLE) if sign == "/"}
    assert demands(TABLE) == asked


@pytest.mark.parametrize(
    "old,new",
    [
        ("Phone $32 $33 $32 $33", "Phone $32"),
        ("Phone $32 $33 $32 $33", "Phone $32 $33 $32 $33 a month"),
        ("Phone $32 $33 $32 $33", "Phone 32 33 32 33"),
        ("Phone $32 $33 $32 $33", "Phone $32 - $33"),
        ("Phone $32 $33 $32 $33", "3 people $32 $33 $32 $33"),
        ("Phone $32 $33 $32 $33", "Second person $32 $33 $32 $33"),
        ("Phone $32 $33 $32 $33", "Phone reduction $32 $33 $32 $33"),
        ("Phone $32 $33 $32 $33", "Other Phone $32 $33 $32 $33"),
        ("Phone $32 $33 $32 $33", "phone $32 $33 $32 $33"),
        ("Conditioning $1,062", "Conditioning plus $1,062"),
        ("\n\nThese", "\nAward = $217 + $91\n\nThese"),
        ("\n\nThese", "\n$308 plus $225 for each additional person\n\nThese"),
        ("\n\nThese", "\nAdd $225 for each additional person\n\nThese"),
        ("Phone $32 $33 $32 $33", "Phone - $32 $33 $32 $33"),
        ("Phone $32 $33 $32 $33", "Each member $32 $33 $32 $33"),
        ("Phone $32 $33 $32 $33", "Additional member $32 $33 $32 $33"),
        ("Phone $32 $33 $32 $33", "Phone $32 $33 $32 $33\n\nOther\nPhone $5 $6"),
        ("Phone $32 $33 $32 $33", "Phone $32.99 $33 $32 $33"),
        ("Phone $32 $33 $32 $33", "Phone $32 $33 $32 $33.50"),
        ("Kind City Old", "Kind City 2 Old"),
        ("New\nHeat", "New\n\nHeat"),
        ("October 1, 2026", "October 2026"),
        ("October 1, 2026", "February 30, 2026"),
        ("October 1, 2026", "Nassau/Suffolk"),
        ("These changes", "Nassau/Suffolk households: these changes"),
        ("These changes", "Pay (2) times the listed amount. These changes"),
        ("These changes", "Title 18 has more. These changes"),
        ("These changes", "It is for FFY 2026. These changes"),
        ("These changes", "Pay ½ of the listed amount. These changes"),
        ("These changes", "Pay it in US$. These changes"),
        *(
            ("These changes", f"Award: Phone {sign} household size. These changes")
            for sign in "÷ × * = + - − % / · x".split()
        ),
        ("These changes", "Each of these changes"),
        ("Phone $32 $33 $32 $33", "Phone $32$33 $32 $33"),
        ("Phone $32 $33 $32 $33", "Phone $32 $33 $32 $1,06"),
        ("October 1, 2026", "October 1, 2026USD"),
        ("These changes", "Heating and/or cooling. These changes"),
        ("These changes", "The first $50 is disregarded. These changes"),
        ("These changes", "The basic amount is $900. These changes"),
        ("These changes", "It is 3 percent. These changes"),
        ("These changes", "The amount is shared by all. These changes"),
        ("Nassau/ Suffolk", "Income/ Members"),
    ],
)
def test_a_table_of_another_form_is_refused(old, new):
    assert rr.parse(json.dumps(entry(TABLE, pairs=COUNTIES)))
    text = TABLE.replace(old, new, 1)
    assert text != TABLE
    pairs = [
        pair.replace("/ ", "/") for pair in re.findall("[a-zA-Z]+/ ?[a-zA-Z]+", text)
    ]
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(text, pairs=pairs)))


@pytest.mark.parametrize(
    "word",
    "each every per first additional extra less plus minus times x half share "
    "shared".split(),
)
def test_a_word_that_may_compute_refuses_a_table(word):
    text = TABLE.replace("These changes", f"They name {word} change. These changes")
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(text, pairs=COUNTIES)))
    text = text.replace(word, "one")
    assert rr.parse(json.dumps(entry(text, pairs=COUNTIES)))


def test_a_blank_behind_a_slash_makes_a_pair_only_with_a_table(monkeypatch):
    # Without a table, such a slash is no part of the entry, as it was.
    text = "The heating/cooling allowance covers rent/ mortgage payments."
    assert list(rr.joined_slashes(text)) == [(text.index("/"), PAIR)]
    install(monkeypatch, entry(FIRST), entry(text) | dict(citation_path=CITE + "b"))
    assert formulas(FIRST) == ()
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry("heating/ cooling")))
    assert len(list(rr.joined_slashes(TABLE))) == 2


def test_two_blanks_behind_a_slash_make_no_pair():
    text = TABLE.replace("Nassau/ Suffolk Old Nassau/Suffolk", "Nassau/  Suffolk")
    for pairs in (COUNTIES[:1], ["Nassau/  Suffolk"]):
        with pytest.raises(ValueError):
            rr.parse(json.dumps(entry(text, pairs=pairs)))
    assert rr.parse(json.dumps(entry(text.replace("/  ", "/ "), pairs=COUNTIES[:1])))


@pytest.mark.parametrize(
    "cite",
    [
        "us-ma/regulation/106-cmr/364/945",
        "us-ca/guidance/cdss/example/page-1",
        "uk/statute/example",
    ],
)
@pytest.mark.parametrize(
    "word,count",
    zip(
        [
            "and/or",
            "his/her",
            "50/50",
            "1/3",
            "$20/month",
            "per person/month",
            "A/B beside $30",
            "income / household size",
            "$448 + $225 for each additional member",
            "heating/cooling",
        ],
        [0, 1, 1, 1, 1, 1, 1, 1, 0, 1],
        strict=True,
    ),
)
def test_control(cite, word, count):
    text = word + (" is $30." if "guidance" in cite else "")
    assert len(formulas(text, cite)) == count
