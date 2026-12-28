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
    assert len(rows) == len(expected) == 17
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


@pytest.mark.parametrize(
    "source,count", zip(SOURCES[:-1], [7, 5, 1, 1, 1, 1], strict=True)
)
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


def test_the_cable_and_internet_fees_of_colorado(monkeypatch):
    """The division among the members in the same section stays a computation."""

    source = SOURCES[-1]
    text, cite = source["text"], source["citation_path"]
    [[a, b, _pairs]] = source["clauses"]
    [share] = formulas(text, cite)
    assert "shall be divided evenly among all household members" in share.text
    monkeypatch.setattr(rr, "load", lambda: ())
    before, fees = formulas(text, cite)
    assert before == share
    assert (fees.start, fees.end, fees.text) == (a, b, text[a:b])


@pytest.mark.parametrize(
    "text",
    [
        "The cable/internet fee is 50 percent of the bill.",
        "The cable/internet/telephone fees are not deductible.",
        "The cable/internet fees above $20 are deductible.",
        "The cable/phone fees are not deductible.",
    ],
)
def test_other_clauses_on_cable_get_no_entry(text):
    pairs = re.findall("[a-zA-Z]+/[a-zA-Z]+", text)
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(text, pairs=pairs)))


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


NOTICE = (
    "Standard Utility Allowance October 1, 2026\n\n"
    "Type of SUA NYC Old SUA NYC New SUA Nassau/ Suffolk Old SUA Nassau/Suffolk New SUA "
    "Rest of State Old SUA Rest of State New SUA\n"
    "Heat & Air Conditioning $1,062 $1,100 $988 $1023 $877 $908\n"
    "Basic Utility $419 $434 $388 $402 $355 $368\n"
    "Phone $32 $33 $32 $33 $32 $33\n\n"
    "(Note: SUA values other than the Phone SUA include amounts for water, sewage and "
    "trash collection.)\n\n"
    "These changes may affect the amount of SNAP benefits you get."
)
COUNTIES = ["Nassau/Suffolk"] * 2
PHONE = "Phone $32 $33 $32 $33 $32 $33"
BASIC = "Basic Utility $419 $434 $388 $402 $355 $368"


@pytest.mark.parametrize(
    "text",
    [
        NOTICE,
        NOTICE.replace("October 1, 2026", "February 29, 2028")
        .replace("$1023", "$1,048")
        .replace("$32 $33", "$33 $35"),
        NOTICE.replace("$419 $434", "$9 $1,234,567"),
    ],
)
def test_the_notice_loses_only_its_two_slashes(monkeypatch, text):
    before = formulas(text)
    assert [(found.start, found.end) for found in before] == [(0, len(text))]
    asked = demands(text)

    install(monkeypatch, entry(text, pairs=COUNTIES))

    positions = set()
    assert formulas(text, positions=positions) == ()
    assert positions == {i for i, sign in enumerate(text) if sign == "/"}
    assert len(positions) == 2
    assert demands(text) == asked


def refuse(text):
    pairs = [
        pair.replace("/ ", "/") for pair in re.findall("[a-zA-Z]+/ ?[a-zA-Z]+", text)
    ]
    for listed in (COUNTIES, pairs):
        with pytest.raises(ValueError):
            rr.parse(json.dumps(entry(text, pairs=listed)))


@pytest.mark.parametrize(
    "sentence",
    [
        "Divide the amount by two.",
        "Halve the listed amount.",
        "Compute the sum of both amounts.",
        "The award rounds down to tens.",
        "Pay the lesser of rent and the listed amount.",
        "Pay two basis points of the listed amount.",
        "Add $225 for each additional person.",
        "Award = $217 + $91",
        "Award: Phone ÷ household size.",
        "The Nassau/Suffolk amounts are shared.",
        "Other words.",
        "3",
    ],
)
def test_no_other_line_stands_in_the_notice(sentence):
    lines = NOTICE.split("\n")
    for i in range(len(lines) + 1):
        refuse("\n".join([*lines[:i], sentence, *lines[i:]]))
    for i, line in enumerate(lines):
        if line:
            refuse("\n".join([*lines[:i], f"{line} {sentence}", *lines[i + 1 :]]))
            refuse("\n".join([*lines[:i], f"{sentence} {line}", *lines[i + 1 :]]))


@pytest.mark.parametrize(
    "old,new",
    [
        # Each row has its label and six amounts, in whole dollars and above zero.
        (PHONE, "Phone $32 $33 $32 $33 $32"),
        (PHONE, PHONE + " $33"),
        (PHONE + "\n", ""),
        (PHONE, BASIC),
        (PHONE, PHONE + "\n" + PHONE),
        ("Phone $32", "phone $32"),
        ("Phone $32", "Second person $32"),
        ("Phone $32", "Phone - $32"),
        ("Basic Utility", "Each Member"),
        ("Heat & Air Conditioning", "Each Member"),
        ("$419 $434", "$419$434"),
        ("$419 $434", "$419 + $434"),
        ("$419 $434", "$419  $434"),
        ("$419", "419"),
        ("$419", "$0"),
        ("$419", "$00"),
        ("$419", "$0,419"),
        ("$419", "$419.00"),
        ("$1,062", "$1,06"),
        ("$1,062", "$1062,062"),
        ("$1,062", "$1,0022"),
        ("$419", "$4\uff199"),
        # The headings are one line.
        ("Nassau/ Suffolk", "Nassau/\nSuffolk"),
        ("Nassau/ Suffolk", "Nassau/  Suffolk"),
        ("Nassau/ Suffolk", "Nassau/Suffolk"),
        ("Nassau/ Suffolk", "Income/ Members"),
        ("Nassau/Suffolk", "Nassau / Suffolk"),
        ("NYC Old SUA NYC New SUA", "NYC New SUA NYC Old SUA"),
        ("New SUA\nHeat", "New SUA\n\nHeat"),
        # One full date that exists.
        ("October 1, 2026", "February 30, 2026"),
        ("October 1, 2026", "February 29, 2026"),
        ("October 1, 2026", "October 0, 2026"),
        ("October 1, 2026", "October 001, 2026"),
        ("October 1, 2026", "October 1, 26"),
        ("October 1, 2026", "October 1, 20266"),
        ("October 1, 2026", "October 2026"),
        ("October 1, 2026", "nonOctober 1, 2026"),
        ("October 1, 2026", "October 1, 2026USD"),
        # Every word as printed.
        ("include amounts", "include half of the amounts"),
        ("may affect", "may halve"),
        ("Allowance October", "Allowance for each member October"),
        ("benefits you get.", "benefits you get"),
        ("\n\nThese", "\nThese"),
    ],
)
def test_a_notice_of_another_form_is_refused(old, new):
    assert rr.parse(json.dumps(entry(NOTICE, pairs=COUNTIES)))
    text = NOTICE.replace(old, new, 1)
    assert text != NOTICE
    refuse(text)


def test_both_slashes_of_the_notice_are_listed_and_its_date_exists():
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(NOTICE, pairs=COUNTIES[:1])))
    with pytest.raises(ValueError):
        list(rr.joined_slashes(NOTICE.replace("October 1, 2026", "February 29, 1900")))


@pytest.mark.parametrize(
    "text",
    [
        "The Nassau/Suffolk allowance is $42.",
        "The Nassau/ Suffolk allowance is available.",
        "Nassau/Suffolk: Award is Phone ÷ household size, where Phone is $42.",
        "heating/cooling Old New\nPhone $42 $42",
        "heating/ cooling",
    ],
)
def test_the_pair_and_the_blank_count_only_in_the_notice(text):
    refuse(text)
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(text)))


def test_a_slash_with_a_blank_elsewhere_is_no_part_of_an_entry(monkeypatch):
    text = "The heating/cooling allowance covers rent/ mortgage payments."
    assert list(rr.joined_slashes(text)) == [(text.index("/"), PAIR)]
    install(monkeypatch, entry(FIRST), entry(text))
    assert formulas(FIRST) == ()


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


@pytest.mark.parametrize(
    "text,pair,expected",
    [
        (
            "The heating/cooling allowance may change one additional time "
            "thereafter during each 12-month period.",
            PAIR,
            [12],
        ),
        (
            # New York, 18 NYCRR 387.12(f)(3)(v).
            "Households will be permitted to switch between actual costs and the "
            "standard allowance for heating/cooling at the time of recertification and "
            "one additional time thereafter during each 12-month period.",
            PAIR,
            [12],
        ),
        (
            "Colorado Works/Temporary Assistance to Needy Families (TANF)/Title IV-A "
            "is available.",
            "Works/Temporary",
            [],
        ),
    ],
)
def test_reviewed_joined_clause(monkeypatch, text, pair, expected):
    assert formulas(text)
    install(monkeypatch, entry(text, pairs=[pair]))
    assert formulas(text) == ()
    assert demands(text, CITE) == (expected, expected)


@pytest.mark.parametrize(
    "text",
    [
        "The heating/cooling allowance may change once during each 12-month period.",
        "The heating/cooling allowance may change once in a 12-month period.",
        "The heating/cooling allowance may change during each 24-month period.",
        "The heating/cooling allowance may change during each 12-month period and 3 times more.",
        "The heating/cooling costs are averaged over each 12-month period.",
        "The heating/cooling allowance equals the average of the costs during each 12-month period.",
        "The heating/cooling allowance is the sum of the costs in each 12-month period.",
        "The heating/cooling allowance is divided by each 12-month period.",
        "Works/Temporary/Title is available.",
        "Temporary/Works is available.",
        "The limit is works/household size.",
        "The heating/cooling allowance may change thereafter during each 24-month period.",
    ],
)
def test_unreviewable_joined_clause(text):
    pair = next(word for word in text.split() if "/" in word)
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(text, pairs=[pair])))


@pytest.mark.parametrize(
    "words",
    [
        "allowance is the total of the bills divided by the months",
        "allowance is one-twelfth of the costs paid",
        "allowance is reduced by one half",
        "allowance is multiplied by the number of months",
        "costs are added and divided by the number of months",
        "costs are averaged",
        "allowance is prorated",
        "allowance increases by the change in prices",
        "allowance equals the sum of the costs",
        "allowance is twice the cost",
        "allowance is $600; it is paid",
    ],
)
def test_an_entry_with_other_words_is_not_accepted(words):
    text = f"The heating/cooling {words} thereafter during each 12-month period."
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(text)))


def test_an_entry_with_another_number_of_months_is_not_accepted():
    text = (
        "The heating/cooling allowance may change one additional time thereafter "
        "during each 24-month period."
    )
    with pytest.raises(ValueError):
        rr.parse(json.dumps(entry(text)))
