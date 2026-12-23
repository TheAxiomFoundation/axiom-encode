"""A section label that a text cites, such as `80KW`, is not a German sentence.

New Zealand and other Commonwealth Acts number inserted provisions with capitals.
`OVERRIDE` is section ME 1(5) of the Income Tax Act 2007. Source: New Zealand
Legislation (legislation.govt.nz), Crown copyright, CC BY 4.0. Every other
provision, module and case is made up.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

NZ = "nz/statute/kites/section/8"
MODULE = "nz:statutes/kites/section/8"
OTHER_PATHS = (
    NZ,
    "uk/statute/kites/8",
    "uk-adur/manual/kites/page-8",
    "ca/statute/kites/8",
    "fr/statute/kites/article/8",
)
GERMAN_PATHS = (
    "de/statute/drachen/8",
    "DE/statute/drachen/8",
    "de-by/statute/drachen/8",
    "de-nordrhein-westfalen/statute/drachen/8",
    "at/statute/drachen/8",
    "at-wien/statute/drachen/8",
    "ch/statute/drachen/8",
    "ch-basel-stadt/statute/drachen/8",
    "li/statute/drachen/8",
    "",
)
# A made-up section in the layout of New Zealand rows, around the sentence of ME 1(5).
SECTION = """Entitlement
1
A person is entitled to a kite credit for a year if—
a
the person has a kite; and
b
section CW 55BA of that Act does not apply.
Reduction
2
The credit is reduced by an amount that section 80KD of that Act taxes.
Relationship with other provisions
3
This section is subject to—
a
section 80KA:
b
section 80KB of that Act:
c
section 80KC.
Relationship with section 80KW of Tax Administration Act 1994
5
This section is overridden by section 80KW of the Tax Administration Act 1994.
Definition
6
In this section, kite means a kite under sections 80KE , 80KF , and 80KG ."""
OVERRIDE = (
    "This section is overridden by section 80KW of the Tax Administration Act 1994."
)


def sentences(source: str, citation: str) -> list[str]:
    """The text of every branch that is read as a German sentence."""

    return [
        branch.text
        for branch in sc.recognize_source_structure(
            source, corpus_citation_path=citation
        )
        if branch.kind == "sentence"
    ]


@pytest.mark.parametrize(
    "source",
    [
        OVERRIDE,
        "(4) The levy is due.\n(5) " + OVERRIDE,
        SECTION,
        "section 80KW",
        "sections 80KA to 80KW",
        "s 124ZG",
        "s 91FA",
        "The levy follows section\u00a038AJA and s. 80KW of that Act.",
        # A list or a pinpoint that the citing word opens.
        "The levy is the levy in clauses 1 to 6AA for the season.",
        "The levy is the levy in clauses 1, 6AA and 6AB for the season.",
        "The levy follows ss. 80KA , 80KB or 80KC , or 80KD of that Act.",
        "The levy follows sections 5, 80KA to 80KC, 80KD–80KE and 80KF-80KG.",
        "The levy follows sections 80KA–80KB, 80KC-80KD, 80KE/80KF, 80KG & 80KH.",
        "Despite subsections (2) and (2BA), if a permit is given, no levy is due.",
        "The levy under section FE 5(1BC) of that Act is due.",
        "The levy under sub-section (2BA) of that section is due.",
        "The levy under section CW 55BA and sections CB 6AB to CB 6AE is due.",
        "It is due on income that section 80KW of that Act taxes.",
        "The levy follows sections FE 5(1)\ufeff(a) and 80KW of that Act.",
        "La redevance suit l’article 80KW de la loi.",
        # What follows the label: more of it, a title, punctuation.
        "The levy follows section 80KW(12)\ufeff(b) of that Act.",
        "The levy follows subsection (2BA)(b); it is due.",
        "The levy under rule 6ZA (levies on kites) of that Act is due.",
        "The levy (see section 80KW(2)) is due under section 80KW —\na\neach year.",
        "The levy is due under Schedule 4AB:\na\neach year.",
        "The levy is due (section 80KW). It is not income.",
        "The levy is set out in Schedule 4AB. It is due under Part 2AA. It is fixed.",
        # A list item that is or ends in a citation.
        "(a) section 80KA (which sets a levy):\n(b) section 80KB; and\n(c) section 80KC.\n",
        "(a) the levy in section 80KA:\n(b) the levy in Schedule 4AB:\n(c) section 80KC\n(d) no.",
        "(a) Section 80KA; and\n(b) Section 80KB.",
        "(1) The levy follows section 80KW of that Act\n(2) A child pays none.",
        # A heading that ends in a citation, and a wrapped line.
        "Relationship with section 80KW\n5\nThe levy is due.",
        "Relationship with section 80KW of that Act\n\n5\nThe levy is due.",
        "The levy follows section 80KW\nof that Act.",
        # A sentence that begins with the citation.
        "Section 80KW applies if the kite is new.",
        "The levy is due. Section 80KW, which sets it, applies.",
        "Regulation 6ZA (levies on kites) applies if the kite is new.",
        "Subsection (2BA) applies if the kite is new.\nSection 80KW",
    ],
)
def test_a_cited_section_label_is_not_a_sentence(source: str):
    assert {path: sentences(source, path) for path in OTHER_PATHS} == dict.fromkeys(
        OTHER_PATHS, []
    )


@pytest.mark.parametrize("stop", [".", ".)", ".”", ",", ";", "; and", ", or"])
def test_the_line_of_a_cited_label_ends_as_a_sentence(stop: str):
    line = f"It is due under section 80KW of that Act{stop}"

    assert sentences(f"{line}\nKites are new.", NZ) == []


@pytest.mark.parametrize("stop", ["", ":", "—"])
def test_another_line_of_a_cited_label_needs_a_next_line_that_goes_on(stop: str):
    line = f"It is due under section 80KW of that Act{stop}"

    assert sentences(f"{line}\n5\nKites are new.", NZ) == []
    assert sentences(f"{line}\nKites are new.", NZ) == [
        f"80KW of that Act{stop}\nKites are new."
    ]


@pytest.mark.parametrize("verb", ["applies", "is due", "must be read with it"])
def test_a_citation_that_opens_a_line_needs_a_verb(verb: str):
    line = "Section 80KW of that Act"

    assert sentences(f"{line} {verb}.\nKites are new.", NZ) == []
    assert sentences(f"{line}.\nKites are new.", NZ) == [
        "80KW of that Act.\nKites are new."
    ]


@pytest.mark.parametrize(
    "word",
    """section sections Section s ss s. ss. subsection subsections sub-section clause
    clauses subclause paragraph paragraphs subparagraph sub-paragraph regulation
    regulations subregulation rule rules part parts Part subpart article articles
    Article schedule schedules Schedule""".split(),
)
def test_each_citing_word_cites_a_label(word: str):
    assert sentences(f"The levy follows {word} 80KW of that Act.", NZ) == []


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # An inserted subsection. No other reader finds a label with two capitals.
        (
            "(1) A levy is due.\n(2) A child pays none.\n(2BA) The levy is not income.",
            "2BA) The levy is not income.",
        ),
        ("(1) A levy is due. (2BA) No levy is due.", "2BA) No levy is due."),
        (
            "A levy is due.\n2BA\nThe levy is not income.",
            "2BA\nThe levy is not income.",
        ),
        ("[F1(2BA) “Kite” includes a drone.]", "2BA) “Kite” includes a drone.]"),
        ("Relief for a child 2BA. No levy is due.", "2BA. No levy is due."),
        # After a heading that ends in a citation or in a citing word.
        ("Relief under section 80KW\n(2BA) No levy is due.", "2BA) No levy is due."),
        ("Purpose of this section\n2BA\nThe levy is due.", "2BA\nThe levy is due."),
        ("Purpose of this section 2BA a child pays none", "2BA a child pays none"),
        ("It is due despite a section. 2ACC refunds it.", "2ACC refunds it."),
        ("Purpose of other sections (2BA) a child pays", "2BA) a child pays"),
        ("Purpose of section 2BA No levy is due.", "2BA No levy is due."),
        # A row of a table, with and without a citing word.
        ("6A | a child | $5\n6AA | a pilot | $9", "6AA | a pilot | $9"),
        ("$5 per season 2AA | No levy is due.", "2AA | No levy is due."),
        ("Levy class 3AA | a blind person | nil", "3AA | a blind person | nil"),
        ("section 80KW | flying a kite | $9", "80KW | flying a kite | $9"),
        ("Levy in section 80KW | $9", "80KW | $9"),
        ("5 | levy in section 80KW now | $9\n6 | no", "80KW now | $9\n6 | no"),
        # A numbered sentence or note that begins with an acronym.
        ("ACC sets the levy. 2ACC must refund it.", "2ACC must refund it."),
        ("Notes 1ACC must refund the levy.", "1ACC must refund the levy."),
        # A heading of a provision.
        ("Section 80KW\nThe levy is not income.", "80KW\nThe levy is not income."),
        ("Section 80KW\ra child pays no levy", "80KW\ra child pays no levy"),
        ("Section 80KW. Levies on kites", "80KW. Levies on kites"),
        ("Section 80KW of that Act\nIt is due.", "80KW of that Act\nIt is due."),
        ("Section 80KW of that Act. It is due.", "80KW of that Act. It is due."),
        ("Section 80KW, Kites Act\n5\nIt is due.", "80KW, Kites Act\n5\nIt is due."),
        ("Section 80KW.\nThe levy is not income.", "80KW.\nThe levy is not income."),
        ("section 80KW. The levy is not income.", "80KW. The levy is not income."),
        ("Levies Section 80KW. The levy is due.", "80KW. The levy is due."),
        ("Levies Section 80KW.\nThe levy is due.", "80KW.\nThe levy is due."),
        ("Relief under rule 6ZA (1) no levy is due.", "6ZA (1) no levy is due."),
        ("Due.\n- Section 80KW – levies on kites", "80KW – levies on kites"),
        ("Kites Act, section 80KW\n5\nNo levy is due.", "80KW\n5\nNo levy is due."),
        ("Guidance on section 80KW\nNo levy is due.", "80KW\nNo levy is due."),
        ("Relief, rule 13ZA: no levy is due.", "13ZA: no levy is due."),
        # An amount. Its unit looks like the capitals of a label.
        ("No levy is due for a motor of 25KW or less.", "25KW or less."),
        ("Under section 5, 25KW motors pay no levy.", "25KW motors pay no levy."),
        # Capitals that don't end the word.
        ("The levy follows Part 2EU-wide of that Act.", "2EU-wide of that Act."),
        ("The levy follows section 2Kites of that Act.", "2Kites of that Act."),
        ("The levy follows section 2KWh of that Act.", "2KWh of that Act."),
        # The owner's s is no citing word.
        ("The pilot’s 2ACC levies are due.", "2ACC levies are due."),
    ],
)
def test_a_number_that_may_open_a_provision_is_still_read(source: str, expected: str):
    assert {path: sentences(source, path) for path in OTHER_PATHS} == dict.fromkeys(
        OTHER_PATHS, [expected]
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "(1) 1Die Abgabe gilt. 2EU-Bürger zahlen sie. 3ALG II zählt nicht.",
            ["1Die Abgabe gilt.", "2EU-Bürger zahlen sie.", "3ALG II zählt nicht."],
        ),
        (
            "(1) 1Die Abgabe gilt nach den Klauseln 6AA und 7BB. 2Sie ist fällig.",
            [
                "1Die Abgabe gilt nach den Klauseln",
                "6AA und",
                "7BB.",
                "2Sie ist fällig.",
            ],
        ),
        (OVERRIDE, ["80KW of the Tax Administration Act 1994."]),
    ],
)
def test_german_language_paths_read_as_before(source: str, expected: list[str]):
    assert {path: sentences(source, path) for path in GERMAN_PATHS} == dict.fromkeys(
        GERMAN_PATHS, expected
    )


def kite_rule(name: str, formula: str, excerpt: str, dtype: str = "Money") -> dict:
    rule = {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "dtype": dtype,
        "period": "Year",
        "source": "Kites Act, section 8",
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {"corpus_citation_path": NZ, "excerpt": excerpt},
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    }
    return rule | ({"unit": "NZD"} if dtype == "Money" else {})


def findings(source: str, rules: list[dict], cases: list[tuple[dict, dict]]):
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(
            {
                "format": "rulespec/v1",
                "module": {"source_verification": {"corpus_citation_path": NZ}},
                "rules": rules,
            }
        ),
        source,
        corpus_citation_path=NZ,
        test_cases=[
            {
                "name": f"case {number}",
                "period": "2026",
                "input": {
                    f"{MODULE}#input.{key}": value for key, value in given.items()
                },
                "output": {f"{MODULE}#{key}": value for key, value in output.items()},
            }
            for number, (given, output) in enumerate(cases)
        ],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            vp.extract_typed_numeric_occurrences_from_text, profile="legacy"
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [str(issue) for issue in analysis.issues]


LEVY = kite_rule("kite_levy", "300", "The kite levy for a year is $300.")


def test_a_module_loses_this_finding_and_keeps_its_others():
    # The module leaves out the late fee. It has nothing to encode for a
    # "sentence 80", which main asked for.
    source = f"The kite levy for a year is $300. The late fee is $20. {OVERRIDE}"

    (finding,) = findings(source, [LEVY], [({}, {"kite_levy": 300})])

    assert "[complete-source-unit:numeric-recall]" in finding
    assert "numeric value 20 has no named scalar" in finding


def test_a_module_that_leaves_out_an_inserted_subsection_is_still_refused():
    source = (
        "(1) The kite levy for a year is $300.\n"
        "(2) Despite subsection (2BA), section 80KW of that Act applies.\n"
        "(2BA) The levy is not income."
    )
    rules = [
        LEVY,
        kite_rule(
            "act_applies",
            "true",
            "Despite subsection (2BA), section 80KW of that Act applies.",
            dtype="Judgment",
        ),
    ]
    output = {"kite_levy": 300, "act_applies": True}

    (finding,) = findings(source, rules, [({}, output)])

    assert "[complete-source-unit:structure] Source branch Satz 2 at" in finding
    rules.append(
        kite_rule(
            "levy_is_income", "false", "The levy is not income.", dtype="Judgment"
        )
    )
    assert findings(source, rules, [({}, output | {"levy_is_income": False})]) == []


def test_a_unit_is_read_whole_once_the_false_sentence_is_gone():
    # The false sentence was the only branch, so main didn't ask for a case at a
    # limit before it. Main does for the same text with "section KW".
    limit = "A person whose kite income is less than $500 pays no kite levy."
    rules = [
        kite_rule("income_limit", "500", limit) | {"kind": "parameter"},
        kite_rule("levy_free", "kite_income < income_limit", limit, dtype="Judgment"),
    ]
    cases = [
        ({"kite_income": income}, {"levy_free": income < 500}) for income in (499, 501)
    ]

    (finding,) = findings(f"{limit} {OVERRIDE}", rules, cases)

    assert "do not exercise every source-stated boundary input" in finding
    assert "missing: source unit=500" in finding
    cases.append(({"kite_income": 500}, {"levy_free": False}))
    assert findings(f"{limit} {OVERRIDE}", rules, cases) == []
