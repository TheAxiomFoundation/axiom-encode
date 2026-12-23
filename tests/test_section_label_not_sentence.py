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
    "de-by/statute/drachen/8",
    "at/statute/drachen/8",
    "at-wien/statute/drachen/8",
    "ch/statute/drachen/8",
    "ch-zh/statute/drachen/8",
    "li/statute/drachen/8",
    "",
)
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
        "section 80KW",
        "sections 80KA to 80KW",
        "s 124ZG",
        "s 91FA",
        # At the end of a line, before a capital and after an abbreviation.
        "Relationship with section 80KW\nThe levy is due.",
        "The levy follows section\u00a080KW Kites Act 1994.",
        "The levy follows sections 80KW Kites Act 1994 and 5 Levies Act 1990.",
        "The levy follows s. 80KW Kites Act 1994 and ss. 80KA, 80KB or 80KC.",
        # Inside a sentence, after another word or in a list.
        "The levy is the levy in clauses 1 to 6AA for the season.",
        "The levy follows sections 80KA , 80KB , and 80KC\nof that Act.",
        "The levy follows sections 80KA–80KC, 80KD-80KE, 80KF/80KG & 80KH, § 80KI.",
        "Despite subsections (2) and (2BA), if a permit is given, no levy is due.",
        "The levy under section FE 5(1BC) of that Act is due.",
        "The levy under Schedule 4AB is set out in Schedule 4AC.",
        "The category 6AA\nis unchanged.",
        # At the start of a sentence that goes on after the label.
        "Section 80KW applies if the kite is new.",
        "Section 80KW(2)\ufeff(b) applies if the kite is new.",
        "The levy is due. Section 80KW, which sets it, applies.",
        "Subsection (2BA) applies if the kite is new.",
        "Section 80KW",
    ],
)
def test_a_cited_section_label_is_not_a_sentence(source: str):
    assert {path: sentences(source, path) for path in OTHER_PATHS} == dict.fromkeys(
        OTHER_PATHS, []
    )


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # An inserted subsection. No other reader finds a label with two capitals.
        (
            "(1) A levy is due.\n(2) A child pays none.\n(2BA) The levy is not income.",
            "2BA) The levy is not income.",
        ),
        (
            "(1) A levy is due. (2BA) The levy is not income.",
            "2BA) The levy is not income.",
        ),
        (
            "A levy is due.\n2BA\nThe levy is not income.",
            "2BA\nThe levy is not income.",
        ),
        (
            "A levy is due.\n   “2BA the levy is not income",
            "2BA the levy is not income",
        ),
        ("Application of this section\n2BA\nThe levy is due.", "2BA\nThe levy is due."),
        # A row of a table, and a later cell.
        (
            "6A | a child | $5\n6AA | any other person | $9",
            "6AA | any other person | $9",
        ),
        ("Levy | 6AA | any other person", "6AA | any other person"),
        # A numbered sentence that begins with an acronym.
        ("ACC sets the levy. 2ACC must refund it.", "2ACC must refund it."),
        ("(1) 2ACC must refund the levy.", "2ACC must refund the levy."),
        # A heading.
        ("Section 80KW\nThe levy is not income.", "80KW\nThe levy is not income."),
        ("Section 80KW\na\nthe levy is due", "80KW\na\nthe levy is due"),
        ("Section 80KW. Levies on kites", "80KW. Levies on kites"),
        ("Due.\nSection 80KW – levies on kites", "80KW – levies on kites"),
        ("Section 80KW Levies on kites", "80KW Levies on kites"),
        # A label before a capital, after a heading on the same line.
        ("Levies (2BA) The levy is not income.", "2BA) The levy is not income."),
        ("Relief for a child 2BA The levy is nil.", "2BA The levy is nil."),
        ("Relief for a child (2BA)\nThe levy is nil.", "2BA)\nThe levy is nil."),
        # Capitals that don't end the word.
        ("The levy covers 2EU-wide flights.", "2EU-wide flights."),
        ("The levy covers 25KWh of wind.", "25KWh of wind."),
        ("The levy covers section 2Kites flown.", "2Kites flown."),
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


@pytest.mark.parametrize("citation", (*OTHER_PATHS, *GERMAN_PATHS))
def test_the_number_of_a_cited_label_is_still_no_amount(citation: str):
    source = OVERRIDE + " See ss 80KA to 80KC and the category 6AA."
    recalled = sc.authoritative_numeric_recall_text(
        source, corpus_citation_path=citation
    )
    values = vp.extract_numeric_occurrences_from_text(recalled)
    assert not {80, 6} & set(values)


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


def findings(source: str, *rules: dict) -> list[str]:
    outputs = {
        f"{MODULE}#{rule['name']}": yaml.safe_load(rule["versions"][0]["formula"])
        for rule in rules
    }
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump(
            {
                "format": "rulespec/v1",
                "module": {"source_verification": {"corpus_citation_path": NZ}},
                "rules": list(rules),
            }
        ),
        source,
        corpus_citation_path=NZ,
        test_cases=[
            {"name": "a kite", "period": "2026", "input": {}, "output": outputs}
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

    (finding,) = findings(source, LEVY)

    assert "[complete-source-unit:numeric-recall]" in finding
    assert "numeric value 20 has no named scalar" in finding


def test_a_module_that_leaves_out_an_inserted_subsection_is_still_refused():
    source = (
        "(1) The kite levy for a year is $300.\n"
        "(2) Despite subsection (2BA), section 80KW of that Act applies.\n"
        "(2BA) The levy is not income."
    )
    overridden = kite_rule(
        "act_applies",
        "true",
        "Despite subsection (2BA), section 80KW of that Act applies.",
        dtype="Judgment",
    )
    excluded = kite_rule(
        "levy_is_income", "false", "The levy is not income.", dtype="Judgment"
    )

    (finding,) = findings(source, LEVY, overridden)

    assert "[complete-source-unit:structure] Source branch Satz 2 at" in finding
    assert findings(source, LEVY, overridden, excluded) == []
