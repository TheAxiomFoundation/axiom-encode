"""In a marked New Zealand row, "section 80KW" reads like "section 80 KW" (#2879).

The sentence on section 80KW is the one that the issue quotes from section ME 1 of
the Income Tax Act 2007. The other laws and all modules are made up.
"""

import re

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans

NZ = "nz/statute/kites/section/8"
STRUCTURE = "complete-source-unit:structure/branch-unencoded"
UNWITNESSED = "complete-source-unit:tests/formula-branch-unwitnessed"

OF_ACT = "of the Tax Administration Act 1994"
OVERRIDE = f"This section is overridden by section 80KW {OF_ACT}."
CREDIT = "The kite credit is the yearly credit (divided by 52)."
LEVY = "The kite levy is the yearly wages (divided by 12)."
REPORT = "The pilot must report a change."


def marks_of(law, citation=NZ):
    labels = [
        [match.start(), match.end(), "label"]
        for match in re.finditer(r"^(?:\d|[a-z])$", law, re.MULTILINE)
    ]
    return parse_publisher_spans(labels, body=law, citation_path=citation)


def check(law, quotes, *, levy="yearly_wages / months", marked=True, citation=NZ):
    """The findings on a module of a credit with ``quotes`` and, if given, a levy."""

    def rule(name, kind, dtype, formula, excerpts):
        return {
            "name": name,
            "kind": kind,
            "entity": "Pilot",
            "dtype": dtype,
            "period": "Year",
            "source": "",
            "versions": [{"effective_from": "2020-01-01", "formula": formula}],
            "metadata": {
                "proof": {
                    "atoms": [
                        {
                            "path": "versions[0].formula",
                            "kind": "formula",
                            "source": {
                                "corpus_citation_path": citation,
                                "excerpt": excerpt,
                            },
                        }
                        for excerpt in excerpts
                    ]
                }
            },
        }

    rules = [
        rule("weeks", "parameter", "Integer", "52", [CREDIT]),
        rule("kite_credit", "derived", "Money", "yearly_credit / weeks", quotes),
    ]
    output = {"kite_credit": 10}
    if levy:
        rules += [
            rule("months", "parameter", "Integer", "12", [LEVY]),
            rule("kite_levy", "derived", "Money", levy, [LEVY]),
        ]
        output["kite_levy"] = 20 if "/" in levy else 240
    return sc.analyze_complete_source_unit(
        yaml.safe_dump({"format": "rulespec/v1", "rules": rules}),
        law,
        corpus_citation_path=citation,
        publisher_spans=marks_of(law, citation) if marked else None,
        test_cases=[
            {
                "name": "A pilot",
                "period": "2021",
                "input": {"yearly_credit": 520, "yearly_wages": 240},
                "output": output,
            }
        ],
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues


def spaced(text):
    return re.sub(r"\b(\d+)([A-Z]{2,})\b", r"\1 \2", text)


def same_with_a_space(law, quotes, *, numbers=True, **options):
    """The findings, after checking that they are those on the law with "80 KW".

    ``numbers=False`` compares all but the number recall. That check takes the 80 of
    "s 80 KW" for an amount, which has nothing to do with sentences.
    """

    glued = check(law, quotes, **options)
    apart = check(spaced(law), [spaced(quote) for quote in quotes], **options)

    def key(issue):
        # A space more moves every later position by one.
        return getattr(issue, "check", None), re.sub(r"\d+:\d+", "", spaced(str(issue)))

    compared = [
        [key(i) for i in issues if numbers or "numeric-recall" not in str(i)]
        for issues in (glued, apart)
    ]
    assert compared[0] == compared[1]
    return [getattr(issue, "check", str(issue)) for issue in glued]


# --- the same findings as with a space ----------------------------------------

REFERENCES = [
    (OVERRIDE, True),
    ("See section 80KW.", True),
    (f"This section is overridden by section 80KW of\n{OF_ACT[3:]}.", True),
    ("See section 2AB.", True),
    ("See section\u00a080KW.", True),
    ("See sections 80KA to 80KW.", False),
    ("See sections 5, 80KA(1), and 80KW(2)(a).", False),
    ("See s 80KW.", False),
]


@pytest.mark.parametrize("reference, numbers", REFERENCES)
def test_a_marked_row_reads_a_reference_as_with_a_space(reference, numbers):
    law = f"1\n{CREDIT}\n{reference}\n2\n{LEVY}\n"

    def findings(quotes, **options):
        return same_with_a_space(law, quotes, numbers=numbers, **options)

    # The complete module.
    assert findings([CREDIT, reference]) == []
    assert findings([CREDIT]) == []
    # Without the later subsection, and without its computation only.
    assert STRUCTURE in findings([CREDIT, reference], levy="")
    assert UNWITNESSED in findings([CREDIT], levy="yearly_wages")


def test_the_overriding_sentence_can_be_quoted_as_it_stands():
    law = f"1\n{CREDIT}\nRelationship with section 80KW {OF_ACT}\n2\n{OVERRIDE}\n"
    assert same_with_a_space(law, [CREDIT, OVERRIDE], levy="") == []
    assert same_with_a_space(law, [CREDIT], levy="") == [STRUCTURE]


@pytest.mark.parametrize(
    "law, quotes",
    [
        # One word of (2) is no computation of (2).
        (
            f"1\n{CREDIT}\nSee section 80KW.\n2\n{LEVY}\n",
            [CREDIT, "See section 80KW.\n2\nThe"],
        ),
        # A line break inside the reference.
        (
            f"1\n{CREDIT}\nThis section is overridden by section 80KW of\n"
            f"{OF_ACT[3:]}.\n2\n{REPORT}\n",
            [CREDIT, f"This section is overridden by section 80KW of\n{OF_ACT[3:]}."],
        ),
        # Subsection 3 is missing.
        (
            f"1\n{CREDIT}\nSee section 80KW.\n2\nThe pilot must register.\n3\n{REPORT}\n",
            [CREDIT, "See section 80KW.\n2\nThe pilot must register."],
        ),
    ],
)
def test_the_wrong_modules_of_the_review_are_refused(law, quotes):
    assert same_with_a_space(law, quotes, levy="")


# --- what stays a sentence ----------------------------------------------------


def labels(text, *, marked=True, citation=NZ):
    marks = marks_of(text, citation) if marked else None
    return [
        branch.label
        for branch in sc.recognize_source_structure(
            text, corpus_citation_path=citation, publisher_spans=marks
        )
    ]


@pytest.mark.parametrize(
    "text, expected",
    [
        ("1A pilot must apply. 2ACC must pay the pilot.", ["Satz 2"]),
        ("See section 2AB. 2Accommodation costs are payable.", ["Satz 2"]),
        ("See section 2AB. 2ACC must pay.", ["Satz 2"]),
        ("The motor is 25KW and hums.", ["Satz 25"]),
        ("See Form 80KW.", ["Satz 80"]),
        ("Under section 6Accommodation costs count.", ["Satz 6"]),
        ("Pay under section 80KW. Satz 2: Stop.", ["Satz 2"]),
        ("See sections 80KA, 80KB or 80KC(1) and 80KW.", []),
    ],
)
def test_only_the_number_of_a_cited_section_goes(text, expected):
    assert labels(text) == expected


def test_a_sentence_runs_on_over_a_cited_section():
    text = "1Pay under section 80KW of the Act.2Carry a receipt."
    (first, second) = sc.recognize_source_structure(
        text, corpus_citation_path=NZ, publisher_spans=marks_of(text)
    )
    assert first.text == "1Pay under section 80KW of the Act."
    assert second.text == "2Carry a receipt."


def test_a_genuine_sentence_that_a_module_skips_stays_refused():
    for law, quotes in (
        (f"{CREDIT} See section 2AB. 2ACC must pay the pilot.", ["See section 2AB."]),
        (f"{CREDIT} The motor is 25KW and the pilot must report.", ["The motor is 25"]),
    ):
        findings = check(law, [CREDIT, *quotes], levy="")
        assert [getattr(issue, "check", "") for issue in findings] == [STRUCTURE]


def test_rows_without_marks_and_other_countries_read_as_before():
    text = "Every levy under section 80KW is due."
    assert labels(text) == []
    assert labels(text, marked=False) == ["Satz 80"]
    law = f"{CREDIT} {OVERRIDE}"
    assert STRUCTURE in [
        getattr(issue, "check", "")
        for issue in check(law, [CREDIT, OVERRIDE], levy="", marked=False)
    ]
    german = "(1) 1Die Regel gilt.2EU-Bürger zahlen nichts nach section 80KW."
    for citation in ("de/statute/x/1", "uk/statute/x/1", ""):
        assert labels(german, marked=False, citation=citation) == [
            "(1)",
            "Satz 1",
            "Satz 2",
            "Satz 80",
        ]
    # Marks count for New Zealand only.
    findings = check(law, [CREDIT, OVERRIDE], levy="", citation="uk/statute/kites/8")
    assert STRUCTURE in [getattr(issue, "check", "") for issue in findings]


def test_a_pair_for_an_alternative_behind_a_reference_counts():
    from tests import test_source_completeness_max_witnesses as pairs

    payload, cases, law, (clause,), _ = pairs._shared_credit_candidate(1)
    text = yaml.safe_dump(payload).replace(pairs._SHARED_CREDIT_CITATION, NZ)
    missing = "complete-source-unit:tests/exception-pair-missing"

    def findings(law, cases):
        issues = sc.analyze_complete_source_unit(
            text,
            law,
            corpus_citation_path=NZ,
            publisher_spans=marks_of(law),
            test_cases=cases,
            extract_numeric_occurrences=pairs.EXTRACT,
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues
        return [getattr(issue, "check", str(issue)) for issue in issues]

    law = f"See section 80KW. {clause}"
    assert findings(law, cases) == findings(spaced(law), cases)
    assert missing not in findings(law, cases)
    assert missing in findings(law, cases[:1])
