"""In a marked New Zealand row, "section 80KW" reads like "section 80 KW" (#2879).

The sentence on section 80KW is the one that the issue quotes from section ME 1 of
the Income Tax Act 2007. The other laws and all modules are made up.
"""

import re

import pytest
import yaml

from axiom_encode.checks import advisory_check_ids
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
        for match in re.finditer(r"^(?:\d[A-Z]*|[a-z])$", law, re.MULTILINE)
    ]
    return parse_publisher_spans(labels, body=law, citation_path=citation)


def check(
    law,
    quotes,
    *,
    credit="yearly_credit / weeks",
    levy="yearly_wages / months",
    marked=True,
    citation=NZ,
):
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
        rule("kite_credit", "derived", "Money", credit, quotes),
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
        text = re.sub(r"\d+:\d+|character \d+", "", spaced(str(issue)))
        return getattr(issue, "check", None), text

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
    # Two spaces, a line break, and both with a no-break space.
    ("See section  80KW.", True),
    ("See section\n80KW.", True),
    ("See section \u00a0\n 80KW.", True),
    ("See sections 80KA to 80KW.", False),
    ("See sections 80KA(1)\u00a0to\u00a080KW.", False),
    ("See sections 80KA,\n80KB  or\n80KC, and\n80KW.", False),
    ("See sections 5, 80KA(1), and 80KW(2)(a).", False),
    ("See sections 80KA(a) and 80KW.", False),
    ("See sections 5(1) and (2), and 80KW.", False),
    ("See s 80KW.", False),
    ("See ss 80KA and\n80KW.", False),
    # A list ends at its last reference, however long it is.
    (f"See sections {', '.join(['80KA(1)'] * 60)}, and 80KW.", False),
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


ROUNDED = "The kite credit under section 80KW is rounded up to the nearest dollar."
NIL = "If section 80KW applies, the kite credit is nil."


@pytest.mark.parametrize(
    "sentence, credit, expected",
    [
        (
            ROUNDED,
            "yearly_credit / weeks",
            {"tests/formula-branch-unwitnessed", "tests/rounding-formula-absent"},
        ),
        (
            ROUNDED,
            "ceil(yearly_credit / weeks)",
            {"tests/formula-branch-unwitnessed", "tests/rounding-unwitnessed"},
        ),
        (NIL, "yearly_credit / weeks", {"tests/exception-pair-missing"}),
        # Before, this one also got `formula-output/control-without-output`.
        (
            f"{ROUNDED} {NIL}",
            "yearly_credit / weeks",
            {
                "tests/formula-branch-unwitnessed",
                "tests/exception-pair-missing",
                "tests/rounding-formula-absent",
            },
        ),
    ],
)
def test_no_check_cuts_a_clause_at_the_reference(sentence, credit, expected):
    law = f"1\n{CREDIT}\n{sentence}\n"
    findings = same_with_a_space(law, [CREDIT, sentence], credit=credit, levy="")
    assert set(findings) == {f"complete-source-unit:{name}" for name in expected}


def test_the_overriding_sentence_can_be_quoted_as_it_stands():
    law = f"1\n{CREDIT}\nRelationship with section 80KW {OF_ACT}\n2\n{OVERRIDE}\n"
    assert same_with_a_space(law, [CREDIT, OVERRIDE], levy="") == []
    assert same_with_a_space(law, [CREDIT], levy="") == [STRUCTURE]


NO_OUTPUT = "complete-source-unit:formula-output/branch-without-output"
UNREAD = "complete-source-unit:structure/marked-labels-unread"
WRAPPED = f"This section is overridden by section 80KW of\n{OF_ACT[3:]}."


@pytest.mark.parametrize(
    "law, quotes, outline, no_outline",
    [
        # One word of (2) is no computation of (2).
        (
            f"{CREDIT}\nSee section 80KW.\n2\nThe levy is wages divided by 52.\n",
            [CREDIT, "See section 80KW.\n2\nThe"],
            [NO_OUTPUT],
            [NO_OUTPUT],
        ),
        # A line break inside the reference.
        (f"{CREDIT}\n{WRAPPED}\n2\n{REPORT}\n", [CREDIT, WRAPPED], [STRUCTURE], []),
        # Subsection 3 is missing.
        (
            f"{CREDIT}\nSee section 80KW.\n2\nThe pilot must register.\n3\n{REPORT}\n",
            [CREDIT, "See section 80KW.\n2\nThe pilot must register."],
            [STRUCTURE],
            [UNREAD],
        ),
    ],
)
def test_the_wrong_modules_of_the_review(law, quotes, outline, no_outline):
    """Refused if the marks form an outline.

    Without the label "1" they form none. Then nothing asks for the later law, as
    with "80 KW", and at most the advisory finding says that the labels are unread.
    """

    assert same_with_a_space(f"1\n{law}", quotes, levy="") == outline
    assert same_with_a_space(law, quotes, levy="") == no_outline
    assert {UNREAD, STRUCTURE, NO_OUTPUT} & set(advisory_check_ids()) == {UNREAD}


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
        # The "s" of another word is no "s" for section.
        ("The pilot's 25KW motor hums.", ["Satz 25"]),
        ("The pilot\u2019s 25KW motor hums.", ["Satz 25"]),
        ("The pilots 25KW motor hums.", ["Satz 25"]),
        ("The p\u0101s 25KW motor hums.", ["Satz 25"]),
        ("The pa\u0304s 25KW motor hums.", ["Satz 25"]),
        ("After 5s 25KW motors hum.", ["Satz 25"]),
        ("See subsection 80KW.", ["Satz 80"]),
        ("See section 80KWh.", ["Satz 80"]),
        ("Under section 8 a 25KW motor hums.", ["Satz 25"]),
        ("See section 8 \u2013 25KW motors hum.", ["Satz 25"]),
        # A label of the publisher is neither the word nor the number.
        ("r\nPay.\ns\n25KW motors hum.", ["Satz 25"]),
        ("Pay under this section\n2AB\nStop.", ["Satz 2"]),
        ("See Form 80KW.", ["Satz 80"]),
        ("Under section 6Accommodation costs count.", ["Satz 6"]),
        ("Pay under section 80KW. Satz 2: Stop.", ["Satz 2"]),
        ("See sections 80KA, 80KB or 80KC(1) and 80KW.", []),
        ("See sections 80KA\u201380KB, 80KD-80KF, or 80KW.", []),
        ("See section 5(2AB).", []),
        ("1Section 80KW applies.", ["Satz 1"]),
        # The number stands in the second paragraph of the text.
        ("(1) Pay.\n(2) See section 80KW.", ["(1)", "(2)"]),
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
        (f"1\n{CREDIT}\nThe pilot's 25KW motor must be inspected.", []),
        (f"1\n{CREDIT}\nThe pilot\u2019s 25KW motor must be inspected.", []),
    ):
        findings = check(law, [CREDIT, *quotes], levy="")
        assert [getattr(issue, "check", "") for issue in findings] == [STRUCTURE]


@pytest.mark.parametrize(
    "sentence",
    ["The pilot's 25KW motor must be inspected.", "Pay under subsection 2AB."],
)
def test_main_s_own_rule_for_an_outline_stays(sentence):
    # The parts of the outline ask for these words, so the sentence doesn't.
    law = f"1\n{CREDIT}\n{sentence}\n2\n{REPORT}\n"
    assert check(law, [CREDIT, sentence, REPORT], levy="") == ()
    assert check(law, [CREDIT, REPORT], levy="") == ()
    findings = check(law, [CREDIT, sentence], levy="")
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
        # Marks count for New Zealand only, also if a caller hands them over.
        for marked in (False, True):
            assert labels(german, marked=marked, citation=citation) == [
                "(1)",
                "Satz 1",
                "Satz 2",
                "Satz 80",
            ]
    findings = check(law, [CREDIT, OVERRIDE], levy="", citation="uk/statute/kites/8")
    assert STRUCTURE in [getattr(issue, "check", "") for issue in findings]


@pytest.mark.parametrize("in_a_row", [False, True])
@pytest.mark.parametrize("mark", [False, True])
def test_a_pair_for_an_alternative_behind_a_reference_counts(in_a_row, mark):
    from tests import test_source_completeness_max_witnesses as pairs

    payload, cases, law, (clause,), _ = pairs._shared_credit_candidate(1)
    text = yaml.safe_dump(payload).replace(pairs._SHARED_CREDIT_CITATION, NZ)
    missing = "complete-source-unit:tests/exception-pair-missing"
    if in_a_row:
        cases = [
            {
                **case,
                "input": {},
                "tables": {"TaxUnit": [case["input"]]},
                "output": {name: [value] for name, value in case["output"].items()},
            }
            for case in cases
        ]

    def findings(law, cases):
        labels = [[12, law.index("KW") + 2, "intref"]] if mark else []
        issues = sc.analyze_complete_source_unit(
            text,
            law,
            corpus_citation_path=NZ,
            publisher_spans=parse_publisher_spans(labels, body=law, citation_path=NZ),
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
