"""The 80 of "section 80KW" is no German sentence in New Zealand law (#2879).

The sentence on section 80KW and its heading are the words that the issue quotes from
section ME 1 of the Income Tax Act 2007. The other laws and all modules are made up.
"""

import re

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.publisher_spans import parse_publisher_spans

NZ = "nz/statute/kites/section/8"
STRUCTURE = "complete-source-unit:structure/branch-unencoded"

OF_ACT = "of the Tax Administration Act 1994"
OVERRIDE = f"This section is overridden by section 80KW {OF_ACT}."
CREDIT = "The kite credit is the yearly credit (divided by 52)."
ME_1 = f"4\n{CREDIT}\nRelationship with section 80KW {OF_ACT}\n5\n{OVERRIDE}\n"
TELL = "A pilot must tell the Commissioner of a change under section 80KI or 80KL."
STOP = "The Commissioner must stop the kite credit after 7 days."
# As in section 80KF of that Act: nothing but the false sentence asks for (2).
TWO = f"1\n{TELL}\n2\n{STOP}\n"


def paths(text, citation=NZ):
    branches = sc.recognize_source_structure(text, corpus_citation_path=citation)
    return [(*branch.path, branch.start, branch.end) for branch in branches]


def check(law, quotes, *, formula="yearly_credit / weeks", citation=NZ, marked=True):
    """The findings on a module of two rules: a credit, and a duty with its days."""

    def rule(name, kind, dtype, text, excerpts):
        source = {"corpus_citation_path": citation}
        return {
            "name": name,
            "kind": kind,
            "entity": "Pilot",
            "dtype": dtype,
            "period": "Year",
            "source": citation,
            "versions": [{"effective_from": "2020-01-01", "formula": text}],
            "metadata": {
                "proof": {
                    "atoms": [
                        {
                            "path": "versions[0].formula",
                            "kind": "formula",
                            "source": {**source, "excerpt": excerpt},
                        }
                        for excerpt in excerpts
                    ]
                }
            },
        }

    rules = [
        rule("weeks", "parameter", "Integer", "52", [CREDIT]),
        rule("days", "parameter", "Integer", "7", [STOP] if STOP in quotes else []),
        rule("kite_credit", "derived", "Money", formula, quotes),
        rule("stops", "derived", "Judgment", "days_passed >= days", []),
    ]
    amount = {"yearly_credit / weeks": 10, "yearly_credit": 520}[formula]
    cases = [
        {
            "name": f"day {day}",
            "period": "2021",
            "input": {"yearly_credit": 520, "days_passed": day},
            "output": {
                "kite_credit": amount,
                "stops": "holds" if day >= 7 else "not_holds",
            },
        }
        for day in (6, 7, 8)
    ]
    labels = [
        [match.start(), match.end(), "label"]
        for match in re.finditer(r"^\d$", law, re.MULTILINE)
    ]
    marks = parse_publisher_spans(labels, body=law, citation_path=citation)
    analysis = sc.analyze_complete_source_unit(
        yaml.safe_dump({"format": "rulespec/v1", "rules": rules}),
        law,
        corpus_citation_path=citation,
        publisher_spans=marks if marked else None,
        test_cases=cases,
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return sorted({getattr(issue, "check", str(issue)) for issue in analysis.issues})


# --- the name -----------------------------------------------------------------


@pytest.mark.parametrize(
    "text", ["section 80KW", "sections 80KA to 80KW", "s 124ZG", OVERRIDE, ME_1, TWO]
)
def test_a_cited_label_is_no_german_sentence(text):
    named = [path for path in paths(text) if str(path[0]).startswith("satz-")]
    assert named == []
    # The text from there on keeps its place, so nothing goes unasked.
    assert [path[1:] for path in paths(text)] == [
        path[1:] for path in paths(text, "uk/statute/x/1")
    ]


def test_german_sentences_and_other_countries_read_as_before():
    german = "(1) 1Die Regel gilt.2EU-Bürger zahlen nichts nach § 80KW."
    for citation in ("de/statute/x/1", "at/statute/x/1", "ch/statute/x/1", ""):
        found = {path[:-2] for path in paths(german, citation)}
        assert {("1", "satz-1"), ("1", "satz-2")} <= found
    for citation in ("uk/statute/x/1", "ca/statute/x/1", "de/statute/x/1", ""):
        assert paths(OVERRIDE, citation)[0][0] == "satz-80"
    assert paths(OVERRIDE, "us/statute/26/1") == []
    # A sentence glued to its number stays one in New Zealand too.
    assert paths("6Accommodation costs are a sum.")[0][0] == "satz-6"


# --- the demand ---------------------------------------------------------------


@pytest.mark.parametrize("law", [ME_1, f"{CREDIT} {OVERRIDE}\n"])
def test_a_module_that_quotes_the_sentence_passes(law):
    assert check(law, [CREDIT, OVERRIDE]) == []
    assert check(law, [CREDIT, f"by section 80KW {OF_ACT}."]) == []
    # The one quote that main accepts still counts.
    assert check(law, [CREDIT, f"80KW {OF_ACT}."]) == []


@pytest.mark.parametrize("law", [ME_1, f"{CREDIT} {OVERRIDE}\n"])
def test_wrong_modules_stay_refused(law):
    # Says nothing of the sentence.
    assert check(law, [CREDIT]) == [STRUCTURE]
    # Stops before the label, so it doesn't say what overrides the section.
    assert STRUCTURE in check(f"{CREDIT} {OVERRIDE}\n", [CREDIT, "is overridden by"])
    # Leaves out the division.
    assert check(law, [CREDIT, OVERRIDE], formula="yearly_credit") == [
        "complete-source-unit:tests/formula-branch-unwitnessed"
    ]


def test_a_module_that_skips_a_later_subsection_stays_refused():
    for marked in (True, False):
        assert STRUCTURE not in check(TWO, [TELL, STOP], marked=marked)
        assert STRUCTURE in check(TWO, [TELL], marked=marked)
        # A label or a piece of a word is no word of the law.
        assert STRUCTURE in check(TWO, [f"{TELL} 2"], marked=marked)
        assert STRUCTURE in check(TWO, [f"{TELL} 2 Th"], marked=marked)
        assert STRUCTURE not in check(TWO, [f"{TELL} 2 The"], marked=marked)


def test_a_quote_that_the_law_prints_twice_meets_nothing():
    law = f"{CREDIT} {OVERRIDE} {OVERRIDE}\n"
    assert STRUCTURE in check(law, [CREDIT, OVERRIDE])
    assert STRUCTURE not in check(law, [CREDIT, f"{OVERRIDE} {OVERRIDE}"])


def test_the_finding_names_the_text():
    branch = sc.recognize_source_structure(OVERRIDE, corpus_citation_path=NZ)[0]
    assert branch.label == "text from `80KW` on"
    assert sc._branch_citation(NZ, branch) == f"{NZ} [source unit] [{branch.label}]"
    nested = sc.replace(branch, path=("1", "label-80"))
    assert sc._branch_citation(NZ, nested) == f"{NZ}(1) [Absatz 1] [{branch.label}]"
