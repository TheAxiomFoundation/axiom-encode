"""An amount of time or a percentage behind one citation and a comma is given back.

`Under § 273.2, 30 days after the notice` is the one form (#2386). Every other sentence
of #2945, #2386 and the reviews of this change reads as on main: its answers were
recorded there, at 8a28e7b7, in `answers_of_main.json`. Those tests pass on main and
guard what must not change. The sentences are made up or quoted from the issues.
"""

from __future__ import annotations

import ast
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from axiom_encode.harness import capital_gift_evidence
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.bound_capital_gift_operands import PARENT
from axiom_encode.harness.citation_amounts import set_amounts_apart
from tests.scaling import assert_linear_growth, lowest_work
from tests.test_numeric_recall_closed_forms import (
    INVENTORY,
    _demanded,
    _module,
    _parameter,
)

REGULATION = "us/regulation/7/273/9"
GERMAN = "de/statute/estg/66"
ANSWERS_OF_MAIN = json.loads(
    (
        Path(__file__).parent / "fixtures/citation_amounts/answers_of_main.json"
    ).read_text()
)


def _answers(source: str) -> dict[str, list[float]]:
    """What both gates ask for, and what the sentence is evidence for."""

    counted = sc.complete_source_numeric_recall_occurrences(
        source, corpus_citation_path=REGULATION, extract_numeric_occurrences=INVENTORY
    )
    return {
        "counted": sorted({occurrence.value for occurrence in counted}),
        "named": sorted(_demanded(source, REGULATION, _module())),
        "german": sorted(_demanded(source, GERMAN, _module())),
        "evidence": sorted(vp.extract_numbers_from_text(source)),
    }


@pytest.mark.parametrize("source", ANSWERS_OF_MAIN)
def test_control_every_other_sentence_of_the_reviews_reads_as_on_main(source):
    assert _answers(source) == ANSWERS_OF_MAIN[source]


@pytest.mark.parametrize(
    ("source", "amounts"),
    [
        # #2386, and the sentences of the reviews in this form.
        ("Under § 273.2, 30 days after the application date the agency acts.", [30]),
        (
            "Under 7 CFR § 273.2, 30 days after the application date the agency acts.",
            [30],
        ),
        ("Under 7 CFR 273.2, 30 days after the notice.", [30]),
        ("Under part 273, 30 days after the notice.", [30]),
        ("Under 45 CFR 98.21, 120 days after the notice.", [120]),
        ("Under 7 CFR 273.2, 180 days after the notice.", [180]),
        ("Under section 273.2, 30 calendar days after the notice.", [30]),
        # Every citation.
        ("Under chapter 51, 30 days after the notice.", [30]),
        ("§ 273.2, 30 days after the notice the agency acts.", [30]),
        ("7 CFR 273.2, 30 days after the notice the agency acts.", [30]),
        ("Under section 5, 90 calendar days after the notice.", [90]),
        ("Under Sec. 5, 90 calendar days after the notice.", [90]),
        ("Under § 5(b)(1), 30 days after the notice.", [30]),
        ("Under §5, 30 days after the notice.", [30]),
        ("Under 7 C.F.R. 273.2(a)(1), 30 days after the notice.", [30]),
        ("Under 42 U.S.C. § 1396a, 30 days after the notice.", [30]),
        ("Under 7 CFR part 273, 30 days after the notice.", [30]),
        ("Under § 26-2-108, 30 days after the notice.", [30]),
        ("Under 26 CFR 1.32-2, 30 days after the notice.", [30]),
        ("Under chapter 5 or chapter 7, 30 days after the notice.", [30]),
        # Every unit.
        ("Under chapter 51, 1 day after the notice.", [1]),
        ("Under chapter 51, 1 calendar day after the notice.", [1]),
        ("Under chapter 51, 10 business days after the notice.", [10]),
        ("Under chapter 51, 10 working days after the notice.", [10]),
        ("Under chapter 51, 12 months after the notice.", [12]),
        ("Under chapter 51, 2 years after the notice.", [2]),
        ("Under chapter 51, 100 hours of work are needed.", [100]),
        ("Under section 5, 1,000 hours of work are needed.", [1000]),
        ("Under chapter 51, 30 days or 60 days after the notice.", [30, 60]),
        ("Under 7 CFR 273.9, 60 percent of income is counted.", [0.6]),
        ("Under 7 CFR 273.9, 7.5% of income is counted.", [0.075]),
        ("Under § 273.9, 60 % of income is counted.", [0.6]),
        ("Under chapter 51, 7.5 percent of income is due.", [0.075]),
        ("Under § 273.9, 7.5 percent of income is due.", [0.075]),
        # A percentage of another clause does not count.
        ("Pay 5 percent. Under 7 CFR 273.9, 60 percent is due.", [0.05, 0.6]),
        ("Under 7 CFR 273.9, 60 percent is due; 5 percent is not.", [0.05, 0.6]),
        # The size of the numbers is not compared, so this wrong demand comes along.
        ("Under 29 CFR 785.11, 786 hours worked above 40 count.", [40, 786]),
    ],
)
def test_the_amount_behind_one_citation_and_a_comma_is_asked_for(source, amounts):
    assert _demanded(source, REGULATION) == set(amounts)
    naming = _module(
        *({**_parameter(str(a)), "name": f"amount_{i}"} for i, a in enumerate(amounts))
    )
    assert _demanded(source, REGULATION, naming) == set()
    # The sentence is evidence for it. For a rate, the reader counts both numbers.
    typed = vp.extract_typed_numeric_occurrences_from_text(source)
    assert set(amounts) <= {occurrence.value for occurrence in typed}
    assert set(amounts) <= set(_answers(source)["evidence"])


@pytest.mark.parametrize(
    ("source", "amounts"),
    [
        # Two citations or more, or a range.
        ("Under §§ 5, 30 days after the notice.", []),
        ("Under parts 206, 207 days before that count.", []),
        ("Under chapter 7, 12, 30 days after the notice.", []),
        ("Under chapter 7 and 11, 14 days after the notice.", []),
        ("Under chapter 7 to 11, 14 days after the notice.", []),
        ("Under 29 CFR 785.11-785.13, 40 hours are counted.", []),
        # No comma, or none with a blank.
        ("Under chapter 51 or 30 days after the notice.", []),
        ("Under chapter 51,30 days are allowed.", []),
        # Not at once a unit of the form.
        ("Under chapter 51, 30 to 45 days are allowed.", []),
        # Main has a reader of its own for weeks.
        ("Under chapter 51, 30 weeks are allowed.", [210]),
        ("Under chapter 51, 30 minutes are allowed.", []),
        ("Under chapter 51, 30 dollars are paid.", []),
        ("Under chapter 51, 30 persons enroll.", []),
        ("Under chapter 51, 30-day notices are sent.", []),
        ("Under chapter 51, 30\ndays after the notice.", []),
        ("Under 7 CFR 273.1, 285 Days of absence.", []),
        ("Under part 225, 226 day care homes need a license.", []),
        # A number with a point can be the next section.
        ("Under 7 CFR 273.2, 273.10 days before that do not count.", []),
        # At the start of a line these two words open a heading.
        ("Part 2, 12 months for claims under the 1996 Act and rules 7 and 8.", []),
        ("The rules.\n  Chapter 5, 30 days, §§ 6, 7 and 8 apply.", []),
        # Another name.
        ("Under 42 U.S.C. 1395, 30 days after the notice.", []),
        ("Under subsection 12, 30 days after the notice.", []),
        # No pattern reads `rule`, so main asks for the amount already.
        ("Under rule 5, 30 days after the notice.", [5, 30]),
        # Two percentages in the clause.
        ("Under 7 CFR 273.9, 10 percent, or 20 percent if single, is due.", [0.2]),
        ("The 5% of 7 CFR 273.9, 10 percent of income, is due.", [0.05]),
    ],
)
def test_control_every_other_form_reads_as_on_main(source, amounts):
    assert _demanded(source, REGULATION) == set(amounts)


def test_only_the_citation_leaves_the_text():
    source = "Under chapter 51, 30 days; see §§ 5, 30 days."
    apart = "Under           ; 30 days; see §§ 5, 30 days."
    assert set_amounts_apart(source) == apart


def test_the_amount_keeps_its_place_in_the_source():
    source = "Under § 5, 30 days."
    source_map = sc._NumericRecallSourceMap(list(range(len(source))))
    text = sc.authoritative_numeric_recall_text(
        source, _source_map=source_map, _amounts_after_citations=True
    )
    start = text.index("30")
    assert source_map.source_span(start, start + 2) == (11, 13)
    (occurrence,) = vp.extract_typed_numeric_occurrences_from_text(source)
    assert (occurrence.start, occurrence.end, occurrence.raw) == (11, 13, "30")


def test_the_form_needs_a_blank_behind_the_comma():
    # `51,30` can be a decimal.
    source = "Under chapter 51,30 days are allowed."
    assert set_amounts_apart(source) == source


def test_the_reader_of_titles_reads_the_same_text():
    source = "Under 7 CFR § 273.2 and part 5, 30 days are allowed."
    assert _demanded(source, REGULATION) == {30}


def test_the_reader_of_capital_gifts_rebuilds_the_same_text():
    text = "5202 is the year under § 5, 30 days."
    first = "disposition_year"
    records = [
        SimpleNamespace(role=role, span=(0 if role == first else 1000, 0))
        for role, *_rest in capital_gift_evidence._NUMERIC_SOURCE_ROLES
    ]
    context = SimpleNamespace(
        live=lambda: True, source=SimpleNamespace(source=text, records=records)
    )
    recall = sc.authoritative_numeric_recall_text(
        text, corpus_citation_path=PARENT, _amounts_after_citations=True
    )
    year, _wait = INVENTORY(recall)
    owner = capital_gift_evidence.CapitalGiftEvidence.numeric_owner
    assert owner(context, year, recall_text=recall) == (first, 0, 4, "5202")


@pytest.mark.parametrize("citation", ["§ 273.2", "7 CFR 273.2", "7 CFR § 273.2"])
@pytest.mark.parametrize(
    "before",
    [
        "paragraph (a) of",
        "paragraph (b)(1) of",
        "subparagraph (A) of",
        "paragraph (a) in",
        "paragraph (c) and",
        "paragraph (a) or",
        "sections 4, 5, and",
    ],
)
def test_words_before_the_citation_leave_the_gates_and_the_evidence_alike(
    before, citation
):
    source = f"Under {before} {citation}, 30 days after the notice the claim lapses."
    answers = _answers(source)
    assert 30 in answers["evidence"]
    assert 30 in answers["counted"] and 30 in answers["named"]


def test_control_the_text_for_every_other_reader_is_that_of_main():
    source = "Under § 273.2, 30 days, and under section 5, 90 calendar days."
    assert sc.authoritative_numeric_recall_text(source) == (
        "Under  days, and under  calendar days."
    )


CITATIONS = ["§ 273.2", "7 CFR 273.2", "chapter 51"]


@pytest.mark.parametrize("citation", CITATIONS)
@pytest.mark.parametrize(
    "source",
    [
        "Under {}, 30 days after the notice, the credit is 5 percent of income.",
        "The credit is 5 percent of income under {}, 30 days after filing.",
        "The credit is 5 percent of income and is paid under {}, 30 days later.",
    ],
)
def test_control_the_amount_is_no_part_of_the_computation(source, citation):
    credit = {
        "name": "credit",
        "kind": "derived",
        "entity": "TaxUnit",
        "source": REGULATION,
        "period": "Year",
        "dtype": "Money",
        "versions": [{"effective_from": "2020-01-01", "formula": "income * rate"}],
    }
    module = _module(
        {**_parameter("0.05"), "name": "rate", "dtype": "Rate", "source": REGULATION},
        {**_parameter("30"), "name": "wait", "dtype": "Integer", "source": REGULATION},
        credit,
    )
    issues = sc.analyze_complete_source_unit(
        module,
        source.format(citation),
        corpus_citation_path=REGULATION,
        test_cases=[
            {"period": "2024", "input": {"income": 5000}, "output": {"credit": 250}}
        ],
        extract_numeric_occurrences=INVENTORY,
        # As the pipeline calls it.
        extract_numeric_grounding_occurrences=partial(
            vp.extract_typed_numeric_occurrences_from_text,
            amounts_after_citations=False,
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues
    assert [str(issue) for issue in issues] == []


@pytest.mark.parametrize(
    "path",
    [
        "src/axiom_encode/harness/validator_pipeline.py",
        "src/axiom_encode/harness/encodebench_check_cases.py",
        "scripts/replay_us_failure_bundles.py",
    ],
)
def test_each_caller_keeps_the_amount_from_the_computation_readers(path):
    tree = ast.parse((Path(__file__).parents[1] / path).read_text())
    partials = [
        {keyword.arg: ast.unparse(keyword.value) for keyword in call.keywords}
        for call in ast.walk(tree)
        if isinstance(call, ast.Call)
        and call.args
        and ast.unparse(call.func) == "functools.partial"
        and ast.unparse(call.args[0]).endswith(
            "extract_typed_numeric_occurrences_from_text"
        )
    ]
    assert [found["amounts_after_citations"] for found in partials] == ["False"]


@pytest.mark.parametrize("citation", CITATIONS)
@pytest.mark.parametrize(
    ("source", "limits"),
    [
        (
            "The credit is 5 percent of income up to $10,000 and, under {}, 60 months "
            "later, is repaid.",
            [10000],
        ),
        (
            "The credit is 5 percent of income if income is not more than $10,000 and, "
            "under {}, 60 months have passed.",
            [10000],
        ),
    ],
)
def test_control_the_amount_is_no_limit(source, limits, citation):
    text = source.format(citation)
    branch = sc.SourceStructureBranch((), "source-unit", "", text, 0, len(text))
    found = sc._source_boundary_obligations(
        (branch,),
        extract_numeric_occurrences=INVENTORY,
        source_text=text,
        corpus_citation_path=REGULATION,
    )
    assert [occurrence.value for _branch, occurrence in found] == limits


@pytest.mark.parametrize(
    "text",
    [
        lambda run: "chapter 5" + " and 6" * run,
        lambda run: "chapter 5" + "(a)" * run + ", 6 days",
        lambda run: "chapter 5," + " " * run + "x",
        lambda run: "7 CFR 1" + "-1" * run,
        lambda run: "7 CFR 1, 5 percent " + "word " * run,
    ],
)
def test_a_long_citation_stays_linear(text):
    def work(size: int):
        source = text(size)
        return lowest_work(lambda: set_amounts_apart(source), lambda left: left)

    assert_linear_growth(work(500), work(8_000), input_ratio=16)


def test_many_percentages_behind_citations_stay_linear():
    def work(size: int):
        source = "7 CFR 1, 5 percent. Pay. " * size
        return lowest_work(lambda: set_amounts_apart(source), lambda left: left)

    assert_linear_growth(work(100), work(1_600), input_ratio=16)
