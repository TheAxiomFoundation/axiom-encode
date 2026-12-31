"""Reference numbers of the Maryland regulations leave numeric recall.

All source text is synthetic. Each form is one whole printed shape. Every
look-alike that states a value keeps its demand.
"""

from __future__ import annotations

import functools
import time

import pytest

from axiom_encode.harness import numeric_recall_maryland_regulations as forms
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
)
from tests.test_numeric_recall_structural_labels import _typed, _view

UNIT = "us-md/regulation/title-07/subtitle-93/chapter-97/regulation-20"
INVENTORY = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)
CHAPTER = forms.RULE_CHAPTER_REFERENCE
PARAGRAPH = forms.RULE_PARAGRAPH_REFERENCE
INSERTED = forms.RULE_INSERTED_PARAGRAPH


def _demanded(source: str, citation: str = UNIT) -> list[float]:
    """The demand of the legacy profile; both gates agree in each profile."""

    for profile in ("legacy", "en-US"):
        assert _typed(source, citation, profile) == set(
            _view(source, citation, profile)
        )
    return sorted(
        float(item.value)
        for item in sc.complete_source_numeric_recall_occurrences(
            source, corpus_citation_path=citation, extract_numeric_occurrences=INVENTORY
        )
    )


def _rules(source: str, citation: str = UNIT) -> set[str]:
    return {
        item.rule
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
    } & set(forms.MARYLAND_RULES)


def test_every_rule_is_registered():
    assert set(forms.MARYLAND_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)


REFERENCES = [
    (CHAPTER, "The income as told in Regulation .45 of this chapter."),
    (CHAPTER, "The home in Regulation .45, Schedule A, of this chapter asks."),
    (CHAPTER, "The income in Regulation .24A(1) of this chapter counts."),
    (CHAPTER, "The income in Regulation .24A-1 of this chapter counts."),
    (CHAPTER, "The income in Regulation .04B(12)(b)—(d) of this chapter counts."),
    (
        CHAPTER,
        "The income in Regulation .04B(2)(aa)(viii) and C of this chapter counts.",
    ),
    (CHAPTER, "The income in Regulations .14 and .15 of this chapter counts."),
    (CHAPTER, "The income in Regulations .14, .15B(3), or .16 of this chapter counts."),
    (CHAPTER, "The income in Regulations .14—.16 of this chapter counts."),
    (CHAPTER, "The income in Regulations .14–.16 of this chapter counts."),
    (CHAPTER, "The income in Regulations .14-.16 of this chapter counts."),
    (CHAPTER, "The income in Regulations .14 through .16 of this chapter counts."),
    (CHAPTER, "The income in Regulations .14, and .16 of this chapter counts."),
    (CHAPTER, "The income in Regulations .14 or .16 to .18 of this chapter counts."),
    (CHAPTER, "The income in Regulation\n.45\nof\nthis\nchapter counts."),
    (PARAGRAPH, "The income in §A(4) of this regulation counts."),
    (PARAGRAPH, "The income in § A(4) of this regulation counts."),
    (PARAGRAPH, "The income in §A(3)(d) of this regulation counts."),
    (PARAGRAPH, "The income in §A(1)—(3) of this regulation counts."),
    (PARAGRAPH, "The income in §§A(1) and B(12) of this regulation counts."),
    (PARAGRAPH, "The income in §B-1 of this regulation counts."),
    (PARAGRAPH, "In §A(4) of this regulation and §B(5) of this regulation it asks."),
    (PARAGRAPH, "The income in §A(1), (2), and (3) of this regulation counts."),
    (PARAGRAPH, "The income in §A(1)—(2)(b)(3) of this regulation counts."),
    (PARAGRAPH, "The income in §A(4)(iii) of this regulation counts."),
    (PARAGRAPH, "The income in §A(4)\nof\nthis\nregulation counts."),
    (CHAPTER, "The income in Regulation .45A(1)—(2)(b)(3) of this chapter counts."),
    (INSERTED, "B. It asks.\nB-1. It pays.\nB-2. It.\nB-3. Its Interview. It asks."),
    (INSERTED, "B. It asks.\nC. It pays.\nB-1. Its Interview. It asks."),
    (INSERTED, "A. It asks.\nB. It pays.\nB-1. Its Interview. It asks."),
    (INSERTED, "B. It asks.\nB-1. It pays.\nB-2. Its Interview. It asks."),
]


@pytest.mark.parametrize(("rule", "source"), REFERENCES)
def test_a_reference_leaves_recall(rule, source, monkeypatch):
    assert _demanded(source) == []
    assert _rules(source) == {rule}
    monkeypatch.setattr(labels, "maryland_regulation_spans", lambda *a, **k: ())
    assert _demanded(source) != []


@pytest.mark.parametrize(
    ("source", "kept"),
    [
        # Two numbers without a joining word are no list of references.
        ("See Regulation .45 .30 of this chapter.", [0.3, 0.45]),
        ("See §A(4) — (6) of this regulation.", [4]),
        ("See Regulation.45A(4) of this chapter.", [4]),
        ("See §  A(4) of this regulation.", [4]),
        ("See §A(4)(mild) of this regulation.", [4]),
        ("B. It asks.\nB-1: Homes ask.", [1]),
        ("b. It asks.\nb-1. Homes ask.", [1]),
        # The words that close the reference are not there.
        ("The rate in Regulation .45 of the income.", [0.45]),
        ("The rate under Regulation .45 of this chapters.", [0.45]),
        ("The rate is .45 of this chapter.", [0.45]),
        ("The SubRegulation .45 of this chapter.", [0.45]),
        ("The rate under regulation .45 of this chapter.", [0.45]),
        ("The members in §A(4) of this regulations ask.", [4]),
        ("The members in §A(4) of this chapter ask.", [4]),
        ("The members in A(4) of this regulation ask.", [4]),
        ("See Regulation .45 of that chapter.", [0.45]),
        ("See §A(4) of that regulation.", [4]),
        ("See §a(4) of this regulation.", [4]),
        # Another shape of number.
        ("See Regulation $45 of this chapter.", [45]),
        ("See §B-30 of this regulation.", [30]),
        ("See Regulation .45, Part A, of this chapter.", [0.45]),
        ("See Regulation .45 plus .30 of this chapter.", [0.3, 0.45]),
        ("See Regulation .5 of this chapter.", [0.5]),
        ("See Regulation .455 of this chapter.", [0.455]),
        ("See §A(4)(days) of this regulation.", [4]),
        ("See §A(400) of this regulation.", [400]),
        ("See §A(4 months) of this regulation.", [4]),
        ("See Regulation .45, 30 days of this chapter.", [0.45, 30]),
        ("See Regulation .45 and 30 of this chapter.", [0.45, 30]),
        ("See Regulation .45, Schedule 7, of this chapter.", [0.45]),
        ("See Regulation .45, Schedule A of this chapter.", [0.45]),
        ("See Regulation .45,.46 of this chapter.", [0.45, 0.46]),
        # A value beside a reference.
        ("In Regulation .45 of this chapter, 30 days are given.", [30]),
        ("In §A(4) of this regulation, 30 days are given.", [30]),
        ("Within 30 days of Regulation .45 of this chapter.", [30]),
        ("It pays $35 in Regulation .33 of this chapter.", [35]),
        # The same digits as a reference and as a value.
        ("In Regulation .45 of this chapter the rate is .45 of it.", [0.45]),
        ("In §A(4) of this regulation it has 4 months.", [4]),
        # A label that no label before it explains.
        ("A. It asks.\nB-1. Its Interview. It asks.", [1]),
        ("B. It asks.\nB-2. Its Interview. It asks.", [2]),
        ("B-1. Its Interview. It asks.\nB. It asks.", [1]),
        ("B. It asks.\nIt is B-1. Its Interview.", [1]),
        ("B. It asks.\nB-1 homes ask.", [1]),
        ("B. It asks.\nB-1. homes ask.", [1]),
        ("B. It asks.\nB-1 Homes ask.", [1]),
        ("B. It asks.\nB-1. 30 homes ask.", [1, 30]),
        ("B. It asks.\n B-1. Homes ask.", [1]),
        ("B. It asks.\nB-1.\nHomes ask.", [1]),
        ("B. It asks.\nB-12. Its Interview.", [12]),
        ("B. It asks.\nC-1. Its Interview.", [1]),
    ],
)
def test_a_value_keeps_its_demand(source, kept):
    assert _demanded(source) == kept


@pytest.mark.parametrize(
    "citation",
    [
        "us-zz/regulation/title-07/subtitle-93/chapter-97/regulation-20",
        "us-md/manual/dhs/snap/100-a/block-1",
        "us-md/statute/gle/1-101",
        "us-md/regulations/title-07",
        "us/us-md/regulation/title-07",
    ],
)
def test_other_paths_have_no_rule(citation):
    for _rule, source in REFERENCES:
        assert not _rules(source, citation)


@pytest.mark.parametrize(
    "part",
    [
        "Regulation .45",
        ", .45",
        "A(1)",
        "§A(1)—",
        "(1)",
        " and .45A(1)",
        "(i)",
        "(v), ",
        "A(1)(i), ",
        "(xviii)",
        "(ab)",
        "B. It\nB-1. It\n",
    ],
)
def test_a_long_text_is_read_in_time(part):
    for start_text in ("", "Regulations .45", "§A"):
        text = start_text + part * (200_000 // len(part))
        start = time.perf_counter()
        list(forms.maryland_regulation_spans(text, corpus_citation_path=UNIT))
        assert time.perf_counter() - start < 3


@pytest.mark.parametrize("mark", ["(i)", "(ii)", "(xi)", "(iii)"])
def test_a_mark_is_read_in_one_way_only(mark):
    """Two readings of one mark double the time with each mark of the text."""

    start = time.perf_counter()
    assert not _rules("See §A" + mark * 27 + " of the Act.")
    assert time.perf_counter() - start < 3
