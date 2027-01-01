"""Reference numbers of the Hawaii human services rules leave numeric recall.

All source text is synthetic. Each form is one whole printed shape. Every
look-alike that states a value keeps its demand.
"""

from __future__ import annotations

import functools
import time

import pytest

from axiom_encode.harness import numeric_recall_hawaii_rules as forms
from axiom_encode.harness import numeric_recall_structural_labels as labels
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
)
from tests.test_numeric_recall_structural_labels import _typed, _view

RULES = "us-hi/regulation/har/17"
PAGE = f"{RULES}/963/page-54"
POINT = f"{RULES}/984-1/page-26"
BLOCK = f"{RULES}/963/block-2"
HEAD = "§17-963-87 963-54"
INVENTORY = functools.partial(
    extract_typed_numeric_inventory_occurrences_from_text, profile="legacy"
)


def _demanded(source: str, citation: str = PAGE) -> list[float]:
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


def _rules(source: str, citation: str = PAGE) -> set[str]:
    return {
        item.rule
        for item in labels.structural_label_discharges(
            source, corpus_citation_path=citation
        )
    } & set(forms.HAWAII_RULES)


def test_every_rule_is_registered():
    assert set(forms.HAWAII_RULES) <= set(labels.STRUCTURAL_LABEL_RULES)


REFERENCES = [
    (forms.RULE_PAGE_HEAD, f"{HEAD} the household asks.", PAGE),
    (forms.RULE_PAGE_HEAD, "§17-963-87\n\n963-54\nThe household asks.", PAGE),
    (forms.RULE_PAGE_HEAD, "§17-963-87.5 963-54 The household asks.", PAGE),
    (forms.RULE_PAGE_HEAD, "§17-984.1-39\n\n984.1-26 The household asks.", POINT),
    (forms.RULE_PAGE_HEAD, HEAD, PAGE),
    (forms.RULE_TITLE_CHAPTER, "As told in chapter 17-947, it asks.", BLOCK),
    (forms.RULE_TITLE_CHAPTER, "As told in chapter 17- 947. It asks.", BLOCK),
    (forms.RULE_TITLE_CHAPTER, "The rule is Chapter 17-1947.", BLOCK),
    (forms.RULE_TITLE_CHAPTER, "See chapters 17-994.1 and 17-998.2 and ask.", BLOCK),
    (forms.RULE_TITLE_CHAPTER, "See chapters 17-994, 17-995, or 17-998.", BLOCK),
    (forms.RULE_SUBCHAPTER, "See the rules of subchapter 5, and ask.", BLOCK),
    (forms.RULE_SUBCHAPTER, "See the rules (in subchapter 5) and ask.", BLOCK),
    (forms.RULE_SUBCHAPTER, "See the rules of subchapter 12; ask.", BLOCK),
    (forms.RULE_SUBCHAPTER, "See subchapter 12 of chapter 17-963 and ask.", BLOCK),
    (forms.RULE_SUBCHAPTER, "It ends.\n\nSUBCHAPTER 4\n\nSPECIAL RULES", BLOCK),
    (forms.RULE_SUBCHAPTER, "SUBCHAPTER 14 \nSPECIAL RULES\nThe home asks.", BLOCK),
    (forms.RULE_RESERVED_RANGE, "§§17-948-8 to 17-948-11 (Reserved).", BLOCK),
    (forms.RULE_RESERVED_RANGE, "§§17-948-108 to 17-948-1011 (Reserved).", BLOCK),
    (forms.RULE_RESERVED_RANGE, "§§ 17-984.1-8 to 17-984.1-11 (Reserved).", BLOCK),
]


@pytest.mark.parametrize(("rule", "source", "citation"), REFERENCES)
def test_a_reference_leaves_recall(rule, source, citation, monkeypatch):
    assert _demanded(source, citation) == []
    assert rule in _rules(source, citation)
    monkeypatch.setattr(labels, "hawaii_rule_spans", lambda *a, **k: ())
    assert _demanded(source, citation) != []


@pytest.mark.parametrize(
    ("source", "citation", "kept"),
    [
        # The page head repeats the path. Another chapter or page is no head.
        ("§17-964-87 964-54 It asks.", PAGE, [54, 964]),
        ("§17-964-87 963-54 It asks.", PAGE, [54, 963]),
        ("§17-963-87 964-54 It asks.", PAGE, [54, 964]),
        ("§17-963-87 963-55 It asks.", PAGE, [55, 963]),
        (HEAD, BLOCK, [54, 963]),
        (f"{HEAD} It asks.", PAGE + "/x", [54, 963]),
        (f"{HEAD} It asks.", f"{RULES}/a/963/page-54", [54, 963]),
        ("§18-963-87 963-54 It asks.", PAGE, [54, 963]),
        ("§17-984-39 984-26 It asks.", POINT, [26, 984]),
        # The pair of the head at another place.
        ("It asks for 963-54 of them.", PAGE, [54, 963]),
        (f"It asks. {HEAD} It asks.", PAGE, [54, 963]),
        ("963-54 of them ask.", PAGE, [54, 963]),
        ("§17-963-87\n\n\n\n\n\n\n963-54 It asks.", PAGE, [54, 963]),
        ("§17-963-87 963-54% of it.", PAGE, [0.54, 963]),
        # A pair that is no chapter.
        ("It pays 17-947 dollars.", BLOCK, [17, 947]),
        ("They are 17-24 years of age.", BLOCK, [17, 24]),
        ("It is a household of 17-20 members.", BLOCK, [17, 20]),
        ("In chapter 17-24 of them ask.", BLOCK, [17, 24]),
        ("In chapter 17-947 dollars are paid.", BLOCK, [17, 947]),
        ("In chapter 17-947 members ask.", BLOCK, [17, 947]),
        ("In chapter 17-947 3 ask.", BLOCK, [3, 17, 947]),
        ("In chapter 17-947% of them.", BLOCK, [9.47, 17]),
        ("In chapter 18-947 it asks.", BLOCK, [18, 947]),
        ("In chapter 17-947-12 it asks.", BLOCK, [12, 17, 947]),
        ("In chapter 17-94712 it asks.", BLOCK, [17, 94712]),
        ("In chapter 17-947a it asks.", BLOCK, [17]),
        ("In chapter 17-947-a it asks.", BLOCK, [17, 947]),
        ("In chapter 17-947,500 it asks.", BLOCK, [17, 947500]),
        ("In chapter 17-947/12 it asks.", BLOCK, [12, 17, 947]),
        ("In the superchapter 17-947 it asks.", BLOCK, [17, 947]),
        ("In chapter 17-947 a month is paid.", BLOCK, [17, 947]),
        ("It is in chapter 17-0947, it asks.", BLOCK, [17, 947]),
        ("The limit is in chapter 17-\n947 of them ask.", BLOCK, [947]),
        ("The limit is in chapter 17-  947 of them.", BLOCK, [947]),
        ("It is in chapter\n\n\n\n17-947, it asks.", BLOCK, [17, 947]),
        ("It is in chapter17-947, it asks.", BLOCK, [947]),
        # A value beside a reference.
        ("Under chapter 17-947 allow 30 days.", BLOCK, [30]),
        ("See subchapter 5, 10 days after the notice.", BLOCK, [10]),
        ("See chapters 17-994.1 and 12 months.", BLOCK, [12]),
        ("See chapters 17-994.1 and 17-998 members.", BLOCK, [17, 998]),
        ("See chapters 17-994, 200 of them.", BLOCK, [200]),
        ("See subchapter 3 or 4 members.", BLOCK, [3, 4]),
        ("See subchapter 3 members.", BLOCK, [3]),
        ("See subchapter 3.5 of it.", BLOCK, [3.5]),
        ("See subchapter 3 of chapter 18.", BLOCK, [3]),
        ("A supersubchapter 3, it is.", BLOCK, [3]),
        ("A SUPERSUBCHAPTER 4\n\nSPECIAL RULES", BLOCK, [4]),
        ("SUBCHAPTER 4 members ask.", BLOCK, [4]),
        ("SUBCHAPTER 4\n\nmembers ask.", BLOCK, [4]),
        ("SUBCHAPTER 4\n\n30 days", BLOCK, [4, 30]),
        ("SUBCHAPTER 4\nUP TO DATE", BLOCK, [4]),
        ("SUBCHAPTER 4 DAYS AFTER THE NOTICE", BLOCK, [4]),
        ("SUBCHAPTER 30\nDAYS after the notice", BLOCK, [30]),
        ("SUBCHAPTER 4\n\n\n\n\nSPECIAL RULES", BLOCK, [4]),
        ("SUBCHAPTER 150\nSPECIAL RULES", BLOCK, [150]),
        ("SUBCHAPTER\n4\nSPECIAL RULES", BLOCK, [4]),
        ("Subchapter 4\nSPECIAL RULES", BLOCK, [4]),
        ("See subchapter 150, and ask.", BLOCK, [150]),
        ("See Subchapter 5, and ask.", BLOCK, [5]),
        ("See subchapter 5: ask.", BLOCK, [5]),
        ("See subchapter 05, and ask.", BLOCK, [5]),
        ("SUBCHAPTER 07\nSPECIAL RULES", BLOCK, [7]),
        ("SUBCHAPTER 4\n\nTHe members ask.", BLOCK, [4]),
        ("See subchapter 3,500 of them.", BLOCK, [3500]),
        ("See subchapter 3;5 of them.", BLOCK, [3]),
        ("§§17-948-8 to 17-948-11 (Reserved). 12 months", BLOCK, [12]),
        ("§§17-948-8 to 17-948-11 of them.", BLOCK, [11, 17, 948]),
        ("§§17-948-8 to 17-949-11 (Reserved).", BLOCK, [11, 17, 949]),
        ("§§17-948-8 to 17-948-8 (Reserved).", BLOCK, [8, 17, 948]),
        ("§§17-948-18 to 17-948-11 (Reserved).", BLOCK, [11, 17, 948]),
        ("§17-948-8 to 17-948-11 (Reserved).", BLOCK, [11, 17, 948]),
        ("§§17-948-8 to 18-948-11 (Reserved).", BLOCK, [11, 18, 948]),
        ("§§17-948-8 and 17-948-11 (Reserved).", BLOCK, [11, 17, 948]),
        # The same digits as a reference and as a value.
        (f"{HEAD} It pays 963 dollars in 54 days.", PAGE, [54, 963]),
        ("See chapter 17-947. It pays $947 at 17 years.", BLOCK, [17, 947]),
        ("See subchapter 5. It has 5 days.", BLOCK, [5]),
    ],
)
def test_a_value_keeps_its_demand(source, citation, kept):
    assert _demanded(source, citation) == kept


def test_a_section_without_a_short_number_is_not_this_form():
    long = "9" * 5000
    for text in (
        f"§§17-948-{long} to 17-948-11 (Reserved).",
        f"§§17-948-8 to 17-948-{long} (Reserved).",
        "§§17-948- to 17-948-11 (Reserved).",
        "§§17-948-8 to 17-948- (Reserved).",
    ):
        assert not list(forms.hawaii_rule_spans(text, corpus_citation_path=BLOCK))


def test_a_chapter_without_the_second_number_is_not_this_form():
    assert not _rules("See chapter 17 and 24 months.", BLOCK)


@pytest.mark.parametrize(
    "prefix",
    ["us-zz/regulation/har/17", "us-hi/regulation/har/12", "us-hi/guidance/har/17"],
)
def test_other_paths_have_no_rule(prefix):
    for _rule, source, citation in REFERENCES:
        assert not _rules(source, citation.replace(RULES, prefix))


@pytest.mark.parametrize(
    "part",
    ["chapter 17-947, ", "17-947 and ", "§§17-948-8 to ", "subchapter ", "§17-9", "\n"],
)
def test_a_long_text_is_read_in_time(part):
    text = "chapters 17-947" + part * (200_000 // len(part))
    start = time.perf_counter()
    list(forms.hawaii_rule_spans(text, corpus_citation_path=PAGE))
    assert time.perf_counter() - start < 3
