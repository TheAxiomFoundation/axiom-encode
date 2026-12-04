"""Review round 6 on the Taiwan reader: hidden characters and proof ownership."""

from __future__ import annotations

import functools
import unicodedata

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.taiwan_article_structure import taiwan_text_is_clean

STATUTE = "tw/statute/j0040051/10-1"
REGULATION = "tw/regulation/j0040062/9"


def _doc(*blocks: str) -> str:
    return "\n\n".join(blocks)


def _branches(source: str, citation: str = STATUTE):
    return sc.recognize_source_structure(source, corpus_citation_path=citation)


def _cited(text: str, source: str, citation: str = STATUTE):
    return sc._paths_from_source_reference(
        text,
        corpus_citation_path=citation,
        branches=_branches(source, citation),
        list_continuations=True,
    )


# --- Finding 1: hidden characters make the whole reading unproven -----------


@pytest.mark.parametrize(
    "item",
    [
        "二︀、乙。",  # variation selector (Mn)
        "2️⃣乙。",  # keycap: VS16 (Mn) and combining keycap (Me)
        "​二、乙。",  # leading zero-width space (Cf)
    ],
)
def test_the_reviewers_hidden_label_characters_leave_no_branches(item):
    source = _doc("主文：", "一、甲。", item, "次項。")

    assert _branches(source) == ()
    assert _cited("第10條之1第2項", source) == set()


@pytest.mark.parametrize(
    ("char", "category"),
    [
        ("́", "Mn"),  # combining acute accent
        ("ः", "Mc"),  # Devanagari visarga
        ("⃝", "Me"),  # combining enclosing circle
        ("‍", "Cf"),  # zero-width joiner
        ("﻿", "Cf"),  # byte order mark
        ("‮", "Cf"),  # right-to-left override
        ("­", "Cf"),  # soft hyphen
        ("\u0007", "Cc"),  # bell
        ("", "Co"),  # private use
        ("\U000e01f0", "Cn"),  # unassigned
    ],
)
def test_each_hidden_category_makes_the_text_unclean(char, category):
    assert unicodedata.category(char) == category
    source = _doc("主文：", "一、甲。", f"二、乙{char}。", "次項。")

    assert not taiwan_text_is_clean(source)
    assert _branches(source) == ()
    assert _cited(f"第10條之1第1項{char}", _doc("甲。", "乙。")) == set()


def test_a_surrogate_makes_the_text_unclean():
    text = "甲。\ud800"

    assert unicodedata.category("\ud800") == "Cs"
    assert not taiwan_text_is_clean(text)


def test_text_not_in_nfc_makes_the_reading_unproven():
    # U+F900 is a CJK compatibility ideograph; NFC maps it to U+8C48.
    source = _doc("主文。", "豈甲。")

    assert not unicodedata.is_normalized("NFC", source)
    assert _branches(source) == ()
    assert _cited("第10條之1第1項豈", _doc("甲。", "乙。")) == set()


def test_a_clean_text_with_line_feeds_reads_as_before():
    source = _doc("主文：", "一、甲。", "二、乙。", "次項。")

    assert taiwan_text_is_clean(source)
    assert [branch.path for branch in _branches(source)] == [
        ("1",),
        ("1", "1"),
        ("1", "2"),
        ("2",),
    ]


# --- Finding 2: proof ownership reads abbreviated items for a principal -----

SECOND = (
    "A person is eligible if the person is a resident and the person is a citizen。"
)
GATES_SOURCE = _doc("甲應報告。", SECOND)
GATES_MODULE = f"""\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: {STATUTE}
inputs:
- name: person_is_resident
  entity: Person
  dtype: Boolean
  period: Year
- name: person_is_citizen
  entity: Person
  dtype: Boolean
  period: Year
rules:
- name: person_eligible
  kind: derived
  entity: Person
  dtype: Judgment
  period: Year
  source: SOURCE
  metadata:
    proof:
      atoms:
      - path: versions[0].formula
        kind: condition
        source:
          corpus_citation_path: {STATUTE}
          excerpt: {SECOND}
  versions:
  - effective_from: '2025-01-01'
    formula: person_is_resident and person_is_citizen
"""


def _checks(source: str) -> set[str]:
    profile = vp._numeric_profile_for_citation_path(STATUTE)
    analysis = sc.analyze_complete_source_unit(
        GATES_MODULE.replace("SOURCE", source),
        GATES_SOURCE,
        corpus_citation_path=STATUTE,
        test_cases=[],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            vp.extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return {
        getattr(issue, "check", None) or str(issue)[:60] for issue in analysis.issues
    }


@pytest.mark.parametrize(
    "source", ["第10條之1第1項、第2項", "第10條之1第1項、第10條之1第2項"]
)
def test_an_abbreviated_citation_owns_its_proof_excerpt(source):
    assert _checks(source) == {"complete-source-unit:tests/no-suite"}


def test_proof_ownership_reads_continuations_only_for_a_taiwanese_principal():
    rule = {"kind": "parameter", "source": "第10條之1第1項、第2項"}
    branches = _branches(GATES_SOURCE)

    assert sc._rule_cited_source_paths(
        rule, branches=branches, corpus_citation_path=STATUTE
    ) == {("1",)}
    assert sc._rule_cited_source_paths(
        {**rule, "kind": "derived"}, branches=branches, corpus_citation_path=STATUTE
    ) == {("1",), ("2",)}
    us_rule = {"kind": "derived", "source": "us/statute/26/21(a), (b)"}
    us_source = "(a) The credit applies.\n(b) The limit applies."
    us_branches = sc.recognize_source_structure(
        us_source, corpus_citation_path="us/statute/26/21"
    )
    # Non-tw units keep main's reading (no list continuations here).
    assert sc._rule_cited_source_paths(
        us_rule, branches=us_branches, corpus_citation_path="us/statute/26/21"
    ) == sc._paths_from_source_reference(
        "us/statute/26/21(a), (b)", corpus_citation_path="us/statute/26/21"
    )


# --- Further: regulation instrument tokens ----------------------------------

REGULATION_SOURCE = _doc("申請人應申請。", "主管機關應審查。")


@pytest.mark.parametrize(
    ("text", "read"),
    [
        ("本辦法第9條第2項", True),
        ("本規程第9條第2項", True),
        ("本綱要第9條第2項", True),
        ("本法第9條第2項", False),
        ("本條例第9條第2項", False),
    ],
)
def test_a_regulation_reads_only_regulation_instrument_tokens(text, read):
    assert (_cited(text, REGULATION_SOURCE, REGULATION) == {("2",)}) is read


@pytest.mark.parametrize("control", ["\t", "\x1f", "\x0b", "\r"])
def test_a_control_character_the_grammar_would_skip_leaves_the_source_unread(control):
    # These controls count as white space for the separator grammar, so only
    # the clean-text rule keeps them from being read past.
    text = f"第10條之1第1項{control}、第10條之1第2項"

    assert _cited(text, GATES_SOURCE) == set()
    assert _cited("第10條之1第1項、第10條之1第2項", GATES_SOURCE) == {("1",), ("2",)}
