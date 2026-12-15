"""Review round 7: a positive character allow-list for Taiwanese text."""

from __future__ import annotations

import random

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.taiwan_article_structure import (
    _ALLOWED_RANGES,
    taiwan_text_is_clean,
)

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


@pytest.mark.parametrize("filler", ["ㅤ", "ᅟ", "ᅠ", "ﾠ"])
def test_hangul_fillers_leave_no_branches_and_bind_no_citation(filler):
    source = _doc("主文：", "一、甲。", f"{filler}二、乙。", "次項。")

    assert not taiwan_text_is_clean(source)
    assert _branches(source) == ()
    assert _cited("第10條之1第2項", source) == set()
    assert _cited(f"第10條之1第1項{filler}", _doc("甲。", "乙。")) == set()


@pytest.mark.parametrize(
    "item",
    ["二︀、乙。", "2️⃣乙。", "​二、乙。", "二­、乙。"],
)
def test_earlier_hidden_character_inputs_still_leave_no_branches(item):
    assert _branches(_doc("主文：", "一、甲。", item, "次項。")) == ()


def _outside_allow_list(count: int, seed: int) -> list[str]:
    generator = random.Random(seed)
    sample: list[str] = []
    while len(sample) < count:
        code = generator.randrange(0x80, 0x110000)
        if 0xD800 <= code <= 0xDFFF:
            continue
        if any(low <= code <= high for low, high in _ALLOWED_RANGES):
            continue
        sample.append(chr(code))
    return sample


@pytest.mark.parametrize("char", _outside_allow_list(50, seed=20261201))
def test_any_code_point_outside_the_allow_list_makes_the_reading_unproven(char):
    source = _doc("甲應納稅。", f"乙{char}免稅。")

    assert not taiwan_text_is_clean(source)
    assert _branches(source) == ()


def test_the_corpus_character_inventory_is_allowed():
    # Every distinct non-ideograph character of the 110 local `tw` corpus rows,
    # plus a sample of their ideographs.
    inventory = (
        "\n ,-.012346BCDEILMNPRSTUabcdefghiklmnopqrstuvwy"
        "、。〔〕（），／：；"
        "為優化產業結構達成智慧升級轉型並鼓勵多元創新應用第條項款目"
    )

    assert taiwan_text_is_clean(inventory)
    article = _doc(
        "公司得選擇下列方式之一抵減：",
        "一、於支出金額百分之五限度內抵減。",
        "二、於支出金額百分之三〔限度〕內抵減。",
        "第一項所稱智慧機械（含測試所需），指運用機器人／數位化之技術；其餘從之。",
    )
    assert [branch.path for branch in _branches(article)] == [
        ("1",),
        ("1", "1"),
        ("1", "2"),
        ("2",),
    ]


@pytest.mark.parametrize(
    ("citation", "text", "read"),
    [
        *(
            (REGULATION, f"{token}第9條第2項", False)
            for token in ("本法", "本條例", "本律", "本通則")
        ),
        *(
            (REGULATION, f"{token}第9條第2項", True)
            for token in (
                "本規程",
                "本規則",
                "本細則",
                "本辦法",
                "本綱要",
                "本標準",
                "本準則",
            )
        ),
        *(
            (STATUTE, f"{token}第10條之1第2項", False)
            for token in ("本辦法", "本規則", "本綱要", "本規程")
        ),
        *(
            (STATUTE, f"{token}第10條之1第2項", True)
            for token in ("本法", "本條例", "本律", "本通則")
        ),
    ],
)
def test_instrument_tokens_follow_the_document_class(citation, text, read):
    source = _doc("申請人應申請。", "主管機關應審查。")

    assert (_cited(text, source, citation) == {("2",)}) is read


# The declared ranges, written out independently of `_ALLOWED_RANGES`.
DECLARED_EDGES = [
    *((code, True) for code in (0x0A, 0x20, 0x7E, 0x3000, 0x3001, 0x3002)),
    *((code, True) for code in (0x3008, 0x3011, 0x3014, 0x3015, 0x3400, 0x4DBF)),
    *((code, True) for code in (0x4E00, 0x9FFF, 0xFF01, 0xFF5E)),
    *((code, False) for code in (0x09, 0x0B, 0x1F, 0x7F, 0x2FFF, 0x3003, 0x3007)),
    *((code, False) for code in (0x3012, 0x3013, 0x3016, 0x33FF, 0x4DC0, 0x4DFF)),
    *((code, False) for code in (0xA000, 0xFF00, 0xFF5F)),
]


@pytest.mark.parametrize(("code", "allowed"), DECLARED_EDGES)
def test_each_allow_list_range_ends_exactly_where_declared(code, allowed):
    assert taiwan_text_is_clean(f"甲{chr(code)}乙") is allowed


def test_nfc_is_required_independently_of_the_allow_list():
    # Defense in depth: every allowed character is NFC-stable today, so the
    # allow-list alone already refuses non-NFC text; the NFC test stays in
    # case a range is ever widened to a decomposable block.
    assert not taiwan_text_is_clean("甲豈乙")
