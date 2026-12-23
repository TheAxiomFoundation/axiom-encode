"""Review round 2 on the Taiwan reader: positive allow-lists.

Block labels: a label-like block must be one supported label exactly, or the
whole reading is unproven. Citations: a Chinese-form citation is read only in
a whole context that leaves no room for another instrument's name.
"""

from __future__ import annotations

import functools

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.taiwan_article_structure import taiwan_source_citations
from tests.scaling import assert_linear_growth, lowest_work

STATUTE = "tw/statute/j0040051/10-1"


def _doc(*blocks: str) -> str:
    return "\n\n".join(blocks)


def _paths(source: str, citation: str = STATUTE) -> list[tuple[str, ...]]:
    return [
        branch.path
        for branch in sc.recognize_source_structure(
            source, corpus_citation_path=citation
        )
    ]


# --- Finding 1: label-like blocks -------------------------------------------


def test_one_space_after_a_supported_label_is_read_as_that_label():
    assert _paths(_doc("主文：", "一、 甲。", "二、 乙。", "次項。")) == [
        ("1",),
        ("1", "1"),
        ("1", "2"),
        ("2",),
    ]
    assert _paths(_doc("主文：", "一、甲：", "（一） 子。", "(二) 丑。", "次項。")) == [
        ("1",),
        ("1", "1"),
        ("1", "1", "1"),
        ("1", "1", "2"),
        ("2",),
    ]


@pytest.mark.parametrize(
    "label_block",
    [
        "一 、甲。",
        "一 甲。",
        "一）甲。",
        "一:甲。",
        "一；甲。",
        "壹、甲。",
        "【一】甲。",
        "〔一〕甲。",
        "（ 一）甲。",
        "（一 ）甲。",
        "（１）甲。",
        "1 甲。",
        "1)甲。",
        "一、  甲。",
        "「一、甲。」",
    ],
)
def test_an_unsupported_label_like_block_makes_the_reading_unproven(label_block):
    assert _paths(_doc("主文：", label_block, "次項。")) == []
    assert _paths(_doc("主文。", label_block, "次項。")) == []


@pytest.mark.parametrize("opener", list("但惟而且並又亦或及與則"))
def test_a_continuation_block_makes_the_reading_unproven(opener):
    assert _paths(_doc("甲應納稅。", f"{opener}乙不在此限。")) == []


@pytest.mark.parametrize(
    ("case", "source"),
    [
        ("colon-ended heading", _doc("第一章 總則：", "甲。", "乙。")),
        ("colon at the end", _doc("甲。", "乙如下：")),
        ("colon before a deeper skip", _doc("主文：", "一、甲：", "二、乙。")),
        ("space-separated table row", _doc("項目  金額。", "甲。")),
        ("full-width space table row", _doc("項目　金額。", "甲。")),
        ("no-break space", _doc("項目 金額。", "甲。")),
    ],
)
def test_headings_and_layout_rows_make_the_reading_unproven(case, source):
    assert _paths(source) == [], case


def test_inline_numbers_and_single_spaces_stay_paragraph_text():
    source = _doc("一百萬元以下者免稅。", "十分之一 of the base 適用之。")

    assert _paths(source) == [("1",), ("2",)]


# --- Finding 2: whole-context citation allow-lists --------------------------

ARTICLE = _doc(
    "公司得選擇下列方式之一抵減：",
    "一、於支出金額百分之五限度內抵減：",
    "（一）當年度。",
    "二、於支出金額百分之三限度內抵減。",
    "其合計得抵減總額以百分之五十為限。",
    "第一項所稱智慧機械，指運用機器人之技術元素。",
)
REVIEWER_INPUTS = [
    "教育基本法第10條之1第1項",
    "所得稅法（第10條之1第1項）",
    "所得稅法：第10條之1第1項",
    "所得稅法第9條第1項、第3項及第10條之1第1項",
]


def _source_paths(text: str) -> set[tuple[str, ...]]:
    branches = sc.recognize_source_structure(ARTICLE, corpus_citation_path=STATUTE)
    return sc._paths_from_source_reference(
        text, corpus_citation_path=STATUTE, branches=branches, list_continuations=True
    )


def _reason_cites(text: str, path: tuple[str, ...]) -> bool:
    # Review round 4: a reason reads no Chinese-form citation at all.
    return sc._reason_cites_exact_current_statute_branch(
        text,
        corpus_citation_path=STATUTE,
        path=path,
        strict_terminal=True,
    )


@pytest.mark.parametrize(
    "text",
    [
        *REVIEWER_INPUTS,
        "所得稅法第9條、第10條之1第1項",
        "所得稅法第9條；第10條之1第1項",
        "同法第10條之1第1項",
        "所得稅法 第10條之1第1項",
        "依第10條之1第1項規定",  # a lead-in word: a conservative limit
        "（第10條之1第1項）",
        "產業創新條例第10條之1第1項",  # the full current title: a limit
        "第10條之1第1項所稱智慧機械",  # trailing text other than a part word
        "第10條之1第1項 所定之辦法",
    ],
)
def test_source_fields_reject_every_qualified_context(text):
    assert _source_paths(text) == set()


@pytest.mark.parametrize(
    ("text", "paths"),
    [
        ("第10條之1第1項", {("1",)}),
        (" 第10條之1第1項 ", {("1",)}),
        ("本條例第10條之1第1項", {("1",)}),
        ("本法第10條之1第2項", {("2",)}),
        ("第10條之1第1項本文", {("1",)}),
        ("第10條之1第1項但書", {("1",)}),
        ("第10條之1第1項、第10條之1第3項", {("1",), ("3",)}),
        ("第10條之1第1項及第10條之1第3項", {("1",), ("3",)}),
        (
            "第10條之1第1項本文、第1款及第2款；第10條之1第2項",
            {("1",), ("1", "1"), ("1", "2"), ("2",)},
        ),
        ("第10條之1第1項本文；第10條之1第2項", {("1",), ("2",)}),
        ("tw/statute/j0040051/10-1(2), 第10條之1第3項", {("2",), ("3",)}),
    ],
)
def test_source_fields_read_exact_segments(text, paths):
    assert _source_paths(text) == paths


@pytest.mark.parametrize("text", REVIEWER_INPUTS)
def test_reasons_reject_the_reviewers_inputs(text):
    assert not _reason_cites(f"{text} cannot be encoded.", ("1",))


@pytest.mark.parametrize(
    "text",
    [
        "所得稅法 第10條之1第1項 cannot be encoded.",
        "所得稅法第9條、第10條之1第1項 cannot be encoded.",
        "Under 所得稅法, 第10條之1第1項 cannot be encoded.",
        "per第10條之1第1項 cannot be encoded.",
        "教育基本法第10條之1第1項 cannot be encoded.",
    ],
)
def test_reasons_reject_governed_citations(text):
    assert not _reason_cites(text, ("1",))


@pytest.mark.parametrize(
    "text",
    [
        "第10條之1第1項 cannot be encoded.",
        "  本條例第10條之1第1項 cannot be encoded.",
        "第10條之1第1項：cannot be encoded.",
        "第10條之1第1項",
    ],
)
def test_reasons_read_no_leading_chinese_citation_either(text):
    assert not _reason_cites(text, ("1",))


@pytest.mark.parametrize(
    "text",
    [
        # A reason must lead with its Chinese citation.
        "Cannot be encoded until 第10條之1第1項 is read.",
        "Cannot be encoded until 本條例第10條之1第1項 is read.",
        "Cannot be encoded (第10條之1第1項).",
        "所得稅法 applies. 第10條之1第1項 cannot be encoded.",
    ],
)
def test_reasons_read_no_chinese_citation_after_other_text(text):
    assert not _reason_cites(text, ("1",))


@pytest.mark.parametrize("gap", ["    ", "\n", " ", "　", " \t "])
def test_whitespace_does_not_hide_an_unread_continuation(gap):
    text = f"第10條之1第1項第1款第1目{gap}之1"

    assert _source_paths(text) == set()
    assert not _reason_cites(text, ("1", "1", "1"))


def test_a_qualified_runtime_gap_reason_is_refused():
    source = _doc(
        "甲應繳納稅額。",
        "The agency shall submit a copy of the report to the office。",
    )
    branches = sc.recognize_source_structure(source, corpus_citation_path=STATUTE)
    payload = {
        "format": "rulespec/v1",
        "module": {
            "deferred_outputs": [
                {
                    "output": "tw:statutes/j0040051/10-1/2#agency_report_submission",
                    "reason": "所得稅法（第10條之1第2項） cannot be encoded because the "
                    "runtime lacks an agency report document-submission capability.",
                }
            ]
        },
    }

    covered, issues = sc._deferred_coverage(
        payload, corpus_citation_path=STATUTE, source_text=source, branches=branches
    )

    assert covered == set()
    assert [issue.check for issue in issues] == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]


@pytest.mark.parametrize(
    ("citation", "expected"),
    [
        ("tw/statute/j0040051/10-1(2)", ({("2",)}, [])),
        ("第10條之1第2項", None),  # the same as a reason with no citation
    ],
)
def test_a_same_act_dependency_binds_only_through_the_path_form(citation, expected):
    source = _doc(
        "甲應繳納稅額。",
        "Subject to section 5 of this act, the credit applies to the taxpayer。",
    )
    branches = sc.recognize_source_structure(source, corpus_citation_path=STATUTE)
    payload = {
        "format": "rulespec/v1",
        "module": {
            "deferred_outputs": [
                {
                    "output": "tw:statutes/j0040051/10-1/2#credit",
                    "reason": f"{citation} cannot be computed until section 5 of "
                    "this act is encoded.",
                }
            ]
        },
    }

    def checks(reason):
        payload["module"]["deferred_outputs"][0]["reason"] = reason
        covered, issues = sc._deferred_coverage(
            payload, corpus_citation_path=STATUTE, source_text=source, branches=branches
        )
        return covered, [issue.check for issue in issues]

    result = checks(payload["module"]["deferred_outputs"][0]["reason"])
    if expected is not None:
        assert result == expected
    else:
        assert result == checks(
            "Cannot be computed until section 5 of this act is encoded."
        )


_MODULE = """\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: tw/statute/j0040051/10-1
inputs:
- name: expenditure
  entity: Business
  dtype: Money
  period: Year
rules:
- name: rate_one
  kind: parameter
  dtype: Rate
  source: {one}
  versions:
  - effective_from: '2025-01-01'
    formula: '0.05'
- name: rate_two
  kind: parameter
  dtype: Rate
  source: {two}
  versions:
  - effective_from: '2025-01-01'
    formula: '0.03'
- name: credit
  kind: derived
  entity: Business
  dtype: Money
  period: Year
  unit: TWD
  source: {three}
  versions:
  - effective_from: '2025-01-01'
    formula: expenditure * rate_one
"""
WRAP_SOURCE = _doc(
    "公司投資之支出，得選擇以下列方式之一抵減應納營利事業所得稅額：",
    "一、於支出金額百分之五限度內抵減。",
    "二、於支出金額百分之三限度內抵減。",
    "第一項所稱智慧機械，指運用機器人之技術元素。",
    "前二項之辦法，由中央主管機關定之。",
)


def _structure_findings(module: str) -> list[str]:
    profile = vp._numeric_profile_for_citation_path(STATUTE)
    analysis = sc.analyze_complete_source_unit(
        module,
        WRAP_SOURCE,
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
    return [
        str(issue)
        for issue in analysis.issues
        if str(issue).startswith("[complete-source-unit:structure]")
    ]


def test_wrapping_every_citation_in_another_law_returns_all_five_findings():
    plain = _MODULE.format(
        one="第10條之1第1項第1款、第10條之1第3項",
        two="第10條之1第1項第2款",
        three="第10條之1第1項、第10條之1第2項",
    )
    wrapped = _MODULE.format(
        one="所得稅法（第10條之1第1項第1款）、所得稅法（第10條之1第3項）",
        two="所得稅法（第10條之1第1項第2款）",
        three="所得稅法（第10條之1第1項）、所得稅法（第10條之1第2項）",
    )

    assert _structure_findings(plain) == []
    assert len(_structure_findings(wrapped)) == 5


# --- Finding 4: linear time -------------------------------------------------


def _citations_work(repetitions: int, item: str):
    # Work, not seconds: instructions or CPU time of this process, the lowest
    # of several calls, with the collector off.
    text = item * repetitions

    def check(citations):
        assert citations == ()

    return lowest_work(lambda: taiwan_source_citations(text, STATUTE), check)


@pytest.mark.parametrize("item", ["第10條之1第1項。", "第10條之1第1項、", "第3項、"])
def test_citation_parsing_grows_linearly(item):
    # Four times the input: the bound is twelve times the work, and quadratic
    # growth would be about sixteen times.
    assert_linear_growth(
        _citations_work(30_000, item), _citations_work(120_000, item), input_ratio=4
    )


def test_a_long_separator_run_fails_closed():
    text = "所得稅法" + "、" * 100 + "第10條之1第1項 cannot be encoded."

    assert not _reason_cites(text, ("1",))


# --- Finding 6: the path as given gates Taiwanese feedback ------------------


def test_a_padded_tw_path_gets_no_taiwanese_feedback():
    citation = " tw/statute/j0040051/10-1"
    source = "(a) Applicants must apply.\n(b) The agency must submit a report."
    branches = sc.recognize_source_structure(source, corpus_citation_path=citation)

    assert branches
    for branch in branches:
        assert sc._branch_reason_citation_note(citation, branch) == ""
        assert "[第" not in sc._branch_citation(citation, branch)


# --- Review round 4: label-like detection is positive on the numeral --------


@pytest.mark.parametrize(
    "label_block",
    [
        "二﹑乙。",  # U+FE51 small ideographic comma
        "二﹐乙。",  # U+FE50 small comma
        "二‧乙。",
        "二〕乙。",
        "二』乙。",
        "二・乙。",
        "①甲。",
        "⑴甲。",
        "⒈甲。",
        "㈠甲。",
        "（壹）甲。",
        "〈一〉甲。",
        "【1】甲。",
        "１．甲。",
        "一",
    ],
)
def test_every_numeral_then_punctuation_block_is_label_like(label_block):
    assert _paths(_doc("主文：", "一、甲。", label_block, "次項。")) == []
    assert _paths(_doc("主文。", label_block, "次項。")) == []


@pytest.mark.parametrize(
    "paragraph",
    ["一百十三年度以前之支出不適用之。", "十分之一之金額免稅。", "二級主管均得申請。"],
)
def test_a_numeral_followed_by_an_ideograph_is_paragraph_text(paragraph):
    assert _paths(_doc("甲。", paragraph)) == [("1",), ("2",)]


def test_an_unbalanced_corner_quote_makes_the_reading_unproven():
    assert _paths(_doc("條文修正為：『甲應納稅。", "乙免稅。』。")) == []


# --- Review round 5: label-like detection uses the Unicode numeric value ----


@pytest.mark.parametrize(
    "source",
    [
        _doc("主文：", "一、甲。", "貮、乙。", "次項。"),
        _doc("主文：", "一、甲。", "〢、乙。", "次項。"),
        _doc("主文：", "一、甲：", "（一）子。", "（貮）丑。", "次項。"),
    ],
)
def test_the_reviewers_unsupported_numerals_leave_the_reading_unproven(source):
    # Independently: 項1 holds 款1 and an unsupported second item, so no
    # paragraph number can be proven, and 第10條之1第2項 binds to nothing.
    branches = sc.recognize_source_structure(source, corpus_citation_path=STATUTE)

    assert branches == ()
    assert (
        sc._paths_from_source_reference(
            "第10條之1第2項",
            corpus_citation_path=STATUTE,
            branches=branches,
            list_continuations=True,
        )
        == set()
    )


@pytest.mark.parametrize(
    "label",
    [
        *(f"{numeral}、" for numeral in "壹貳參肆伍陸柒捌玖拾"),
        "貮、",
        "〡、",
        "〢、",
        "〣、",
        "１、",
        "١、",  # Arabic-Indic one
        "٣.",
        "①",
        "⑴",
        "⒈",
        "Ⅰ、",
        "Ⅰ",
        "（壹）",
        "（貮）",
        "（１）",
        "（Ⅱ）",
        "〔一〕",
        "廿、",
        "萬、",
    ],
)
def test_every_numeral_variant_is_label_like_and_unsupported(label):
    block = f"{label}乙。"

    assert sc_label_like(block)
    assert _paths(_doc("主文：", "一、甲。", block, "次項。")) == []
    assert _paths(_doc("主文。", block, "次項。")) == []


@pytest.mark.parametrize(
    "paragraph",
    [
        "一百十三年度以前之支出不適用之。",
        "二人以上共同申請者，應推派代表。",
        "三年內不得再申請。",
        "兩年以上之計畫，得分期辦理。",
        "十分之一之金額免稅。",
        "廿日內補正之。",
    ],
)
def test_a_numeral_run_followed_by_an_ideograph_stays_a_paragraph(paragraph):
    assert not sc_label_like(paragraph)
    assert _paths(_doc("甲。", paragraph)) == [("1",), ("2",)]


def sc_label_like(block: str) -> bool:
    from axiom_encode.taiwan_article_structure import _is_label_like

    return _is_label_like(block)


@pytest.mark.parametrize(
    ("block", "expected"), [("一", True), ("（壹", True), ("", False)]
)
def test_label_detection_handles_a_block_that_ends_in_its_numeral(block, expected):
    assert sc_label_like(block) is expected
