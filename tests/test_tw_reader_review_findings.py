"""Review findings on the Taiwan reader: every probe gives the right numbering
or no branches, never a wrong number.

Excerpts are short public law text (所得稅法第2條, 產業創新條例第10條之1) or
synthetic sentences in the corpus shape: one 項/款/目 per block, blocks
joined by one blank line.
"""

from __future__ import annotations

import hashlib
import time

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.evals import EvalWorkspace
from tests.reviewed_row_fixtures import duty_rows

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


# --- P1-1: authenticated paragraph boundaries -------------------------------

INCOME_TAX_ART_2 = _doc(
    "凡有中華民國來源所得之個人，應就其中華民國來源之所得，依本法規定，課徵綜合所得稅。",
    "非中華民國境內居住之個人，而有中華民國來源所得者，除本法另有規定外，其應納稅額，分別就源扣繳。",
)


def test_the_corpus_shape_of_a_two_paragraph_article_reads_two_paragraphs():
    assert _paths(INCOME_TAX_ART_2) == [("1",), ("2",)]


@pytest.mark.parametrize(
    "source",
    [
        # Wrapped as printed (the reviewer's MOF page): a line break inside 項1.
        "凡有中華民國來源所得之個人，應就其中華民國來源之所得，依本法規定\n"
        "，課徵綜合所得稅。\n"
        "非中華民國境內居住之個人，而有中華民國來源所得者，除本法另有規定外\n"
        "，其應納稅額，分別就源扣繳。",
        # The same wrap with blank lines: a block that ends mid-sentence.
        _doc(
            "凡有中華民國來源所得之個人，應就其中華民國來源之所得，依本法規定",
            "，課徵綜合所得稅。",
            "非中華民國境內居住之個人，其應納稅額，分別就源扣繳。",
        ),
    ],
)
def test_a_wrapped_paragraph_yields_no_branches(source):
    assert _paths(source) == []


def test_arabic_sub_items_below_an_item_are_text_of_that_item():
    source = _doc("主文：", "一、甲：", "（一）子：", "1.丑。", "2.寅。", "次項。")

    branches = sc.recognize_source_structure(source, corpus_citation_path=STATUTE)

    assert [branch.path for branch in branches] == [
        ("1",),
        ("1", "1"),
        ("1", "1", "1"),
        ("2",),
    ]
    assert branches[2].text == _doc("（一）子：", "1.丑。", "2.寅。")


def test_the_reviewers_sub_item_input_with_line_breaks_yields_no_branches():
    assert _paths("主文：\n一、甲：\n（一）子：\n1.丑。\n次項。") == []


@pytest.mark.parametrize(
    ("case", "source"),
    [
        ("separate-line 但書", _doc("甲應納稅。", "但乙不在此限。")),
        ("heading", _doc("第一章　總則", "甲。", "乙。")),
        ("table row", _doc("主文：", "項目｜金額。", "次項。")),
        ("tab table row", _doc("項目\t金額。", "次項。")),
        ("deleted notice", _doc("（刪除）", "甲。")),
        ("一､", _doc("主文：", "一､甲。", "二､乙。")),
        ("一,", _doc("主文：", "一,甲。", "二,乙。")),
        ("一，", _doc("主文：", "一，甲。", "二，乙。")),
        ("一.", _doc("主文：", "一.甲。", "二.乙。")),
        ("一．", _doc("主文：", "一．甲。", "二．乙。")),
        ("Arabic 1. under a 項", _doc("主文：", "1.甲。", "2.乙。")),
        ("Arabic (1)", _doc("主文：", "(1)甲。", "(2)乙。")),
        ("full-width (１)", _doc("主文：", "（１）甲。", "次項。")),
        ("full-width １、", _doc("主文：", "１、甲。", "次項。")),
        ("Arabic 1、", _doc("主文：", "1、甲。", "次項。")),
        ("quoted list", _doc("第一條修正為：「", "一、甲。", "二、乙。」")),
        ("quote-opened block", _doc("修正如下：", "「一、甲。", "二、乙。」")),
        ("一、二級 after a 項 ending 。", _doc("甲。", "一、二級主管均得申請。")),
        ("一、二級 as the first block", _doc("一、二級主管均得申請。", "乙。")),
        ("item list after 款 ending 。", _doc("主文：", "一、甲。", "（一）子。")),
        ("orphan item", _doc("主文：", "（一）子。", "次項。")),
        ("skipped label", _doc("主文：", "一、甲。", "三、丙。")),
        ("repeated label", _doc("主文：", "一、甲。", "一、乙。")),
        ("triple newline", "甲。\n\n\n乙。"),
        ("line break inside a block", "甲。\n乙。\n\n丙。"),
        ("quote spanning blocks", _doc("條文修正為：「甲應納稅。", "乙免稅。」。")),
        ("indented block", _doc("甲。", "　乙。")),
        ("carriage return", "甲。\r\n\r\n乙。"),
    ],
)
def test_unproven_layouts_yield_no_branches(case, source):
    assert _paths(source) == [], case


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            _doc("主文：", *(f"{n}、款。" for n in ("一", "二", "三")), "次項。"),
            [("1",), ("1", "1"), ("1", "2"), ("1", "3"), ("2",)],
        ),
        (
            _doc(
                "主文：",
                *(f"{n}、款。" for n in "一 二 三 四 五 六 七 八 九 十 十一".split()),
                "次項。",
            ),
            [("1",), *(("1", str(n)) for n in range(1, 12)), ("2",)],
        ),
        (
            _doc("下列人員得申請：", "一、二級主管均得申請。", "二、科長。", "次項。"),
            [("1",), ("1", "1"), ("1", "2"), ("2",)],
        ),
        (
            _doc("主文：", "一、甲：", "（一）子。", "二、乙：", "(一)丑。", "次項。"),
            [("1",), ("1", "1"), ("1", "1", "1"), ("1", "2"), ("1", "2", "1"), ("2",)],
        ),
    ],
)
def test_supported_layouts_read_correctly(source, expected):
    assert _paths(source) == expected


@pytest.mark.parametrize(
    "citation",
    [
        "tw",
        "tw/statute",
        "tw/statute/j0040051",
        "tw/statute/j0040051/fulu",
        "tw/statute/j0040051/4-1-1",
        "tw/statute/j0040051/0",
        "tw/statute/j0040051/10-1/extra",
        "TW/statute/j0040051/10-1",
    ],
)
def test_paths_without_an_article_get_no_taiwan_structure(citation):
    source = _doc("主文：", "一、甲。", "二、乙。", "次項。")

    assert _paths(source, citation) == []
    assert not sc._is_taiwan_citation_path(citation)


def test_a_none_path_and_an_empty_source_keep_main_behavior():
    assert not sc._is_taiwan_citation_path(None)
    assert sc._paths_from_source_reference("", corpus_citation_path=None) == set()
    assert (
        sc._paths_from_source_reference("", corpus_citation_path=None, branches=())
        == set()
    )


def test_hostile_block_text_is_read_in_linear_time():
    started = time.perf_counter()
    assert len(_paths(_doc(*(["項。"] * 50_000)))) == 50_000
    assert _paths("、" * 1_000_000 + "。") == []
    assert _paths(_doc(*(["「"] * 20_000))) == []
    assert time.perf_counter() - started < 5


# --- P1-2 and P2-3: Chinese citations name this law and end where read ------

ARTICLE = _doc(
    "公司得選擇下列方式之一抵減：",
    "一、於支出金額百分之五限度內抵減：",
    "（一）當年度。",
    "二、於支出金額百分之三限度內抵減。",
    "其合計得抵減總額以百分之五十為限。",
    "第一項所稱智慧機械，指運用機器人之技術元素。",
)


def _cited(text: str, citation: str = STATUTE) -> set[tuple[str, ...]]:
    branches = sc.recognize_source_structure(ARTICLE, corpus_citation_path=citation)
    return sc._paths_from_source_reference(
        text, corpus_citation_path=citation, branches=branches, list_continuations=True
    )


@pytest.mark.parametrize(
    ("text", "paths"),
    [
        ("第10條之1第3項", {("3",)}),
        ("本條例第10條之1第3項", {("3",)}),
        ("本法第10條之1第2項", {("2",)}),
        ("第10條之1第1項第1款、第10條之1第3項", {("1", "1"), ("3",)}),
        ("本條例第10條之1第2項及第10條之1第3項", {("2",), ("3",)}),
    ],
)
def test_citations_of_this_law_are_read(text, paths):
    assert _cited(text) == paths


@pytest.mark.parametrize(
    "text",
    [
        "所得稅法第10條之1第1項",
        "同法第10條之1第1項",
        "所得稅法 第10條之1第1項",
        "依所得稅法第9條及第10條之1第1項",
        "所得稅法第9條、第10條之1第1項",
        "本辦法第10條之1第1項",  # names a regulation; this unit is a statute
        "憲法增修條文第10條之1第1項",
        "產業創新條例施行細則第10條之1第1項",
        "per第10條之1第1項",
        "第10條之1第1項第1款第1目之1",  # unread continuation
        "第10條之1第1項之1",
        "第10條之1第1項第1款第1目第2條",
    ],
)
def test_other_laws_and_unread_continuations_are_not_read(text):
    assert _cited(text) == set()


def test_a_regulation_reads_its_own_instrument_words():
    unit = "tw/regulation/j0040062/9"

    assert _cited("本辦法第9條第2項", unit) == {("2",)}
    assert _cited("本條例第9條第2項", unit) == set()


# --- P2-4: both citation forms reach the real deferral acceptance paths -----

RUNTIME_SOURCE = _doc(
    "甲應繳納稅額。",
    "The agency shall submit a copy of the report to the office。",
)


@pytest.mark.parametrize(
    ("citation", "reviewed"),
    [
        ("tw/statute/j0040051/10-1(2)", True),
        ("tw/statute/j0040051/10-1(2)", False),
        ("第10條之1第2項", False),
    ],
)
def test_a_duty_deferral_binds_only_through_its_reviewed_row(citation, reviewed):
    payload = {
        "format": "rulespec/v1",
        "module": {
            "deferred_outputs": [
                {
                    "output": "tw:statutes/j0040051/10-1/2#agency_report_submission",
                    "reason": f"{citation} cannot be encoded because the runtime "
                    "lacks an agency report document-submission capability.",
                }
            ]
        },
    }
    branches = sc.recognize_source_structure(
        RUNTIME_SOURCE, corpus_citation_path=STATUTE
    )
    assert [branch.path for branch in branches] == [("1",), ("2",)]

    covered, issues = sc._deferred_coverage(
        payload,
        corpus_citation_path=STATUTE,
        source_text=RUNTIME_SOURCE,
        branches=branches,
        reviewed_duty_rows=duty_rows(STATUTE, RUNTIME_SOURCE, ("2",), branches=branches)
        if reviewed
        else None,
    )

    if reviewed:
        assert (covered, issues) == ({("2",)}, [])
    else:
        assert covered == set()
        assert [issue.check for issue in issues] == [
            sc.CHECK_DEFERRAL_REASON_IMPRECISE.id
        ]


def test_a_taiwanese_unit_cannot_hold_a_repeal_tombstone():
    # The repeal check takes no Taiwanese citation form: neither a deleted
    # article nor an English tombstone passes the block contract.
    assert _paths(_doc("甲。", "（刪除）")) == []
    assert _paths(_doc("甲。", "Repealed.")) == []
    assert _paths(_doc("甲。", "Repealed。")) == [("1",), ("2",)]
    assert not sc._source_branch_is_explicit_repeal_tombstone("Repealed。")


@pytest.mark.parametrize("citation", ["tw/statute/j0040051/10-1(1)", "第10條之1第1項"])
def test_a_root_deferral_citing_a_branch_reports_the_dropped_branch(citation):
    # The reviewer's case: a unit-root output whose otherwise precise reason
    # cites one exact branch. Only the path form names the branch; a reason
    # with the Chinese form reads as if it cited nothing.
    source = _doc(
        "Tax is determined under 26 USC 1。",
        "Applicants must apply by the due date。",
    )
    payload = {
        "format": "rulespec/v1",
        "module": {
            "deferred_outputs": [
                {
                    "output": "tw:statutes/j0040051/10-1#tax",
                    "reason": f"{citation} cannot be computed until 26 USC 1 is "
                    "encoded.",
                }
            ]
        },
    }
    branches = sc.recognize_source_structure(source, corpus_citation_path=STATUTE)

    def result(reason):
        payload["module"]["deferred_outputs"][0]["reason"] = reason
        covered, issues = sc._deferred_coverage(
            payload, corpus_citation_path=STATUTE, source_text=source, branches=branches
        )
        return covered, [issue.check for issue in issues]

    cited = result(f"{citation} cannot be computed until 26 USC 1 is encoded.")
    if citation.startswith("tw/"):
        assert cited == (set(), [sc.CHECK_DEFERRAL_BRANCH_DROPPED_FROM_OUTPUT.id])
    else:
        assert cited == result("Cannot be computed until 26 USC 1 is encoded.")


# --- P3-6: checklist prose follows the branch kinds -------------------------


def test_one_paragraph_checklist_names_subparagraph_and_item_levels(tmp_path):
    source = _doc(
        "有下列情形之一者，不適用之：",
        "一、甲：",
        "（一）子。",
        "（二）丑。",
        "（三）寅。",
        "二、乙。",
    )
    source_file = tmp_path / "source.txt"
    source_file.write_text(source)
    workspace = EvalWorkspace(
        root=tmp_path,
        source_text_file=source_file,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {
                "requested_corpus_citation_path": STATUTE,
                "resolved_text_sha256": hashlib.sha256(source.encode()).hexdigest(),
            }
        },
    )
    prompt = evals._build_eval_prompt(
        citation=STATUTE,
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="a.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=True,
    )
    checklist = " ".join(prompt.split("=== BEGIN TAIWAN PARAGRAPH")[1].split())

    assert "has one paragraph (項), so its 2 款 are the top level" in checklist
    assert (
        "A nested path names one branch: `tw/statute/j0040051/10-1(1)(1)` is "
        "第1款第1目." in checklist
    )
    assert "第1項第" not in checklist
    assert "`tw/statute/j0040051/10-1(1)(3)` or `第10條之1第1款第3目` (第1款第3目)" in (
        checklist
    )
