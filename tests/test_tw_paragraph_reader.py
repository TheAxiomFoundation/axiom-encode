"""The Taiwan-only paragraph reader of `recognize_source_structure`.

A Taiwanese article (條) prints each paragraph (項) on its own line with no
label; a citation numbers them by position. Subparagraphs (款) are printed
`一、`, items (目) `（一）` or `(一)`. Only citation paths whose first segment
is exactly `tw` reach the reader; every other jurisdiction reads as before.

The excerpts are public law text: Statute for Industrial Innovation
(產業創新條例) Article 10-1 (pcode J0040051) and its implementing regulation
Article 9 (pcode J0040062), shortened.
"""

from __future__ import annotations

import time

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.taiwan_article_structure import (
    chinese_label_number,
)

STATUTE = "tw/statute/j0040051/10-1"
REGULATION = "tw/regulation/j0040062/9"

# Shortened Article 10-1: 項1 with two 款, then 項2, 項3 and the delegation 項.
ARTICLE_10_1 = (
    "公司得選擇以下列方式之一抵減應納營利事業所得稅額：\n"
    "\n"
    "一、於支出金額百分之五限度內，抵減當年度應納營利事業所得稅額。\n"
    "\n"
    "二、於支出金額百分之三限度內，自當年度起三年內抵減各年度應納營利事業所得稅額。\n"
    "\n"
    "其當年度合計得抵減總額以不超過當年度應納營利事業所得稅額百分之五十為限。\n"
    "\n"
    "第一項所稱節能減碳，指運用公用節能或製程改善之低碳技術元素。\n"
    "\n"
    "前三項投資抵減之申請程序及其他相關事項之辦法，由中央主管機關會同財政部定之。"
)
DELEGATION_PARAGRAPH = (
    "前三項投資抵減之申請程序及其他相關事項之辦法，由中央主管機關會同財政部定之。"
)


def _doc(*blocks: str) -> str:
    """Corpus shape: one block per 項/款/目, joined by one blank line."""

    return "\n\n".join(blocks)


def _paths(source: str, citation: str = STATUTE) -> list[tuple[str, ...]]:
    return [
        branch.path
        for branch in sc.recognize_source_structure(
            source, corpus_citation_path=citation
        )
    ]


def _deferral(source: str, citation: str, output: str, reason: str):
    payload = {
        "format": "rulespec/v1",
        "module": {"deferred_outputs": [{"output": output, "reason": reason}]},
    }
    branches = sc.recognize_source_structure(source, corpus_citation_path=citation)
    return sc._deferred_coverage(
        payload,
        corpus_citation_path=citation,
        source_text=source,
        branches=branches,
    )


# --- Chinese numerals -----------------------------------------------------


@pytest.mark.parametrize(
    ("label", "value"),
    [
        ("一", 1),
        ("九", 9),
        ("十", 10),
        ("十一", 11),
        ("十九", 19),
        ("二十", 20),
        ("二十一", 21),
        ("九十九", 99),
        ("一百", 100),
        ("一百零五", 105),
        ("一百十", 110),
        ("一百一十四", 114),
        ("九百九十九", 999),
    ],
)
def test_chinese_label_numbers(label, value):
    assert chinese_label_number(label) == value


@pytest.mark.parametrize(
    "label",
    [
        "",
        "零",
        "〇",
        "十十",
        "一十",
        "二二",
        "百",
        "一百零",
        "一百零十",
        "十二十",
        "壹",
    ],
)
def test_malformed_chinese_labels_are_refused(label):
    assert chinese_label_number(label) is None


# --- Paragraph, subparagraph and item numbering ----------------------------


def test_paragraphs_are_numbered_by_position_and_own_their_subparagraphs():
    branches = sc.recognize_source_structure(ARTICLE_10_1, corpus_citation_path=STATUTE)

    assert [branch.path for branch in branches] == [
        ("1",),
        ("1", "1"),
        ("1", "2"),
        ("2",),
        ("3",),
        ("4",),
    ]
    assert [branch.kind for branch in branches] == [
        "paragraph",
        "subparagraph",
        "subparagraph",
        "paragraph",
        "paragraph",
        "paragraph",
    ]
    for branch in branches:
        # Exact offsets: the text is the source slice, with no trailing blank.
        assert branch.text == ARTICLE_10_1[branch.start : branch.end]
        assert branch.text == branch.text.strip()
    first = branches[0]
    assert first.text.startswith("公司得選擇")
    assert first.text.endswith("各年度應納營利事業所得稅額。")
    assert branches[1].text.startswith("一、於支出金額百分之五")
    assert branches[-1].text == DELEGATION_PARAGRAPH


def test_items_nest_under_the_preceding_subparagraph():
    source = _doc(
        "本條例用詞，定義如下：",
        "一、甲：",
        "（一）子。",
        "（二）丑。",
        "（三）寅。",
        "二、乙。",
        "前項第一款之認定，由主管機關定之。",
    )

    assert _paths(source) == [
        ("1",),
        ("1", "1"),
        ("1", "1", "1"),
        ("1", "1", "2"),
        ("1", "1", "3"),
        ("1", "2"),
        ("2",),
    ]
    branches = sc.recognize_source_structure(source, corpus_citation_path=STATUTE)
    subparagraph_one = branches[1]
    assert subparagraph_one.text == _doc(
        "一、甲：", "（一）子。", "（二）丑。", "（三）寅。"
    )
    assert branches[2].kind == "item"


def test_item_and_subparagraph_counts_restart_under_each_parent():
    source = _doc(
        "主文：",
        "一、甲：",
        "（一）子。",
        "（二）丑。",
        "二、乙：",
        "（一）寅。",
        "次項：",
        "一、丙。",
    )

    assert _paths(source) == [
        ("1",),
        ("1", "1"),
        ("1", "1", "1"),
        ("1", "1", "2"),
        ("1", "2"),
        ("1", "2", "1"),
        ("2",),
        ("2", "1"),
    ]


def test_full_width_and_ascii_item_parentheses_read_alike():
    source = _doc(
        "主文：", "一、甲：", "(一)子。", "（二）丑。", "(三)寅。", "第二項。"
    )

    assert _paths(source) == [
        ("1",),
        ("1", "1"),
        ("1", "1", "1"),
        ("1", "1", "2"),
        ("1", "1", "3"),
        ("2",),
    ]


def test_subparagraph_numbers_beyond_ten():
    labels = [
        "一",
        "二",
        "三",
        "四",
        "五",
        "六",
        "七",
        "八",
        "九",
        "十",
        "十一",
        "十二",
        "十三",
        "十四",
        "十五",
        "十六",
        "十七",
        "十八",
        "十九",
        "二十",
        "二十一",
    ]
    source = _doc("主文：", *(f"{label}、款文。" for label in labels), "次項。")

    paths = _paths(source)
    assert paths[0] == ("1",)
    assert paths[1:-1] == [("1", str(number)) for number in range(1, 22)]
    assert paths[-1] == ("2",)


# --- Single-paragraph articles ---------------------------------------------


def test_a_single_paragraph_article_has_no_branches():
    assert _paths("營利事業所得稅之稅率為百分之二十。") == []
    assert _paths("營利事業所得稅之稅率為百分之二十。\n\n") == []


def test_a_single_paragraph_article_lists_its_subparagraphs_at_the_top_level():
    # Taiwanese practice cites 第X條第N款 when the article has one 項.
    source = _doc("有下列情形之一者，不適用之：", "一、甲：", "（一）子。", "二、乙。")

    assert _paths(source) == [("1",), ("1", "1"), ("2",)]
    branches = sc.recognize_source_structure(source, corpus_citation_path=STATUTE)
    assert [branch.kind for branch in branches] == [
        "subparagraph",
        "item",
        "subparagraph",
    ]
    assert (
        sc._branch_citation(STATUTE, branches[1])
        == "tw/statute/j0040051/10-1(1)(1) [第1款第1目]"
    )


@pytest.mark.parametrize(
    "source",
    [
        # A 款 before any 項 line.
        _doc("一、甲。", "二、乙。", "後段。"),
        # A 目 with no 款 before it.
        _doc("主文：", "（一）子。", "次項。"),
        # A list that does not count from one.
        _doc("主文：", "一、甲。", "三、丙。", "次項。"),
        _doc("主文：", "二、乙。", "次項。"),
        # A label outside the numeral grammar.
        _doc("主文：", "一、甲。", "十十、乙。", "次項。"),
    ],
)
def test_an_unproven_article_yields_no_branches(source):
    assert _paths(source) == []


# --- Scope: Taiwan only -----------------------------------------------------


@pytest.mark.parametrize(
    "citation",
    [
        "us/statute/26/1",
        "us/regulation/7/273/9",
        "us-az/statute/43/1001",
        "uk/legislation/ukpga/2007/3/1",
        "de/statutes/estg/32a",
        "nz/statute/2007/97/1",
        "ca/statute/1985/1/1",
        "twn/statute/a/1",
        "xtw/statute/a/1",
        "",
    ],
)
@pytest.mark.parametrize(
    "source",
    [
        ARTICLE_10_1,
        _doc("主文：", "一、甲：", "（一）子。", "(二)丑。", "二、乙。", "次項。"),
        "(a) In general.—The credit is 10 percent.\n"
        "(b) Regulations.—The Secretary shall prescribe regulations.",
        "(1) Die Steuer beträgt 10 Prozent.\n(2) 1Das gilt nicht. 2Satz 1 gilt.",
        "(a) Rule\n(1) one\n(2) two\n一、x\n（一）y",
    ],
)
def test_other_jurisdictions_read_exactly_as_before(monkeypatch, citation, source):
    current = sc.recognize_source_structure(source, corpus_citation_path=citation)
    # Disable the Taiwan dispatch: the result is the reader without this change.
    monkeypatch.setattr(sc, "_is_taiwan_citation_path", lambda _path: False)
    before = sc.recognize_source_structure(source, corpus_citation_path=citation)

    assert current == before
    assert [branch.display_path for branch in current] == [
        branch.display_path for branch in before
    ]


def test_the_same_text_is_read_only_under_a_tw_path():
    source = _doc("主文：", "一、甲：", "（一）子。", "二、乙。", "次項。")

    assert _paths(source, "tw/statute/j0040051/10-1") == [
        ("1",),
        ("1", "1"),
        ("1", "1", "1"),
        ("1", "2"),
        ("2",),
    ]
    assert _paths(source, "us/statute/26/1") == []
    assert _paths(ARTICLE_10_1, "us/statute/26/1") == []


# --- Citation rendering and deferral binding --------------------------------


def test_branch_citations_render_in_the_accepted_form():
    branches = {
        branch.path: branch
        for branch in sc.recognize_source_structure(
            ARTICLE_10_1, corpus_citation_path=STATUTE
        )
    }

    assert (
        sc._branch_citation(STATUTE, branches[("4",)])
        == "tw/statute/j0040051/10-1(4) [第4項]"
    )
    assert (
        sc._branch_citation(STATUTE, branches[("1", "2")])
        == "tw/statute/j0040051/10-1(1)(2) [第1項第2款]"
    )
    note = sc._branch_reason_citation_note(STATUTE, branches[("4",)])
    assert note == (
        " To cite this branch in `reason` or `source:`, write "
        "`tw/statute/j0040051/10-1(4)`; `corpus_citation_path` stays "
        "`tw/statute/j0040051/10-1`."
    )
    assert sc._deferred_branch_display_path(
        ("1", "2"), corpus_citation_path=STATUTE, branches=tuple(branches.values())
    ) == ("1", "2")
    # The accepted form is read back as the same branch.
    assert sc._reason_cites_exact_current_statute_branch(
        "tw/statute/j0040051/10-1(4) delegates the rules.",
        corpus_citation_path=STATUTE,
        path=("4",),
        strict_terminal=True,
    )
    assert sc._paths_from_source_reference(
        "tw/statute/j0040051/10-1(4)", corpus_citation_path=STATUTE
    ) == {("4",)}


def test_a_deferral_of_a_real_paragraph_binds_to_that_paragraph():
    branches = sc.recognize_source_structure(ARTICLE_10_1, corpus_citation_path=STATUTE)
    assert (
        sc._deferred_source_scope_text(
            ("4",), source_text=ARTICLE_10_1, branches=branches
        )
        == DELEGATION_PARAGRAPH
    )

    covered, issues = _deferral(
        ARTICLE_10_1,
        STATUTE,
        "tw:statutes/j0040051/10-1/4#implementing_regulations",
        "Cannot be computed until the implementing regulation "
        "tw/regulation/j0040062 is encoded.",
    )

    # The reader now finds paragraph 4: the refusal no longer says the
    # branch is unread, and it names the citation the reason must use. The
    # verdict is unchanged: a paragraph that only delegates rule-making is
    # covered by a `source:` citation, as in every other jurisdiction.
    assert covered == set()
    assert [issue.check for issue in issues] == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]
    message = str(issues[0])
    assert "The source reader finds no branch" not in message
    assert "`tw/statute/j0040051/10-1(4)` when the reason cites this branch" in message


def test_a_delegation_paragraph_is_covered_by_a_source_citation():
    branches = sc.recognize_source_structure(ARTICLE_10_1, corpus_citation_path=STATUTE)
    payload = {
        "rules": [
            {
                "name": "credit_rate",
                "kind": "parameter",
                "source": "tw/statute/j0040051/10-1(1)(1), tw/statute/j0040051/10-1(4)",
            }
        ]
    }

    covered, _principal, _rules, _rule_paths = sc._rule_coverage(
        payload,
        source_text=ARTICLE_10_1,
        branches=branches,
        corpus_citation_path=STATUTE,
    )

    assert ("4",) in covered
    assert ("1", "1") in covered


def test_a_proof_excerpt_binds_to_its_own_paragraph():
    branches = sc.recognize_source_structure(ARTICLE_10_1, corpus_citation_path=STATUTE)
    excerpt = "第一項所稱節能減碳，指運用公用節能或製程改善之低碳技術元素。"

    branch = sc._most_specific_excerpt_branch(excerpt, branches)

    assert branch is not None
    assert branch.path == ("3",)


# --- Hostile inputs ---------------------------------------------------------


def _read_seconds(source: str) -> float:
    timings = []
    for _ in range(3):
        started = time.perf_counter()
        sc.recognize_source_structure(source, corpus_citation_path=REGULATION)
        timings.append(time.perf_counter() - started)
    return min(timings)


def test_ten_thousand_lines_read_in_linear_time():
    paragraphs = _doc(*("項文字。" for _ in range(10_000)))
    subparagraphs = _doc("主文：", *("一、款文。" for _ in range(10_000)))
    # Ten thousand paragraphs: every line is one branch.
    branches = sc.recognize_source_structure(
        paragraphs, corpus_citation_path=REGULATION
    )
    assert len(branches) == 10_000
    assert branches[-1].path == ("10000",)
    # Repeated `一、` labels break the count: no branches, quickly.
    assert _paths(subparagraphs, REGULATION) == []

    small = _read_seconds(_doc(*("項文字。" for _ in range(1_000))))
    large = _read_seconds(paragraphs)
    # Ten times the lines; allow generous noise but not quadratic growth.
    assert large < max(small, 0.001) * 40


def test_one_very_long_line_and_long_label_runs_stay_fast():
    long_line = "甲" * 2_000_000 + "。"
    numeral_run = "一" * 200_000 + "、文。"
    started = time.perf_counter()
    assert _paths(long_line, REGULATION) == []
    # Seven numeral characters at most form a label: the run is a 項 block.
    assert _paths(_doc("主文。", numeral_run, "次項。"), REGULATION) == [
        ("1",),
        ("2",),
        ("3",),
    ]
    assert _paths("\n".join(["項。"] * 100_000), REGULATION) == []
    assert time.perf_counter() - started < 5


# --- Chinese-form citations of the unit's own branches ----------------------

SINGLE_PARAGRAPH = _doc("有下列情形之一者，不適用之：", "一、甲。", "二、乙。")


def _cited(text: str, *, citation: str = STATUTE, source: str = ARTICLE_10_1):
    branches = sc.recognize_source_structure(source, corpus_citation_path=citation)
    return sc._paths_from_source_reference(
        text, corpus_citation_path=citation, branches=branches
    )


@pytest.mark.parametrize(
    ("text", "paths"),
    [
        ("第10條之1第3項", {("3",)}),
        ("第十條之一第三項", {("3",)}),
        ("第10條之一第1項", {("1",)}),
        ("第１０條之１第２項", {("2",)}),
        ("第10條　之1　第1項　第2款", {("1", "2")}),
        ("第 10 條之 1 第 4 項", {("4",)}),
        ("第10條之1第1項第1款、第10條之1第3項", {("1", "1"), ("3",)}),
        ("tw/statute/j0040051/10-1(2), 第10條之1第3項", {("2",), ("3",)}),
        # Abbreviated items resolve against the preceding item.
        ("第10條之1第1項本文、第1款及第2款", {("1",), ("1", "1"), ("1", "2")}),
    ],
)
def test_chinese_citations_of_this_article_are_read(text, paths):
    assert _cited(text) == paths


@pytest.mark.parametrize(
    "text",
    [
        "第10條第3項",  # 之 missing: another article
        "第10條之2第3項",  # 之 mismatch
        "第9條之1第3項",  # article mismatch
        "第3項",  # no article: relative forms are not read
        "前項",
        "第10條之1",  # names no branch
        "第10條之1第9項",  # no such branch
        "第10條之1第2款",  # several 項: a 款 needs its 項
        "第10條之1第1項第1目",  # skips the 款
        "第10條之1第01項",  # leading zero
        "第10條之1第十十項",  # outside the numeral grammar
        "10-1(3)",
    ],
)
def test_other_citations_are_not_read(text):
    assert _cited(text) == set()


def test_a_one_paragraph_article_reads_its_subparagraph_citations():
    unit = "tw/statute/j0040051/5"

    assert _cited("第5條第2款", citation=unit, source=SINGLE_PARAGRAPH) == {("2",)}
    # Its only 項 has no branch; 第5條第2項 names nothing here.
    assert _cited("第5條第2項", citation=unit, source=SINGLE_PARAGRAPH) == set()
    assert _cited("第5條之1第2款", citation=unit, source=SINGLE_PARAGRAPH) == set()


def test_an_underivable_unit_article_reads_nothing():
    unit = "tw/statute/j0040051/article-ten"

    assert _cited("第10條之1第3項", citation=unit) == set()


def test_chinese_citations_are_tw_only():
    branches = sc.recognize_source_structure(ARTICLE_10_1, corpus_citation_path=STATUTE)
    for citation in ("us/statute/26/10-1", "de/statutes/estg/10-1", "uk/a/10-1"):
        assert (
            sc._paths_from_source_reference(
                "第10條之1第3項", corpus_citation_path=citation, branches=branches
            )
            == set()
        )
        for text in ("(a)(1) rule", f"{citation}(a)", "第10條之1第3項 (a)"):
            assert sc._paths_from_source_reference(
                text, corpus_citation_path=citation, branches=branches
            ) == sc._paths_from_source_reference(text, corpus_citation_path=citation)


def test_a_reason_binds_a_chinese_citation_of_exactly_that_branch():
    branches = sc.recognize_source_structure(ARTICLE_10_1, corpus_citation_path=STATUTE)

    def cites(reason, path, **kwargs):
        return sc._reason_cites_exact_current_statute_branch(
            reason,
            corpus_citation_path=STATUTE,
            path=path,
            strict_terminal=True,
            **kwargs,
        )

    reason = "第10條之1第4項 delegates the procedure to an implementing regulation."
    assert cites(reason, ("4",), taiwan_branches=branches)
    assert not cites(reason, ("4",))  # without the unit's branches: not read
    assert not cites(reason, ("3",), taiwan_branches=branches)
    assert not cites("第10條之1第1項第2款", ("1",), taiwan_branches=branches)
    assert cites(
        "第10條之1第4項", ("4",), taiwan_branches=branches, citation_must_start=True
    )
    assert not cites(
        "See 第10條之1第4項", ("4",), taiwan_branches=branches, citation_must_start=True
    )
    assert not cites(
        "第10條之1第4項 is cited",
        ("4",),
        taiwan_branches=branches,
        citation_must_end=True,
    )


def test_hostile_citation_text_is_read_in_linear_time():
    branches = sc.recognize_source_structure(ARTICLE_10_1, corpus_citation_path=STATUTE)
    texts = [
        "第10條之1第" * 50_000,
        "第" + "一" * 200_000 + "條",
        "第10條之1第1項" * 20_000,
        ("第 　" * 3 + "10") * 30_000,
    ]
    started = time.perf_counter()
    for text in texts:
        sc._paths_from_source_reference(
            text, corpus_citation_path=STATUTE, branches=branches
        )
    assert time.perf_counter() - started < 5
