"""Whole-string grammars for Chinese-form citations (review rounds 1-3).

`source:` reads a Chinese-form citation only when the entire string is a list
of this unit's citations; a `reason` reads one only when it starts with it.
Every input the reviews raised is in one table.
"""

from __future__ import annotations

import functools
import hashlib
import re

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.evals import EvalWorkspace

STATUTE = "tw/statute/j0040051/10-1"


def _doc(*blocks: str) -> str:
    return "\n\n".join(blocks)


ARTICLE = _doc(
    "公司得選擇下列方式之一抵減：",
    "一、於支出金額百分之五限度內抵減：",
    "（一）當年度。",
    "二、於支出金額百分之三限度內抵減。",
    "其合計得抵減總額以百分之五十為限。",
    "第一項所稱智慧機械，指運用機器人之技術元素。",
)
BRANCHES = sc.recognize_source_structure(ARTICLE, corpus_citation_path=STATUTE)

READ_SOURCES = [
    ("第10條之1第3項", {("3",)}),
    ("第十條之一第三項", {("3",)}),
    ("第10條之一第1項", {("1",)}),
    ("第１０條之１第２項", {("2",)}),
    ("第10條　之1　第1項　第2款", {("1", "2")}),
    ("第 10 條之 1 第 2 項", {("2",)}),
    ("  第10條之1第1項  ", {("1",)}),
    ("本條例第10條之1第3項", {("3",)}),
    ("本法第10條之1第2項", {("2",)}),
    ("第10條之1第1項本文", {("1",)}),
    ("第10條之1第1項但書", {("1",)}),
    ("第10條之1第1項第1款第1目", {("1", "1", "1")}),
    ("第10條之1第1項、第10條之1第3項", {("1",), ("3",)}),
    ("第10條之1第1項及第10條之1第3項", {("1",), ("3",)}),
    ("第10條之1第1項本文；第10條之1第2項", {("1",), ("2",)}),
    ("tw/statute/j0040051/10-1(2), 第10條之1第3項", {("2",), ("3",)}),
    ("第10條之1第1項第1款、tw/statute/j0040051/10-1/3", {("1", "1"), ("3",)}),
    # Abbreviated items, resolved against the immediately preceding item.
    ("第10條之1第1項、第3項", {("1",), ("3",)}),
    ("第10條之1第1項第1款及第2款", {("1", "1"), ("1", "2")}),
    ("第10條之1第1項本文、第1款及第2款", {("1",), ("1", "1"), ("1", "2")}),
    ("第10條之1第1項、第1款", {("1",), ("1", "1")}),
    ("第10條之1第1項第1款、第1目", {("1", "1"), ("1", "1", "1")}),
    ("第10條之1第1項第2款、第1款第1目", {("1", "2"), ("1", "1", "1")}),
    ("第10條之1第2項、第3項、第1項第2款", {("2",), ("3",), ("1", "2")}),
    ("本條例第10條之1第1項、第2項", {("1",), ("2",)}),
    ("第10條之1第1項、第3項；第10條之1第1項第2款", {("1",), ("3",), ("1", "2")}),
    (
        "第10條之1第1項本文、第1款及第2款；第2項",
        {("1",), ("1", "1"), ("1", "2"), ("2",)},
    ),
    ("第10條之1第1項第1款第1目、第3項", {("1", "1", "1"), ("3",)}),
]
ABBREVIATED_UNREAD = [
    "第3項",  # no preceding item
    "第10條之1第1項第1款第1目、第2款",  # a 款 after a 目-level item
    "第10條之1第1項、第1目",  # skips the 款 level
    "第10條之1第1項、第1款第1目第1目",  # levels out of order
    "tw/statute/j0040051/10-1(1), 第2款",  # after a path-form item
    "第10條之1第1項、tw/statute/j0040051/10-1(3), 第2款",
    "第10條之1第1項、第9項",  # inherited path does not exist
    "第10條之1第2項、第1款",  # 項2 has no 款
    "第10條之1第1項第1款、第5款",  # no 款5
    "第10條之1第1項至第3項",  # ranges stay unread (a limit)
    "第10條之1第1項、第3項至第5項",
    "所得稅法第9條第1項、第3項",
    "第10條之1第9項、第10條之1第1項",  # one unfound branch: nothing read
]


@pytest.mark.parametrize("text", ABBREVIATED_UNREAD)
def test_unresolvable_abbreviated_items_leave_the_string_unread(text):
    # No Chinese-form citation is read; only main's path-form reading remains.
    assert sc._paths_from_source_reference(
        text, corpus_citation_path=STATUTE, branches=BRANCHES
    ) == sc._paths_from_source_reference(text, corpus_citation_path=STATUTE)


@pytest.mark.parametrize(
    "text",
    [
        "第10條之1第1項、第1目",  # a skipped level
        "第10條之1第1項第1款第1目、第2款",  # a 款 after a 目
        "第10條之1第1項、第1款第1款",  # levels out of order
        "第10條之1第1項、第1目第1款",
        "第10條之1第1項、tw/statute/j0040051/10-1(3), 第2款",  # after a path
    ],
)
def test_wrong_inheritance_is_refused_before_any_branch_check(text):
    from axiom_encode.taiwan_article_structure import taiwan_source_citations

    assert taiwan_source_citations(text, STATUTE) == ()


UNREAD_SOURCES = [
    # Round 1.
    "所得稅法第10條之1第1項",
    "同法第10條之1第1項",
    "所得稅法 第10條之1第1項",
    "依所得稅法第9條及第10條之1第1項",
    "所得稅法第9條、第10條之1第1項",
    "本辦法第10條之1第1項",
    "憲法增修條文第10條之1第1項",
    "產業創新條例施行細則第10條之1第1項",
    "per第10條之1第1項",
    "第10條之1第1項第1款第1目之1",
    "第10條之1第1項之1",
    "第10條之1第1項第1款第1目第2條",
    "第10條第3項",
    "第10條之2第3項",
    "第9條之1第3項",
    "第3項",
    "前項",
    "第10條之1",
    "第10條之1第9項",
    "第10條之1第2款",
    "第10條之1第1項第1目",
    "第10條之1第01項",
    "第10條之1第十十項",
    # Round 2.
    "教育基本法第10條之1第1項",
    "所得稅法（第10條之1第1項）",
    "所得稅法：第10條之1第1項",
    "所得稅法第9條第1項、第3項及第10條之1第1項",
    "所得稅法第9條；第10條之1第1項",
    "依第10條之1第1項規定",
    "（第10條之1第1項）",
    "產業創新條例第10條之1第1項",
    "第10條之1第1項所稱智慧機械",
    "第10條之1第1項 所定之辦法",
    "第10條之1第1項第1款第1目    之1",
    "第10條之1第1項第1款第1目\n之1",
    "第10條之1第1項第1款第1目 之1",
    # Round 3.
    "Income Tax Act, 第10條之1第1項",
    "tw/statute/g0340003/10-1, 第10條之1第1項",
    "所得稅法第9條(1)、第10條之1第2項",
    "第10條之1第1項, Income Tax Act",
    "第10條之1第1項、",
    "第10條之1第1項 see note",
]


@pytest.mark.parametrize(("text", "paths"), READ_SOURCES)
def test_sources_that_are_wholly_this_units_citations_are_read(text, paths):
    assert (
        sc._paths_from_source_reference(
            text,
            corpus_citation_path=STATUTE,
            branches=BRANCHES,
            list_continuations=True,
        )
        == paths
    )


@pytest.mark.parametrize("text", UNREAD_SOURCES)
def test_any_other_source_text_reads_no_chinese_citation(text):
    paths = sc._paths_from_source_reference(
        text, corpus_citation_path=STATUTE, branches=BRANCHES
    )
    # Only the path form of main may read anything; no Chinese citation does.
    assert paths == sc._paths_from_source_reference(text, corpus_citation_path=STATUTE)


def _reason_cites(text: str, path: tuple[str, ...]) -> bool:
    return sc._reason_cites_exact_current_statute_branch(
        text, corpus_citation_path=STATUTE, path=path, strict_terminal=True
    )


# Review round 4: a deferral reason reads no Chinese-form citation at all. It
# cites a branch only in the path form, which carries the instrument itself.
REASONS = [
    # Round 4: postfixed foreign qualifiers.
    ("第10條之1第2項 of the Income Tax Act cannot be encoded.", ("2",)),
    ("第10條之1第2項 （所得稅法） cannot be encoded.", ("2",)),
    # Rounds 1-3: leading, qualified, embedded and abbreviated citations.
    ("第10條之1第1項 cannot be encoded.", ("1",)),
    ("  本條例第10條之1第2項 cannot be encoded.", ("2",)),
    ("第10條之1第1項：cannot be encoded.", ("1",)),
    ("第10條之1第1項，所定之辦法尚未編碼。", ("1",)),
    ("第10條之1第1項第1款第1目 cannot be encoded.", ("1", "1", "1")),
    ("第10條之1第4項 delegates the procedure.", ("4",)),
    ("第3項 cannot be encoded.", ("3",)),
    ("所得稅法（第9條；第10條之1第2項） cannot be encoded.", ("2",)),
    ("所得稅法第9條(1)、第10條之1第2項 cannot be encoded.", ("2",)),
    ("Income Tax Act, 第10條之1第1項 cannot be encoded.", ("1",)),
    ("tw/statute/g0340003/10-1, 第10條之1第1項 cannot be encoded.", ("1",)),
    ("教育基本法第10條之1第1項 cannot be encoded.", ("1",)),
    ("所得稅法（第10條之1第1項） cannot be encoded.", ("1",)),
    ("所得稅法：第10條之1第1項 cannot be encoded.", ("1",)),
    ("所得稅法第9條第1項、第3項及第10條之1第1項 cannot.", ("1",)),
    ("所得稅法 第10條之1第1項 cannot be encoded.", ("1",)),
    ("Cannot be encoded until 第10條之1第1項 is read.", ("1",)),
    ("Cannot be encoded until 本條例第10條之1第1項 is read.", ("1",)),
    ("所得稅法 applies. 第10條之1第1項 cannot be encoded.", ("1",)),
    ("per第10條之1第1項 cannot be encoded.", ("1",)),
    ("第10條之1第1項第1款第1目 之1 cannot be encoded.", ("1", "1", "1")),
    ("第10條之1第1項之規定 cannot be encoded.", ("1",)),
]


@pytest.mark.parametrize(("text", "path"), REASONS)
def test_a_reason_reads_no_chinese_citation(text, path):
    assert not _reason_cites(text, path)


@pytest.mark.parametrize(
    ("text", "path"),
    [
        ("tw/statute/j0040051/10-1(2) cannot be encoded.", ("2",)),
        (
            "Cannot be encoded until tw/statute/j0040051/10-1(1)(1)(1) is.",
            ("1", "1", "1"),
        ),
    ],
)
def test_a_reason_reads_the_path_form(text, path):
    assert _reason_cites(text, path)


@pytest.mark.parametrize(
    "reason",
    [
        "第10條之1第2項 of the Income Tax Act cannot be encoded because the "
        "runtime lacks an agency report document-submission capability.",
        "第10條之1第2項 （所得稅法） cannot be encoded because the runtime lacks "
        "an agency report document-submission capability.",
    ],
)
def test_the_reviewers_postfixed_qualifiers_do_not_authorize_the_deferral(reason):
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
                    "reason": reason,
                }
            ]
        },
    }

    covered, issues = sc._deferred_coverage(
        payload, corpus_citation_path=STATUTE, source_text=source, branches=branches
    )

    assert covered == set()
    assert [issue.check for issue in issues] == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]
    assert "is read in `source:` only" in str(issues[0])


def test_the_reviewers_foreign_reason_does_not_authorize_the_deferral():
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
                    "reason": "所得稅法（第9條；第10條之1第2項） cannot be encoded "
                    "because the runtime lacks an agency report "
                    "document-submission capability.",
                }
            ]
        },
    }

    covered, issues = sc._deferred_coverage(
        payload, corpus_citation_path=STATUTE, source_text=source, branches=branches
    )

    assert covered != {("2",)}
    assert [issue.check for issue in issues] == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]
    assert "is read in `source:` only" in str(issues[0])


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
CITATIONS = {
    "one": ("第10條之1第1項第1款", "第10條之1第3項"),
    "two": ("第10條之1第1項第2款",),
    "three": ("第10條之1第1項", "第10條之1第2項"),
}


def _structure_findings(prefix: str) -> list[str]:
    module = _MODULE.format(
        **{
            key: "'" + "、".join(f"{prefix}{citation}" for citation in values) + "'"
            for key, values in CITATIONS.items()
        }
    )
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


@pytest.mark.parametrize(
    ("prefix", "count"),
    [
        ("", 0),
        ("本條例", 0),
        ("Income Tax Act, ", 5),
        ("tw/statute/g0340003/10-1, ", 5),
        ("所得稅法", 5),
    ],
)
def test_prefixing_every_citation_with_another_instrument_returns_the_findings(
    prefix, count
):
    assert len(_structure_findings(prefix)) == count


# --- Checklist: raw attested path, excerpt and total size -------------------


def _prompt(tmp_path, source: str, requested: str) -> str:
    source_file = tmp_path / "source.txt"
    source_file.write_text(source)
    workspace = EvalWorkspace(
        root=tmp_path,
        source_text_file=source_file,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {
                "requested_corpus_citation_path": requested,
                "resolved_text_sha256": hashlib.sha256(source.encode()).hexdigest(),
            }
        },
    )
    return evals._build_eval_prompt(
        citation=requested.strip(),
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="a.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=True,
    )


def test_a_padded_attested_path_gets_no_taiwan_checklist(tmp_path):
    source = "甲。\n\n乙。"

    assert "TAIWAN PARAGRAPH" in _prompt(tmp_path, source, STATUTE)
    assert "TAIWAN PARAGRAPH" not in _prompt(tmp_path, source, " " + STATUTE)
    assert "TAIWAN PARAGRAPH" not in _prompt(tmp_path, source, STATUTE + " ")


def test_sixty_long_paragraphs_keep_the_checklist_bounded(tmp_path):
    paragraph = "申請人應依規定辦理" * 30 + "。"
    source = _doc(*([paragraph] * 60))
    prompt = _prompt(tmp_path, source, STATUTE)
    start = prompt.index("=== BEGIN TAIWAN PARAGRAPH")
    checklist = prompt[start : prompt.index("=== END TAIWAN PARAGRAPH", start)]
    rows = re.findall(r"^\s*- `[^`]+` or `[^`]+` \([^)]*\): (.*)$", checklist, re.M)

    assert len(rows) == 60
    assert all(len(row) <= 60 for row in rows)
    assert len(checklist) < 10_000


# --- Review round 4: abbreviated items and the principal-output restriction -

AGE_SOURCE = _doc("申請人年齡應滿十八歲。", "在監服刑者不得申請。")
AGE_MODULE = """\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: tw/statute/j0040051/10-1
rules:
- name: age_threshold
  kind: {kind}
  dtype: Integer
  source: {source}
  versions:
  - effective_from: '2025-01-01'
    formula: '18'
"""


def _age_structure_findings(kind: str, source: str) -> list[str]:
    profile = vp._numeric_profile_for_citation_path(STATUTE)
    module = AGE_MODULE.format(kind=kind, source=source)
    if kind == "derived":
        module = module.replace(
            "  dtype: Integer\n", "  entity: Person\n  dtype: Integer\n  period: Year\n"
        )
    analysis = sc.analyze_complete_source_unit(
        module,
        AGE_SOURCE,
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


@pytest.mark.parametrize(
    "source",
    ["第10條之1第1項、第2項", "tw/statute/j0040051/10-1(1), (2)"],
)
def test_a_parameter_does_not_cover_an_abbreviated_list_item(source):
    findings = _age_structure_findings("parameter", source)

    assert len(findings) == 1
    assert "10-1(2) [第2項]" in findings[0]


def test_a_parameter_covers_every_full_citation_it_lists():
    assert _age_structure_findings("parameter", "第10條之1第1項、第10條之1第2項") == []


def test_a_derived_rule_covers_an_abbreviated_list_item():
    assert _age_structure_findings("derived", "第10條之1第1項、第2項") == []


def test_list_continuations_gate_only_abbreviated_items():
    branches = sc.recognize_source_structure(AGE_SOURCE, corpus_citation_path=STATUTE)

    def paths(text, continuations):
        return sc._paths_from_source_reference(
            text,
            corpus_citation_path=STATUTE,
            branches=branches,
            list_continuations=continuations,
        )

    assert paths("第10條之1第1項、第2項", False) == {("1",)}
    assert paths("第10條之1第1項、第2項", True) == {("1",), ("2",)}
    # A string with an unfound branch is still read whole or not at all.
    assert paths("第10條之1第1項、第3項", False) == set()
