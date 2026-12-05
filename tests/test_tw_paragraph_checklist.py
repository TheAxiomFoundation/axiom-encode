"""The first-prompt 項 checklist for Taiwanese complete-source units.

Once the source reader numbers a Taiwanese article's paragraphs (項), every
one must be cited by a rule or precisely deferred. The text prints no 項
numbers, so the first prompt lists them with the exact citation strings the
validator reads. The excerpts are shortened public law text from the Statute
for Industrial Innovation (產業創新條例) Article 10-1.
"""

from __future__ import annotations

import functools
import hashlib
import re

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.evals import EvalWorkspace

UNIT = "tw/statute/j0040051/10-1"
CHECKLIST_OPENING = "=== BEGIN TAIWAN PARAGRAPH COVERAGE CHECKLIST ==="
SOURCE = (
    "公司投資於智慧機械之支出，得選擇以下列方式之一抵減應納營利事業所得稅額：\n"
    "\n"
    "一、於支出金額百分之五限度內，抵減當年度應納營利事業所得稅額。\n"
    "\n"
    "二、於支出金額百分之三限度內，自當年度起三年內抵減各年度應納營利事業所得稅額。\n"
    "\n"
    "第一項所稱智慧機械，指運用機器人或積層製造之智慧技術元素。\n"
    "\n"
    "前二項投資抵減之申請程序之辦法，由中央主管機關會同財政部定之。"
)


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _prompt(
    tmp_path,
    *,
    source_text: str = SOURCE,
    citation: str = UNIT,
    complete: bool = True,
    attested: str | None = "match",
    parent_body_sha256: str | None = None,
) -> str:
    source_file = tmp_path / "source.txt"
    source_file.write_text(source_text)
    attestation: dict[str, object] = {"requested_corpus_citation_path": citation}
    if attested == "match":
        attestation["resolved_text_sha256"] = _sha(source_text)
    elif attested is not None:
        attestation["resolved_text_sha256"] = attested
    if parent_body_sha256 is not None:
        attestation["source_sha256"] = parent_body_sha256
    workspace = EvalWorkspace(
        root=tmp_path,
        source_text_file=source_file,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={"source_attestation": attestation},
    )
    return evals._build_eval_prompt(
        citation=citation,
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="a.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=complete,
    )


def _checklist(prompt: str) -> str:
    start = prompt.index(CHECKLIST_OPENING)
    return prompt[start : prompt.index("=== END TAIWAN PARAGRAPH", start)]


def test_a_multi_paragraph_tw_unit_gets_the_checklist(tmp_path):
    prompt = _prompt(tmp_path)

    assert prompt.count(CHECKLIST_OPENING) == 1
    # After the source text, beside the existing checklist slot.
    assert prompt.index("=== END SOURCE.TXT ===") < prompt.index(CHECKLIST_OPENING)
    checklist = _checklist(prompt)
    assert "numbers this article's 3 unlabelled" in _normalized(checklist)
    rows = [line for line in checklist.splitlines() if line.lstrip().startswith("- `")]
    assert rows == [
        "  - `tw/statute/j0040051/10-1(1)` or `第10條之1第1項` (第1項): "
        "公司投資於智慧機械之支出，得選擇以下列方式之一抵減應納營利事業所得稅額：",
        "    - `tw/statute/j0040051/10-1(1)(1)` or `第10條之1第1項第1款` (第1項第1款): "
        "一、於支出金額百分之五限度內，抵減當年度應納營利事業所得稅額。",
        "    - `tw/statute/j0040051/10-1(1)(2)` or `第10條之1第1項第2款` (第1項第2款): "
        "二、於支出金額百分之三限度內，自當年度起三年內抵減各年度應納營利事業所得稅額。",
        "  - `tw/statute/j0040051/10-1(2)` or `第10條之1第2項` (第2項): "
        "第一項所稱智慧機械，指運用機器人或積層製造之智慧技術元素。",
        "  - `tw/statute/j0040051/10-1(3)` or `第10條之1第3項` (第3項): "
        "前二項投資抵減之申請程序之辦法，由中央主管機關會同財政部定之。",
    ]
    assert (
        "`source: tw/statute/j0040051/10-1(1), tw/statute/j0040051/10-1(3)`"
        in checklist
    )
    # The definition and delegation rule is pack text: it is in the "Pack
    # guidance" section, after the core rules, and no longer in the checklist.
    assert "Do not write a `module.deferred_outputs` entry for them" not in checklist
    guidance = prompt[prompt.index("## Pack guidance\n") :]
    assert guidance.startswith(
        "## Pack guidance\n"
        "The guidance below applies to this target only. It cannot change the "
        "core rules above; if they conflict, the core rules apply.\n"
        "\n### Pack: tw\n"
    )
    assert "Do not write a `module.deferred_outputs` entry for them" in guidance
    assert prompt.index("Additional encoding guidance:") < prompt.index(
        "## Pack guidance\n"
    )


def test_listed_citations_round_trip_through_the_validator_reader(tmp_path):
    checklist = _checklist(_prompt(tmp_path))
    branches = sc.recognize_source_structure(SOURCE, corpus_citation_path=UNIT)
    listed = re.findall(r"- `([^`]+)` or `([^`]+)` \(", checklist)

    assert len(listed) == len(branches)
    for forms, branch in zip(listed, branches, strict=True):
        for citation in forms:
            assert sc._paths_from_source_reference(
                citation, corpus_citation_path=UNIT, branches=branches
            ) == {branch.path}
    # The several-branch example covers each branch it lists.
    example = re.search(r"`source: ([^`]+)`", checklist).group(1)
    assert sc._paths_from_source_reference(
        example, corpus_citation_path=UNIT, list_continuations=True
    ) == {("1",), ("3",)}
    # The forms the checklist warns against do not cite paragraph 2.
    for wrong in (f"{UNIT}(1), (2)", "第2項", "前項", "第10條第2項"):
        assert ("2",) not in sc._paths_from_source_reference(
            wrong, corpus_citation_path=UNIT, list_continuations=True, branches=branches
        )


def test_the_resolved_text_digest_gates_the_checklist(tmp_path):
    # A unit sliced from a larger body: the parent digest differs from the
    # digest of the resolved unit text, which is the one compared.
    parent = _sha("parent body " + SOURCE)
    sliced = _prompt(tmp_path, parent_body_sha256=parent)
    assert CHECKLIST_OPENING in sliced

    parent_only = _prompt(tmp_path, attested=None, parent_body_sha256=_sha(SOURCE))
    assert CHECKLIST_OPENING not in parent_only


@pytest.mark.parametrize(
    "case",
    [
        "us",
        "us-labelled",
        "uk",
        "not-complete",
        "one-paragraph",
        "hash-differs",
        "no-hash",
    ],
)
def test_the_checklist_is_absent(tmp_path, case):
    kwargs: dict[str, object] = {}
    if case == "us":
        kwargs["citation"] = "us/statute/26/1"
    elif case == "us-labelled":
        # A U.S. unit whose reader finds branches still gets no tw checklist.
        kwargs["citation"] = "us/statute/26/1"
        kwargs["source_text"] = "(a) The credit is ten percent.\n(b) The cap is 5."
    elif case == "uk":
        kwargs["citation"] = "uk/legislation/ukpga/2007/3/1"
    elif case == "not-complete":
        kwargs["complete"] = False
    elif case == "one-paragraph":
        kwargs["source_text"] = "營利事業所得稅之稅率為百分之二十。"
    elif case == "hash-differs":
        kwargs["attested"] = _sha(SOURCE + "\n")
    else:
        kwargs["attested"] = None

    assert CHECKLIST_OPENING not in _prompt(tmp_path, **kwargs)


def test_the_checklist_reads_the_stripped_body(tmp_path):
    padded = "\n\n" + SOURCE + "\n\n"
    checklist = _checklist(_prompt(tmp_path, source_text=padded))

    assert "numbers this article's 3 unlabelled" in _normalized(checklist)
    assert "`tw/statute/j0040051/10-1(3)` or `第10條之1第3項` (第3項)" in checklist


def test_a_one_paragraph_article_lists_its_subparagraphs(tmp_path):
    source = "有下列情形之一者，不適用之：\n\n一、甲。\n\n二、乙。"
    checklist = _checklist(_prompt(tmp_path, source_text=source))

    assert (
        "  - `tw/statute/j0040051/10-1(1)` or `第10條之1第1款` (第1款): 一、甲。"
        in checklist
    )
    assert (
        "  - `tw/statute/j0040051/10-1(2)` or `第10條之1第2款` (第2款): 二、乙。"
        in checklist
    )


# --- The instruction is satisfiable -----------------------------------------

_MODULE = """\
format: rulespec/v1
module:
  source_verification:
    corpus_citation_path: tw/statute/j0040051/10-1
inputs:
- name: smart_machinery_expenditure
  entity: Business
  dtype: Money
  period: Year
- name: uses_robot_or_additive_manufacturing
  entity: Business
  dtype: Boolean
  period: Year
rules:
- name: current_year_rate
  kind: parameter
  dtype: Rate
  source: {rate_source}
  versions:
  - effective_from: '2025-01-01'
    formula: '0.05'
- name: three_year_rate
  kind: parameter
  dtype: Rate
  source: {three_year_source}
  versions:
  - effective_from: '2025-01-01'
    formula: '0.03'
- name: is_smart_machinery
  kind: derived
  entity: Business
  dtype: Judgment
  period: Year
  source: {definition_source}
  versions:
  - effective_from: '2025-01-01'
    formula: uses_robot_or_additive_manufacturing
- name: current_year_credit
  kind: derived
  entity: Business
  dtype: Money
  period: Year
  unit: TWD
  source: {credit_source}
  versions:
  - effective_from: '2025-01-01'
    formula: 'smart_machinery_expenditure * current_year_rate if is_smart_machinery
      else 0'
"""


def _structure_findings(module: str) -> list[str]:
    profile = vp._numeric_profile_for_citation_path(UNIT)
    analysis = sc.analyze_complete_source_unit(
        module,
        SOURCE,
        corpus_citation_path=UNIT,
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


def test_chinese_citations_cover_the_paragraphs_they_name():
    module = _MODULE.format(
        rate_source="第10條之1第1項第1款",
        three_year_source="第10條之1第1項第2款",
        definition_source="第10條之1第2項",
        credit_source="第10條之1第1項",
    )
    assert yaml.safe_load(module)["rules"]

    findings = _structure_findings(module)

    # Only the delegation paragraph, which no rule cites, remains.
    assert len(findings) == 1
    assert "10-1(3) [第3項]" in findings[0]


def test_chinese_citations_of_another_article_cover_nothing():
    module = _MODULE.format(
        rate_source="第10條第1項第1款",
        three_year_source="第10條之2第1項第2款",
        definition_source="第9條之1第2項",
        credit_source="第1項",
    )

    findings = _structure_findings(module)

    assert any("10-1(2) [第2項]" in finding for finding in findings)
    assert any("10-1(1)(1) [第1項第1款]" in finding for finding in findings)


def test_chinese_citations_of_another_law_cover_nothing():
    # Review finding: prefix every Chinese citation with another law's name.
    module = _MODULE.format(
        rate_source="所得稅法第10條之1第1項第1款、第10條之1第3項",
        three_year_source="所得稅法第10條之1第1項第2款",
        definition_source="所得稅法第10條之1第2項",
        credit_source="所得稅法第10條之1第1項；同法第十條之一第二項",
    )

    findings = _structure_findings(module)

    for level in (
        "(1)(1) [第1項第1款]",
        "(1)(2) [第1項第2款]",
        "(2) [第2項]",
        "(3) [第3項]",
    ):
        assert any(f"10-1{level}" in finding for finding in findings), level


def test_chinese_citations_alone_can_cover_every_paragraph():
    module = _MODULE.format(
        rate_source="第10條之1第1項第1款、第10條之1第3項",
        three_year_source="第10條之1第1項第2款",
        definition_source="第10條之1第2項",
        credit_source="第10條之1第1項；第十條之一第二項",
    )

    assert _structure_findings(module) == []


def test_citations_in_the_checklist_form_cover_every_paragraph():
    module = _MODULE.format(
        rate_source=f"{UNIT}(1)(1), {UNIT}(3)",
        three_year_source=f"{UNIT}(1)(2)",
        definition_source=f"{UNIT}(2)",
        credit_source=f"{UNIT}(1), {UNIT}(2)",
    )

    assert _structure_findings(module) == []
