"""A landed module turns red only when a paragraph that it cites is encoded.

7 USC 2015(b)(1) cites "subsection (b) or (c) of section 2024". Its local
names carry the bare section (``section_2024_item_value``), so the encoded
cross-reference check looked for ``statutes/7/2024`` and found the section
directory as soon as any paragraph landed: a new 2024(e) turned 2015(b)(1)
red. Every citation that is not exact keeps the whole section as its target.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness.validator_pipeline import (
    ValidatorPipeline,
    _exact_paragraph_citations_of_section,
    find_missing_same_section_subsection_import_issues,
)

LANDED = "statutes/7/2015/b/1.yaml"
CITES_B_OR_C = (
    "A person is ineligible on a conviction of an offense under subsection (b) "
    "or (c) of section 2024 of this title involving an item covered by "
    "subsection (b) or (c) of section 2024 of this title having a value of "
    "$500 or more."
)
ENCODED = "format: rulespec/v1\nrules: []\n"


def _issues(
    tmp_path,
    source: str,
    *encoded: str,
    name: str = "section_2024_item_value",
    landed: str = LANDED,
) -> list[str]:
    repo = tmp_path / "rulespec-us" / "us"
    rules_file = repo / landed
    rules_file.parent.mkdir(parents=True)
    rules_file.write_text(
        "format: rulespec/v1\n"
        "module:\n"
        "  summary: |-\n"
        f"    {source}\n"
        "rules:\n"
        "  - name: permanent_disqualification_applies\n"
        "    kind: derived\n"
        "    entity: Person\n"
        "    dtype: Judgment\n"
        "    period: Year\n"
        "    versions:\n"
        "      - effective_from: '2026-01-01'\n"
        f"        formula: {name} >= 500\n"
    )
    for path in encoded:
        target = repo / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(ENCODED)
    pipeline = object.__new__(ValidatorPipeline)
    pipeline.policy_repo_path = repo
    pipeline.rulespec_dependency_roots = ()
    return pipeline._check_encoded_cross_reference_placeholders(rules_file)


# --- The landed module stays green when another paragraph lands ---------------


@pytest.mark.parametrize(
    "source",
    [
        CITES_B_OR_C,
        "A conviction under section 2024(b) or (c) of this title disqualifies.",
        "A conviction under section 2024(b)(1), (b)(2), or (c) disqualifies.",
        "A conviction under paragraph (1) of subsection (b) of section 2024.",
    ],
)
def test_an_uncited_paragraph_does_not_turn_the_module_red(tmp_path, source):
    assert _issues(tmp_path, source, "statutes/7/2024/e.yaml") == []


def test_the_module_is_green_before_anything_of_the_section_lands(tmp_path):
    assert _issues(tmp_path, CITES_B_OR_C) == []


# --- Known-bad: the cited paragraph, an ancestor or a descendant lands --------


@pytest.mark.parametrize(
    "encoded",
    [
        "statutes/7/2024/b.yaml",
        "statutes/7/2024/c.yaml",
        "statutes/7/2024/b/1.yaml",
        "statutes/7/2024/c/2/A.yaml",
        "statutes/7/2024.yaml",
    ],
)
def test_a_cited_paragraph_still_refuses(tmp_path, encoded):
    issues = _issues(tmp_path, CITES_B_OR_C, "statutes/7/2024/e.yaml", encoded)
    assert len(issues) == 1
    assert "section_2024_item_value" in issues[0]
    assert "Import `statutes/7/2024`" in issues[0]


def test_an_ancestor_of_a_deep_citation_still_refuses(tmp_path):
    source = "A conviction under section 2024(b)(1) of this title disqualifies."
    assert _issues(tmp_path, source, "statutes/7/2024/b.yaml")


def test_a_sibling_of_a_deep_citation_does_not(tmp_path):
    source = "A conviction under section 2024(b)(1) of this title disqualifies."
    assert _issues(tmp_path, source, "statutes/7/2024/b/2.yaml") == []


def test_a_module_that_cites_the_new_paragraph_still_refuses(tmp_path):
    source = "A notice under subsection (e) of section 2024 has an item value."
    assert _issues(tmp_path, source, "statutes/7/2024/e.yaml")


def test_a_letter_case_difference_still_refuses(tmp_path):
    source = "A conviction under section 2024(b)(i) of this title disqualifies."
    assert _issues(tmp_path, source, "statutes/7/2024/b/I.yaml")


# --- Known-bad: the citation is not exact, so the whole section is its target -


@pytest.mark.parametrize(
    "source",
    [
        # The bare section, alone and beside an exact citation.
        "A conviction under section 2024 of this title disqualifies.",
        "Under section 2024(b), or otherwise under section 2024, it applies.",
        "An offense in sections 2023 and 2024 of this title disqualifies.",
        # A back reference to the whole section.
        "A conviction under section 2024(b), or a fine under such section.",
        "A conviction under section 2024(b) or subsection (e) of that section.",
        "A conviction under section 2024(b) or subsection (e) thereof counts.",
        # A range, an exclusion, or a list that is not read.
        "A conviction under subsections (b) through (e) of section 2024.",
        "A conviction under section 2024(b) through (e) disqualifies.",
        "A conviction under section 2024(b)-(e) disqualifies.",
        "A conviction under section 2024(b)\N{EN DASH}(e) disqualifies.",
        "A conviction under section 2024(b) and/or (e) disqualifies.",
        "A conviction under subsection (b) and/or (e) of section 2024.",
        "A conviction under section 2024(b), as well as (e), disqualifies.",
        "A conviction under section 2024 (b) of this title disqualifies.",
        # A list marker behind the citation is not told apart from it.
        "A conviction under section 2024(b). (1) A household is ineligible.",
        # A neighbouring citation that may share the section.
        "A conviction under subsection (e) or subsection (b) of section 2024.",
        "A conviction under subsection (e), or under subsection (b), of section 2024.",
        "A notice under subsection (e), or under subsection (b) of section 2024.",
        # The unit of the citation is not given from the section down.
        "A conviction under subparagraph (A) of section 2024 disqualifies.",
        # The number is also something else.
        "In 2024 a conviction under section 2024(b) disqualifies.",
    ],
)
def test_a_citation_that_is_not_exact_still_refuses(tmp_path, source):
    assert _exact_paragraph_citations_of_section("2024", source) is None
    assert _issues(tmp_path, source, "statutes/7/2024/e.yaml")


def test_a_name_with_a_paragraph_keeps_that_paragraph(tmp_path):
    """The name says (e), the source only (b): the disagreement refuses."""
    source = "A conviction under section 2024(b) of this title disqualifies."
    assert _issues(
        tmp_path, source, "statutes/7/2024/e.yaml", name="section_2024_e_item_value"
    )


def test_a_paragraph_of_the_current_section_keeps_its_target(tmp_path):
    source = "Subject to subsection (d), a person under section 2015(d)(2) is in."
    assert _issues(
        tmp_path, source, "statutes/7/2015/d/1.yaml", name="subsection_d_item_value"
    )


def test_a_source_that_requires_the_upstream_still_refuses(tmp_path):
    """Before and after the landing: the text itself asks for the import."""
    source = "The term item has the same meaning as in section 2024(b)."
    for encoded in ((), ("statutes/7/2024/e.yaml",)):
        case = tmp_path / str(len(encoded))
        case.mkdir()
        issues = _issues(case, source, *encoded)
        assert len(issues) == 1 and "Encode `statutes/7/2024` first" in issues[0]


# --- The sibling check is a different check and does not change ---------------


@pytest.mark.parametrize("sibling", ["b.yaml", "b/10.yaml"])
def test_the_same_section_sibling_check_still_refuses(tmp_path, sibling):
    repo = tmp_path / "rulespec-us" / "us"
    rules_file = repo / "regulations/7-cfr/273/5/a.yaml"
    rules_file.parent.mkdir(parents=True)
    content = (
        "format: rulespec/v1\n"
        "module:\n"
        "  summary: |-\n"
        "    A student is ineligible unless the student meets an exemption in\n"
        "    paragraph (b) of this section.\n"
        "rules:\n"
        "  - name: student_eligible\n"
        "    kind: derived\n"
        "    entity: Person\n"
        "    dtype: Judgment\n"
        "    period: Month\n"
        "    versions:\n"
        "      - effective_from: '2026-01-01'\n"
        "        formula: student_meets_exemption\n"
    )
    rules_file.write_text(content)

    def issues() -> list[str]:
        return find_missing_same_section_subsection_import_issues(
            content, rules_file=rules_file, policy_repo_path=repo
        )

    assert issues() == []
    target = repo / "regulations/7-cfr/273/5" / sibling
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(ENCODED)
    assert len(issues()) == 1


# --- The reader of the citations ----------------------------------------------


@pytest.mark.parametrize(
    "source, cited",
    [
        (CITES_B_OR_C, {("b",), ("c",)}),
        ("under section 2024(b)(1), (2), and (c)", {("b", "1"), ("2",), ("c",)}),
        ("paragraph (1) of section 2024(b)", {("b",)}),
        ("sections 2023 and 2024(b)", {("b",)}),
    ],
)
def test_exact_citations(source, cited):
    assert _exact_paragraph_citations_of_section("2024", source) == cited
