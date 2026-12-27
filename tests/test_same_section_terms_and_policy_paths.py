"""Which imports the check for same-named terms of another section compares."""

import pytest

from axiom_encode.harness.validator_pipeline import ValidatorPipeline

IRS_2026 = "us:policies/irs/rev-proc-2025-32/section-4/06"


def module(*, imports=(), rule, formula):
    lines = ["format: rulespec/v1"]
    if imports:
        lines += ["imports:", *(f"  - {item}" for item in imports)]
    lines += [
        "rules:",
        f"  - name: {rule}",
        "    kind: derived",
        "    entity: TaxUnit",
        "    dtype: Money",
        "    period: Year",
        "    versions:",
        "      - effective_from: '2026-01-01'",
        f"        formula: {formula}",
    ]
    return "\n".join(lines) + "\n"


@pytest.fixture
def section_32(tmp_path):
    """Two made-up neighbors of the tested module: 32(a) and 32(c)(2)."""
    repo = tmp_path / "rulespec-us"
    section = repo / "statutes/26/32"
    (section / "c").mkdir(parents=True)
    (section / "a.yaml").write_text(module(rule="eitc_maximum", formula="1"))
    (section / "c/2.yaml").write_text(module(rule="earned_income", formula="1"))
    pipeline = ValidatorPipeline(
        policy_repo_path=repo,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        enable_oracles=False,
    )

    def refused(paragraph, *imports):
        """The imports that the check names, each with the term it holds."""
        rules_file = section / f"{paragraph}.yaml"
        names = [item.split("#")[1] for item in imports]
        rules_file.write_text(
            module(imports=imports, rule="amount_here", formula=" + ".join(names))
        )
        issues = pipeline._check_unrelated_same_section_term_imports(rules_file)
        assert all(
            issue.startswith("Unrelated same-section term import: ") for issue in issues
        )
        return [(issue.split("`")[1], issue.split("`")[3]) for issue in issues]

    refused.parts = pipeline._normalized_import_parts
    return refused


@pytest.mark.parametrize(
    "paragraph,name",
    [("b", "eitc_earned_income_amounts"), ("i", "eitc_maximum_investment_income")],
)
def test_a_path_under_policies_is_no_section_of_a_statute(section_32, paragraph, name):
    assert section_32(paragraph, f"{IRS_2026}#{name}") == []
    assert section_32.parts(f"{IRS_2026}#{name}") == (
        "policies",
        "irs",
        "rev-proc-2025-32",
        "section-4",
        "06",
    )


@pytest.mark.parametrize("path", ["us:statutes/26/24/d", "26/24/d"])
def test_another_section_of_the_statute_is_compared(section_32, path):
    other = f"{path}#earned_income_above_the_threshold"
    assert section_32("b", other) == [(other, "earned_income")]
    # The policy import beside it changes nothing.
    published = f"{IRS_2026}#eitc_earned_income_amounts"
    assert section_32("b", published, other) == [(other, "earned_income")]


def test_a_path_without_a_root_is_read_as_a_statute(section_32):
    assert section_32.parts("26/32/c") == ("statutes", "26", "32", "c")
    assert section_32("b", "26/32/c/2#earned_income") == []
