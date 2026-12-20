"""A paragraph of a CFR unit's own section is never a deferral dependency.

The prompt states the rule once, inside the complete-source deferral rules,
for a federal CFR paragraph unit only; every other prompt is unchanged.
The retry text repeats it when a refused CFR reason defers on a paragraph of
the unit's own section. The retry text changes no verdict: the deferral stays
refused exactly as on main.
"""

from __future__ import annotations

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.evals import EvalWorkspace
from axiom_encode.prompts import encoder

UNIT = "us/regulation/7/999/10/a"
ANCHOR = "us:regulations/7-cfr/999/10/a"
SOURCE = (
    "(1) The allotment is the amount calculated in paragraph (e)(1) of this "
    "section.\n\n(2) A household may appeal.\n"
)
RULE = "another paragraph of the unit's own section"
HINT = "This `reason` defers on another paragraph of the unit's own CFR section"


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _prompt(tmp_path, *, complete: bool, unit: str = UNIT) -> str:
    source_file = tmp_path / "source.txt"
    source_file.write_text(SOURCE)
    workspace = EvalWorkspace(
        root=tmp_path,
        source_text_file=source_file,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {"requested_corpus_citation_path": unit}
        },
    )
    return evals._build_eval_prompt(
        citation=unit,
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="a.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=complete,
    )


def test_prompt_version_names_the_change():
    assert encoder.__version__ >= 10


def test_complete_source_prompt_states_the_own_section_rule(tmp_path):
    normalized = _normalized(_prompt(tmp_path, complete=True))
    assert normalized.count(RULE) == 1
    for sentence in (
        "In this U.S. regulation paragraph unit, another paragraph of the unit's "
        "own section (`paragraph (e)(1) of this section`, or a `§`/CFR citation "
        "with the unit's own title, part and section) is not a dependency to "
        "defer on: the completeness validator never accepts it as one.",
        "import that paragraph's export when the context lists one; otherwise "
        "declare that amount or determination as a local `input:` whose name "
        "keeps the paragraph pointer (for example `allotment_under_paragraph_e_1`), "
        "and encode the branch.",
        "When a branch makes an exception for such a paragraph (`except`, "
        "`unless`, `subject to`), import that paragraph's export as a guard when "
        "the context lists one; otherwise encode the general rule that the branch "
        "states as an output whose name ends in `_before_paragraph_<markers>_limit` "
        "(for paragraph (e)(1): `household_is_eligible_before_paragraph_e_1_limit`), "
        "which marks the exception as not yet applied, and do not defer it.",
        "For such a paragraph this rule replaces every other rule in this prompt "
        "that says to defer the affected output or the module on a "
        "cross-reference, not to model a cross-referenced value as a local input, "
        "to stop with a missing-upstream request, or not to emit a formula that "
        "ignores a carve-out, including deferral ground (1) of the branch coverage "
        "plan.",
        "Never defer the whole unit because it refers to such a paragraph.",
        "For example, a 7 CFR 273.10(a) unit that says `as calculated in paragraph "
        "(e)(1) of this section` imports the 273.10(e)(1) export or declares that "
        "amount as an input.",
        "A repeal or runtime-gap deferral whose `reason` cites the branch itself "
        "is not affected.",
    ):
        assert sentence in normalized, sentence
    assert (
        normalized.index("Complete-source-unit mode is enabled")
        < normalized.index(RULE)
        < normalized.index("Never guess a blocker target.")
    )


@pytest.mark.parametrize(
    "unit",
    [
        "us/statute/7/2014/e",
        "us-az/manual/des/faa5/na-utility-expenses-and-allowances/block-20",
        "us-tn/regulation/1240/1/1/a",
        "us/regulation/7/999/10",
    ],
)
def test_other_units_get_no_rule_and_an_unchanged_prompt(tmp_path, unit, monkeypatch):
    prompt = _prompt(tmp_path, complete=True, unit=unit)
    assert RULE not in prompt
    monkeypatch.setattr(evals, "_cfr_own_section_deferral_rule", lambda _path: "")
    assert _prompt(tmp_path, complete=True, unit=unit) == prompt


def test_the_rule_is_the_only_change_to_a_cfr_prompt(tmp_path, monkeypatch):
    with_rule = _prompt(tmp_path, complete=True)
    monkeypatch.setattr(evals, "_cfr_own_section_deferral_rule", lambda _path: "")
    without = _prompt(tmp_path, complete=True)
    assert with_rule == without.replace(
        "  Never guess a blocker target.",
        evals._CFR_OWN_SECTION_DEFERRAL_RULE + "  Never guess a blocker target.",
        1,
    )
    assert with_rule != without


def test_default_prompt_has_no_rule(tmp_path):
    assert RULE not in _prompt(tmp_path, complete=False)


@pytest.mark.parametrize(
    "reason",
    [
        "Cannot be computed until paragraph (e)(1) of this section is encoded.",
        "Cannot be computed until paragraphs (e)(1) and (e)(2) of this section are "
        "encoded.",
        "Cannot be computed until 7 CFR 999.10(e)(1) is encoded.",
        "Cannot be computed until § 999.10(e)(1) is encoded.",
        "Cannot be computed until paragraphs (e)(1) through (e)(3) of this section "
        "are encoded.",
        "Cannot be computed until paragraph (e)(1) or (e)(2) of this section is "
        "encoded.",
        "Cannot be computed until us/regulation/7/999/10/e/1 is encoded.",
        "Cannot be computed until Paragraph (E)(1) of This Section is encoded.",
        "The amount depends on 7 CFR 999.10(e) through (g).",
        "CANNOT BE COMPUTED UNTIL 7 CFR 999.10(E)(1) IS ENCODED.",
        "Cannot be computed until paragraphs (a)(1) and (e)(1) of this section "
        "are encoded.",
        "Cannot be computed until 7 C.F.R. 999.10(e)(1) is encoded.",
        "Cannot be computed until paragraph (e)(1)(i)\u2013(iii) of this section "
        "is encoded.",
    ],
)
def test_retry_text_names_the_rule_for_an_own_section_reason(reason):
    shape = sc._imprecise_deferral_retry_shape(
        corpus_citation_path=UNIT, path=("1",), reason=reason, own_section_hint=True
    )
    assert HINT in shape
    plain = sc._imprecise_deferral_retry_shape(
        corpus_citation_path=UNIT, path=("1",), reason=reason
    )
    assert shape == plain + sc._OWN_SECTION_DEPENDENCY_HINT
    assert "`_before_paragraph_<markers>_limit`" in sc._OWN_SECTION_DEPENDENCY_HINT
    assert "declare that amount or determination as a local input" in shape
    # Only the reason-imprecise caller asks for it.
    assert HINT not in sc._imprecise_deferral_retry_shape(
        corpus_citation_path=UNIT, path=("1",), reason=reason
    )


@pytest.mark.parametrize(
    ("label", "citation", "reason"),
    [
        (
            "another section",
            UNIT,
            "Cannot be computed until 7 CFR 999.9(a) is encoded.",
        ),
        ("another part", UNIT, "Cannot be computed until 7 CFR 998.10(e) is encoded."),
        (
            "another title",
            UNIT,
            "Cannot be computed until 8 CFR 999.10(e)(1) is encoded.",
        ),
        (
            "the section without a paragraph",
            UNIT,
            "Cannot be computed until 7 CFR 999.10 is encoded.",
        ),
        (
            "a statute unit",
            "us/statute/26/2/a",
            "Cannot be computed until paragraph (1) of this section is encoded.",
        ),
        (
            "a section of another act",
            UNIT,
            "Cannot be computed until section 6(o) of the Food and Nutrition Act is "
            "encoded.",
        ),
        ("an empty reason", UNIT, ""),
        (
            "a paragraph of another section",
            UNIT,
            "Cannot be computed until paragraph (e)(1) of section 999.9 is encoded.",
        ),
        (
            "a paragraph of this part",
            UNIT,
            "Cannot be computed until paragraph (e)(1) of this part is encoded.",
        ),
        (
            "a repeal that cites the unit's own branch",
            UNIT,
            "us/regulation/7/999/10(a)(1) is repealed.",
        ),
        (
            "a runtime gap that cites the unit's own branch",
            UNIT,
            "7 CFR 999.10(a)(1) requires a State agency notice workflow that the "
            "runtime lacks.",
        ),
        (
            "the unit's own branch in a dependency frame",
            UNIT,
            "Cannot be computed until us/regulation/7/999/10/a/1 is encoded.",
        ),
        (
            "the unit's own branch in the this-section form",
            UNIT,
            "Cannot be computed until paragraph (a)(1) of this section is encoded.",
        ),
        (
            "a runtime gap of the unit's own branch in the this-section form",
            UNIT,
            "Paragraph (a)(2) of this section depends on a State agency notice "
            "workflow that the runtime lacks.",
        ),
        (
            "an own-section paragraph outside the dependency frame",
            UNIT,
            "Cannot be computed until 7 CFR 999.9(d) is encoded. See paragraph (e) "
            "of this section.",
        ),
        (
            "an own-section citation outside the dependency frame",
            UNIT,
            "Cannot be computed until 7 CFR 999.9(d) is encoded; see 7 CFR 999.10(e).",
        ),
        (
            "an own-section paragraph after `until` without `is encoded`",
            UNIT,
            "Encode the amount until paragraph (e) of this section changes.",
        ),
        (
            "the unit's own branch in upper-case markers in a deep unit",
            "us/regulation/7/999/10/d/6/ii/a",
            "Cannot be computed until paragraph (d)(6)(ii)(A)(1) of this section is "
            "encoded.",
        ),
        (
            "the unit's own branch as an upper-case citation in a deep unit",
            "us/regulation/7/999/10/d/6/ii/a",
            "Cannot be computed until 7 CFR 999.10(d)(6)(ii)(A) is encoded.",
        ),
        (
            "a `depends on` frame that ends at its sentence",
            UNIT,
            "The amount depends on 7 CFR 999.9(d). Paragraph (e) of this section "
            "states the rest.",
        ),
        (
            "an `until` frame that ends at its sentence",
            UNIT,
            "Cannot be computed until 7 CFR 999.9(d) changes. Paragraph (e) of this "
            "section is encoded.",
        ),
        (
            "a frame that only overlaps the reference",
            UNIT,
            "Cannot be computed until paragraph (e is encoded) of this section.",
        ),
        (
            "a section unit, which holds its paragraphs",
            "us/regulation/7/999/10",
            "Cannot be computed until paragraph (e)(1) of this section is encoded.",
        ),
        (
            "an own-section paragraph without a dependency frame",
            UNIT,
            "Paragraph (e)(1) of this section states the amount.",
        ),
    ],
)
def test_retry_text_has_no_rule_for_other_reasons(label, citation, reason):
    shape = sc._imprecise_deferral_retry_shape(
        corpus_citation_path=citation, path=("1",), reason=reason, own_section_hint=True
    )
    assert HINT not in shape, label


def test_own_section_deferral_stays_refused_and_gets_the_rule():
    payload = {
        "format": "rulespec/v1",
        "module": {
            "deferred_outputs": [
                {
                    "output": f"{ANCHOR}/1#allotment",
                    "reason": "Cannot be computed until paragraph (e)(1) of this "
                    "section is encoded.",
                }
            ]
        },
    }
    source = SOURCE.strip()
    covered, issues = sc._deferred_coverage(
        payload,
        corpus_citation_path=UNIT,
        source_text=source,
        branches=sc.recognize_source_structure(source, corpus_citation_path=UNIT),
    )
    assert covered == set()
    assert [issue.check for issue in issues] == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]
    assert HINT in issues[0]


def test_a_sibling_under_the_same_top_paragraph_gets_the_rule():
    unit = "us/regulation/7/999/10/d/6"
    for reason in (
        "Cannot be computed until paragraph (d)(5) of this section is encoded.",
        "Cannot be computed until 7 CFR 999.10(d)(5) is encoded.",
    ):
        assert sc._reason_defers_on_own_cfr_section(reason, unit)
    assert not sc._reason_defers_on_own_cfr_section(
        "Cannot be computed until paragraph (d)(6)(i) of this section is encoded.", unit
    )


def test_the_rules_exception_output_passes_the_same_section_import_check(tmp_path):
    from axiom_encode.harness.validator_pipeline import (
        find_missing_same_section_subsection_import_issues,
    )

    section = tmp_path / "regulations/7-cfr/999/10"
    section.mkdir(parents=True)
    (section / "e.yaml").write_text("format: rulespec/v1\nrules: []\n")
    summary = (
        "Except as provided in paragraph (e) of this section, a household is eligible."
    )

    def module(name: str) -> str:
        return (
            "format: rulespec/v1\nmodule:\n"
            f'  summary: "{summary}"\n'
            f'rules:\n- name: {name}\n  kind: derived\n  versions:\n  - formula: "true"\n'
        )

    def issues(name: str) -> list[str]:
        return find_missing_same_section_subsection_import_issues(
            module(name), rules_file=section / "a.yaml", policy_repo_path=tmp_path
        )

    # The plain general rule fails the check; the rule's marked name passes it.
    assert issues("household_is_eligible")
    assert issues("household_is_eligible_before_paragraph_e_limit") == []


@pytest.mark.parametrize(("path", "branch_is_read"), [((), True), (("9",), False)])
def test_retry_text_names_the_rule_for_a_root_or_unread_branch(path, branch_is_read):
    reason = "Cannot be computed until paragraph (e)(1) of this section is encoded."
    shape = sc._imprecise_deferral_retry_shape(
        corpus_citation_path=UNIT,
        path=path,
        reason=reason,
        branch_is_read=branch_is_read,
        own_section_hint=True,
    )
    assert shape.endswith(sc._OWN_SECTION_DEPENDENCY_HINT)


def test_branch_dropped_from_output_has_no_rule():
    # A precise own-branch reason with an output rooted at the unit gets the
    # output-path message only.
    citation = "us/regulation/42/457/622"
    source = "(a) Repealed."
    payload = {
        "format": "rulespec/v1",
        "module": {
            "deferred_outputs": [
                {
                    "output": "us:regulations/42-cfr/457/622#r",
                    "reason": "us/regulation/42/457/622(a) is repealed.",
                }
            ]
        },
    }
    _covered, issues = sc._deferred_coverage(
        payload,
        corpus_citation_path=citation,
        source_text=source,
        branches=sc.recognize_source_structure(source, corpus_citation_path=citation),
    )
    assert issues
    assert all(HINT not in issue for issue in issues)
