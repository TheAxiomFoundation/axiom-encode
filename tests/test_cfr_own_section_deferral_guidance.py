"""A paragraph of a CFR unit's own section is never a deferral dependency.

The prompt states the rule once, inside the complete-source deferral rules,
for a federal CFR paragraph unit only; every other prompt is unchanged.
The retry text repeats it when a refused CFR reason defers on a paragraph of
the unit's own section. The retry text changes no verdict: the deferral stays
refused exactly as on main.
"""

from __future__ import annotations

import json
import time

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
        "own section outside this unit (`paragraph (e)(1) of this section`, or a "
        "`§`/CFR citation with the unit's own title, part and section; not this "
        "paragraph, its branches or the paragraphs that contain it) is not a "
        "dependency to defer on: the completeness validator never accepts it as one.",
        "import that paragraph's export when the context lists one; otherwise "
        "declare that amount or determination as a local `input:` whose name "
        "keeps the paragraph pointer (for example `allotment_under_paragraph_e_1`), "
        "and encode the branch.",
        "When a branch makes an exception for such a paragraph (`except`, "
        "`unless`, `subject to`), import that paragraph's export as a guard when "
        "the context lists one.",
        "Otherwise, for each paragraph that the exception cites, emit the general "
        "rule that the branch states as an output named with the suffix "
        "`_before_paragraph_<markers>_limit`, and emit the branch's output as that "
        "rule guarded by one local Boolean input for each cited paragraph, named "
        "after the source's own exception words and keeping that paragraph's "
        "pointer (for `except as provided in paragraph (h)`: "
        "`household_may_appeal_before_paragraph_h_limit and not "
        "household_appeal_barred_as_provided_in_paragraph_h`), with companion tests "
        "that toggle each input; do not defer it.",
        "Where `except`, `unless` or `subject to` comes before the citation of such "
        "a paragraph in the same sentence or clause, and the branch uses an amount "
        "or determination from that paragraph without an import, also emit a "
        "derived output named with the suffix for that paragraph whose formula is "
        "the local input (for example `allotment_before_paragraph_e_1_limit` with "
        "formula `allotment_under_paragraph_e_1`).",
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
        "Cannot be computed until 7 CFR 999.10(e) through (g) is encoded.",
        "The amount depends on paragraph (e)(1) of this section, which is not encoded",
        "The amount depends on paragraph (e)(1) of this section",
        "(The amount depends on paragraph (e)(1) of this section)",
        "Cannot be computed until paragraphs (a)(1) and (b) of this section are "
        "encoded.",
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
            "an own-section reference inside a runtime-gap reason",
            UNIT,
            "us/regulation/7/999/10(a)(2) depends on a hearing-notice workflow that "
            "the runtime lacks, within the time limits of paragraph (g) of this "
            "section.",
        ),
        (
            "a runtime gap whose `depends on` object only starts with the paragraph",
            UNIT,
            "The branch depends on paragraph (e) of this section's notice workflow, "
            "which the runtime lacks.",
        ),
        (
            "an external dependency applied by an own-section paragraph",
            UNIT,
            "The branch depends on 7 CFR 999.9(d)(6), as applied by paragraph (e) of "
            "this section.",
        ),
        (
            "an own-section paragraph in a relative clause of the until object",
            UNIT,
            "Cannot be computed until 7 CFR 999.9(d), which paragraph (e) of this "
            "section cites, is encoded.",
        ),
        (
            "the parent paragraph of a deep unit",
            "us/regulation/7/999/10/a/1",
            "Cannot be computed until paragraph (a) of this section is encoded.",
        ),
        (
            "the parent paragraph of a deep unit as a citation",
            "us/regulation/7/999/10/a/1",
            "Cannot be computed until 7 CFR 999.10(a) is encoded.",
        ),
        (
            "a bare list item that continues the unit's own chain",
            UNIT,
            "Cannot be computed until paragraphs (a)(1) and (2) of this section are "
            "encoded.",
        ),
        (
            "a bare range item that continues the unit's own chain",
            "us/regulation/7/999/10/e/1",
            "Cannot be computed until paragraph (e)(1)(i)-(iii) of this section is "
            "encoded.",
        ),
        (
            "a deep statute unit",
            "us/statute/26/32/a/1",
            "Cannot be computed until paragraph (2) of this section is encoded.",
        ),
        (
            "a deep state regulation unit",
            "us-tn/regulation/1240/1/1/a/1",
            "Cannot be computed until paragraph (b) of this section is encoded.",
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


@pytest.mark.parametrize(
    "reason",
    [
        "Cannot be computed until paragraphs (b)"
        + " and (c)" * 40
        + " of section 273.9 are encoded.",
        "Cannot be computed until 7 CFR 999.10(b)"
        + " and (c)" * 40
        + " are available.",
        "The amount depends on paragraphs (b)" + " or (c)" * 40 + " of part 273.",
    ],
)
def test_long_lists_are_read_in_linear_time(reason):
    started = time.perf_counter()
    assert not sc._reason_defers_on_own_cfr_section(reason, UNIT)
    assert time.perf_counter() - started < 1.0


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


def _exception_unit_issues(tmp_path, rules, cases, source=None, siblings=("h",)):
    from axiom_encode.harness import validator_pipeline as vp

    unit = "us/regulation/7/999/10/a"
    source = source or (
        "(2) Except as provided in paragraph (h) of this section, a household may appeal."
    )
    repo = (tmp_path / "rulespec-us" / "us").resolve()
    section = repo / "regulations/7-cfr/999/10"
    section.mkdir(parents=True)
    # The cited siblings exist in the repository but list no export.
    for sibling in siblings:
        path = section / f"{sibling}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("format: rulespec/v1\nrules: []\n")
    body = "".join(
        f"  - name: {name}\n    kind: derived\n    entity: Household\n"
        f"    dtype: {'Money' if name.startswith('allotment') else 'Judgment'}\n"
        "    period: Month\n"
        f"    source: {unit}{source[: source.index(')') + 1]}\n    versions:\n"
        f"      - effective_from: '2008-10-01'\n        formula: {json.dumps(formula)}\n"
        for name, formula in rules
    )
    module = (
        f"format: rulespec/v1\nmodule:\n  summary: {json.dumps(source)}\n"
        f"  source_verification:\n    corpus_citation_path: {unit}\nrules:\n{body}"
    )
    rules_file = section / "a.yaml"
    rules_file.write_text(module)
    pipeline = vp.ValidatorPipeline(
        repo,
        repo,
        local_corpus_release=None,
        enable_oracles=False,
        require_complete_source_unit=True,
    )
    complete = pipeline._complete_source_unit_issues(
        module,
        validation_source_texts={unit: source},
        test_cases=cases,
        rules_file=rules_file,
        proof_source_texts={unit: source},
    )
    same_section = vp.find_missing_same_section_subsection_import_issues(
        module.replace(
            f"  source_verification:\n    corpus_citation_path: {unit}\n", ""
        ),
        rules_file=rules_file,
        policy_repo_path=repo,
    )
    return [str(issue) for issue in complete], same_section


def _case(name, inputs, outputs):
    prefix = "us:regulations/7-cfr/999/10/a#"
    return {
        "name": name,
        "period": "2024-01",
        "input": {prefix + "input." + key: value for key, value in inputs.items()},
        "output": {prefix + key: value for key, value in outputs.items()},
    }


def test_the_rules_exception_shape_passes_the_complete_source_and_import_checks(
    tmp_path,
):
    limit = "household_may_appeal_before_paragraph_h_limit"
    guard = "household_appeal_barred_as_provided_in_paragraph_h"
    rules = [
        (limit, "household_requested_appeal"),
        ("household_may_appeal", f"{limit} and not {guard}"),
    ]
    cases = [
        _case(
            "not barred",
            {"household_requested_appeal": True, guard: False},
            {limit: "holds", "household_may_appeal": "holds"},
        ),
        _case(
            "barred",
            {"household_requested_appeal": True, guard: True},
            {limit: "holds", "household_may_appeal": "not_holds"},
        ),
        _case(
            "no request",
            {"household_requested_appeal": False, guard: False},
            {limit: "not_holds", "household_may_appeal": "not_holds"},
        ),
    ]
    assert _exception_unit_issues(tmp_path, rules, cases) == ([], [])


def test_the_rules_exception_shape_for_two_cited_paragraphs_passes(tmp_path):
    limit_h = "household_may_appeal_before_paragraph_h_limit"
    limit_i = "household_may_appeal_before_paragraph_i_limit"
    guard_h = "household_appeal_barred_as_provided_in_paragraph_h"
    guard_i = "household_appeal_barred_as_provided_in_paragraph_i"
    rules = [
        (limit_h, "household_requested_appeal"),
        (limit_i, "household_requested_appeal"),
        (
            "household_may_appeal",
            f"{limit_h} and {limit_i} and not {guard_h} and not {guard_i}",
        ),
    ]
    requested = {"household_requested_appeal": True}
    cases = [
        _case(
            "not barred",
            {**requested, guard_h: False, guard_i: False},
            {limit_h: "holds", limit_i: "holds", "household_may_appeal": "holds"},
        ),
        _case(
            "barred by (h)",
            {**requested, guard_h: True, guard_i: False},
            {limit_h: "holds", limit_i: "holds", "household_may_appeal": "not_holds"},
        ),
        _case(
            "barred by (i)",
            {**requested, guard_h: False, guard_i: True},
            {limit_h: "holds", limit_i: "holds", "household_may_appeal": "not_holds"},
        ),
        _case(
            "no request",
            {"household_requested_appeal": False, guard_h: False, guard_i: False},
            {
                limit_h: "not_holds",
                limit_i: "not_holds",
                "household_may_appeal": "not_holds",
            },
        ),
    ]
    source = (
        "(2) Except as provided in paragraphs (h) and (i) of this section, a "
        "household may appeal."
    )
    assert _exception_unit_issues(
        tmp_path, rules, cases, source=source, siblings=("h", "i")
    ) == ([], [])


def test_the_rules_amount_in_an_exception_sentence_passes(tmp_path):
    amount = "allotment_before_paragraph_e_1_limit"
    limit = "allotment_before_paragraph_h_limit"
    guard = "household_allotment_barred_as_provided_in_paragraph_h"
    source = (
        "(1) Except as provided in paragraph (h) of this section, the household's "
        "allotment is the amount calculated in paragraph (e)(1) of this section."
    )
    cases = [
        _case(
            "not barred",
            {"allotment_under_paragraph_e_1": 100, guard: False},
            {amount: 100, limit: 100, "allotment": 100},
        ),
        _case(
            "barred",
            {"allotment_under_paragraph_e_1": 100, guard: True},
            {amount: 100, limit: 100, "allotment": 0},
        ),
    ]
    with_amount_name = [
        (amount, "allotment_under_paragraph_e_1"),
        (limit, amount),
        ("allotment", f"if {guard}: 0 else: {limit}"),
    ]
    assert _exception_unit_issues(
        tmp_path / "named",
        with_amount_name,
        cases,
        source=source,
        siblings=("h", "e/1"),
    ) == ([], [])
    # Without the amount's own pre-limit name the same-section check refuses it.
    without = [
        (limit, "allotment_under_paragraph_e_1"),
        ("allotment", f"if {guard}: 0 else: {limit}"),
    ]
    plain_cases = [
        {**case, "output": {k: v for k, v in case["output"].items() if amount not in k}}
        for case in cases
    ]
    _complete, same_section = _exception_unit_issues(
        tmp_path / "plain", without, plain_cases, source=source, siblings=("h", "e/1")
    )
    assert same_section


def test_the_rules_determination_after_a_mid_sentence_unless_passes(tmp_path):
    determination = "household_meets_requirements_under_paragraph_e_1"
    named = "household_may_appeal_before_paragraph_e_1_limit"
    source = (
        "(2) A household may appeal, unless it fails to meet the requirements of "
        "paragraph (e)(1) of this section."
    )
    cases = [
        _case(
            "meets",
            {determination: True},
            {named: "holds", "household_may_appeal": "holds"},
        ),
        _case(
            "fails",
            {determination: False},
            {named: "not_holds", "household_may_appeal": "not_holds"},
        ),
    ]
    rules = [(named, determination), ("household_may_appeal", named)]
    assert (
        _exception_unit_issues(
            tmp_path / "named", rules, cases, source=source, siblings=("e/1",)
        )[1]
        == []
    )
    # Without the derived pre-limit output the same-section check refuses it.
    plain = [
        {**case, "output": {"us:regulations/7-cfr/999/10/a#household_may_appeal": v}}
        for case in cases
        for v in [case["output"]["us:regulations/7-cfr/999/10/a#household_may_appeal"]]
    ]
    assert _exception_unit_issues(
        tmp_path / "plain",
        [("household_may_appeal", determination)],
        plain,
        source=source,
        siblings=("e/1",),
    )[1]


def test_a_pre_limit_output_alone_fails_the_exception_pair_check(tmp_path):
    limit = "household_may_appeal_before_paragraph_h_limit"
    cases = [
        _case("request", {"household_requested_appeal": True}, {limit: "holds"}),
        _case(
            "no request", {"household_requested_appeal": False}, {limit: "not_holds"}
        ),
    ]
    complete, same_section = _exception_unit_issues(
        tmp_path, [(limit, "household_requested_appeal")], cases
    )
    assert same_section == []
    assert any(
        "Source-stated exceptions or applicability conditions require paired "
        "positive/blocking" in issue
        for issue in complete
    ), complete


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
