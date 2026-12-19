"""CFR-unit deferral guidance: defer only to a provision the branch cites.

Prompt text only; no validator rule changes. The agreement tests prove that
the complete-source validator credits each deferral form the CFR guidance
offers and refuses each form it forbids, so prompt and validator agree.
"""

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.evals import EvalWorkspace

CFR = "us/regulation/7/273/99"
CFR_ANCHOR = "us:regulations/7-cfr/273/99"
NON_CFR = (
    "us/statute/7/2014/e",
    "us-az/regulation/r6-12-101",
    "us/guidance/ssa/poms/si-00810-310",
    "us/regulation/7",
)
NOTE_LINES = (
    "CFR unit: never defer a branch to a provision that the branch's own text "
    "does not cite",
    "A provision cited only in another branch, in the section heading, or in "
    "your own knowledge of the regulation does not count.",
    "follows ground (3); do not make the duty an output.",
    "a provision cited after `except as provided in` states an exception to "
    "the branch's general rule, not a dependency of it.",
    "If the cited paragraph is part of this unit, apply it in the general "
    "rule's formula. Otherwise encode the general rule alone and do not defer it",
    "and the sentence `Do not emit a formula that ignores the carve-out`; still "
    "invent no local fact for the cited provision.",
    "a provision cited after `notwithstanding` is one that this branch "
    "overrides. Encode this branch without it; do not defer to it.",
)


def _flat(text: str) -> str:
    return " ".join(text.split())


def _prompt(tmp_path, citation, retry_feedback=None):
    source_file = tmp_path / "source.txt"
    source_file.write_text("(a) Heading. Text.\n\n(b) The household is eligible.\n")
    workspace = EvalWorkspace(
        root=tmp_path,
        source_text_file=source_file,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {"requested_corpus_citation_path": citation}
        },
    )
    return evals._build_eval_prompt(
        citation=citation,
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="a.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=True,
        validation_retry_feedback=retry_feedback or (),
        validation_retry_candidate=(
            evals.ValidationRetryCandidate(rulespec="# rejected\n", tests="[]\n")
            if retry_feedback
            else None
        ),
    )


DEFERRAL_FINDING = (
    "ci: [complete-source-unit:deferral] `module.deferred_outputs[0]` "
    "identifies source branch (b) but its deferral does not name an exact "
    "missing dependency, input, or runtime capability."
)


def test_a_cfr_retry_prompt_carries_the_note_in_the_repair_block(tmp_path):
    first = _flat(_prompt(tmp_path, CFR))
    retry = _flat(_prompt(tmp_path, CFR, retry_feedback=[DEFERRAL_FINDING]))
    assert "Completeness repair:" in retry
    repair = retry[retry.index("Completeness repair:") :]
    for line in NOTE_LINES:
        assert first.count(line) == 1
        assert retry.count(line) == 2
        assert line in repair


@pytest.mark.parametrize("citation", NON_CFR)
def test_a_non_cfr_retry_prompt_has_no_cfr_note(tmp_path, citation):
    retry = _flat(_prompt(tmp_path, citation, retry_feedback=[DEFERRAL_FINDING]))
    assert "CFR unit:" not in retry


def test_a_cfr_unit_prompt_carries_the_cfr_deferral_guidance(tmp_path):
    prompt = _flat(_prompt(tmp_path, CFR))
    for line in NOTE_LINES:
        assert line in prompt
    assert "the branch's own sentence cites another provision in operative terms" in (
        prompt
    )
    assert "depends on the determination of another provision that its own" not in (
        prompt
    )


@pytest.mark.parametrize("citation", NON_CFR)
def test_other_units_keep_the_old_grounds(tmp_path, citation):
    prompt = _flat(_prompt(tmp_path, citation))
    assert "CFR unit:" not in prompt
    assert "own sentence cites another provision in operative terms" not in prompt


def test_the_cfr_grounds_differ_only_in_ground_one():
    old = _flat(evals._DEFERRAL_GROUNDS)
    new = _flat(evals._CFR_DEFERRAL_GROUNDS)
    marker = "the cross-reference rules in this prompt call for a deferral"
    assert old != new
    assert old[old.index(marker) :] == new[new.index(marker) :]
    assert new.startswith("(1) the branch's own sentence cites another provision")


def test_default_renderings_are_unchanged_by_the_cfr_switch():
    for manual in (False, True):
        assert evals._format_branch_coverage_plan(
            CFR_ANCHOR, manual_or_form_unit=manual
        ) == evals._format_branch_coverage_plan(
            CFR_ANCHOR, manual_or_form_unit=manual, cfr_unit=False
        )
        assert evals._format_completeness_repair_guidance(
            CFR_ANCHOR, manual_or_form_unit=manual
        ) == evals._format_completeness_repair_guidance(
            CFR_ANCHOR, manual_or_form_unit=manual, cfr_unit=False
        )
    plan = evals._format_branch_coverage_plan(CFR_ANCHOR)
    assert "CFR unit:" not in plan
    assert evals._DEFERRAL_GROUNDS in plan


def test_a_manual_unit_gets_no_cfr_deferral_note():
    # No deferral ground applies in a manual or form unit.
    plan = evals._format_branch_coverage_plan(
        CFR_ANCHOR, manual_or_form_unit=True, cfr_unit=True
    )
    repair = evals._format_completeness_repair_guidance(
        CFR_ANCHOR, manual_or_form_unit=True, cfr_unit=True
    )
    assert "CFR unit:" not in plan + repair


def test_cfr_retry_feedback_carries_the_cfr_grounds():
    issue = (
        "ci: [complete-source-unit:deferral] `module.deferred_outputs[0]` "
        "identifies source branch (b) but its deferral does not name an exact "
        "missing dependency, input, or runtime capability."
    )
    cfr = _flat(
        evals._format_validation_retry_feedback(
            (issue,), deferral_anchor=CFR_ANCHOR, cfr_unit=True
        )
    )
    plain = _flat(
        evals._format_validation_retry_feedback((issue,), deferral_anchor=CFR_ANCHOR)
    )
    for line in NOTE_LINES:
        assert line in cfr
        assert line not in plain
    assert "own sentence cites another provision in operative terms" in cfr


def _coverage(source, branch, reason):
    branches = sc.recognize_source_structure(source, corpus_citation_path=CFR)
    payload = {
        "module": {
            "deferred_outputs": [
                {"output": f"{CFR_ANCHOR}/{branch}#amount", "reason": reason}
            ]
        }
    }
    covered, issues = sc._deferred_coverage(
        payload,
        corpus_citation_path=CFR,
        source_text=source,
        branches=branches,
    )
    return covered, [str(issue) for issue in issues]


@pytest.mark.parametrize(
    ("sentence", "provision"),
    [
        ("The allotment is determined under § 273.10(e).", "7 CFR 273.10(e)"),
        (
            "Countable income is computed in accordance with § 273.9(c).",
            "7 CFR 273.9(c)",
        ),
    ],
)
def test_the_validator_credits_each_cfr_ground_one_example(sentence, provision):
    covered, issues = _coverage(
        f"(a) Heading. Text.\n\n(b) {sentence}\n",
        "b",
        f"Cannot be computed until {provision} is encoded.",
    )
    assert covered == {("b",)}
    assert issues == []


def test_the_validator_still_credits_an_except_clause_linked_by_under():
    # Recorded, not endorsed: the refusal of `except as provided in` above is
    # lexical (`provided in` is no link phrase); `except as provided under`
    # still binds. The CFR note covers the `except as provided in` form only.
    covered, _issues = _coverage(
        "(a) Heading. Text.\n\n(b) Payments for dependent care when necessary "
        "for a household member to accept employment, except as provided under "
        "§ 273.10(d)(1)(i).\n",
        "b",
        "Cannot be computed until 7 CFR 273.10(d)(1)(i) is encoded.",
    )
    assert covered == {("b",)}


@pytest.mark.parametrize(
    ("sentence", "provision"),
    [
        # The branch cites no provision: encode it with a local input.
        (
            "Cash payments from the nonhousehold member to the household will "
            "be considered income.",
            "7 CFR 273.9(b)",
        ),
        # The branch cites another provision than the reason names.
        (
            "The income of such members is counted in accordance with § 273.11(c)(1).",
            "7 CFR 273.9(b)",
        ),
        # `except as provided in` names an exception, not a dependency.
        (
            "Payments for dependent care when necessary for a household member "
            "to accept employment, except as provided in § 273.10(d)(1)(i).",
            "7 CFR 273.10(d)(1)(i)",
        ),
    ],
)
def test_the_validator_refuses_each_form_the_cfr_guidance_forbids(sentence, provision):
    covered, issues = _coverage(
        f"(a) Heading. Text.\n\n(b) {sentence}\n",
        "b",
        f"Cannot be computed until {provision} is encoded.",
    )
    assert covered == set()
    assert any("does not name an exact missing dependency" in i for i in issues)
