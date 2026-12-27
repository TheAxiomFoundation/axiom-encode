"""A U.S. statute or regulation unit takes a cited value as an input, not a deferral.

The prompt offered "Cannot be computed until <provision> is encoded" as a
deferral ground, and the encoder used it for units whose own text states the
rule. These units now follow the order that a manual unit has: import the cited
provision's export, else declare a named local input. All texts are synthetic.
"""

from __future__ import annotations

import hashlib

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.evals import EvalWorkspace

SOURCE = "The amount is reduced as provided in section 99999(b) of title 42."
RULE = "Named-provision rule for this unit"
CROSS_REFERENCE_GROUND = "the branch depends on the determination of another provision"

US_UNITS = [
    "us/statute/26/24/c",
    "us/regulation/7/273/10/a",
    "us-az/statute/23-601",
    "us-or/regulation/chapter-461/division-105/rule-461-105-0100",
]
OTHER_UNITS = [
    "us-az/manual/des/faa5/na-utility-expenses-and-allowances/block-20",
    "us-ks/form/department-of-revenue/k-40es",
    "us/guidance/irs/rp-24-40/page-2",
    "de/statute/estg/32a",
    "tw/regulation/a/b",
    None,
]


def _flat(text):
    return " ".join(text.split())


def _prompt(tmp_path, citation, **kwargs):
    source_file = tmp_path / "source.txt"
    source_file.write_text(SOURCE)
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
        require_complete_source_unit=kwargs.pop("complete", True),
        **kwargs,
    )


@pytest.mark.parametrize("citation", US_UNITS)
def test_a_us_statute_or_regulation_prompt_offers_an_input(tmp_path, citation):
    prompt = _flat(_prompt(tmp_path, citation))
    assert prompt.count(RULE) == 1
    assert CROSS_REFERENCE_GROUND not in prompt
    # The repeal and the duty ground keep their numbers and their text.
    assert "DEFER a branch only when (2) the branch is a bare repeal" in prompt
    assert "(3) the source is a statute or a U.S. federal regulation" in prompt
    for text in (
        "another provision that is not encoded yet is never a reason to defer",
        "import its exact copied export when the context has one. Otherwise "
        "declare it as a local input of the rule that uses it",
        "Never let one input stand for the whole rule of this text",
        "Never set a value, rate, date, or condition for the cited provision",
        "states no condition, person, amount, or result: no rule, no input, and "
        "no deferral",
    ):
        assert text in prompt


@pytest.mark.parametrize("citation", OTHER_UNITS[:-1])
def test_another_unit_does_not_get_the_rule(tmp_path, citation):
    assert RULE not in _prompt(tmp_path, citation)


@pytest.mark.parametrize("citation", OTHER_UNITS)
def test_another_unit_is_not_a_us_statute_or_regulation(citation):
    assert not evals._is_us_statute_or_regulation_unit(citation)
    assert evals._named_provision_input_rule(citation) == ""


def test_the_default_guidance_keeps_its_bytes():
    """The texts of units outside the rule, as they were before it."""

    digests = {
        "grounds": evals._DEFERRAL_GROUNDS,
        "plan": evals._format_branch_coverage_plan("x"),
        "repair": evals._format_completeness_repair_guidance("x"),
    }
    assert {
        name: hashlib.sha256(text.encode()).hexdigest()[:16]
        for name, text in digests.items()
    } == {
        "grounds": "2d219ecd450db968",
        "plan": "063ea57ab614c400",
        "repair": "e561a92dbdcb9eb1",
    }


def test_a_prompt_without_complete_source_mode_has_no_rule(tmp_path):
    assert RULE not in _prompt(tmp_path, US_UNITS[0], complete=False)


def test_the_own_section_rule_stays_for_a_regulation_paragraph(tmp_path):
    prompt = _prompt(tmp_path, "us/regulation/7/273/10/a")
    assert evals._CFR_OWN_SECTION_DEFERRAL_RULE in prompt
    assert prompt.index(evals._CFR_OWN_SECTION_DEFERRAL_RULE) < prompt.index(RULE)


def test_the_retry_guidance_follows_the_rule():
    source = "(a) The amount is set by the State agency.\n(b) Count wages."
    _covered, issues = sc._deferred_coverage(
        {
            "module": {
                "deferred_outputs": [
                    {"output": "us:statutes/26/24/c/a#x", "reason": "Not available."}
                ]
            }
        },
        corpus_citation_path=US_UNITS[0],
        source_text=source,
        branches=sc.recognize_source_structure(source),
    )
    assert [issue.check for issue in issues] == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]
    retry = _flat(
        evals._format_validation_retry_feedback(
            tuple(issues),
            deferral_anchor="us:statutes/26/24/c",
            named_provision_inputs=True,
        )
    )
    assert "Keep or add a deferral only when: (2) the branch is a bare" in retry
    assert "follow the named-provision rule in the complete-source rules" in retry
    assert CROSS_REFERENCE_GROUND not in retry


@pytest.mark.parametrize(
    ("citation", "expected"),
    [(US_UNITS[0], True), (US_UNITS[2], True), (OTHER_UNITS[0], False)],
)
def test_the_prompt_builder_marks_the_retry(tmp_path, monkeypatch, citation, expected):
    seen = {}
    real = evals._format_validation_retry_feedback

    def spy(feedback, **kwargs):
        seen.update(kwargs)
        return real(feedback, **kwargs)

    monkeypatch.setattr(evals, "_format_validation_retry_feedback", spy)
    _prompt(tmp_path, citation)
    assert seen["named_provision_inputs"] is expected
