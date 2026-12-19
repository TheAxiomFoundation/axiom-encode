"""A paragraph of a CFR unit's own section is never a deferral dependency.

The prompt states the rule once, inside the complete-source deferral rules,
for a federal CFR unit only; every other prompt is unchanged.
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
RULE = "a paragraph of the unit's own section"
HINT = "A paragraph of the unit's own section is never a dependency to defer on"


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
    assert encoder.__version__ == 10


def test_complete_source_prompt_states_the_own_section_rule(tmp_path):
    normalized = _normalized(_prompt(tmp_path, complete=True))
    assert normalized.count(RULE) == 1
    assert (
        "In this U.S. regulation unit, a paragraph of the unit's own section "
        "(`paragraph (e)(1) of this section`, or a `§`/CFR citation with the "
        "unit's own part and section) is never a dependency to defer on."
    ) in normalized
    assert (
        "Never defer a branch, or the whole unit, because it refers to such a "
        "paragraph." in normalized
    )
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
        "Cannot be computed until us/regulation/7/999/10/e/1 is encoded.",
    ],
)
def test_retry_text_names_the_rule_for_an_own_section_reason(reason):
    shape = sc._imprecise_deferral_retry_shape(
        corpus_citation_path=UNIT, path=("1",), reason=reason
    )
    assert HINT in shape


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
    ],
)
def test_retry_text_has_no_rule_for_other_reasons(label, citation, reason):
    shape = sc._imprecise_deferral_retry_shape(
        corpus_citation_path=citation, path=("1",), reason=reason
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
