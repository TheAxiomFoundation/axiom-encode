"""The test obligation checklist of the first prompt.

The complete-source check asks for a pair of cases for each source condition
and a case for each source computation. The checklist shows the encoder that
list before it writes. These tests pin three things: the list is what the
check reads (fidelity, on the public replay fixtures), a unit with no
obligation gets no text, and the checklist changes nothing outside
complete-source mode. The synthetic sources are invented sentences.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pytest

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.evals import EvalWorkspace
from axiom_encode.harness.test_obligations import (
    _MAX_ROWS,
    format_test_obligation_checklist,
    source_test_obligations,
)

FIXTURES = Path(__file__).parent / "fixtures" / "us_replay_benchmark"
OPENING = "=== BEGIN TEST OBLIGATION CHECKLIST ==="
CLOSING = "=== END TEST OBLIGATION CHECKLIST ==="

REGULATION = "us/regulation/7/273/999"
CONDITION_SOURCE = (
    "(a) General rule. A household is eligible for the example benefit if its "
    "countable income does not exceed the limit in paragraph (b).\n"
    "(b) Limit. The limit is $1,000 per month.\n"
    "(c) Exception. Paragraph (a) does not apply to a household that the "
    "State agency determines is ineligible under section 9.\n"
)
STATUTE = "us/statute/26/9996"
FORMULA_SOURCE = (
    "(a) The example credit is $600 multiplied by a fraction, the numerator "
    "of which is the number of months of residence and the denominator of "
    "which is 12.\n"
)
PLAIN_SOURCE = "(a) The example allowance is $100 per month.\n"


def _normalized(text: str) -> str:
    return " ".join(text.split())


def _checklist(source: str, citation: str, *, complete: bool = True) -> str:
    return format_test_obligation_checklist(
        source, citation, complete_source_unit=complete
    )


def _prompt(tmp_path, source: str, citation: str, *, complete: bool = True) -> str:
    source_file = tmp_path / "source.txt"
    source_file.write_text(source, encoding="utf-8")
    workspace = EvalWorkspace(
        root=tmp_path,
        source_text_file=source_file,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {
                "requested_corpus_citation_path": citation,
                "resolved_text_sha256": hashlib.sha256(
                    source.encode("utf-8")
                ).hexdigest(),
            }
        },
    )
    return evals._build_eval_prompt(
        citation=citation,
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="999.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=complete,
    )


# --- The list -----------------------------------------------------------------


def test_conditions_are_listed_with_citation_effect_and_excerpt():
    checklist = _checklist(CONDITION_SOURCE, REGULATION)

    assert checklist.startswith(f"\n{OPENING}\n")
    assert checklist.endswith(f"{CLOSING}\n")
    rows = [line for line in checklist.splitlines() if line.startswith("  - P")]
    assert rows[0] == (
        f"  - P1 paragraph (a) of {REGULATION} [enable: the condition turns "
        "the output on]: `A household is eligible for the example benefit if "
        "its countable income does not exceed the limit in paragraph (b).`"
    )
    assert rows[-1] == (
        f"  - P{len(rows)} paragraph (c) of {REGULATION} [exclude: the "
        "condition blocks the output]: `Paragraph (a) does not apply to a "
        "household that the State agency determines is ineligible under "
        "section 9.`"
    )
    assert f"Conditions that need a pair of cases ({len(rows)}):" in checklist
    # The contract: same period, one input differs, both sides asserted.
    text = _normalized(checklist)
    assert "the same period in both cases" in text
    assert "with exactly one input value different" in text
    assert "both cases assert the principal output" in text
    assert "applicability condition" in text
    # What the witness logic also needs: a direct selector, named after the
    # condition, on a rule that cites the paragraph.
    assert "direct local input of this module that the formula" in text
    assert "where `true` means the condition as the source states it" in text
    assert "one value on each side of the stated limit" in text
    assert "do not put that test in a boolean input" in text
    assert "cites the paragraph of the condition in `source:`" in text
    assert "the same `output:` keys" in text
    # The cases come on top of the default case count of the test rules.
    assert "in addition to the default number of cases" in text
    # No computation in this source, so no computation section.
    assert "Source computations that need a case" not in checklist


def test_computations_are_listed_with_their_source_span():
    checklist = _checklist(FORMULA_SOURCE, STATUTE)
    obligations = source_test_obligations(FORMULA_SOURCE, STATUTE)

    assert len(obligations.formula_branches) == 1
    branch = obligations.formula_branches[0]
    assert FORMULA_SOURCE.strip()[branch.start : branch.end] == branch.text
    assert (
        f"  - F1 provision (a) of {STATUTE} (characters {branch.start}:"
        f"{branch.end}): `(a) The example credit is $600 multiplied by a fraction"
    ) in checklist
    assert "Source computations that need a case (1):" in checklist
    assert "One case serves one computation." in checklist
    assert "Conditions that need a pair of cases" not in checklist


def test_the_rows_are_the_readers_of_the_check():
    """The list is the output of the functions that the check calls.

    This pins which readers the list uses. That the check asks for nothing
    outside the list is pinned on real findings by the fixture tests below.
    """
    obligations = source_test_obligations(CONDITION_SOURCE, REGULATION)
    text = CONDITION_SOURCE.strip()
    branches = sc.recognize_source_structure(text, corpus_citation_path=REGULATION)
    formulas = sc._source_formula_branches(
        text,
        corpus_citation_path=REGULATION,
        branches=branches,
        active_branches=branches,
        deferred_paths=set(),
    )
    conditions = sc._source_exception_branches(
        text,
        raw_source_text=CONDITION_SOURCE,
        branches=branches,
        active_branches=branches,
        deferred_paths=set(),
        formula_branches=formulas,
        numeric_limits_only=False,
        corpus_citation_path=REGULATION,
    )

    assert obligations.formula_branches == tuple(formulas)
    assert obligations.pair_conditions == tuple(
        branch
        for branch in conditions
        if sc._source_exception_requires_paired_witness(
            branch.text, branch_path=branch.path
        )
    )
    assert obligations.pair_conditions


# --- Fidelity on the public replay fixtures ------------------------------------


def _snapshot_cases():
    snapshot = json.loads((FIXTURES / "snapshot.json").read_text(encoding="utf-8"))
    return sorted(snapshot["cases"].items())


def _fixture_obligations(run_id: str, citation: str):
    source = (FIXTURES / run_id / "source.txt").read_text(encoding="utf-8")
    return source_test_obligations(source, citation)


# Printed forms with their own bound evidence reader (the child credit form,
# the retirement income transfer schedule, the student loan schedule). The
# check adds their obligations from the form structure, not from the general
# condition reader, so the checklist does not hold them.
BOUND_FORM_FIXTURES = {
    "local-child-credit-form-20261113",
    "local-retirement-transfer-form-20261113",
    "local-student-loan-schedule-20261113",
}


def test_every_stored_pair_finding_names_a_condition_of_the_list():
    """Outside the bound forms, the check asks for no pair that is not listed."""
    checked = 0
    outside: set[str] = set()
    for run_id, case in _snapshot_cases():
        for finding in case["findings"]:
            if "require paired positive/blocking cases" not in finding:
                continue
            missing = finding.split("missing:", 1)[1]
            missing = missing.split("The evaluator recognized")[0]
            missing = missing.split(" Row-ordered outputs")[0]
            excerpts = re.findall(r"\]: `(.*?)`(?:;|\s*$|\.)", missing, flags=re.S)
            assert excerpts, (run_id, finding[:200])
            listed = [
                _normalized(branch.text)
                for branch in _fixture_obligations(
                    run_id, case["citation"]
                ).pair_conditions
            ]
            for excerpt in excerpts:
                head = _normalized(excerpt.replace("…", " "))[:50]
                if any(head in text for text in listed):
                    checked += 1
                else:
                    assert run_id in BOUND_FORM_FIXTURES, (run_id, excerpt)
                    outside.add(run_id)
    assert checked >= 500
    assert outside == BOUND_FORM_FIXTURES


def test_every_stored_witness_finding_names_a_computation_of_the_list():
    checked = 0
    for run_id, case in _snapshot_cases():
        for finding in case["findings"]:
            if "do not demonstrate formula branch" not in finding:
                continue
            span = re.search(r"\(characters (\d+):(\d+)\)", finding)
            if span is None:
                continue
            spans = {
                (branch.start, branch.end)
                for branch in _fixture_obligations(
                    run_id, case["citation"]
                ).formula_branches
            }
            assert (int(span.group(1)), int(span.group(2))) in spans, (run_id, finding)
            checked += 1
    assert checked >= 25


# --- No text where there is no obligation --------------------------------------


@pytest.mark.parametrize(
    ("source", "citation", "complete"),
    [
        (PLAIN_SOURCE, REGULATION, True),
        (CONDITION_SOURCE, REGULATION, False),
        (FORMULA_SOURCE, STATUTE, False),
        (CONDITION_SOURCE, "", True),
        # Not a United States path: the list is not measured there.
        (CONDITION_SOURCE, "uk/statute/2020/1/section/1", True),
        (CONDITION_SOURCE, "de/statute/beispielg/1", True),
        (CONDITION_SOURCE, "ca/policy/example/schedule-1", True),
        (CONDITION_SOURCE, "usa/regulation/7/273/999", True),
        (CONDITION_SOURCE, None, True),
        ("", REGULATION, True),
        ("  \n", REGULATION, True),
    ],
)
def test_no_checklist_without_an_obligation_or_outside_complete_source_mode(
    source, citation, complete
):
    assert _checklist(source, citation, complete=complete) == ""


def test_a_state_path_gets_the_checklist():
    checklist = _checklist(CONDITION_SOURCE, "us-ny/regulation/18/387/14")

    assert checklist.startswith(f"\n{OPENING}\n")
    assert "us-ny/regulation/18/387/14" in checklist


def test_a_us_manual_page_asks_for_no_pair_as_the_check_does():
    """The check reads only numeric limits as pair conditions in a manual."""
    manual = "us-me/manual/snap/301/page-9"
    source = (
        "A household is eligible if it lives in the State. The worker must "
        "record the date of the interview.\n"
    )

    assert source_test_obligations(source, manual).pair_conditions == ()
    assert _checklist(source, manual) == ""


def test_long_lists_are_bounded_and_say_so():
    source = "".join(
        f"({index}) Paragraph (a) does not apply to a household in group "
        f"number {index} unless the agency finds good cause.\n"
        for index in range(1, 61)
    )
    obligations = source_test_obligations(source, REGULATION)
    checklist = _checklist(source, REGULATION)

    assert len(obligations.pair_conditions) > _MAX_ROWS
    rows = [line for line in checklist.splitlines() if line.startswith("  - P")]
    assert len(rows) == _MAX_ROWS
    assert (
        f"Conditions that need a pair of cases ({len(obligations.pair_conditions)}):"
        in checklist
    )
    assert (
        f"  - ({len(obligations.pair_conditions) - _MAX_ROWS} more are not "
        "listed here; the full source remains authoritative.)"
    ) in checklist


# --- The prompt ---------------------------------------------------------------


def test_the_checklist_is_in_the_prompt_once_after_the_source(tmp_path):
    prompt = _prompt(tmp_path, CONDITION_SOURCE, REGULATION)

    assert prompt.count(OPENING) == 1
    assert prompt.count(CLOSING) == 1
    assert prompt.index("=== END SOURCE.TXT ===") < prompt.index(OPENING)
    assert prompt.index("=== END SUBPARAGRAPH COVERAGE CHECKLIST ===") < prompt.index(
        OPENING
    )
    # Before the general rules, where the model reads the source.
    assert prompt.index(CLOSING) < prompt.index("RuleSpec requirements:")
    assert _checklist(CONDITION_SOURCE, REGULATION) in prompt


@pytest.mark.parametrize(
    ("source", "citation", "complete"),
    [
        (PLAIN_SOURCE, REGULATION, True),
        (CONDITION_SOURCE, REGULATION, False),
    ],
)
def test_the_prompt_has_no_checklist_without_obligations(
    tmp_path, source, citation, complete
):
    prompt = _prompt(tmp_path, source, citation, complete=complete)

    assert "TEST OBLIGATION CHECKLIST" not in prompt


def test_offsets_are_those_of_the_stripped_source_as_in_the_findings():
    padded = "\n\n   " + FORMULA_SOURCE
    plain = source_test_obligations(FORMULA_SOURCE, STATUTE).formula_branches[0]
    shifted = source_test_obligations(padded, STATUTE).formula_branches[0]

    assert (shifted.start, shifted.end) == (plain.start, plain.end)
    assert "after outer white space is removed" in _normalized(
        _checklist(padded, STATUTE)
    )


def test_a_backtick_in_the_source_does_not_close_the_excerpt():
    source = (
        "(a) A household is eligible for the `example` benefit if its income "
        "does not exceed the limit.\n"
    )
    row = next(
        line
        for line in _checklist(source, REGULATION).splitlines()
        if line.startswith("  - P1 ")
    )

    excerpt = row.split("]: `", 1)[1]
    assert excerpt.endswith("`")
    body = excerpt[:-1]
    assert "\\`example\\`" in body
    assert "`" not in body.replace("\\`", "")


def test_a_retry_prompt_holds_the_same_block_once(tmp_path):
    """The block depends on the source only, so retries keep the prefix."""
    first = _prompt(tmp_path, CONDITION_SOURCE, REGULATION)
    block = _checklist(CONDITION_SOURCE, REGULATION)
    candidate = evals.ValidationRetryCandidate(
        rulespec="format: rulespec/v1\nrules: []\n",
        tests="[]\n",
    )
    retry = evals._build_rulespec_eval_prompt(
        citation=REGULATION,
        mode="cold",
        workspace=EvalWorkspace(
            root=tmp_path,
            source_text_file=tmp_path / "source.txt",
            manifest_file=tmp_path / "context-manifest.json",
            source_metadata={
                "source_attestation": {
                    "requested_corpus_citation_path": REGULATION,
                    "resolved_text_sha256": hashlib.sha256(
                        CONDITION_SOURCE.encode("utf-8")
                    ).hexdigest(),
                }
            },
        ),
        context_files=[],
        target_file_name="999.yaml",
        target_ref_prefix=None,
        include_tests=True,
        runner_backend="codex",
        policyengine_rule_hint=None,
        require_complete_source_unit=True,
        validation_retry_feedback=["[complete-source-unit:tests] example finding"],
        validation_retry_candidate=candidate,
    )

    assert first.count(block) == 1
    assert retry.count(block) == 1
    assert retry[: retry.index(block)] == first[: first.index(block)]


@pytest.mark.parametrize(
    "run_id",
    ["35863402410", "36072201077"],
)
def test_a_parameter_only_candidate_has_rows_but_no_tests_finding(run_id):
    """Documented: the check runs only with a principal derived rule."""
    snapshot = json.loads((FIXTURES / "snapshot.json").read_text(encoding="utf-8"))
    case = snapshot["cases"][run_id]

    assert _fixture_obligations(run_id, case["citation"]).pair_conditions
    assert not any(
        "require paired positive/blocking cases" in finding
        for finding in case["findings"]
    )
