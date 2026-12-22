"""The manual and form unit prompt offers exactly the deferrals the validator credits.

Since the complete-source check reads a deferral at a manual or form unit's
own module target, it credits none there (`deferral/manual-unit-uncredited`
for a precise reason, `deferral/reason-imprecise` otherwise), and the
deferred-output target check refuses the corpus-shaped `manuals/` and `forms/`
roots. The generation prompt still told such a unit to defer an unmarked
paragraph at the module target with its sentence quoted in `reason`, so an
encoder that followed it was refused. The prompt now offers no deferral for
these units and names the encoded forms instead; these tests pin the prompt
and the validator together. A duty of the agency or the worker is not an output:
it is quoted in a proof excerpt of the rule whose condition it governs or in
`module.summary`, so a unit that states only such a duty
ends unproven instead of clean. All source texts are synthetic.
"""

from __future__ import annotations

import functools

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.evals import EvalWorkspace
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    find_deferred_output_issues,
    numeric_value_is_grounded,
)

MANUAL = "us-az/manual/des/faa5/na-utility-expenses-and-allowances/block-20"
MANUAL_TARGET = "us-az:policies/des/faa5/na-utility-expenses-and-allowances/block-20"
MANUAL_CORPUS_ROOT = (
    "us-az:manuals/des/faa5/na-utility-expenses-and-allowances/block-20"
)
FORM = "us-ks/form/department-of-revenue/k-40es"
# A federal manual unit, where a U.S. Code dependency reason is precise.
FEDERAL_MANUAL = "us/manual/ssa/poms/si/01320.430/block-19"
FEDERAL_MANUAL_TARGET = "us:policies/ssa/poms/si/01320.430/block-19"
STATUTE = "us/statute/26/24/c"

VERIFY_SOURCE = (
    "Verify the energy assistance amount when the budgetary unit receives "
    "energy assistance."
)
POINTER_SENTENCE = "See Shelter Cost Sharing for more information on shared expenses."
REFERRED_VALUE_SOURCE = (
    "The allowable meal cost for a live-in medical assistant is the maximum "
    "allotment for a one-person budgetary unit. See Thrifty Food Plan for the "
    "amount."
)
USC_SOURCE = "The amount is determined under 26 U.S.C. 152(c)."
USC_REASON = "Cannot be computed until 26 U.S.C. 152(c) is encoded."

NO_CREDIT = "no `module.deferred_outputs` entry gets coverage credit"
# What the earlier note asked for a duty to verify.
OLD_DUTY_TEXTS = (
    "`<object>_verification_required`",
    "a duty to verify something when conditions that the source states occur",
    "do not apply to such a duty",
)

# The instruction the earlier note gave, and the reason it asked for.
OLD_NOTE_INSTRUCTION = "Defer its output at the module's own target"
OLD_NOTE_REASON = (
    f'The source states "{VERIFY_SOURCE}" The verified amount is not supplied.'
)


def _flat(text):
    return " ".join(text.split())


def _eval_prompt(tmp_path, corpus_citation_path):
    source_file = tmp_path / "source.txt"
    source_file.write_text(VERIFY_SOURCE)
    workspace = EvalWorkspace(
        root=tmp_path,
        source_text_file=source_file,
        manifest_file=tmp_path / "context-manifest.json",
        source_metadata={
            "source_attestation": {
                "requested_corpus_citation_path": corpus_citation_path
            }
        },
    )
    return evals._build_eval_prompt(
        citation=corpus_citation_path,
        mode="cold",
        workspace=workspace,
        context_files=[],
        target_file_name="a.yaml",
        include_tests=True,
        runner_backend="codex",
        require_complete_source_unit=True,
    )


def _complete_source_issues(candidate, source, cases, citation=MANUAL):
    profile = _numeric_profile_for_citation_path(citation)
    bindings = sc.collect_artifact_numeric_bindings(
        candidate, extract_named_scalars=extract_named_scalar_occurrences
    )
    return list(
        sc.analyze_complete_source_unit(
            candidate,
            source,
            corpus_citation_path=citation,
            test_cases=cases,
            extract_numeric_occurrences=functools.partial(
                extract_typed_numeric_inventory_occurrences_from_text,
                profile=profile,
            ),
            extract_numeric_grounding_occurrences=functools.partial(
                extract_typed_numeric_occurrences_from_text, profile=profile
            ),
            extract_named_scalars=extract_named_scalar_occurrences,
            numeric_value_is_grounded=numeric_value_is_grounded,
            artifact_numeric_values=tuple(value for _name, value in bindings),
            artifact_numeric_bindings=bindings,
        ).issues
    )


def _credited_end_to_end(output, reason, *, source, citation):
    """Whether a deferral earns coverage and also passes the target check."""

    payload = {
        "module": {
            "source_verification": {"corpus_citation_path": citation},
            "deferred_outputs": [{"output": output, "reason": reason}],
        }
    }
    covered, _issues = sc._deferred_coverage(
        payload,
        corpus_citation_path=citation,
        source_text=source,
        branches=sc.recognize_source_structure(source),
    )
    return bool(covered) and not find_deferred_output_issues(yaml.safe_dump(payload))


# Prompt side.


@pytest.mark.parametrize("citation", [MANUAL, FORM])
def test_manual_and_form_prompts_offer_no_deferral(tmp_path, citation):
    prompt = _flat(_eval_prompt(tmp_path, citation))
    assert OLD_NOTE_INSTRUCTION not in prompt
    assert "quote its source sentence and missing value" not in prompt
    # The verification-duty output and its override of the administrative-text
    # rules are gone.
    for old in OLD_DUTY_TEXTS:
        assert old not in prompt
    # The encode-or-defer plan is encode-only and names no deferral target.
    assert "- DEFER a branch only when" not in prompt
    assert "<marker>/<marker>#<name>" not in prompt
    assert "and ENCODE each one" in prompt
    for text in (
        f"In a manual or form unit, {NO_CREDIT}, at any target or with any `reason`",
        "This replaces every DEFER ground and deferral alternative elsewhere",
        "including the deferral form of the cross-reference rules. Use these "
        "forms instead:",
        "A branch that states only a duty of the agency or the worker is covered "
        "by an additional proof atom whose excerpt quotes it word for word, in "
        "the rule whose condition it governs; when it governs no rule, quote it in "
        "`module.summary`",
        "a value or determination that the source text names but does not "
        "state, and takes from another section, page, or chart",
        "otherwise declare it as a local input of the rule that uses it, named "
        "for what the source calls it. A number, rate, or date that this unit "
        "prints is a `kind: parameter` rule with that value, never a local "
        "input, even when the unit also points elsewhere for it. This holds "
        "also for a number inside a question, a flow chart, or a worker "
        "instruction. When the source tests a value against that number, compare "
        "a numeric input with the parameter; never fold the number into a Boolean "
        "input name such as `younger_than_18`",
        "a duty of the agency or the worker, such as to verify, document, "
        "contact, record, post, request, refer, notify, or monitor: it is not an "
        "entitlement rule",
        "As for any administrative duty, do not make it an output. Quote its sentence word for word in the "
        "excerpt of an additional proof atom of the rule whose condition it "
        "governs; when it governs no rule, quote it in `module.summary`. A "
        "`source:` locator alone does not state the duty",
        "A number that the duty states, such as a deadline in days, is still a "
        "`kind: parameter` rule with that value; no formula needs to read it",
        "inside a worker instruction: it is still a rule. Such instructions "
        "include to count, exclude, deduct, or budget an amount, to deny, "
        "approve, or close, to determine that a reduction applies, and to "
        "compute an amount or a share when stated conditions hold",
        "When the source makes verification, or its absence, change eligibility "
        "or an amount (for example, an expense that is not verified is not "
        "allowed), that consequence is a rule",
        "the facts of a worked example, such as a named or sample person and "
        "the example's own amounts: test material for the companion tests, "
        "never a rule or an input that a formula reads",
        "A method of computation that the example shows, and that the unit "
        "states nowhere else, is still a rule: encode it with inputs",
        "Name each number of the example in a `kind: parameter` that states one "
        "value, whose name starts with `example_`, and that no formula reads; "
        "give it only a short `source:` locator, with no excerpt that quotes the "
        "example's sentence",
        "(such as `See X for ...`) and states no condition, value, or "
        "computation: no output and no deferral; when it has a printed marker, "
        "cite that branch in the `source:` of the rule it relates to",
        "never invent a marker",
    ):
        assert text in prompt


def test_the_manual_note_names_no_deferral_form():
    note = evals._manual_or_form_unit_deferral_note(MANUAL)
    assert "#<name>" not in note
    assert MANUAL_TARGET not in note
    assert "`reason`" in note  # only in "with any `reason`"


def test_a_statute_prompt_keeps_its_deferral_guidance(tmp_path):
    prompt = _eval_prompt(tmp_path, STATUTE)
    assert evals._manual_or_form_unit_deferral_note(STATUTE) == ""
    assert NO_CREDIT not in _flat(prompt)
    assert evals._format_branch_coverage_plan(
        "us:statutes/26/24/c"
    ) == evals._format_branch_coverage_plan(
        "us:statutes/26/24/c", manual_or_form_unit=False
    )
    assert "_verification_required" not in prompt
    assert "- DEFER a branch only when" in prompt
    assert "`us:statutes/26/24/c/<marker>/<marker>#<name>`" in prompt


def test_the_statute_repair_guidance_is_unchanged():
    anchor = "us:statutes/26/24/c"
    rendered = evals._format_completeness_repair_guidance(anchor)
    assert rendered == evals._format_completeness_repair_guidance(
        anchor, manual_or_form_unit=False
    )
    assert rendered.endswith(
        "- Keep or add a deferral only when:\n"
        f"  {evals._DEFERRAL_GROUNDS}.\n"
        "- A deferred output path puts the branch after the module path as\n"
        f"  slash-separated markers: `{anchor}/<marker>/<marker>#<name>`.\n"
        "  Never use parentheses such as `a(1)(A)`, another jurisdiction prefix, "
        "or the\n  bare module path for a branch.\n"
    )


def _imprecise_manual_finding():
    payload = {
        "module": {
            "deferred_outputs": [
                {"output": f"{MANUAL_TARGET}#x", "reason": OLD_NOTE_REASON}
            ]
        }
    }
    _covered, (issue,) = sc._deferred_coverage(
        payload,
        corpus_citation_path=MANUAL,
        source_text=VERIFY_SOURCE,
        branches=sc.recognize_source_structure(VERIFY_SOURCE),
    )
    return issue


def test_the_manual_retry_guidance_lists_no_deferral_ground():
    issue = _imprecise_manual_finding()
    assert issue.check == sc.CHECK_DEFERRAL_REASON_IMPRECISE.id
    retry = evals._format_validation_retry_feedback(
        (issue,),
        deferral_anchor=MANUAL_TARGET,
        manual_or_form_unit=True,
    )
    assert "Keep or add a deferral only when" not in retry
    assert evals._DEFERRAL_GROUNDS not in retry
    assert "and no deferral ground applies" in _flat(retry)
    assert "apply exactly that fix. Otherwise" not in _flat(retry)
    # The validator's own advice and the CHECK FIXES line agree with it.
    assert sc._MANUAL_UNIT_DEFERRAL_ADVICE in retry
    fix = evals._MANUAL_OR_FORM_UNIT_ENCODE_FIRST_FIXES[
        sc.CHECK_DEFERRAL_REASON_IMPRECISE.id
    ]
    assert f"Fix: {fix}" in retry
    assert "Keep a deferral only on a deferral ground" not in retry


@pytest.mark.parametrize(
    ("citation", "manual"), [(MANUAL, True), (FORM, True), (STATUTE, False)]
)
def test_the_prompt_builder_marks_manual_and_form_retries(
    tmp_path, monkeypatch, citation, manual
):
    seen = {}
    real = evals._format_validation_retry_feedback

    def spy(feedback, **kwargs):
        seen.update(kwargs)
        return real(feedback, **kwargs)

    monkeypatch.setattr(evals, "_format_validation_retry_feedback", spy)
    _eval_prompt(tmp_path, citation)
    assert seen["manual_or_form_unit"] is manual


def test_the_statute_retry_guidance_keeps_its_deferral_grounds():
    rendered = evals._format_validation_retry_feedback(
        ("[complete-source-unit:deferral] x",),
        deferral_anchor="us:statutes/26/24/c",
    )
    assert "Keep or add a deferral only when" in rendered
    assert NO_CREDIT not in _flat(rendered)
    assert (
        "Fix: "
        + evals._COMPLETENESS_ENCODE_FIRST_FIXES[
            "complete-source-unit:structure/branch-unencoded"
        ]
        not in rendered
    )  # untyped feedback renders no CHECK FIXES block


def _path_correction_findings():
    """Findings that correct a manual deferral's output path, not its credit."""

    source = "(a) The amount is determined under 26 U.S.C. 152(c).\n(b) Count wages."
    payload = {
        "module": {
            "source_verification": {"corpus_citation_path": FEDERAL_MANUAL},
            "deferred_outputs": [
                {
                    "output": f"{FEDERAL_MANUAL_TARGET}#x",
                    "reason": f"Branch {FEDERAL_MANUAL}(a) cannot be computed "
                    "until 26 U.S.C. 152(c) is encoded.",
                },
                {
                    "output": "us:policies/ssa/poms/si/other/b#y",
                    "reason": USC_REASON,
                },
                {
                    "output": "us:manuals/ssa/poms/si/01320.430/block-19/a#z",
                    "reason": USC_REASON,
                },
            ],
        }
    }
    _covered, issues = sc._deferred_coverage(
        payload,
        corpus_citation_path=FEDERAL_MANUAL,
        source_text=source,
        branches=sc.recognize_source_structure(
            source, corpus_citation_path=FEDERAL_MANUAL
        ),
    )
    return (*issues, *find_deferred_output_issues(yaml.safe_dump(payload)))


def test_a_manual_retry_removes_a_deferral_whose_path_a_finding_corrects():
    """The validator still names a corrected deferral target for these units;
    the retry's CHECK FIXES lines say to remove the deferral instead."""

    findings = _path_correction_findings()
    checks = {issue.check for issue in findings}
    path_checks = {
        sc.CHECK_DEFERRAL_BRANCH_DROPPED_FROM_OUTPUT.id,
        sc.CHECK_DEFERRAL_NON_SOURCE_ROOT.id,
        "deferred-outputs/target-not-absolute",
    }
    assert path_checks <= checks
    retry = evals._format_validation_retry_feedback(
        findings,
        deferral_anchor=FEDERAL_MANUAL_TARGET,
        manual_or_form_unit=True,
    )
    fix_lines = [line for line in retry.splitlines() if line.startswith("  Fix: ")]
    assert fix_lines
    for check in path_checks:
        assert (
            evals._MANUAL_OR_FORM_UNIT_ENCODE_FIRST_FIXES[check]
            == evals._MANUAL_OR_FORM_UNIT_REMOVE_DEFERRAL
        )
    for line in fix_lines:
        assert "No deferral is credited in a manual or form unit" in line, line
    assert "Preserve that branch" not in "\n".join(fix_lines)

    # Alone, the target finding renders no completeness block, but its fix
    # line still says to remove the deferral.
    (target_only,) = [
        issue
        for issue in findings
        if issue.check == "deferred-outputs/target-not-absolute"
    ]
    alone = evals._format_validation_retry_feedback(
        (target_only,),
        deferral_anchor=FEDERAL_MANUAL_TARGET,
        manual_or_form_unit=True,
    )
    assert f"Fix: {evals._MANUAL_OR_FORM_UNIT_REMOVE_DEFERRAL}" in alone


# Prompt and validator together.


@pytest.mark.parametrize("citation", [MANUAL, FEDERAL_MANUAL, FORM])
@pytest.mark.parametrize(
    "where",
    ["module-target", "module-target-branch", "corpus-root", "corpus-root-branch"],
)
@pytest.mark.parametrize(
    ("reason", "source"),
    [
        (OLD_NOTE_REASON, VERIFY_SOURCE),
        (USC_REASON, USC_SOURCE),
        ("x", VERIFY_SOURCE),
    ],
    ids=["old-note-form", "precise-usc-dependency", "bare"],
)
def test_no_deferral_is_credited_in_a_manual_or_form_unit(
    citation, where, reason, source
):
    """The credited set the manual-unit prompt must describe is empty."""

    target = sc._manual_or_form_module_target(citation)
    corpus_root = sc._rulespec_target_base(citation)
    assert target is not None
    output = {
        "module-target": f"{target}#x",
        "module-target-branch": f"{target}/a#x",
        "corpus-root": f"{corpus_root}#x",
        "corpus-root-branch": f"{corpus_root}/a#x",
    }[where]
    text = f"(a) {source}" if where.endswith("branch") else source
    assert not _credited_end_to_end(output, reason, source=text, citation=citation)


def test_the_harness_detects_credit_where_the_validator_gives_it():
    """A statute deferral with a precise reason is credited, so the empty set
    above is a property of manual and form units, not of the helper."""

    assert _credited_end_to_end(
        "us:statutes/26/24/c#x", USC_REASON, source=USC_SOURCE, citation=STATUTE
    )


def _deferred_only(citation, output, reason):
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "s",
                "status": "deferred",
                "source_verification": {"corpus_citation_path": citation},
                "deferred_outputs": [{"output": output, "reason": reason}],
            },
            "rules": [],
        }
    )


def test_the_form_the_old_note_offered_is_still_refused():
    """The known-bad case: refused before and after this change."""

    candidate = _deferred_only(
        MANUAL, f"{MANUAL_TARGET}#energy_assistance_verification", OLD_NOTE_REASON
    )
    assert find_deferred_output_issues(candidate) == []
    issues = _complete_source_issues(candidate, VERIFY_SOURCE, [])
    assert [issue.check for issue in issues] == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]

    # A reason that names an exact dependency is read and still not credited.
    precise = _deferred_only(
        FEDERAL_MANUAL, f"{FEDERAL_MANUAL_TARGET}#determined_amount", USC_REASON
    )
    assert find_deferred_output_issues(precise) == []
    issues = _complete_source_issues(precise, USC_SOURCE, [], FEDERAL_MANUAL)
    assert sc.CHECK_DEFERRAL_MANUAL_UNIT_UNCREDITED.id in [
        issue.check for issue in issues
    ]


def _module(inputs, rule):
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "s",
                "source_verification": {"corpus_citation_path": MANUAL},
            },
            "inputs": [
                {"name": name, "entity": "Household", "dtype": dtype, "period": "Month"}
                for name, dtype in inputs
            ],
            "rules": [
                {
                    "kind": "derived",
                    "entity": "Household",
                    "period": "Month",
                    "source": "Arizona DES FAA5, block 20",
                    **rule,
                }
            ],
        },
        sort_keys=False,
    )


# A substantive rule beside a staff duty: the duty is no output of its own. The
# validator accepts a `source:` citation; the prompt asks for a quote as well.
ALLOWANCE_SENTENCE = (
    "The budgetary unit is eligible for the energy allowance when it receives "
    "energy assistance."
)
_DUTY_CITED_MODULE = _module(
    [("receives_energy_assistance", "Boolean")],
    {
        "name": "energy_allowance_eligible",
        "dtype": "Judgment",
        "versions": [
            {"effective_from": "2026-08-01", "formula": "receives_energy_assistance"}
        ],
    },
)
_DUTY_CITED_CASES = [
    {
        "name": name,
        "period": "2026-08",
        "input": {"receives_energy_assistance": value},
        "output": {"energy_allowance_eligible": expected},
    }
    for name, value, expected in (
        ("receives", True, "holds"),
        ("does_not_receive", False, "not_holds"),
    )
]
# With printed markers, the rule cites the duty branch and the pointer branch.
_MARKED_DUTY_CITED_MODULE = _DUTY_CITED_MODULE.replace(
    "source: Arizona DES FAA5, block 20",
    f"source: {MANUAL}(a); {MANUAL}(b); {MANUAL}(c)",
)
assert _MARKED_DUTY_CITED_MODULE != _DUTY_CITED_MODULE
_REFERRED_VALUE_MODULE = _module(
    [
        ("one_person_maximum_allotment", "Money"),
        ("has_live_in_medical_assistant", "Boolean"),
    ],
    {
        "name": "medical_assistant_meal_allowable_amount",
        "dtype": "Money",
        "versions": [
            {
                "effective_from": "2026-08-01",
                "formula": "one_person_maximum_allotment "
                "if has_live_in_medical_assistant else 0",
            }
        ],
    },
)
_REFERRED_VALUE_CASES = [
    {
        "name": name,
        "period": "2026-08",
        "input": {
            "one_person_maximum_allotment": 298,
            "has_live_in_medical_assistant": present,
        },
        "output": {"medical_assistant_meal_allowable_amount": expected},
    }
    for name, present, expected in (("present", True, 298), ("absent", False, 0))
]


@pytest.mark.parametrize(
    ("candidate", "source", "cases"),
    [
        (
            _DUTY_CITED_MODULE,
            f"{ALLOWANCE_SENTENCE} {VERIFY_SOURCE}",
            _DUTY_CITED_CASES,
        ),
        (
            _DUTY_CITED_MODULE,
            f"{ALLOWANCE_SENTENCE} {VERIFY_SOURCE} {POINTER_SENTENCE}",
            _DUTY_CITED_CASES,
        ),
        (_REFERRED_VALUE_MODULE, REFERRED_VALUE_SOURCE, _REFERRED_VALUE_CASES),
        (
            _MARKED_DUTY_CITED_MODULE,
            f"(a) {ALLOWANCE_SENTENCE}\n(b) {VERIFY_SOURCE}\n(c) {POINTER_SENTENCE}",
            _DUTY_CITED_CASES,
        ),
    ],
    ids=[
        "duty-cited-in-governed-rule",
        "pointer-sentence-without-output",
        "referred-value",
        "marked-duty-and-pointer-cited-in-source",
    ],
)
def test_each_encoded_form_the_prompt_offers_passes_completeness(
    candidate, source, cases
):
    assert find_deferred_output_issues(candidate) == []
    assert _complete_source_issues(candidate, source, cases) == []


def test_a_printed_value_taken_as_a_local_input_is_refused():
    """The note keeps a printed number a parameter: numeric recall refuses a
    module that moves it into a local input, also when the unit points
    elsewhere for the amount."""

    source = REFERRED_VALUE_SOURCE.replace(
        "budgetary unit.", "budgetary unit, currently $298."
    )
    assert "$298" in source
    checks = [
        issue.check
        for issue in _complete_source_issues(
            _REFERRED_VALUE_MODULE, source, _REFERRED_VALUE_CASES
        )
    ]
    assert "complete-source-unit:numeric-recall/value-unnamed" in checks


def test_a_manual_retry_of_an_unproven_empty_module_offers_no_deferral():
    empty = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "s",
                "source_verification": {"corpus_citation_path": MANUAL},
            },
            "rules": [],
        }
    )
    issues = [
        issue
        for issue in _complete_source_issues(empty, VERIFY_SOURCE, [])
        if issue.check == "complete-source-unit:non-computational/unproven"
    ]
    assert issues
    retry = evals._format_validation_retry_feedback(
        tuple(issues), deferral_anchor=MANUAL_TARGET, manual_or_form_unit=True
    )
    fix = evals._MANUAL_OR_FORM_UNIT_ENCODE_FIRST_FIXES[
        "complete-source-unit:non-computational/unproven"
    ]
    assert f"Fix: {fix}" in retry
    assert (
        "in `module.deferred_outputs` with a reason"
        not in retry.split("=== BEGIN CHECK FIXES")[1]
    )


def test_a_statute_retry_with_deferral_findings_is_unchanged_by_the_flag():
    findings = _path_correction_findings()
    assert evals._format_validation_retry_feedback(
        findings, deferral_anchor="us:statutes/26/24/c"
    ) == evals._format_validation_retry_feedback(
        findings, deferral_anchor="us:statutes/26/24/c", manual_or_form_unit=False
    )


# Staff duties and worked examples.

REGULATION = "us/regulation/7/273/10"
NEW_DUTY_TEXTS = (
    "a duty of the agency or the worker",
    "is still a rule",
    "the facts of a worked example",
    "starts with `example_`",
    evals._MANUAL_OR_FORM_UNIT_DUTY_NOT_OUTPUT,
)


@pytest.mark.parametrize("citation", [STATUTE, REGULATION])
def test_statute_and_regulation_prompts_carry_no_staff_duty_text(tmp_path, citation):
    prompt = _eval_prompt(tmp_path, citation)
    assert evals._manual_or_form_unit_deferral_note(citation) == ""
    for text in (*NEW_DUTY_TEXTS, *OLD_DUTY_TEXTS):
        assert text not in prompt
        assert text not in _flat(prompt)


def test_the_note_keeps_the_administrative_text_rules(tmp_path):
    """The older summary-only and pass-through rules are in the same manual
    prompt, and the note no longer overrides them."""

    prompt = _flat(_eval_prompt(tmp_path, MANUAL))
    assert (
        "If `./source.txt` is a broad application, furnishing, administrative "
        "duty, or purpose clause without a computable policy condition, "
        "preserve it in `module.summary`" in prompt
    )
    assert "Do not encode a pure pass-through rule" in prompt
    note = _flat(evals._manual_or_form_unit_deferral_note(MANUAL))
    assert "As for any administrative duty" in note
    assert "summary-only" not in note
    assert "pass-through" not in note
    assert "_verification_required" not in note


def test_the_manual_retry_guidance_says_a_duty_is_no_output():
    issue = _imprecise_manual_finding()
    retry = _flat(
        evals._format_validation_retry_feedback(
            (issue,), deferral_anchor=MANUAL_TARGET, manual_or_form_unit=True
        )
    )
    assert (
        "A branch that states only a duty of the agency or the worker is "
        "covered by an additional proof atom whose excerpt quotes it word for "
        "word, in the rule whose condition it governs; when it governs no rule, quote it in "
        "`module.summary`. Do not make the duty an output." in retry
    )
    assert "that a worker instruction states is still a rule to encode" in retry
    assert "A number that the duty states is still a `kind: parameter` rule" in retry
    assert "a consequence of verification, or its absence" in retry
    statute = evals._format_completeness_repair_guidance("us:statutes/26/24/c")
    assert "duty of the agency or the worker" not in statute


def test_a_duty_only_unit_ends_unproven_and_its_retry_says_why():
    """The expected outcome for a unit that states only a staff duty: the
    empty module is refused as unproven, and the retry does not ask for the
    duty as an output."""

    empty = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "s",
                "source_verification": {"corpus_citation_path": MANUAL},
            },
            "rules": [],
        }
    )
    issues = _complete_source_issues(empty, VERIFY_SOURCE, [])
    assert [issue.check for issue in issues] == [
        "complete-source-unit:non-computational/unproven"
    ]
    fix = evals._MANUAL_OR_FORM_UNIT_ENCODE_FIRST_FIXES[issues[0].check]
    assert evals._MANUAL_OR_FORM_UNIT_DUTY_NOT_OUTPUT in fix
    assert fix.endswith(evals._MANUAL_OR_FORM_UNIT_NO_CREDIT)
    retry = evals._format_validation_retry_feedback(
        tuple(issues), deferral_anchor=MANUAL_TARGET, manual_or_form_unit=True
    )
    assert f"Fix: {fix}" in retry


EXAMPLE_SOURCE = (
    "Deduct $50 from earned income. Example: Ms. J earns $400 a month. Her "
    "countable earned income is $350."
)


def _parameter(name, value):
    return {
        "name": name,
        "kind": "parameter",
        "dtype": "Money",
        "unit": "USD",
        "source": "Arizona DES FAA5, block 20",
        "versions": [{"effective_from": "2026-08-01", "formula": str(value)}],
    }


def _example_module(example_parameters):
    payload = yaml.safe_load(
        _module(
            [("earned_income", "Money")],
            {
                "name": "countable_earned_income",
                "dtype": "Money",
                "versions": [
                    {
                        "effective_from": "2026-08-01",
                        "formula": "max(earned_income - earned_income_deduction, 0)",
                    }
                ],
            },
        )
    )
    payload["rules"][:0] = [
        _parameter("earned_income_deduction", 50),
        *(_parameter(name, value) for name, value in example_parameters),
    ]
    return yaml.safe_dump(payload, sort_keys=False)


_EXAMPLE_CASES = [
    {
        "name": "worked_example",
        "period": "2026-08",
        "input": {"earned_income": 400},
        "output": {"countable_earned_income": 350},
    },
    {
        "name": "below_deduction",
        "period": "2026-08",
        "input": {"earned_income": 30},
        "output": {"countable_earned_income": 0},
    },
]


@pytest.mark.parametrize("quoted", [False, True])
def test_a_proof_excerpt_of_the_duty_covers_its_marked_branch(quoted):
    """The form the prompt asks for clears the validator's branch check."""

    duty = "The worker must verify earned income with a pay stub."
    payload = yaml.safe_load(_example_module([]))
    rule = payload["rules"][-1]
    atoms = [_excerpt_atom("Deduct $50 from earned income.")]
    if quoted:
        atoms.append(_excerpt_atom(duty))
    rule["metadata"] = {"proof": {"atoms": atoms}}
    issues = _complete_source_issues(
        yaml.safe_dump(payload, sort_keys=False),
        f"(1) Deduct $50 from earned income.\n(2) {duty}",
        _EXAMPLE_CASES,
    )
    unencoded = [
        issue
        for issue in issues
        if issue.check == "complete-source-unit:structure/branch-unencoded"
    ]
    assert len(unencoded) == (0 if quoted else 1), issues
    assert all("(2)" in str(issue) or "/2" in str(issue) for issue in unencoded)


def _excerpt_atom(excerpt):
    return {
        "path": "versions[0].formula",
        "kind": "condition",
        "source": {"corpus_citation_path": MANUAL, "excerpt": excerpt},
    }


def test_a_worked_example_goes_in_tests_and_unread_example_parameters():
    """The form the note names passes: the general rule, the example as a
    companion case, and its numbers in `example_` parameters that no formula
    reads. Numeric recall still asks for those numbers, which is why the note
    names the parameters."""

    with_examples = _example_module(
        (("example_earned_income", 400), ("example_countable_earned_income", 350))
    )
    assert _complete_source_issues(with_examples, EXAMPLE_SOURCE, _EXAMPLE_CASES) == []
    without = _example_module(())
    checks = [
        issue.check
        for issue in _complete_source_issues(without, EXAMPLE_SOURCE, _EXAMPLE_CASES)
    ]
    assert checks == ["complete-source-unit:numeric-recall/value-unnamed"] * 2


DEADLINE_DUTY_SOURCE = (
    "When the budgetary unit reports a change, the worker must verify the "
    "change within 10 days."
)


def test_a_number_in_a_duty_stays_a_parameter():
    """A duty that prints a number: an empty module fails numeric recall, and
    the form the note names (a parameter for the number, no output for the
    duty) passes."""

    empty = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "s",
                "source_verification": {"corpus_citation_path": MANUAL},
            },
            "rules": [],
        }
    )
    checks = [
        issue.check
        for issue in _complete_source_issues(empty, DEADLINE_DUTY_SOURCE, [])
    ]
    assert "complete-source-unit:numeric-recall/value-unnamed" in checks
    parameter_only = yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "s",
                "source_verification": {"corpus_citation_path": MANUAL},
            },
            "rules": [
                {
                    "name": "change_verification_deadline_days",
                    "kind": "parameter",
                    "dtype": "Integer",
                    "source": "Arizona DES FAA5, block 20",
                    "versions": [{"effective_from": "2026-08-01", "formula": "10"}],
                }
            ],
        },
        sort_keys=False,
    )
    assert _complete_source_issues(parameter_only, DEADLINE_DUTY_SOURCE, []) == []
