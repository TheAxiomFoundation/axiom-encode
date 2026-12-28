"""A U.S. statute or regulation unit takes a cited value as an input, not a deferral.

The prompt offered "Cannot be computed until <provision> is encoded" as a
deferral ground, and the encoder used it for units whose own text states the
rule. These units now follow the order that a manual unit has: import the cited
provision's export, else declare a named local input. All texts are synthetic.
"""

from __future__ import annotations

import functools
import hashlib

import pytest
import yaml

from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.evals import EvalWorkspace

SOURCE = (
    "Except as provided in section 88888(c), the amount is reduced as provided in "
    "section 99999(b) of title 42."
)
MISSING_SOURCES = "Missing cited RuleSpec sources detected"
CROSS_REFERENCE_REASON = "Cannot be computed until"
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
        citation=kwargs.pop("eval_citation", citation),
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
    assert (
        "DEFER a branch only when the named-provision rule asks for it, or "
        "ground (2) or (3) holds: (2) the branch is a bare" in prompt
    )
    assert "(3) the source is a statute or a U.S. federal regulation" in prompt
    for text in (
        "That another provision is not encoded yet is not a reason to defer. This "
        "replaces every rule elsewhere in this prompt that, because a cited "
        "provision is absent, deferred, empty or lacks the export, says to defer, "
        "to stop, not to create a local input, fact or Boolean for it, or not to emit a "
        "formula or amount that leaves out a carve-out.",
        "The filing-status rules and the naming rule for completed federal-return "
        "amounts stay in force.",
        "the general rule `and not` one local Boolean for each cited provision, "
        "true when that provision takes the case out "
        "(`excepted_under_section_<section>`)",
        "the amount before the exception, as an output whose name says so, and a "
        "second output with `dtype: Judgment` and the formula `not "
        "excepted_under_section_<section>`. Write no `else: 0` for the excepted case.",
        "For such an amount this form replaces the rule against an exception that "
        "stands only in a standalone helper",
        "`Notwithstanding section X` needs no input",
        "When a filing-status rule forbids the input and no export exists, defer only "
        "that output",
        "an exception in the opening words of a parent paragraph applies only to the "
        'result that the parent states. This line says how to read "only" and "unless" in '
        "the surrounding-context lines; those lines do not overrule it. Keep the exception "
        "when this unit completes the parent's sentence, when this unit decides the same "
        "consequence, or when the parent says that the exception applies to the paragraphs "
        "below it (`except as provided in (d), the following apply`). A unit with its own "
        "condition and a different consequence states another result: leave the exception "
        "out, also when both concern the same household;",
        "name the input for the limit being met or exceeded, never `subject_to_...`",
        "A number, rate, or date that this unit prints is a `kind: parameter` rule",
        "Only when the whole unit says nothing but that another provision applies "
        "or decides, write `module.status: deferred`, `rules: []`, and one deferred "
        "output for the unit",
        "import its exact copied export when the context has one. Otherwise "
        "declare it as a local input of the rule that uses it",
        "Never let one input stand for the whole rule of this text",
        "Never set a value, rate, date, or condition for the cited provision",
        "in a unit with other rules: no rule, no input, and no deferral",
    ):
        assert text in prompt


def test_the_missing_source_section_goes_away_with_the_rule(tmp_path):
    """That section forbids the local input that the rule asks for."""

    unit = {"citation": US_UNITS[0], "eval_citation": "26 USC 24(c)"}
    assert MISSING_SOURCES in _prompt(tmp_path, complete=False, **unit)
    assert MISSING_SOURCES not in _prompt(tmp_path, **unit)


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


def _imprecise_deferral_issues(citation=US_UNITS[0]):
    source = "(a) The amount is set by the State agency.\n(b) Count wages."
    _covered, issues = sc._deferred_coverage(
        {
            "module": {
                "deferred_outputs": [
                    {"output": "us:statutes/26/24/c/a#x", "reason": "Not available."}
                ]
            }
        },
        corpus_citation_path=citation,
        source_text=source,
        branches=sc.recognize_source_structure(source),
    )
    assert [issue.check for issue in issues] == [sc.CHECK_DEFERRAL_REASON_IMPRECISE.id]
    return tuple(issues)


def test_the_retry_guidance_follows_the_rule():
    issues = _imprecise_deferral_issues()
    assert sc.US_IMPRECISE_DEFERRAL_RETRY_SHAPE in issues[0]
    retry = _flat(
        evals._format_validation_retry_feedback(
            issues,
            deferral_anchor="us:statutes/26/24/c",
            named_provision_inputs=True,
        )
    )
    assert (
        "Keep or add a deferral only when: the named-provision rule asks for it, or ground (2) or (3) holds: (2) the"
        in retry
    )
    assert "follow the named-provision rule in the complete-source rules" in retry
    assert CROSS_REFERENCE_GROUND not in retry
    assert CROSS_REFERENCE_REASON not in retry
    assert "Required shape" not in retry
    assert "Remove this deferral and encode the branch from the facts" in retry
    # The item keeps its type: its check still renders a CHECK FIXES line.
    assert "BEGIN CHECK FIXES" in retry


def test_the_retry_shape_stays_without_the_rule():
    retry = evals._format_validation_retry_feedback(
        _imprecise_deferral_issues(), deferral_anchor="us:statutes/26/24/c"
    )
    assert "Required shape" in retry
    assert CROSS_REFERENCE_REASON in retry


def test_a_whole_retry_prompt_names_the_cross_reference_reason_once(tmp_path):
    """Only the form for a unit that is nothing but a reference may print it."""

    prompt = _prompt(
        tmp_path,
        US_UNITS[0],
        validation_retry_feedback=_imprecise_deferral_issues(),
        validation_retry_candidate=evals.ValidationRetryCandidate(
            rulespec="format: rulespec/v1\nrules: []\n", tests="[]\n"
        ),
    )
    assert "BEGIN PRIOR VALIDATION FEEDBACK" in prompt
    assert _flat(prompt).count("Cannot be computed until") == 1
    assert "Required shape" not in prompt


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


def _completeness_checks(citation, source, module, tests=()):
    result = sc.analyze_complete_source_unit(
        yaml.safe_dump(module, sort_keys=False),
        source,
        corpus_citation_path=citation,
        test_cases=list(tests),
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            vp.extract_typed_numeric_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [getattr(issue, "check", str(issue)) for issue in result.issues]


REFERENCE_UNIT = "us/statute/26/99999/g"
REFERENCE_TEXT = (
    "For purposes of this section, marital status shall be determined under "
    "section 7703."
)


@pytest.mark.parametrize(
    ("deferred", "expected"),
    [
        (
            [
                {
                    "output": "us:statutes/26/99999/g#marital_status",
                    "reason": "Cannot be computed until 26 U.S.C. 7703 is encoded.",
                }
            ],
            [],
        ),
        ([], ["complete-source-unit:non-computational/unproven"]),
    ],
)
def test_a_unit_that_is_only_a_reference_needs_the_deferral(deferred, expected):
    module = {
        "format": "rulespec/v1",
        "module": {
            "source_verification": {"corpus_citation_path": REFERENCE_UNIT},
            "deferred_outputs": deferred,
        },
        "rules": [],
    }
    if deferred:
        module["module"]["status"] = "deferred"
        assert vp.find_empty_rules_module_issues(yaml.safe_dump(module)) == []
    else:
        del module["module"]["deferred_outputs"]
        assert vp.find_empty_rules_module_issues(yaml.safe_dump(module))
    assert _completeness_checks(REFERENCE_UNIT, REFERENCE_TEXT, module) == expected


def _module(citation, source, formula, inputs, *, name="benefit_amount", dtype="Money"):
    rule = {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "dtype": dtype,
        "period": "Year",
        "source": citation,
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {
                            "corpus_citation_path": citation,
                            "excerpt": source,
                        },
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
    }
    return {
        "format": "rulespec/v1",
        "module": {
            "summary": source,
            "source_verification": {"corpus_citation_path": citation},
        },
        "inputs": [
            {"name": item, "entity": "Person", "dtype": kind, "period": "Year"}
            for item, kind in inputs
        ],
        "rules": [rule],
    }


def _placeholder_checks(monkeypatch, tmp_path, relative, module):
    """The names of the checks that refuse a local input for a cited provision."""

    monkeypatch.setattr(
        vp, "_fetch_corpus_source_text", lambda _path: module["module"]["summary"]
    )
    repo = tmp_path / "rulespec-us"
    rules_file = repo / relative
    rules_file.parent.mkdir(parents=True, exist_ok=True)
    content = yaml.safe_dump(module, sort_keys=False)
    rules_file.write_text(content)
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=repo,
        axiom_rules_path=tmp_path / "engine",
        enable_oracles=False,
        local_corpus_release=None,
    )
    found = {
        "exception": pipeline._check_cross_reference_exception_placeholders(rules_file),
        "encoded": pipeline._check_encoded_cross_reference_placeholders(rules_file),
        "numeric": pipeline._check_cross_reference_numeric_placeholders(rules_file),
        "same-section": vp.find_missing_same_section_subsection_import_issues(
            content, rules_file=rules_file, policy_repo_path=repo
        ),
        "tax-status": vp.find_tax_status_component_local_input_issues(content),
    }
    return [name for name, issues in found.items() if issues]


PLAN_AMOUNT = "support_plan_amount_under_section_1382a_b_4"
SPONSOR_INCOME = "sponsor_income_under_section_998_9_b"


@pytest.mark.parametrize(
    ("citation", "relative", "source", "formula", "inputs"),
    [
        (
            "us/statute/42/99999/a",
            "statutes/42/99999/a.yaml",
            "The benefit is the base amount reduced by a support plan amount under "
            "section 1382a(b)(4).",
            f"max(0, base_amount - {PLAN_AMOUNT})",
            [("base_amount", "Money"), (PLAN_AMOUNT, "Money")],
        ),
        (
            "us/regulation/7/999/4/c",
            "regulations/7-cfr/999/4/c.yaml",
            "The countable income is the sponsor income under § 998.9(b) of this "
            "chapter less the support that the sponsor pays.",
            f"max(0, {SPONSOR_INCOME} - support_paid_by_sponsor)",
            [(SPONSOR_INCOME, "Money"), ("support_paid_by_sponsor", "Money")],
        ),
    ],
)
def test_a_module_in_the_new_form_passes(
    monkeypatch, tmp_path, citation, relative, source, formula, inputs
):
    module = _module(citation, source, formula, inputs)
    prefix = f"us:{relative.removesuffix('.yaml')}"
    first, second = (name for name, _kind in inputs)
    cases = [
        {
            "name": name,
            "period": "2026",
            "input": {
                f"{prefix}#input.{first}": high,
                f"{prefix}#input.{second}": low,
            },
            "output": {f"{prefix}#benefit_amount": max(0, high - low)},
        }
        for name, high, low in (("some", 900, 200), ("none", 900, 0), ("all", 5, 9))
    ]
    assert _completeness_checks(citation, source, module, cases) == []
    assert _placeholder_checks(monkeypatch, tmp_path, relative, module) == []


@pytest.mark.parametrize(
    ("relative", "source", "formula", "dtype", "refused"),
    [
        (
            "statutes/42/99999/a.yaml",
            "An individual is eligible unless the individual is disqualified under "
            "section 1382a(b)(4).",
            "individual_qualifies and not disqualified_under_section_1382a_b_4",
            "Judgment",
            ["exception"],
        ),
        (
            "statutes/42/99999/a.yaml",
            "The benefit is the amount determined under section 1382a(b)(4).",
            "amount_determined_under_section_1382a_b_4",
            "Money",
            ["numeric"],
        ),
        (
            "regulations/7-cfr/999/4/c.yaml",
            "An individual is eligible unless the individual is disqualified under "
            "section 1382a(b)(4).",
            "individual_qualifies and not disqualified_under_section_1382a_b_4",
            "Judgment",
            [],
        ),
    ],
)
def test_the_forms_that_a_check_still_refuses(
    monkeypatch, tmp_path, relative, source, formula, dtype, refused
):
    """The known limit: two checks refuse the named input in a statute unit."""

    citation = (
        "us/statute/42/99999/a"
        if relative.startswith("statutes")
        else "us/regulation/7/999/4/c"
    )
    module = _module(citation, source, formula, [], dtype=dtype)
    assert _placeholder_checks(monkeypatch, tmp_path, relative, module) == refused


CREDIT = "credit_before_section_88888_c_exception"
EXCEPTION = "excepted_under_section_88888_c"
AMOUNT_EXCEPTION_TEXT = (
    "Except as provided in section 88888(c), the credit is the countable expenses "
    "less the support that the sponsor pays."
)


@pytest.mark.parametrize(
    ("citation", "relative", "refused"),
    [
        ("us/regulation/7/999/4/c", "regulations/7-cfr/999/4/c.yaml", []),
        ("us/statute/42/99999/a", "statutes/42/99999/a.yaml", ["exception"]),
    ],
)
def test_the_amount_exception_form(monkeypatch, tmp_path, citation, relative, refused):
    """The second output gives the exception its test pair."""

    formula = "max(0, countable_expenses - support_paid)"
    inputs = [("countable_expenses", "Money"), ("support_paid", "Money")]
    module = _module(citation, AMOUNT_EXCEPTION_TEXT, formula, inputs, name=CREDIT)
    prefix = f"us:{relative.removesuffix('.yaml')}"

    def cases(with_exception):
        built = []
        for index, (expenses, support, excepted) in enumerate(
            ((9, 2, False), (9, 2, True), (2, 9, False), (9, 0, False))
        ):
            case = {
                "name": f"case_{index}",
                "period": "2026",
                "input": {
                    f"{prefix}#input.countable_expenses": expenses,
                    f"{prefix}#input.support_paid": support,
                },
                "output": {f"{prefix}#{CREDIT}": max(0, expenses - support)},
            }
            if with_exception:
                case["input"][f"{prefix}#input.{EXCEPTION}"] = excepted
                case["output"][f"{prefix}#no_section_88888_c_exception"] = (
                    "not_holds" if excepted else "holds"
                )
            built.append(case)
        return built

    assert _completeness_checks(
        citation, AMOUNT_EXCEPTION_TEXT, module, cases(False)
    ) == ["complete-source-unit:tests/exception-pair-missing"]

    second = _module(
        citation,
        AMOUNT_EXCEPTION_TEXT,
        f"not {EXCEPTION}",
        [(EXCEPTION, "Boolean")],
        name="no_section_88888_c_exception",
        dtype="Judgment",
    )
    module["rules"] += second["rules"]
    module["inputs"] += second["inputs"]
    assert (
        _completeness_checks(citation, AMOUNT_EXCEPTION_TEXT, module, cases(True)) == []
    )
    assert _placeholder_checks(monkeypatch, tmp_path, relative, module) == refused


@pytest.mark.parametrize("plain", [False, True])
def test_a_retry_that_only_corrects_a_path_does_not_remove_the_deferral(plain):
    item = (
        "[complete-source-unit:deferral] `module.deferred_outputs[0].output` is "
        "rooted at the source unit (`us:statutes/26/24/c#x`), but its otherwise "
        "precise reason cites exact source branch (`a`). Preserve that branch in "
        "the output path, for example `us:statutes/26/24/c/a#x`.\n"
        + sc.US_IMPRECISE_DEFERRAL_RETRY_SHAPE
    )
    if not plain:
        item = vp.ValidationIssue(
            item, check=sc.CHECK_DEFERRAL_BRANCH_DROPPED_FROM_OUTPUT
        )
    retry = _flat(
        evals._format_validation_retry_feedback(
            [item],
            deferral_anchor="us:statutes/26/24/c",
            named_provision_inputs=True,
        )
    )
    assert "for example `us:statutes/26/24/c/a#x`" in retry
    assert "Required shape" not in retry
    assert "Remove this deferral" not in retry
