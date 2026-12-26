"""Five instructions of the encoder, in every copy of its prompt.

Two kinds of test. The wording tests say that a rule stands once in every prompt that
it belongs to and that no sentence of a known kind says the opposite; they can't prove
that no other sentence does. The behaviour tests call the check or the test runner
that a rule names, with what the rule asks for and with what it rules out.
"""

import functools
import re
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from axiom_encode import cli
from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import surrounding_context as page_context
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.eval_prompt_surface import (
    render_uk_legislation_guidance,
)
from axiom_encode.prompts import encoder
from tests.test_claude_api_context import _prompt_workspace
from tests.test_evals import (
    _workspace_prompt_for_source_unit,
    _write_test_corpus_release,
)

LOUISIANA_UNIT = "us-la/statute/47:32"
# This block stands in every eval prompt, for UK law. It isn't part of the rules here.
UK_BLOCK = render_uk_legislation_guidance()


def _flat(text: str) -> str:
    return " ".join(text.split())


def _eval_prompt(root: Path, backend: str = "openai", **options) -> str:
    workspace, items = _prompt_workspace(root, ["context\n"])
    return evals._build_eval_prompt(
        LOUISIANA_UNIT,
        "cold",
        workspace,
        items,
        "statutes/47/32.yaml",
        include_tests=True,
        runner_backend=backend,
        **options,
    )


@pytest.fixture
def prompts(tmp_path) -> dict[str, str]:
    def encoder_prompt(complete: bool) -> str:
        return encoder.get_encoder_prompt(
            "La. R.S. 47:32",
            "statutes/47/32.yaml",
            corpus_citation_path=LOUISIANA_UNIT,
            require_complete_source_unit=complete,
        )

    copies = {
        "encoder": encoder_prompt(False),
        "encoder-complete": encoder_prompt(True),
        "eval": _eval_prompt(tmp_path / "a"),
        "eval-complete": _eval_prompt(
            tmp_path / "b", require_complete_source_unit=True
        ),
        "eval-claude-complete": _eval_prompt(
            tmp_path / "c", "claude-api", require_complete_source_unit=True
        ),
        "eval-hint": _eval_prompt(tmp_path / "d", policyengine_rule_hint="benefit"),
    }
    return {name: _flat(text) for name, text in copies.items()}


def _once(prompts, *sentences):
    for name, prompt in prompts.items():
        for sentence in sentences:
            assert prompt.count(sentence) == 1, (name, sentence)


# Sentences that say the opposite of a rule. Each kind is tried below on sentences
# that stood in this prompt before, so that a kind that finds nothing would fail.

_OPPOSITES = {
    "a parameter is not asserted": (
        r"\b(?:do not|never|must not|rather than)\b[^.;]*\bassert(?:ing)?\b[^.;]*"
        r"\bparameters?\b(?! or documentary scalars|` outputs as the only evidence)",
        r"\bcover parameters through\b",
    ),
    "a parameter case needs every fact": (
        r"\bevery companion (?:test )?case assigns\b",
    ),
    "a parameter never stands beside another output": (
        r"\bcase of its own\b",
        r"\bcompanion cases that assert only parameters: one case for each dated "
        r"version\. For a table\b",
    ),
    "a cell that a table lacks": (r"\bone cell of each table with that index\b",),
    "a column is a table of its own": (r"\beach (?:printed|source) column\b",),
    "a zero that no sentence states": (
        r"\btypically with [^.;]*`(?:if [^`]*)?else: 0`"
        r"(?! when a sentence of the source states or restricts that outcome\b)",
        r"\bif example_condition: example_amount else: 0\b",
    ),
    "a gap in free words": (
        r"`The source states no\b",
        r"\bin neutral words, such as\b",
    ),
    "a fraction with too few digits": (r"\bwith 16 digits\b",),
    "a number of sentences": (
        r"\b(?:one|two|three|\d+)(?: (?:to|or) (?:\w+))? whole sentences\b",
    ),
    "a table leaves only its title": (r"\bwithout sentences, its title\)",),
    "other text goes into the summary": (
        r"\b(?:preserve|keep|leave|say|quote)\b[^.;]*\bin `module\.summary`",
        r"\b(?:text|number) in the summary\b",
        r"`module\.summary` or the rule's proof excerpt",
        r"\bconcise (?:exact audit excerpt|reviewer orientation)\b",
    ),
}


def _opposites(prompt: str) -> set[str]:
    prompt = prompt.replace(_flat(UK_BLOCK), "")
    return {
        kind
        for kind, patterns in _OPPOSITES.items()
        if any(re.search(pattern, prompt, re.IGNORECASE) for pattern in patterns)
    }


# Where the prompt names an output that every case must assert, and in a repair that may
# change only the tests or only what the findings name, parameters go through derived
# outputs, in the words from before.
THROUGH_OUTPUTS = {
    "a parameter is not asserted",
    "a parameter case needs every fact",
}


def test_no_sentence_says_the_opposite_of_a_rule(prompts):
    assert {name: _opposites(prompt) for name, prompt in prompts.items()} == {
        name: THROUGH_OUTPUTS if name == "eval-hint" else set() for name in prompts
    }


@pytest.mark.parametrize(
    ("kind", "sentence"),
    [
        (
            "a parameter is not asserted",
            "Do not assert parameters in a module with derived rules.",
        ),
        (
            "a parameter is not asserted",
            "In modules with executable derived outputs, do not assert raw "
            "`kind: parameter` rules directly in companion test `output:` blocks",
        ),
        (
            "a parameter case needs every fact",
            "for every local factual identifier, every companion test case assigns "
            "the corresponding `#input.<fact>`",
        ),
        (
            "a parameter never stands beside another output",
            "So assert each parameter beside that output, not in a case of its own.",
        ),
        (
            "a cell that a table lacks",
            "one case for each printed row expects one cell of each table with that "
            "index.",
        ),
        (
            "a column is a table of its own",
            "Use one `kind: parameter` table for each printed column",
        ),
        (
            "a zero that no sentence states",
            "Bind it to the branch applicability, typically with `if *_applies: "
            "average else: 0`, so the artifact",
        ),
        (
            "a zero that no sentence states",
            "typically with an explicit `else: 0`, so the file",
        ),
        (
            "a gap in free words",
            "say it in the rule's `description:` as `The source states no ...`",
        ),
        (
            "a gap in free words",
            "in neutral words, such as `minimum age unspecified in the source`",
        ),
        ("a fraction with too few digits", "or its value with 16 digits if none does"),
        (
            "a table leaves only its title",
            "(for a page without sentences, its title)",
        ),
        ("a number of sentences", "as one to three whole sentences copied"),
        (
            "other text goes into the summary",
            "keep that text documentary in `module.summary`",
        ),
        (
            "other text goes into the summary",
            "`module.summary` is only a concise reviewer orientation",
        ),
    ],
)
def test_the_search_finds_a_sentence_of_each_kind(kind, sentence):
    assert _opposites(sentence) == {kind}


RULES = {
    "summary": encoder.SUMMARY_RULE,
    "open point": encoder.OPEN_POINT_RULE,
    "parameter cases": encoder.PARAMETER_CASES_RULE,
    "tables": "Use one indexed `kind: parameter` table for each numeric result in scope,",
    "reasons": "rest on the law's own words, never on a note, a finding, a review or an",
}


def _unit_prompt(root: Path, citation: str, body: str, **options) -> str:
    release = _write_test_corpus_release(
        root, [{"citation_path": citation, "body": body}]
    )
    unit = evals.resolve_corpus_source_unit(citation, release)
    return _flat(_workspace_prompt_for_source_unit(root, unit, **options)[1])


CANDIDATE = functools.partial(
    evals.ValidationRetryCandidate,
    rulespec="format: rulespec/v1\nrules: []\n",
    tests="- name: existing\n  period: 2026-01\n  input: {}\n  output:\n    x: 1\n",
)
LIMIT = (
    "New cases and additional expected outputs are allowed only when required by the "
    "bound test contract. That limit comes before every rule of this prompt that asks "
    "for more cases, table rows or versions."
)


@pytest.mark.parametrize(
    ("citation", "body", "options", "through_outputs"),
    [
        ("us/regulation/7/273/9", "The grant is 40 dollars for 2026.", {}, False),
        ("uk/statute/2020/1/section/1", "The amount payable is 40 pounds.", {}, False),
        ("nz/statute/2018/32/section/5", "The rate payable is 40 dollars.", {}, False),
        ("de/statute/estg/32a", "Der Freibetrag beträgt 259 Euro.", {}, False),
        ("us/statute/26/1401/a/rate", "The rate is 12.4 percent.", {}, False),
        (
            "us/regulation/7/273/9",
            "The grant is 40 dollars for 2026.",
            {
                "validation_retry_candidate": CANDIDATE(),
                "repair_candidate_tests_only": True,
            },
            True,
        ),
        (
            "us/regulation/7/273/9",
            "The grant is 40 dollars for 2026.",
            {"validation_retry_candidate": CANDIDATE(context_role="passing")},
            True,
        ),
        # The next try after a refused draft goes on with the cases of the first one.
        (
            "us/regulation/7/273/9",
            "The grant is 40 dollars for 2026.",
            {"validation_retry_candidate": CANDIDATE()},
            False,
        ),
    ],
    ids=["us", "uk", "nz", "de", "rate", "tests-only", "passing", "refused"],
)
def test_the_prompt_of_a_stored_unit_holds_each_rule_once(
    tmp_path, citation, body, options, through_outputs
):
    prompt = _unit_prompt(tmp_path, citation, body, **options)
    assert {name: prompt.count(_flat(rule)) for name, rule in RULES.items()} == {
        name: 0 if through_outputs and name == "parameter cases" else 1
        for name in RULES
    }
    assert _opposites(prompt) == (THROUGH_OUTPUTS if through_outputs else set())
    # A repair that is bound to a list of allowed changes gets no new demand.
    assert prompt.count(LIMIT) == ("repair_candidate_tests_only" in options)
    assert "beside that output" not in prompt


# 1. One table for each numeric result


def test_each_numeric_result_in_scope_is_one_table(prompts):
    _once(
        prompts,
        "Use one indexed `kind: parameter` table for each numeric result in scope, "
        "with `indexed_by` and versioned `values`, for source-stated numeric "
        "tables/scales keyed by household size, family size, income band, age band, "
        "or another row key. Keep every row key, category, condition and period that "
        "applies to it. A new version replaces the whole table: at each change date, "
        "write every row that still holds, also the unchanged ones.",
    )


@pytest.mark.parametrize(
    ("july", "accepted"), [({"1": "110", "2": "210"}, True), ({"2": "210"}, False)]
)
def test_a_new_version_needs_the_rows_that_still_hold(july, accepted):
    """The row for one person holds from January, the row for two from July."""

    table = _parameter("grant", {"1": "110"}, ["household_size"])
    later = _parameter("grant", july)["versions"][0] | {"effective_from": "2026-07-01"}
    table["versions"] = [table["versions"][0], later]
    issues = _run_case(_size(1), {"us:t#grant": 110}, "2026-08", more=[table])
    assert (issues == []) is accepted


# 2. What the source leaves open


def test_an_open_point_is_described_and_not_settled(prompts):
    _once(
        prompts,
        "Encode every condition that the source states, and leave open what it leaves "
        "open (a bound, a zero outcome, a missing condition or case): never settle it "
        "with a condition, floor or zero of your own.",
        "Say so only with one fixed sentence at the very end of the rule's "
        "`description:`, which is then a quoted or block scalar: `Open in the source: "
        "<kind>.` The kind is `minimum`, `maximum`, `amount`, `rate`, `date`, "
        "`rounding`, `condition` or `remaining cases`. Checks read other words, or "
        "another place, as the rule's own meaning.",
    )


def _reads_as_negative(name: str, description: str | None = None) -> bool:
    rule = {"name": name} | ({"description": description} if description else {})
    return sc._rule_has_negative_output_semantics(rule, fallback_name=name)


_BAR = "The daily formula must not be used, except if the person asks for it."


def _lifts_the_bar(description: str | None = None) -> bool:
    """Whether the case in which the exception holds counts for the allowed use."""

    token = sc._CONDITION_CUE_CITATION_PATH.set("nz/statute/synthetic")
    try:
        requirement = sc._nz_lifted_bar(_BAR)
    finally:
        sc._CONDITION_CUE_CITATION_PATH.reset(token)
    assert isinstance(requirement, sc._LiftedBar)
    name = "daily_formula_may_be_used"
    rule = {"name": name} | ({"description": description} if description else {})
    witness = sc._ExceptionWitness(
        rule_name=name,
        selector_name="person_asks_for_it",
        active_value=True,
        blocks=False,
        boolean_effect=True,
        zeroes=False,
        numeric_transition=None,
    )
    return sc._exception_witness_satisfies_requirement(witness, requirement, rule=rule)


KINDS = re.findall(
    r"`([a-z ]+)`", encoder.OPEN_POINT_RULE.partition("The kind is")[2].split(".")[0]
)


@pytest.mark.parametrize("kind", KINDS)
def test_the_fixed_sentence_at_the_end_changes_neither_reader(kind):
    gap = f"Open in the source: {kind}."
    for name in ("household_ineligible", "fee_payable", "residence_test"):
        for own in (
            "",
            "The household is excluded.",
            "The household is eligible.",
            "When a claimant is abroad, the household is excluded.",
            "The household is excluded when a claimant is abroad.",
        ):
            plain = _reads_as_negative(name, own)
            assert _reads_as_negative(name, f"{own} {gap}".strip()) is plain
    assert _lifts_the_bar()
    assert _lifts_the_bar(gap)


@pytest.mark.parametrize("kind", KINDS)
def test_the_fixed_sentence_in_front_turns_a_description(kind):
    own = "When a claimant is abroad, the household is excluded."
    assert _reads_as_negative("residence_test", own)
    assert not _reads_as_negative(
        "residence_test", f"Open in the source: {kind}. {own}"
    )


def test_the_fixed_sentence_needs_a_quoted_or_block_scalar():
    text = "The fee is due. Open in the source: rate."
    for scalar in (f'"{text}"', f"|-\n  {text}"):
        assert yaml.safe_load(f"description: {scalar}\n") == {"description": text}
    with pytest.raises(yaml.YAMLError):
        yaml.safe_load(f"description: {text}\n")


def test_the_kinds_are_read_from_the_rule():
    assert len(KINDS) == 8 and {"minimum", "remaining cases"} <= set(KINDS)


@pytest.mark.parametrize(
    "gap",
    [
        "The source states no minimum age.",
        "Upper limit unspecified in the source.",
        "Treatment of requests without signatures unspecified in the source.",
    ],
)
def test_free_words_turn_the_reader_of_a_lifted_bar(gap):
    assert not _lifts_the_bar(gap)


def test_free_words_turn_the_reader_of_the_output():
    gap = "The source states no circumstances in which a household is ineligible."
    assert not _reads_as_negative("fee_payable")
    assert _reads_as_negative("fee_payable", gap)


# 3. Every printed amount by its own name


def test_every_parameter_is_asserted_by_its_own_name(prompts):
    _once(
        {name: prompt for name, prompt in prompts.items() if name != "eval-hint"},
        "Assert every local `kind: parameter` rule by its own name, in companion "
        "cases that assert only parameters: one case for each dated version, and for "
        "a table one case for each row of that version, with the table's index "
        "assigned as `#input.<index>`. The exceptions:",
        "A case asserts several tables only if each of them has its row. Never expect "
        "a cell that the source does not print.",
        "Never assert a table with two indexes, or one whose index is itself a rule. "
        "Assert a derived rule that uses it instead, and nothing if none does (rates by "
        "size and region that no rule reads).",
        "For a fraction without a finite decimal (`1 / 3`), assert a derived rule "
        "that uses it, or its value with 17 significant digits if none does.",
        "In a module without a derived rule, never add one only for a test.",
        "every companion case that asserts a derived rule assigns the corresponding "
        "`#input.<fact>` explicitly, including false facts.",
        "The parameters are asserted as the rule on parameter cases says.",
    )


def _parameter(name, values, indexed_by=()):
    return {
        "name": name,
        "id": f"us:t#{name}",
        "indexed_by": list(indexed_by),
        "versions": [
            {
                "effective_from": "2026-01-01",
                "effective_to": None,
                "values": {
                    key: {"kind": "decimal", "value": value}
                    for key, value in values.items()
                },
            }
        ],
    }


def _run_case(inputs, output, period="2026-01", hint=None, more=()):
    """One case on the runner that `encode` uses. The engine's answer is simulated."""

    pipeline = vp.ValidatorPipeline.__new__(vp.ValidatorPipeline)
    pipeline.policyengine_rule_hint = hint
    pipeline.policy_repo_path = Path("/nonexistent")
    pipeline.require_complete_source_unit = False
    pipeline._axiom_rules_binary = lambda: Path("/nonexistent")
    pipeline._rulespec_companion_input_entities = lambda *_args: {}
    benefit = {"kind": "scalar", "value": {"kind": "decimal", "value": "40"}}
    pipeline._run_rulespec_derived_test_case = lambda **_options: (
        {"us:t#benefit": benefit},
        [],
    )
    program = {
        "parameters": [
            _parameter("rate", {"0": "0.12"}),
            _parameter("standard", {"1": "298", "2": "546"}, ["household_size"]),
            _parameter("supplement", {"1": "31"}, ["household_size"]),
            _parameter("two_indexes", {"1": "5"}, ["household_size", "region"]),
            _parameter("by_band", {"1": "7"}, ["band"]),
            *more,
        ],
        "derived": [
            {"name": name, "id": f"us:t#{name}", "entity": "Household"}
            for name in ("benefit", "band")
        ],
        "relations": [],
    }
    return pipeline._run_rulespec_test_cases(
        rules_file=Path("t.yaml"),
        compiled_path=Path("t.json"),
        compiled_payload={"program": program},
        cases=[{"name": "c", "period": period, "input": inputs, "output": output}],
    )


def _size(number: int) -> dict[str, int]:
    return {"us:t#input.household_size": number}


@pytest.mark.parametrize(
    ("inputs", "output"),
    [
        ({}, {"us:t#rate": 0.12}),
        (_size(1), {"us:t#standard": 298, "us:t#supplement": 31}),
        # The shorter table has no row 2, so this case leaves it out.
        (_size(2), {"us:t#standard": 546}),
    ],
)
def test_the_runner_takes_the_cases_that_the_rule_asks_for(inputs, output):
    assert _run_case(inputs, output) == []


@pytest.mark.parametrize(
    ("inputs", "output", "options", "message"),
    [
        ({}, {"us:t#standard": 546}, {}, "needs input `household_size`"),
        (_size(2), {"us:t#supplement": 31}, {}, "has no scalar value"),
        (_size(1), {"us:t#two_indexes": 5}, {}, "unsupported multi-index"),
        ({"us:t#band": 1}, {"us:t#by_band": 7}, {}, "assigns computed RuleSpec"),
        ({}, {"us:t#rate": 0.12}, {"hint": "benefit"}, "must assert benefit."),
    ],
)
def test_the_runner_refuses_what_the_rule_leaves_out(inputs, output, options, message):
    assert message in " ".join(_run_case(inputs, output, **options))


def _asserts(numerator: int, denominator: int, digits: int) -> bool:
    """Whether the runner takes a fraction written with so many significant digits."""

    share = _parameter("share", {"0": str(Decimal(numerator) / denominator)})
    written = yaml.safe_load(f"{numerator / denominator:.{digits}g}")
    return _run_case({}, {"us:t#share": written}, more=[share]) == []


@pytest.mark.parametrize("denominator", [3, 6, 7, 9, 11, 12, 13, 30, 52, 365])
def test_the_runner_takes_a_repeating_fraction_with_17_significant_digits(denominator):
    for numerator in (1, 2, denominator - 1):
        assert _asserts(numerator, denominator, 17), numerator


def test_16_significant_digits_are_too_few():
    assert not _asserts(1, 6, 16)
    assert not _asserts(1, 7, 16)


def test_only_a_fraction_without_a_finite_decimal_is_special():
    # A repair in `encode --apply` drops the assertion of such a fraction.
    drops = cli._parameter_output_assertion_uses_nonterminating_fraction
    assert drops({"versions": [{"formula": "1 / 3"}]})
    assert not drops({"versions": [{"formula": "5 / 8"}]})


def test_a_prompt_with_a_set_output_asks_for_no_case_of_parameters(prompts):
    """The runner refuses such a case there, and a bound contract doesn't allow it."""

    assert _run_case({}, {"us:t#rate": 0.12}, hint="benefit") != []
    rule, check = map(_flat, evals._PARAMETERS_THROUGH_OUTPUTS)
    for name, prompt in prompts.items():
        assert prompt.count(rule) == prompt.count(check) == (name == "eval-hint"), name
        assert "beside that output" not in prompt, name
    hinted = prompts["eval-hint"]
    assert _flat(encoder.PARAMETER_CASES_RULE) not in hinted
    assert "in companion cases that assert only parameters" not in hinted
    assert "as the rule on parameter cases says" not in hinted


def test_a_rate_only_unit_asks_for_no_derived_rule():
    guidance = _flat(evals.render_rate_only_source_boundary_guidance())
    assert "must expose only source-stated rate or percentage parameters" in guidance
    assert "may assert the canonical parameter output directly" in guidance
    assert _opposites(guidance) == set()


# 4. The summary


def test_the_summary_holds_the_rule_and_what_ends_it(prompts):
    _once(
        prompts,
        "Write `module.summary: |-` as a few whole sentences and lines copied from the "
        "source: the main rule, every exclusion or condition that ends it, the header "
        "and first rows of each table that you encode, and the line of each fraction "
        "that a parameter keeps as its formula (`5 / 8`). Never cut a sentence off. Some "
        "checks read this text as the source.",
    )
    for name, prompt in prompts.items():
        shapes = prompt.count("summary: |- <the source's main rule and what ends it, ")
        assert shapes == (1 if name.startswith("eval") else 2), name


def test_no_added_section_sends_other_text_into_the_summary():
    missing = evals._format_missing_cited_source_guidance(
        "26 USC 32",
        "Except as provided in section 7703, the credit is 100 dollars.",
        [],
    )
    assert "module.deferred_outputs[]" in missing
    assert "module.summary" not in missing
    source = Path(page_context.__file__).read_text(encoding="utf-8")
    assert "Say in `module.summary`" not in source


def _fraction_findings(summary: str) -> list:
    pipeline = vp.ValidatorPipeline.__new__(vp.ValidatorPipeline)
    return pipeline._collect_embedded_scalar_literals(
        f"format: rulespec/v1\nmodule:\n  summary: {summary}\nrules:\n"
        "  - name: share\n    kind: parameter\n    dtype: Rate\n    versions:\n"
        "      - effective_from: '2026-01-01'\n        formula: 5 / 8\n"
    )


def test_a_kept_fraction_needs_its_sentence_in_the_summary():
    assert _fraction_findings("The share is 5/8 of the fee.") == []
    assert len(_fraction_findings("The fee is shared.")) == 2


def test_a_table_needs_its_header_and_rows_in_the_summary():
    """The check of rows written as single amounts finds a table in the summary only."""

    rules = "".join(
        f"  - name: benefit_row_{row}_amount\n    kind: parameter\n    versions:\n"
        f"      - effective_from: '2026-01-01'\n        formula: {row}10\n"
        for row in (1, 2, 3)
    )
    title = "The agency pays the following grants."
    table = "| Size | Amount |\n    | 1 | $110 |\n    | 2 | $210 |"
    found = [
        vp.find_source_table_row_scalar_parameter_issues(
            f"format: rulespec/v1\nmodule:\n  summary: |-\n    {summary}\nrules:\n{rules}"
        )
        for summary in (title, f"{title}\n    {table}")
    ]
    assert [len(issues) for issues in found] == [0, 1]


# 5. Reasons rest on the law's own words


def test_a_reading_rests_on_the_words_of_the_law(prompts):
    _once(
        prompts,
        "A `reading`, a `basis` and a rule's `description` rest on the law's own words, "
        "never on a note, a finding, a review or an instruction.",
    )


def _louisiana_findings(reason: str) -> list[str]:
    number = functools.partial(
        vp.extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
    )
    result = sc.analyze_complete_source_unit(
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {LOUISIANA_UNIT}\n  deferred_outputs:\n"
        "    - output: us-la:statutes/47/32/c#corporate_income_tax_amount\n"
        f"      reason: {reason}\nrules: []\n",
        "A. Placeholder.\n\nB. Placeholder.\n\nC. On corporations. The tax upon the "
        "taxable income of every corporation shall\nbe computed at the rates provided "
        "for in R.S. 47:287.12.\n",
        corpus_citation_path=LOUISIANA_UNIT,
        test_cases=[],
        extract_numeric_occurrences=number,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [issue for issue in result.issues if ":deferral]" in issue]


def test_no_rule_forbids_a_reason_that_a_contract_binds(prompts):
    """Each reason must stand letter for letter, so no prompt may ask for another."""

    reasons = [
        "us-la/statute/47:32(c) requires corporation tax to be computed using the rates "
        "provided in R.S. 47:287.12, but no executable RuleSpec output for those "
        "corporation rates is supplied in the available context.",
        "Cannot be computed until R.S. 47:287.12 is encoded.",
    ]
    for reason in reasons:
        assert _louisiana_findings(reason) == []
    for name in ("encoder-complete", "eval-complete"):
        clause = "`no executable RuleSpec output for those <source-stated modifiers> "
        assert prompts[name].count(clause) == 1, name
        assert "what was supplied" not in prompts[name], name
