"""Six instructions of the encoder, in every copy of its prompt.

Two kinds of test. The wording tests say that a rule stands once in every prompt and
that no sentence of a known kind says the opposite; they can't prove that no other
sentence does. The behaviour tests call the check or the test runner that a rule
names, with what the rule asks for and with what it rules out.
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

LOUISIANA_UNIT = "us-la/statute/47:32"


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
        r"\bparameters?\b(?! or documentary scalars)",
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
    "an end without a last day": (
        r"\bprints the year, period or last day\b",
        r"\bends when an amount that it uses ends\b",
    ),
    "a printed end is left out": (r"\bhas no `effective_to`",),
    "one version in spite of a gap": (r"\bThe only exception: when a law replaces\b",),
    "a zero that no sentence states": (
        r"\btypically with [^.;]*`(?:if [^`]*)?else: 0`"
        r"(?! when a sentence of the source states or restricts that outcome\b)",
        r"\bif example_condition: example_amount else: 0\b",
    ),
    "a branch amount never stays without a condition": (
        r"\blimbs\b[^.]*\bdo not leave\b[^.]*\bunconditional(?:ly)?\b"
        r"(?![^.]*\bstates or restricts\b)",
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
    return {
        kind
        for kind, patterns in _OPPOSITES.items()
        if any(re.search(pattern, prompt, re.IGNORECASE) for pattern in patterns)
    }


def test_no_sentence_says_the_opposite_of_a_rule(prompts):
    assert {name: _opposites(prompt) for name, prompt in prompts.items()} == {
        name: set() for name in prompts
    }
    uk = _flat(render_uk_legislation_guidance())
    assert uk.count("when a sentence of the source states or restricts") == 2
    assert uk.count("and a separate `*_applies` rule carries the branch test.") == 2
    assert _opposites(uk) == set()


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
            "an end without a last day",
            "when the source prints the year, period or last day for which an amount "
            "holds, end that version",
        ),
        (
            "an end without a last day",
            "A local derived rule ends when an amount that it uses ends",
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
        (
            "a printed end is left out",
            "The exception: a module of income limits has no `effective_to`, even for "
            "a row that prints its last day",
        ),
        (
            "one version in spite of a gap",
            "The only exception: when a law replaces the whole computation",
        ),
        (
            "a branch amount never stays without a condition",
            "In those `such other payments` residual limbs, do not leave the branch "
            "money output unconditionally equal to the input average.",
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


# 1. The last day


def test_an_end_needs_a_bounded_time_with_a_last_day(prompts):
    _once(
        prompts,
        "write `effective_to: 'YYYY-MM-DD'` when the source expressly bounds the time "
        "for which a rule or amount applies, with a last calendar day (",
        "the tax year that a tax form prints), and only then.",
        "That day is inclusive and never before `effective_from`.",
        "The year in which something begins, a payment period and the year of an "
        "edition are no end; never infer one from a later edition.",
    )


def _dated(rate: str, fee: str) -> str:
    def versions(spans: str, formula: str) -> str:
        lines = ""
        for span in spans.split():
            start, _, end = span.partition("..")
            lines += f"      - effective_from: '{start}'\n"
            lines += f"        effective_to: '{end}'\n" if end else ""
            lines += f"        formula: {formula}\n"
        return lines

    return (
        "format: rulespec/v1\nrules:\n  - name: rate\n    kind: parameter\n"
        f"    versions:\n{versions(rate, '5')}"
        "  - name: fee\n    kind: derived\n"
        f"    versions:\n{versions(fee, 'rate')}"
    )


@pytest.mark.parametrize(
    ("rate", "fee", "accepted"),
    [
        ("2025-01-01..2025-12-31", "2025-01-01..2025-12-31", True),
        ("2025-01-01..2025-12-31", "2025-01-01", False),
        # The next version follows at once: the derived rule runs on.
        ("2025-01-01..2025-12-31 2026-01-01", "2025-01-01", True),
        # A gap of one year between the two versions.
        ("2025-01-01..2025-12-31 2027-01-01", "2025-01-01", False),
        (
            "2025-01-01..2025-12-31 2027-01-01",
            "2025-01-01..2025-12-31 2027-01-01",
            True,
        ),
    ],
)
def test_a_derived_rule_has_one_version_for_each_stretch(prompts, rate, fee, accepted):
    _once(
        prompts,
        "A derived rule has one version for each uninterrupted stretch in which every "
        "local amount that it uses has a version: it runs on where the next version of "
        "an amount follows at once, ends where they stop, and starts again after a gap.",
        "The other: when the local amounts that it uses leave a gap, give it one version "
        "for each uninterrupted stretch, with the same formula and a companion case for "
        "each.",
        "A case starts inside a version of every rule that it asserts.",
    )
    issues = vp.find_local_dependency_temporal_coverage_issues(_dated(rate, fee))
    assert (issues == []) is accepted


# 2. One table for each numeric result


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
    table["versions"] = [
        table["versions"][0] | {"effective_to": "2026-06-30"},
        later,
    ]
    issues = _run_case(_size(1), {"us:t#grant": 110}, "2026-08", more=[table])
    assert (issues == []) is accepted


# 3. What the source leaves open


def test_an_open_point_is_described_and_not_settled(prompts):
    _once(
        prompts,
        "Encode every condition that the source states, and leave open what it leaves "
        "open (a bound, a zero outcome, a missing condition or case): never settle it "
        "with a condition, floor or zero of your own.",
        "Add one fixed sentence for it to the rule's `description:`, and nothing else "
        "about it: `Open in the source: <kind>.` The kind is `minimum`, `maximum`, "
        "`amount`, `rate`, `date`, `rounding`, `condition` or `remaining cases`. "
        "Checks read other words there as the rule's own meaning.",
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
def test_the_fixed_sentence_changes_neither_reader_of_a_description(kind):
    gap = f"Open in the source: {kind}."
    own = "The household is excluded."
    for name, negative in (("household_ineligible", True), ("fee_payable", False)):
        assert _reads_as_negative(name) is negative
        assert _reads_as_negative(name, gap) is negative
        assert _reads_as_negative(name, f"{own} {gap}") is True
    assert _lifts_the_bar()
    assert _lifts_the_bar(gap)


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


# 4. Every printed amount by its own name


def test_every_parameter_is_asserted_by_its_own_name(prompts):
    _once(
        prompts,
        "Assert every local `kind: parameter` rule by its own name, in companion "
        "cases that assert only parameters: one case for each dated version, and for "
        "a table one case for each row of that version, with the table's index "
        "assigned as `#input.<index>`. The exceptions:",
        "A case asserts several tables only if each of them has its row. Never expect "
        "a cell that the source does not print.",
        "When this prompt names an output that every case must assert, assert the "
        "parameters beside that output.",
        "Never assert a table with two indexes, or one whose index is itself a rule. "
        "Assert a derived rule that uses it instead.",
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
                "effective_to": "2026-12-31",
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
    ("inputs", "output", "hint"),
    [
        ({}, {"us:t#rate": 0.12}, None),
        (_size(1), {"us:t#standard": 298, "us:t#supplement": 31}, None),
        # The shorter table has no row 2, so this case leaves it out.
        (_size(2), {"us:t#standard": 546}, None),
        (
            _size(2),
            {"us:t#benefit": 40, "us:t#rate": 0.12, "us:t#standard": 546},
            "benefit",
        ),
    ],
)
def test_the_runner_takes_the_cases_that_the_rule_asks_for(inputs, output, hint):
    assert _run_case(inputs, output, hint=hint) == []


@pytest.mark.parametrize(
    ("inputs", "output", "options", "message"),
    [
        ({}, {"us:t#standard": 546}, {}, "needs input `household_size`"),
        (_size(2), {"us:t#supplement": 31}, {}, "has no scalar value"),
        (_size(1), {"us:t#two_indexes": 5}, {}, "unsupported multi-index"),
        ({"us:t#band": 1}, {"us:t#by_band": 7}, {}, "assigns computed RuleSpec"),
        ({}, {"us:t#rate": 0.12}, {"period": "2027-01"}, "it ended on 2026-12-31"),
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


def test_the_hinted_prompt_says_the_same(prompts):
    sentence = "Assert the parameters beside that output."
    assert prompts["eval-hint"].count(sentence) == 1
    assert sentence not in prompts["eval"]


def test_a_rate_only_unit_asks_for_no_derived_rule():
    guidance = _flat(evals.render_rate_only_source_boundary_guidance())
    assert "must expose only source-stated rate or percentage parameters" in guidance
    assert "companion tests" not in guidance
    assert _opposites(guidance) == set()


# 5. The summary


def test_the_summary_holds_the_rule_and_what_ends_it(prompts):
    _once(
        prompts,
        "Write `module.summary: |-` as a few whole sentences copied from the source: "
        "the main rule, every exclusion or condition that ends it, and the sentence of "
        "each fraction that a parameter keeps as its formula (`5 / 8`). For a page "
        "without sentences, copy its title and each table's header and first rows as "
        "printed. Never cut a sentence off. Some checks read this text as the source.",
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
    title = "Benefits"
    table = "| Size | Amount |\n    | 1 | $110 |\n    | 2 | $210 |"
    found = [
        vp.find_source_table_row_scalar_parameter_issues(
            f"format: rulespec/v1\nmodule:\n  summary: |-\n    {summary}\nrules:\n{rules}"
        )
        for summary in (title, f"{title}\n    {table}")
    ]
    assert [len(issues) for issues in found] == [0, 1]


# 6. Reasons rest on the law's own words


def test_a_reason_rests_on_the_words_of_the_law(prompts):
    _once(
        prompts,
        "A `reading`, a `basis`, a rule's `description` and the `reason` of a "
        "deferred output rest on the law's own words. Never give a note, a finding, "
        "a review, an instruction, the context or what was supplied as the reason.",
    )
    for name, prompt in prompts.items():
        assert "supplied in the available context" not in prompt, name
        assert "missing-export clause" not in prompt, name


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


def test_the_reason_form_for_a_louisiana_rate_passes_the_check(prompts):
    texts = {name: prompts[name] for name in ("encoder-complete", "eval-complete")}
    texts["retry"] = _flat(
        sc._imprecise_deferral_retry_shape(
            corpus_citation_path=LOUISIANA_UNIT, path=("c",)
        )
    )
    for name, text in texts.items():
        # One form, given once.
        (form,) = re.findall(r"`(Cannot be computed until <[^>]+> is encoded\.)`", text)
        cited = re.sub(r"<[^>]+>", "R.S. 47:287.12", form)
        other = re.sub(r"<[^>]+>", "R.S. 47:999", form)
        assert _louisiana_findings(cited) == [], name
        assert len(_louisiana_findings(other)) == 1, name


def test_the_retry_message_no_longer_blames_the_context():
    shape = sc._imprecise_deferral_retry_shape(
        corpus_citation_path=LOUISIANA_UNIT, path=("c",)
    )
    assert "Louisiana delegated rates" in shape
    assert "context" not in shape
