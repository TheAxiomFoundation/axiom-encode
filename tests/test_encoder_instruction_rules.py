"""Six instructions of the encoder, in every copy of its prompt.

For each one: the rule stands once in every prompt, the opposite stands in none, and
where a check or the test runner has a limit, the rule names what they really do.
"""

import functools
import re
from pathlib import Path

import pytest

from axiom_encode import cli
from axiom_encode.harness import evals
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import surrounding_context as page_context
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.prompts import encoder
from tests.test_claude_api_context import _prompt_workspace

LOUISIANA_UNIT = "us-la/statute/47:32"


def _flat(text: str) -> str:
    return " ".join(text.split())


def _eval_prompt(root: Path, backend: str = "openai", **options) -> str:
    workspace, items = _prompt_workspace(root, ["context\n"])
    return evals._build_eval_prompt(
        options.pop("citation", LOUISIANA_UNIT),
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
    }
    return {name: _flat(text) for name, text in copies.items()}


def _once(prompts, sentence):
    for name, prompt in prompts.items():
        assert prompt.count(sentence) == 1, name


def _never(prompts, *old):
    for name, prompt in prompts.items():
        for words in old:
            assert words not in prompt, (name, words)


# 1. The last day


def test_an_amount_ends_with_its_printed_period_and_has_no_guessed_end(prompts):
    _once(
        prompts,
        "when the source prints the year, period or last day for which an amount "
        "holds, end that version with `effective_to: 'YYYY-MM-DD'`, the last day of "
        "that period (calendar year 2026 ends on 2026-12-31).",
    )
    _once(prompts, "It is inclusive and never before `effective_from`.")
    _once(
        prompts,
        "When the source prints none of these, write no `effective_to`; never infer "
        "one from a later edition.",
    )


def _dated_module(derived_end: str) -> str:
    return f"""\
format: rulespec/v1
rules:
  - name: rate
    kind: parameter
    versions:
      - effective_from: '2026-01-01'
        effective_to: '2026-12-31'
        formula: 5
  - name: fee
    kind: derived
    versions:
      - effective_from: '2026-01-01'
{derived_end}        formula: rate
"""


def test_the_derived_rule_ends_with_its_amount_because_the_check_asks_for_it(prompts):
    _once(prompts, "A local derived rule ends when an amount that it uses ends")
    find = vp.find_local_dependency_temporal_coverage_issues
    assert find(_dated_module("        effective_to: '2026-12-31'\n")) == []
    assert len(find(_dated_module(""))) == 1


# 2. One table for each printed column


def test_each_printed_column_is_one_table(prompts):
    _once(
        prompts,
        "Use one `kind: parameter` table for each printed column, with `indexed_by` "
        "and versioned `values`, for source-stated numeric tables/scales",
    )


# 3. What the source leaves open


def test_an_open_point_is_described_and_not_settled(prompts):
    _once(
        prompts,
        "Leave open what the source leaves open (a bound, a zero outcome, a missing "
        "condition or case): say it in the rule's `description:` as `The source "
        "states no ...`, and never settle it with a condition, floor or zero of "
        "your own.",
    )
    # The minimal shape showed a zero that no sentence states.
    _never(prompts, "if example_condition: example_amount else: 0")


@pytest.mark.parametrize("name", ["household_ineligible", "household_eligible"])
def test_the_described_gap_does_not_turn_the_meaning_of_a_rule(name):
    # A check reads from the description whether an output is a negative one.
    plain = sc._rule_has_negative_output_semantics({"name": name}, fallback_name=name)
    described = sc._rule_has_negative_output_semantics(
        {"name": name, "description": "The source states no minimum age."},
        fallback_name=name,
    )
    assert described is plain


# 4. Every printed amount by its own name


def test_every_parameter_is_asserted_by_its_own_name(prompts):
    _once(
        prompts,
        "Assert every `kind: parameter` rule by its own name, in companion cases "
        "that assert only parameters: one case for each dated version.",
    )
    _once(prompts, "Every `kind: parameter` rule is asserted by its own name;")
    _never(
        prompts,
        "do not assert raw `kind: parameter`",
        "cover parameters through derived outputs",
        "assert raw helper `parameter` outputs",
        "assert derived outputs that consume",
        "1-4 cases unless a source-driven coverage rule below",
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


def _run_case(inputs, output, period="2026-01", hint=None):
    """One case that asserts only parameters, on the runner that `encode` uses."""

    pipeline = vp.ValidatorPipeline.__new__(vp.ValidatorPipeline)
    pipeline.policyengine_rule_hint = hint
    pipeline.policy_repo_path = Path("/nonexistent")
    program = {
        "parameters": [
            _parameter("rate", {"0": "0.12"}),
            _parameter("standard", {"1": "298", "2": "546"}, ["household_size"]),
            _parameter("two_indexes", {"1": "5"}, ["household_size", "region"]),
        ],
        "derived": [{"name": "benefit", "id": "us:t#benefit", "entity": "Household"}],
        "relations": [],
    }
    return pipeline._run_rulespec_test_cases(
        rules_file=Path("t.yaml"),
        compiled_path=Path("t.json"),
        compiled_payload={"program": program},
        cases=[{"name": "c", "period": period, "input": inputs, "output": output}],
    )


def test_the_runner_reads_a_scalar_and_a_table_cell_by_name():
    size = {"us:t#input.household_size": 2}
    assert _run_case(size, {"us:t#rate": 0.12, "us:t#standard": 546}) == []


@pytest.mark.parametrize(
    ("inputs", "output", "period", "message"),
    [
        ({}, {"us:t#standard": 546}, "2026-01", "needs input `household_size`"),
        ({}, {"us:t#two_indexes": 5}, "2026-01", "unsupported multi-index"),
        ({}, {"us:t#rate": 0.12}, "2027-01", "it ended on 2026-12-31"),
    ],
)
def test_the_runner_has_the_limits_that_the_rules_name(inputs, output, period, message):
    assert message in _run_case(inputs, output, period)[0]


def test_the_rule_names_the_limits(prompts):
    _once(
        prompts,
        "For a table, one case for each printed row assigns its index as "
        "`#input.<index>` and expects one cell of each table with that index. Where "
        "the index is a derived or imported rule, a table has two indexes, or a "
        "fraction has no finite decimal (`1 / 3`), assert the derived rule that uses "
        "the value instead.",
    )
    # `encode` drops the assertion of such a fraction, so nothing would test it.
    drops = cli._parameter_output_assertion_uses_nonterminating_fraction
    assert drops({"versions": [{"formula": "1 / 3"}]})
    assert not drops({"versions": [{"formula": "1 / 4"}]})


def test_with_an_oracle_hint_the_parameters_stand_beside_the_hinted_output(tmp_path):
    sentence = "So assert each parameter beside that output, not in a case of its own."
    hinted = _eval_prompt(tmp_path / "hint", policyengine_rule_hint="benefit")
    assert _flat(hinted).count(sentence) == 1
    assert sentence not in _flat(_eval_prompt(tmp_path / "none"))
    # The runner refuses a case without the hinted output.
    assert _run_case({}, {"us:t#rate": 0.12}, hint="benefit") == [
        "Test case #1 output must assert benefit."
    ]


def test_a_rate_only_unit_gets_the_same_rule(tmp_path):
    prompt = evals.render_rate_only_source_boundary_guidance()
    assert "may assert" not in prompt


# 5. The summary


def test_the_summary_is_whole_sentences_of_the_source(prompts):
    _once(
        prompts,
        "Write `module.summary: |-` as one to three whole sentences copied from the "
        "source, the ones that state its main rule (for a page without sentences, "
        "its title). Never cut a sentence off.",
    )
    _never(
        prompts,
        "audit excerpt",
        "`module.summary` or the rule's proof excerpt",
        "preserve it in `module.summary`",
        "documentary in `module.summary`",
        "parent condition in `module.summary`",
        "text in the summary or proof excerpt",
        "<source text>",
    )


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


# 6. Reasons rest on the law's own words


def test_a_reason_rests_on_the_words_of_the_law(prompts):
    _once(
        prompts,
        "A `reading`, a `basis`, a rule's `description` and the `reason` of a "
        "deferred output rest on the law's own words. Never give a note, a finding, "
        "a review, an instruction, the context or what was supplied as the reason.",
    )
    _never(prompts, "supplied in the available context", "missing-export clause")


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


def _reason_forms(prompts) -> dict[str, str]:
    texts = {name: prompts[name] for name in ("encoder-complete", "eval-complete")}
    texts["retry"] = _flat(
        sc._imprecise_deferral_retry_shape(
            corpus_citation_path=LOUISIANA_UNIT, path=("c",)
        )
    )
    forms = {}
    for name, text in texts.items():
        (forms[name],) = set(
            re.findall(r"`(Cannot be computed until <[^>]+> is encoded\.)`", text)
        )
    return forms


def test_the_reason_form_for_a_louisiana_rate_passes_the_check(prompts):
    for name, form in _reason_forms(prompts).items():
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
