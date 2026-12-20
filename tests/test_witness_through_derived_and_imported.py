"""Pin companion-test evidence through a derived limit and an imported Judgment.

Two positive structural rules of the companion-test gate:

* ``tests/boundary-unexercised``: a percent-of-base boundary is witnessed when
  the compared limit is a local derived rule whose body is exactly
  ``rate * base`` (one level), as it is for the inline form.
* ``tests/formula-branch-unwitnessed``: a dated rate is witnessed through a
  formula that reads an imported Judgment when that Judgment resolves from its
  identity-bound provider and the case's own inputs and relation rows, and the
  resolved formula gives the asserted value.

The sources and modules below are synthetic and test-made. They are not
policy text and not encoder outputs.
"""

from __future__ import annotations

import ast
import functools
import hashlib

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.imported_export_evidence import ResolvedImportedExport
from axiom_encode.harness.imported_judgment_resolution import (
    imported_judgment_providers,
    resolve_imported_judgment,
)
from axiom_encode.harness.validator_pipeline import (
    _numeric_profile_for_citation_path,
    extract_named_scalar_occurrences,
    extract_typed_numeric_inventory_occurrences_from_text,
    extract_typed_numeric_occurrences_from_text,
    numeric_value_is_grounded,
)

BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
BRANCH = "complete-source-unit:tests/formula-branch-unwitnessed"


def _checks(content, cases, *, source, citation, bindings=()):
    profile = _numeric_profile_for_citation_path(citation)
    symbols = tuple((binding.export_name, binding.content) for binding in bindings)
    numeric_bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=extract_named_scalar_occurrences,
        imported_symbol_contents=symbols,
    )
    analysis = sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=citation,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            extract_typed_numeric_inventory_occurrences_from_text, profile=profile
        ),
        extract_numeric_grounding_occurrences=functools.partial(
            extract_typed_numeric_occurrences_from_text, profile=profile
        ),
        extract_named_scalars=extract_named_scalar_occurrences,
        numeric_value_is_grounded=numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in numeric_bindings),
        artifact_numeric_bindings=numeric_bindings,
        imported_symbol_contents=symbols,
        imported_export_bindings=tuple(bindings),
    )
    return {issue.check for issue in analysis.issues}


# --------------------------------------------------------------------------
# (b) boundary-unexercised through a derived ``rate * base`` limit

LIMIT_CITATION = "us-az/manual/des/faa5/synthetic-income-limit/block-1"
LIMIT_PREFIX = "us-az:policies/des/faa5/synthetic-income-limit/block-1"
LIMIT_SENTENCE = (
    "When the household's gross income exceeds 150% of the poverty guideline, "
    "the household is not eligible."
)
LIMIT_SOURCE = f"Income limit.\n\n{LIMIT_SENTENCE}\n"
DERIVED_BODY = "poverty_guideline * income_limit_rate"
DERIVED_TEST = "gross_income > income_limit"
INLINE_TEST = "gross_income > income_limit_rate * poverty_guideline"


def _limit_atom(kind: str) -> str:
    return f"""          - path: versions[0].formula
            kind: {kind}
            source:
              corpus_citation_path: {LIMIT_CITATION}
              excerpt: "{LIMIT_SENTENCE}"
"""


def _limit_derived(name: str, dtype: str, formula: str, unit: bool) -> str:
    return f"""  - name: {name}
    kind: derived
    entity: Household
    dtype: {dtype}
{"    unit: USD" + chr(10) if unit else ""}    period: Month
    source: synthetic
    metadata:
      proof:
        atoms:
{_limit_atom("formula" if unit else "condition")}    versions:
      - effective_from: '0001-01-01'
        formula: |-
          {formula}
"""


def _limit_module(
    test_formula: str = DERIVED_TEST, limit_body: str | None = DERIVED_BODY
) -> str:
    return (
        f"""format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: {LIMIT_CITATION}
  summary: synthetic
inputs:
  - name: gross_income
    entity: Household
    dtype: Money
    unit: USD
    period: Month
  - name: poverty_guideline
    entity: Household
    dtype: Money
    unit: USD
    period: Month
  - name: household_flag
    entity: Household
    dtype: Boolean
    period: Month
rules:
  - name: income_limit_rate
    kind: parameter
    dtype: Rate
    source: synthetic
    metadata:
      proof:
        atoms:
{_limit_atom("parameter")}    versions:
      - effective_from: '0001-01-01'
        formula: '1.50'
"""
        + (
            _limit_derived("income_limit", "Money", limit_body, True)
            if limit_body is not None
            else ""
        )
        + _limit_derived("income_bars_eligibility", "Judgment", test_formula, False)
    )


def _limit_case(name, income, holds, limit=None):
    output = {
        f"{LIMIT_PREFIX}#income_bars_eligibility": "holds" if holds else "not_holds"
    }
    if limit is not None:
        output = {f"{LIMIT_PREFIX}#income_limit": limit, **output}
    return {
        "name": name,
        "period": "2026-03",
        "input": {
            f"{LIMIT_PREFIX}#input.gross_income": income,
            f"{LIMIT_PREFIX}#input.poverty_guideline": 1000,
        },
        "output": output,
    }


def _limit_cases(asserted_limit=1500, *, at=True, across=True):
    cases = []
    if at:
        cases.append(_limit_case("at_limit", 1500, False, asserted_limit))
    if across:
        cases.append(_limit_case("above_limit", 1501, True, asserted_limit))
    cases.append(_limit_case("well_below", 900, False, asserted_limit))
    return cases


def _limit_checks(content, cases):
    return _checks(content, cases, source=LIMIT_SOURCE, citation=LIMIT_CITATION)


def test_derived_rate_times_base_limit_with_a_case_at_the_limit_is_witnessed():
    assert not _limit_checks(_limit_module(), _limit_cases())


def test_derived_limit_that_the_cases_do_not_assert_stays_refused():
    # The controller then has no value for the limit; the rule does not
    # compute one, and `tests/output-unasserted` also asks for it.
    assert BOUNDARY in _limit_checks(_limit_module(), _limit_cases(None))


def test_inline_rate_times_base_control_is_witnessed():
    content = _limit_module(INLINE_TEST, limit_body=None)
    assert not _limit_checks(content, _limit_cases(None))


@pytest.mark.parametrize(
    ("label", "content", "cases"),
    [
        ("derived_no_case_at_limit", _limit_module(), _limit_cases(at=False)),
        (
            "inline_no_case_at_limit",
            _limit_module(INLINE_TEST, limit_body=None),
            _limit_cases(None, at=False),
        ),
        (
            "derived_plus_zero",
            _limit_module(limit_body=f"{DERIVED_BODY} + 0"),
            _limit_cases(),
        ),
        (
            "derived_times_one",
            _limit_module(limit_body=f"{DERIVED_BODY} * 1"),
            _limit_cases(),
        ),
        (
            "derived_max",
            _limit_module(limit_body=f"max({DERIVED_BODY}, 0)"),
            _limit_cases(),
        ),
        (
            "derived_conditional",
            _limit_module(limit_body=f"if household_flag: {DERIVED_BODY} else: 0"),
            _limit_cases(),
        ),
        (
            "derived_wrong_operator",
            _limit_module("gross_income >= income_limit"),
            _limit_cases(),
        ),
        (
            "derived_asserted_limit_differs",
            _limit_module(),
            _limit_cases(1600),
        ),
    ],
)
def test_derived_limit_refusals_stay_refused(label, content, cases):
    assert BOUNDARY in _limit_checks(content, cases), label


def test_derived_limit_reading_another_rule_is_followed_one_level_only():
    two_level = _limit_module(limit_body="guideline_copy * income_limit_rate").replace(
        "  - name: income_bars_eligibility",
        _limit_derived("guideline_copy", "Money", "poverty_guideline", True)
        + "  - name: income_bars_eligibility",
    )
    assert BOUNDARY in _limit_checks(two_level, _limit_cases())


# --------------------------------------------------------------------------
# (a) formula-branch-unwitnessed through an imported Judgment

RATE_CITATION = "us-az/manual/des/faa5/synthetic-expanded/block-1"
RATE_PREFIX = "us-az:policies/des/faa5/synthetic-expanded/block-1"
PROVIDER_MODULE = "us-az:policies/des/faa5/synthetic-expanded/basic"
EXPORT = "basic_test_met"
IMPORT_URI = f"{PROVIDER_MODULE}#{EXPORT}"
RATE_ITEM = "Gross income does not exceed 150% of the poverty guideline"
RATE_SOURCE = (
    "Expanded eligibility exists when all of the following apply to the "
    f"household:\n\n● {RATE_ITEM}\n\n● The household does not meet the basic "
    "test\n"
)
EXPORT_FORMULA = (
    "count_where(member_of_household, member_receives_cash_aid) "
    "== len(member_of_household)"
)
CONSUMER_FORMULA = (
    "gross_income <= gross_income_limit_rate * poverty_guideline\n"
    f"          and not {EXPORT}"
)


def _provider(export_formula: str = EXPORT_FORMULA, *, extra: str = "") -> str:
    return f"""format: rulespec/v1
module:
  summary: synthetic
{extra}rules:
- name: member_of_household
  kind: data_relation
  data_relation:
    predicate: member_of_household
    arity: 2
    arguments:
    - Person
    - Household
- name: {EXPORT}
  kind: derived
  entity: Household
  dtype: Judgment
  period: Month
  versions:
  - effective_from: '0001-01-01'
    formula: {export_formula}
"""


PROVIDER = _provider()


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _consumer(provider: str = PROVIDER, formula: str = CONSUMER_FORMULA) -> str:
    excerpt = RATE_SOURCE.strip().replace("\n", "\n                ")
    return f"""format: rulespec/v1
module:
  proof_validation:
    required: true
  source_verification:
    corpus_citation_path: {RATE_CITATION}
  summary: synthetic
imports:
  - {IMPORT_URI}
inputs:
  - name: gross_income
    entity: Household
    dtype: Money
    unit: USD
    period: Month
  - name: poverty_guideline
    entity: Household
    dtype: Money
    unit: USD
    period: Month
rules:
  - name: gross_income_limit_rate
    kind: parameter
    dtype: Rate
    source: synthetic
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: parameter
            source:
              corpus_citation_path: us-az/manual/des/archived-policy/synthetic-change
              excerpt: The gross income limit changed from 130% to 150% of the poverty guideline.
          - path: versions[1].formula
            kind: parameter
            source:
              corpus_citation_path: us-az/manual/des/archived-policy/synthetic-change
              excerpt: The gross income limit changed from 130% to 150% of the poverty guideline.
          - path: versions[1].effective_from
            kind: effective_period
            source:
              corpus_citation_path: us-az/manual/des/archived-policy/synthetic-change
              excerpt: "EFFECTIVE DATE: For the benefit month of 03/2026 and ongoing"
          - path: versions[1].formula
            kind: parameter
            source:
              corpus_citation_path: {RATE_CITATION}
              excerpt: {RATE_ITEM}
    versions:
      - effective_from: '0001-01-01'
        formula: |-
          1.30
      - effective_from: '2026-03-01'
        formula: |-
          1.50
  - name: expanded_test_met
    kind: derived
    entity: Household
    dtype: Judgment
    period: Month
    source: synthetic
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: condition
            source:
              corpus_citation_path: {RATE_CITATION}
              excerpt: |-
                {excerpt}
          - path: versions[0].formula
            kind: import
            import:
              target: {IMPORT_URI}
              output: {EXPORT}
              hash: sha256:{_digest(provider)}
    versions:
      - effective_from: '0001-01-01'
        formula: |-
          {formula}
"""


def _row(cash_aid, module=PROVIDER_MODULE):
    return {f"{module}#input.member_receives_cash_aid": cash_aid}


def _rate_case(name, period, income, cash_aid, holds, *, rows=None):
    inputs = {
        f"{RATE_PREFIX}#input.gross_income": income,
        f"{RATE_PREFIX}#input.poverty_guideline": 1000,
    }
    members = [_row(cash_aid)] if rows is None else rows
    if members is not False:
        inputs[f"{PROVIDER_MODULE}#relation.member_of_household"] = members
    return {
        "name": name,
        "period": period,
        "input": inputs,
        "output": {
            f"{RATE_PREFIX}#expanded_test_met": "holds" if holds else "not_holds"
        },
    }


RATE_CASES = [
    _rate_case("at_new_limit", "2026-03", 1500, False, True),
    _rate_case("above_new_limit", "2026-03", 1501, False, False),
    _rate_case("basic_test_blocks", "2026-03", 1500, True, False),
    _rate_case("at_old_limit", "2026-02", 1300, False, True),
    _rate_case("above_old_limit", "2026-02", 1400, False, False),
]


def _binding(provider: str = PROVIDER, **changes) -> ResolvedImportedExport:
    fields = dict(
        import_uri=IMPORT_URI,
        canonical_target=IMPORT_URI,
        export_name=EXPORT,
        resolved_path="/synthetic/basic.yaml",
        jurisdiction_root=None,
        content_sha256=_digest(provider),
        content=provider,
        consumer_imports=(IMPORT_URI,),
    )
    fields.update(changes)
    return ResolvedImportedExport(**fields)


def _rate_checks(content, cases, bindings):
    return _checks(
        content,
        cases,
        source=RATE_SOURCE,
        citation=RATE_CITATION,
        bindings=bindings,
    )


def test_imported_judgment_resolved_from_its_provider_witnesses_the_dated_rate():
    assert not _rate_checks(_consumer(), RATE_CASES, (_binding(),))


def test_unresolvable_import_stays_refused():
    assert BRANCH in _rate_checks(_consumer(), RATE_CASES, ())


def _replace_cases(old_income, new_income):
    return [
        _rate_case(
            case["name"],
            case["period"],
            new_income
            if case["input"][f"{RATE_PREFIX}#input.gross_income"] == old_income
            and case["period"] == "2026-03"
            else case["input"][f"{RATE_PREFIX}#input.gross_income"],
            next(
                iter(case["input"][f"{PROVIDER_MODULE}#relation.member_of_household"])
            )[f"{PROVIDER_MODULE}#input.member_receives_cash_aid"],
            case["output"][f"{RATE_PREFIX}#expanded_test_met"] == "holds",
        )
        for case in RATE_CASES
    ]


_NESTED = _provider(extra="imports:\n- us-az:policies/des/faa5/synthetic/other#x\n")
_NOT_JUDGMENT = PROVIDER.replace("  dtype: Judgment\n", "  dtype: Count\n")
_UNSUPPORTED_CALL = _provider(
    "sum_where(member_of_household, member_receives_cash_aid) "
    "== len(member_of_household)"
)
_WRONG_FOR_ASSERTIONS = _provider(
    "count_where(member_of_household, member_receives_cash_aid) "
    "!= len(member_of_household)"
)


@pytest.mark.parametrize(
    ("label", "content", "cases", "bindings"),
    [
        (
            "no_case_distinguishes_the_rates",
            _consumer(),
            _replace_cases(1500, 1200),
            (_binding(),),
        ),
        (
            "case_without_relation_rows",
            _consumer(),
            [
                _rate_case(c["name"], c["period"], 1500, False, True, rows=False)
                for c in RATE_CASES[:1]
            ]
            + RATE_CASES[1:2],
            (_binding(),),
        ),
        (
            "rows_of_another_module",
            _consumer(),
            [
                _rate_case(
                    "at_new_limit",
                    "2026-03",
                    1500,
                    False,
                    True,
                    rows=[_row(False, "us-az:policies/des/faa5/synthetic/other")],
                ),
                *RATE_CASES[1:],
            ],
            (_binding(),),
        ),
        (
            "provider_bytes_differ_from_proof_digest",
            _consumer(),
            RATE_CASES,
            (_binding(PROVIDER + "# changed\n"),),
        ),
        (
            "content_does_not_match_its_digest",
            _consumer(),
            RATE_CASES,
            (_binding(content=PROVIDER + "# changed\n"),),
        ),
        ("provider_with_imports", _consumer(_NESTED), RATE_CASES, (_binding(_NESTED),)),
        (
            "export_not_a_judgment",
            _consumer(_NOT_JUDGMENT),
            RATE_CASES,
            (_binding(_NOT_JUDGMENT),),
        ),
        (
            "unsupported_provider_call",
            _consumer(_UNSUPPORTED_CALL),
            RATE_CASES,
            (_binding(_UNSUPPORTED_CALL),),
        ),
        (
            "resolution_disagrees_with_the_asserted_value",
            _consumer(_WRONG_FOR_ASSERTIONS),
            RATE_CASES,
            (_binding(_WRONG_FOR_ASSERTIONS),),
        ),
        (
            "consumer_imports_the_export_twice",
            _consumer(),
            RATE_CASES,
            (_binding(consumer_imports=(IMPORT_URI, IMPORT_URI)),),
        ),
    ],
)
def test_imported_judgment_refusals_stay_refused(label, content, cases, bindings):
    assert BRANCH in _rate_checks(content, cases, bindings), label


def _resolve(provider, case):
    payload = yaml.safe_load(_consumer(provider))
    providers = imported_judgment_providers(payload, (_binding(provider),))
    if EXPORT not in providers:
        return "unbound"
    return resolve_imported_judgment(providers[EXPORT], case)


@pytest.mark.parametrize(
    ("rows", "expected"),
    [
        ([_row(True), _row(True)], True),
        ([_row(True), _row(False)], False),
        ([], True),
        ([_row(True), {}], None),
        ([_row(True), _row("maybe")], None),
        (False, None),
    ],
)
def test_resolution_counts_only_the_case_rows(rows, expected):
    case = _rate_case("c", "2026-03", 1500, False, True, rows=rows)
    assert _resolve(PROVIDER, case) == expected


def test_resolution_reads_a_member_rule_from_the_row_only():
    provider = _provider(
        "count_where(member_of_household, member_qualifies) == len(member_of_household)"
    ).replace(
        "- name: basic_test_met",
        """- name: member_qualifies
  kind: derived
  entity: Person
  dtype: Judgment
  period: Month
  versions:
  - effective_from: '0001-01-01'
    formula: member_receives_cash_aid and not member_is_excluded
- name: basic_test_met""",
    )
    both = {f"{PROVIDER_MODULE}#input.member_is_excluded": False, **_row(True)}
    case = _rate_case("c", "2026-03", 1500, False, True, rows=[both])
    assert _resolve(provider, case) is True
    # A member input given only at the root is not read for the member.
    root_only = _rate_case("c", "2026-03", 1500, False, True, rows=[_row(True)])
    root_only["input"][f"{PROVIDER_MODULE}#input.member_is_excluded"] = False
    assert _resolve(provider, root_only) is None


_ROOT_PROVIDER = _provider("household_income * 1.1 <= 110")


def _root_case(name, period, income, household_income, holds):
    case = _rate_case(name, period, income, False, holds, rows=False)
    case["input"][f"{PROVIDER_MODULE}#input.household_income"] = household_income
    return case


def test_assertion_that_does_not_pin_the_judgment_stays_refused():
    # `A or J` with A true at the case point: the asserted value holds for
    # either value of J, so the case cannot show that the rate matters.
    consumer = _consumer(
        _ROOT_PROVIDER,
        "gross_income <= gross_income_limit_rate * poverty_guideline\n"
        f"          or {EXPORT}",
    )
    cases = [_root_case("inside_either_way", "2026-03", 1400, 100, True)]
    assert BRANCH in _rate_checks(consumer, cases, (_binding(_ROOT_PROVIDER),))


def test_provider_is_evaluated_with_decimal_arithmetic():
    case = _root_case("c", "2026-03", 1500, 100, True)
    assert _resolve(_ROOT_PROVIDER, case) is True


def test_provider_export_version_follows_the_case_period():
    provider = _ROOT_PROVIDER.replace(
        "  - effective_from: '0001-01-01'\n    formula: household_income * 1.1 <= 110\n",
        "  - effective_from: '0001-01-01'\n    formula: household_income <= 50\n"
        "  - effective_from: '2026-03-01'\n    formula: household_income <= 150\n",
    )
    assert provider != _ROOT_PROVIDER
    assert _resolve(provider, _root_case("new", "2026-03", 1, 100, True)) is True
    assert _resolve(provider, _root_case("old", "2026-02", 1, 100, True)) is False


@pytest.mark.parametrize(
    "provider",
    [
        _ROOT_PROVIDER.replace(
            "  period: Month\n", "  period: Month\n  rounding: floor\n"
        ),
        _ROOT_PROVIDER.replace(
            "  period: Month\n", "  period: Month\n  default: true\n"
        ),
        _provider("household_income <= income_cap").replace(
            "- name: basic_test_met",
            """- name: income_cap
  kind: parameter
  dtype: Money
  versions:
  - effective_from: '0001-01-01'
    formula: 150
- name: basic_test_met""",
        ),
        _provider("household_income <= 150").replace(
            "module:\n  summary: synthetic\n", "module:\n  kind: composition\n"
        ),
    ],
    ids=["rounding", "default", "reads_a_parameter", "module_kind"],
)
def test_provider_shapes_outside_the_rule_stay_unresolved(provider):
    assert _resolve(provider, _root_case("c", "2026-03", 1, 100, True)) in (
        None,
        "unbound",
    )


def test_case_keys_are_read_only_under_the_canonical_target():
    payload = yaml.safe_load(_consumer())
    unprefixed = IMPORT_URI.split(":", 1)[1]
    bound = imported_judgment_providers(
        payload,
        (_binding(import_uri=unprefixed, consumer_imports=(unprefixed,)),),
    )
    assert bound[EXPORT].module_keys == frozenset({PROVIDER_MODULE})
    as_written_only = imported_judgment_providers(
        payload, (_binding(canonical_target=unprefixed),)
    )
    assert EXPORT not in as_written_only


def test_outside_the_analysis_scope_nothing_is_resolved():
    environment = {"gross_income": 1500, "poverty_guideline": 1000}
    rule = {"name": "expanded_test_met", "dtype": "Judgment"}
    assert (
        sc._with_resolved_imported_judgments(
            f"gross_income <= 1.5 * poverty_guideline and not {EXPORT}",
            rule,
            case=RATE_CASES[0],
            evaluation_environment=environment,
        )
        is environment
    )


def _limit_variant(old: str, new: str) -> str:
    content = _limit_module()
    assert content.count(old) == 1, old
    return content.replace(old, new)


_LIMIT_HEAD = "  - name: income_limit\n    kind: derived\n    entity: Household\n"


@pytest.mark.parametrize(
    ("label", "content"),
    [
        (
            "limit_on_another_entity",
            _limit_variant(_LIMIT_HEAD, _LIMIT_HEAD.replace("Household", "Person")),
        ),
        (
            "limit_is_a_parameter",
            _limit_variant(_LIMIT_HEAD, _LIMIT_HEAD.replace("derived", "parameter")),
        ),
        (
            "limit_not_money",
            _limit_variant(
                _LIMIT_HEAD + "    dtype: Money\n",
                _LIMIT_HEAD + "    dtype: Integer\n",
            ),
        ),
        (
            "limit_with_rounding",
            _limit_variant(
                _LIMIT_HEAD + "    dtype: Money\n",
                _LIMIT_HEAD + "    dtype: Money\n    rounding: floor\n",
            ),
        ),
        (
            "limit_versions_differ",
            _limit_variant(
                f"        formula: |-\n          {DERIVED_BODY}\n",
                f"        formula: |-\n          {DERIVED_BODY}\n"
                "      - effective_from: '2027-01-01'\n"
                "        formula: |-\n          poverty_guideline * 2\n",
            ),
        ),
        (
            "limit_operand_is_negated",
            _limit_module(limit_body="poverty_guideline * -income_limit_rate"),
        ),
    ],
)
def test_derived_limit_shapes_outside_the_rule_stay_refused(label, content):
    assert BOUNDARY in _limit_checks(content, _limit_cases()), label


def test_parenthesized_provider_text_is_kept_when_calls_are_resolved():
    provider = _provider(
        "not (count_where(member_of_household, member_receives_cash_aid) == 0)"
    )
    case = _rate_case("c", "2026-03", 1500, False, True, rows=[_row(True)])
    assert _resolve(provider, case) is True
    case = _rate_case("c", "2026-03", 1500, False, True, rows=[_row(False)])
    assert _resolve(provider, case) is False


def test_two_imported_judgments_must_be_pinned_jointly():
    second = "other_test_met"
    leaf = f"({EXPORT} and {second}) or (not {EXPORT} and not {second} and true)"
    environment = {}
    rule = {"name": "expanded_test_met", "dtype": "Judgment"}
    case = {"output": {f"{RATE_PREFIX}#expanded_test_met": "holds"}}
    providers = {EXPORT: object(), second: object()}
    original_scope = sc.scoped_imported_judgment_providers
    original_resolve = sc.resolve_imported_judgment
    try:
        sc.scoped_imported_judgment_providers = lambda: providers
        sc.resolve_imported_judgment = lambda provider, case: False
        assert (
            sc._with_resolved_imported_judgments(
                leaf, rule, case=case, evaluation_environment=environment
            )
            is environment
        )
    finally:
        sc.scoped_imported_judgment_providers = original_scope
        sc.resolve_imported_judgment = original_resolve


def test_call_spans_in_text_with_other_line_separators_stay_open():
    from axiom_encode.harness.imported_judgment_resolution import _replace_call_spans

    expression = sc._parse_formula_expression(
        "flag_a\x0cand household_income_value_long_name >= 1\n  and len(r) > 0"
    )
    calls = {
        id(node): "resolved_call_0"
        for node in ast.walk(expression)
        if isinstance(node, ast.Call)
    }
    assert calls
    assert _replace_call_spans(expression, calls) is None
