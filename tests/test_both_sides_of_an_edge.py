"""New output needs a case just across each printed edge, beside the one at it.

The modules and the short sentences here are test-made. They are no law and no encoder
output.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import yaml

from axiom_encode.checks import load_checks
from axiom_encode.harness import both_sides_of_an_edge as sides
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CHECK = "complete-source-unit:tests/boundary-one-sided"
BOUNDARY = "complete-source-unit:tests/boundary-unexercised"
CITATION = "us/statute/7/2017/a"
PREFIX = "us:statutes/7/2017/a#"


def _rule(name, formula, excerpt, **fields):
    return {
        "name": name,
        "kind": "derived",
        "entity": "Household",
        "period": "Month",
        "dtype": "Money",
        "unit": "USD",
        "source": "synthetic",
        **fields,
        "metadata": {
            "proof": {
                "atoms": [
                    {
                        "path": "versions[0].formula",
                        "kind": "formula",
                        "source": {
                            "corpus_citation_path": CITATION,
                            "excerpt": excerpt,
                        },
                    }
                ]
            }
        },
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
    }


def _module(source, formula, input_name, dtype):
    return yaml.safe_dump(
        {
            "format": "rulespec/v1",
            "module": {
                "summary": "test-made",
                "source_verification": {"corpus_citation_path": CITATION},
                "proof_validation": {"required": True},
            },
            "inputs": [
                {
                    "name": input_name,
                    "entity": "Household",
                    "dtype": dtype,
                    "period": "Month",
                }
            ],
            "rules": [_rule("grant", formula, source)],
        },
        sort_keys=False,
    )


def _cases(input_name, amounts):
    return [
        {
            "name": f"{input_name} {given}",
            "period": "2026-01",
            "input": {f"{PREFIX}input.{input_name}": given},
            "output": {f"{PREFIX}grant": paid},
        }
        for given, paid in amounts.items()
    ]


def _issues(source, formula, input_name, dtype, amounts, **options):
    return _analyse(
        source,
        _module(source, formula, input_name, dtype),
        _cases(input_name, amounts),
        **options,
    )


def _analyse(source, content, cases, **options):
    bindings = sc.collect_artifact_numeric_bindings(
        content,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        imported_symbol_contents=(),
    )
    return sc.analyze_complete_source_unit(
        content,
        source,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=(
            vp.extract_typed_numeric_inventory_occurrences_from_text
        ),
        extract_numeric_grounding_occurrences=(
            vp.extract_typed_numeric_occurrences_from_text
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
        artifact_numeric_values=tuple(value for _name, value in bindings),
        artifact_numeric_bindings=bindings,
        imported_symbol_contents=(),
        imported_export_bindings=(),
        **options,
    ).issues


def _of(issues, check):
    return [issue for issue in issues if issue.check == check]


MORE_THAN = (
    "The grant is $90 a month if the monthly income is more than $500.",
    "if monthly_income > 500: 90 else: 0",
    "monthly_income",
    "Money",
)
AT_LEAST = (
    "The grant is $90 a month if the household has at least 3 members.",
    "if member_count >= 3: 90 else: 0",
    "member_count",
    "Count",
)
NOT_MORE_THAN = (
    "The grant is $90 a month if the monthly income is not more than $500.",
    "if monthly_income <= 500: 90 else: 0",
    "monthly_income",
    "Money",
)
LESS_THAN = (
    "The grant is $90 a month if the head is less than 19 years old.",
    "if head_age < 19: 90 else: 0",
    "head_age",
    "Integer",
)


@pytest.mark.parametrize(
    ("rule", "amounts"),
    [
        (MORE_THAN, {500: 0, 500.01: 90}),
        (MORE_THAN, {500: 0, 501: 90}),
        (AT_LEAST, {3: 90, 2: 0}),
        (NOT_MORE_THAN, {500: 90, 500.01: 0}),
        (LESS_THAN, {19: 0, 18: 90}),
    ],
)
def test_a_case_at_the_edge_and_one_just_across_it_pass(rule, amounts):
    issues = _issues(*rule, amounts, both_sides_of_edges=True)
    assert not _of(issues, BOUNDARY)
    assert not _of(issues, CHECK)


@pytest.mark.parametrize(
    ("rule", "amounts", "side", "near"),
    [
        # None across the edge, the other one too far, only the same side.
        (MORE_THAN, {500: 0}, "above", "500.01 or 501"),
        (MORE_THAN, {500: 0, 600: 90}, "above", "500.01 or 501"),
        (MORE_THAN, {500: 0, 499.99: 0}, "above", "500.01 or 501"),
        (AT_LEAST, {3: 90, 1: 0, 4: 90}, "below", "2"),
        (NOT_MORE_THAN, {500: 90, 499: 90}, "above", "500.01 or 501"),
        (LESS_THAN, {19: 0, 17: 90, 20: 0}, "below", "18"),
    ],
)
def test_an_edge_that_only_its_own_case_tries_is_named(rule, amounts, side, near):
    issues = _issues(*rule, amounts, both_sides_of_edges=True)
    assert not _of(issues, BOUNDARY)
    (issue,) = _of(issues, CHECK)
    name, edge = rule[2], next(iter(amounts))
    assert f"`{name} {edge}` has `{name}` = {edge}" in issue
    assert f"gives it a value just {side}, such as {near}." in issue
    assert issue.expected.startswith(f"case just {side} ")
    assert "same other facts" in issue


@pytest.mark.parametrize("rule", [MORE_THAN, AT_LEAST, NOT_MORE_THAN, LESS_THAN])
def test_nothing_is_asked_unless_the_caller_wants_it(rule):
    edge = 500 if rule[3] == "Money" else 3 if rule is AT_LEAST else 19
    paid = 90 if rule in (AT_LEAST, NOT_MORE_THAN) else 0
    assert not _of(_issues(*rule, {edge: paid}), CHECK)
    assert _of(_issues(*rule, {edge: paid}, both_sides_of_edges=True), CHECK)


def test_a_number_that_is_printed_twice_is_asked_once():
    source = (
        "The grant is $90 a month if the monthly income is more than $500. "
        "A grant of $90 is paid only if the monthly income is more than $500."
    )
    issues = _issues(source, *MORE_THAN[1:], {500: 0}, both_sides_of_edges=True)
    (issue,) = _of(issues, CHECK)
    assert issue.count("has `monthly_income` = 500") == 1


def test_an_input_that_nothing_compares_is_not_the_one_at_the_edge():
    """The rent is $500 too, and the formula that adds it compares nothing."""

    source, formula, *_ = MORE_THAN
    module = yaml.safe_load(_module(source, formula, "monthly_income", "Money"))
    module["inputs"].insert(0, {**module["inputs"][0], "name": "monthly_rent"})
    module["rules"].append(_rule("aid_and_rent", "grant + monthly_rent", source))
    cases = _cases("monthly_income", {500: 0})
    cases[0]["input"] = {f"{PREFIX}input.monthly_rent": 500, **cases[0]["input"]}
    cases[0]["output"][f"{PREFIX}aid_and_rent"] = 500
    issues = _analyse(source, yaml.safe_dump(module), cases, both_sides_of_edges=True)
    (issue,) = _of(issues, CHECK)
    assert "has `monthly_income` = 500" in issue
    assert "monthly_rent" not in issue
    # A rent just above $500 is no case across the edge.
    across = {**cases[0], "name": "more rent", "input": dict(cases[0]["input"])}
    across["input"][f"{PREFIX}input.monthly_rent"] = 501
    across["output"] = {**cases[0]["output"], f"{PREFIX}aid_and_rent": 501}
    issues = _analyse(
        source, yaml.safe_dump(module), [*cases, across], both_sides_of_edges=True
    )
    assert _of(issues, CHECK)


def test_an_edge_without_a_case_is_only_reported_once():
    issues = _issues(*MORE_THAN, {400: 0, 501: 90}, both_sides_of_edges=True)
    assert _of(issues, BOUNDARY)
    assert not _of(issues, CHECK)


WORDS = {"at least": ">=", "more than": ">", "not more than": "<=", "less than": "<"}


def _ask(text, figure, value, sign, cases, rules, *, interval=True, tested="tested"):
    """What the module asks for the number ``figure`` of ``text``.

    ``sign`` is the side that the companion check reads from the sentence.
    """

    start = text.index(figure)
    boundary = SimpleNamespace(value=value, start=start, end=start + len(figure))
    bounds = {
        ">": (boundary, False, None, False),
        ">=": (boundary, True, None, False),
        "<": (None, False, boundary, False),
        "<=": (None, False, boundary, True),
    }
    return sides.missing_neighbour(
        text,
        boundary,
        sc._NumericInterval(*bounds[sign]) if interval else None,
        at_edge=[(tested, cases[0])],
        cases=cases,
        rules=rules,
        key_names=lambda key: {key},
        day_of=lambda _case: "2026-01-01",
    )


def _plain(formula, **fields):
    return {
        "versions": [{"effective_from": "2026-01-01", "formula": formula}],
        **fields,
    }


def _missing(name, value, *others, words="at least", formula=None, after="", **rules):
    """The neighbour that is missing if the cases give ``value`` and ``others``."""

    figure = str(value).lstrip("$")
    percent = figure.endswith("%")
    limit = float(figure.rstrip("%")) / (100 if percent else 1)
    cases = [
        {"name": f"case {given}", "period": "2026-01", "input": {name: given}}
        for given in (limit, *others)
    ]
    formula = formula or f"if {name} {WORDS[words]} {limit:g}: 90 else: 0"
    return _ask(
        f"Aid is due if the amount is {words} {value}{after} in all.",
        figure.rstrip("%"),
        limit,
        WORDS[words],
        cases,
        {"tested": _plain(formula), **rules},
    )


@pytest.mark.parametrize(
    ("name", "value", "words", "after"),
    [
        ("monthly_income", 0, "at least", ""),
        ("household_size", 1, "at least", " person"),
        ("ownership_share", "100%", "not more than", ""),
        ("months_of_residence", 12, "not more than", ""),
        ("residence_length", 12, "not more than", " months"),
        ("days_in_month", 31, "not more than", ""),
        ("care_time", 24, "not more than", " hours"),
        ("tax_year", 1986, "at least", ""),
        ("birth_year", 1986, "more than", ""),
    ],
)
def test_a_value_that_may_not_exist_is_not_asked(name, value, words, after):
    assert _missing(name, value, words=words, after=after) is None


@pytest.mark.parametrize(
    ("name", "value"),
    [("household_size", 2), ("months_worked", 12), ("head_age", 60)],
)
def test_one_less_can_exist(name, value):
    assert _missing(name, value).suggestion("Count") == str(value - 1)
    assert _missing(name, value, value - 1) is None


def test_a_value_that_is_no_number_is_no_neighbour():
    others = (float("inf"), float("nan"), True, "501", None)
    assert _missing("amount", "$500", *others, words="more than")


@pytest.mark.parametrize(
    ("value", "other", "words", "near"),
    [
        ("$500", 501, "more than", True),
        ("$500", 500.01, "not more than", True),
        ("$500", 501.01, "more than", False),
        ("$500", 499, "more than", False),
        ("$500", 499, "at least", True),
        ("$500", 499, "less than", True),
        ("25%", 0.26, "more than", True),
        ("25%", 0.2501, "more than", True),
        ("25%", 0.27, "more than", False),
        ("25%", 0.24, "at least", True),
    ],
)
def test_just_across_is_at_most_one_unit(value, other, words, near):
    assert (_missing("tested_amount", value, other, words=words) is None) is near


@pytest.mark.parametrize(
    ("value", "dtype", "text"),
    [
        ("25%", "Rate", "0.2501"),
        ("$500", "Money", "500.01 or 501"),
        ("500", "", "501"),
    ],
)
def test_the_suggested_value_suits_the_input(value, dtype, text):
    assert _missing("tested_amount", value, words="more than").suggestion(dtype) == text


@pytest.mark.parametrize(
    ("formula", "asked"),
    [
        ("if amount > limit: 90 else: 0", True),
        ("amount > limit and resident", True),
        ("not limit >= amount", True),
        # Another form, or the number on the other side: silent.
        ("if amount >= limit: 90 else: 0", False),
        ("if amount + 1 > limit: 90 else: 0", False),
        ("if amount > limit * 2: 90 else: 0", False),
        ("if amount > limit and amount < 900: 90 else: 0", False),
        ("if amount > limit or rent > limit: 90 else: 0", False),
        ("if amount > other_limit: 90 else: 0", False),
        ("if derived_amount > limit: 90 else: 0", False),
        ("max(amount - limit, 0)", False),
    ],
)
def test_only_one_plain_comparison_is_asked(formula, asked):
    found = _missing(
        "amount",
        "$500",
        words="more than",
        formula=formula,
        limit=_plain("500", kind="parameter"),
        other_limit=_plain("499", kind="parameter"),
        derived_amount=_plain("amount"),
    )
    assert (found is not None) is asked


def test_the_limit_is_read_on_the_date_of_the_case():
    limit = _plain("400", kind="parameter")
    limit["versions"].append({"effective_from": "2027-01-01", "formula": "500"})
    options = {"words": "more than", "formula": "amount > limit"}
    assert _missing("amount", "$500", limit=limit, **options) is None
    limit["versions"][1]["effective_from"] = "2025-01-01"
    assert _missing("amount", "$500", limit=limit, **options) is None
    limit["versions"][0]["effective_from"] = "2024-01-01"
    assert _missing("amount", "$500", limit=limit, **options)


@pytest.mark.parametrize(
    ("text", "sign", "asked"),
    [
        ("Aid is due for more than $500.", ">", True),
        ("Aid is due for more than $500 and only once.", ">", True),
        ("Aid must not in any case be more than $500.", "<=", True),
        ("Aid can never exceed $500.", "<=", True),
        ("Aid is due for $500 or less.", "<=", True),
        # Other words, or a second phrase.
        ("Aid is due over $500.", ">", False),
        ("Aid is due between $500 and $600.", ">", False),
        ("The limit is $500.", "<=", False),
        ("Aid is due for more than $500 or equal.", ">", False),
        ("Aid is due for equal to or more than $500.", ">", False),
        # The companion check reads the other side, or none.
        ("Aid is due for more than $500.", ">=", False),
        ("Aid is due for more than $500.", None, False),
    ],
)
def test_the_words_and_the_companion_check_settle_the_side(text, sign, asked):
    case = {"name": "at", "period": "2026-01", "input": {"amount": 500}}
    found = _ask(
        text,
        "500",
        500.0,
        sign or ">",
        [case],
        {"tested": _plain(f"amount {'<=' if sign == '<=' else '>'} 500")},
        interval=sign is not None,
    )
    assert (found is not None) is asked


def test_a_long_list_is_cut():
    one = _missing("income", "$500", words="more than")
    text = sides.finding_text([(f"({n})=500", one) for n in range(5)], {}, limit=2)
    assert text.count("has `income` = 500") == 2
    assert "3 more edge(s)" in text


# --------------------------------------------------------------------------
# A demand that can be met
# --------------------------------------------------------------------------


def test_a_not_far_from_the_words_asks_for_the_same_side():
    rule = (
        "To get the grant of $90, the monthly income must not be more than $500.",
        *NOT_MORE_THAN[1:],
    )
    (issue,) = _of(_issues(*rule, {500: 90}, both_sides_of_edges=True), CHECK)
    assert "just above, such as 500.01 or 501" in issue
    met = _issues(*rule, {500: 90, 500.01: 0}, both_sides_of_edges=True)
    assert not _of(met, CHECK) and not _of(met, BOUNDARY)


def test_a_comparison_of_another_quantity_is_left_to_the_edge_check():
    """The rent stands at the edge and the income doesn't: no case counts there."""

    module = yaml.safe_load(_module(*MORE_THAN))
    module["inputs"].append({**module["inputs"][0], "name": "monthly_rent"})
    cases = _cases("monthly_income", {50: 0})
    cases[0]["input"][f"{PREFIX}input.monthly_rent"] = 500
    issues = _analyse(
        MORE_THAN[0], yaml.safe_dump(module), cases, both_sides_of_edges=True
    )
    assert _of(issues, BOUNDARY)
    assert not _of(issues, CHECK)


POINTS = "The bonus is $2 for each percentage point by which the share is more than 25 percent."


def _points(with_comparison, *cases):
    """An amount for each point across the edge; the points are an input of their own."""

    module = yaml.safe_load(
        _module(POINTS, "if share > 0.25: points * 2 else: 0", "share", "Rate")
    )
    module["inputs"].append({**module["inputs"][0], "name": "points"})
    names = ["grant"]
    if with_comparison:
        names.append("share_is_greater")
        module["rules"].append(
            {
                key: value
                for key, value in _rule(
                    "share_is_greater", "share > 0.25", POINTS, dtype="Judgment"
                ).items()
                if key != "unit"
            }
        )
    companion = [
        {
            "name": f"share {share}",
            "period": "2026-01",
            "input": {
                f"{PREFIX}input.share": share,
                f"{PREFIX}input.points": points,
            },
            "output": {
                name: value
                for name, value in {
                    f"{PREFIX}grant": points * 2,
                    f"{PREFIX}share_is_greater": (
                        "holds" if share > 0.25 else "not_holds"
                    ),
                }.items()
                if name.removeprefix(PREFIX) in names
            },
        }
        for share, points in cases
    ]
    return _analyse(POINTS, yaml.safe_dump(module), companion, both_sides_of_edges=True)


def test_an_amount_of_zero_at_the_edge_needs_a_yes_or_no_rule():
    """Without it the edge check finds no case at 25 percent, and nothing is asked here.

    With it the case at 25 percent counts, and the finding names what is missing.
    """

    alone = _points(False, (0.25, 0), (0.26, 1))
    assert _of(alone, BOUNDARY) and not _of(alone, CHECK)
    met = _points(True, (0.25, 0), (0.26, 1))
    assert not _of(met, BOUNDARY) and not _of(met, CHECK)
    (issue,) = _of(_points(True, (0.25, 0), (0.3, 5)), CHECK)
    assert "`share` = 0.25" in issue and "such as 0.2501" in issue
    assert "put the comparison into a yes-or-no rule of its own" in issue


@pytest.mark.parametrize("new_output", [True, False])
def test_the_validator_asks_new_output_only(tmp_path, monkeypatch, new_output):
    seen = {}

    def spy(*_args, **options):
        seen.update(options)
        return "analysis"

    monkeypatch.setattr(vp, "analyze_complete_source_unit", spy)
    policy_repo = tmp_path / "rulespec-us" / "us"
    rules_file = policy_repo / "statutes/7/2017/a.yaml"
    rules_file.parent.mkdir(parents=True)
    content = _module(*MORE_THAN)
    rules_file.write_text(content)
    pipeline = vp.ValidatorPipeline(
        policy_repo_path=policy_repo,
        axiom_rules_path=tmp_path / "axiom-rules-engine",
        local_corpus_release=None,
        source_citation_path=CITATION,
        enable_oracles=False,
        enforce_repository_layout=False,
        require_complete_source_unit=True,
        require_version_coverage=new_output,
    )
    source = MORE_THAN[0]
    monkeypatch.setattr(vp, "_fetch_corpus_source_text", lambda _c: source)
    monkeypatch.setattr(vp, "_fetch_corpus_proof_evidence_text", lambda _c: source)
    result = pipeline._complete_source_unit_analysis(
        content,
        validation_source_texts={CITATION: source},
        test_cases=[],
        rules_file=rules_file,
        proof_source_texts={CITATION: source},
    )
    assert result == "analysis"
    assert seen["both_sides_of_edges"] is new_output


def test_the_check_is_declared_and_blocks():
    check = load_checks()[CHECK]
    assert check.enforcement == "blocking"
    assert "just across" in check.fix
