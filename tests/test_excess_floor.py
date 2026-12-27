""" "The excess (if any) of A over B" needs a floor at zero, not a pair of cases.

The sentences and rules are constructed.
"""

from __future__ import annotations

import functools
from dataclasses import replace

import pytest

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from axiom_encode.harness.excess_floor import (
    _floored_subtractions,
    _lone_excesses,
    excesses_left,
)

CITATION = "us/regulation/99/9999/6"
MODULE = "us:regulations/99/9999/6"
TEXT = (
    "(a) Credit. The credit shall not exceed the excess{words} of—\n"
    "(1) $500, over\n"
    "(2) 5 percent of the wages of the taxpayer."
)
IF_ANY = TEXT.format(words=" (if any)")
EXCESS = "base_amount - reduction_rate * wages"
WAGES = (0, 4000, 10000, 10001, 20000)


def _rule(name, *formulas, kind="derived", paths="(a) (a)(1) (a)(2)"):
    source = ", ".join(f"99 CFR 9999.6{path}" for path in paths.split())
    versions = "".join(
        f"      - effective_from: '{2026 - number}-01-01'\n"
        f"        formula: |-\n          {formula}\n"
        for number, formula in enumerate(formulas)
    )
    subject = "    entity: TaxUnit\n    period: Year\n" if kind == "derived" else ""
    return (
        f"  - name: {name}\n    kind: {kind}\n    dtype: Money\n{subject}"
        f"    source: {source}\n    versions:\n{versions}"
    )


AMOUNTS = _rule("base_amount", "500", kind="parameter", paths="(a)(1)") + _rule(
    "reduction_rate", "0.05", kind="parameter", paths="(a)(2)"
)


def _cases(wages=WAGES, **outputs):
    return [
        {
            "name": f"wages_{amount}",
            "period": {
                "period_kind": "tax_year",
                "start": "2026-01-01",
                "end": "2026-12-31",
            },
            "input": {f"{MODULE}#input.wages": amount},
            "output": {f"{MODULE}#{n}": f(amount) for n, f in outputs.items()},
        }
        for amount in wages
    ]


def _raw(wages):
    return 500 - 0.05 * wages


def _floored(wages):
    return max(0, _raw(wages))


def _pair_findings(text, rules, cases):
    analysis = sc.analyze_complete_source_unit(
        "format: rulespec/v1\nmodule:\n  source_verification:\n"
        f"    corpus_citation_path: {CITATION}\nrules:\n{AMOUNTS}{rules}",
        text,
        corpus_citation_path=CITATION,
        test_cases=cases,
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    )
    return [
        str(issue)
        for issue in analysis.issues
        if getattr(issue, "check", None) == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]


@pytest.mark.parametrize("words", [" (if any)", ", if any,", " ( IF ANY )"])
@pytest.mark.parametrize(
    "formula",
    [f"max(0, {EXCESS})", f"max({EXCESS}, 0)", f"max(0, {EXCESS})  # A - B, floored"],
)
def test_a_floor_with_a_case_at_zero_and_one_above_shows_the_words(words, formula):
    text = TEXT.format(words=words)
    assert not _pair_findings(text, _rule("credit", formula), _cases(credit=_floored))


FLOOR = _rule("credit", f"max(0, {EXCESS})")


@pytest.mark.parametrize(
    ("rules", "cases"),
    [
        pytest.param(_rule("credit", EXCESS), _cases(credit=_raw), id="no-floor"),
        pytest.param(FLOOR, _cases((0, 4000), credit=_floored), id="no-case-at-zero"),
        pytest.param(FLOOR, _cases((10000, 20000), credit=_floored), id="none-above"),
        pytest.param(
            _rule("credit", f"max(0, {EXCESS})", "base_amount"),
            _cases(credit=_floored),
            id="another-version-without-a-floor",
        ),
        pytest.param(
            _rule("credit", EXCESS) + _rule("other", "max(0, base_amount - wages)"),
            _cases(credit=_raw, other=lambda wages: max(0, 500 - wages)),
            id="another-rule-of-the-path-without-a-floor",
        ),
        pytest.param(
            _rule("reduced", EXCESS, paths="(b)")
            + _rule("credit", "max(0, base_amount - wages) + reduced"),
            _cases(credit=lambda w: max(0, 500 - w) + _raw(w), reduced=_raw),
            id="a-rule-it-reads-without-a-floor",
        ),
        pytest.param(
            _rule("credit", "base_amount - reduction_rate * max(0, wages)"),
            _cases(credit=_raw),
            id="a-floor-around-something-else",
        ),
    ],
)
def test_anything_less_stays_refused(rules, cases):
    (finding,) = _pair_findings(IF_ANY, rules, cases)
    assert "`Excess (if any) of` needs no pair when a rule of its path" in finding


def test_two_places_need_two_floors():
    supplement = IF_ANY.replace("(a) Credit", "(b) Supplement")
    text = IF_ANY + "\n" + supplement.replace("credit", "supplement")
    one = _rule("credit", f"max(0, {EXCESS})", paths="(a) (a)(1) (a)(2) (b)")
    assert _pair_findings(text, one, _cases(credit=_floored))
    # Without any floor both places are missing, and the note stands there once.
    none = _rule("credit", EXCESS, paths="(a) (a)(1) (a)(2) (b)")
    (finding,) = _pair_findings(text, none, _cases(credit=_raw))
    assert finding.count("excess (if any)") == 2
    assert finding.count("needs no pair") == 1
    two = FLOOR + _rule("supplement", f"max(0, {EXCESS})", paths="(b) (b)(1) (b)(2)")
    cases = _cases(credit=_floored, supplement=_floored)
    assert not _pair_findings(text, two, cases)


def test_a_place_of_one_output_needs_the_floor_of_that_output():
    place = sc.SourceStructureBranch(
        ("a",), "exception-clause", "a", "The excess (if any) of A over B.", 0, 32
    )
    formulas = {"credit": "max(0, a - b)", "other": "a"}

    def left(output):
        return excesses_left(
            [replace(place, required_principal_output=output)],
            notes={},
            payload={
                "rules": [
                    {"name": name, "versions": [{"formula": formula}]}
                    for name, formula in formulas.items()
                ]
            },
            principal_rule_paths={name: {("a",)} for name in formulas},
            asserted_by_rule={
                name: [{"output": {f"{MODULE}#{name}": n}} for n in (0, 1)]
                for name in formulas
            },
        )

    assert not left(None)
    assert not left("credit")
    assert left("other")


@pytest.mark.parametrize(
    ("text", "places"),
    [
        ("The credit is the excess (if any) of A over B.", 1),
        ("The excess, if any, of A over B, plus the excess (if any) of C over D.", 2),
        # Another condition word: the clause keeps its pair.
        ("If the taxpayer is married, the credit is the excess (if any) of A.", 0),
        ("The excess (if any) of A over B (or, if greater, C).", 0),
        # Other places of "if any".
        ("The credit is the excess of A, if any, over B.", 0),
        ("The amount is the State amount, if any, paid to the household.", 0),
        ("The credit is the excess (if any) over B.", 0),
        ("The credit is the share, if any, of the taxpayer.", 0),
        ("The credit is the excess, if any of A applies.", 0),
    ],
)
def test_only_these_printed_words_count(text, places):
    assert _lone_excesses(text) == places


@pytest.mark.parametrize(
    ("formula", "found"),
    [
        ("wages", set()),
        ("max(0, a - b - c)", {"a - b - c"}),
        ("if x: r * max(0, (a + b) - c) else: 0", {"(a + b) - c"}),
        ("min(d, max(0, a - max(0, b - c)))", {"b - c", "a - max (0, b - c)"}),
        ("a - b", None),
        ("max(0, a) - b", None),
        ("max(1, a - b)", None),
        ("max(0, a - b, c)", None),
        ("min(0, a - b)", None),
        ("max(0, r * (a - b))", None),
        # The excess of `a` over `b` has no floor in these sums.
        ("max(0, c + a - b)", None),
        ("max(0, a - b + c)", None),
        ("if a - b > 0: c else: 0", None),
        ("max(0, -a)", None),
        ("max(0, a - b", None),
        ("max(0, a - b))", None),
    ],
)
def test_every_minus_needs_its_floor(formula, found):
    assert _floored_subtractions(formula) == found
