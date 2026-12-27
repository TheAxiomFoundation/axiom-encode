"""An entry settles condition words that an amount decides by itself.

The sentences and rules are constructed.
"""

import functools
import json
import types

import pytest

from axiom_encode.harness import amount_decides
from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.reviewed_entry_fixtures import places

CITATION = "us/regulation/99/9999/6"
MODULE = "us:regulations/99/9999/6"
WORDS = "excess (if any) of"
IF_ANY = (
    "(a) Credit. The credit shall not exceed the excess (if any) of—\n"
    "(1) $500, over\n"
    "(2) 5 percent of the wages of the taxpayer."
)
ROUNDING = (
    "If the amount is not a multiple of $50, such amount shall be rounded to the "
    "nearest multiple of $50"
)
ROUNDED = f"(a) Threshold. The amount is the wages of the taxpayer.\n(b) Rounding. {ROUNDING}."
EXCESS = "base_amount - reduction_rate * wages"
PAIR_ADVICE = "toggle its controlling formula selector"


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


def _cases(wages=(0, 4000, 10000, 20000), **outputs):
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


def _entry(text, words=WORDS, **changes):
    return {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(text),
        "physical_start": text.index(words),
        "text": words,
        "reading": "amount_decides",
        "reason": "The larger amount decides whether anything is left.",
        "not_examined": ["The amounts themselves."],
        "reviewer_must_verify": [
            "Which case has the second amount larger, and is the result zero there?"
        ],
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
        **changes,
    }


def _findings(monkeypatch, text, rules, cases, *entries):
    parsed = rr.parse("\n".join(map(json.dumps, entries)))
    monkeypatch.setattr(rr, "load", lambda: parsed)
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
        issue
        for issue in analysis.issues
        if getattr(issue, "check", None) == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]


FLOOR = _rule("credit", f"max(0, {EXCESS})")


@pytest.mark.parametrize(
    "formula",
    [
        f"max(0, {EXCESS})",
        f"max({EXCESS}, 0)",
        f"if wages >= 0: max(0, {EXCESS}) else: 0",
        f"min(base_amount, max( 0.0, {EXCESS} ))",
    ],
)
def test_a_floor_asserted_at_zero_and_above_meets_the_entry(monkeypatch, formula):
    rule, cases = _rule("credit", formula), _cases(credit=_floored)
    assert len(_findings(monkeypatch, IF_ANY, rule, cases)) == 1
    assert _findings(monkeypatch, IF_ANY, rule, cases, _entry(IF_ANY)) == []


@pytest.mark.parametrize(
    ("rules", "cases"),
    [
        pytest.param(_rule("credit", EXCESS), _cases(credit=_raw), id="no-floor"),
        pytest.param(
            _rule("credit", f"{EXCESS}  # max(0, x)"), _cases(credit=_raw), id="comment"
        ),
        pytest.param(
            _rule("credit", f"max(10, {EXCESS})"),
            _cases(credit=lambda wages: max(10, _raw(wages))),
            id="another-floor",
        ),
        pytest.param(
            _rule("credit", "max(base_amount, 1) - reduction_rate * wages"),
            _cases(credit=_raw),
            id="a-maximum-of-something-else",
        ),
        pytest.param(FLOOR, _cases((0, 4000), credit=_floored), id="none-at-zero"),
        pytest.param(FLOOR, _cases((10000, 20000), credit=_floored), id="none-above"),
        pytest.param(
            _rule("credit", EXCESS) + _rule("other", "max(0, wages)", paths="(b)"),
            _cases(credit=_raw, other=lambda wages: wages),
            id="the-floor-of-another-paragraph",
        ),
    ],
)
def test_without_that_sign_the_finding_stays_and_names_the_floor(
    monkeypatch, rules, cases
):
    [finding] = _findings(monkeypatch, IF_ANY, rules, cases, _entry(IF_ANY))
    assert "holds a floor at zero, `max(0, ...)`" in finding
    assert "in one case at 0 and in another above 0" in finding


def test_the_question_on_the_amounts_goes_to_the_reviewer(monkeypatch):
    monkeypatch.setattr(rr, "load", lambda: (_entry(IF_ANY),))
    [place] = places(rr.for_the_reviewer(CITATION, IF_ANY))
    assert place["text"] == WORDS
    assert place["reviewer_must_verify"] == [
        "Which case has the second amount larger, and is the result zero there?"
    ]


def test_a_second_condition_word_keeps_its_pair(monkeypatch):
    one = "(a) Credit. The credit is the excess (if any) of $500 over the wages."
    two = one.replace("wages", "wages (or, if greater, the income)")
    cases = _cases(credit=_floored)
    assert _findings(monkeypatch, one, FLOOR, cases, _entry(one)) == []
    [finding] = _findings(monkeypatch, two, FLOOR, cases, _entry(two))
    assert PAIR_ADVICE in finding
    assert amount_decides.MARK not in finding


def test_a_condition_word_of_the_united_kingdom_keeps_its_pair():
    text = (
        "The award of someone who is not a person to whom section 3 applies is the "
        "excess (if any) of £90 over the wages."
    )
    branch = types.SimpleNamespace(start=0, end=len(text), text=text)
    path = sc._CONDITION_CUE_CITATION_PATH.set("uk/regulation/99/9999/6")
    try:
        assert rr.needs_pair(branch, text, [_entry(text)])
        assert not amount_decides.decides_alone(text)
    finally:
        sc._CONDITION_CUE_CITATION_PATH.reset(path)
    assert not rr.needs_pair(branch, text, [_entry(text)])


def test_an_entry_settles_its_own_place_and_text_only(monkeypatch):
    text = (
        f"{IF_ANY}\n(b) Bonus. The bonus is the excess (if any) of $90 over the wages."
    )
    cases = _cases(credit=_floored)
    [finding] = _findings(monkeypatch, text, FLOOR, cases, _entry(text))
    assert "paragraph (b)" in finding and "paragraph (a)" not in finding
    [finding] = _findings(monkeypatch, text, FLOOR, cases, _entry(IF_ANY))
    assert "paragraph (b)" in finding and "paragraph (a)" in finding


@pytest.mark.parametrize("listed", [False, True])
def test_a_rounding_is_settled_by_its_entry(monkeypatch, listed):
    rules = _rule("amount", "wages", paths="(a)") + _rule(
        "rounded_amount", "floor(amount / 50 + 0.5) * 50", paths="(b)"
    )
    cases = _cases((100, 110, 130), amount=float, rounded_amount=lambda w: w // 50 * 50)
    entries = [_entry(ROUNDED, ROUNDING)] if listed else []
    findings = _findings(monkeypatch, ROUNDED, rules, cases, *entries)
    assert bool(findings) is not listed


# -- the finding ----------------------------------------------------------------


@pytest.mark.parametrize("text", [IF_ANY, ROUNDED])
def test_the_finding_asks_for_an_entry_and_no_yes_no_input(monkeypatch, text):
    [finding] = _findings(monkeypatch, text, FLOOR, _cases(credit=_floored))
    assert f"[{amount_decides.MARK}]: `" in finding
    assert "Add no yes/no input there. The place needs a reviewed entry" in finding
    assert PAIR_ADVICE not in finding and "case pair" not in finding
    assert finding.expected == "a reviewed entry, and no yes/no input"


def test_another_condition_beside_it_keeps_its_advice(monkeypatch):
    other = "(b) Bonus. The bonus is $90 if the taxpayer is blind."
    cases = _cases(credit=_floored)
    [alone] = _findings(monkeypatch, other, FLOOR, cases)
    assert PAIR_ADVICE in alone
    assert amount_decides.MARK not in alone and amount_decides.ADVICE not in alone
    [both] = _findings(monkeypatch, f"{IF_ANY}\n{other}", FLOOR, cases)
    assert PAIR_ADVICE in both and amount_decides.ADVICE in both
    assert both.count(f"[{amount_decides.MARK}]: `") == 1
    assert both.expected == alone.expected


# -- the entry ------------------------------------------------------------------


@pytest.mark.parametrize(
    "words",
    [
        "excess (if any) of",
        "excess, if any, of",
        "Excess\n( if any ) of",
        ROUNDING,
        ROUNDING.replace(" the amount ", " the dollar amount in subsection (i)(1) "),
        ROUNDING.replace("nearest", "next lowest"),
    ],
)
def test_the_printed_forms(words):
    assert rr.parse(json.dumps(_entry(words, words)))


@pytest.mark.parametrize(
    "words",
    [
        "(if any)",
        "the excess (if any) of",
        "excess of",
        "if greater",
        "if the taxpayer is blind",
        "If the amount is not a multiple of $50",
        ROUNDING.replace("If the amount", "If the taxpayer is blind and the amount"),
        ROUNDING.replace("such amount", "the credit"),
        ROUNDING[:-3] + "$500",
        ROUNDING + " if the taxpayer is blind",
    ],
)
def test_other_words_are_no_such_entry(words):
    with pytest.raises(ValueError):
        rr.parse(json.dumps(_entry(words, words)))


def test_the_entry_names_no_operand():
    with pytest.raises(ValueError):
        rr.parse(json.dumps(_entry(IF_ANY, operand_words=[["base", "amount"]])))
