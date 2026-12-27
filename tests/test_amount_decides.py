"""An entry settles condition words that an amount decides by itself.

The sentences and rules are constructed.
"""

import functools
import hashlib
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
    "next lowest multiple of $50"
)
ROUNDED = f"(a) Threshold. The amount is the wages of the taxpayer.\n(b) Rounding. {ROUNDING}."
EXCESS = "base_amount - reduction_rate * wages"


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
            "Is the first amount the $500, and the second the 5 percent of the wages?",
            *getattr(amount_decides.form(words), "questions", ()),
        ],
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
        **changes,
    }


def _issues(monkeypatch, text, rules, cases, *entries):
    parsed = rr.parse("\n".join(map(json.dumps, entries)))
    monkeypatch.setattr(rr, "load", lambda: parsed)
    return sc.analyze_complete_source_unit(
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
    ).issues


def _findings(*arguments):
    return [
        issue
        for issue in _issues(*arguments)
        if getattr(issue, "check", None) == sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    ]


FLOOR = _rule("credit", f"max(0, {EXCESS})")
BLIND = "The bonus is $90 if the taxpayer is blind."


def test_an_excess_asserted_at_zero_and_above_meets_the_entry(monkeypatch):
    cases = _cases(credit=_floored)
    assert len(_findings(monkeypatch, IF_ANY, FLOOR, cases)) == 1
    assert _findings(monkeypatch, IF_ANY, FLOOR, cases, _entry(IF_ANY)) == []


def _other_module(cases):
    """The case at zero asserts the credit of another module."""

    for case in cases:
        if 0 in case["output"].values():
            case["output"] = {"us:regulations/99/9999/7#credit": 0}
    return cases


def _year_before(cases):
    """The cases above zero stand in the year before."""

    for case in cases:
        if 0 not in case["output"].values():
            case["period"].update(start="2025-01-01", end="2025-12-31")
    return cases


@pytest.mark.parametrize(
    ("rules", "cases"),
    [
        pytest.param(FLOOR, _cases((0, 4000), credit=_floored), id="none-at-zero"),
        pytest.param(FLOOR, _cases((10000, 20000), credit=_floored), id="none-above"),
        pytest.param(
            FLOOR, _other_module(_cases(credit=_floored)), id="another-module"
        ),
        pytest.param(
            _rule("credit", *[f"max(0, {EXCESS})"] * 2),
            _year_before(_cases(credit=_floored)),
            id="two-versions",
        ),
        pytest.param(
            FLOOR + _rule("other", "max(0, wages)", paths="(b)"),
            _cases((0, 4000), credit=_floored, other=lambda wages: wages),
            id="the-rule-of-another-paragraph",
        ),
        pytest.param(
            _rule("credit", f"max(1, {EXCESS})") + _rule("other", f"min(0, {EXCESS})"),
            _cases(
                credit=lambda wages: max(1, _raw(wages)),
                other=lambda wages: min(0, _raw(wages)),
            ),
            id="two-rules-for-the-two-sides",
        ),
    ],
)
def test_without_both_cases_the_finding_stays_and_names_them(monkeypatch, rules, cases):
    [before] = _findings(monkeypatch, IF_ANY, rules, cases)
    [finding] = _findings(monkeypatch, IF_ANY, rules, cases, _entry(IF_ANY))
    assert finding.startswith(before)
    assert "a reviewed entry for `excess (if any) of`" in finding[len(before) :]
    assert "in one case at 0 and in another above 0" in finding[len(before) :]


GREATER = "(or, if greater, the income)"
TWO_AMOUNTS = (
    f"(a) Credit. The credit is the excess (if any) of $500 over the wages {GREATER}."
)


def _income_cases(*pairs):
    """Cases for pairs of wages and income: $500 less the greater one, or zero."""

    listed = []
    for wages, income in pairs:
        [case] = _cases((wages,), credit=lambda w, i=income: max(0, 500 - max(w, i)))
        case["input"][f"{MODULE}#input.income"] = income
        listed.append(case)
    return listed


def test_each_of_two_places_needs_its_own_entry(monkeypatch):
    rule = _rule("credit", "max(0, base_amount - max(wages, income))")
    cases = _income_cases((100, 50), (100, 200), (100, 900))
    excess, greater = _entry(TWO_AMOUNTS), _entry(TWO_AMOUNTS, GREATER)
    for entries, open_places in (
        ((), 1),
        ((excess,), 1),
        ((greater,), 1),
        ((excess, greater), 0),
    ):
        found = _findings(monkeypatch, TWO_AMOUNTS, rule, cases, *entries)
        assert len(found) == open_places


@pytest.mark.parametrize(
    "pairs", [((100, 50),), ((100, 50), (50, 100)), ((600, 50), (50, 700))]
)
def test_the_greater_amount_needs_two_different_results(monkeypatch, pairs):
    text = f"(a) Credit. The credit is $500 less the wages {GREATER}."
    rule = _rule("credit", "max(0, base_amount - max(wages, income))")
    greater = _entry(text, GREATER)
    [finding] = _findings(monkeypatch, text, rule, _income_cases(*pairs), greater)
    assert "in two cases at different values" in finding
    cases = _income_cases(*pairs, (300, 50))
    assert _findings(monkeypatch, text, rule, cases, greater) == []


def test_one_year_with_both_cases_is_enough(monkeypatch):
    rules = _rule("credit", *[f"max(0, {EXCESS})"] * 2)
    cases = _cases(credit=_floored)
    assert _findings(monkeypatch, IF_ANY, rules, cases, _entry(IF_ANY)) == []


def test_the_advice_stands_only_on_a_finding_about_these_words(monkeypatch):
    # (a) has no case at zero, so its entry isn't met and (a) is listed.
    text = f"{IF_ANY}\n(b) Bonus. {BLIND}"
    cases = _cases((0, 4000), credit=_floored)
    [finding] = _findings(monkeypatch, text, FLOOR, cases, _entry(text))
    assert finding.count("In paragraph (a) of") == 1
    issue = sc.retype(finding, finding.split("In paragraph (a) of")[0])
    failures = [(sc._branch_citation(CITATION, _clause(text, "(b)")), _entry(text))]
    issues = [issue]
    rr.explain(issues, failures)
    assert issues == [issue]


def _clause(text, label):
    return next(
        branch
        for branch in sc.recognize_source_structure(text, corpus_citation_path=CITATION)
        if branch.text.startswith(label)
    )


# -- the finding without an entry -------------------------------------------------


@pytest.mark.parametrize(
    ("text", "digest"),
    [
        (IF_ANY, "73acda335b77a45cd497eeadc80cbc05fa6289b43ca3eabe0f21faee1571f36c"),
        (ROUNDED, "1a322c4be3dcb4d20bd1a758e501d6448b3bb280bdeb3e9b885e989210fdf199"),
    ],
)
def test_without_an_entry_the_finding_is_main_s(monkeypatch, text, digest):
    """Text, expectation and fingerprint, at main 8464d3f2e."""

    [finding] = _findings(monkeypatch, text, FLOOR, _cases(credit=_floored))
    whole = "\n".join((finding, finding.expected, finding.fingerprint))
    assert hashlib.sha256(whole.encode()).hexdigest() == digest


# -- the other conditions ---------------------------------------------------------


@pytest.mark.parametrize(
    "sentence",
    [
        "The credit is the excess (if any) of $500 over the wages (or, if greater, the "
        "income).",
        "The credit is subject to prior approval for the excess (if any) of $500 over "
        "the wages.",
        "The credit is the excess (if any) of $500 over the wages, if the taxpayer is "
        "blind.",
        "Unless the taxpayer is blind, the credit is the excess (if any) of $500 over "
        "the wages.",
    ],
)
def test_another_condition_of_the_clause_stays(monkeypatch, sentence):
    text, cases = f"(a) Credit. {sentence}", _cases(credit=_floored)
    before = _findings(monkeypatch, text, FLOOR, cases)
    after = _findings(monkeypatch, text, FLOOR, cases, _entry(text))
    assert len(before) == len(after) == 1


def test_a_second_condition_is_met_by_its_own_pair(monkeypatch):
    text = (
        "(a) Credit. The credit is the excess (if any) of $500 over the wages, and if "
        "the taxpayer is blind the credit is zero."
    )
    rule = _rule("credit", f"if taxpayer_is_blind: 0 else: max(0, {EXCESS})")
    cases = _cases(credit=_floored)
    for case in cases:
        case["input"][f"{MODULE}#input.taxpayer_is_blind"] = False
    [finding] = _findings(monkeypatch, text, rule, cases, _entry(text))
    assert "`if the taxpayer is blind" in finding
    [blind] = _cases((4000,), credit=lambda wages: 0)
    blind["input"][f"{MODULE}#input.taxpayer_is_blind"] = True
    assert len(_findings(monkeypatch, text, rule, [*cases, blind])) == 1
    assert _findings(monkeypatch, text, rule, [*cases, blind], _entry(text)) == []


def test_a_condition_word_of_the_united_kingdom_stays():
    text = (
        "The award of someone who is not a person to whom section 3 applies is the "
        "excess (if any) of £90 over the wages."
    )
    branch = types.SimpleNamespace(start=0, end=len(text), text=text)
    assert not rr.needs_pair(branch, text, [_entry(text)])
    with sc._condition_cue_scope("uk/regulation/99/9999/6"):
        assert rr.needs_pair(branch, text, [_entry(text)])


def test_an_entry_changes_nothing_in_another_clause():
    first = "Someone who is not a person who works is treated as if married."
    text = f"{first} The award is the excess (if any) of £90 over the wages."
    branch = types.SimpleNamespace(start=0, end=len(first), text=first)
    as_if = {**_entry(text, "as if married", reading="hypothetical")}
    with sc._condition_cue_scope("uk/regulation/99/9999/6"):
        alone = rr.needs_pair(branch, text, [as_if])
        assert rr.needs_pair(branch, text, [as_if, _entry(text)]) is alone


def test_an_entry_settles_its_own_place_and_text_only(monkeypatch):
    text = (
        f"{IF_ANY}\n(b) Bonus. The bonus is the excess (if any) of $90 over the wages."
    )
    cases = _cases(credit=_floored)
    [finding] = _findings(monkeypatch, text, FLOOR, cases, _entry(text))
    assert "paragraph (b)" in finding and "paragraph (a)" not in finding
    [finding] = _findings(monkeypatch, text, FLOOR, cases, _entry(IF_ANY))
    assert "paragraph (b)" in finding and "paragraph (a)" in finding


# -- a rounding -------------------------------------------------------------------


AMOUNT = _rule("amount", "wages", paths="(a)")


def _rounding_cases():
    return _cases((100, 110, 130), amount=float, rounded=lambda w: w // 50 * 50)


def test_a_rounding_needs_no_pair_with_its_entry(monkeypatch):
    rules = AMOUNT + _rule("rounded", "floor(amount / 50) * 50", paths="(b)")
    assert [w // 50 * 50 for w in (100, 110, 130)] == [100, 100, 100]
    entry = _entry(ROUNDED, ROUNDING)
    assert len(_findings(monkeypatch, ROUNDED, rules, _rounding_cases())) == 1
    assert _findings(monkeypatch, ROUNDED, rules, _rounding_cases(), entry) == []


def test_a_rounding_without_a_rule_keeps_every_other_finding(monkeypatch):
    cases = _cases((100, 130), amount=float)
    before = _issues(monkeypatch, ROUNDED, AMOUNT, cases)
    after = _issues(monkeypatch, ROUNDED, AMOUNT, cases, _entry(ROUNDED, ROUNDING))
    pair = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    assert after == tuple(i for i in before if getattr(i, "check", None) != pair)
    assert any("(b)" in issue for issue in after)


@pytest.mark.parametrize("rest", ["0.", ".50.", ",000.", ", but only once.", ""])
def test_a_rounding_ends_where_its_sentence_ends(monkeypatch, rest):
    text = f"(b) Rounding. {ROUNDING}"
    parsed = rr.parse(json.dumps(_entry(f"{text}{rest}", ROUNDING)))
    monkeypatch.setattr(rr, "load", lambda: parsed)
    assert rr.matching(CITATION, f"{text}{rest}") == ()
    assert rr.for_the_reviewer(CITATION, f"{text}{rest}") == ""


# -- the entry ------------------------------------------------------------------


@pytest.mark.parametrize(
    "words",
    [
        "excess (if any) of",
        "excess, if any, of",
        "Excess\n( if any ) of",
        ROUNDING,
        ROUNDING.replace(" the amount ", " the dollar amount in subsection (i)(1) "),
        ROUNDING.replace("next lowest", "nearest"),
        ROUNDING.replace("$50", "$1,000"),
        GREATER,
        "(or, if greater, the modified adjusted gross income of the taxpayer)",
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
        "EXCESS (IF ANY) OF",
        "if greater",
        "(or, if less, the income)",
        "(or, if greater, the income if the taxpayer is blind)",
        "(or, if greater, the income or the wages)",
        "(or, if greater, the income) of",
        "if the taxpayer is blind",
        "If the amount is not a multiple of $50",
        ROUNDING.replace("If the amount", "If the taxpayer is blind and the amount"),
        ROUNDING.replace("such amount", "the credit"),
        ROUNDING.replace("multiple", "MULTIPLE"),
        ROUNDING.replace("$50", "$5,,0"),
        ROUNDING[:-3] + "$500",
        ROUNDING + ".",
        ROUNDING + " if the taxpayer is blind",
    ],
)
def test_other_words_are_no_such_entry(words):
    forms = (amount_decides.EXCESS, amount_decides.GREATER, amount_decides.ROUNDING)
    asked = [question for form in forms for question in form.questions]
    with pytest.raises(ValueError):
        rr.parse(json.dumps(_entry(words, words, reviewer_must_verify=asked)))


@pytest.mark.parametrize(
    "word",
    "and are except if is not only or provided subject that unless when where which "
    "who whose without".split(),
)
def test_the_name_of_the_greater_amount_holds_no_condition(word):
    assert amount_decides.form("(or, if greater, the income of certified persons)")
    assert not amount_decides.form(f"(or, if greater, the income {word} certified)")


@pytest.mark.parametrize("words", [WORDS, GREATER, ROUNDING])
def test_an_entry_asks_every_question_of_its_form(monkeypatch, words):
    listed = _entry(words, words)
    monkeypatch.setattr(rr, "load", lambda: rr.parse(json.dumps(listed)))
    text = f"{words}."
    listed["source_text_sha256"] = rr.text_sha256(text)
    [place] = places(rr.for_the_reviewer(CITATION, text))
    assert place["reviewer_must_verify"] == listed["reviewer_must_verify"]
    for question in amount_decides.form(words).questions:
        left = [q for q in listed["reviewer_must_verify"] if q != question]
        with pytest.raises(ValueError):
            rr.parse(json.dumps({**listed, "reviewer_must_verify": left}))


def test_the_entry_names_no_operand():
    with pytest.raises(ValueError):
        rr.parse(json.dumps(_entry(IF_ANY, operand_words=[["base", "amount"]])))
