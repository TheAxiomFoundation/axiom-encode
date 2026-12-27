"""An entry settles words that only describe an arithmetic step.

The sentences and rules are constructed.
"""

import functools
import json

import pytest
import yaml

from axiom_encode.harness import arithmetic_step
from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.reviewed_entry_fixtures import places

CITATION = "us/regulation/99/9999/6"
MODULE = "us:regulations/99/9999/6"
WAGES, RENT = 4000, 1000
IF_ANY = "excess (if any) of"
EXCESS = (
    "(a) Award. The award is the excess (if any) of—\n"
    "(1) the wages of the worker, over\n"
    "(2) the rent of the worker."
)
GREATER = "(or, if greater, the rent)"
LEVY = f"(a) Levy. The levy is 5 percent of the wages {GREATER} of the worker."
MULTIPLE = (
    "If the amount in paragraph (a) is not a multiple of $7, such amount shall be "
    "rounded to the next lowest multiple of $7."
)
ROUNDED = f"(a) Levy. The levy is the wages of the worker.\n(b) Rounding. {MULTIPLE}"
STEPS = {
    "excess_if_any": (EXCESS, IF_ANY),
    "greater_of": (LEVY, GREATER),
    "rounding_applies": (ROUNDED, MULTIPLE),
}


def _rule(name, *formulas, quote=None, cites="(a)", dtype="Money", **changes):
    """A rule whose formula proof quotes the source once for each version."""

    source = {"corpus_citation_path": CITATION, "excerpt": quote}
    atoms = [
        {"path": f"versions[{n}].formula", "kind": "formula", "source": source}
        for n in range(len(formulas))
    ]
    return {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "period": "Year",
        "dtype": dtype,
        "source": ", ".join(f"99 CFR 9999.6{cite}" for cite in cites.split()),
        **({"metadata": {"proof": {"atoms": atoms}}} if quote else {}),
        "versions": [
            {"effective_from": f"{2026 - n}-01-01", "formula": formula}
            for n, formula in enumerate(formulas)
        ],
        **changes,
    }


def _entry(step, **changes):
    text, words = STEPS[step]
    text = changes.pop("source", text)
    return {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(text),
        "physical_start": text.index(words),
        "text": words,
        "reading": "arithmetic_step",
        "step": step,
        "reason": "The step itself answers the condition word.",
        "not_examined": ["The amounts themselves."],
        "reviewer_must_verify": list(arithmetic_step.FORMS[step].questions),
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
        **changes,
    }


def _issues(monkeypatch, text, rules, *entries):
    parsed = rr.parse("\n".join(map(json.dumps, entries)))
    monkeypatch.setattr(rr, "load", lambda: parsed)
    verification = {"source_verification": {"corpus_citation_path": CITATION}}
    module = {"format": "rulespec/v1", "module": verification, "rules": rules}
    case = {
        "name": "one_worker",
        "period": {
            "period_kind": "tax_year",
            "start": "2026-01-01",
            "end": "2026-12-31",
        },
        "input": {f"{MODULE}#input.wages": WAGES, f"{MODULE}#input.rent": RENT},
        "output": {f"{MODULE}#{rule['name']}": 1 for rule in rules},
    }
    return sc.analyze_complete_source_unit(
        yaml.safe_dump(module, sort_keys=False),
        text,
        corpus_citation_path=CITATION,
        test_cases=[case],
        extract_numeric_occurrences=functools.partial(
            vp.extract_typed_numeric_inventory_occurrences_from_text, profile="en-US"
        ),
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues


def _pairs(issues):
    pair = sc.CHECK_TESTS_EXCEPTION_PAIR_MISSING.id
    return [issue for issue in issues if getattr(issue, "check", None) == pair]


def _settled(monkeypatch, step, rules):
    """Whether the entry takes the pair away; else every finding is the one before."""

    text = STEPS[step][0]
    before = _issues(monkeypatch, text, rules)
    after = _issues(monkeypatch, text, rules, _entry(step))
    assert len(_pairs(before)) == 1
    if after == before:
        return False
    assert after == tuple(issue for issue in before if issue not in _pairs(before))
    return True


def _award(*formulas, name="award", **changes):
    return _rule(name, *formulas, **{"quote": EXCESS[11:], **changes})


def _levy(*formulas):
    return _rule("levy", *formulas, quote=LEVY[10:])


def _rounded(*formulas, **changes):
    settings = {"quote": MULTIPLE, "cites": "(b)", **changes}
    return [_rule("levy", "wages"), _rule("rounded_levy", *formulas, **settings)]


FIRST, SECOND = zip(*(form.questions for form in arithmetic_step.FORMS.values()))
DIFFERENCE = "max(0, wages - rent)"
LARGER = "0.05 * max(wages, rent)"
DOWN = "floor(levy / 7) * 7"


# -- the right step -----------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "rules"),
    [
        ("excess_if_any", [_award(DIFFERENCE)]),
        ("excess_if_any", [_award("max(wages - rent, 0)")]),
        ("excess_if_any", [_award(DIFFERENCE, "max(0, wages - 2 * rent)")]),
        ("greater_of", [_levy(LARGER)]),
        ("greater_of", [_levy("max(rent, wages) * 0.05")]),
        ("rounding_applies", _rounded(DOWN)),
        ("rounding_applies", _rounded("floor((levy + rent) / 7) * 7")),
    ],
)
def test_the_step_in_the_formula_meets_the_entry(monkeypatch, step, rules):
    assert _settled(monkeypatch, step, rules)


def test_the_step_may_stand_in_a_rule_that_the_amount_reads(monkeypatch):
    helper = _award(DIFFERENCE, name="excess")
    total = _rule("award", "excess + 0", cites="(a)")
    assert _settled(monkeypatch, "excess_if_any", [helper, total])


def test_the_rule_with_the_step_may_read_the_other_amounts(monkeypatch):
    part = _rule("counted_wages", "wages", cites="(a)(1)")
    award = _award("max(0, counted_wages - rent)")
    assert _settled(monkeypatch, "excess_if_any", [part, award])


def test_a_yes_or_no_rule_of_the_clause_is_no_amount(monkeypatch):
    fact = _rule("has_wages", "wages > 0", dtype="Judgment")
    assert _settled(monkeypatch, "excess_if_any", [_award(DIFFERENCE), fact])


# -- another formula ----------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "rules"),
    [
        *(
            ("excess_if_any", [_award(formula)])
            for formula in (
                "wages - rent",
                "min(0, wages - rent)",
                "max(1, wages - rent)",
                "max(0, wages + rent)",
                "max(0, wages)",
                "max(0, wages - wages)",
                "max(0, wages - rent, 1)",
            )
        ),
        *(
            ("greater_of", [_levy(formula)])
            for formula in (
                "0.05 * wages",
                "0.05 * rent",
                "0.05 * min(wages, rent)",
                "0.05 * (wages + rent)",
                "0.05 * max(wages, wages)",
                "0.05 * max(wages, 0)",
            )
        ),
        *(
            ("rounding_applies", _rounded(formula))
            for formula in (
                "levy",
                "ceil(levy / 7) * 7",
                "floor(levy / 7 + 0.5) * 7",
                "floor(levy / 7)",
                "floor(levy / 7) * 14",
                "floor(levy / 7) + 7",
                "floor(levy * 7) * 7",
                "floor(7 / 7) * 7",
            )
        ),
    ],
)
def test_another_formula_keeps_the_pair(monkeypatch, step, rules):
    assert not _settled(monkeypatch, step, rules)


@pytest.mark.parametrize(
    ("step", "rules"),
    [
        ("excess_if_any", [_award(DIFFERENCE, "wages - rent")]),
        ("greater_of", [_levy(LARGER, "0.05 * wages")]),
        ("rounding_applies", _rounded(DOWN, "levy")),
    ],
)
def test_each_version_has_the_step(monkeypatch, step, rules):
    assert not _settled(monkeypatch, step, rules)


# -- which rule ---------------------------------------------------------------


def test_a_rule_that_quotes_the_words_has_the_step(monkeypatch):
    award = _award(DIFFERENCE, quote="the wages of the worker, over")
    assert not _settled(monkeypatch, "excess_if_any", [award])
    second = _award("award + rent", name="second_award")
    assert not _settled(monkeypatch, "excess_if_any", [_award(DIFFERENCE), second])


def test_the_quote_is_from_the_source_of_the_entry(monkeypatch):
    award = _award(DIFFERENCE)
    [atom] = award["metadata"]["proof"]["atoms"]
    atom["source"]["corpus_citation_path"] = "us/regulation/99/9999/7"
    assert not _settled(monkeypatch, "excess_if_any", [award])


@pytest.mark.parametrize("cites", ["(a)", "(a)(1)"])
def test_every_other_amount_of_the_clause_is_tied_to_the_rule(monkeypatch, cites):
    helper = _award(DIFFERENCE, name="excess")
    award = _rule("award", "wages - rent", cites=cites)
    assert not _settled(monkeypatch, "excess_if_any", [helper, award])


def test_a_rule_of_another_paragraph_does_not_count(monkeypatch):
    text = f"{EXCESS}\n(b) Bonus. The bonus is the wages of the worker."
    monkeypatch.setitem(STEPS, "excess_if_any", (text, IF_ANY))
    bonus = _rule("bonus", "wages", cites="(b)")
    assert _settled(monkeypatch, "excess_if_any", [_award(DIFFERENCE), bonus])
    award = _rule("award", "wages - rent")
    bonus = _award(DIFFERENCE, name="bonus", cites="(b)")
    assert not _settled(monkeypatch, "excess_if_any", [award, bonus])


# -- the other conditions -----------------------------------------------------


@pytest.mark.parametrize("words", [" if the worker is blind", " unless it is waived"])
def test_another_condition_of_the_clause_keeps_its_pair(monkeypatch, words):
    text = f"(a) Award. The award is the excess (if any) of the wages over the rent{words}."
    monkeypatch.setitem(STEPS, "excess_if_any", (text, IF_ANY))
    award = _award(DIFFERENCE, quote=text[11:])
    assert not _settled(monkeypatch, "excess_if_any", [award])


def test_an_entry_settles_its_own_place(monkeypatch):
    text = (
        f"{EXCESS}\n(b) Bonus. The bonus is the excess (if any) of $90 over the rent."
    )
    award = _award(DIFFERENCE)
    [finding] = _pairs(
        _issues(monkeypatch, text, [award], _entry("excess_if_any", source=text))
    )
    assert "paragraph (b)" in finding and "paragraph (a)" not in finding
    [finding] = _pairs(_issues(monkeypatch, text, [award], _entry("excess_if_any")))
    assert "paragraph (b)" in finding and "paragraph (a)" in finding


def test_two_places_of_a_clause_need_two_entries(monkeypatch):
    text = (
        f"(a) Award. The award is the excess (if any) of $500 over the wages {GREATER}."
    )
    entries = []
    for step, words in (("excess_if_any", IF_ANY), ("greater_of", GREATER)):
        monkeypatch.setitem(STEPS, step, (text, words))
        entries.append(_entry(step))
    award = _award("max(0, 500 - max(wages, rent))", quote=text[11:])
    for chosen, left in (((0,), 1), ((1,), 1), ((0, 1), 0)):
        issues = _issues(monkeypatch, text, [award], *(entries[n] for n in chosen))
        assert len(_pairs(issues)) == left


# -- the entry ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "words"),
    [
        ("greater_of", "(or, if greater, the adjusted rent of the worker)"),
        (
            "rounding_applies",
            "If any amount is not a multiple of $10, such amount shall be rounded to "
            "the next lowest multiple of $10.",
        ),
        (
            "rounding_applies",
            "If the dollar amount in subsection (c)(2), after being increased under "
            "paragraph (1), is not a multiple of $20, such amount shall be rounded to "
            "the next lowest multiple of $20.",
        ),
    ],
)
def test_the_printed_forms(step, words):
    assert rr.parse(json.dumps(_entry(step, text=words)))


@pytest.mark.parametrize(
    ("step", "words"),
    [
        ("excess_if_any", "(if any)"),
        ("excess_if_any", "the excess (if any) of"),
        ("excess_if_any", "excess of"),
        ("excess_if_any", GREATER),
        ("greater_of", "(or, if less, the rent)"),
        ("greater_of", "(or, if greater, the rent) of"),
        ("greater_of", "(or, if greater, the rent if the worker is blind)"),
        ("greater_of", "(or, if greater, the rent or the wages)"),
        ("greater_of", "(or, if greater, the rent, reduced by $5)"),
        ("rounding_applies", MULTIPLE[:-1]),
        ("rounding_applies", MULTIPLE.replace("next lowest", "nearest")),
        ("rounding_applies", MULTIPLE.replace("multiple of $7.", "multiple of $9.")),
        ("rounding_applies", MULTIPLE.replace("If the amount", "If the worker's age")),
        ("rounding_applies", MULTIPLE.replace("is not", "is blind and is not")),
    ],
)
def test_other_words_are_no_entry(step, words):
    with pytest.raises((ValueError, RuntimeError)):
        rr.parse(json.dumps(_entry(step, text=words)))


@pytest.mark.parametrize("step", list(STEPS))
@pytest.mark.parametrize(
    "changes",
    [
        {"step": "another_step"},
        {"step": ["excess_if_any"]},
        {"reviewer_must_verify": ["Is the amount right?"]},
        {"reviewer_must_verify": list(FIRST)},
        {"reviewer_must_verify": list(SECOND)},
        {"operand_words": [["blue", "gain"]]},
        {"pairs": ["heating/cooling"]},
    ],
)
def test_an_entry_names_its_form_and_asks_the_form_s_questions(step, changes):
    entry = _entry(step)
    more = [*entry["reviewer_must_verify"], "Is the rent the one that was paid?"]
    assert rr.parse(json.dumps({**entry, "reviewer_must_verify": more}))
    with pytest.raises((ValueError, RuntimeError)):
        rr.parse(json.dumps({**entry, **changes}))


@pytest.mark.parametrize("step", list(STEPS))
def test_the_reviewer_reads_the_form_and_its_questions(monkeypatch, step):
    parsed = rr.parse(json.dumps(_entry(step)))
    monkeypatch.setattr(rr, "load", lambda: parsed)
    [place] = places(rr.for_the_reviewer(CITATION, STEPS[step][0]))
    assert place["step"] == step
    assert place["reviewer_must_verify"] == list(arithmetic_step.FORMS[step].questions)


def test_the_list_has_no_entry_of_this_kind_yet():
    assert not [row for row in rr.load() if row["reading"] == "arithmetic_step"]
