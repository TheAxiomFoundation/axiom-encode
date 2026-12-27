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
IF_ANY = "excess (if any) of"
EXCESS = (
    "(a) Award. The award is the excess (if any) of—\n"
    "(1) the wages of the worker, over\n"
    "(2) the rent of the worker."
)
GREATER = "(or, if greater, the rent)"
LEVY = f"(a) Levy. The levy is paid on the wages {GREATER} of the worker."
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
QUESTIONS = {
    "excess_if_any": [
        "Which amount is taken from which, for whom (each person, each activity or all "
        "together), and what does the page do with the excess: pay it, use it as a "
        "limit, or take it into another step?",
        "Does the file take exactly these two amounts, each whole and not already "
        "limited or netted with another, for the same people, and then use the excess "
        "just as the page says, with no step left out and none added?",
    ],
    "greater_of": [
        "Which two amounts does the page compare, and what does it work out from the "
        "greater one: from all of it, or only from the part above another amount?",
        "Does the file compare exactly these two amounts, work out from the greater "
        "one exactly what the page says, and use it nowhere else?",
    ],
    "rounding_applies": [
        "Which amount is rounded, after which steps, and how many times?",
        "Does the file round exactly this whole amount, not only the increase and not "
        "an amount already rounded, down to this multiple, and leave the result as it "
        "is?",
    ],
}


def _rule(name, *formulas, quote=None, cites="(a)", dtype="Money", **changes):
    """A rule whose formula proof quotes the source once for each version."""

    source = {"corpus_citation_path": CITATION, "excerpt": quote}
    atoms = [
        {"path": f"versions[{n}].formula", "kind": "formula", "source": source}
        for n in range(len(formulas))
    ]
    subject = {"entity": "Person", "period": "Year"}
    return {
        "name": name,
        "kind": "derived",
        **({} if changes.get("kind") == "parameter" else subject),
        "dtype": dtype,
        "source": ", ".join(f"99 CFR 9999.6{cite}" for cite in cites.split(" ")),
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
        "reviewer_must_verify": QUESTIONS[step],
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
        **changes,
    }


def _issues(monkeypatch, text, rules, *entries, top=None, **fields):
    parsed = rr.parse("\n".join(map(json.dumps, entries)))
    monkeypatch.setattr(rr, "load", lambda: parsed)
    verification = {"source_verification": {"corpus_citation_path": CITATION}}
    module = {"format": "rulespec/v1", "module": {**verification, **fields}}
    module |= {**(top or {}), "rules": rules}
    case = {
        "name": "one_worker",
        "period": {
            "period_kind": "tax_year",
            "start": "2026-01-01",
            "end": "2026-12-31",
        },
        "input": {f"{MODULE}#input.wages": 4000, f"{MODULE}#input.rent": 1000},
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


def _add_a_second_paragraph(monkeypatch):
    text = f"{EXCESS}\n(b) Bonus. The bonus is the wages of the worker."
    monkeypatch.setitem(STEPS, "excess_if_any", (text, IF_ANY))


def _settled(monkeypatch, step, rules):
    """Whether the entry takes the pair away; else every finding stays as it is."""

    text = STEPS[step][0]
    before = _issues(monkeypatch, text, rules)
    after = _issues(monkeypatch, text, rules, _entry(step))
    [pair] = _pairs(before)
    if not _pairs(after):
        assert after == tuple(issue for issue in before if issue != pair)
        return True
    assert after == before
    return False


def _does_nothing(monkeypatch, text, words, step, rules):
    """The entry for these words leaves every finding as it is, and one is on a pair."""

    monkeypatch.setitem(STEPS, step, (text, words))
    before = _issues(monkeypatch, text, rules)
    return len(_pairs(before)) == 1 and before == _issues(
        monkeypatch, text, rules, _entry(step)
    )


DIFFERENCE = "max(0, wages - rent)"


def _award(*formulas, name="award", **changes):
    return _rule(name, *formulas, **{"quote": EXCESS[11:], **changes})


def _quoted_as_quote(rule):
    """The rule with its passage under `quote`, the other name of the field."""

    for atom in rule["metadata"]["proof"]["atoms"]:
        atom["source"]["quote"] = atom["source"].pop("excerpt")
    return rule


def _levied(*formulas, **changes):
    return [_rule("levied_amount", *formulas, **{"quote": LEVY[10:], **changes})]


def _rounded(*formulas, **changes):
    settings = {"quote": MULTIPLE, "cites": "(b)", **changes}
    return [
        _rule("levy", "wages"),
        _rule("unit", "7", kind="parameter", cites="(b)", quote="multiple of $7."),
        _rule("rounded_levy", *formulas, **settings),
    ]


DOWN = "floor(levy / unit) * unit"


# -- the right step -----------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "rules"),
    [
        ("excess_if_any", [_award(DIFFERENCE)]),
        ("excess_if_any", [_award("max(wages - rent, 0)")]),
        ("excess_if_any", [_quoted_as_quote(_award(DIFFERENCE))]),
        ("greater_of", _levied("max(wages, rent)")),
        ("greater_of", _levied("max(rent, wages)")),
        ("rounding_applies", _rounded(DOWN)),
    ],
)
def test_the_step_alone_meets_the_entry(monkeypatch, step, rules):
    assert _settled(monkeypatch, step, rules)


@pytest.mark.parametrize(
    "others",
    [
        [_rule("award", "excess + 0")],
        [_rule("half", "excess / 2"), _rule("award", "half", cites="(a)(1)")],
        [_rule("wages", "gross_wages", cites="(a)(1)")],
        [_rule("has_wages", "wages > 0", dtype="Judgment")],
        [_rule("fee", "15", kind="parameter")],
        [_rule("table", kind="parameter", versions=[{"values": {"1": 15}}])],
        [{"name": "relatives", "kind": "data_relation", "arity": 2}],
    ],
)
def test_other_rules_of_the_clause_beside_the_step(monkeypatch, others):
    step = _award(DIFFERENCE, name="excess")
    assert _settled(monkeypatch, "excess_if_any", [step, *others])


# -- another formula ----------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "formula"),
    [
        *(
            ("excess_if_any", formula)
            for formula in (
                "wages - rent",
                "min(0, wages - rent)",
                "max(1, wages - rent)",
                "max(0, wages + rent)",
                "max(0, wages)",
                "max(0, wages - wages)",
                "max(0, wages - rent, 1)",
                "max(0, wages - rent - 1)",
                "max(0, wages - rent) * 2",
                "max(0, wages - rent) + 50",
                "0 * max(0, wages - rent)",
                "if rent > 0: max(0, wages - rent) else: wages",
                "max(0, other/wages - rent)",
                "max(0, person.wages - rent)",
                "max(0, wages - rent) # the excess",
                '"""the excess""" max(0, wages - rent)',
                "max(0, wages # paid\r - rent)",
                "max(0,\nwages - rent)",
                "max(0, Wages - rent)",
                "max(0, wages - true)",
                "max(0, wages - 1000)",
                "max(minimum, wages - rent)",
                "max(wages - rent, minimum)",
                "max(00, wages - rent)",
                "max(0, wages - not)",
                "max( 0, wages - rent )",
                "max(0,wages-rent)",
            )
        ),
        *(
            ("greater_of", formula)
            for formula in (
                "wages",
                "min(wages, rent)",
                "wages + rent",
                "max(wages, wages)",
                "max(wages, 0)",
                "max(wages, rent, 0)",
                "0.05 * max(wages, rent)",
                "max(wages, rent - 1)",
                "max(wages, other/rent)",
            )
        ),
        *(
            ("rounding_applies", formula)
            for formula in (
                "levy",
                "ceil(levy / unit) * unit",
                "floor(levy / unit + 0.5) * unit",
                "floor(levy / unit)",
                "floor(levy / unit) * levy",
                "floor(levy / unit) + unit",
                "floor(levy * unit) * unit",
                "floor(levy/unit) * unit",
                "floor(levy/ unit) * unit",
                "floor(levy /unit) * unit",
                "floor(levy / unit)*unit",
                "floor(levy / 7) * 7",
                "floor(unit / unit) * unit",
                "unit * floor(levy / unit)",
            )
        ),
    ],
)
def test_another_formula_keeps_the_pair(monkeypatch, step, formula):
    rules = {
        "excess_if_any": lambda: [_award(formula)],
        "greater_of": lambda: _levied(formula),
        "rounding_applies": lambda: _rounded(formula),
    }[step]()
    assert not _settled(monkeypatch, step, rules)


# -- which rule ---------------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "rules"),
    [
        ("excess_if_any", [_award(DIFFERENCE, DIFFERENCE)]),
        ("greater_of", _levied("max(wages, rent)", "max(wages, rent)")),
        ("rounding_applies", _rounded(DOWN, "levy")),
    ],
)
def test_the_step_has_one_version(monkeypatch, step, rules):
    assert not _settled(monkeypatch, step, rules)


@pytest.mark.parametrize(
    "changes",
    [
        {"quote": "the wages of the worker, over"},
        {"quote": "excess (if any"},
        {"dtype": "Judgment"},
        {"cites": "(b)"},
        {"cites": "(a)(1)"},
        {"versions": [{"effective_from": "2026-01-01", "values": {"1": DIFFERENCE}}]},
        {
            "versions": [
                {"effective_from": "2026-01-01", "formula": DIFFERENCE, "values": {}}
            ]
        },
    ],
)
def test_the_rule_with_the_step_quotes_the_words_and_gives_an_amount(
    monkeypatch, changes
):
    _add_a_second_paragraph(monkeypatch)
    assert _settled(monkeypatch, "excess_if_any", [_award(DIFFERENCE)])
    assert not _settled(monkeypatch, "excess_if_any", [_award(DIFFERENCE, **changes)])


@pytest.mark.parametrize(
    "change",
    [
        {"corpus_citation_path": "us/regulation/99/9999/7"},
        {"corpus_citation_path": "us/regulation/99/9999"},
    ],
)
def test_the_quote_is_from_the_source_of_the_entry(monkeypatch, change):
    award = _award(DIFFERENCE)
    award["metadata"]["proof"]["atoms"][0]["source"].update(change)
    assert not _settled(monkeypatch, "excess_if_any", [award])


@pytest.mark.parametrize(
    "changes",
    [{"kind": "derived_relation"}, {"dtype": "Bool"}, {"dtype": "money"}],
)
def test_the_step_is_a_derived_amount_of_money(monkeypatch, changes):
    award = _award(DIFFERENCE, **changes)
    assert not _settled(monkeypatch, "excess_if_any", [award])


def test_a_parameter_is_no_step(monkeypatch):
    rules = [_award(DIFFERENCE, name="excess", kind="parameter")]
    rules.append(_rule("award", "excess"))
    assert not _settled(monkeypatch, "excess_if_any", rules)


def test_the_quote_belongs_to_the_formula(monkeypatch):
    award = _award(DIFFERENCE)
    award["metadata"]["proof"]["atoms"][0]["path"] = "description"
    assert not _settled(monkeypatch, "excess_if_any", [award])


TWICE = (
    f"(a) Levy. The levy is paid on the wages {GREATER} of the worker.\n"
    f"(b) Fee. The fee is paid on the tips {GREATER} of the worker."
)


@pytest.mark.parametrize(
    ("quote", "settled"),
    [
        (f"the wages {GREATER}", True),
        (f"the tips {GREATER}", False),
        (GREATER, False),
        (f"{GREATER} of the worker.", False),
    ],
)
def test_the_quote_stands_once_and_covers_the_words(monkeypatch, quote, settled):
    monkeypatch.setitem(STEPS, "greater_of", (TWICE, GREATER))
    base = _rule("base", "max(wages, rent)", quote=quote, cites="(a) (b)")
    before = _issues(monkeypatch, TWICE, [base])
    after = _issues(monkeypatch, TWICE, [base], _entry("greater_of"))
    clause = f"paragraph (a) of {CITATION} ["
    assert clause in _pairs(before)[0]
    assert (clause not in _pairs(after)[0]) is settled


@pytest.mark.parametrize(
    "other",
    [
        _award("award + rent", name="second_award"),
        _award(DIFFERENCE, name="second_award"),
        _award("15", name="fee", kind="parameter"),
        _award("wages > rent", name="has_excess", dtype="Judgment"),
        _quoted_as_quote(_award("wages - rent", name="bare_award")),
        # A part of the words, in a rule that isn't tied to the step.
        _award("15", name="fee", kind="parameter", quote="the excess (if any"),
        _award("bonus", name="bonus_paid", quote="(if any) of—", cites="(b)"),
    ],
)
def test_no_other_rule_quotes_the_words(monkeypatch, other):
    _add_a_second_paragraph(monkeypatch)
    assert not _settled(monkeypatch, "excess_if_any", [_award(DIFFERENCE), other])


@pytest.mark.parametrize(
    ("path", "quote", "settled"),
    [
        # Quotes of the text above begin before the unit's words or end after them.
        ("us/regulation/99/9999", f"§ 9999.6 Awards. {EXCESS[:48]}", False),
        ("us/regulation/99/9999", f"{EXCESS[4:]} § 9999.7 Fees.", False),
        ("us/regulation/99/9999/6", f"§ 9999.6 Awards. {EXCESS}", False),
        (None, f"§ 9999.6 Awards. {EXCESS}", False),
        ("us/regulation/99/9999", f"§ 9999.6 Awards. {EXCESS[:42]}", False),
        ("us/regulation/99/9999", f"{EXCESS[41:]} § 9999.7 Fees.", False),
        ("us/regulation/99/9999", "§ 9999.6 Awards. (a) Award.", True),
        # It ends with the letter that the words begin with.
        ("us/regulation/99/9999", "§ 9999.6 Awards. (a) Award. The award is the", True),
        # The same words in another law.
        ("us/regulation/99/9998", f"§ 9998.1 Fees. The fee is the {IF_ANY}", True),
    ],
)
@pytest.mark.parametrize("field", [lambda rule: rule, _quoted_as_quote])
def test_a_quote_beyond_the_unit_counts(monkeypatch, path, quote, settled, field):
    other = field(_award("bonus", name="paid", quote=quote, cites="(b)"))
    source = other["metadata"]["proof"]["atoms"][0]["source"]
    source["corpus_citation_path"] = path
    if path is None:
        del source["corpus_citation_path"]
    rules = [_award(DIFFERENCE), other]
    assert _settled(monkeypatch, "excess_if_any", rules) is settled


@pytest.mark.parametrize("field", [lambda rule: rule, _quoted_as_quote])
def test_an_amount_that_quotes_the_clause_belongs_to_it(monkeypatch, field):
    _add_a_second_paragraph(monkeypatch)
    for quote, settled in (("the wages of the worker, over", False), (None, True)):
        other = _rule("other", "wages - rent", quote=quote, cites="(b)")
        rules = [_award(DIFFERENCE), field(other) if quote else other]
        assert _settled(monkeypatch, "excess_if_any", rules) is settled
    # A parameter works nothing out.
    quote = "the wages of the worker, over"
    fee = _rule("fee", "15", kind="parameter", quote=quote, cites="(b)")
    assert _settled(monkeypatch, "excess_if_any", [_award(DIFFERENCE), field(fee)])


def test_a_rule_name_stands_once(monkeypatch):
    rules = [_award("wages"), _award(DIFFERENCE)]
    assert not _settled(monkeypatch, "excess_if_any", rules)


def test_a_rule_of_another_paragraph_does_not_count(monkeypatch):
    _add_a_second_paragraph(monkeypatch)
    bonus = _rule("bonus", "wages", cites="(b)")
    assert _settled(monkeypatch, "excess_if_any", [_award(DIFFERENCE), bonus])


# -- the way between the step and the other amounts ---------------------------


@pytest.mark.parametrize("cites", ["(a)", "(a)(1)"])
@pytest.mark.parametrize(
    "formula",
    [
        "wages - rent",
        "wages - rent # excess",
        '"""excess""" wages - rent',
        'if kind == "excess": wages else: rent',
        "wages - other/excess",
        "wages - excess/other",
        "wages - worker.excess",
        "wages - excess.rent",
        "excess(wages)",
        "match wages: excess => rent",
        "total(wages, excess=rent)",
    ],
)
def test_every_other_amount_is_tied_to_the_step(monkeypatch, formula, cites):
    step = _award(DIFFERENCE, name="excess")
    award = _rule("award", formula, cites=cites)
    assert not _settled(monkeypatch, "excess_if_any", [step, award])


def _way(**changed):
    """The step, and a total of the clause that reads it through two other rules.

    The step reads the wages, a rule of the clause too. A change replaces the versions of
    the rule that it names.
    """

    rules = [
        _rule("wages", "gross_wages", cites="(a)(1)"),
        _award(DIFFERENCE, name="excess"),
        _rule("half", "excess / 2", cites="(b)"),
        _rule("rest", "half - 1", cites="(b)"),
        _rule("award", "rest"),
    ]
    for rule in rules:
        rule["versions"] = changed.get(rule["name"], rule["versions"])
    return rules


def _version(formula, first="2026-01-01", **more):
    return {"effective_from": first, "formula": formula, **more}


ON_THE_WAY = {
    "wages": "gross_wages",
    "excess": DIFFERENCE,
    "half": "excess / 2",
    "rest": "half - 1",
    "award": "rest",
}


def test_a_way_can_have_three_rules(monkeypatch):
    _add_a_second_paragraph(monkeypatch)
    assert _settled(monkeypatch, "excess_if_any", _way())
    cut = _way(half=[_version("wages / 2")])
    assert not _settled(monkeypatch, "excess_if_any", cut)


@pytest.mark.parametrize("name", ON_THE_WAY)
def test_every_rule_on_the_way_holds_as_long_as_the_step(monkeypatch, name):
    _add_a_second_paragraph(monkeypatch)
    formula = ON_THE_WAY[name]
    for versions in (
        # A second version, another first day, and a last day.
        [_version(formula), _version(formula, "2025-01-01")],
        [_version(formula, "2025-01-01")],
        [_version(formula, effective_to="2030-12-31")],
    ):
        rules = _way(**{name: versions})
        assert not _settled(monkeypatch, "excess_if_any", rules)
    # The day is the step's, whichever it is.
    others = {n: [_version(f, "2025-01-01")] for n, f in ON_THE_WAY.items()}
    assert _settled(monkeypatch, "excess_if_any", _way(**others))


@pytest.mark.parametrize("kind", ["derived", "parameter"])
def test_every_rule_that_reads_the_step_holds_as_long(monkeypatch, kind):
    _add_a_second_paragraph(monkeypatch)
    reader = _rule("bonus", "excess", cites="(b)", kind=kind)
    assert _settled(monkeypatch, "excess_if_any", [*_way(), reader])
    reader["versions"] = [_version("excess", effective_to="2030-12-31")]
    assert not _settled(monkeypatch, "excess_if_any", [*_way(), reader])
    # A rule that has nothing to do with the step can have more versions.
    other = _rule("bonus", "wages", "wages - 1", cites="(b)")
    assert _settled(monkeypatch, "excess_if_any", [*_way(), other])


@pytest.mark.parametrize("name", ["floor", "max", "count_where", "sum", "len"])
def test_no_name_of_the_file_is_a_function(monkeypatch, name):
    award = _award(DIFFERENCE)
    for rules, top in (
        ([award, _rule(name, "wages", cites="(b)")], {}),
        ([award, _rule(name, "15", kind="parameter")], {}),
        ([award], {"imports": [f"us:regulations/99/9998#{name}"]}),
        ([award], {"inputs": [{"name": name, "entity": "Person"}]}),
        ([award, _rule("bonus", f"({name})(wages)", cites="(b)")], {}),
        ([award, _rule("bonus", f"wages - {name}", cites="(b)")], {}),
    ):
        text = f"{EXCESS}\n(b) Bonus. The bonus is the wages of the worker."
        entry = _entry("excess_if_any", source=text)
        before = _issues(monkeypatch, text, rules, top=top)
        assert len(_pairs(before)) == 1
        assert _issues(monkeypatch, text, rules, entry, top=top) == before
    rules = [award, _rule("bonus", f"{name} (wages)  # the {name}", cites="(b)")]
    rules.append(_rule(f"{name}_rent", "rent", cites="(b)"))
    assert not _pairs(_issues(monkeypatch, text, rules, entry))


def test_no_rule_of_the_file_sets_another(monkeypatch):
    rules = [_award(DIFFERENCE, name="excess"), _rule("award", "excess")]
    rules.append(_rule("other", "15", kind="parameter"))
    assert _settled(monkeypatch, "excess_if_any", rules)
    target = f"{MODULE}#excess"
    rules[-1]["source_relation"] = {"type": "sets", "target": target}
    assert not _settled(monkeypatch, "excess_if_any", rules)


def test_a_formula_on_the_way_may_have_more_lines(monkeypatch):
    formula = "if rent >= 0.5 * wages:\n  excess\nelse: excess - 1"
    rules = [_award(DIFFERENCE, name="excess"), _rule("award", formula)]
    assert _settled(monkeypatch, "excess_if_any", rules)


# -- the clause ---------------------------------------------------------------


def test_words_before_the_first_item_belong_to_the_unit(monkeypatch):
    text = EXCESS[11:]
    monkeypatch.setitem(STEPS, "excess_if_any", (text, IF_ANY))
    assert _settled(monkeypatch, "excess_if_any", [_award(DIFFERENCE, cites="")])
    assert not _settled(monkeypatch, "excess_if_any", [_award("wages", cites="")])
    # They end where the first item begins.
    unit = f"The award is the {IF_ANY} the wages over the rent."
    text = f"{unit}\n(1) Bonus. The bonus is the tips.\n(2) Fee. The fee is the rent."
    monkeypatch.setitem(STEPS, "excess_if_any", (text, IF_ANY))
    for quote, settled in (("The bonus is the tips", True), ("over the rent", False)):
        bonus = _rule("bonus", "tips", quote=quote, cites="(1)")
        rules = [_award(DIFFERENCE, cites="", quote=unit), bonus]
        assert _settled(monkeypatch, "excess_if_any", rules) is settled


def test_a_deferred_clause_stays_as_it_is(monkeypatch):
    text = (
        "The award is paid if the worker is blind and is—\n"
        "(a) the excess (if any) of the wages over the rent under 5 CFR 100.1, or\n"
        "(b) the rent of the worker."
    )
    monkeypatch.setitem(STEPS, "excess_if_any", (text, IF_ANY))
    rules = [
        _rule("award", "rent", cites=""),
        _rule("other_award", "rent", cites="(b)"),
    ]
    reason = "Cannot be computed until 5 CFR 100.1 is encoded."
    deferred = [{"output": f"{MODULE}/a#excess", "reason": reason}]
    before, after = (
        _issues(monkeypatch, text, rules, *entries, deferred_outputs=deferred)
        for entries in ((), (_entry("excess_if_any"),))
    )
    [finding] = _pairs(before)
    assert "[source unit]" in finding and "paragraph (a)" not in finding
    assert after == before


@pytest.mark.parametrize("words", [" if the worker is blind", " unless it is waived"])
def test_another_condition_of_the_clause_keeps_its_pair(monkeypatch, words):
    text = f"(a) Award. The award is the excess (if any) of the wages over the rent{words}."
    award = _award(DIFFERENCE, quote=text[11:])
    assert _does_nothing(monkeypatch, text, IF_ANY, "excess_if_any", [award])
    award = _award("wages", quote=text[11:])
    assert _does_nothing(monkeypatch, text, IF_ANY, "excess_if_any", [award])


def test_only_the_condition_word_of_the_step_is_left_out(monkeypatch):
    text = f"(a) Award. The award shall be subject to a limit of wages {GREATER}."
    base = _levied("max(wages, rent)", quote=text[11:])
    assert _does_nothing(monkeypatch, text, GREATER, "greater_of", base)


@pytest.mark.parametrize(
    "amount",
    ["rent excepting months with no income", "rent notwithstanding the income limit"],
)
def test_another_condition_among_the_words_keeps_the_pair(monkeypatch, amount):
    words = f"(or, if greater, the {amount})"
    text = LEVY.replace(GREATER, words)
    base = _levied("max(wages, rent)", quote=text[10:])
    assert _does_nothing(monkeypatch, text, words, "greater_of", base)


@pytest.mark.parametrize(
    ("step", "text", "words", "formula"),
    [
        ("excess_if_any", "Pay the {}fered by the worker.", IF_ANY, DIFFERENCE),
        ("excess_if_any", "Pay the non{} the wages.", IF_ANY, DIFFERENCE),
        ("excess_if_any", "Pay the {}\u00adfered by the worker.", IF_ANY, DIFFERENCE),
        ("excess_if_any", "Pay the {}-\nfered by the worker.", IF_ANY, DIFFERENCE),
        ("excess_if_any", "Pay the {}\n-fered by the worker.", IF_ANY, DIFFERENCE),
        ("excess_if_any", "Pay the {} \u00adfered by the worker.", IF_ANY, DIFFERENCE),
        ("excess_if_any", "Pay the non-{} the wages.", IF_ANY, DIFFERENCE),
        ("excess_if_any", "Pay the non-\n{} the wages.", IF_ANY, DIFFERENCE),
        ("excess_if_any", "Pay the non\u2010\n {} the wages.", IF_ANY, DIFFERENCE),
        ("excess_if_any", "Pay the {}\u200bfered by the worker.", IF_ANY, DIFFERENCE),
        ("excess_if_any", "Pay the {}\u2019s wages.", IF_ANY, DIFFERENCE),
        ("rounding_applies", "{}25", MULTIPLE, "floor(wages / rent) * rent"),
        ("rounding_applies", "{}”", MULTIPLE, "floor(wages / rent) * rent"),
    ],
)
def test_the_words_end_where_words_of_the_source_end(
    monkeypatch, step, text, words, formula
):
    text = f"(a) Award. {text.format(words)}"
    award = _award(formula, quote=text[11:])
    assert _does_nothing(monkeypatch, text, words, step, [award])


def test_an_entry_settles_its_own_place(monkeypatch):
    text = (
        f"{EXCESS}\n(b) Bonus. The bonus is the excess (if any) of $90 over the rent."
    )
    award = _award(DIFFERENCE)
    entry = _entry("excess_if_any", source=text)
    [finding] = _pairs(_issues(monkeypatch, text, [award], entry))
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
    rules = [
        _rule("most", "500", kind="parameter"),
        _award("max(0, most - counted)", quote="the excess (if any) of $500"),
        _rule("counted", "max(wages, rent)", quote=f"the wages {GREATER}"),
    ]
    for chosen, left in (((0,), 1), ((1,), 1), ((0, 1), 0)):
        issues = _issues(monkeypatch, text, rules, *(entries[n] for n in chosen))
        assert len(_pairs(issues)) == left


def test_a_step_serves_one_entry(monkeypatch):
    text = (
        "(a) Award. The award is the excess (if any) of the wages over the rent.\n"
        "(b) Fee. The fee is the excess (if any) of the tips over the costs."
    )
    monkeypatch.setitem(STEPS, "excess_if_any", (text, IF_ANY))
    entries = [_entry("excess_if_any")]
    entries.append({**entries[0], "physical_start": text.rindex(IF_ANY)})
    both = _rule("award", DIFFERENCE, quote=text[11:], cites="(a) (b)")
    [finding] = _pairs(_issues(monkeypatch, text, [both], *entries))
    assert "paragraph (a)" in finding and "paragraph (b)" in finding
    [finding] = _pairs(_issues(monkeypatch, text, [both], entries[0]))
    assert "paragraph (a)" not in finding and "paragraph (b)" in finding
    award = _rule("award", DIFFERENCE, quote=text[11 : text.index("(b)")])
    fee = _rule(
        "fee",
        "max(0, tips - costs)",
        cites="(b)",
        quote="The fee is the excess (if any) of the tips",
    )
    assert not _pairs(_issues(monkeypatch, text, [award, fee], *entries))
    # A second quote of the first rule holds the words of both places.
    above = json.loads(json.dumps(award["metadata"]["proof"]["atoms"][0]))
    above["source"] |= {
        "corpus_citation_path": "us/regulation/99/9999",
        "excerpt": f"§ 9999.6 Awards. {text}",
    }
    award["metadata"]["proof"]["atoms"].append(above)
    [finding] = _pairs(_issues(monkeypatch, text, [award, fee], *entries))
    assert "paragraph (a)" in finding and "paragraph (b)" in finding


def test_an_entry_of_another_kind_leaves_the_step_alone(monkeypatch):
    other = {
        **_entry("excess_if_any"),
        "physical_start": EXCESS.index("the rent"),
        "text": "the rent",
        "reading": "hypothetical",
        "operand_words": [["the", "rent"]],
    }
    del other["step"]
    entries = [_entry("excess_if_any"), other]
    assert not _pairs(_issues(monkeypatch, EXCESS, [_award(DIFFERENCE)], *entries))


# -- the entry ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "words"),
    [
        ("greater_of", "(or, if greater, the adjusted rent of the worker)"),
        ("greater_of", "(or, if greater, the one two three four five six seven eight)"),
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
    entry = _entry(step, text=words)
    assert rr.parse(json.dumps(entry))
    assert arithmetic_step.stands_alone({**entry, "physical_start": 0}, words)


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
        (
            "greater_of",
            "(or, if greater, the one two three four five six seven eight nine)",
        ),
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
        {"reviewer_must_verify": [questions[0] for questions in QUESTIONS.values()]},
        {"reviewer_must_verify": [questions[1] for questions in QUESTIONS.values()]},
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
    assert place["reviewer_must_verify"] == QUESTIONS[step]


def test_the_list_has_no_entry_of_this_kind_yet():
    assert not [row for row in rr.load() if row["reading"] == "arithmetic_step"]
