"""An entry settles words that only describe an arithmetic step.

The sentences and rules are constructed.
"""

import dataclasses
import functools
import json
import types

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
STEPS = {
    "excess_if_any": (EXCESS, IF_ANY),
    "greater_of": (LEVY, GREATER),
}
USE = (
    "Does each result that the file gives for these words really use the step, in every "
    "case? Name a case in which another result of the step changes it. The check "
    "doesn't establish this."
)
IMPORT = (
    "Does a rule only hand on an imported result as one of the two amounts? Then look at "
    "the import behind the name: is it the page's amount?"
)
QUESTIONS = {
    "excess_if_any": [
        USE,
        "Which amount is taken from which, for whom (each person, each activity or all "
        "together), and what does the page do with the excess: pay it, use it as a "
        "limit, or take it into another step?",
        "Does the file take exactly these two amounts, each whole and not already "
        "limited or netted with another, for the same people, and then use the excess "
        "just as the page says, with no step left out and none added?",
        IMPORT,
    ],
    "greater_of": [
        USE,
        "Which two amounts does the page compare, and what does it work out from the "
        "greater one: from all of it, or only from the part above another amount?",
        "Does the file compare exactly these two amounts, work out from the greater "
        "one exactly what the page says, and use it nowhere else?",
        IMPORT,
    ],
}
# The rule that is the step, as the entries below name it.
NAMES = {
    "excess_if_any": "excess",
    "greater_of": "levied_amount",
}
AMOUNTS = ["wages", "rent"]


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
        "source": "; ".join(f"99 CFR 9999.6{cite}" for cite in cites.split(" ")),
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
    names = {"rule": NAMES[step], "amounts": AMOUNTS}
    names = {key: changes.pop(key, value) for key, value in names.items()}
    return {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(text),
        "physical_start": text.index(words),
        "text": words,
        "reading": "arithmetic_step",
        "step": {"form": step, **names},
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


def _settled(monkeypatch, step, rules, top=None):
    """Whether the entry takes the pair away; else every finding stays as it is."""

    text = STEPS[step][0]
    before = _issues(monkeypatch, text, rules, top=top)
    after = _issues(monkeypatch, text, rules, _entry(step), top=top)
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


def _excess(*formulas, name="excess", **changes):
    return _rule(name, *formulas, **{"quote": EXCESS[11:], **changes})


def _quoted_as_quote(rule):
    """The rule with its passage under `quote`, the other name of the field."""

    for atom in rule["metadata"]["proof"]["atoms"]:
        atom["source"]["quote"] = atom["source"].pop("excerpt")
    return rule


def _levied(*formulas, **changes):
    return [_rule("levied_amount", *formulas, **{"quote": LEVY[10:], **changes})]


RIGHT = {
    "excess_if_any": lambda: [_excess(DIFFERENCE)],
    "greater_of": lambda: _levied("max(wages, rent)"),
}


# -- the right step -----------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "rules"),
    [
        ("excess_if_any", [_excess(DIFFERENCE)]),
        ("excess_if_any", [_excess("max(wages - rent, 0)")]),
        ("excess_if_any", [_quoted_as_quote(_excess(DIFFERENCE))]),
        ("greater_of", _levied("max(wages, rent)")),
        ("greater_of", _levied("max(rent, wages)")),
    ],
)
def test_the_named_rule_that_is_the_step_meets_the_entry(monkeypatch, step, rules):
    assert _settled(monkeypatch, step, rules)
    for name in ("award", "Excess", "excess "):
        other = _entry(step, rule=name)
        text = STEPS[step][0]
        if name == "award":
            before = _issues(monkeypatch, text, rules)
            assert before == _issues(monkeypatch, text, rules, other)
        else:
            with pytest.raises(ValueError):
                rr.parse(json.dumps(other))


@pytest.mark.parametrize(
    "others",
    [
        [_rule("award", "excess + 0")],
        [_rule("award", "min(half, 90)", cites="(a)(1)"), _rule("half", "excess / 2")],
        [_rule("award", "if excess >= 0.5 * wages:\n  excess\nelse: excess - 1")],
        [
            _rule("award", "if old: excess else: 0"),
            _rule("old", "age", dtype="Judgment"),
        ],
        # Rules that the step reads, with facts joined and a number from a table.
        [_rule("wages", "gross_wages - 1", cites="(a)(1)")],
        [_rule("wages", "if old and not sick: basic else: table[size]")],
        [_rule("wages", "floor(gross / 10) * 10")],
        # No amounts: a yes or no, a number of people handed on, and printed numbers.
        [_rule("has_wages", "wages > 0", dtype="Judgment")],
        [_rule("children", "number_of_children", dtype="Count")],
        [_rule("fee", "15", kind="parameter")],
        [
            _rule(
                "table",
                kind="parameter",
                versions=[{"effective_from": "2026-01-01", "values": {"1": 15}}],
            )
        ],
        # A quote of another part of the clause.
        [_rule("wages", "gross_wages - 1", quote="the wages of the worker, over")],
        [_rule("fee", "15", kind="parameter", quote="the wages of the worker, over")],
    ],
)
def test_other_rules_of_the_clause_beside_the_step(monkeypatch, others):
    assert _settled(monkeypatch, "excess_if_any", [_excess(DIFFERENCE), *others])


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
                "max(0, rent - wages)",
                "max(0, pay - rent)",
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
                "max(wages, tips)",
                "max(wages, 0)",
                "max(wages, rent, 0)",
                "0.05 * max(wages, rent)",
                "max(wages, rent - 1)",
                "max(wages, other/rent)",
            )
        ),
    ],
)
def test_another_formula_keeps_the_pair(monkeypatch, step, formula):
    rules = {
        "excess_if_any": lambda: [_excess(formula)],
        "greater_of": lambda: _levied(formula),
    }[step]()
    assert not _settled(monkeypatch, step, rules)


# -- the rules that touch the step --------------------------------------------


def _way(**changed):
    """The step, and a total of the clause that reads it through two other rules.

    The step reads the wages, a rule of the clause too. A change replaces fields of the
    rule that it names.
    """

    rules = [
        _rule("wages", "gross_wages - 1", cites="(a)(1)"),
        _excess(DIFFERENCE),
        _rule("half", "excess / 2", cites="(b)"),
        _rule("rest", "half - 1", cites="(b)"),
        _rule("award", "rest"),
        _rule("bonus", "excess", cites="(b)"),
    ]
    return [{**rule, **changed.get(rule["name"], {})} for rule in rules]


def _version(formula, first="2026-01-01", **more):
    return [{"effective_from": first, "formula": formula, **more}]


FORMULAS = {rule["name"]: rule["versions"][0]["formula"] for rule in _way()}


def test_an_amount_can_read_the_step_through_other_rules(monkeypatch):
    _add_a_second_paragraph(monkeypatch)
    assert _settled(monkeypatch, "excess_if_any", _way())
    for name in ("half", "rest", "award"):
        cut = _way(**{name: {"versions": _version("wages / 2")}})
        assert not _settled(monkeypatch, "excess_if_any", cut)
    # The first day is the step's, whichever it is.
    others = {n: {"versions": _version(f, "2025-01-01")} for n, f in FORMULAS.items()}
    assert _settled(monkeypatch, "excess_if_any", _way(**others))


@pytest.mark.parametrize("name", FORMULAS)
@pytest.mark.parametrize(
    "change",
    [
        lambda formula: {
            "versions": _version(formula) + _version(formula, "2025-01-01")
        },
        lambda formula: {"versions": _version(formula, "2025-01-01")},
        lambda formula: {"versions": _version(formula, effective_to="2026-12-31")},
        lambda formula: {"versions": _version(formula, to="2026-12-31")},
        lambda formula: {"versions": _version(formula, values={})},
        lambda formula: {"versions": [{"from": "2026-01-01", "formula": formula}]},
        lambda formula: {"versions": []},
        lambda formula: {"versions": None},
        lambda formula: {"versions": [], "formula": formula},
        lambda formula: {"formula": formula},
        lambda formula: {"effective_to": "2026-12-31"},
        lambda formula: {"to": "2026-12-31"},
        lambda formula: {"rounding": "floor"},
        lambda formula: {"default": 0},
        lambda formula: {"no_such_field": True},
        lambda formula: {"kind": "derived_relation"},
        lambda formula: {"kind": "parameter"},
        lambda formula: {"dtype": "Decimal"},
        lambda formula: {"dtype": "money"},
        lambda formula: {"entity": "Household"},
        lambda formula: {"period": "Month"},
        lambda formula: {"unit": "GBP"},
    ],
)
def test_the_step_and_its_readers_hold_nothing_unknown(monkeypatch, name, change):
    _add_a_second_paragraph(monkeypatch)
    rules = _way(**{name: change(FORMULAS[name])})
    # What the step reads can be anything that isn't an amount of the clause.
    if name == "wages":
        rules[0]["source"] = "99 CFR 9999.6(b)"
        if not rules[0]["versions"]:
            return
    assert _settled(monkeypatch, "excess_if_any", rules) is (name == "wages")


@pytest.mark.parametrize(
    "change",
    [
        {"rounding": "floor"},
        {"no_such_field": True},
        {"versions": _version(DIFFERENCE, effective_to="2026-12-31")},
        {"versions": _version(DIFFERENCE) + _version(DIFFERENCE, "2025-01-01")},
    ],
)
def test_a_step_that_no_other_rule_reads_holds_nothing_unknown(monkeypatch, change):
    _add_a_second_paragraph(monkeypatch)
    assert _settled(monkeypatch, "excess_if_any", [_excess(DIFFERENCE)])
    assert not _settled(monkeypatch, "excess_if_any", [_excess(DIFFERENCE) | change])


def test_only_the_whole_name_of_a_reader_counts(monkeypatch):
    _add_a_second_paragraph(monkeypatch)
    for name, settled in (("the_half", True), ("half_day", True), ("half", False)):
        for blank in ("", "\n", "\x0b", "\u2028"):
            rules = [_excess(DIFFERENCE), _rule("half", "excess / 2")]
            rules += [_rule("fee", f"ceil({blank}{name})", cites="(b)")]
            assert _settled(monkeypatch, "excess_if_any", rules) is settled


def test_a_yes_or_no_can_be_the_opposite_of_another(monkeypatch):
    _add_a_second_paragraph(monkeypatch)
    small = _rule("small", "excess < 100", dtype="Judgment", cites="(b)")
    for formula, dtype, settled in (
        ("not small", "Judgment", True),
        ("not small", "Money", False),
        ("not not small", "Judgment", False),
        ("not (small)", "Judgment", False),
        ("not excess < 100", "Judgment", False),
        ("not small and old", "Judgment", False),
        ("old and not small", "Judgment", False),
    ):
        large = _rule("large", formula, dtype=dtype, cites="(b)")
        rules = [_excess(DIFFERENCE), small, large]
        assert _settled(monkeypatch, "excess_if_any", rules) is settled


@pytest.mark.parametrize(
    "changes",
    [
        {"versions": _version("half", to="2026-12-31")},
        {"versions": _version("half", effective_to="2026-12-31")},
        {"rounding": "floor"},
        {"entity": "Household"},
    ],
)
def test_a_rule_that_reads_a_reader_is_plain_too(monkeypatch, changes):
    _add_a_second_paragraph(monkeypatch)
    rules = [_excess(DIFFERENCE), _rule("half", "excess / 2")]
    rules += [_rule("fee", "half", cites="(b)")]
    assert _settled(monkeypatch, "excess_if_any", rules)
    rules[2] |= changes
    assert not _settled(monkeypatch, "excess_if_any", rules)


def test_every_amount_has_the_unit_of_the_step(monkeypatch):
    rules = [
        _excess(DIFFERENCE, unit="USD"),
        _rule("small", "excess < 100", dtype="Judgment"),
        _rule("award", "if small: excess else: 0", unit="USD"),
    ]
    assert _settled(monkeypatch, "excess_if_any", rules)
    for unit, settled in (("USD", True), ("GBP", False)):
        rules[1]["unit"] = unit
        assert _settled(monkeypatch, "excess_if_any", rules) is settled
    del rules[1]["unit"], rules[2]["unit"]
    assert not _settled(monkeypatch, "excess_if_any", rules)


@pytest.mark.parametrize(
    "changes",
    [
        {"rounding": "floor"},
        {"default": 0},
        {"entity": "Household"},
        {"versions": _version("pay - 1") + _version("0", "2025-01-01")},
    ],
)
def test_an_amount_of_the_clause_that_the_step_reads_is_plain(monkeypatch, changes):
    wages = _rule("wages", "pay - 1")
    assert _settled(monkeypatch, "excess_if_any", [_excess(DIFFERENCE), wages])
    rules = [_excess(DIFFERENCE), {**wages, **changes}]
    assert not _settled(monkeypatch, "excess_if_any", rules)


def test_an_amount_of_the_clause_under_the_step_is_known_too(monkeypatch):
    # The step reads the wages, which read the pay, an amount of the clause.
    pay = _rule("pay", "gross_wages", cites="(a)(1)")
    for changes, settled in (({}, True), ({"rounding": "floor"}, False)):
        wages = _rule("wages", "pay - 1", **changes)
        rules = [_excess(DIFFERENCE), wages, pay]
        assert _settled(monkeypatch, "excess_if_any", rules) is settled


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
        "wages - excess -> rent",
        "excess(wages)",
        "wages - (excess)(rent)",
        "match wages: excess => rent",
        "total(wages, excess=rent)",
        "sum(people.wages, excess)",
        "floor(excess)",
        "table[excess]",
        "if excess > 0 and old: wages else: rent",
        "if days_between(period_start, excess) > 0: wages else: rent",
        "Excess - rent",
        "max - excess",
        "excess ** 2",
        "(wages, excess)",
    ],
)
def test_every_amount_of_the_clause_is_tied_to_the_step(monkeypatch, formula, cites):
    award = _rule("award", formula, cites=cites)
    assert not _settled(monkeypatch, "excess_if_any", [_excess(DIFFERENCE), award])


@pytest.mark.parametrize(
    "formula",
    [
        "days_between(excess, rent)",
        "sum(people.wages, excess)",
        "if excess > 0 and old: 1 else: 0",
        "excess -> rent",
        "ceil(\nexcess)",
        "excess ** 2",
        "(rent, excess)",
        "excess +",
        "0 < excess < rent",
        "ceil(\x0bexcess)",
    ],
)
def test_no_rule_reads_the_step_in_an_unknown_way(monkeypatch, formula):
    _add_a_second_paragraph(monkeypatch)
    rules = [_excess(DIFFERENCE), _rule("bonus", formula, cites="(b)")]
    assert not _settled(monkeypatch, "excess_if_any", rules)
    rules[1]["versions"] = _version(formula.replace("excess", "net"))
    assert _settled(monkeypatch, "excess_if_any", rules)


WORDS = """
abs all amend and any calendar_years_to_months ceil count count_over_periods count_where
date_add_days date_add_months date_add_years days_between elif else entity exactly_one
exists false floor from if input_for_year len match max max_over_periods max_where min
min_over_periods min_where not only only_related or period_end period_start round sum
sum_over_periods sum_top_n_over_periods sum_where to true
""".split()


@pytest.mark.parametrize("name", WORDS)
def test_a_word_of_the_engine_names_nothing(monkeypatch, name):
    for changes in ({"rule": name}, {"amounts": ["wages", name]}):
        with pytest.raises(ValueError):
            rr.parse(json.dumps(_entry("excess_if_any", **changes)))
    # Nor does it name an amount that a reader of the step takes.
    for other in ("rent", name):
        rules = [_excess(DIFFERENCE), _rule("award", f"min(excess, {other})")]
        assert _settled(monkeypatch, "excess_if_any", rules) is (other == "rent")


@pytest.mark.parametrize(
    ("imports", "handed_on", "settled"),
    [
        (["us:statutes/99/1#pay"], {"wages": "pay"}, True),
        (["us:statutes/99/1#pay", "us:statutes/99/2#lease"], {"rent": "lease"}, True),
        (["us:statutes/99/1#repay"], {"wages": "pay"}, False),
        (["us:statutes/99/1#pay_day"], {"wages": "pay"}, False),
        (["us:statutes/99/1#pay"], {"wages": "pay", "rent": "pay"}, False),
        (["us:statutes/99/1#rent"], {"wages": "rent"}, False),
        (["us:statutes/99/1#wages"], {"rent": "( wages )"}, False),
    ],
)
def test_an_amount_can_be_an_imported_one(monkeypatch, imports, handed_on, settled):
    _add_a_second_paragraph(monkeypatch)
    rules = [_excess(DIFFERENCE)]
    rules += [_rule(name, f, cites="(b)") for name, f in handed_on.items()]
    top = {"imports": imports}
    assert _settled(monkeypatch, "excess_if_any", rules, top=top) is settled


def test_an_imported_amount_has_one_name_and_one_way(monkeypatch):
    _add_a_second_paragraph(monkeypatch)
    top = {"imports": ["us:statutes/99/1#pay"]}
    rules = [_excess(DIFFERENCE), _rule("wages", "pay", cites="(b)")]
    assert _settled(monkeypatch, "excess_if_any", rules, top=top)
    # The name is an input or a rule of the file as well.
    entry = _entry("excess_if_any")
    places = sc.recognize_source_structure(EXCESS, corpus_citation_path=CITATION)
    for name, kept in (("pay", []), ("pay_day", [entry])):
        for inputs in ([{"name": name}], {name: {"dtype": "Money"}}, [name]):
            payload = {**top, "inputs": inputs, "rules": rules}
            assert arithmetic_step.settled([entry], EXCESS, places, payload) == kept
    for formula in ("tips", "tips + 1"):
        pay = _rule("pay", formula, cites="(b)")
        assert not _settled(monkeypatch, "excess_if_any", [*rules, pay], top=top)
    # A rule hands on what another rule hands on.
    rules[1:] = [_rule("wages", "net", cites="(b)"), _rule("net", "pay", cites="(b)")]
    assert not _settled(monkeypatch, "excess_if_any", rules, top=top)
    # Two rules hand on the same result, in one version of each.
    rules[1:] = [_rule(name, "pay", cites="(b)") for name in ("wages", "rent")]
    assert not _settled(monkeypatch, "excess_if_any", rules, top=top)


@pytest.mark.parametrize(
    "words", ["wages", "(wages)", " ( pay )", "pay", "pay # rent", "# rent\n(pay)"]
)
def test_an_amount_that_is_only_another_name_is_unknown(monkeypatch, words):
    _add_a_second_paragraph(monkeypatch)
    for amount in ("wages", "rent"):
        for formula in (words, "pay + 1"):
            rules = [_excess(DIFFERENCE), _rule(amount, formula, cites="(b)")]
            settled = _settled(monkeypatch, "excess_if_any", rules)
            assert settled is (formula == "pay + 1")


@pytest.mark.parametrize(
    "kind", ["sets", "SETS", ["sets"], {"sets": 1}, "offsets", "sets now"]
)
def test_no_rule_of_the_file_sets_another(monkeypatch, kind):
    rules = [_excess(DIFFERENCE), _rule("other", "15", kind="parameter")]
    assert _settled(monkeypatch, "excess_if_any", rules)
    for target in ("excess", "wages"):
        rules[1]["source_relation"] = {"type": kind, "target": f"{MODULE}#{target}"}
        assert not _settled(monkeypatch, "excess_if_any", rules)


@pytest.mark.parametrize(
    "top",
    [
        {"imports": ["us:regulations/99/9998#excess"]},
        {"relations": []},
        {"units": [{"name": "USD", "kind": "currency", "minor_units": 0}]},
    ],
)
def test_the_rest_of_the_file_leaves_the_step_alone(monkeypatch, top):
    rules, entry = [_excess(DIFFERENCE)], _entry("excess_if_any")
    before = _issues(monkeypatch, EXCESS, rules, top=top)
    assert len(_pairs(before)) == 1
    assert before == _issues(monkeypatch, EXCESS, rules, entry, top=top)


TABLE = [{"effective_from": "2026-01-01", "values": {"1": 15}}]


@pytest.mark.parametrize("changes", [{"kind": "parameter"}, {"dtype": "Count"}])
def test_an_amount_under_another_name_is_an_amount(monkeypatch, changes):
    formula = "15" if "kind" in changes else "children"
    for more, settled in (
        ({"versions": _version(formula) * 2}, True),
        ({"versions": _version("wages - rent")}, False),
        ({"versions": _version(formula) + _version("wages - rent")}, False),
        ({"versions": _version(formula), "formula": "wages - rent"}, False),
        ({"versions": _version(formula), "dtype": "Money", "kind": "derived"}, False),
        ({"versions": [], "dtype": "Money", "kind": "data_relation"}, False),
        ({"versions": TABLE, "dtype": "Money", "kind": "derived"}, False),
    ):
        rules = [_excess(DIFFERENCE), {**_rule("other", **changes), **more}]
        assert _settled(monkeypatch, "excess_if_any", rules) is settled


def test_the_clause_is_the_smallest_provision_with_the_words():
    text = (
        "(a) Award. The award is the sum of—\n"
        "(1) the excess (if any) of wages over rent, and\n(2) the tips."
    )
    whole, *parts = sc.recognize_source_structure(text, corpus_citation_path=CITATION)
    nested = [dataclasses.replace(whole, end=len(text))]
    nested += [dataclasses.replace(part, path=("a", *part.path)) for part in parts]
    entry = _entry("excess_if_any", source=text)
    quote = "the excess (if any) of wages over rent, and"
    for cites, others, kept in (
        ("(a)(1)", [_rule("bonus", "tips", cites="(a)(2)")], [entry]),
        ("(a)(1)", [_rule("bonus", "tips", cites="(a)(1)")], []),
        ("(a)", [], []),
    ):
        payload = {"rules": [_excess(DIFFERENCE, quote=quote, cites=cites), *others]}
        assert arithmetic_step.settled([entry], text, nested, payload) == kept


def test_a_rule_name_stands_once(monkeypatch):
    rules = [_excess("wages"), _excess(DIFFERENCE)]
    assert not _settled(monkeypatch, "excess_if_any", rules)


# -- quotes and citations -----------------------------------------------------


@pytest.mark.parametrize(
    "changes",
    [
        {"quote": "the wages of the worker, over"},
        {"quote": "excess (if any"},
        {"quote": None},
        {"cites": "(b)"},
        {"cites": "(a)(1)"},
        {"dtype": "Judgment"},
        {"dtype": "Count"},
    ],
)
def test_the_step_quotes_and_cites_the_clause_and_is_an_amount(monkeypatch, changes):
    _add_a_second_paragraph(monkeypatch)
    step = _excess(DIFFERENCE, **changes)
    assert not _settled(monkeypatch, "excess_if_any", [step])


@pytest.mark.parametrize(
    ("path", "cite"),
    [
        ("versions[0].formula", "us/regulation/99/9999/7"),
        ("versions[0].formula", "us/regulation/99/9999"),
        ("versions[0].formula", f"{CITATION} "),
        ("description", CITATION),
    ],
)
def test_the_quote_of_the_step_is_from_the_entry_s_source(monkeypatch, path, cite):
    step = _excess(DIFFERENCE)
    [atom] = step["metadata"]["proof"]["atoms"]
    atom["path"] = path
    atom["source"]["corpus_citation_path"] = cite
    assert not _settled(monkeypatch, "excess_if_any", [step])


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
    [base] = _levied("max(wages, rent)", quote=quote, cites="(a) (b)")
    before = _issues(monkeypatch, TWICE, [base])
    after = _issues(monkeypatch, TWICE, [base], _entry("greater_of"))
    clause = f"paragraph (a) of {CITATION} ["
    assert clause in _pairs(before)[0]
    assert (clause not in _pairs(after)[0]) is settled


ABOVE = "us/regulation/99/9999"
END = " § 9999.7 Fees."


@pytest.mark.parametrize("field", [lambda rule: rule, _quoted_as_quote])
@pytest.mark.parametrize(
    ("cite", "quote"),
    [
        (CITATION, EXCESS[11:]),
        (CITATION, "The award is the excess"),
        (CITATION, "(if any) of—"),
        (CITATION, "any) of"),
        (CITATION, "EXCESS, IF ANY OF"),
        # The same words, whatever law the rule cites for them.
        ("us/regulation/99/9998", IF_ANY),
        ("us/regulation/99/9998", f"§ 9998.1 Fees. The fee is the {IF_ANY}"),
        ("us/regulation/99/9998", "The fee, if any, is paid"),
        # A quote of the text above goes on over the unit's edge.
        (ABOVE, f"§ 9999.6 Awards. {EXCESS}"),
        (f"{ABOVE} ", f"§ 9999.6 Awards. {EXCESS}"),
        (ABOVE, f"(if any) of— {EXCESS[53:]}{END}"),
        (ABOVE, f"any) of— {EXCESS[53:]}{END}"),
        (ABOVE, "Fees. § 9999.8 Tips."),
        # Signs that stand for nothing in letters, or that nobody sees.
        (CITATION, "—"),
        (CITATION, "the wages\u200b of the worker"),
        ("us/regulation/99/9998", "the \u115ftips"),
        (f"/{CITATION}", "the bonus"),
        ("us//regulation/99/9999", "the bonus"),
        ("", "the bonus"),
        (None, "the bonus"),
    ],
)
def test_no_other_rule_quotes_the_condition(monkeypatch, cite, quote, field):
    _add_a_second_paragraph(monkeypatch)
    # Another name than the page's word: the step's name in a quote is a doubt too.
    monkeypatch.setitem(NAMES, "excess_if_any", "net")
    fee = field(_rule("fee", "15", kind="parameter", quote=quote, cites="(b)"))
    [atom] = fee["metadata"]["proof"]["atoms"]
    atom["source"]["corpus_citation_path"] = cite
    if cite is None:
        del atom["source"]["corpus_citation_path"]
    step = _excess(DIFFERENCE, name="net")
    assert _settled(monkeypatch, "excess_if_any", [step])
    assert not _settled(monkeypatch, "excess_if_any", [step, fee])


def test_a_quote_that_the_source_does_not_hold_is_unknown(monkeypatch):
    """Not if it's from another law. Also on a rule of the step's own way."""

    _add_a_second_paragraph(monkeypatch)
    for cite, settled in (
        (CITATION, False),
        (ABOVE, False),
        (f"{CITATION}/a", False),
        ("us/regulation/99/9998", True),
    ):
        for formula in ("excess - rent", "15"):
            kind = "parameter" if formula == "15" else "derived"
            other = _rule("other", formula, kind=kind, quote=f"{EXCESS[56:]}{END}")
            [atom] = other["metadata"]["proof"]["atoms"]
            atom["source"]["corpus_citation_path"] = cite
            rules = [_excess(DIFFERENCE), other]
            assert _settled(monkeypatch, "excess_if_any", rules) is settled


@pytest.mark.parametrize(
    ("cite", "quote", "settled"),
    [
        (CITATION, "the wages of the worker, over", True),
        (CITATION, "(if any) of—", False),
        (CITATION, "The award is the excess", False),
        (CITATION, "the tips", False),
        (None, "the wages of the worker, over", False),
    ],
)
def test_every_quote_of_the_step_is_known(monkeypatch, cite, quote, settled):
    _add_a_second_paragraph(monkeypatch)
    source = {"corpus_citation_path": cite, "excerpt": quote}
    if cite is None:
        del source["corpus_citation_path"]
    step = _excess(DIFFERENCE)
    step["metadata"]["proof"]["atoms"].append(
        {"path": "description", "kind": "text", "source": source}
    )
    assert _settled(monkeypatch, "excess_if_any", [step]) is settled


@pytest.mark.parametrize(
    "quote", ["(or, if greater", "greater, the rent", "wages (or, if"]
)
def test_no_other_rule_quotes_if_greater(monkeypatch, quote):
    fee = _rule("fee", "15", kind="parameter", quote=quote)
    rules = _levied("max(wages, rent)")
    assert _settled(monkeypatch, "greater_of", rules)
    assert not _settled(monkeypatch, "greater_of", [*rules, fee])


@pytest.mark.parametrize("field", [lambda rule: rule, _quoted_as_quote])
@pytest.mark.parametrize(
    ("cite", "quote", "belongs"),
    [
        (CITATION, "the wages of the worker, over", True),
        ("us/regulation/99/9998", "the wages of the worker, over", True),
        ("us/regulation/99/9998", "The fee is the tips", False),
        (CITATION, "The bonus is", False),
    ],
)
def test_an_amount_that_quotes_the_clause_belongs_to_it(
    monkeypatch, cite, quote, belongs, field
):
    _add_a_second_paragraph(monkeypatch)
    for formula, tied in (("wages - rent", False), ("excess - rent", True)):
        other = field(_rule("other", formula, quote=quote, cites="(b)"))
        [atom] = other["metadata"]["proof"]["atoms"]
        atom["source"]["corpus_citation_path"] = cite
        rules = [_excess(DIFFERENCE), other]
        settled = _settled(monkeypatch, "excess_if_any", rules)
        assert settled is (tied or not belongs)


@pytest.mark.parametrize(
    ("source", "settled"),
    [
        ("99 CFR 9999.6(b)", True),
        ("99 CFR 9999.6(b); 99 CFR 9998.1", True),
        ("99 CFR 9999.6(a)", False),
        ("99 CFR 9999.6(b); 99 CFR 9999.6(a)(2)", False),
        ("99 CFR 9999.6(b), (a)", False),
        ("99 CFR 9999.6(a), (b)", False),
        ("99 CFR 9999.6(a)-(b)", False),
        ("99 CFR 9999.6(a) and (b)", False),
        ("99 CFR 9999.6(b), 99 CFR 9999.6(a)", False),
        ("99 CFR § 9999.6(b)", False),
        ("99 CFR 9999.5-9999.7", False),
        ("99 CFR 9998-9999", False),
        ("99 CFR --1", False),
        ("99 CFR 1.", False),
        ("26 U.S.C. 45A(b)", True),
        ("26 U.S.C. 7701(a)(38)", True),
        ("99 CFR 9999.6(b) ", False),
        ("the handbook", False),
        ("", False),
    ],
)
def test_every_rule_cites_in_full(monkeypatch, source, settled):
    _add_a_second_paragraph(monkeypatch)
    other = {**_rule("other", "wages - rent"), "source": source}
    rules = [_excess(DIFFERENCE), other]
    assert _settled(monkeypatch, "excess_if_any", rules) is settled
    del other["source"]
    assert not _settled(monkeypatch, "excess_if_any", rules)


def test_a_relation_that_quotes_the_clause_is_no_error(monkeypatch):
    people = _rule("people", quote=EXCESS[11:], kind="data_relation")
    award = _rule("award", "wages - rent")
    assert people["versions"] == []
    assert not _settled(monkeypatch, "excess_if_any", [people, award])
    rules = [_excess(DIFFERENCE), people]
    assert not _settled(monkeypatch, "excess_if_any", rules)


# -- the clause ---------------------------------------------------------------


def test_words_outside_every_provision_keep_the_pair(monkeypatch):
    unit = f"The award is the {IF_ANY} the wages over the rent."
    text = f"{unit}\n(1) Bonus. The bonus is the tips.\n(2) Fee. The fee is the rent."
    monkeypatch.setitem(STEPS, "excess_if_any", (text, IF_ANY))
    step = _excess(DIFFERENCE, cites="", quote=unit)
    assert not _settled(monkeypatch, "excess_if_any", [step])


def test_a_deferred_clause_stays_as_it_is(monkeypatch):
    clause = f"(a) the {IF_ANY} the wages over the rent under 5 CFR 100.1, or"
    text = (
        "The award is paid if the worker is blind and is—\n"
        f"{clause}\n(b) the rent of the worker."
    )
    monkeypatch.setitem(STEPS, "excess_if_any", (text, IF_ANY))
    rules = [
        _excess(DIFFERENCE, quote=clause),
        _rule("award", "rent", cites=""),
        _rule("other_award", "rent", cites="(b)"),
    ]
    reason = "Cannot be computed until 5 CFR 100.1 is encoded."
    deferred = [{"output": f"{MODULE}/a#later", "reason": reason}]
    before, after = (
        _issues(monkeypatch, text, rules, *entries, deferred_outputs=deferred)
        for entries in ((), (_entry("excess_if_any"),))
    )
    [finding] = _pairs(before)
    assert "[source unit]" in finding and "if the worker is blind" in finding
    [finding] = _pairs(after)
    assert "[source unit]" in finding and "if the worker is blind" in finding


@pytest.mark.parametrize("words", [" if the worker is blind", " unless it is waived"])
def test_another_condition_of_the_clause_keeps_its_pair(monkeypatch, words):
    text = f"(a) Award. The award is the excess (if any) of the wages over the rent{words}."
    step = _excess(DIFFERENCE, quote=text[11:])
    assert _does_nothing(monkeypatch, text, IF_ANY, "excess_if_any", [step])


@pytest.mark.parametrize(
    ("step", "words", "sentence"),
    [
        # Without "if any" or "if greater" the check reads "subject to" no more.
        (
            "excess_if_any",
            IF_ANY,
            "The worker shall report all income other than the {} wages over rent "
            "subject to a lien.",
        ),
        ("greater_of", GREATER, "The award shall be subject to a limit of wages {}."),
        # Another sentence of the provision holds it.
        (
            "excess_if_any",
            IF_ANY,
            "The award is $5 if the worker is blind. The rest is the {} wages over rent.",
        ),
        (
            "greater_of",
            GREATER,
            "The levy is paid on the wages {}. No levy is paid if the worker is blind.",
        ),
        # One sentence of the clause, read alone without "if any", would lose it.
        (
            "excess_if_any",
            IF_ANY,
            "\u201cAnnual report. The worker shall report all income other than the {} "
            "wages over rent subject to a lien. Keep a copy.\u201d",
        ),
    ],
)
def test_a_second_condition_of_the_clause_keeps_the_pair(
    monkeypatch, step, words, sentence
):
    text = f"(a) Award. {sentence.format(words)}"
    [rule] = RIGHT[step]()
    [atom] = rule["metadata"]["proof"]["atoms"]
    atom["source"]["excerpt"] = text[11:]
    assert _does_nothing(monkeypatch, text, words, step, [rule])


REPORT = "The worker shall report all income other than tips subject to a lien."


def test_a_passage_is_read_in_the_whole_text_and_by_itself():
    award = f"The award is the {IF_ANY} wages over rent."
    # In the whole text "subject to" describes the tips, after a mark it's a condition.
    for text, cut in (
        (f"{REPORT} {award}", REPORT.index("tips")),
        (f"“{REPORT} {award}", 1),
    ):
        rows = [_entry("excess_if_any", source=text)]
        after = text.index("The award")
        assert arithmetic_step.leaves_more(rows, text, cut, text[cut:])
        assert not arithmetic_step.leaves_more(rows, text, after, text[after:])
        assert not arithmetic_step.leaves_more(rows, text, cut, text[cut:after])
        assert not arithmetic_step.leaves_more([], text, cut, text[cut:])


def test_a_passage_that_goes_on_after_the_provision_keeps_its_pair():
    text = (
        f"The worker shall report all income other than (a) the {IF_ANY} wages over "
        "rent and (b) the tips subject to a lien."
    )
    for passage, needed in ((text, True), (text.replace("subject to", "with"), False)):
        rows = [_entry("excess_if_any", source=passage)]
        branch = types.SimpleNamespace(start=0, end=len(passage), text=passage)
        assert rr.needs_pair(branch, passage, rows) is needed


HIDDEN = "\u00ad\u200b\u200e\u2060\ufeff\u115f\u3164\u034f"
HYPHENS = "-\u2010\u2011\u2012\u2013\u2212\ufe63\uff0d"


@pytest.mark.parametrize(
    ("step", "sentence"),
    [
        ("excess_if_any", "Pay the {}fered by the worker."),
        ("excess_if_any", "Pay the {}\u2019s wages."),
        ("excess_if_any", "Pay the non{} the wages."),
        ("excess_if_any", "Pay the {}\t the wages."),
        ("excess_if_any", "Pay the {}\u2014fered by the worker."),
        ("excess_if_any", "Pay the {}\u2014\n-fered by the worker."),
        ("excess_if_any", "Pay the {}\n\u115f-fered by the worker."),
        ("excess_if_any", "Pay the {} \u2800 the wages."),
        ("excess_if_any", "Pay th\u00e9 {} the wages."),
        ("excess_if_any", "Pay the\u00a0{} the wages."),
        ("excess_if_any", "Pay the {}\u00a0the wages."),
        *(
            ("excess_if_any", sentence.replace("~", sign))
            for sign in HYPHENS
            for sentence in (
                "Pay the {}~fered by the worker.",
                "Pay the {}~\nfered by the worker.",
                "Pay the {}\n~fered by the worker.",
                "Pay the non~{} the wages.",
                "Pay the non~\n {} the wages.",
                "Pay the non\n~ {} the wages.",
            )
        ),
        *(
            ("excess_if_any", sentence.replace("~", sign))
            for sign in HIDDEN
            for sentence in (
                "Pay the {} wages over the r~ent.",
                "Pay the {}\n~-fered by the worker.",
                "Pay the {}~fered by the worker.",
            )
        ),
    ],
)
def test_the_words_stand_by_themselves(monkeypatch, step, sentence):
    words = STEPS[step][1]
    text = f"(a) Award. {sentence.format(words)}"
    [*_, rule] = RIGHT[step]()
    rule = {**rule, **_rule(rule["name"], *[rule["versions"][0]["formula"]])}
    rule |= {"metadata": _excess(DIFFERENCE, quote=text[11:])["metadata"]}
    assert _does_nothing(monkeypatch, text, words, step, [rule])


def test_the_words_can_stand_beside_signs_of_a_sentence(monkeypatch):
    for sentence in (
        "Pay the {} the wages over the rent.",
        "Pay the {}\n$90 over the rent.",
        "Pay (as an)\n{}—\n(1) wages, over\n(2) rent.",
    ):
        text = f"(a) Award. {sentence.format(IF_ANY)}"
        monkeypatch.setitem(STEPS, "excess_if_any", (text, IF_ANY))
        rules = [_excess(DIFFERENCE, quote=text[11:])]
        assert _settled(monkeypatch, "excess_if_any", rules)


# -- more entries -------------------------------------------------------------


def test_an_entry_settles_its_own_place(monkeypatch):
    text = (
        f"{EXCESS}\n(b) Bonus. The bonus is the excess (if any) of $90 over the rent."
    )
    step, entry = _excess(DIFFERENCE), _entry("excess_if_any", source=text)
    [finding] = _pairs(_issues(monkeypatch, text, [step], entry))
    assert "paragraph (b)" in finding and "paragraph (a)" not in finding
    [finding] = _pairs(_issues(monkeypatch, text, [step], _entry("excess_if_any")))
    assert "paragraph (b)" in finding and "paragraph (a)" in finding


def test_two_places_of_a_clause_need_two_entries(monkeypatch):
    text = (
        f"(a) Award. The award is the excess (if any) of $500 over the wages {GREATER}."
    )
    entries = []
    for step, words in (("excess_if_any", IF_ANY), ("greater_of", GREATER)):
        monkeypatch.setitem(STEPS, step, (text, words))
        amounts = ["most", "levied_amount"] if step == "excess_if_any" else AMOUNTS
        entries.append(_entry(step, amounts=amounts))
    rules = [
        _rule("most", "500", kind="parameter"),
        _excess("max(0, most - levied_amount)", quote="the excess (if any) of $500"),
        *_levied("max(wages, rent)", quote=f"the wages {GREATER}"),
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
    second = {"physical_start": text.rindex(IF_ANY)}
    entries = [_entry("excess_if_any"), _entry("excess_if_any", **second)]
    both = _excess(DIFFERENCE, quote=text[11:], cites="(a) (b)")
    [finding] = _pairs(_issues(monkeypatch, text, [both], *entries))
    assert "paragraph (a)" in finding and "paragraph (b)" in finding
    [finding] = _pairs(_issues(monkeypatch, text, [both], entries[0]))
    assert "paragraph (a)" not in finding and "paragraph (b)" in finding
    # Two rules, each with a quote of its own place.
    entries[1] = _entry(
        "excess_if_any", rule="fee", amounts=["tips", "costs"], **second
    )
    excess = _excess(DIFFERENCE, quote=text[11 : text.index("(b)")])
    fee = _rule("fee", "max(0, tips - costs)", quote=text[text.index("The fee") :])
    fee["source"] = "99 CFR 9999.6(b)"
    assert not _pairs(_issues(monkeypatch, text, [excess, fee], *entries))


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
    assert not _pairs(_issues(monkeypatch, EXCESS, [_excess(DIFFERENCE)], *entries))


# -- the entry ----------------------------------------------------------------


@pytest.mark.parametrize(
    ("step", "words"),
    [
        ("greater_of", "(or, if greater, the adjusted rent of the worker)"),
        ("greater_of", "(or, if greater, the one two three four five six seven eight)"),
        ("greater_of", "(or, if greater, the take-home pay)"),
    ],
)
def test_the_printed_forms(step, words):
    [entry] = rr.parse(json.dumps(_entry(step, text=words)))
    place = arithmetic_step.cue({**entry, "physical_start": 0})
    assert words[slice(*place)].lower() == "if"


@pytest.mark.parametrize(
    ("step", "words"),
    [
        ("excess_if_any", "(if any)"),
        ("excess_if_any", "the excess (if any) of"),
        ("excess_if_any", "excess of"),
        ("excess_if_any", GREATER),
        ("greater_of", "(or, if less, the rent)"),
        ("greater_of", "(or, if greater, the -)"),
        ("greater_of", "(or, if greater, the rent -)"),
        ("greater_of", "(or, if greater, the rent- paid)"),
        ("greater_of", "(or, if greater, the rent) of"),
        ("greater_of", "(or, if greater, the rent if the worker is blind)"),
        ("greater_of", "(or, if greater, the rent or the wages)"),
        ("greater_of", "(or, if greater, the rent, reduced by $5)"),
        ("greater_of", "(or, if greater, the rent that is not taxed)"),
        ("greater_of", "(or, if greater, the rent where the worker lives)"),
        ("greater_of", "(or, if greater, the rent of a worker who is blind)"),
        ("greater_of", "(or, if greater, the rent excepting months abroad)"),
        ("greater_of", "(or, if greater, the rent notwithstanding the limit)"),
        (
            "greater_of",
            "(or, if greater, the one two three four five six seven eight nine)",
        ),
    ],
)
def test_other_words_are_no_entry(step, words):
    with pytest.raises((ValueError, RuntimeError)):
        rr.parse(json.dumps(_entry(step, text=words)))


def _step(**changes):
    return {"form": "excess_if_any", "rule": "excess", "amounts": AMOUNTS, **changes}


@pytest.mark.parametrize("step", list(STEPS))
@pytest.mark.parametrize(
    "changes",
    [
        {"step": "excess_if_any"},
        {"step": ["form", "rule", "amounts"]},
        {"step": _step(form="another_step")},
        {"step": _step(form=["excess_if_any"])},
        {"step": _step(rule="other/excess")},
        {"step": _step(rule="Excess")},
        {"step": _step(rule="if")},
        {"step": _step(rule=["excess"])},
        {"step": _step(unit="USD")},
        {"step": {"form": "excess_if_any", "rule": "excess"}},
        {"step": {"form": "excess_if_any", "amounts": AMOUNTS}},
        {"step": _step(amounts="wages")},
        {"step": _step(amounts={"wages": 1, "rent": 2})},
        {"step": _step(amounts=["wages"])},
        {"step": _step(amounts=["wages", "rent", "tips"])},
        {"step": _step(amounts=["wages", "wages"])},
        {"step": _step(amounts=["excess", "rent"])},
        {"step": _step(amounts=["wages", "1000"])},
        {"step": _step(amounts=["wages", "period_start"])},
        {"reviewer_must_verify": ["Is the amount right?"]},
        {"reviewer_must_verify": [questions[0] for questions in QUESTIONS.values()]},
        {"reviewer_must_verify": [questions[1] for questions in QUESTIONS.values()]},
        {"reviewer_must_verify": [questions[2] for questions in QUESTIONS.values()]},
        {"reviewer_must_verify": QUESTIONS["excess_if_any"][1:]},
        {"reviewer_must_verify": QUESTIONS["excess_if_any"][:-1]},
        {"reviewer_must_verify": QUESTIONS["greater_of"][:-1]},
        {"reviewer_must_verify": QUESTIONS["greater_of"][1:]},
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
    assert place["step"] == {"form": step, "rule": NAMES[step], "amounts": AMOUNTS}
    assert place["reviewer_must_verify"] == QUESTIONS[step]


def test_the_list_has_entries_of_this_kind_at_four_places_only():
    """An entry for any other place needs a decision of its own."""

    steps = [row for row in rr.load() if row["reading"] == "arithmetic_step"]
    assert [(row["citation_path"], row["physical_start"]) for row in steps] == [
        ("us/statute/26/32/a", 428),
        ("us/statute/26/32/a", 576),
        ("us/statute/26/32/i", 483),
        ("us/statute/26/32/i", 912),
    ]
