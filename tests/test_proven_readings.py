"""Readings that a law's own words prove. The modules are made up for the tests."""

import json

import pytest

from axiom_encode.harness import proven_readings, reviewed_readings
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

H3, H4 = "us/statute/26/1/h/3", "us/statute/26/1/h/4"
# 26 U.S.C. 1(h)(3) and (4), as the corpus stores them.
SUM = (
    "(A) net capital gain (determined without regard to paragraph (11)) reduced "
    "(but not below zero) by the sum of— (i) unrecaptured section 1250 gain, and "
    "(ii) 28-percent rate gain, plus"
)
ADJUSTED = (
    "For purposes of this subsection, the term “adjusted net capital gain” means "
    f"the sum of—\n\n{SUM}\n\n(B) qualified dividend income (as defined in "
    "paragraph (11))."
)
CLASS = (
    "For purposes of this subsection, the term “28-percent rate gain” means the "
    "excess (if any) of—\n\n(A) the sum of— (i) collectibles gain; and (ii) section "
    "1202 gain, over\n\n(B) the sum of— (i) collectibles loss; (ii) the net "
    "short-term capital loss; and (iii) the amount of long-term capital loss "
    "carried under section 1212(b)(1)(B) to the taxable year."
)
GAIN = "gain_taxed_at_28_percent_rate"


def rule(cite, name, formula, *quotes, places=("",), dtype="Money", kind="derived"):
    atoms = [
        dict(
            path="versions[0].formula",
            kind="formula",
            source=dict(corpus_citation_path=cite, excerpt=quote),
        )
        for quote in quotes
    ]
    number, *labels = cite.split("/")[3:]
    section = f"26 U.S.C. {number}" + "".join(f"({label})" for label in labels)
    return dict(
        name=name,
        kind=kind,
        entity="TaxUnit",
        dtype=dtype,
        period="Year",
        source=", ".join(section + place for place in places),
        metadata=dict(proof=dict(atoms=atoms)),
        versions=[dict(effective_from="2013-01-01", formula=formula)],
    )


def issues(cite, text, rules, cases):
    """The findings for these rules. Each case is (year, inputs, results)."""
    inputs = sorted({name for _year, given, _results in cases for name in given})
    payload = {
        "format": "rulespec/v1",
        "inputs": [
            dict(name=name, entity="TaxUnit", dtype="Money", period="Year")
            for name in inputs
        ],
        "rules": rules,
    }
    return sc.analyze_complete_source_unit(
        json.dumps(payload),
        text,
        corpus_citation_path=cite,
        test_cases=[
            dict(name=str(i), period=f"{year}-01-01", input=given, output=results)
            for i, (year, given, results) in enumerate(cases)
        ],
        extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
        extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
        extract_named_scalars=vp.extract_named_scalar_occurrences,
        numeric_value_is_grounded=vp.numeric_value_is_grounded,
    ).issues


def adjusted(change="", gain=GAIN):
    """A module for 1(h)(3), right or wrong in one way, and its cases."""
    special = f"unrecaptured_gain + {gain}"
    if change in ("omitted", "named rate", "yes or no", "unread helper"):
        special = "unrecaptured_gain"
    less = f"net_gain - ({special})"
    rules = [
        rule(H3, "net_gain_less_special_gains", less, SUM, places=["(a)", "(a)(i)"]),
        rule(
            H3,
            "net_gain_after_special_gains",
            "if net_gain_less_special_gains < 0: 0 else: net_gain_less_special_gains",
            SUM,
            places=["(a)"],
        ),
        rule(
            H3,
            "adjusted_net_capital_gain",
            "net_gain_after_special_gains + qualified_dividends",
            ADJUSTED,
            places=["", "(b)"],
        ),
    ]
    words = "(ii) 28-percent rate gain"
    if change == "yes or no":
        rules.append(rule(H3, "has_it", f"{gain} > 0", words, dtype="Judgment"))
    if change == "unread helper":
        rules.append(rule(H3, "helper", gain, words))
    if change == "named rate":
        rules.append(
            rule(H3, "class_rate", "0.28", words, dtype="Rate", kind="parameter")
        )
    cases = []
    # Two cases that differ in the class only, then the difference at zero.
    for net, unrecaptured, amount in ((100, 20, 30), (100, 20, 10), (50, 20, 30)):
        year = 2025 if change == "other year" and amount == 10 else 2024
        special = unrecaptured + (amount if gain in less else 0)
        if special == unrecaptured and net == 50:
            net = 20
        given = dict(
            net_gain=net, unrecaptured_gain=unrecaptured, qualified_dividends=5
        )
        results = dict(
            net_gain_less_special_gains=net - special,
            net_gain_after_special_gains=max(net - special, 0),
            adjusted_net_capital_gain=max(net - special, 0) + 5,
        )
        if change not in ("omitted", "named rate"):
            given[gain] = amount
        if change == "yes or no":
            results["has_it"] = "holds"
        if change == "unread helper":
            results["helper"] = amount
        cases.append((year, given, results))
    return rules, cases


@pytest.mark.parametrize(
    "gain",
    [
        GAIN,
        "section_911_28_percent_rate_gain",
        "capital_gains_28_percent_rate",
        "twenty_eight_percent_rate_gain",
    ],
)
def test_a_module_that_uses_the_class_needs_no_rate(gain):
    assert issues(H3, ADJUSTED, *adjusted(gain=gain)) == ()


@pytest.mark.parametrize(
    "change", ["omitted", "yes or no", "unread helper", "other year"]
)
def test_a_module_that_does_not_show_the_class_keeps_the_demand(change):
    (issue,) = issues(H3, ADJUSTED, *adjusted(change))
    assert issue.check == sc.CHECK_NUMERIC_RECALL_VALUE_UNNAMED.id
    assert "value 0.28 has no named scalar" in issue
    assert "For `28-percent rate gain`, show different results" in issue
    assert "Each amount that no other amount reads must" in issue
    assert "So must each amount that cites the whole unit." in issue


def test_another_name_keeps_the_demand():
    (issue,) = issues(H3, ADJUSTED, *adjusted(gain="collectibles_gain"))
    assert "matching 28 percent gain or" in issue


def test_a_module_that_names_the_rate_passes_as_before():
    assert issues(H3, ADJUSTED, *adjusted("named rate")) == ()


# The words of 1(h)(3) that each rule of `apart` quotes.
NET = SUM[: SUM.index(" (i)")]
BOTH = SUM[SUM.index("the sum of") : SUM.index(", plus")]
RESULT = (ADJUSTED[: ADJUSTED.index("\n")], "(B) qualified dividend income")
WHOLE, BOTH_ITEMS = ("", "(b)"), ("(a)(i)", "(a)(ii)")


def apart(change="", result=WHOLE, sum_cites=BOTH_ITEMS):
    """1(h)(3) with the sum of the two gains in a rule of its own.

    Each rule quotes only its own words, so just that sum quotes the class.
    """
    floor = "if reduced_gain < 0: 0 else: reduced_gain"
    less, reduced = {
        "": ("special_gains", floor),
        "unread": ("unrecaptured_gain", floor),
        "read in a comment": ("unrecaptured_gain", f"{floor} # not special_gains"),
        "read for the floor only": (
            "unrecaptured_gain",
            "if special_gains > net_gain: 0 else: reduced_gain",
        ),
        "read by nothing, gain used": (GAIN, floor),
    }[change]
    rules = [
        rule(
            H3, "special_gains", f"unrecaptured_gain + {GAIN}", BOTH, places=sum_cites
        ),
        rule(H3, "reduced_gain", f"net_gain - {less}", NET, places=["(a)"]),
        rule(H3, "gain_not_below_zero", reduced, NET, places=["(a)"]),
        rule(
            H3,
            "adjusted_net_capital_gain",
            "gain_not_below_zero + qualified_dividends",
            *(RESULT if "" in result else RESULT[1:]),
            places=result,
        ),
    ]
    cases = []
    # Two cases that differ in the class only, then the difference at zero.
    for zero, amount in ((False, 30), (False, 10), (True, 30)):
        given = {"unrecaptured_gain": 20, GAIN: amount, "qualified_dividends": 5}
        taken = given | {"special_gains": 20 + amount}
        net = taken[less] if zero else 100
        left = net - taken[less]
        results = dict(
            special_gains=20 + amount,
            reduced_gain=left,
            gain_not_below_zero=left,
            adjusted_net_capital_gain=left + 5,
        )
        cases.append((2024, given | dict(net_gain=net), results))
    return rules, cases


# What the result and the sum cite. A sum that nothing reads can cite the unit, and
# the wrong amount cite and quote only an item.
CITES = [(WHOLE, BOTH_ITEMS), (WHOLE, ("",)), (("(b)",), ("",))]


@pytest.mark.parametrize("result,sum_cites", CITES)
def test_a_rule_for_the_sum_that_the_result_uses(result, sum_cites):
    found = issues(H3, ADJUSTED, *apart("", result, sum_cites))
    assert not [i for i in found if "value 0.28 has no named scalar" in i]


def test_a_right_module_with_the_sum_in_a_rule_of_its_own_passes():
    assert issues(H3, ADJUSTED, *apart()) == ()


@pytest.mark.parametrize(
    "change",
    [
        "unread",
        "read in a comment",
        "read for the floor only",
        "read by nothing, gain used",
    ],
)
@pytest.mark.parametrize("result,sum_cites", CITES)
def test_a_right_sum_that_the_result_does_not_use_keeps_the_demand(
    change, result, sum_cites
):
    found = issues(H3, ADJUSTED, *apart(change, result, sum_cites))
    assert [i for i in found if "value 0.28 has no named scalar" in i]


@pytest.mark.parametrize("change,demanded", [("", False), ("unread", True)])
def test_a_check_that_adds_the_sum_back_does_not_hide_the_result(change, demanded):
    rules, cases = apart(change)
    total = "adjusted_net_capital_gain + 2 * special_gains"
    rules.append(rule(H3, "total", total, NET, places=["(a)"]))
    for _year, _given, results in cases:
        adjusted, special = (results[r["name"]] for r in (rules[3], rules[0]))
        results["total"] = adjusted + 2 * special
    found = [i for i in issues(H3, ADJUSTED, rules, cases) if "value 0.28 has" in i]
    assert bool(found) is demanded


@pytest.mark.parametrize(
    "note",
    [
        "# taken off in adjusted_net_capital_gain",
        "# adjusted_net_capital_gain takes the taxpayer's sum off",
    ],
)
@pytest.mark.parametrize("change,demanded", [("", False), ("unread", True)])
def test_a_name_in_a_comment_is_not_read(note, change, demanded):
    # The final amount cites only its items, so just the comment names it.
    rules, cases = apart(change, ("(a)", "(b)"))
    rules[0]["versions"][0]["formula"] += f" {note}"
    found = [i for i in issues(H3, ADJUSTED, rules, cases) if "value 0.28 has" in i]
    assert bool(found) is demanded


@pytest.mark.parametrize(
    "formula,read",
    [
        ("first + 1", True),
        ("1 # first", False),
        ('if kind == "first": 1 else: 0', False),
        ("if kind == 'first': 1 else: 0", False),
        ("1 # the taxpayer's\n+ first", True),
        ('if kind == "#": first else: 0', True),
        ("if applies: 1 else: 0", True),
    ],
)
def test_an_amount_is_read_only_by_its_name_in_the_formula(formula, read):
    rules = {
        "first": rule(H3, "first", "gain"),
        "second": rule(H3, "second", formula),
        "applies": rule(H3, "applies", "first > 0", dtype="Judgment"),
    }
    results = proven_readings._results(rules, {}, True)
    assert results == ({"second"} if read else {"first", "second"})


def test_a_rule_that_names_itself_is_still_a_result():
    rules = {"amount": rule(H3, "amount", "amount + 1")}
    assert proven_readings._results(rules, {}, True) == {"amount"}


def test_amounts_without_a_result_keep_the_demand():
    rules = {
        name: rule(H3, name, other, SUM)
        for name, other in (("first", "second"), ("second", "first"))
    }
    (row,) = proven_readings.rows(H3, ADJUSTED)
    assert proven_readings._quoting(row, ADJUSTED, rules) == {"first", "second"}
    assert proven_readings.groups(row, ADJUSTED, rules, {}) == []


@pytest.mark.parametrize("change,demanded", [("", False), ("unread", True)])
def test_each_amount_for_the_whole_unit_is_asked(change, demanded):
    # The total reads the amount and moves with the gain. Both cite the unit.
    rules, cases = apart(change)
    total = "adjusted_net_capital_gain + 2 * special_gains"
    rules.append(rule(H3, "total", total, RESULT[0]))
    for _year, _given, results in cases:
        results["total"] = (
            results["adjusted_net_capital_gain"] + 2 * results["special_gains"]
        )
    found = [i for i in issues(H3, ADJUSTED, rules, cases) if "value 0.28 has" in i]
    assert bool(found) is demanded


def test_the_whole_unit_has_one_result_or_each_amount_that_cites_it():
    rules = {
        name: rule(H3, name, reads)
        for name, reads in (("part", "gain"), ("whole", "part"), ("total", "whole"))
    }
    paths = {"part": {()}, "whole": {()}, "total": {("B",)}}
    assert proven_readings._results(rules, paths, False) == {"whole", "total"}
    assert proven_readings._results(rules, paths, True) == {"part", "whole", "total"}


def test_a_parameter_for_the_whole_unit_is_no_result():
    rules, cases = apart()
    rules.append(rule(H3, "least", "0", RESULT[0], kind="parameter"))
    floor = "if reduced_gain < least: least else: reduced_gain"
    rules[2]["versions"][0]["formula"] = floor
    found = issues(H3, ADJUSTED, rules, cases)
    assert not [i for i in found if "value 0.28 has" in i]


def test_a_module_without_an_amount_keeps_the_demand():
    rules = [rule(H3, "applies", f"{GAIN} > 0", ADJUSTED, dtype="Judgment")]
    cases = [
        (2024, {GAIN: amount}, {"applies": holds})
        for amount, holds in ((30, "holds"), (0, "not_holds"))
    ]
    found = issues(H3, ADJUSTED, rules, cases)
    assert [i for i in found if "value 0.28 has no named scalar" in i]


@pytest.mark.parametrize("quote,demanded", [(NET, False), (SUM, True)])
def test_every_amount_that_quotes_the_words_is_asked(quote, demanded):
    rules, cases = apart()
    # The result moves with the class. This amount, which it reads too, doesn't.
    rules.append(
        rule(H3, "most", "net_gain - unrecaptured_gain", quote, places=["(a)"])
    )
    formula = "min(most, gain_not_below_zero) + qualified_dividends"
    rules[3]["versions"][0]["formula"] = formula
    for _year, given, results in cases:
        results["most"] = given["net_gain"] - given["unrecaptured_gain"]
    found = [i for i in issues(H3, ADJUSTED, rules, cases) if "value 0.28 has" in i]
    assert bool(found) is demanded


def test_a_yes_or_no_rule_is_no_result():
    rules, cases = apart()
    rules.append(rule(H3, "applies", "net_gain > 0", RESULT[0], dtype="Judgment"))
    for _year, _given, results in cases:
        results["applies"] = "holds"
    assert issues(H3, ADJUSTED, rules, cases) == ()


@pytest.mark.parametrize("change", ["omitted", "yes or no"])
def test_amounts_that_stop_quoting_before_the_class_keep_the_demand(change):
    rules, cases = adjusted(change)
    for amount in rules[:3]:
        (atom,) = amount["metadata"]["proof"]["atoms"]
        atom["source"]["excerpt"] = SUM[: SUM.index(", and (ii)")]
    found = issues(H3, ADJUSTED, rules, cases)
    assert [i for i in found if "value 0.28 has no named scalar" in i]


@pytest.mark.parametrize(
    "change", ["", "another unit", "not its formula", "another place", "yes or no"]
)
def test_which_rules_quote_the_words(change):
    text = f"{ADJUSTED}\n\nThe end."
    amount = rule(H3, "amount", GAIN, "(ii) 28-percent rate gain")
    (atom,) = amount["metadata"]["proof"]["atoms"]
    if change == "another unit":
        atom["source"]["corpus_citation_path"] = H4
    if change == "not its formula":
        atom["path"] = "versions[0].effective_from"
    if change == "another place":
        atom["source"]["excerpt"] = "The end."
    if change == "yes or no":
        amount["dtype"] = "Judgment"
    rules = {"amount": amount, "result": rule(H3, "result", "amount")}
    (row,) = proven_readings.rows(H3, text)
    asked = proven_readings.groups(row, text, rules, {})
    one = {"amount"}
    assert asked == ([(set(), "result")] if change else [(one, "result"), (one, None)])


def definition(name="twenty_eight_percent_rate_gain", amounts=(70, 90)):
    over = "collectibles_loss + short_term_loss + carried_loss"
    rules = [
        rule(
            H4,
            name,
            f"max(0, collectibles_gain + section_1202_gain - ({over}))",
            CLASS,
        )
    ]
    given = dict(section_1202_gain=5, collectibles_loss=3, short_term_loss=4)
    cases = [
        (2024, given | dict(collectibles_gain=g, carried_loss=8), {name: g - 10})
        for g in amounts
    ]
    return rules, cases


def test_the_definition_names_its_own_result():
    assert not [i for i in issues(H4, CLASS, *definition()) if "0.28" in i]


@pytest.mark.parametrize(
    "change", [dict(name="special_gain"), dict(amounts=(70,)), dict(amounts=(70, 70))]
)
def test_a_definition_without_its_name_or_a_changed_result(change):
    found = issues(H4, CLASS, *definition(**change))
    (issue,) = [i for i in found if "value 0.28 has" in i]
    # Its rule needs the name. An operand of that name would be a wrong input.
    assert "name the rule for the result with 28 percent gain or" in issue
    assert "read operand" not in issue
    assert "So must an amount that cites the whole unit, unless" in issue


def test_the_helpers_of_the_definition_need_no_name():
    rules, cases = definition()
    gains, losses = "collectibles_gain + section_1202_gain", "collectibles_loss"
    losses += " + short_term_loss + carried_loss"
    (name,) = cases[0][2]
    rules[0]["versions"][0]["formula"] = "max(0, all_gains - all_losses)"
    rules += [
        rule(H4, "all_gains", gains, CLASS, places=["(a)"]),
        rule(H4, "all_losses", losses, CLASS, places=["(b)"]),
    ]
    for _year, given, results in cases:
        results["all_losses"] = 15
        results["all_gains"] = given["collectibles_gain"] + 5
        assert results[name] == results["all_gains"] - 15
    assert not [i for i in issues(H4, CLASS, rules, cases) if "0.28" in i]


@pytest.mark.parametrize(
    "formula,demanded",
    [
        ("twenty_eight_percent_rate_gain", False),
        ("collectibles_gain", True),
        ("if twenty_eight_percent_rate_gain > 0: 1 else: 0", True),
    ],
)
def test_the_result_of_the_definition_uses_its_rule(formula, demanded):
    rules, cases = definition()
    rules[0]["source"] += "(A)"
    rules.append(rule(H4, "special_gain", formula, CLASS.split("\n")[0]))
    for _year, given, results in cases:
        (gain,) = results.values()
        results["special_gain"] = {
            "collectibles_gain": given["collectibles_gain"],
            "twenty_eight_percent_rate_gain": gain,
        }.get(formula, 1)
    found = [i for i in issues(H4, CLASS, rules, cases) if "0.28" in i]
    assert bool(found) is demanded


@pytest.mark.parametrize(
    "amounts,others", [((70, 90), (60, 200)), ((90, 70), (200, 60))]
)
def test_both_cases_must_move_with_the_defined_class(amounts, others):
    rules, cases = definition(amounts=amounts)
    rules[0]["source"] += "(A)"
    formula = "min(twenty_eight_percent_rate_gain, other_gain)"
    rules.append(rule(H4, "special_gain", formula, CLASS.split("\n")[0]))
    for (_year, given, results), other in zip(cases, others):
        (gain,) = results.values()
        given["other_gain"] = other
        results["special_gain"] = min(gain, other)
    assert any("0.28" in i for i in issues(H4, CLASS, rules, cases))


@pytest.mark.parametrize("use", ["", " + 0 * twenty_eight_percent_rate_gain"])
def test_an_input_with_the_name_of_the_defined_class_shows_nothing(use):
    rules, cases = definition("special_gain")
    formula = rules[0]["versions"][0]["formula"]
    formula = formula.replace("collectibles_gain", GAIN)
    rules[0]["versions"][0]["formula"] = formula
    if use:
        rules[0]["name"] = "twenty_eight_percent_rate_gain"
        rules[0]["source"] += "(A)"
        rules.append(rule(H4, "special_gain", GAIN + use, CLASS.split("\n")[0]))
    for _year, given, results in cases:
        given[GAIN] = given.pop("collectibles_gain")
        if use:
            results["twenty_eight_percent_rate_gain"] = results["special_gain"]
            results["special_gain"] = given[GAIN]
    assert any("0.28" in i for i in issues(H4, CLASS, rules, cases))


@pytest.mark.parametrize(
    "use,demanded",
    [
        ("+ twenty_eight_percent_rate_gain", False),
        ("- twenty_eight_percent_rate_gain", False),
        ("+ 0 * twenty_eight_percent_rate_gain", True),
        ("+ min(twenty_eight_percent_rate_gain, 5)", True),
    ],
)
def test_the_result_of_the_definition_moves_with_the_class(use, demanded):
    rules, cases = definition()
    rules[0]["source"] += "(A)"
    rules.append(rule(H4, "special_gain", f"other_gain {use}", CLASS.split("\n")[0]))
    for (_year, given, results), other in zip(cases, (100, 150)):
        (gain,) = results.values()
        given["other_gain"] = other
        results["special_gain"] = other + {"+ t": gain, "- t": -gain, "+ 0": 0}.get(
            use[:3], 5
        )
    found = [i for i in issues(H4, CLASS, rules, cases) if "0.28" in i]
    assert bool(found) is demanded


@pytest.mark.parametrize(
    "text",
    [
        "and 28-percent rate gain shall each be determined",
        "28\u2011percent  rate\ngain",
        "(28-Percent Rate Gain)",
    ],
)
def test_the_class_is_read(text):
    (row,) = proven_readings.rows("us/statute/26/911/f", text)
    start, end = reviewed_readings.span(row)
    assert text[start:end] == row["text"]
    assert not row["defines"]


@pytest.mark.parametrize(
    "text",
    [
        "28 percent of the amount of taxable income",
        "28 percent rate gain",
        "a 28-percent rate on gain",
        "25-percent rate gain",
        "128-percent rate gain",
        "28-percent rate gain-sharing",
        "28-percent rate gains",
    ],
)
def test_other_words_are_not_the_class(text):
    assert not [*proven_readings.rows("us/statute/26/1/h", text)]


def test_a_long_list_of_places_keeps_the_demand():
    text = "28-percent rate gain, "
    assert len(reviewed_readings.lookup(H3, text * 20)) == 20
    assert not reviewed_readings.lookup(H3, text * 21)


@pytest.mark.parametrize(
    "cite", [None, "", "us/statute/42/1/h", "us-ca/statute/26/1/h"]
)
def test_other_laws_have_no_such_class(cite):
    assert not reviewed_readings.lookup(cite, ADJUSTED)


def test_the_rate_itself_stays_demanded():
    text = f"{ADJUSTED}\n\nThe tax is 28 percent of the rest."
    found = issues(H3, text, *adjusted())
    assert any("value 0.28 has no named scalar" in issue for issue in found)


def test_a_finding_about_other_words_gets_no_hint():
    rules, cases = adjusted("named rate")
    found = issues(H3, ADJUSTED, rules, cases[:2])
    assert found and not any("28-percent rate gain`, show" in i for i in found)


def reviewed(cite, text, phrase, **fields):
    """An entry as the registry reads it from its file."""
    row = dict(
        citation_path=cite,
        source_text_sha256=reviewed_readings.text_sha256(text),
        physical_start=text.index(phrase),
        text=phrase,
        reading="names_a_class",
        operand_words=[["net", "gain"]],
        reason="Synthetic",
        not_examined=["meaning"],
        reviewer_must_verify=["meaning"],
        author="A",
        reviewer="Model B",
        reviewed_at="2026-01-01",
        review_evidence="docs/validator-checks.md",
    )
    (entry,) = reviewed_readings.parse(json.dumps(row | fields))
    return entry


def test_a_reviewed_entry_for_the_place_wins(monkeypatch):
    entry = reviewed(H3, ADJUSTED, "28-percent rate gain")
    monkeypatch.setattr(reviewed_readings, "load", lambda: (entry,))
    assert reviewed_readings.lookup(H3, ADJUSTED) == (entry,)


def test_a_reviewed_entry_for_another_place_stands_beside_it(monkeypatch):
    entry = reviewed(H3, ADJUSTED, "net capital gain")
    monkeypatch.setattr(reviewed_readings, "load", lambda: (entry,))
    proven = tuple(proven_readings.rows(H3, ADJUSTED))
    assert len(proven) == 1 and "reviewer" not in proven[0]
    assert reviewed_readings.lookup(H3, ADJUSTED) == (entry, *proven)
