"""A reviewed entry names the items of a list under a bare "if" and the result they turn.

Made-up law, rules, cases and entries. The cases take every combination of the facts, so
no answer depends on a case that is missing.
"""

from __future__ import annotations

import copy
import itertools
import json
import runpy
import sys
from pathlib import Path

import pytest

from axiom_encode.harness import decided_elsewhere
from axiom_encode.harness import reviewed_readings as rr
from tests.pair_cases import CITATION, MODULE, pair_finding

LINE = "(2) A person is treated as single if—"
ITEMS = [
    "the person files alone",
    "a child lives with the person",
    "the spouse lives elsewhere",
]
LAW = (
    f"(1) A grant is paid.\n{LINE}\n(A) {ITEMS[0]};\n(B) {ITEMS[1]}; and\n(C) {ITEMS[2]}."
    "\n(3) A person with income gets no grant."
)
GRANT, INCOME = "A grant is paid", "A person with income gets no grant"
FILES, CHILD, ELSEWHERE, WED, EARNS = FACTS = [
    "files_alone",
    "child_lives_with_person",
    "spouse_lives_elsewhere",
    "is_married",
    "has_income",
]
A, B, C, SINGLE, MARRIED = "item_a", "item_b", "item_c", "treated_single", "married"


def rule(name, formula, quote=GRANT, cite=CITATION, **change):
    source = {"corpus_citation_path": cite, "excerpt": quote}
    atom = {"path": "versions[0].formula", "kind": "condition", "source": source}
    return {
        "name": name,
        "kind": "derived",
        "entity": "Person",
        "dtype": "Judgment",
        "period": "Month",
        "metadata": {"proof": {"atoms": [atom]}},
        "versions": [{"effective_from": "2020-01-01", "formula": formula}],
    } | change


def file(
    joined=f"{A} and {B} and {C}", result=f"{WED} and not {SINGLE}", more=(), **own
):
    """Rules for the three items, the one that joins them, and one that reads it."""
    return [
        rule(A, own.get("a", FILES), own.get("quote", ITEMS[0])),
        rule(B, own.get("b", CHILD), ITEMS[1]),
        rule(C, own.get("c", ELSEWHERE), ITEMS[2]),
        rule(SINGLE, joined, LINE),
        *([rule(MARRIED, result)] if result else []),
        *more,
    ]


def entry(items=ITEMS, join="all", way="lowers", result=MARRIED, law=LAW, line=LINE):
    row = {
        "citation_path": CITATION,
        "source_text_sha256": rr.text_sha256(law),
        "physical_start": law.index(line),
        "text": line,
        "reading": "decided_elsewhere",
        "decided_by": {join: list(items), way: f"{MODULE}#{result}"},
        "reason": "Made up",
        "not_examined": ["Meaning"],
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
    }
    return row | {"reviewer_must_verify": decided_elsewhere.questions(row)}


def answers(rules, given):
    """What the rules answer for some facts, each rule after the ones that it reads."""
    values = dict(given)
    for one in rules:
        if one["kind"] in ("derived", "parameter"):
            formula = one["versions"][0]["formula"]
            values[one["name"]] = eval(formula, {"__builtins__": {}}, values)  # noqa: S307
    return values


def cases(rules, facts=FACTS):
    found = []
    for bits in itertools.product((False, True), repeat=len(facts)):
        given = dict(zip(facts, bits))
        values = answers(rules, given)
        output = {
            f"{MODULE}#{one['name']}": ("not_holds", "holds")[values[one["name"]]]
            if one["dtype"] == "Judgment"
            else values[one["name"]]
            for one in rules
            if one["kind"] == "derived"
        }
        inputs = {f"{MODULE}#input.{name}": value for name, value in given.items()}
        found.append({"period": "2026-08", "input": inputs, "output": output})
    return found


def shown(*args, **more):
    return not lack(*args, **more)


def lack(rules, row=None, law=LAW, stated=None, facts=FACTS, **payload):
    payload = {"rules": rules, "inputs": [{"name": f} for f in facts]} | payload
    tests = cases(rules, facts) if stated is None else stated
    row = row or entry(law=law)
    assert decided_elsewhere.valid(row)
    return decided_elsewhere.missing(row, law, copy.deepcopy(payload), tests)


ANY = f"{A} or {B} or {C}"
MONEY = {"dtype": "Money"}


@pytest.mark.parametrize(
    ("rules", "row"),
    [
        (file(), entry()),
        # A rule between the two, and a result in money.
        (file(result=None, more=[rule("step", f"not {SINGLE}"), rule(MARRIED, f"{WED} and step")]), entry()),
        (file(more=[rule("grant", f"0 if {MARRIED} else 500", **MONEY)]), entry(way="raises", result="grant")),
        # The rule that joins them is the last one.
        (file(result=None), entry(way="raises", result=SINGLE)),
        # What stands above the result moves both ways.
        (file(more=[rule("grant", f"({MARRIED} and {EARNS}) or (not {MARRIED} and not {EARNS})")]), entry()),
        # An item's rule can compare and count.
        (file(a=f"({FILES} + 0) >= 1"), entry()),
    ],
)  # fmt: skip
def test_a_file_that_joins_the_items_as_the_page_does(rules, row):
    assert shown(rules, row)


@pytest.mark.parametrize(
    "rules",
    [
        file(ANY),
        file(f"{A} and ({B} or {C})"),
        file(f"{A} and {B}"),
        file(f"not ({A} and {B} and {C})"),
        file(f"{A} and {B} and {C} and {WED}"),
        file(f"{A} and {B} and {ELSEWHERE}"),
        # The rule of an item: another fact of the list, no fact, or two items.
        file(c=CHILD),
        file(c=f"{ELSEWHERE} and not {ELSEWHERE}"),
        file(quote=f"{ITEMS[0]};\n(B) {ITEMS[1]}"),
        file(quote=GRANT),
        # The result.
        file(result=f"{WED} and {SINGLE}"),
        file(result=WED),
        file(result=f"{WED} and ({SINGLE} or not {SINGLE})"),
        file(result=f"{WED} and not ({SINGLE} and not {A})"),
        file(result=f"{WED} and not ({SINGLE} and not {ELSEWHERE})"),
        file(result=f"{WED} and not {SINGLE} and {FILES}"),
        # Another way up.
        file(more=[rule("other", SINGLE)]),
        file(result=WED, more=[rule("other", f"not {SINGLE}")]),
        file(more=[{**rule("other", SINGLE), "versions": [], "formula": SINGLE}]),
        file(more=[{**rule("other", EARNS), "versions": []}]),
        file(more=[{**rule("other", EARNS), "default": SINGLE}]),
        file(more=[{**rule("other", EARNS), "derived_relation": {"where": SINGLE}}]),
    ],
)
def test_another_file_keeps_the_demand(rules):
    runnable = [one for one in rules if one["versions"]]
    assert not shown(rules, stated=cases(runnable))


def test_one_of_the_items_is_enough_where_the_page_joins_them_by_or():
    law = LAW.replace("; and", "; or")
    row = entry(join="any", law=law)
    assert shown(file(ANY), row, law)
    for joined in (f"{A} and {B} and {C}", f"{A} or {B}", f"{A} or {B} and {C}"):
        assert not shown(file(joined), row, law)
    # The page's word for the join is the entry's.
    assert not shown(file(ANY), entry(join="any"))


def test_a_result_that_moves_the_other_way_keeps_the_demand():
    assert not shown(file(), entry(way="raises"))
    assert not shown(file(result=None), entry(way="lowers", result=SINGLE))
    grant = [rule("grant", f"500 if {MARRIED} else 0", **MONEY)]
    assert not shown(file(more=grant), entry(way="raises", result="grant"))
    both = [rule("grant", f"({SINGLE} and {EARNS}) or (not {SINGLE} and not {EARNS})")]
    for way in ("raises", "lowers"):
        assert not shown(file(result=None, more=both), entry(way=way, result="grant"))


def test_the_rule_that_joins_them_is_the_result_only_if_no_rule_reads_it():
    assert not shown(file(), entry(way="raises", result=SINGLE))


def test_the_rule_of_an_item_quotes_this_page_at_the_item():
    elsewhere = file()
    elsewhere[2] = rule(C, ELSEWHERE, f"It counts if {ITEMS[2]}.", "us/statute/9/1")
    assert not shown(elsewhere)
    elsewhere[2] = rule(C, ELSEWHERE, ITEMS[2], "us/statute/9/1")
    assert not shown(elsewhere)
    # A quote of the section above holds the words too, but not at their place.
    elsewhere[2] = rule(C, ELSEWHERE, f"(a) {ITEMS[2]}", "us/statute/7/9999")
    assert not shown(elsewhere)
    elsewhere[2] = rule(C, ELSEWHERE, f"and\n(C) {ITEMS[2]}")
    assert shown(elsewhere)


@pytest.mark.parametrize(
    "change",
    [
        {"dtype": "Boolean"},
        {"kind": "parameter"},
        {"default": True},
        {"indexed_by": "size"},
        {"entity": "Household"},
        {"period": "Year"},
        {"versions": [rule(A, FILES)["versions"][0] | {"values": {"1": 2}}]},
        {"versions": rule(A, FILES)["versions"] * 2},
    ],
)
def test_the_rule_of_an_item_is_a_plain_yes_or_no(change):
    rules = file()
    assert shown(rules, stated=four())
    rules[0] |= change
    assert "derived Judgment with one" in (found := lack(rules, stated=four())) or (
        "one entity and one period" in found
    )


@pytest.mark.parametrize(
    "change",
    [
        {"kind": "parameter"},
        {"kind": "data_relation"},
        {"versions": rule(MARRIED, f"{WED} and not {SINGLE}")["versions"] * 2},
        {
            "versions": [
                *rule(MARRIED, f"{WED} and not {SINGLE}")["versions"],
                {"effective_from": "2030-01-01", "formula": WED},
            ]
        },
    ],
)
def test_the_result_is_derived_and_has_one_version(change):
    rules = file()
    rules[-1] |= change
    assert not shown(rules, stated=four())


def test_the_result_reads_the_joining_rule_also_where_two_rules_read_each_other():
    circle = [rule("one", f"two and {SINGLE}"), rule("two", "one")]
    assert not shown(file(result=WED, more=circle), stated=four())


def test_no_other_field_of_a_version_names_these_rules():
    for name in (A, SINGLE, MARRIED):
        other = rule("other", EARNS)
        other["versions"][0]["values"] = {"1": name}
        assert not shown(file(more=[other]), stated=four())


def paged(*lines, line=LINE):
    return "\n".join([line, *lines])


ONE, TWO, THREE = "the person files", "a child is here", "the spouse is gone"
FIRST, ONCE = "stands directly between the line and an item", "each item once below"
ABC = [f"(A) {ONE};", f"(B) {TWO};", f"(C) {THREE}."]
AND_C = [f"(A) {ONE};", f"(B) {TWO}; and", f"(C) {THREE}."]
LATE = "(D) it is late."


@pytest.mark.parametrize(
    ("law", "items", "join", "lacks"),
    [
        (paged(f"(i) {ONE}, or", f"(ii) {TWO}, or", f"(iii) {THREE}."), None, "any", None),
        (paged(f"(1) {ONE}", f"(2) {TWO}", f"(3) {THREE}"), None, "any", None),
        (paged(f"(1) {ONE}", f"(2) {TWO}", f"(3) {THREE}"), None, "all", None),
        (paged(f"(I) {ONE}, and—", f"(II) {TWO}, AND", f"(III) {THREE}"), None, "all", None),
        (paged(f"(a) {ONE}, (b) {TWO} or (c) {THREE}.", "(6) A fee is due."), None, "any", None),
        (paged(*ABC, "(3) A fee is due.", "It is low."), None, "any", None),
        # An item is taken whole, with a list and a sentence in it.
        (paged(f"(a) {ONE} (see (b) or (d));", f"(b) {TWO}:", "(1) now, or", "(2) then; or", f"(c) {THREE}. It counts."), [f"{ONE} (see (b) or (d))", f"{TWO}: (1) now, or (2) then", f"{THREE}. It counts"], "any", None),
        # The page joins them otherwise. What an item leaves out or holds hides no join.
        (paged(f"(i) {ONE}, or", f"(ii) {TWO}, or", f"(iii) {THREE}."), None, "all", 0),
        (paged(*AND_C), None, "any", 1),
        (paged(ABC[0], f"(B) {TWO}; AND", ABC[2]), None, "any", 1),
        (paged(ABC[0], f"(B) {TWO}; and/or", ABC[2]), None, "any", 1),
        (paged(ABC[0], f"(B) {TWO}; and/or", ABC[2]), None, "all", 1),
        (paged(ABC[0], f"(B) {TWO}; and or", ABC[2]), None, "any", 1),
        *((paged(*AND_C), [ONE, f"{TWO}{end}", THREE], join, 1) for end in ("; and", "; an", "; and (C", "; a") for join in ("any", "all")),
        (paged(ABC[0], f"(B) {TWO}; and—", ABC[2]), [ONE, f"{TWO}; and—", THREE], "any", 1),
        (paged(ABC[0], f"(B) {TWO}; AND", ABC[2]), [ONE, f"{TWO}; AND", THREE], "any", 1),
        # An item is cut inside a word or before its end.
        (paged("(A) the worker has a creditor;", "(B) the household files; AND", "(C) rent is due."), ["the worker has a credit", "the household files"], "all", 0),
        (paged("(A) the worker has a creditor;", "(B) the household files; or", "(C) rent is due."), ["the worker has a credit", "the household files", "rent is due"], "any", 0),
        (paged(f"(A) {ONE} today;", *ABC[1:]), None, "any", 0),
        (paged(*ABC[:2], f"(C) {THREE}. A home counts."), None, "any", 2),
        (paged(*ABC), [ONE, TWO, THREE[:-1]], "any", 2),
        (paged(f"(A) {ONE};", "(B) it is late. Then a child is here;", ABC[2]), None, "any", 0),
        # A mark without punctuation in front, or marks of two lists.
        (paged(ABC[0], f"(B) {TWO} (C) {THREE}."), None, "any", 1),
        (paged(ABC[0], f"(B) {TWO}(C) {THREE}."), None, "any", 1),
        (paged(ABC[0], f"(B) {TWO}; or(C) {THREE}."), None, "any", 1),
        (paged(*ABC[:2], f"(C) {THREE}. (3) A fee is due."), None, "any", 2),
        (paged(*ABC[:2], f"(iii) {THREE}."), None, "any", 1),
        (paged(ABC[0], f"(b) {TWO};", ABC[2]), None, "any", 0),
        # An item is missing: between two, at the end, or inside the words of another.
        (paged(ABC[0], "(B) it is late;", f"(C) {TWO};", f"(D) {THREE}."), None, "any", 0),
        (paged(ABC[0], "(B) it is late;", f"(C) {TWO};", f"(D) {THREE}."), [f"{ONE}; (B) it is late", TWO, THREE], "any", 0),
        (paged(*ABC[:2], f"(C) {THREE}; or", LATE), None, "any", 2),
        (paged(*ABC[:2], f"(C) {THREE};", LATE), None, "any", 2),
        (paged(*ABC[:2], f"(C) {THREE}.", LATE), None, "any", 2),
        (paged(*ABC[:2], f"(C) {THREE}.", "(E) it is late."), None, "any", 2),
        (paged(*ABC[:2], f"(C) {THREE}; or", LATE), [ONE, TWO, f"{THREE}; or (D) it is late"], "any", 2),
        (paged(*ABC[:2], f"(C) {THREE} {LATE}"), [ONE, TWO, f"{THREE} (D) it is late"], "any", 2),
        (paged(*ABC[:2], f"(C) {THREE}; or", LATE), [ONE, TWO, f"{THREE}; or (D)"], "any", 2),
        (paged(*AND_C), [ONE, TWO], "all", 1),
        # The last item goes on in a list of its own or on a new line.
        (paged(*ABC[:2], f"(C) {THREE}:", "(i) today, or", "(ii) then; or", LATE), None, "any", 2),
        (paged(*ABC, "and the household applies."), None, "any", 2),
        # The first mark is another one, or doesn't stand directly behind the line.
        (paged("(A) it is late;", f"(B) {ONE};", f"(C) {TWO};", f"(D) {THREE}."), None, "any", FIRST),
        (paged(f"(D) {ONE};", f"(E) {TWO};", f"(F) {THREE}."), None, "any", FIRST),
        (paged(f"(A) if {ONE};", *ABC[1:]), None, "any", FIRST),
        (paged(f"{ONE};", f"{TWO};", THREE), None, "any", FIRST),
        (paged("in a year when", *ABC), None, "any", FIRST),
        # The entry's words: another order, twice on the page, or nowhere.
        (paged(*ABC), [TWO, ONE, THREE], "any", ONCE),
        (paged(*ABC[:2], f"(C) {THREE}. So {TWO}."), None, "any", ONCE),
        (paged(*ABC), [ONE, TWO, "the spouse left"], "any", ONCE),
        (paged(*ABC), [ONE, "a child is", "child is here"], "any", ONCE),
    ],
)  # fmt: skip
def test_the_page_prints_the_items_as_one_list(law, items, join, lacks):
    items = items or [ONE, TWO, THREE]
    word, rules = {"any": " or ", "all": " and "}[join], file()
    rules[3] = rule(SINGLE, word.join([A, B, C][: len(items)]), LINE)
    for one, words in zip(rules, items):
        one["metadata"] = rule("x", "x", words)["metadata"]
    if len(items) == 2:
        del rules[2]
    found = lack(rules, entry(items, join, law=law), law)
    if lacks is None:
        assert not found
    elif isinstance(lacks, str):
        assert lacks in found
    else:
        end = lacks + 1 == len(items)
        start = "the list ends right behind" if end else "between"
        assert found.startswith(f"{start} `{items[lacks]}`")


def test_no_item_stands_above_the_line():
    law = (
        f"(1) It counts that {ITEMS[0]}.\n{LINE}\n(A) {ITEMS[1]}; and\n(B) {ITEMS[2]}."
    )
    rules = file()
    assert not shown(rules, entry(law=law), law)
    del rules[0]
    rules[2] = rule(SINGLE, f"{B} and {C}", LINE)
    assert shown(rules, entry(ITEMS[1:], law=law), law)


def four(more=lambda number: {}, beside=lambda number: {}, period="2026-08"):
    """All items met, then each one not met; the result follows the rule that joins them."""
    found = []
    for number in range(4):
        met = [place != number for place in range(1, 4)]
        output = dict(zip((A, B, C, SINGLE), [*met, all(met)])) | {
            MARRIED: not all(met)
        }
        output |= more(number)
        found.append(
            {
                "period": period(number) if callable(period) else period,
                "input": {f"{MODULE}#input.{WED}": True} | beside(number),
                "output": {
                    f"{MODULE}#{name}": {True: "holds", False: "not_holds"}[value]
                    if isinstance(value, bool)
                    else value
                    for name, value in output.items()
                },
            }
        )
    return found


def test_four_cases_are_enough_and_each_is_needed():
    assert shown(file(), stated=four())
    for number in range(4):
        assert not shown(
            file(), stated=[c for n, c in enumerate(four()) if n != number]
        )


OTHER = "us:statutes/7/9998"


def test_what_is_read_beside_is_the_same_in_both_cases():
    def beside(address):
        return lambda number: {address: number > 0}

    other = {"imports": [f"{OTHER}#elsewhere"]}
    assert shown(file(), stated=four(), **other)
    for address in (
        f"{MODULE}#input.{WED}",
        f"{OTHER}#input.{WED}",
        f"{OTHER}#x.input.{WED}",
    ):
        assert not shown(file(), stated=four(beside=beside(address)), **other)
    # A fact that no rule on the way reads can differ, a declared one can't be missing.
    assert shown(file(), stated=four(beside=beside(f"{MODULE}#input.{EARNS}")))
    assert not shown(file(), stated=four(), facts=[f for f in FACTS if f != WED])


def test_a_fact_with_two_addresses_is_the_same_only_if_each_has_its_value():
    here, there = f"{MODULE}#input.{WED}", f"{OTHER}#input.{WED}"
    rules = file(result=f"{WED} or ({SINGLE} and not {SINGLE})")

    def given(first, others):
        return [c | {"input": others if n else first} for n, c in enumerate(four())]

    moved = given({here: False, there: True}, {there: False, here: True})
    assert "two cases" in lack(rules, stated=moved)
    # One that a case leaves out isn't the same as one that it gives elsewhere.
    assert "two cases" in lack(rules, stated=given({there: True}, {here: True}))
    same = given({there: False, here: True}, {here: True, there: False})
    assert shown(file(), stated=same)


def test_a_result_of_another_module_is_read_beside_through_a_rule_of_its_own():
    other = {"imports": [f"{OTHER}#elsewhere"]}
    direct = file(result=f"{WED} and elsewhere and not {SINGLE}")
    assert not shown(direct, stated=four(), **other)
    handed = file(
        result=f"{WED} and here and not {SINGLE}", more=[rule("here", "elsewhere")]
    )
    assert not shown(handed, stated=four(), **other)
    assert shown(handed, stated=four(lambda number: {"here": True}), **other)
    assert not shown(handed, stated=four(lambda number: {"here": number > 0}), **other)


def test_a_name_behind_a_path_is_read_too():
    path = f"rules/{SINGLE}"
    assert not shown(file(more=[rule("other", path)]), stated=four())
    assert not shown(file(result=f"{WED} and not {path}"), stated=four())


def test_a_parameter_is_the_same_and_a_list_never_is():
    limit = rule("limit", "2", kind="parameter")
    read = f"{WED} and size < limit and not {SINGLE}"
    size = {f"{MODULE}#input.size": 1}
    facts = [*FACTS, "size"]
    counted = file(result=read, more=[limit])
    assert shown(counted, stated=four(beside=lambda number: size), facts=facts)
    # A table is a parameter too, and the rule that reads it names its index.
    table = rule("limit", "", kind="parameter", indexed_by="size")
    table["versions"][0] = {"effective_from": "2020-01-01", "values": {"1": 2}}
    looked = f"{WED} and size < limit[size] and not {SINGLE}"
    counted = file(result=looked, more=[table])
    assert shown(counted, stated=four(beside=lambda number: size), facts=facts)

    def grows(number):
        return {f"{MODULE}#input.size": number + 1}

    assert not shown(counted, stated=four(beside=grows), facts=facts)
    # One that reads a fact can change with it.
    moving = rule("limit", f"2 if {EARNS} else 1", kind="parameter")
    counted = file(result=read, more=[moving])
    assert not shown(counted, stated=four(beside=lambda number: size), facts=facts)
    assert "parameters that read no other name (not limit)" in lack(
        counted, stated=four(beside=lambda number: size), facts=facts
    )
    # That holds also if the cases state its value.
    given = four(lambda number: {"limit": 2}, lambda number: size)
    assert "(not limit)" in lack(counted, stated=given, facts=facts)
    persons = {"name": "persons", "kind": "data_relation"}
    rows = {f"{MODULE}#relation.persons": [{f"{MODULE}#input.age": 7}]}
    counted = file(result=f"len(persons) < 2 and not {SINGLE}", more=[persons])
    assert not shown(counted, stated=four(beside=lambda number: rows))


def test_a_fact_read_beside_stands_in_no_row_of_a_list():
    persons = {"name": "persons", "kind": "data_relation"}
    here, there = f"{MODULE}#input.{WED}", f"{OTHER}#input.{WED}"

    def rows(key):
        row = {key: True}
        return four(
            beside=lambda number: {f"{MODULE}#relation.persons": [row] * number}
        )

    for key in (here, there):
        found = lack(file(more=[persons]), stated=rows(key))
        assert "(1 different cases count now; one doesn't: ValueError" in found
        assert f"{key} inside the rows of a list" in found
    # Another fact can stand there, also one that an item reads.
    for name in ("age", FILES):
        assert shown(file(more=[persons]), stated=rows(f"{OTHER}#input.{name}"))


def test_a_period_is_the_same_in_any_order_of_its_keys():
    june = {"period_kind": "month", "start": "2026-06-01", "end": "2026-06-30"}
    turned = dict(reversed(june.items()))
    assert shown(file(), stated=four(period=lambda number: turned if number else june))
    # So a pair that moves the result the other way isn't missed.
    result = f"({WED} and not {SINGLE}) or (not {WED} and {SINGLE})"

    def back(number):
        return {MARRIED: number == 0}

    apart = {f"{MODULE}#input.{WED}": False}
    for one in (june, turned):
        other = four(back, lambda n: apart, lambda n, one=one: one if n else june)[:2]
        found = lack(file(result=result), stated=[*four(period=june), *other])
        assert "none in which it moves the other way" in found


def test_the_two_cases_have_the_same_period():
    months = ["2026-08", "2026-09", "2026-10", "2026-11"]
    assert not shown(file(), stated=four(period=lambda number: months[number]))
    every = [case for month in months for case in four(period=month)]
    assert shown(file(), stated=every)


def test_two_equal_cases_with_other_results_keep_the_demand():
    again = four(lambda number: {MARRIED: True})[:1]
    assert not shown(file(), stated=[*four(), *again])
    assert not shown(file(), stated=[*again, *four()])
    assert shown(file(), stated=[*four(), *four()])


@pytest.mark.parametrize(
    "value", [None, "500", [500], float("nan"), float("inf"), -float("inf")]
)
def test_a_result_without_a_number_doesnt_count(value):
    grant = [rule("grant", f"0 if {SINGLE} else 500", **MONEY)]
    rules, row = file(result=None, more=grant), entry(result="grant")

    def paid(number):
        return {"grant": 500 if number else 0}

    plain = [
        {**c, "output": {k: v for k, v in c["output"].items() if MARRIED not in k}}
        for c in four(paid)
    ]
    assert shown(rules, row, stated=plain)
    plain[0]["output"][f"{MODULE}#grant"] = value
    assert not shown(rules, row, stated=plain)


def test_a_residue_of_a_division_is_no_move():
    grant = [rule("grant", f"0 if {SINGLE} else 500", **MONEY)]
    rules, row = file(result=None, more=grant), entry(result="grant")
    for step, moves in ((1e-12, False), (0.01, True)):
        stated = four(
            lambda number, step=step: {"grant": 5.0 + (step if number else 0)}
        )
        for one in stated:
            del one["output"][f"{MODULE}#{MARRIED}"]
        assert shown(rules, row, stated=stated) == moves


def test_items_that_depend_on_each_other_keep_the_demand():
    tied = [
        case
        for case in cases(file())
        if case["output"][f"{MODULE}#{B}"] == "not_holds"
        or case["output"][f"{MODULE}#{A}"] == "holds"
    ]
    assert not shown(file(), stated=tied)


def run(monkeypatch, entries, rules=None):
    """The pair finding of a whole made-up file."""
    monkeypatch.setattr(
        rr, "load", lambda: rr.parse("\n".join(json.dumps(e) for e in entries))
    )
    quotes = dict(zip((A, B, C, SINGLE), [*ITEMS, LINE])) | {MARRIED: GRANT}
    formulas = {
        A: FILES,
        B: CHILD,
        C: ELSEWHERE,
        SINGLE: f"{A} and {B} and {C}",
        MARRIED: f"{WED} and not {SINGLE}",
    } | (rules or {})
    tests = []
    for bits in itertools.product((False, True), repeat=4):
        given = dict(zip(FACTS, bits))
        values = dict(given)
        for name, formula in formulas.items():
            values[name] = eval(formula, {"__builtins__": {}}, values)  # noqa: S307
        tests.append(("2026-01", given, {name: values[name] for name in formulas}))
    return pair_finding(
        LAW,
        {n: [("2020-01-01", f, quotes[n])] for n, f in formulas.items()},
        tests,
        where="7 USC 9999(a)(1), 7 USC 9999(a)(2), 7 USC 9999(a)(3)",
    )


def test_the_entry_settles_the_line_in_the_whole_check(monkeypatch):
    assert LINE in run(monkeypatch, [])
    assert LINE not in (run(monkeypatch, [entry()]) or "")
    issue = run(monkeypatch, [entry()], {SINGLE: f"{A} or {B} or {C}"})
    for words in (
        "a reviewed entry names what decides it: all of `" + "`, `".join(ITEMS) + "`.",
        "One rule for each of them says whether the item is met and quotes its words",
        f"`{MODULE}#{MARRIED}` falls where the condition is met",
        f"Not met here: `{SINGLE}` reads just the members' rules and holds if all of them",
    ):
        assert words in issue


def changed(number, **fields):
    rules = file()
    rules[number] |= fields
    return rules


def test_the_first_case_that_doesnt_count_is_named():
    cut = four()
    del cut[1]["output"][f"{MODULE}#{B}"], cut[2]["period"]
    wrong = four(lambda number: {SINGLE: True})
    assert "(2 different cases count now; one doesn't: KeyError" in lack(
        file(), stated=cut
    )
    found = lack(file(), stated=wrong)
    assert "(1 different cases count now; one doesn't: ValueError" in found
    assert "answers that don't fit the formula" in found


def named(name):
    other = rule("other", EARNS)
    return file(more=[other | {"label": name, "default": name}])


@pytest.mark.parametrize(
    ("rules", "reason"),
    [
        (file()[:-1] + [rule("other", WED, LINE)], f"(now {SINGLE}, other)"),
        (file()[:3], "(now none)"),
        (file(joined=f"{A} and {B} and size > 2"), f"`{SINGLE}` only joins names"),
        (file(joined=f"{A} and {B} and size({C})"), f"`{SINGLE}` only joins names"),
        (file(joined=f"{A} and {B} and {C} and ({A} or {WED})"), f"`{SINGLE}` reads just"),
        (changed(3, dtype="Boolean"), f"`{SINGLE}` is a derived Judgment with one"),
        (changed(3, default=True), f"`{SINGLE}` is a derived Judgment with one"),
        (changed(3, versions=[{"effective_from": "2020-01-01"}]), f"`{SINGLE}` is a der"),
        (changed(1, versions=[{"effective_from": "2020-01-01"}]), f"`{B}` is a derived"),
        (changed(1, dtype="Boolean"), f"`{B}` is a derived Judgment with one version"),
        (changed(1, entity="Household"), "one entity and one period for"),
        (changed(3, versions=[{"formula": 7}]), f"`{SINGLE}` only joins names"),
        ([*file(), {"kind": "derived"}], "the usual form of a file (KeyError('name'))"),
        (file(result=f"{WED} and there and not {SINGLE}"), "(not there)"),
        (file(joined=f"{A} or {B} or {C}"), "holds if all of them are met"),
        (file(quote=GRANT), f"for `{ITEMS[0]}`: one rule that the joining rule reads"),
        (file(more=[rule("other", SINGLE)]), f"last rules above it now: {MARRIED}, other"),
        (file(more=[rule("other", EARNS, versions=[])]), "`versions` in every rule"),
        (file(more=[rule(A, EARNS)]), "a name of its own"),
        (named(A), f"only formulas name {A}"),
        (file(result=WED), "passes through `married`"),
        (file(result=f"{WED} and {SINGLE}"), f"only `{A}` of the members' rules changes"),
        (file(result=f"{WED} and {SINGLE}"), f"`{MARRIED}` falls where the condition is met"),
        (file(result=f"{WED} and {SINGLE}"), f"{WED} read beside stays the same"),
        (file(result=f"{WED} and {SINGLE}"), "(16 different cases count now)"),
    ],
)  # fmt: skip
def test_a_refusal_names_its_reason(rules, reason):
    stated = cases(file(result=f"{WED} and {SINGLE}"))
    assert reason in lack(rules, stated=stated)


def test_the_script_prints_the_words_around_the_items(monkeypatch, capsys, tmp_path):
    source = tmp_path / "source.txt"
    source.write_text(LAW.replace(";\n(B)", " (or did);\n(B)"), "utf8")
    script = Path(__file__).parents[1] / "scripts" / "reviewed_reading_digest.py"

    def printed(*items):
        options = [word for item in items for word in ("--item", item)]
        monkeypatch.setattr(sys, "argv", ["digest", str(source), LINE, *options])
        runpy.run_path(str(script), run_name="__main__")
        return capsys.readouterr().out.splitlines()

    assert len(printed()) == 2
    lines = printed(*ITEMS)
    assert lines[1:] == [
        f"physical_start {LAW.index(LINE)}",
        "before item 1: (A)",
        "before item 2: (or did); (B)",
        "before item 3: ; and (C)",
        f"behind the last item: . (3) {INCOME}.",
    ]
    # What isn't printed is said.
    more = " It also counts." * 40
    source.write_text(LAW + more, "utf8")
    behind = f". (3) {INCOME}.{more}"
    assert printed(*ITEMS)[-1] == (
        f"behind the last item: {behind[:400]} [cut: {len(behind) - 400} more characters]"
    )
    for items in (ITEMS[::-1], ["no such words"], ["A grant is paid"]):
        with pytest.raises(SystemExit):
            printed(*items)
