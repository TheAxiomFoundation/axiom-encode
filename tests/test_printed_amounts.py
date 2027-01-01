"""A reviewed entry for a yearly amount that an agency works out and prints.

The law, the page, the files and the cases are made up. Each test runs the whole check.
"""

import copy
import json

import pytest

from axiom_encode import checks
from axiom_encode.harness import answered_elsewhere
from axiom_encode.harness import reviewed_readings as rr
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp

CITE = "us/regulation/7/999/3/a"
OWN = "us:regulations/7-cfr/999/3/a"
PAGE = "us/guidance/library/grants-2027/page-1"
OTHER = "us:policies/library/grants-2027/page-1"
TOWN = "The book grant shall be 130 percent of the yearly book price, rounded to the nearest dollar."
LARGE = (
    "For households greater than three persons, the increment in the yearly book price is"
    " multiplied by 130 percent, divided by 12, and the results rounded upward if necessary."
)
BIKE = "The bike grant shall be 40 percent of the yearly bike price, rounded to the nearest dollar."
LAW = f"(1) {TOWN}\n(2) {LARGE}\n(3) {BIKE}"
WORDS = "Household Size Town 1 $1,040 2 $1,300 3 $1,560 Each additional member $260"
GRANT = "book_grant"
HANDED = "book_grant_of_household"
DAYS = {"from": "2026-10-01", "to": "2027-09-30"}
SIZES = {"1": "$1,040", "2": "$1,300", "3": "$1,560"}


def due(size):
    return 1040 + 260 * (size - 1)


def output(more=False, **change):
    sizes = {"words": WORDS, "by": "household_size", "amounts": SIZES}
    return sizes | ({"more": "$260"} if more else {}) | change


def entry(text=TOWN, more=False, law=LAW, **by):
    row = {
        "citation_path": CITE,
        "source_text_sha256": rr.text_sha256(law),
        "physical_start": law.index(text),
        "text": text,
        "reading": "answered_elsewhere",
        "answered_by": {
            "demand": "printed",
            "citation_path": PAGE,
            "outputs": {GRANT: output(more)},
        }
        | DAYS
        | by,
        "reason": "Made up",
        "not_examined": ["Meaning"],
        "author": "A",
        "reviewer": "B",
        "reviewed_at": "2026-01-01",
        "review_evidence": "docs/reviewed-readings.md",
    }
    row["reviewer_must_verify"] = answered_elsewhere.questions(row)
    return row


def quote(text, path=CITE):
    return {
        "path": "versions[0].formula",
        "kind": "formula",
        "source": {"corpus_citation_path": path, "excerpt": text},
    }


def imported(name=GRANT, **change):
    target = {"target": f"{OTHER}#{name}", "output": name, "hash": "sha256:" + "0" * 64}
    return {"path": "versions[0].formula", "kind": "import", "import": target | change}


def rule(name, formula, *atoms, source="(a)(1), 7 CFR 999.3(a)(2)", **more):
    made = {
        "name": name,
        "kind": "derived",
        "entity": "Household",
        "dtype": "Money",
        "period": "Month",
        "unit": "USD",
        "source": f"7 CFR 999.3{source}",
        "metadata": {"proof": {"atoms": list(atoms)}},
        "versions": [{"effective_from": "2026-10-01", "formula": formula}],
    }
    return made | more


def number(name, value, text, dtype="Rate"):
    made = rule(name, value, quote(text), dtype=dtype)
    return {k: v for k, v in made.items() if k not in ("entity", "period", "unit")} | {
        "kind": "parameter"
    }


def file():
    """The file hands the printed amount on and pays it; it says so for both sentences."""
    return {
        "format": "rulespec/v1",
        "module": {"source_verification": {"corpus_citation_path": CITE}},
        "imports": [f"{OTHER}#{GRANT}"],
        "inputs": [
            {"name": name, "entity": "Household", "period": "Month", "dtype": dtype}
            for name, dtype in (("household_size", "Count"), ("bike_price", "Money"))
        ],
        "rules": [
            number("book_share", "1.30", TOWN),
            number("months_per_year", "12", LARGE, "Count"),
            number("printed_sizes", "3", LARGE, "Count"),
            number("bike_share", "0.40", BIKE),
            rule(
                HANDED, GRANT, quote(TOWN), quote(LARGE), quote(WORDS, PAGE), imported()
            ),
            rule("book_grant_is_paid", HANDED, quote(TOWN), quote(LARGE)),
            rule(
                "bike_grant",
                "floor(bike_price * bike_share + 0.5)",
                quote(BIKE),
                source="(a)(3)",
            ),
        ],
    }


def case(size, period="2026-10", price=100, **change):
    bike = int(price * 0.4 + 0.5)
    results = {
        HANDED: due(size),
        "book_grant_is_paid": due(size),
        "bike_grant": bike,
    } | change
    return {
        "name": f"{size} {period} {price}",
        "period": period,
        "input": {
            f"{OWN}#input.household_size": size,
            f"{OWN}#input.bike_price": price,
            f"{OTHER}#input.household_size": size,
        },
        "output": {f"{OWN}#{n}": v for n, v in results.items() if v is not None},
    }


CASES = [
    *(case(size) for size in (1, 2, 3, 4, 6)),
    case(1, price=101),
    case(1, price=102),
]


@pytest.fixture
def check(monkeypatch):
    def run(entries, made=None, cases=CASES, law=LAW):
        lines = "\n".join(map(json.dumps, entries))
        monkeypatch.setattr(rr, "load", lambda: rr.parse(lines))
        issues = sc.analyze_complete_source_unit(
            json.dumps(made or file()),
            law,
            corpus_citation_path=CITE,
            test_cases=cases,
            extract_numeric_occurrences=vp.extract_typed_numeric_inventory_occurrences_from_text,
            extract_numeric_grounding_occurrences=vp.extract_typed_numeric_occurrences_from_text,
            extract_named_scalars=vp.extract_named_scalar_occurrences,
            numeric_value_is_grounded=vp.numeric_value_is_grounded,
        ).issues
        return [i for i in issues if "(`answered_elsewhere`" not in i], [
            i for i in issues if "(`answered_elsewhere`" in i
        ]

    return run


TOWNS = ["formula-branch-unwitnessed", "rounding-formula-absent"]
LARGES = [
    "boundary-unexercised",
    "exception-pair-missing",
    "formula-branch-unwitnessed",
    "rounding-formula-absent",
]
BOTH = [entry(), entry(LARGE, True)]


def kinds(asked):
    return sorted(issue.check.rpartition("/")[2] for issue in asked)


def test_an_entry_settles_its_own_sentence_and_nothing_else(check):
    asked, notes = check([])
    assert kinds(asked) == sorted(TOWNS + LARGES) and notes == []
    asked, (note,) = check([entry()])
    assert kinds(asked) == LARGES and TOWN in note and f"{OTHER}#{GRANT}" in note
    assert checks.partition_by_enforcement([note]) == ([], [note])
    asked, (note,) = check([entry(LARGE, True)])
    assert kinds(asked) == TOWNS and LARGE in note
    asked, notes = check(BOTH)
    assert asked == [] and len(notes) == 2


def unmet(check, made=None, cases=CASES, entries=BOTH):
    """The file doesn't meet these entries: each demand stays, and its finding says why."""
    asked, notes = check(entries, made, cases)
    assert notes == []
    for row in entries:
        town = row["text"] == TOWN
        own = [i for i in asked if f"paragraph ({1 if town else 2})" in i]
        assert {*(TOWNS if town else LARGES)} <= {*kinds(own)}
        assert all(f"take the printed amounts from {PAGE}" in i for i in own)
    return True


def edited(edit):
    made = file()
    edit(made, {each["name"]: each for each in made["rules"]})
    return made


def formula(name, text):
    return lambda made, rules: rules[name]["versions"][0].update(formula=text)


def without(name, *kinds_of_atom, path=None):
    """The file with a rule whose proof lacks the import, or its quotes of this path."""

    def edit(made, rules):
        proof = rules[name]["metadata"]["proof"]
        proof["atoms"] = [
            atom
            for atom in proof["atoms"]
            if atom["kind"] not in kinds_of_atom
            and (not path or atom.get("source", {}).get("corpus_citation_path") != path)
        ]

    return edit


def another_page(made, rules):
    """The amounts are quoted from a page that the entry doesn't name."""
    for atom in rules[HANDED]["metadata"]["proof"]["atoms"]:
        if atom.get("source", {}).get("corpus_citation_path") == PAGE:
            atom["source"]["corpus_citation_path"] = f"{PAGE}0"


def quoted_until(end):
    """The file with a quote of the page that ends before these words."""

    def edit(made, rules):
        for atom in rules[HANDED]["metadata"]["proof"]["atoms"]:
            if atom.get("source", {}).get("corpus_citation_path") == PAGE:
                atom["source"]["excerpt"] = WORDS[: WORDS.index(end)]

    return edit


def second_reader(made, rules):
    made["rules"].append(rule("grant_again", GRANT, quote(TOWN), imported()))


def another_hash(made, rules):
    atoms = rules["book_grant_is_paid"]["metadata"]["proof"]["atoms"]
    atoms.append(imported(hash="sha256:" + "1" * 64))


@pytest.mark.parametrize(
    "edit",
    [
        # The file takes exactly this output from the page.
        lambda made, rules: made.update(imports=[]),
        lambda made, rules: made.update(imports=[f"{OTHER}#{GRANT}_2"]),
        lambda made, rules: made["imports"].append(OTHER),
        lambda made, rules: made["imports"].append(f"{OWN[:-1]}b#{GRANT}"),
        without(HANDED, "import"),
        another_hash,
        # Its proof quotes the page with every amount.
        without(HANDED, path=PAGE),
        quoted_until(" 3 $"),
        another_page,
        # One rule hands it on and does no more.
        second_reader,
        formula("book_grant_is_paid", GRANT),
        formula(HANDED, f"{GRANT} + 0"),
        formula(HANDED, f"if household_size < 1: 0 else: {GRANT}"),
        formula(HANDED, f"max({GRANT}, 0)"),
        lambda made, rules: rules[HANDED].update(rounding="nearest"),
        lambda made, rules: rules[HANDED].update(source_relation={"type": "sets"}),
        lambda made, rules: rules[HANDED].update(kind="derived_relation"),
        lambda made, rules: rules[HANDED]["versions"][0].update({"from": "2026-11-01"}),
        # No rule sets a value elsewhere, and each name means one rule.
        lambda made, rules: rules["bike_grant"].update(
            source_relation={"type": "sets", "target": f"{OWN}#book_grant_is_paid"}
        ),
        lambda made, rules: made["rules"].append(copy.deepcopy(rules["bike_grant"])),
        # No rule works the amount out with the sentence, or with a number named there.
        formula("book_grant_is_paid", f"{HANDED} * 1"),
        formula("book_grant_is_paid", f"floor({HANDED})"),
    ],
)
def test_the_file_takes_the_printed_amount_and_does_no_more(check, edit):
    assert unmet(check, edited(edit))


def test_no_other_rule_works_with_a_number_of_the_sentence(check):
    bike = "floor(bike_price * bike_share + 0.5) * book_share / 1.3"
    made = edited(formula("bike_grant", bike))
    assert unmet(check, made, entries=[entry()])
    # The parameter quotes the first sentence only.
    _asked, (note,) = check([entry(LARGE, True)], made)
    assert LARGE in note


def test_a_file_that_works_the_amount_out_is_shown_as_before(check):
    worked = "floor(yearly_price * book_share + 0.5)"

    def edit(made, rules):
        formula("book_grant_is_paid", worked)(made, rules)
        price = {"name": "yearly_price", "entity": "Household", "period": "Month"}
        made["inputs"].append(price | {"dtype": "Money"})

    cases = []
    for price in (800, 801, 802, 803):
        made = case(1, price=price, book_grant_is_paid=int(price * 1.3 + 0.5))
        made["input"][f"{OWN}#input.yearly_price"] = price
        cases.append(made)
    cases += [
        made | {"input": made["input"] | {f"{OWN}#input.yearly_price": 800}}
        for made in (case(size, book_grant_is_paid=1040) for size in (2, 3))
    ]
    # Its own calculation meets the sentence with the entry as without it.
    for entries in ([], [entry()]):
        asked, notes = check(entries, edited(edit), cases)
        assert not any(TOWN in issue for issue in asked) and notes == []


@pytest.mark.parametrize(
    "cases",
    [
        # Each case gives the rule, and each printed amount stands at its size.
        [*CASES, case(2, book_grant_of_household=None)],
        [*CASES, case(9, book_grant_of_household=None)],
        [*CASES, case(2, book_grant_of_household=1299)],
        [*CASES, case(2, book_grant_of_household=due(3))],
        [*CASES, case(2, book_grant_of_household="1300")],
        [each for each in CASES if not each["name"].startswith("3 ")],
        # Each case lies between the first and the last day.
        [*CASES, case(1, "2026-09")],
        [*CASES, case(1, "2027-10")],
        [*CASES, case(1, "2026")],
        [
            *CASES,
            case(
                1, {"period_kind": "month", "start": "2027-09-15", "end": "2027-10-14"}
            ),
        ],
        [case(size, "2027-10") for size in (1, 2, 3, 4, 6)],
    ],
)
def test_the_cases_state_every_printed_amount_inside_its_days(check, cases):
    assert unmet(check, cases=cases)


def test_the_cases_of_one_year_need_no_case_in_each_month(check):
    asked, notes = check(BOTH, cases=[*CASES, case(2, "2027-09")])
    assert asked == [] and len(notes) == 2


def test_the_amount_for_each_one_more_is_the_printed_one(check):
    asked, notes = check(BOTH, cases=[*CASES, case(7)])
    assert asked == [] and len(notes) == 2
    for cases in (
        [*CASES, case(7, book_grant_of_household=due(7) + 1)],
        [each for each in CASES if int(each["name"].split()[0]) <= 3],
    ):
        asked, (note,) = check(BOTH, cases=cases)
        assert kinds(asked) == LARGES and TOWN in note


def test_the_quote_holds_the_amount_for_each_one_more(check):
    made = edited(quoted_until(" Each additional"))
    asked, (note,) = check(BOTH, made)
    assert kinds(asked) == LARGES and TOWN in note


def cell(made, rules):
    """The page's output is a table, which has no cell for a fourth person."""
    formula(HANDED, f"{GRANT}[household_size]")(made, rules)


@pytest.mark.parametrize(
    ("cases", "fits"),
    [
        ([case(4, book_grant_of_household=None)], True),
        # No case states the cell for three persons.
        ([case(4, book_grant_of_household=None), None], False),
        # One case of this size states it, and another one leaves it out.
        ([case(3, book_grant_of_household=None, price=101)], False),
        # A case that gives no size, or two.
        ([case(4, book_grant_of_household=None) | {"input": {}}], False),
        (
            [
                {
                    **case(4, book_grant_of_household=None),
                    "input": {
                        f"{OWN}#input.household_size": 4,
                        f"{OTHER}#input.household_size": 3,
                    },
                }
            ],
            False,
        ),
    ],
)
def test_a_cell_can_only_be_left_out_where_the_page_prints_none(check, cases, fits):
    given = [each for each in CASES if int(each["name"].split()[0]) <= 3]
    if None in cases:
        given = [each for each in given if not each["name"].startswith("3 ")]
    given += [each for each in cases if each]
    if fits:
        asked, (note,) = check([entry()], edited(cell), given)
        assert not any(TOWN in issue for issue in asked) and TOWN in note
    else:
        assert unmet(check, edited(cell), given, [entry()])


@pytest.mark.parametrize(
    "text",
    [
        TOWN[:-1],
        "130 percent of the yearly book price",
        "rounded to the nearest dollar.",
        f"{TOWN}\n(2) {LARGE}",
        LAW,
    ],
)
def test_an_entry_stands_for_one_whole_sentence(check, text):
    asked, notes = check([entry(text)])
    assert kinds(asked) == sorted(TOWNS + LARGES) and notes == []


def test_a_demand_on_more_than_the_sentence_stays():
    places = answered_elsewhere.Printed([entry()], LAW)
    end = len(f"(1) {TOWN}")
    assert places.frees((0, end), "its own") and len(places.notes()) == 1
    for place in ((0, len(LAW)), (0, end + 5), (end + 1, len(LAW)), None):
        assert not places.frees(place, "more")


def test_the_label_can_stand_in_the_entry(check):
    asked, (note,) = check([entry(f"(1) {TOWN}")])
    assert kinds(asked) == LARGES and TOWN in note


def test_another_text_or_place_gets_nothing(check):
    for change in (
        {"source_text_sha256": rr.text_sha256(LAW + " ")[::-1]},
        {"physical_start": LAW.index(TOWN) + 1},
        {"citation_path": CITE[:-1] + "b"},
    ):
        asked, notes = check([entry() | change])
        assert kinds(asked) == sorted(TOWNS + LARGES) and notes == []


@pytest.mark.parametrize(
    ("before", "after", "left"),
    [
        # A condition of its own, and a limit that isn't about the size of the household.
        (
            "For households greater than three persons, the",
            "If the household has moved, the",
            ["exception-pair-missing"],
        ),
        (
            "greater than three persons",
            "with rent of more than 300 dollars",
            ["boundary-unexercised"],
        ),
    ],
)
def test_other_conditions_and_limits_of_the_sentence_stay(check, before, after, left):
    large = LARGE.replace(before, after)
    law = LAW.replace(LARGE, large)
    made = json.loads(json.dumps(file()).replace(LARGE, large))
    if "300" in after:
        made["rules"][2]["versions"][0]["formula"] = "300"
    else:
        del made["rules"][2]
    rows = [entry(TOWN, law=law), entry(large, True, law)]
    asked, notes = check(rows, made, law=law)
    assert kinds(asked) == left and len(notes) == 2


def test_a_text_with_definitions_gets_nothing():
    made = file()
    assert answered_elsewhere.shown(entry(), LAW, made, CASES)
    first = "Town means a place with a library."
    assert not answered_elsewhere.shown(
        entry(law=f"{first}\n{TOWN}"), f"{first}\n{TOWN}", made, CASES
    )


@pytest.mark.parametrize(
    "by",
    [
        {"from": "2026-10"},
        {"from": None},
        {"to": None},
        {"to": "2026-09-30"},
        {"citation_path": CITE},
        {"citation_path": " "},
        {"citation_path": None},
        {"outputs": {}},
        {"outputs": [GRANT]},
        {"outputs": {"book grant": output()}},
        {"outputs": {GRANT: output(words=" ")}},
        {"outputs": {GRANT: output(by="Household size")}},
        {"outputs": {GRANT: output(amounts={})}},
        {"outputs": {GRANT: output(amounts={"one": "$1,040"})}},
        {"outputs": {GRANT: output(amounts={"1": 1040})}},
        {"outputs": {GRANT: output(amounts={"1": "1,040"})}},
        # The page's words hold the amount, whole.
        {"outputs": {GRANT: output(amounts={"1": "$1,041"})}},
        {"outputs": {GRANT: output(amounts={"1": "$1"})}},
        {"outputs": {GRANT: output(more="$261")}},
        {"outputs": {GRANT: output(extra=1)}},
        {"outputs": {GRANT: {"words": WORDS, "amounts": ["$1,040"], "more": "$260"}}},
        {"outputs": {GRANT: {"words": WORDS, "amounts": []}}},
        {"more": 1},
    ],
)
def test_a_broken_entry_is_refused(by):
    assert len(rr.parse(json.dumps(entry()))) == 1
    row = copy.deepcopy(entry())
    row["answered_by"] |= by
    with pytest.raises((ValueError, TypeError)):
        rr.parse(json.dumps(row))


def test_an_output_without_sizes_has_a_list_of_amounts(check):
    one = {"words": "The book grant is $1,040, or $1,300.", "amounts": ["$1,040"]}
    row = entry(outputs={GRANT: one})
    asked, (note,) = check([row])
    assert kinds(asked) == LARGES and TOWN in note
    assert unmet(
        check,
        entries=[entry(outputs={GRANT: one | {"amounts": ["$1,040", "$1,300"]}})],
        cases=[each for each in CASES if not each["name"].startswith("2 ")],
    )


def test_the_entry_holds_every_question():
    row = entry(LARGE, True)
    questions = row["reviewer_must_verify"]
    assert "$1,040 for household_size 1" in questions[1]
    assert "$260 for each one more" in questions[1] and PAGE in questions[1]
    assert all("2027-09-30" in questions[n] for n in (1, 4))
    for left_out in range(len(questions)):
        kept = questions[:left_out] + questions[left_out + 1 :]
        with pytest.raises(ValueError):
            rr.parse(json.dumps(row | {"reviewer_must_verify": kept}))
