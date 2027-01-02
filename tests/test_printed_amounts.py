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
PAIR, LIMIT = "exception-pair-missing", "boundary-unexercised"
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


def later_version(made, rules):
    (first,) = rules[HANDED]["versions"]
    later = {"effective_from": "2026-11-01", "formula": "bike_price"}
    rules[HANDED]["versions"] = [first, later]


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
        formula("book_grant_is_paid", f"{HANDED} / 1"),
        formula("book_grant_is_paid", f"{HANDED} + 0"),
        formula("book_grant_is_paid", f"{HANDED} - 0"),
        formula("book_grant_is_paid", f"floor({HANDED})"),
        # A later version, or a cell for another fact, isn't the printed amount.
        later_version,
        lambda made, rules: rules[HANDED]["versions"][0].update(
            effective_from="2027-10-01"
        ),
        formula(HANDED, f"{GRANT}[family_size]"),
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


@pytest.mark.parametrize("worked", ["13 / 10", "800 * 1.30", "round(1.30)"])
def test_no_number_that_quotes_the_sentence_is_worked_out(check, worked):
    made = edited(formula("book_share", worked))
    asked, notes = check([entry()], made)
    assert {*TOWNS} <= {*kinds(asked)} and notes == []
    _asked, (note,) = check([entry(LARGE, True)], made)
    assert LARGE in note


@pytest.mark.parametrize(
    ("quoted", "met"),
    [
        # Words of the longer text above, which has more in front of this one and behind.
        (f"Grants.\n{LAW}\n(4) The town pays.", []),
        (f"(2) {LARGE}\n(3) {BIKE}\n(4) The town pays.", [TOWN]),
        (
            f"divided by 12, and the results {LARGE[-29:]} (3) {BIKE} (4) The town",
            [TOWN],
        ),
        (f"Grants. (1) {TOWN}", [LARGE]),
        # Only a part of the sentence, and a part of it with the next one.
        (TOWN[10:40], [LARGE]),
        (f"{TOWN[40:]} (2) For households", []),
        (f"Grants. (1) {TOWN[:20]}", [LARGE]),
        (f"(3) {BIKE}\n(4) The town pays.", [TOWN, LARGE]),
        ("Grants. (1)", [TOWN, LARGE]),
        ("(4) The town pays.", [TOWN, LARGE]),
    ],
)
def test_a_quote_from_the_text_above_counts_where_it_holds_the_sentence(
    check, quoted, met
):
    def edit(made, rules):
        atoms = rules["bike_grant"]["metadata"]["proof"]["atoms"]
        atoms.append(quote(quoted, CITE.rpartition("/")[0]))

    _asked, notes = check(BOTH, edited(edit))
    assert [text for text in (TOWN, LARGE) if text in str(notes)] == met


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
        [
            *CASES,
            case(
                1, {"period_kind": "month", "start": "2026-09-15", "end": "2026-10-14"}
            ),
        ],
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


@pytest.mark.parametrize("size", [2.0, "2", True, None, -1.5])
def test_each_case_gives_a_whole_size(check, size):
    given = case(2)
    given["input"][f"{OWN}#input.household_size"] = size
    given["input"][f"{OTHER}#input.household_size"] = size
    assert unmet(check, cases=[*CASES, given])


def as_rows(*cases):
    """These cases as the rows of one table."""
    first = cases[0]
    rows = {"input": {}, "tables": {"Household": [each["input"] for each in cases]}}
    stated = {key: [each["output"][key] for each in cases] for key in first["output"]}
    return first | rows | {"output": stated}


def test_a_case_can_be_the_only_row_of_a_table(check):
    asked, notes = check(BOTH, cases=[*CASES, as_rows(case(2))])
    assert asked == [] and len(notes) == 2
    asked, notes = check(BOTH, cases=[as_rows(each) for each in CASES])
    assert len(notes) == 2
    wrong = as_rows(case(2, book_grant_of_household=due(3)))
    assert unmet(check, cases=[*CASES, wrong])
    assert unmet(check, cases=[*CASES, as_rows(case(1), case(2))])


NORTH, SOUTHERN = "book_grant_north", "book_grant_north_of_household"
NORTH_WORDS = "Household Size North 1 $1,100 2 $1,400 3 $1,700"


def both_areas(**change):
    """The page prints a second table, and the file hands it on in a rule of its own."""
    made = file()
    made["imports"].append(f"{OTHER}#{NORTH}")
    atoms = quote(TOWN), quote(NORTH_WORDS, PAGE), imported(NORTH)
    made["rules"].append(rule(SOUTHERN, change.pop("formula", NORTH), *atoms))
    cases = copy.deepcopy(CASES)
    for each in cases:
        size = int(each["name"].split()[0])
        each["output"][f"{OWN}#{SOUTHERN}"] = change.get(
            f"size_{size}", 800 + 300 * size
        )
    return made, cases


def test_each_output_of_an_entry_is_shown(check):
    north = {
        "words": NORTH_WORDS,
        "by": "household_size",
        "amounts": {"1": "$1,100", "2": "$1,400", "3": "$1,700"},
    }
    for outputs in (
        {GRANT: output(), NORTH: north},
        {NORTH: north, GRANT: output()},
    ):
        row = entry(outputs=outputs)
        asked, (note,) = check([row], *both_areas())
        assert kinds(asked) == LARGES and TOWN in note and NORTH in note
        assert unmet(check, *both_areas(size_2=1300), entries=[row])
        assert unmet(check, *both_areas(formula=f"{NORTH} * 1"), entries=[row])
        assert unmet(check, entries=[row])


NEXT_PAGE = "us/guidance/library/grants-2028/page-1"
NEXT = "book_grant_in_2028"
NEXT_WORDS = (
    "Household Size Town 1 $1,100 2 $1,400 3 $1,700 Each additional member $300"
)
NEXT_DAYS = {"from": "2027-10-01", "to": "2028-09-30"}


def next_entry(text=TOWN, more=False, **by):
    """The entry for the same words and the next year, with another page and output."""
    sizes = {"1": "$1,100", "2": "$1,400", "3": "$1,700"}
    amounts = output(words=NEXT_WORDS, amounts=sizes) | (
        {"more": "$300"} if more else {}
    )
    return entry(
        text,
        **{"citation_path": NEXT_PAGE, "outputs": {NEXT: amounts}} | NEXT_DAYS | by,
    )


def next_file(made, rules, first=GRANT):
    """The rule hands the next year's amount on from its first day."""
    target = NEXT_PAGE.replace("us/guidance/", "us:policies/")
    made["imports"].append(f"{target}#{NEXT}")
    rules[HANDED]["metadata"]["proof"]["atoms"] += [
        quote(NEXT_WORDS, NEXT_PAGE),
        imported(NEXT, target=f"{target}#{NEXT}"),
    ]
    (version,) = rules[HANDED]["versions"]
    rules[HANDED]["versions"] = [
        version | {"formula": first},
        {"effective_from": "2027-10-01", "formula": NEXT},
    ]


def next_file_a_day_early(made, rules):
    """On the last day of the first year the rule gives the next year's amount."""
    next_file(made, rules)
    rules[HANDED]["versions"][1]["effective_from"] = "2027-09-30"


NEXT_CASES = [
    case(
        size,
        "2027-10",
        book_grant_of_household=800 + 300 * size,
        book_grant_is_paid=800 + 300 * size,
    )
    for size in (1, 2, 3, 4, 6)
]
TWO_YEARS = [*BOTH, next_entry(), next_entry(LARGE, True)]


def test_entries_for_two_years_stand_side_by_side(check):
    # A file with cases of one year is met by the entries of this year.
    asked, notes = check(TWO_YEARS)
    assert asked == [] and len(notes) == 2 and NEXT not in str(notes)
    made = edited(next_file)
    asked, notes = check(TWO_YEARS, made)
    assert asked == [] and len(notes) == 2 and NEXT not in str(notes)
    asked, notes = check(TWO_YEARS, made, NEXT_CASES)
    assert len(notes) == 2 and NEXT in notes[0] and NEXT in notes[1]
    # With cases of both, each belongs to the entry of its month.
    asked, notes = check(TWO_YEARS, made, [*CASES, *NEXT_CASES])
    assert asked == [] and len(notes) == 4


@pytest.mark.parametrize(
    ("edit", "cases"),
    [
        # A case of each year states the amount of its own year, and all of them stand.
        (next_file, [*CASES, *NEXT_CASES, case(2, "2027-11")]),
        (next_file, [*CASES, *NEXT_CASES[1:]]),
        (next_file, [*CASES[1:4], *NEXT_CASES]),
        # A case lies in no year, or in two of them.
        (next_file, [*CASES, *NEXT_CASES, case(2, "2028-10")]),
        (
            next_file,
            [
                *CASES,
                *NEXT_CASES,
                case(
                    2,
                    {
                        "period_kind": "month",
                        "start": "2027-09-15",
                        "end": "2027-10-14",
                    },
                ),
            ],
        ),
        # The rule gives no amount of the second page, or the wrong one on its days.
        (lambda made, rules: None, [*CASES, *NEXT_CASES]),
        (lambda made, rules: next_file(made, rules, NEXT), [*CASES, *NEXT_CASES]),
        (lambda made, rules: next_file(made, rules, "bike_price"), NEXT_CASES),
        (next_file_a_day_early, [*CASES, *NEXT_CASES]),
    ],
)
def test_each_year_of_a_file_is_shown(check, edit, cases):
    _asked, notes = check(TWO_YEARS, edited(edit), cases)
    assert notes == []


def from_page(target, *words):
    """The rule reads the next year's output from this place, and its proof quotes these."""

    def edit(made, rules):
        next_file(made, rules)
        made["imports"][-1] = f"{target}#{NEXT}"
        atoms = [quote(text, NEXT_PAGE) for text in words]
        atoms.append(imported(NEXT, target=f"{target}#{NEXT}"))
        rules[HANDED]["metadata"]["proof"]["atoms"][-2:] = atoms

    return edit


def only_the_formula(made, rules):
    next_file(made, rules)
    made["imports"].pop()
    del rules[HANDED]["metadata"]["proof"]["atoms"][-2:]


def next_file_from(day):
    def edit(made, rules):
        next_file(made, rules)
        rules[HANDED]["versions"][1]["effective_from"] = day

    return edit


@pytest.mark.parametrize(
    "edit",
    [
        from_page("us:policies/town/wrong-page", NEXT_WORDS),
        from_page(NEXT_PAGE.replace("us/guidance/", "us:policies/")),
        only_the_formula,
        # The first year's amount runs on for three months, or for the whole year.
        next_file_from("2028-01-01"),
        next_file_from("2028-10-01"),
    ],
)
def test_a_year_without_a_case_is_shown_once_a_rule_reads_its_page(check, edit):
    _asked, notes = check(TWO_YEARS, edited(edit))
    assert notes == []


def test_a_file_of_one_year_needs_nothing_from_the_next_one(check):
    """The next page can call its output by the same name, and it can be the same page."""
    amounts = output(words=NEXT_WORDS, amounts={"1": "$1,100", "2": "$1,400"})
    for page in (NEXT_PAGE, PAGE):
        same = {"citation_path": page, "outputs": {GRANT: amounts}}
        more = same | {"outputs": {GRANT: amounts | {"more": "$300"}}}
        rows = [next_entry(**same), next_entry(LARGE, True, **more)]
        asked, notes = check([*BOTH, *rows])
        assert asked == [] and len(notes) == 2
    # Two later pages with one name: the import says which of them the file reads.
    third = {"from": "2028-10-01", "to": "2029-09-30"}
    third["citation_path"] = NEXT_PAGE.replace("2028", "2029")
    rows = [next_entry(**third), next_entry(LARGE, True, **third)]
    asked, notes = check([*TWO_YEARS, *rows], edited(next_file))
    assert asked == [] and len(notes) == 2


def two_areas(end=None):
    """The first page prints a table for the north too, and the second one doesn't."""
    made, cases = both_areas()
    rules = {each["name"]: each for each in made["rules"]}
    next_file(made, rules)
    if end:
        rules[SOUTHERN]["versions"][0]["effective_to"] = end
    north = {
        "words": NORTH_WORDS,
        "by": "household_size",
        "amounts": {"1": "$1,100", "2": "$1,400", "3": "$1,700"},
    }
    return [entry(outputs={GRANT: output(), NORTH: north}), next_entry()], made, cases


def test_no_rule_hands_on_what_another_year_alone_prints(check):
    rows, made, cases = two_areas()
    stated = copy.deepcopy(NEXT_CASES)
    for each, size in zip(stated, (1, 2, 3, 4, 6)):
        each["output"][f"{OWN}#{SOUTHERN}"] = 800 + 300 * size
    for later in ([], NEXT_CASES, stated):
        _asked, notes = check(rows, made, [*cases, *later])
        assert notes == []
    # The rule for the north ends with the year of its page, or a day too late.
    for end, counted in (("2027-09-30", True), ("2027-10-01", False)):
        rows, made, cases = two_areas(end)
        for later, used in (([], 1), (NEXT_CASES, 2)):
            _asked, notes = check(rows, made, [*cases, *later])
            assert len(notes) == used * counted


def test_every_output_and_every_year_has_an_amount_above_the_largest_size(check):
    """One without it keeps the demand on the number in "greater than three persons"."""
    north = {"words": NORTH_WORDS, "by": "household_size", "amounts": {"3": "$1,700"}}
    both = {GRANT: output(True), NORTH: north}
    made, cases = both_areas()
    asked, notes = check([entry(LARGE, outputs=both)], made, cases)
    assert LIMIT in kinds(asked) and len(notes) == 1
    rows, made = [*BOTH, next_entry(), next_entry(LARGE)], edited(next_file)
    asked, notes = check(rows, made, [*CASES, *NEXT_CASES])
    assert LIMIT in kinds(asked) and len(notes) == 4


def test_the_entry_of_another_year_settles_nothing_here(check):
    # It prints no amount for each person above the largest size.
    asked, notes = check([*BOTH, next_entry(LARGE)])
    assert asked == [] and len(notes) == 2


def test_a_reading_of_another_kind_at_the_same_place_is_passed_over():
    fields = ("citation_path", "physical_start", "text")
    other = {field: entry()[field] for field in fields} | {"reading": "hypothetical"}
    shown = answered_elsewhere.shown
    assert shown(entry(), LAW, file(), CASES, beside=[other, entry()])
    assert shown(entry(), LAW, file(), CASES)


@pytest.mark.parametrize(
    ("other", "fits"),
    [
        (next_entry(), True),
        (next_entry(**{"from": "2026-10-01", "to": "2027-09-30"}), False),
        (next_entry(**{"from": "2027-09-30"}), False),
        (next_entry(**{"from": "2025-10-01", "to": "2026-10-01"}), False),
        (next_entry(**{"from": "2025-10-01", "to": "2026-09-30"}), True),
        (next_entry(**{"from": "2026-01-01", "to": "2028-09-30"}), False),
        (next_entry(**{"from": "2026-11-01", "to": "2026-11-30"}), False),
    ],
)
def test_two_entries_for_a_place_share_no_day(other, fits):
    for rows in ([entry(), other], [other, entry()]):
        lines = "\n".join(map(json.dumps, rows))
        if fits:
            assert len(rr.parse(lines)) == 2
        else:
            with pytest.raises(ValueError, match="a second entry for this place"):
                rr.parse(lines)


def test_a_third_entry_shares_no_day_with_either_of_two():
    third = {"from": "2028-10-01", "to": "2029-09-30"}
    for change, fits in (({}, True), ({"from": "2028-09-30"}, False)):
        rows = [entry(), next_entry(), next_entry(**third | change)]
        for order in (rows, rows[::-1], [rows[1], rows[0], rows[2]]):
            lines = "\n".join(map(json.dumps, order))
            if fits:
                assert len(rr.parse(lines)) == 3
            else:
                with pytest.raises(ValueError, match="a second entry for this place"):
                    rr.parse(lines)


def test_an_entry_of_another_kind_keeps_the_place_alone():
    fields = entry() | {"answered_by": {"demand": "pair"}}
    fields["answered_by"] |= {"citation_path": PAGE, "output": GRANT}
    pair = fields | {"reviewer_must_verify": answered_elsewhere.questions(fields)}
    assert len(rr.parse(json.dumps(pair))) == 1
    for rows in ([entry(), pair], [pair, entry()], [pair, pair]):
        with pytest.raises(ValueError, match="a second entry for this place"):
            rr.parse("\n".join(map(json.dumps, rows)))


def test_the_rounding_needs_no_case_of_its_own(check):
    """A rule for the next sentence of the paragraph rounds, and no case shows that."""
    more = "The town pays it each month."
    law = LAW.replace(TOWN, f"{TOWN} {more}")

    def edit(made, rules):
        rules["bike_grant"]["source"] = "7 CFR 999.3(a)(3), 7 CFR 999.3(a)(1)"
        rules["bike_grant"]["metadata"]["proof"]["atoms"].append(quote(more))

    made, asks = edited(edit), "rounding-unwitnessed"
    rows = [entry(law=law), entry(LARGE, True, law)]
    asked, _notes = check([], made, law=law)
    assert asks in kinds(asked)
    asked, notes = check(rows, made, law=law)
    assert asks not in kinds(asked) and len(notes) == 2
    # No case for two persons.
    asked, notes = check(rows, made, [CASES[0], *CASES[2:]], law)
    (finding,) = (issue for issue in asked if issue.check.endswith(asks))
    assert notes == [] and f"take the printed amounts from {PAGE}" in finding


def test_an_amount_can_have_cents(check):
    words = "The book grant is $1,040.50."
    made = edited(without(HANDED, path=PAGE))
    made["rules"][4]["metadata"]["proof"]["atoms"].append(quote(words, PAGE))
    row = entry(outputs={GRANT: {"words": words, "amounts": ["$1,040.50"]}})
    cases = [case(size, book_grant_of_household=1040.5) for size in (1, 2)]
    _asked, (note,) = check([row], made, cases)
    assert TOWN in note
    cases = [case(size, book_grant_of_household=1040) for size in (1, 2)]
    _asked, notes = check([row], made, cases)
    assert notes == []


@pytest.mark.parametrize(
    ("words", "holds"),
    [
        ("$1,040", True),
        ("(1) $1,040, or", True),
        ("It is $1,040.", True),
        ("US$1,040", False),
        ("$$1,040", False),
        ("1,$1,040", False),
        ("1.$1,040", False),
        ("$1,0401", False),
        ("$1,040a", False),
        ("$1,040,000", False),
        ("$1,040.50", False),
        ("1,040", False),
    ],
)
def test_an_amount_stands_whole_in_the_words_of_the_page(words, holds):
    assert answered_elsewhere._stands_in("$1,040", words) == holds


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


SIZE = "greater than three persons"
NEEDED = "if necessary."


@pytest.mark.parametrize(
    ("before", "after", "printed", "left"),
    [
        # A condition of its own, and one that says for whom or what it's necessary.
        (f"For households {SIZE}, the", "If the household has moved, the", None, PAIR),
        (f"For households {SIZE}, the", "If necessary for it, the", None, PAIR),
        (NEEDED, "if necessary for the health of the household.", "3", PAIR),
        (NEEDED, "if necessary, for the health of the household.", "3", PAIR),
        ("the increment", "if necessary, the increment", "3", PAIR),
        (NEEDED, "unless necessary.", "3", PAIR),
        (NEEDED, "if eligible.", "3", PAIR),
        # A limit that isn't about the size, or not about the largest printed one.
        (SIZE, "with rent of more than 300 dollars", "300", LIMIT),
        (SIZE, "with more than three members who are sixty", "3", LIMIT),
        (SIZE, "greater than usual and of at most three persons", "3", LIMIT),
        (SIZE, "of less than three persons", "3", LIMIT),
        (SIZE, "greater than two persons", "2", LIMIT),
        (SIZE, "greater than ten persons", "10", LIMIT),
    ],
)
def test_other_conditions_and_limits_of_the_sentence_stay(
    check, before, after, printed, left
):
    assert before in LARGE
    large = LARGE.replace(before, after)
    law = LAW.replace(LARGE, large)
    made = json.loads(json.dumps(file()).replace(LARGE, large))
    if printed:
        made["rules"][2]["versions"][0]["formula"] = printed
    else:
        del made["rules"][2]
    rows = [entry(TOWN, law=law), entry(large, True, law)]
    asked, notes = check(rows, made, law=law)
    assert left in kinds(asked) and len(notes) == 2


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (SIZE, "more than three people"),
        (SIZE, "more than three members"),
        (SIZE, "with More Than Three Household Members"),
        (NEEDED, "if necessary"),
        (NEEDED, "(If Necessary)."),
    ],
)
def test_the_size_and_the_need_to_round_can_be_written_otherwise(check, before, after):
    large = LARGE.replace(before, after, 1)
    law = LAW.replace(LARGE, large)
    made = json.loads(json.dumps(file()).replace(LARGE, large))
    rows = [entry(TOWN, law=law), entry(large, True, law)]
    before, _notes = check([], made, law=law)
    assert {PAIR, LIMIT} <= {*kinds(before)}
    asked, notes = check(rows, made, law=law)
    assert asked == [] and len(notes) == 2


def test_a_condition_that_a_pair_of_cases_shows_isnt_settled():
    places = answered_elsewhere.Places([], "pair", also=lambda place, demand: True)
    assert places.frees((0, 9), "a condition")
    assert not places.frees((0, 9), "a condition", fitted=True)


def test_the_size_is_the_largest_one_that_the_entry_prints(check):
    """Without an amount for each person above it, the limit isn't settled."""
    asked, (note,) = check([entry(LARGE)])
    assert kinds(asked) == sorted([*TOWNS, LIMIT]) and LARGE in note


def test_a_text_with_definitions_gets_nothing():
    made = file()
    assert answered_elsewhere.shown(entry(), LAW, made, CASES)
    first = "Town means a place with a library."
    assert not answered_elsewhere.shown(
        entry(law=f"{first}\n{TOWN}"), f"{first}\n{TOWN}", made, CASES
    )


BOOK = f"outputs {GRANT}"
SPARE = "book_grant_in_town"


@pytest.mark.parametrize(
    ("field", "by"),
    [
        ("from", {"from": "2026-10"}),
        ("from", {"from": "20261001"}),
        ("from", {"from": None}),
        ("to", {"to": None}),
        ("to", {"to": "2026-09-30"}),
        ("citation_path", {"citation_path": CITE}),
        ("citation_path", {"citation_path": f"{CITE[:-1]}A"}),
        ("citation_path", {"citation_path": " "}),
        ("citation_path", {"citation_path": None}),
        ("outputs", {"outputs": {}}),
        ("outputs", {"outputs": [GRANT]}),
        ("outputs book grant", {"outputs": {"book grant": output()}}),
        (BOOK, {"outputs": {GRANT: [WORDS]}}),
        (BOOK, {"outputs": {GRANT: output(extra=1)}}),
        (BOOK, {"outputs": {GRANT: {"amounts": ["$1,040"]}}}),
        (f"{BOOK} words", {"outputs": {GRANT: output(words=" ")}}),
        (f"{BOOK} words", {"outputs": {GRANT: output(words=[WORDS])}}),
        (f"{BOOK} by", {"outputs": {GRANT: output(by="Household size")}}),
        (f"{BOOK} by", {"outputs": {GRANT: output(by=None)}}),
        (f"{BOOK} amounts", {"outputs": {GRANT: output(amounts={})}}),
        (f"{BOOK} amounts", {"outputs": {GRANT: output(amounts=["$1,040"])}}),
        (f"{BOOK} amounts", {"outputs": {GRANT: output(amounts={"one": "$1,040"})}}),
        (f"{BOOK} amounts", {"outputs": {GRANT: output(amounts={"0": "$1,040"})}}),
        (f"{BOOK} amounts", {"outputs": {GRANT: output(amounts={"1": 1040})}}),
        (f"{BOOK} amounts", {"outputs": {GRANT: output(amounts={"1": "1,040"})}}),
        (f"{BOOK} amounts", {"outputs": {GRANT: output(amounts=5)}}),
        (f"{BOOK} amounts", {"outputs": {GRANT: output(amounts={"1": "Town"})}}),
        (
            f"{BOOK} amounts",
            {"outputs": {GRANT: output(words="Town $0", amounts={"1": "$0"})}},
        ),
        # The page's words hold the amount, whole.
        (f"{BOOK} amounts", {"outputs": {GRANT: output(amounts={"1": "$1,041"})}}),
        (f"{BOOK} amounts", {"outputs": {GRANT: output(amounts={"1": "$1"})}}),
        (f"{BOOK} amounts", {"outputs": {GRANT: output() | {"more": "$261"}}}),
        (
            f"{BOOK} amounts",
            {
                "outputs": {
                    GRANT: {"words": WORDS, "amounts": ["$1,040"], "more": "$260"}
                }
            },
        ),
        (f"{BOOK} amounts", {"outputs": {GRANT: {"words": WORDS, "amounts": []}}}),
        # Each output is looked at, not only the first one.
        (
            f"outputs {SPARE} amounts",
            {"outputs": {GRANT: output(), SPARE: output(amounts={"1": "$1,041"})}},
        ),
    ],
)
def test_a_broken_entry_names_its_field(field, by):
    row = copy.deepcopy(entry())
    assert answered_elsewhere.valid(row)
    row["answered_by"] |= by
    with pytest.raises(ValueError) as error:
        answered_elsewhere.valid(row)
    assert str(error.value).split("`")[1].removeprefix("answered_by.") == field
    with pytest.raises(ValueError):
        rr.parse(json.dumps(row))


def test_an_entry_holds_exactly_its_fields():
    for by in ({"more": 1}, {"from": ...}):
        row = copy.deepcopy(entry())
        row["answered_by"] |= by
        if ... in by.values():
            del row["answered_by"]["from"]
        with pytest.raises(ValueError, match="holds exactly"):
            answered_elsewhere.valid(row)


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
