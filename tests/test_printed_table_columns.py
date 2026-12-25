"""Synthetic household-size lookups and their companion evidence."""

import re

import pytest

from tests.test_printed_table_heading_star import (
    CITATION,
    COLUMNS,
    HEADINGS,
    ONCE,
    PREFIX,
    SWAPPED,
    TABLE,
    _further,
    _issues,
    _module,
    _parameter,
    _rows,
)

NET = "Maximum Net Monthly Income"
GROSS = "Maximum Gross Monthly Income"
LARGEST = "largest_tabulated_household_size"

# The headings of the page in #2981, over made-up amounts. Only the percentage
# is printed for two of the gross columns.
SIX_HEADINGS = HEADINGS.replace("160% FPIG", "160% FPIG 165% FPIG 200% FPIG")
FIVE_AND_SIX = (((1553, 2069, 2591, 3109), 569), ((1877, 2503, 3137, 3769), 653))


def _cases(columns=COLUMNS, sizes=range(1, 7)):
    return [
        {
            "name": f"size_{size}",
            "period": "2025-11",
            "input": {f"{PREFIX}#input.household_size": size},
            "output": {
                f"{PREFIX}#{name}": amounts[size - 1]
                if size < 5
                else amounts[3] + (size - 4) * more
                for name, (amounts, more) in columns.items()
            },
        }
        for size in sizes
    ]


def _quote(module, name, *labels, page=CITATION):
    atoms = "".join(
        f"""          - path: versions[0].formula
            kind: amount
            source:
              corpus_citation_path: {page}
              excerpt: "{label}"
"""
        for label in labels
    )
    return module.replace(
        f"name: {name}\n",
        f"name: {name}\n    metadata:\n      proof:\n        atoms:\n{atoms}",
    )


def _other_order(module):
    """The same lookups with the sizes above the last row first."""
    return re.sub(
        rf"if household_size <= {LARGEST}: (.*) else: (.*)",
        rf"if household_size > {LARGEST}: \2 else: \1",
        module,
    )


def _derived(name, formula):
    return f"""  - name: {name}
    kind: derived
    entity: Household
    dtype: Money
    period: Month
    unit: USD
    source: synthetic appendix
    versions:
      - effective_from: '2025-10-01'
        formula: |-
          {formula}
"""


def _six(
    first="elderly_gross_income_limit",
    second="categorical_gross_income_limit",
    food="food_plan_amount",
):
    """A module, its cases and its page with six columns."""
    columns = {
        **{name: COLUMNS[name] for name in list(COLUMNS)[:3]},
        first: FIVE_AND_SIX[0],
        second: FIVE_AND_SIX[1],
        food: COLUMNS["food_plan_amount"],
    }
    ratios = "".join(
        _parameter(name, "Rate", f"        formula: |-\n          {value}")
        for name, value in (("fourth_ratio", "1.65"), ("fifth_ratio", "2.00"))
    )
    return (
        _module(columns) + ratios,
        _cases(columns),
        f"{SIX_HEADINGS} {_rows(columns)} {_further(columns)}",
    )


both_orders = pytest.mark.parametrize("order", [str, _other_order])


# --- what a quotation or a name says about the column ------------------------


@pytest.mark.parametrize("owner", ["net_income_limit", "net_income_limit_table"])
def test_quote_overrides_even_a_matching_name(owner):
    issues = _issues(_quote(_module(), owner, GROSS), _cases())
    assert any(NET in issue and GROSS in issue for issue in issues)


@both_orders
@pytest.mark.parametrize(
    "names",
    [["food_plan_amount"], COLUMNS, [f"{name}_table" for name in COLUMNS]],
    ids=["one output", "all outputs", "the tables"],
)
def test_a_quotation_of_the_whole_heading_leaves_a_right_module_alone(names, order):
    module = _module()
    for name in names:
        module = _quote(module, name, HEADINGS)
    assert not _issues(order(module), _cases())


@both_orders
@pytest.mark.parametrize(
    "labels", [[HEADINGS], [NET, GROSS], ["100% FPIG", "130% FPIG"]]
)
def test_a_quotation_of_several_columns_settles_nothing(labels, order):
    module = _module(SWAPPED)
    for name in ("net_income_limit", "gross_income_limit"):
        module = _quote(module, name, *labels)
    issues = _issues(order(module), _cases(SWAPPED))
    assert any("names Maximum Net" in issue for issue in issues)


def test_a_percentage_beside_another_label_names_two_columns():
    both = "160% FPIG Maximum Thrifty Food Plan"
    assert not _issues(_quote(_module(), "food_plan_amount", both), _cases())
    issues = _issues(_quote(_module(), "net_income_limit", both), _cases())
    assert any(f"or Maximum Thrifty Food Plan but reads {NET}" in i for i in issues)


def test_a_quotation_of_another_page_says_nothing_about_the_column():
    module = _quote(_module(), "net_income_limit", GROSS, page=f"{CITATION}0")
    assert not _issues(module, _cases())


@both_orders
@pytest.mark.parametrize("excerpt", ["4 $2,130 $2,437 $2,939 $641", "$2,130", "2,130"])
def test_an_amount_is_no_percentage(excerpt, order):
    columns = {**COLUMNS, "net_income_limit": ((911, 1207, 1533, 2130), 349)}
    module = _quote(_module(columns), "net_income_limit", excerpt)
    page = TABLE.replace("$1,871", "$2,130")
    assert not _issues(order(module), _cases(columns), page)


@both_orders
@pytest.mark.parametrize(
    ("names", "excerpt"),
    [
        ((), None),
        (("gross_income_limit_165", "gross_income_limit_200"), None),
        (
            ("elderly_gross_income_limit", "gross_income_limit_200"),
            f"{GROSS}* 160% FPIG 165% FPIG 200% FPIG",
        ),
        (("elderly_gross_income_limit", "gross_income_limit_200"), f"{GROSS}*"),
        (("elderly_gross_income_limit", "gross_income_limit_200"), "200% FPIG"),
    ],
)
def test_a_column_with_only_a_percentage_may_be_called_gross(names, excerpt, order):
    module, cases, page = _six(*names)
    if excerpt:
        module = _quote(module, names[1], excerpt)
    assert not _issues(order(module), cases, page)


@pytest.mark.parametrize(
    ("name", "label"),
    [("other_net_income_limit", NET), ("thrifty_amount", "Maximum Thrifty Food Plan")],
)
def test_a_column_with_only_a_percentage_has_no_other_label(name, label):
    issues = _issues(*_six(name))
    assert any(f"{name} names {label}" in i and "reads 165% FPIG" in i for i in issues)


@pytest.mark.parametrize(
    "names",
    [
        # "Food" is in the name of the programme too, and a State has a plan.
        {"first": "food_assistance_elderly_limit"},
        {"first": "state_plan_elderly_limit"},
        {"food": "thrifty_food_plan_100_percent"},
        {"food": "maximum_allotment"},
    ],
)
def test_a_name_that_says_no_other_column_is_left_alone(names):
    assert not _issues(*_six(**names))


def test_renamed_outputs_and_reordered_columns():
    source = f"Maximum Thrifty Food Plan {NET} (100% FPIG) 130% FPIG {GROSS}* 160% FPIG"
    # Move the food column to the front, keeping the two FPIG columns together.
    columns = {
        "food_plan_amount": COLUMNS["food_plan_amount"],
        "gross_limit": COLUMNS["net_income_limit"],
        "alpha": COLUMNS["gross_income_limit"],
        "beta": COLUMNS["wider_income_limit"],
    }
    module = _module(columns, further=False)
    for name, label in (
        ("alpha", "130% FPIG"),
        ("beta", "160% FPIG"),
        ("gross_limit", NET),
    ):
        module = _quote(module, name, label)
    assert not _issues(
        module,
        _cases(columns, range(1, 5)),
        f"Household Size {source} {_rows(columns)}",
    )


@pytest.mark.parametrize("labels", [[], [NET, GROSS]])
def test_nothing_is_asked_of_a_name_without_a_label(labels):
    columns = {
        "alpha": COLUMNS["net_income_limit"],
        "beta": COLUMNS["gross_income_limit"],
    }
    module = _module(columns, further=False)
    if labels:
        module = _quote(module, "alpha", *labels)
    source = f"Household Size {NET} {GROSS} {_rows(columns)}"
    assert not _issues(module, _cases(columns, range(1, 5)), source)


@pytest.mark.parametrize("duplicate", [False, True])
def test_shared_amounts_abstain(duplicate):
    net = COLUMNS["net_income_limit"]
    columns = {
        "gross_a": net,
        "net_b": net if duplicate else ((911, 1571, 1993, 2437), 457),
    }
    source = f"Household Size {NET} {GROSS} {_rows(columns)}"
    assert not _issues(
        _module(columns, further=False), _cases(columns, range(1, 5)), source
    )


def test_merged_heading_abstains():
    columns = {
        "gross_a": COLUMNS["net_income_limit"],
        "gross_b": COLUMNS["gross_income_limit"],
    }
    assert not _issues(
        _module(columns, further=False),
        _cases(columns, range(1, 5)),
        f"Household Size {NET} {_rows(columns)}",
    )


def test_lower_of_two_columns_is_not_a_single_column():
    module = _module(further=False).replace(
        "net_income_limit_table[household_size]",
        "min(net_income_limit_table[household_size], gross_income_limit_table[household_size])",
    )
    assert not _issues(
        _quote(module, "net_income_limit", GROSS),
        _cases(sizes=range(1, 5)),
        f"{HEADINGS} {_rows()}",
    )


def test_outputs_that_use_only_one_column_keep_their_names():
    columns = {
        "net_limit": COLUMNS["net_income_limit"],
        "gross_limit": COLUMNS["gross_income_limit"],
    }
    module = _module(columns, further=False).replace(
        "gross_limit_table[", "net_limit_table["
    )
    cases = _cases(dict.fromkeys(columns, columns["net_limit"]), range(1, 5))
    source = f"Household Size {NET} {GROSS} {_rows(columns)}"
    assert not _issues(module, cases, source)
    issues = _issues(_quote(module, "net_limit", GROSS), cases, source)
    assert any(NET in issue and GROSS in issue for issue in issues)


@pytest.mark.parametrize("name", ["monthly_net", "monthlyNet"])
def test_clear_short_names_say_the_column(name):
    columns = {
        name: COLUMNS["gross_income_limit"],
        "alpha": COLUMNS["net_income_limit"],
    }
    issues = _issues(
        _module(columns, further=False),
        _cases(columns, range(1, 5)),
        f"Household Size {GROSS} {NET} {_rows(columns)}",
    )
    assert any(f"{name} names {NET} but reads {GROSS}." in issue for issue in issues)


def test_the_name_of_the_table_speaks_for_a_name_without_a_label():
    module = _module(SWAPPED)
    for old, new in (
        ("net_income_limit\n", "alpha\n"),
        ("gross_income_limit\n", "beta\n"),
    ):
        module = module.replace(f"name: {old}", f"name: {new}")
    cases = _cases(
        {
            "alpha": COLUMNS["gross_income_limit"],
            "beta": COLUMNS["net_income_limit"],
            **dict(list(COLUMNS.items())[2:]),
        }
    )
    assert any("alpha names Maximum Net" in issue for issue in _issues(module, cases))


def test_percentage_distinguishes_the_gross_columns():
    issues = _issues(
        _quote(_module(), "gross_income_limit", f"{GROSS}* 160% FPIG"), _cases()
    )
    assert any("130% FPIG" in issue and "160% FPIG" in issue for issue in issues)


# --- what the cases show above the last printed row --------------------------


@both_orders
@pytest.mark.parametrize("above", [(5,), (6,), (7,), (5, 7)])
def test_any_size_above_the_last_row_counts(above, order):
    assert not _issues(order(_module()), _cases(sizes=(1, 2, 3, 4, *above)))


@both_orders
def test_a_size_above_the_last_row_is_asked_for(order):
    issues = _issues(order(_module()), _cases(sizes=range(1, 5)))
    assert sum("2569 for household_size = 6" in issue for issue in issues) == 1


@both_orders
@pytest.mark.parametrize("star", ["*", ""])
@pytest.mark.parametrize("size", [5, 6, 7])
def test_each_size_above_the_last_row_follows_the_printed_step(size, star, order):
    cases = _cases(sizes=range(1, 8))
    cases[size - 1]["output"][f"{PREFIX}#net_income_limit"] += 1
    issues = _issues(order(_module()), cases, TABLE.replace("*", star))
    assert [str(issue) for issue in issues] == [
        "[complete-source-unit:tests] Assert net_income_limit = "
        f"{1871 + (size - 4) * 349} for household_size = {size} "
        f"({size - 4} further member{'s' if size > 5 else ''} at 349 each)."
    ]


@both_orders
def test_one_size_above_does_not_show_an_amount_added_once(order):
    module = order(_module().replace(ONCE, ""))
    issues = _issues(module, _cases(sizes=range(1, 6)))
    assert sum("2569 for household_size = 6" in issue for issue in issues) == 1


def test_the_step_may_be_multiplied_in_a_rule_of_its_own():
    product = f"{ONCE}net_income_limit_each_further_member"
    module = _module().replace(product, "net_income_limit_for_further_members")
    module += _derived("net_income_limit_for_further_members", product)
    cases = _cases(sizes=range(1, 6))
    for case in cases[4:]:
        case["output"][f"{PREFIX}#net_income_limit_for_further_members"] = 349
    assert not _issues(module, cases)


@pytest.mark.parametrize("columns", [COLUMNS, SWAPPED], ids=["right", "swapped"])
def test_the_step_may_stand_before_the_number_of_members(columns):
    members = ONCE.removesuffix(" * ")
    module = re.sub(rf"{re.escape(ONCE)}(\w+)", rf"\1 * {members}", _module(columns))
    assert f"net_income_limit_each_further_member * {members}" in module
    issues = _issues(module, _cases(columns, sizes=range(1, 6)))
    assert bool(issues) == (columns is SWAPPED)


def _with_tabulated_amount(module):
    """`net_income_limit` in two rules: the printed rows, and the rest."""
    lookup = "net_income_limit_table[household_size]"
    module = module.replace(lookup, "tabulated_net_income_limit")
    return module + _derived("tabulated_net_income_limit", lookup)


def test_another_rule_may_add_the_further_members():
    module = _with_tabulated_amount(_module())
    cases = _cases()
    for case, amount in zip(cases, COLUMNS["net_income_limit"][0], strict=False):
        case["output"][f"{PREFIX}#tabulated_net_income_limit"] = amount
    assert not _issues(module, cases)


@pytest.mark.parametrize(
    ("name", "formula", "amount"),
    [
        # It reads the amount and adds nothing for a further member.
        ("twice_the_limit", "net_income_limit + net_income_limit", 1871 * 2),
        # It works out what to add, and nothing adds it.
        (
            "net_income_limit_for_further_members",
            f"{ONCE}net_income_limit_each_further_member",
            0,
        ),
    ],
)
def test_a_rule_beside_the_lookup_that_does_not_go_on_from_it(name, formula, amount):
    whole = (
        f"if household_size <= {LARGEST}: net_income_limit_table[household_size] "
        f"else: net_income_limit_table[{LARGEST}] + {ONCE}"
        "net_income_limit_each_further_member"
    )
    module = _module()
    assert whole in module
    module = module.replace(whole, "net_income_limit_table[household_size]")
    cases = _cases(sizes=range(1, 5))
    cases[-1]["output"][f"{PREFIX}#{name}"] = amount
    issues = _issues(module + _derived(name, formula), cases)
    assert any("net_income_limit = 2569" in issue for issue in issues)


def _with_a_computed_size(cases, said=range(1, 7)):
    """The module adds up the household size; the cases assert it for `said`."""
    count = "    entity: Household\n    dtype: Count\n    period: Month\n"
    module = _module().replace(
        f"  - name: household_size\n{count}",
        f"  - name: adults\n{count}  - name: children\n{count}",
    )
    module += _derived("household_size", "adults + children").replace(
        "dtype: Money\n    period: Month\n    unit: USD",
        "dtype: Count\n    period: Month",
    )
    for size, case in enumerate(cases, 1):
        case["input"] = {
            f"{PREFIX}#input.adults": 1,
            f"{PREFIX}#input.children": size - 1,
        }
        if size in said:
            case["output"][f"{PREFIX}#household_size"] = size
    return module, cases


@pytest.mark.parametrize("said", [range(1, 7), range(1, 5)])
def test_a_size_that_the_module_works_out(said):
    assert not _issues(*_with_a_computed_size(_cases(), said))


def test_a_wrong_amount_for_a_size_that_the_module_works_out():
    module, cases = _with_a_computed_size(_cases())
    cases[-1]["output"][f"{PREFIX}#net_income_limit"] = 2220
    issues = _issues(module, cases)
    assert any("2569 for household_size = 6" in issue for issue in issues)


def test_the_further_member_is_asked_for_even_with_one_column():
    columns = {"alpha": COLUMNS["net_income_limit"]}
    source = f"Household Size {NET} {_rows(columns)} Each additional member $349"
    cases = _cases(columns)
    assert not _issues(_module(columns), cases, source)
    issues = _issues(_module(columns), cases[:4], source)
    assert any("2569" in issue for issue in issues)
