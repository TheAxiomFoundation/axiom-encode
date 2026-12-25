"""Synthetic outputs by household size, compared with the printed columns."""

import contextvars
import re

import pytest
import yaml

from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness.printed_table_columns import _said, printed_table_issues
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
    _moved_table,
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


# How a module may go on above the last row. Rule files write the second one most.
SIZE = "household_size"
FORMS = {
    "plain": f"if {SIZE} <= {LARGEST}: TABLE[{SIZE}] else: TABLE[{LARGEST}] + STEP",
    "parentheses": f"if {SIZE} <= {LARGEST}: TABLE[{SIZE}] "
    f"else: TABLE[{LARGEST}] + (STEP)",
    "reversed": f"if {LARGEST} >= {SIZE}: TABLE[{SIZE}] else: TABLE[{LARGEST}] + STEP",
    "other order": f"if {SIZE} > {LARGEST}: TABLE[{LARGEST}] + STEP "
    f"else: TABLE[{SIZE}]",
    "capped": f"if {SIZE} > {LARGEST}: TABLE[{LARGEST}] + STEP "
    f"else: TABLE[min({SIZE}, {LARGEST})]",
}
EACH = f"({SIZE} - {LARGEST}) * MORE"


def _written(module, form, step=EACH, only=r"\w+"):
    """The module with its lookups in another form, or with another step."""
    written, count = re.subn(
        rf"if {SIZE} <= {LARGEST}: ({only})_table\[.*",
        lambda m: (
            form.replace("STEP", step)
            .replace("TABLE", f"{m[1]}_table")
            .replace("MORE", f"{m[1]}_each_further_member")
        ),
        module,
    )
    assert count == (4 if only == r"\w+" else 1)
    return written


def _asserted(cases, name, amounts):
    for case, amount in zip(cases, amounts, strict=False):
        case["output"][f"{PREFIX}#{name}"] = amount
    return cases


every_form = pytest.mark.parametrize("form", FORMS.values(), ids=list(FORMS))


# --- what a quotation or a name says about the column ------------------------


@pytest.mark.parametrize("owner", ["net_income_limit", "net_income_limit_table"])
def test_quote_overrides_even_a_matching_name(owner):
    issues = _issues(_quote(_module(), owner, GROSS), _cases())
    assert any(NET in issue and GROSS in issue for issue in issues)


def test_a_right_quotation_of_the_output_excuses_no_wrong_one_of_its_table():
    module = _quote(_module(), "net_income_limit", NET)
    module = _quote(module, "net_income_limit_table", GROSS)
    issues = _issues(module, _cases())
    assert ["net_income_limit_table quotes" in issue for issue in issues] == [True]


@pytest.mark.parametrize(
    "names",
    [["food_plan_amount"], COLUMNS, [f"{name}_table" for name in COLUMNS]],
    ids=["one output", "all outputs", "the tables"],
)
def test_a_quotation_of_the_whole_heading_leaves_a_right_module_alone(names):
    module = _module()
    for name in names:
        module = _quote(module, name, HEADINGS)
    assert not _issues(module, _cases())


@pytest.mark.parametrize(
    "labels", [[HEADINGS], [NET, GROSS], ["100% FPIG", "130% FPIG"]]
)
def test_a_quotation_of_several_columns_settles_nothing(labels):
    module = _module(SWAPPED)
    for name in ("net_income_limit", "gross_income_limit"):
        module = _quote(module, name, *labels)
    issues = _issues(module, _cases(SWAPPED))
    assert any("net_income_limit reads 130% FPIG" in issue for issue in issues)


def test_a_percentage_beside_another_label_names_two_columns():
    both = "160% FPIG Maximum Thrifty Food Plan"
    assert not _issues(_quote(_module(), "food_plan_amount", both), _cases())
    issues = _issues(_quote(_module(), "net_income_limit", both), _cases())
    assert any(f"or Maximum Thrifty Food Plan but reads {NET}" in i for i in issues)


def test_a_quotation_of_another_page_says_nothing_about_the_column():
    module = _quote(_module(), "net_income_limit", GROSS, page=f"{CITATION}0")
    assert not _issues(module, _cases())


@pytest.mark.parametrize("excerpt", ["4 $2,130 $2,437 $2,939 $641", "$2,130", "2,130"])
def test_an_amount_is_no_percentage(excerpt):
    columns = {**COLUMNS, "net_income_limit": ((911, 1207, 1533, 2130), 349)}
    module = _quote(_module(columns), "net_income_limit", excerpt)
    page = TABLE.replace("$1,871", "$2,130")
    assert not _issues(module, _cases(columns), page)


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
def test_a_column_with_only_a_percentage_may_be_called_gross(names, excerpt):
    module, cases, page = _six(*names)
    if excerpt:
        module = _quote(module, names[1], excerpt)
    assert not _issues(module, cases, page)


@pytest.mark.parametrize("label", [NET, "Maximum Thrifty Food Plan"])
@pytest.mark.parametrize("ratio", ["elderly", "categorical"])
def test_only_gross_may_mean_a_column_with_only_a_percentage(ratio, label):
    module, cases, page = _six()
    issues = _issues(_quote(module, f"{ratio}_gross_income_limit", label), cases, page)
    assert [f"quotes {label}" in issue for issue in issues] == [True]


@pytest.mark.parametrize(
    "names",
    [
        # "Food" is in the name of the programme too, and a State has a plan.
        {"first": "food_assistance_elderly_limit"},
        {"first": "food_assistance_state_plan_limit"},
        {"first": "safety_net_income_limit"},
        {"first": "other_net_income_limit", "second": "thrifty_amount"},
        {"food": "thrifty_food_plan_100_percent"},
        {"food": "maximum_allotment"},
    ],
)
def test_one_odd_name_is_left_alone(names):
    assert not _issues(*_six(**names))


def test_food_and_plan_apart_are_no_food_plan():
    labels = [NET, "Maximum Thrifty Food Plan"]
    assert _said("food_plan_amount", labels) == (set(), {1})
    assert _said("food_assistance_state_plan_limit", labels) == (set(), set())


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("net_income_limit", "gross_income_limit"),
        ("net_income_limit", "food_plan_amount"),
        ("net_income_limit", "thrifty_amount"),
        ("food_plan_amount", "gross_income_limit"),
        ("monthly_130_percent_gross_income_limit", "gross_limit_at_160_percent"),
    ],
)
def test_two_names_that_each_say_the_column_of_the_other(first, second):
    own = {
        "net_income_limit": "net_income_limit",
        "gross_income_limit": "gross_income_limit",
        "monthly_130_percent_gross_income_limit": "gross_income_limit",
        "gross_limit_at_160_percent": "wider_income_limit",
    }
    a, b = own.get(first, "food_plan_amount"), own.get(second, "food_plan_amount")
    rename = {a: first, b: second}
    right = {rename.get(name, name): cells for name, cells in COLUMNS.items()}
    assert not _issues(_module(right), _cases(right))
    wrong = {**right, first: right[second], second: right[first]}
    issues = _issues(_module(wrong), _cases(wrong))
    assert len(issues) == 2
    assert all(f"{first} reads" in i and f"{second} reads" in i for i in issues)


# A State prints these headings with the gross column first. The words of the net
# column stand between two percentages, of which neither is its own.
GROSS_FIRST = (
    f"Household Size 130% FPIG {GROSS}* {NET} 160% FPIG Maximum Thrifty Food Plan"
)


def _gross_first(gross="gross_income_limit", net="net_income_limit"):
    columns = {
        gross: COLUMNS["gross_income_limit"],
        net: COLUMNS["net_income_limit"],
        "elderly_gross_income_limit": COLUMNS["wider_income_limit"],
        "food_plan_amount": COLUMNS["food_plan_amount"],
    }
    page = f"{GROSS_FIRST} {_rows(columns)} {_further(columns)}"
    return _module(columns), _cases(columns), page


@pytest.mark.parametrize("excerpt", [None, f"{GROSS}*", "160% FPIG"])
def test_a_right_module_on_a_page_with_the_gross_column_first(excerpt):
    module, cases, page = _gross_first()
    if excerpt:
        module = _quote(module, "elderly_gross_income_limit", excerpt)
    assert not _issues(module, cases, page)


@pytest.mark.parametrize("prefix", ["", "snap_"])
def test_swapped_limits_on_a_page_with_the_gross_column_first(prefix):
    names = (f"{prefix}net_income_limit", f"{prefix}gross_income_limit")
    issues = _issues(*_gross_first(*names))
    assert len(issues) == 2
    assert all(f" {name} reads" in issue for issue in issues for name in names)


def test_a_net_column_with_another_percentage_of_its_own_keeps_its_label():
    page = TABLE.replace("(100% FPIG)", "(160% FPIG)")
    assert not _issues(_module(), _cases(), page)
    assert len(_issues(_module(SWAPPED), _cases(SWAPPED), page)) == 2


def test_a_quotation_of_the_column_that_was_read_excuses_no_swap():
    module = _quote(_module(SWAPPED), "net_income_limit", "130% FPIG")
    module = _quote(module, "gross_income_limit", NET)
    assert len(_issues(module, _cases(SWAPPED))) == 2


def test_a_table_by_two_sizes_is_left_alone():
    two = "indexed_by: [household_size, adults]"
    module = _module().replace("indexed_by: household_size", two)
    assert two in module
    assert not _issues(module, _cases())


def test_the_names_of_the_tables_alone_say_nothing():
    module = _module(SWAPPED)
    for old, new in (("net", "x"), ("gross", "net"), ("x", "gross")):
        module = module.replace(
            f"- name: {old}_income_limit\n", f"- name: {new}_income_limit\n"
        )
    assert "- name: gross_income_limit_table" in module
    assert not _issues(module, _cases())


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


# --- how an output goes on above the last printed row ------------------------


@every_form
def test_a_right_module_in_any_form_has_no_finding(form):
    assert not _issues(_written(_module(), form), _cases())


@every_form
def test_swapped_columns_in_any_form(form):
    issues = _issues(_written(_module(SWAPPED), form), _cases(SWAPPED))
    assert len(issues) == 2


@every_form
@pytest.mark.parametrize("star", ["*", ""])
def test_a_step_that_is_added_once_in_any_form(form, star):
    module = _written(_module(), form, step="MORE", only="net_income_limit")
    issues = _issues(module, _cases(), TABLE.replace("*", star))
    assert [str(issue) for issue in issues] == [
        "[complete-source-unit:structure] net_income_limit gives 2220 for a household "
        f"of 6. {NET} (100% FPIG) prints 1871 for 4 and 349 for each additional member."
    ]


@pytest.mark.parametrize(
    ("step", "size", "amount"),
    [
        ("349", 6, 2220),
        (f"({SIZE} - {LARGEST} + 1) * MORE", 5, 2569),
        (f"({SIZE} - {LARGEST}) * gross_income_limit_each_further_member", 5, 2328),
        (f"MORE * ({SIZE} - {LARGEST})", None, None),
    ],
)
def test_the_amount_above_the_last_row(step, size, amount):
    module = _written(_module(), FORMS["plain"], step=step, only="net_income_limit")
    issues = _issues(module, _cases())
    said = f"net_income_limit gives {amount} for a household of {size}."
    assert [said in issue for issue in issues] == ([True] if size else [])


def test_an_increment_under_another_name():
    module = _written(_module(), FORMS["plain"], "net_step", only="net_income_limit")
    module += _derived("net_step", "net_income_limit_each_further_member")
    issues = _issues(module, _asserted(_cases(), "net_step", [349]))
    assert ["net_income_limit gives 2220" in issue for issue in issues] == [True]


@pytest.mark.parametrize(
    "part",
    [
        f"TABLE[{SIZE}]",
        f"TABLE[min({SIZE}, {LARGEST})]",
        f"if {SIZE} <= {LARGEST}: TABLE[{SIZE}] else: 0",
    ],
)
@pytest.mark.parametrize(("step", "wrong"), [(EACH, False), ("MORE", True)])
def test_two_rules_in_place_of_one(part, step, wrong):
    name = "net_income_limit"
    whole = FORMS["plain"].replace(f": TABLE[{SIZE}]", ": printed_rows_of_net_income")
    module = _written(_module(), whole, step, only=name)
    module += _derived(
        "printed_rows_of_net_income", part.replace("TABLE", f"{name}_table")
    )
    issues = _issues(
        module, _asserted(_cases(), "printed_rows_of_net_income", COLUMNS[name][0])
    )
    assert ["net_income_limit gives 2220" in i for i in issues] == [True] * wrong


def _in_two_parts(rest):
    """The step for a fifth member in one rule. `rest` goes on with that amount."""
    module = _written(_module(), rest, only="net_income_limit") + _derived(
        "net_limit_through_five",
        FORMS["plain"]
        .replace("TABLE", "net_income_limit_table")
        .replace("STEP", "net_income_limit_each_further_member"),
    )
    module = module.replace(
        "inputs:\n",
        "inputs:\n  - name: household_is_elderly\n    entity: Household\n"
        "    dtype: Judgment\n    period: Month\n",
    )
    cases = _asserted(
        _cases(), "net_limit_through_five", (*COLUMNS["net_income_limit"][0], 2220)
    )
    cases[-1]["output"][f"{PREFIX}#net_limit_through_five"] = 2220
    for case in cases:
        case["input"][f"{PREFIX}#input.household_is_elderly"] = "not_holds"
    return module, cases


REST = f"net_limit_through_five + max(0, {SIZE} - {LARGEST} - 1) * MORE"


@pytest.mark.parametrize(
    "rest", [REST, f"if household_is_elderly: 0 else: {REST}"], ids=["read", "not"]
)
def test_a_part_that_another_rule_goes_on_with(rest):
    module, cases = _in_two_parts(rest)
    assert not _issues(module, cases)
    # Its quotation is compared all the same.
    issues = _issues(_quote(module, "net_limit_through_five", GROSS), cases)
    assert ["net_limit_through_five quotes" in issue for issue in issues] == [True]


def test_only_the_last_of_two_rules_is_asked_for_the_step():
    issues = _issues(*_in_two_parts("net_limit_through_five"))
    assert ["net_income_limit gives 2220" in issue for issue in issues] == [True]


def test_a_table_with_an_earlier_edition():
    start = "    versions:\n      - effective_from: '2025-10-01'\n        "
    earlier = start.replace("2025", "2024")
    module = _module()
    for name, old in (
        ("net_income_limit_table", "values:\n          1: 901\n          2: 902\n"),
        ("net_income_limit_each_further_member", "formula: |-\n          903\n"),
    ):
        head, rest = module.split(f"  - name: {name}\n")
        rest = rest.replace(start, earlier + old + start.split("\n", 1)[1], 1)
        module = f"{head}  - name: {name}\n{rest}"
    assert module.count("2024-10-01") == 2
    assert not _issues(module, _cases())
    once = _written(module, FORMS["plain"], step="MORE", only="net_income_limit")
    issues = _issues(once, _cases())
    assert ["net_income_limit gives 2220" in issue for issue in issues] == [True]


def test_a_contradicted_column_gets_no_advice_about_its_step():
    module = _written(_module(SWAPPED), FORMS["plain"], step="MORE")
    issues = _issues(module, _cases(SWAPPED))
    assert len(issues) == 4
    assert not any("net_income_limit gives" in issue for issue in issues)
    module = _written(_module(), FORMS["plain"], step="MORE", only="net_income_limit")
    issues = _issues(_quote(module, "net_income_limit", GROSS), _cases())
    assert ["net_income_limit quotes" in issue for issue in issues] == [True]


@pytest.mark.parametrize(
    "form",
    [
        # Nothing for a further member: the amount stays, or there is none.
        f"TABLE[{SIZE}]",
        f"TABLE[min({SIZE}, {LARGEST})]",
        f"if {SIZE} <= {LARGEST}: TABLE[{SIZE}] else: 0",
        # A calculation that also needs another input.
        f"if household_is_elderly: 0 else: TABLE[min({SIZE}, {LARGEST})] + MORE",
    ],
)
def test_what_cannot_be_read_for_certain_passes_as_before(form):
    module = _written(_module(), form, only="net_income_limit").replace(
        "inputs:\n",
        "inputs:\n  - name: household_is_elderly\n    entity: Household\n"
        "    dtype: Judgment\n    period: Month\n",
    )
    cases = _cases()
    for case in cases:
        case["input"][f"{PREFIX}#input.household_is_elderly"] = "not_holds"
    assert not _issues(module, cases)


# --- the module is read, and not its cases ------------------------------------


def test_a_module_that_is_refused_anyway_gets_no_further_finding():
    module = _module(SWAPPED, skip=("food_plan_amount", 2))
    issues = _issues(module, _cases(SWAPPED))
    assert ["numeric value 353 has no" in issue for issue in issues] == [True]


@pytest.mark.parametrize("name", ["", "name:\n    ", "name: 2026\n    "])
def test_a_rule_without_a_name_is_left_alone(name):
    nameless = _parameter("nameless", "Rate", "        formula: |-\n          1.30")
    nameless = nameless.replace("name: nameless\n    ", name)
    assert not _issues(_module() + nameless, _cases())


def test_the_findings_of_two_tables_keep_one_order(monkeypatch):
    second = {
        f"other_{name}": (tuple(amount + 5000 for amount in amounts), more + 5000)
        for name, (amounts, more) in SWAPPED.items()
    }
    payload = yaml.safe_load(_module({**SWAPPED, **second}))
    found = []
    for tables in ((TABLE, _moved_table()), (_moved_table(), TABLE)):
        proven = contextvars.ContextVar("tables", default=tables)
        monkeypatch.setattr(sc, "_PROVEN_PRINTED_SIZE_TABLES", proven)
        found.append([str(issue) for issue in printed_table_issues(payload, CITATION)])
    assert len(found[0]) == 4
    assert found[0] == found[1]


@pytest.mark.parametrize("size", ["NaN", "Infinity", 2.5, None])
def test_a_household_size_that_is_no_number(size):
    cases = _cases()
    cases[-1]["input"][f"{PREFIX}#input.household_size"] = size
    assert not _issues(_module(), cases)


def test_an_amount_of_another_jurisdiction_shows_nothing():
    cases = _cases()
    foreign = {"us-ny:other#net_income_limit": 2220}
    cases[-1]["output"] = {**foreign, **cases[-1]["output"]}
    assert not _issues(_module(), cases)
    once = _written(_module(), FORMS["plain"], step="MORE", only="net_income_limit")
    cases[-1]["output"] = {**cases[-1]["output"], "us-ny:other#net_income_limit": 2569}
    assert len(_issues(once, cases)) == 1


def test_no_case_above_the_last_row_is_asked_for():
    assert not _issues(_module(), _cases(sizes=range(1, 5)))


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


def test_a_size_that_the_module_works_out():
    module, cases = _with_a_computed_size(_cases())
    assert not _issues(module, cases)
    once = _written(module, FORMS["plain"], step="MORE", only="net_income_limit")
    issues = _issues(once, cases)
    assert ["net_income_limit gives 2220" in issue for issue in issues] == [True]


def test_the_step_is_checked_even_with_one_column():
    columns = {"alpha": COLUMNS["net_income_limit"]}
    source = f"Household Size {NET} {_rows(columns)} Each additional member $349"
    assert not _issues(_module(columns), _cases(columns), source)
    once = _module(columns).replace(ONCE, "")
    assert len(_issues(once, _cases(columns), source)) == 1
