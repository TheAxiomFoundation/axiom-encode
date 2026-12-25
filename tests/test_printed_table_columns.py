"""Synthetic household-size lookups and their companion evidence."""

import pytest

from tests.test_printed_table_heading_star import (
    CITATION,
    COLUMNS,
    HEADINGS,
    TABLE,
    _cases,
    _issues,
    _module,
    _rows,
)

NET = "Maximum Net Monthly Income"
GROSS = "Maximum Gross Monthly Income"


def _quote(module, name, label):
    return module.replace(
        f"name: {name}\n",
        f"""name: {name}
    metadata:
      proof:
        atoms:
          - path: versions[0].formula
            kind: amount
            source:
              corpus_citation_path: {CITATION}
              excerpt: "{label}"
""",
    )


def test_quote_overrides_even_a_matching_name():
    issues = _issues(_quote(_module(), "net_income_limit", GROSS), _cases())
    assert any(NET in issue and GROSS in issue for issue in issues)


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
        _cases(columns, further=False),
        f"Household Size {source} {_rows(columns)}",
    )


def test_two_distinct_columns_need_links():
    columns = {
        "alpha": COLUMNS["net_income_limit"],
        "beta": COLUMNS["gross_income_limit"],
    }
    source = f"Household Size {NET} {GROSS} {_rows(columns)}"
    assert _issues(
        _module(columns, further=False), _cases(columns, further=False), source
    )


@pytest.mark.parametrize("duplicate", [False, True])
def test_shared_amounts_abstain(duplicate):
    net = COLUMNS["net_income_limit"]
    columns = {
        "alpha": net,
        "beta": net if duplicate else ((911, 1571, 1993, 2437), 457),
    }
    source = f"Household Size {NET} {GROSS} {_rows(columns)}"
    assert not _issues(
        _module(columns, further=False), _cases(columns, further=False), source
    )


def test_single_column_needs_no_link():
    columns = {"alpha": COLUMNS["net_income_limit"]}
    assert not _issues(
        _module(columns, further=False),
        _cases(columns, further=False),
        f"Household Size {NET} {_rows(columns)}",
    )


def test_merged_heading_abstains():
    columns = {
        "alpha": COLUMNS["net_income_limit"],
        "beta": COLUMNS["gross_income_limit"],
    }
    assert not _issues(
        _module(columns, further=False),
        _cases(columns, further=False),
        f"Household Size {NET} {_rows(columns)}",
    )


def test_lower_of_two_columns_is_not_a_single_column():
    module = _module(further=False).replace(
        "net_income_limit_table[household_size]",
        "min(net_income_limit_table[household_size], gross_income_limit_table[household_size])",
    )
    assert not _issues(
        _quote(module, "net_income_limit", GROSS),
        _cases(further=False),
        f"{HEADINGS} {_rows()}",
    )


@pytest.mark.parametrize("star", ["*", ""])
def test_size_six_must_assert_two_steps(star):
    cases = _cases()
    cases[-1]["output"] = cases[-2]["output"]
    issues = _issues(_module(), cases, TABLE.replace("*", star))
    assert any("2569" in issue and "6" in issue for issue in issues)


def test_two_outputs_using_only_one_column_need_no_link():
    columns = {
        "alpha": COLUMNS["net_income_limit"],
        "beta": COLUMNS["gross_income_limit"],
    }
    module = _module(columns, further=False).replace("beta_table[", "alpha_table[")
    cases = _cases(dict.fromkeys(columns, columns["alpha"]), further=False)
    assert not _issues(module, cases, f"Household Size {NET} {GROSS} {_rows(columns)}")


def test_one_output_can_still_contradict_its_proof():
    columns = {
        "alpha": COLUMNS["net_income_limit"],
        "beta": COLUMNS["gross_income_limit"],
    }
    module = _module(columns, further=False).replace("beta_table[", "alpha_table[")
    cases = _cases(dict.fromkeys(columns, columns["alpha"]), further=False)
    issues = _issues(
        _quote(module, "alpha", GROSS),
        cases,
        f"Household Size {NET} {GROSS} {_rows(columns)}",
    )
    assert any(NET in issue and GROSS in issue for issue in issues)


@pytest.mark.parametrize("name", ["monthly_net", "monthlyNet"])
def test_clear_short_names_link_the_columns(name):
    columns = {
        name: COLUMNS["net_income_limit"],
        "gross_cap": COLUMNS["gross_income_limit"],
    }
    assert not _issues(
        _module(columns, further=False),
        _cases(columns, further=False),
        f"Household Size {NET} {GROSS} {_rows(columns)}",
    )


def test_percentage_distinguishes_the_gross_columns():
    issues = _issues(
        _quote(_module(), "gross_income_limit", f"{GROSS}* 160% FPIG"), _cases()
    )
    assert any("130% FPIG" in issue and "160% FPIG" in issue for issue in issues)


def test_missing_second_step_is_asked_for_even_with_one_column():
    columns = {"alpha": COLUMNS["net_income_limit"]}
    source = f"Household Size {NET} {_rows(columns)} Each additional member $349"
    cases = _cases(columns)
    assert not _issues(_module(columns), cases, source)
    assert any(
        "2569" in issue for issue in _issues(_module(columns), cases[:-1], source)
    )
