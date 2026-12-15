import json

import pytest

from axiom_encode.judges import drift


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("true", "1"),
        ("1", "true"),
        ("true", "1.0"),
        ("1.0", "true"),
        ("false", "0"),
        ("0", "false"),
        ("false", "0.0"),
        ("0.0", "false"),
    ],
)
@pytest.mark.parametrize("nested", [False, True], ids=["scalar", "nested"])
def test_boolean_number_changes(before, after, nested):
    if nested:
        before = f'[{{"amount": 5, "value": {before}}}, {{"value": 7}}]'
        after = f'[{{"amount": 5, "value": {after}}}, {{"value": 7}}]'

    diffs = drift.semantic_diff(f"data: {before}\n", f"data: {after}\n")

    assert len(diffs) == 1
    diff = diffs[0]
    assert diff["path"] == "data"
    assert diff["change"] == ("list_changed" if nested else "value_changed")
    # JSON distinguishes booleans from numbers even inside the reported list.
    assert json.dumps(diff["merged"]) == before
    assert json.dumps(diff["regenerated"]) == after


@pytest.mark.parametrize(("before", "after"), [("[1]", "1"), ("1", "[1]")])
def test_list_replaced_by_scalar_is_a_value_change(before, after):
    (diff,) = drift.semantic_diff(f"data: {before}\n", f"data: {after}\n")
    assert diff["change"] == "value_changed"


def test_equivalent_numbers_and_reordered_collections_do_not_drift():
    before = "count: 1\nitems: [{value: true, amount: 0}, {value: false}]\n"
    after = "items: [{value: false}, {amount: 0.0, value: true}]  # moved\ncount: 1.0\n"

    assert drift.semantic_diff(before, before) == []
    assert drift.semantic_diff(before, after) == []


def test_check_module_counts_boolean_changes_beyond_the_preview():
    count = drift.MAX_RETAINED_DIFFS + 1
    merged = "".join(f"item{i}: [false]\n" for i in range(count))
    regenerated = "".join(f"item{i}: [0]\n" for i in range(count))

    result = drift.check_module("data.yaml", merged, lambda _name, _text: regenerated)

    assert result.error is None
    assert result.drifted is True
    assert result.diff_count == count
    assert len(result.diffs) == drift.MAX_RETAINED_DIFFS
