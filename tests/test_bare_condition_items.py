"""A bare condition cue takes its words from one listed item."""

from pathlib import Path

import pytest

from tests.test_exception_pair_non_condition_text import _case, _findings

SOURCE = (
    Path(__file__).parent / "fixtures/us_replay_benchmark/local-bare-if-2142/source.txt"
).read_text()


def _missing(source, name="permit_valid", *, inverse=False):
    yes, no = ("false", "true") if inverse else ("true", "false")
    return _findings(
        source,
        f"if {name}:\n    {yes}\nelse:\n    {no}",
        {name: "Boolean"},
        [_case({name: value}, value ^ inverse) for value in (False, True)],
    )


@pytest.mark.parametrize("cue", ["if:", "if—", "unless:", "unless—"])
def test_item_after_period_can_supply_condition(cue):
    source = SOURCE.replace("if:", cue)
    assert not _missing(source, inverse=True)
    assert bool(_missing(source)) == cue.startswith("unless")


@pytest.mark.parametrize("name", ["license_current", "permit_valid"])
def test_one_item_suffices(name):
    assert not _missing(SOURCE, name)


@pytest.mark.parametrize(
    "name", ["account_closed", "coverage_renewal", "license_valid"]
)
def test_selector_must_belong_to_one_item(name):
    assert _missing(SOURCE.replace("Coverage", "Coverage renewal"), name)


def test_inline_condition_keeps_its_own_words():
    assert not _missing("Coverage is required if the permit is valid.")
    assert _missing(SOURCE.replace("if:", "if the account is closed:"))


def test_only_children_of_the_cue_supply_words():
    from axiom_encode.harness import source_completeness as sc

    source = (
        "(a) Coverage is required if:\n"
        "(1) The license is current.\n"
        "(2) The permit is valid.\n"
        "(b) The account is closed."
    )
    branches = sc.recognize_source_structure(source)
    (clause,) = sc._source_exception_branches(
        source, branches=branches, active_branches=branches, deferred_paths=set()
    )
    assert clause.condition_items == ("The license is current.", "The permit is valid.")


@pytest.mark.parametrize(
    "source",
    [
        "Coverage is required if:",
        SOURCE.replace("if:", "when:"),
        SOURCE.replace("if:", "if-"),
        SOURCE.replace("The permit is valid.", "The fee is paid. The permit is valid."),
    ],
)
def test_no_matching_list_item(source):
    assert _missing(source)
