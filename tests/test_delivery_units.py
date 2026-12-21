"""The shared encode-unit definition: largest row inside the size limits."""

from __future__ import annotations

from axiom_encode.delivery.scope import CorpusUnits
from axiom_encode.delivery.units import (
    COVERED,
    NEEDS_SPLIT,
    SPLIT_PARENT,
    TOO_SMALL,
    UNIT,
    SizeLimits,
    encode_units,
    source_class,
)


def _corpus(chars: dict[str, int]) -> CorpusUnits:
    return CorpusUnits(tuple(sorted(chars)), chars, "test")


def test_source_class_is_the_second_path_segment():
    assert source_class("us/statute/7/2014") == "statute"
    assert source_class("us-co/regulation/10-ccr/1") == "regulation"
    assert source_class("us-va/manual/dss/snap/page-4") == "manual"
    assert source_class("us/guidance/usda/fns/memo") == "manual"
    assert source_class("us") == "manual"


def test_the_largest_row_inside_the_limits_is_the_unit_and_covers_its_children():
    corpus = _corpus(
        {
            "us/statute/7/2014/d": 1200,
            "us/statute/7/2014/d/1": 500,
            "us/statute/7/2014/d/2": 60,
        }
    )
    found = encode_units(corpus, ["us/statute/7/2014/d"])
    assert found.states == {
        "us/statute/7/2014/d": UNIT,
        "us/statute/7/2014/d/1": COVERED,
        "us/statute/7/2014/d/2": COVERED,
    }
    assert found.counts() == {
        UNIT: 1,
        COVERED: 2,
        SPLIT_PARENT: 0,
        NEEDS_SPLIT: 0,
        TOO_SMALL: 0,
    }


def test_a_long_row_gives_its_place_to_the_rows_under_it():
    corpus = _corpus(
        {
            "us/statute/7/2014": 9000,
            "us/statute/7/2014/a": 800,
            "us/statute/7/2014/b": 4000,  # long, with rows under it
            "us/statute/7/2014/b/1": 1500,
            "us/statute/7/2014/b/2": 2400,  # long leaf
            "us/statute/7/2014/c": 90,  # short, parent is not a unit
        }
    )
    found = encode_units(corpus, ["us/statute/7/2014"])
    assert found.units == {"us/statute/7/2014/a", "us/statute/7/2014/b/1"}
    assert found.of(SPLIT_PARENT) == {"us/statute/7/2014", "us/statute/7/2014/b"}
    assert found.needs_split == {"us/statute/7/2014/b/2"}
    assert found.too_small == {"us/statute/7/2014/c"}


def test_the_limit_follows_the_source_class_of_the_row():
    corpus = _corpus(
        {
            "us/statute/7/2014/e": 2800,
            "us-co/regulation/10-ccr/1": 1501,
            "us-va/manual/dss/snap/page-4": 2800,
            "us-va/manual/dss/snap/page-5": 3001,
        }
    )
    found = encode_units(corpus, list(corpus.paths))
    assert found.units == {"us-va/manual/dss/snap/page-4"}
    assert found.needs_split == {
        "us/statute/7/2014/e",
        "us-co/regulation/10-ccr/1",
        "us-va/manual/dss/snap/page-5",
    }


def test_the_floor_and_the_limit_are_inclusive():
    corpus = _corpus(
        {
            "us/statute/1/a": 149,
            "us/statute/1/b": 150,
            "us/statute/1/c": 1500,
            "us/statute/1/d": 1501,
        }
    )
    found = encode_units(corpus, ["us/statute/1"])
    assert found.units == {"us/statute/1/b", "us/statute/1/c"}
    assert found.too_small == {"us/statute/1/a"}
    assert found.needs_split == {"us/statute/1/d"}


def test_a_row_is_judged_once_when_cited_paths_overlap():
    corpus = _corpus({"us/statute/7/2014/d": 1200, "us/statute/7/2014/d/1": 500})
    found = encode_units(corpus, ["us/statute/7/2014/d/1", "us/statute/7/2014/d"])
    assert found.units == {"us/statute/7/2014/d"}
    assert found.states["us/statute/7/2014/d/1"] == COVERED


def test_an_ancestor_outside_the_cited_paths_does_not_cover_a_row():
    corpus = _corpus({"us/statute/7/2014/d": 1200, "us/statute/7/2014/d/1": 500})
    found = encode_units(corpus, ["us/statute/7/2014/d/1"])
    assert found.states == {"us/statute/7/2014/d/1": UNIT}


def test_a_cited_path_with_no_row_counts_through_the_row_that_holds_it():
    corpus = _corpus({"us/statute/7/2014/d": 1200, "us/statute/7/2015": 7000})
    found = encode_units(
        corpus,
        ["us/statute/7/2014/d/1/A", "us/statute/7/2015/e/2", "us/statute/7/9999"],
    )
    assert found.states == {
        "us/statute/7/2014/d": UNIT,
        "us/statute/7/2015": NEEDS_SPLIT,
    }
    assert found.missing == ["us/statute/7/9999"]


def test_a_sibling_path_with_the_same_prefix_is_not_under_the_cited_path():
    corpus = _corpus({"us/statute/7/2014": 9000, "us/statute/7/20145": 400})
    found = encode_units(corpus, ["us/statute/7/2014"])
    assert found.states == {"us/statute/7/2014": NEEDS_SPLIT}


def test_other_limits_can_be_given():
    corpus = _corpus({"us/statute/7/2014/e": 2800, "us/statute/7/2014/f": 100})
    limits = SizeLimits(floor=50, limit={"statute": 3000, "manual": 3000})
    found = encode_units(corpus, ["us/statute/7/2014"], limits)
    assert found.units == {"us/statute/7/2014/e", "us/statute/7/2014/f"}
