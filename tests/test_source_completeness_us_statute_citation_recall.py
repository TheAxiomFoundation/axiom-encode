"""U.S. Code citation lists are locators, not SNAP policy amounts."""

from axiom_encode.harness.source_completeness import authoritative_numeric_recall_text
from axiom_encode.harness.validator_pipeline import (
    extract_typed_numeric_inventory_occurrences_from_text,
)


def _recall_values(source: str, citation: str) -> set[float]:
    cleaned = authoritative_numeric_recall_text(source, corpus_citation_path=citation)
    return {
        occurrence.value
        for occurrence in extract_typed_numeric_inventory_occurrences_from_text(
            cleaned, profile="legacy"
        )
    }


def test_bracketed_usc_et_seq_list_does_not_demand_named_scalars():
    source = (
        "receives disability payments under the Social Security Act "
        "[ 42 U.S.C. 301 et seq., 401 et seq., 1201 et seq., "
        "1351 et seq., 1381 et seq.] and receives a $45 payment"
    )

    assert _recall_values(source, "us/statute/7/2012/j") == {45}


def test_usc_locator_mask_does_not_hide_a_non_citation_amount():
    source = "[42 U.S.C. 301 et seq., 401 dollars] The household receives $1201."

    values = _recall_values(source, "us/statute/7/2012/j")

    assert {401, 1201} <= values


def test_usc_list_with_a_word_before_its_last_section_is_a_reference():
    # Words of 7 U.S.C. 2014(a), as stored.
    source = (
        "aid to the aged, blind, or disabled under title I, X, XIV, or XVI of the Social Security Act "
        "[ 42 U.S.C. 301 et seq., 1201 et seq., 1351 et seq., or 1381 et seq.], shall be eligible"
    )

    assert _recall_values(source, "us/statute/7/2014/a") == set()
    assert (
        _recall_values(source.replace(", or ", ", and "), "us/statute/7/2014/a")
        == set()
    )


def test_amounts_beside_a_usc_list_with_a_word_stay():
    source = "Pay $25 [42 U.S.C. 1 et seq., or 2 et seq.] and $60."

    assert _recall_values(source, "us/statute/7/2014/a") == {25, 60}


def test_a_usc_list_of_another_form_stays_unread():
    cases = {
        "[42 U.S.C. 301 et seq., or 401 dollars] The household receives $1201.": {
            401,
            1201,
        },
        "[42 U.S.C. 301 et seq., or 401 et seq., 50 dollars]": {401, 50},
        "[42 U.S.C. 301 et seq., or or 401 et seq.]": {401},
        "[42 U.S.C. 301 et seq. or 401 et seq.]": {401},
        "42 U.S.C. 301 et seq., or 401 et seq., pays": {401},
    }

    for source, expected in cases.items():
        assert expected <= _recall_values(source, "us/statute/7/2014/a"), source
