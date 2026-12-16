"""Macrons belong in NZ Act title words, with ASCII citation keywords."""

import pytest

from tests.test_nz_numeric_recall_discharges import (
    _assert_position_only,
    _digits,
    _missing,
    _positions,
)


@pytest.mark.parametrize(
    "title",
    [
        "Te Ture Whenua M\N{LATIN SMALL LETTER A WITH MACRON}ori Act 1993",
        "the Ng\N{LATIN SMALL LETTER A WITH MACRON}i Tahu Claims Settlement Act 1998",
    ],
    ids=["te-ture-whenua", "ngai-tahu"],
)
def test_macron_act_title_discharges_only_nz_second_section(title):
    _assert_position_only(f"The permit under section 5 or 6 of {title} applies.", 6)


@pytest.mark.parametrize(
    "reference",
    [
        "secti\N{LATIN SMALL LETTER O WITH MACRON}n 5 or 6 of the Act",
        "section 5 or 6 of the \N{LATIN CAPITAL LETTER A WITH MACRON}tea Act 1998",
        "section 5 or 6 of the Harbour m\N{LATIN SMALL LETTER A WITH MACRON}ori Act 1998",
        "section 5 or 6 of the Harbour M\N{LATIN SMALL LETTER A WITH MACRON}ori",
    ],
    ids=["keyword", "capital-initial", "lowercase-title-word", "missing-act-and-year"],
)
def test_macrons_require_ascii_citation_evidence_and_complete_title(reference):
    source = f"The permit under {reference} applies."
    assert 6 in _missing(source, extractor=_digits)
    assert _positions(source, 6, extractor=_digits) == [source.index("6")]


@pytest.mark.parametrize(
    "numeric",
    [
        "\N{VULGAR FRACTION ONE HALF}",
        "\N{SUPERSCRIPT TWO}",
        "\N{ROMAN NUMERAL FOUR}",
        "\N{TAMIL NUMBER TEN}",
    ],
    ids=["fraction", "superscript", "roman-numeral", "tamil-ten"],
)
def test_non_ascii_numerics_in_title_words_keep_the_demand(numeric):
    source = f"The permit under section 5 or 6 of M{numeric} Act 1998 applies."
    assert 6 in _missing(source, extractor=_digits)
    assert _positions(source, 6, extractor=_digits) == [source.index("6")]
