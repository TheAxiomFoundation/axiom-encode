from axiom_encode.harness.source_completeness import authoritative_numeric_recall_text
from tests.test_source_completeness import EN_NUMERIC_OCCURRENCE_EXTRACTOR, _analyze

NZ = "nz/statute/example/section/72"


def _demanded_values(source: str) -> set[float]:
    return set(
        _analyze(
            "format: rulespec/v1\nmodule: {}\nrules: []\n",
            source,
            corpus_citation_path=NZ,
            extract_numeric_occurrences=EN_NUMERIC_OCCURRENCE_EXTRACTOR,
        ).source_numeric_occurrence_values
    )


def test_nz_locator_requires_compatible_statutory_parent():
    # The citation starts within the sentence and continues into the parent
    # tail, so the whole-text bare-citation route cannot fire. Nor can the
    # intro route: "on" is not an intro word and "of section" is not a
    # reference boundary at the label's end.
    source = "The fee is based on clause 41 of section 67."
    assert "clause 41" in authoritative_numeric_recall_text(
        source, corpus_citation_path=NZ
    )
    assert 41 in _demanded_values(source)
    assert 41 not in _demanded_values(source.replace("section", "Schedule"))


def test_nz_locator_masks_only_a_plain_ordinal_not_a_lettered_label():
    # The single spaced suffix letter is part of the label. For these
    # keywords only a single plain ordinal is ever masked, so a lettered
    # label stays demanded with or without a compatible parent tail.
    source = "The fee is $53 under clause 41 a."
    assert "clause 41 a." in authoritative_numeric_recall_text(
        source, corpus_citation_path=NZ
    )
    assert _demanded_values(source) == {41, 53}
    assert _demanded_values(source.replace("41 a", "41")) == {53}

    with_parent = "The fee is $53 under clause 41 a of Schedule 2."
    assert _demanded_values(with_parent) == {41, 53}
    assert _demanded_values(with_parent.replace("41 a", "41")) == {53}


def test_nz_bare_locator_requires_start_of_text():
    assert _demanded_values("clause 43") == set()
    # End exactly at the label, without punctuation or an intro word. This
    # exercises the start-of-text condition independently of the end guard.
    source = "The next entry is clause 43"
    assert source == authoritative_numeric_recall_text(source, corpus_citation_path=NZ)
    assert _demanded_values(source) == {43}


def test_nz_bare_locator_requires_end_of_text():
    assert _demanded_values("clause 47") == set()
    # Begin at the label's keyword, but continue into a quantity noun. There
    # is neither an intro word nor a parent proving a locator here.
    source = "clause 47 days remain."
    assert source == authoritative_numeric_recall_text(source, corpus_citation_path=NZ)
    assert _demanded_values(source) == {47}
