"""Synthetic controls for the narrowing guards and limits of NZ examples."""

from functools import partial

import pytest

from axiom_encode.bare_structure import nz_example_spans
from axiom_encode.harness import source_completeness as sc
from axiom_encode.harness import validator_pipeline as vp
from tests.test_nz_example_obligations import NZ, US, _analyze

NZ_REGULATION = "nz/regulation/regulation/public/2025/0101/regulation/17"


def test_example_prefix_requires_local_override():
    source = (
        "1\nThe charge is payable—\n"
        "a\nif the tenant owes $17; or\n"
        "b\nif the tenant owes $19.\n"
        "2\nSubclause (1)(a) overrides subclause (1)(b).\n"
        "3\nThe tenant must lodge a deposit of $43.\n"
        "Example 1—A sample charge\n1 | The sample charge is $23."
    )
    assert "\n3\n" not in sc.authoritative_numeric_recall_text(
        source, corpus_citation_path=NZ_REGULATION
    )

    # Every root is still followed by independent prose, but no local
    # override authenticates the prefix. The worked row prevents the ordinary
    # whole-outline walk from authenticating it instead.
    no_override = source.replace(
        "Subclause (1)(a) overrides subclause (1)(b).",
        "The tenant must retain a receipt.",
    )
    assert "\n3\n" in sc.authoritative_numeric_recall_text(
        no_override, corpus_citation_path=NZ_REGULATION
    )


def test_example_before_closing_root_requires_sentence_end():
    source = (
        "1\nThe board must pay $41.\n"
        "Example\nThe tenant receives $61.\n"
        "2\nThe board must pay $73."
    )
    assert 61 not in _analyze(source).source_numeric_occurrence_values

    # The next root is the expected successor with an independent follower,
    # but the example's last line no longer ends a sentence.
    unfinished = source.replace("$61.", "$61 for")
    assert nz_example_spans(unfinished, corpus_citation_path=NZ) == ()
    assert {41, 61, 73} <= set(_analyze(unfinished).source_numeric_occurrence_values)


def test_conjoined_thresholds_excluded_only_inside_nz_example():
    operative = "The board must decide eligibility.\n"
    threshold = (
        "A household whose countable income is less than $540 and whose net "
        "income is less than $320 is eligible."
    )
    extract = partial(vp.extract_typed_numeric_occurrences_from_text, profile="en-US")

    def obligations(source, citation):
        # Use a source-unit branch so the only variable is whether the physical
        # threshold occurrences lie inside the positively located example.
        branches = (
            sc.SourceStructureBranch(
                (), "source-unit", "source unit", source, 0, len(source)
            ),
        )
        examples = nz_example_spans(source, corpus_citation_path=citation)
        existing = sc._source_boundary_obligations(
            branches,
            extract_numeric_occurrences=extract,
            source_text=source,
            corpus_citation_path=citation,
            example_spans=examples,
        )
        conjoined = sc._source_conjoined_threshold_obligations(
            branches,
            branches=branches,
            existing=existing,
            extract_numeric_occurrences=extract,
            source_text=source,
            example_spans=examples,
        )
        return (
            {occurrence.value for _, occurrence in existing},
            {occurrence.value for _, occurrence, _, _ in conjoined},
        )

    outside = operative + threshold
    inside = operative + "Example\n" + threshold
    assert obligations(inside, NZ) == (set(), set())
    assert obligations(outside, NZ) == ({320}, {540})
    assert obligations(inside, US) == obligations(outside, US) == ({320}, {540})


def test_terminal_example_includes_unlabelled_prose_until_boundary():
    operative = "1\nThe board must pay $41.\n"
    worked = "Example\nThe tenant receives $61.\n"
    continuation = "The board must pay $73."
    source = operative + worked + continuation

    # The terminal-example convention includes even operative-looking prose.
    assert nz_example_spans(source, corpus_citation_path=NZ) == (
        (len(operative), len(source)),
    )
    values = set(_analyze(source).source_numeric_occurrence_values)
    assert 41 in values
    assert values.isdisjoint({61, 73})
    assert {41, 61, 73} <= set(_analyze(source, US).source_numeric_occurrence_values)

    note = "Note: This example uses a cap of $89.\n"
    after_note = operative + worked + note + continuation
    assert nz_example_spans(after_note, corpus_citation_path=NZ) == ()
    assert {41, 61, 73, 89} <= set(
        _analyze(after_note).source_numeric_occurrence_values
    )


DEFINITION_PREFIX = "The board must publish awards.\nExample\n"


def test_example_definition_guard_recognizes_both_predicate_arms():
    # "includes" matches only the predicate pattern and "denotes" only the
    # variable-meaning pattern, so each arm of the guard is pinned on its own.
    for predicate in ("includes", "denotes"):
        definition = f"{DEFINITION_PREFIX}{predicate} an award worth $71."
        assert nz_example_spans(definition, corpus_citation_path=NZ) == ()
        assert 71 in _analyze(definition).source_numeric_occurrence_values


@pytest.mark.xfail(
    strict=True,
    reason=(
        'Known limit: "refers to" could also introduce a definition, but '
        "neither the predicate guard nor the variable-meaning guard recognizes it."
    ),
)
def test_example_definition_guard_recognizes_refers_to():
    definition = f"{DEFINITION_PREFIX}refers to an award worth $71."
    assert 71 in _analyze(definition).source_numeric_occurrence_values
