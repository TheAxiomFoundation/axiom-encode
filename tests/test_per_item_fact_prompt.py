"""The encoder's instructions put a fact about one of several things on that thing.

When a text decides about each payment, expense or asset, one yes/no input on
the person or household gives one answer for all of them. These tests pin the
instruction in the full prompt and in the short form for a retry after an
empty answer. They do not show that a model follows it; that needs a measured
run.
"""

import pytest

from axiom_encode.harness import evals
from axiom_encode.prompts.encoder import SOURCE_SCOPE_PROTOCOL


def _flat(text: str) -> str:
    return " ".join(text.split())


FULL = _flat(SOURCE_SCOPE_PROTOCOL)
SHORT = _flat(evals._MINIMAL_SCOPE_HINT)


@pytest.mark.parametrize("text", [FULL, SHORT], ids=["full", "short"])
def test_both_forms_name_the_item_entity_the_test_and_the_relation(text):
    assert "one person or household can have more than once in the period" in text
    assert "on an entity for that thing" in text
    assert "one that meets the condition and one that does not" in text
    assert "`data_relation` with `count_where` or `sum_where`" in text


def test_the_full_form_says_when_a_fact_stays_on_the_person_or_household():
    assert (
        "Keep a fact on the person or household when the source states it of them"
        in FULL
    )
    assert "when the source allows only one such thing in the period" in FULL
    # The count-threshold instruction asks for a `Count` input; the two agree.
    assert "stays a `Count` input" in FULL


def test_the_retry_after_an_empty_answer_keeps_the_instruction():
    prompt = f"Task.\n{SOURCE_SCOPE_PROTOCOL}\nAdditional encoding guidance:\n- Keep."
    trimmed = evals._strip_source_scope_protocol(prompt)
    assert "Two-item test:" in prompt and "Two-item test:" not in trimmed
    assert "Test it with two such things in one period" in trimmed
