"""The generalist reviewer prompt states the partial and concessive item once."""

from axiom_encode.harness.validator_pipeline import GENERALIST_REVIEWER_PROMPT

ITEM = (
    "13. **Partial and concessive effects**: When the encoding computes an amount "
    "that the source reduces only in part (for example, by the share that is "
    "reimbursed or paid by another party), apply the effect to that part alone "
    "(for example, subtract it or take the remaining amount as an input); do not "
    "zero or keep the whole amount. When the source extends a rule to a case where "
    'a fact is waived or absent (for example, an "even when" or "even though" '
    "clause), the encoding must not still require that fact for that case; an "
    "encoding that does not read that fact meets this.\n"
)


def test_the_item_is_in_the_review_list_once():
    assert GENERALIST_REVIEWER_PROMPT.count(ITEM) == 1
    assert GENERALIST_REVIEWER_PROMPT.count("**Partial and concessive effects**") == 1


def test_the_item_is_the_last_review_item_before_the_rubric():
    review_list = GENERALIST_REVIEWER_PROMPT.split("Scoring rubric:")[0]
    assert review_list.rstrip("\n").endswith(ITEM.rstrip("\n"))
