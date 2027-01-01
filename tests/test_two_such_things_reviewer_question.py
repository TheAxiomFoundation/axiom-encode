"""The reviewer tests a module with two things of one household in one period."""

from axiom_encode.harness.validator_pipeline import GENERALIST_REVIEWER_PROMPT

QUESTION = (
    "\n15. **Two such things**: Where the source decides about a thing that one "
    "person or household can have more than once in the period, for example a "
    "payment, a bill or an asset, work through the module with two of them that "
    "differ in what the source asks. It is a blocking defect when the inputs and "
    "results on the person or household cannot be right for both. Name the two "
    "things and the wrong result. It is no defect when the source speaks of only "
    "one such thing, when it states the fact of the person or household without "
    "such a thing, when a household result reads the things one by one "
    "(`count_where`, `sum_where`) or from one input that holds the whole "
    "condition, when an input is the count or the total that the source asks for, "
    "or when the result is imported. A missing companion test of two things is "
    "not blocking.\n"
)


def test_the_reviewer_has_the_question_once_and_as_the_last_point():
    assert GENERALIST_REVIEWER_PROMPT.count(QUESTION + "\nScoring rubric:") == 1
    assert GENERALIST_REVIEWER_PROMPT.count("Two such things") == 1
