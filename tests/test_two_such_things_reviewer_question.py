"""The reviewer tests a module with two things of one household in one period."""

from axiom_encode.harness.validator_pipeline import GENERALIST_REVIEWER_PROMPT

QUESTION = (
    "\n15. **Two such things**: Where the source decides about something that one "
    "person or household can have more than once in the period, for example a "
    "payment, a bill or an asset, test the module with two such things: one that "
    "meets the condition and one that does not. It is a blocking defect when one "
    "input value or one result of the person or household has to answer for both, so "
    "that one of the two comes out wrong. Name the two things and the wrong result. "
    "It is no defect when the source states the condition of the person or "
    "household, when the source allows only one such thing in the period, or when an "
    "amount input holds only the amounts that meet the condition.\n"
)


def test_the_reviewer_has_the_question_once_and_as_the_last_point():
    assert GENERALIST_REVIEWER_PROMPT.count(QUESTION + "\nScoring rubric:") == 1
    assert GENERALIST_REVIEWER_PROMPT.count("Two such things") == 1
