"""A rule file's reasons rest on the law (axiom-encode#3203)."""

from axiom_encode.harness.validator_pipeline import GENERALIST_REVIEWER_PROMPT
from tests.test_range_bound_prompt_rule import _copies, _flat

RULE = (
    "- A `reading`, a `basis`, a deferral's `reason`, `module.summary` and a rule's "
    "`description` rest on the law's own words. They name no note, instruction, "
    "finding or review from the drafting of this file. Where the law itself speaks "
    "of a review finding or a note, quote it as printed."
)
QUESTION = (
    "\n13. **Reasons**: Non-blocking: a `reading` (alternatives too), `basis`, "
    "`reason`, summary or description resting on a drafting note, instruction or "
    "review, not the law.\n\nScoring rubric:"
)


def test_every_copy_of_the_instructions_has_the_rule_once(tmp_path):
    for name, prompt in _copies(tmp_path).items():
        assert _flat(prompt).count(RULE) == 1, name


def test_the_reviewer_of_a_file_is_asked_once():
    assert GENERALIST_REVIEWER_PROMPT.count(QUESTION) == 1
