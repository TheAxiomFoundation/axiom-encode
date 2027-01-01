"""The reviewer accepts a constant result that the source states for every case."""

from axiom_encode.harness.validator_pipeline import GENERALIST_REVIEWER_PROMPT

RULE = (
    "\n5. **Fact modeling**: Factual predicates are modeled as inputs or canonical "
    "imports, not hard-coded booleans or deferred placeholders. A formula that is "
    "only `true` or `false` is right when the source states that result for every "
    "case inside the limits that the rule's name, entity and start date give, for "
    "example an unconditional prohibition written as a constant false Judgment. A "
    "fact of the case that the source only assumes, for example that a household has "
    "applied, stays an input. A constant is a blocking defect when the source makes "
    "that result depend on a condition, an exception, a class of persons or a choice "
    "that neither the name nor the formula carries.\n"
)


def test_the_reviewer_has_the_rule_once():
    assert GENERALIST_REVIEWER_PROMPT.count(RULE) == 1
    assert GENERALIST_REVIEWER_PROMPT.count("only `true` or `false`") == 1
