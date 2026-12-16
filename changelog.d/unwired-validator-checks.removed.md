Remove six `ValidatorPipeline` check methods that nothing has called since the
RuleSpec migration dropped their calls on 2026-04-26: the decomposed-date,
branch-specific output name, `except where` carve-out, exclusion-list output,
placeholder fact and function-style call checks. Validation results do not
change. A test now fails when a `_check_*` method has no caller in encoder
code; five more unwired methods are listed there for a later decision.
