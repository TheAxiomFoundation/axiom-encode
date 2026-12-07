# Tests second (experiment only)

A two-call encode for a benchmark arm. Call 1 is today's encode call: it
writes the module and its tests. Call 2 gets the module of call 1 as a
fixed input and writes the companion test file again, from the rules of
the module and the test obligation checklist
(`docs/test-obligation-checklist.md`). The tests of call 1 are dropped.

No production path uses this. The CLI, the signing lane and the queue call
`run_model_eval` one time, as before.

Code: `src/axiom_encode/harness/tests_second.py`, and one prompt role and
one materialization branch in `harness/evals.py`. Tests:
`tests/test_tests_second.py`.

## How a run uses it

The run wrapper puts the helper around the `run_model_eval` that its encode
entry point calls, in the same process:

```python
from axiom_encode import cli
from axiom_encode.harness.tests_second import TestsSecond

arm = TestsSecond()
cli.run_model_eval = arm.wrap(cli.run_model_eval)
# ... run `encode` as for every other arm ...
arm.records  # one record per unit: both calls' tokens and wall time
```

The wrapped function returns one result for the final artifact: the module
of call 1 with the tests of call 2. Its token counts and its duration are
the sums of both calls. `records` holds the two calls apart, with the
prompt hash of each. The module and tests of call 1 are copied to
`tests-second-call-1/` beside the final files before call 2 writes.

## One attempt, two calls

- Call 2 gets the module, an empty test list and no validation feedback.
  It never sees a finding of a validator, so the pair is one generation
  attempt, not a repair loop.
- A call that already is a retry or a repair gets no second call: one that
  carries a candidate, validation feedback, review findings, producer
  guidance or a legacy replacement, or sets a repair flag. The record says
  why.
- Call 2 cannot change the module. An answer that holds a module file is
  refused, as in the production tests-only repair.
- If call 1 writes no module, there is no call 2.

## What changes in the core, and what does not

| Place | Change |
|---|---|
| `ValidationRetryCandidate.context_role` | New value `tests_second`. The default stays `rejected`. |
| Prompt of a tests-only call with that role | A neutral frame ("Module to test") in place of the repair frame; no earlier tests; no "preserve every case" rule. |
| `_materialize_tests_only_repair_artifact` | With that role, and only when the candidate's test list is empty, the returned test file is taken whole. |

Every prompt and every path without the role is unchanged: the first
prompt, the retry prompt and the production tests-only repair, whose
contract-bound preservation rule still applies.

## Known differences from a one-call encode

- The source text, its checklists and the stable prefix of the prompt are
  the same in both calls. Call 2 has no coverage index and no two-file
  bundle.
- In a tests-only call the harness runs no artifact repair after
  generation. A one-call encode does. So the tests of call 2 are scored as
  the model wrote them.
- Cost: two model calls for each unit. Compare cost per gate-pass unit,
  not only the pass rate.
- Call 2 cannot fix a defect of the module. The expected gain is on the
  tests checks only.

## Limits

- No model was called to build this. The first real unit of a run is the
  first end-to-end test; run one smoke unit before a registered run.
- The helper expects one citation and one runner for each call, as the
  encode command gives.
