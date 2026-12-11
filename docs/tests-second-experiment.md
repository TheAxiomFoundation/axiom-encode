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
of call 1 with the tests of call 2. Its token counts, its dollar costs and
its duration are the sums of both calls. `records` holds the two calls
apart, with the prompt hash, the trace hash and the output hash of each.

Before call 2 writes, the module, the tests, the trace and the context
manifest of call 1 are copied to
`<output root>/tests-second-call-1/<runner>/<module path without suffix>/`,
each under its name plus `.call-1`. The copies are outside the tree of the runner and are not
`.yaml` files, so no validator reads them as a second module.

Conditions for a run:

- **Escalation off** (`--no-escalation`). With escalation on, the encode
  command retries a failed attempt with a candidate and feedback. The
  helper passes such a retry through with no second call, but the retry
  rewrites the module and the tests, so the final artifact is no longer
  "module of call 1, tests of call 2".
- **No `--apply`.** The helper is for verification-only runs.
- One citation and one runner for each call, as the encode command gives.

## One attempt, two calls

- Call 2 gets the module, an empty test list and no validation feedback.
  It never sees a finding of a validator, so the pair is one generation
  attempt, not a repair loop.
- A call that already is a retry or a repair gets no second call: one that
  carries a candidate, validation feedback, a review contract (required
  test cases or deferred outputs), review findings, producer guidance or a
  legacy replacement, or sets a repair flag. The record says why.
- "Two calls" is the normal case, not a maximum. When an answer holds no
  usable artifact, the harness sends its existing re-prompt one time, for
  call 1 and for call 2 alike. That re-prompt asks for the file again and
  holds no validator finding. A call 2 answer that holds a module, prose,
  or YAML without the file marker causes it.
- If call 2 fails after that re-prompt too, the unit fails: the result has
  no output file and the harness removes the final module and tests. Only
  the copy of call 1 remains.
- Call 2 cannot change the module. An answer that holds a module file is
  refused, as in the production tests-only repair.
- If call 1 writes no module, there is no call 2.

## What changes in the core, and what does not

| Place | Change |
|---|---|
| `ValidationRetryCandidate.context_role` | New value `tests_second`. The default stays `rejected`. |
| Prompt of a tests-only call with that role | A neutral frame ("Module to test") in place of the repair frame; no earlier tests; no "preserve every case" rule. |
| `_materialize_tests_only_repair_artifact` | With that role, and only when the candidate's test list is empty, the returned test file is taken whole, after the test normalization of an ordinary first attempt (`_normalize_first_attempt_test_content`: periods, oracle-hint outputs, table intervals, indexed-parameter outputs), against the fixed module. |

Every prompt and every path without the role is unchanged: the first
prompt, the retry prompt and the production tests-only repair, whose
contract-bound preservation rule still applies.

## Known differences from a one-call encode

- The source text, its checklists and the stable prefix of the prompt are
  the same in both calls. Call 2 has no coverage index and no two-file
  bundle.
- The test file of call 2 gets the same normalization before it is
  written as the test file of a one-call encode. One difference stays: in
  a tests-only call the harness runs no artifact repair **after
  validation** (`allow_artifact_repairs` is off, because such a repair
  can change the module). A one-call encode can get those repairs. State
  this difference with the result.
- The result of the unit carries the trace, the context manifest and the
  prompt hash of call 2, and the output hash of the module that call 1
  wrote. The record of call 1 has its own hashes.
- Cost: at least two model calls for each unit. Compare cost per gate-pass unit,
  not only the pass rate.
- Call 2 cannot fix a defect of the module. The expected gain is on the
  tests checks only.

## Limits

- No model was called to build this. The first real unit of a run is the
  first end-to-end test; run one smoke unit before a registered run.
- The helper expects one citation and one runner for each call, as the
  encode command gives.
