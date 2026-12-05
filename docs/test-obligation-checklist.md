# Test obligation checklist

In complete-source mode, the encoder prompt lists the companion cases
that the tests check will look for in this source unit. The list comes from
the functions that the check calls, so the encoder writes its tests against
the list that grades them.

Code: `src/axiom_encode/harness/test_obligations.py`. Tests:
`tests/test_test_obligations.py`.

## What the list holds

| Section | Check that reads the same list | A row |
|---|---|---|
| Conditions that need a pair of cases | `complete-source-unit:tests/exception-pair-missing` | The branch citation, the required effect (`exclude`, `zero`, `enable`, `change`) and the source excerpt of one exception or applicability condition. |
| Source computations that need a case | `complete-source-unit:tests/formula-branch-unwitnessed` | The branch citation, the character span in the source text and the source excerpt of one computation. |

Each section states its contract in a few lines: for a condition, two cases
of the same period that differ in exactly the controlling input (a direct
local input that the formula of the asserted output branches on) and assert
the affected principal output; for a computation, one case that selects it
and asserts a value that depends on it.

The block depends on the source text only. It is the same in the first
prompt and in each validation-retry or tests-only repair prompt of a unit,
so the stable prefix of the prompt does not change between attempts.

The checklist is after the source text, beside the subparagraph coverage
checklist. A unit with no row gets no text. Outside complete-source mode
nothing is added. The checklist renders for United States citation paths
only (`us/...`, `us-xx/...`). The two checks run for every jurisdiction,
but the effect of the list is measured on United States units; another
jurisdiction keeps its prompt until it is measured too.

## What it does not do

- It changes no check and no verdict. It is prompt text only.
- It is not a clearance. The check runs on the candidate as before.
- The check can ask for less than the list:
  - a branch that the candidate precisely defers needs no case;
  - the tests check runs only for a module with a principal derived rule,
    so a module of parameters only gets no demand;
  - for a source with bound execution evidence (Schedule N, T1170), some
    listed rows are graded by the evidence check of that form
    (`schedule-n-evidence`, `t1170-evidence`), not by the two checks above.
- The check asks for more in one known case: a printed form with its own
  bound evidence reader (the child credit form, the retirement income
  transfer schedule, the student loan schedule). Those obligations come from
  the form structure and are not in the list.
- A row can be a false positive of the source reader (for example a heading
  that holds the word "Exception"). The check refuses on the same row; the
  list makes the row visible.
- At most 40 rows of each kind are printed. The header gives the full count.
- The character positions are offsets into the source text after outer
  white space is removed, as in the findings of the check.

## Why

On 179 one-attempt units of runtime 0.2.2416, 95 units had at least one
pair condition and 58 of those were refused on the pair check. The encoder
wrote more cases in the refused units than in the passing ones, but not for
every condition that the check reads. The prompt named the pair rule only
for a negated exception, and most missing conditions were applicability
conditions. The readers find each of those missing conditions from the
source text alone, before generation.

## Proof for a change to the list

1. `uv run python scripts/prompt_differential.py compare --base-ref origin/main --expect-changed <targets>`:
   only targets with a pair condition or a computation change.
2. `uv run python scripts/replay_us_failure_bundles.py snapshot --check` and
   `ci --base-ref origin/main`: no finding changes.
3. `tests/test_test_obligations.py`: on the replay fixtures, each stored
   pair finding (outside the bound forms) and each stored witness finding
   names a row of the list.

The effect on encodes is measured on the benchmark suite, as a run of the
suite on two encoder commits.
