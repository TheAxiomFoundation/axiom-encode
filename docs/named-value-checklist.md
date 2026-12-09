# Named value checklist

In complete-source mode, for a United States target, the encoder prompt
lists the numbers that numeric recall counts in this source unit. The list
comes from the function that the check calls, so the encoder sees which
numbers are counted and which are read as locators.

Code: `src/axiom_encode/harness/named_value_obligations.py`. Tests:
`tests/test_named_value_obligations.py`.

## The checks behind the list

| Check | Message | Rule |
|---|---|---|
| `complete-source-unit:numeric-recall/value-unnamed` | "Authoritative corpus numeric value N has no named scalar representation." | Each counted value is the value of a named scalar. |
| Occurrence count (no registry id) | "Source numeric value N appears K time(s), but only 0 named scalar definition(s) with that value were found." | The same, on the positional inventory. |

Both are per value and all-or-nothing: one named scalar with the value is
enough for every place of the value, and a value with none fails.

The counted numbers are the inventory of the source text minus the numbers
that the numeric-recall reading removes: citations, section and page
numbers, list markers and the other locator masks
(`complete_source_numeric_recall_occurrences`).

## What the list holds

One row for each distinct counted value: the value in the form that the
check compares (a percentage as its rate, `0.05` for "5 percent"), printed
with every digit and no exponent; how many times it is counted; and up to
two bounded excerpts of the source lines that state it. A number that the
reading counts inside a reference has a row with no excerpt.

The contract under the rows says:

- what counts as a named scalar: a rule whose formula is the number, or a
  key or a cell of an indexed parameter's `values:` (the form for a table);
- that the count is per value, and that the rule on distinct named scalars
  for one value in different legal roles still applies;
- that a number outside the list needs no parameter for this check;
- that some listed numbers are labels (a footnote mark, a heading, form,
  section or public-law number, a citation), that a label gets no
  parameter, and that the unit is then refused, which is the correct
  result;
- that every other listed number needs its named scalar with the meaning
  that the source sentence gives it.

The checklist is after the source text. A unit with no counted number gets
no text. Outside complete-source mode, and for a path outside the United
States, nothing is added. The block depends on the source only, so it is
the same in the first prompt and in each retry prompt of a unit.

## What it does not do

- It changes no check and no verdict. It is prompt text only.
- It is not a clearance. The checks run on the candidate as before.
- The checks can ask for less than the list: an imported scalar or a
  source-backed rounding helper can hold a number.
- A row can be a false positive of the reading: a heading number or a form
  number that no mask removes. The check refuses on the same number. The
  checklist tells the encoder not to invent a legal role for such a
  number, so that unit stays refused; the fix for it is in the reading
  (see the identifier-number declarations, issue #2434).
- At most 60 values are printed, the smallest first. The header gives the
  full count, and a cut list says that every other amount of the source
  stays counted. Large tables are the units that reach this limit.
- If the reading fails while the prompt is built, the block is left out
  and one log line says so. The checks read the source again on the
  candidate.

## The risk, and how a run must guard against it

A list of what a check counts makes that check easier to pass. A pass can
then mean "the encoder named every listed number", not "the encoder
encoded the values of the law". A measured run of this checklist therefore
reads properties that the prompt does not name, beside the pass rate:

- the reviewer verdict on gate-pass units;
- parameters whose number the source uses only as a label (the locator
  reading of `_numeric_recall_looks_like_locator` on the place of the
  value), per unit;
- rules and derived rules per unit (a unit must not turn into a list of
  parameters);
- for a hand-checked sample, whether each new parameter's name, unit and
  period follow from the source sentence.

## Proof for a change to the list

1. `uv run python scripts/prompt_differential.py compare --base-ref origin/main --expect-changed <targets>`:
   only United States complete-source targets with a counted number change.
2. `uv run python scripts/replay_us_failure_bundles.py snapshot --check` and
   `ci --base-ref origin/main`: no finding changes.
3. `tests/test_named_value_obligations.py`: on the replay fixtures, each
   stored numeric-recall finding names a value of the list.
