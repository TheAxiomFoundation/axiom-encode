# Amounts that stay

A program answers for a year. `axiom-encode programs amounts` lists every amount
that an answer reads and that began before that year. Such an amount may still
hold, like an age limit, or it may be last year's. Nothing in the rule files says
which.

`.axiom/composer/amounts-that-stay.jsonl` of a RuleSpec checkout says it, one line
for one version of one rule. Two readers, models of two companies, have read the
whole stored section and agree.

## How to make an entry

1. Write down what has to be read. The folder gets `proposal.jsonl` and each stored
   section as a text file named by its hash:

   ```
   axiom-encode programs entries propose --root R --corpus C \
     (--slot-map S | --program-file P) --from 2027-01-01 --to 2027-12-31 --out FOLDER
   ```

2. Give each reader a copy of `proposal.jsonl` and the texts, and nothing of what
   the other reader wrote.
3. Make the entries on which both agree, and add them to the list:

   ```
   axiom-encode programs entries join --proposal FOLDER/proposal.jsonl \
     --reading ONE --reading OTHER --out ENTRIES
   ```

4. Check the list: `axiom-encode programs entries check --root R --corpus C`.

## What a reader does

Read each section from its first to its last word. One paragraph often states an
amount, and another one raises it every year. Then fill in these fields and change
no others:

- `reading`: one of three.
  - `fixed`: the law states the amount, and nothing in the section changes it from
    year to year.
  - `base`: the law states the start of an increase, and the rule named under
    `about` works the increase out.
  - `until`: like `fixed`, but only up to `last_day`. The words have to print the
    year of that day or of the day after.
- `model` and `read_at`: the reader's model id, and the day.
- `words`: the words of the section that state the amount, copied exactly.
- `adjusts`: the words by which the section raises or lowers any amount from year to
  year, copied exactly, also if they don't touch this amount. `none` if it has none.
- `answers`: one answer to each hint, in the same order. Say what it means for this
  amount.

If you aren't sure, leave `reading` empty. Then there's no entry, and the answers
that read the amount wait.

## What makes an entry void

An entry does nothing any more, and `check` says why, if

- the rule's version, its unit or its proof changed (new pins of imported files
  don't matter),
- a stored section changed,
- the script has another hint now, for example because a new yearly paper changes a
  rule of this name,
- the rule that a `base` is for changed, or another rule reads the amount too.

## What an entry doesn't say

- Whether the law was changed after its text was stored.
- Whether another law, outside the stored section, changes the amount.
- Whether the named models did read the text. The list takes that on trust.
