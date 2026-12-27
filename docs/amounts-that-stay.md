# Amounts that stay

A program answers for a year. `axiom-encode programs amounts` lists every number
that an answer reads, and says which ones began before that year. Such a number may
still hold, like an age limit, or it may be last year's. Nothing in the rule files
says which.

`.axiom/composer/amounts-that-stay.jsonl` of a RuleSpec checkout says it, one line
for one version of one rule. Two readers, models of two companies, have read the
whole stored section and agree.

## How to make an entry

1. Write down what has to be read. The folder gets `proposal.jsonl` and each stored
   section as a text file named by its hash:

   ```
   axiom-encode programs entries propose --root R --corpus C \
     --program-file P --composer COMPOSER --engine ENGINE \
     --from 2027-01-01 --to 2027-12-31 --out FOLDER
   ```

2. Give each reader a copy of `proposal.jsonl` and the texts, and nothing of what
   the other reader wrote.
3. Make the entries on which both agree, and add them to the list:

   ```
   axiom-encode programs entries join --proposal FOLDER/proposal.jsonl \
     --reading ONE --reading OTHER --out ENTRIES
   ```

4. Check the list. Name every program that reads one of its numbers, because an entry
   can only be compared with a built program:

   ```
   axiom-encode programs entries check --root R --corpus C \
     --composer COMPOSER --engine ENGINE --program-file P --program-file Q
   ```

## What an entry is bound to

- **The version in the compiled program:** the address of its rule, its first day, its
  formula or table, and the rule's type and unit. The last day isn't part of it, because
  joining two years of a document sets one that no file states.
- **The stored law of the rule's own address:** what the head of the file at that address
  names, always the whole section.

**An update of the engine can make entries void, and that's on purpose.** If it writes a
formula in another way, a number may stand somewhere else in it. Then two readers look
again.

## What can't have an entry

`propose` names these, writes the rest, and returns 1:

- a rule of the program file itself, because it has no address;
- a rule at whose address there's no file, or a file whose head names no stored law;
- a version that a later paper of a yearly document states. The joined rule has the
  address of the first year's file, and that file's law isn't the one that states the
  number. The declared year has to cover it.

## What a reader does

Read each section from its first to its last word. One paragraph often states an
amount, and another one raises it every year. Then fill in these fields and change
no others:

- `reading`: one of three.
  - `fixed`: the law states the amount, and nothing in the section changes it from
    year to year.
  - `until`: like `fixed`, but only up to `last_day`. The words have to print the
    year of that day or of the day after.
  - `code`: the number is no amount of the law. It stands for one case of a list, such
    as 1 for a joint return, or for a row of a table. This is possible only if
    `code_is_possible` under `about` says so. Fill in `why` with one line, and leave
    `words`, `adjusts` and `answers` empty.
- `model` and `read_at`: the reader's model id, and the day.
- `words`: the words that state the number, copied exactly (`quote`), and the section
  in which they stand (`citation_path`). Begin and end with a whole word or number.
- `adjusts`: the words by which a section raises or lowers any amount from year to
  year, in the same form, also if they don't touch this amount. Write `none` if no
  section does that.
- `answers`: one answer to each hint, in the same order. Say what it means for this
  amount. If a hint says that the text doesn't print a number, name the words that
  state it another way, such as "one half". If there are none, make no entry.
- `why`: only for a `code`.

A 0 needs an entry only where it's a result or a factor, such as `else 0`. Quote the
words that give nothing, or the words that say who gets something. A 0 in `max(0, x)`
or `x > 0` needs none. For a minus in a formula the engine writes `0 - 49`, and there
only the 49 needs one.

Leave `reading` empty if you aren't sure, or if another rule works out this year's
amount from this one. Then there's no entry, and the answers that read the amount wait.

## What makes an entry void

An entry covers nothing any more, and `check` fails and says why, if

- no program that you name has this version any more,
- the stored law changed, or the head of the file names another one,
- the script has another hint now, for example because a new yearly paper changes a
  rule of this name.

Take the entry out, or have it read again.

`check` looks at the list. Whether an entry covers what a certain program reads is asked
when that program is assembled.

`check` and `propose` read the law from `--corpus` and fetch nothing. The release that
the checkout pins has to be there with its signature. Outside the signing workflow, give
its public key with `--corpus-release-public-key`.

## What an entry doesn't say

- Whether the law was changed after its text was stored.
- Whether another law, outside the stored section, changes the amount.
- Whether the named models did read the text. The list takes that on trust.
- Whether the number comes from this law. If a rule replaces another one with `sets`, the
  program has the new number under the old address. The hint that the text doesn't print
  the number is the only sign.
