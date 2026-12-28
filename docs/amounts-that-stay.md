# Amounts that stay

A program answers for whole months, twelve at most. `axiom-encode programs amounts` lists
every number that an answer reads, and says which ones began before the first day that
is asked. Such a number may still hold, like an age limit, or it may be last year's.
Nothing in the rule files says which.

`.axiom/composer/amounts-that-stay.jsonl` of a RuleSpec checkout says it, one line
for one version of one rule from one day to another. It serves every program that answers
for exactly these days. Two readers, models of two companies, have read the whole stored
section and agree.

## How to make an entry

All three commands need the checkout and the tools:

```
--root R --corpus C --composer COMPOSER --engine ENGINE
```

1. Write down what has to be read, for a program file and the last day that the program
   answers for. The folder gets `proposal.jsonl` and each stored section as a text file
   named by its hash:

   ```
   axiom-encode programs entries propose ... --program FILE 2027-12-31 --out FOLDER
   ```

   For a program that `programs assemble` refuses, `propose` and `join` take the request
   instead: `--slot-map REQUEST` (see "What a program does with it").

2. Give each reader a copy of `proposal.jsonl` and the texts, and nothing of what
   the other reader wrote.
3. Make the entries on which both agree:

   ```
   axiom-encode programs entries join ... --program FILE 2027-12-31 \
     --readings ONE OTHER --out ENTRIES
   ```

   The command works out again what it gave to the readers. If a copy says something
   else, there's no entry. For each entry it prints the number and its unit, and from
   both readers the model, the day, the quotations and the answers. Whoever approves the
   entry reads that first: the script doesn't judge whether the words fit the number.
   Then add the lines to the list.

4. Check the list. Name every program that needs one of its entries:

   ```
   axiom-encode programs entries check ... --program FILE 2027-12-31 \
     --program OTHER 2027-09-30
   ```

## What an entry is bound to

An entry names four things: the first and the last day that a program answers for
(`asked_from` and `asked_until`), the address of the rule, and one hash. The hash has
whole things in it:

- the first three,
- the bytes of the rule's file,
- the path and the text of the whole stored section that the file's head names,
- the rule and its version as they stand in the compiled program, with every field, and
  the definition of its unit.

If one of them changes, the entry is void and the number is read again. That's also so
for a change that has nothing to do with the number, like another word in the file. The
next year and any other days get lines of their own, also if they lie within these. Another
program with the same days needs none, if the rule stands in it as it does here. It may
stand there otherwise, for example if a name in its formula is a question in one program
and another rule in the other.

The number, its unit and its section aren't in the entry, because the commands take them
from the program and the law each time.

**An update of the engine can make entries void, and that's on purpose.** If it writes a
formula in another way, a number may stand somewhere else in it. Then two readers look
again.

## What can't have an entry

`propose` names these, writes the rest, and returns 1:

- a rule of the program file itself, because it has no address;
- a rule at whose address there's no file, or a file that names no stored law. A file
  that has a key twice, the old field `corpus_citation_paths` anywhere, or a citation in
  another form than the canonical one can't be used either;
- a law of which nobody can tell the whole section from its path. Only two forms can:
  `us/statute/26/32` and `us/regulation/7/273/2`, with or without a part of the section
  behind them;
- a version that a later paper of a yearly document states. The joined rule has the
  address of the first year's file, and that file's law isn't the one that states the
  number. The declared year has to cover it.

It names each rule that an answer reads and that has no version on some day up to the
last day, and returns 1 for that too. Only the numbers by which the assembler stops a
program may have none. They're known by their name, their first and last day (9999-12-31),
their source and their formula together. An answer of the assembler ends with the last day
on which its month or year can begin, and what it reads counts until that one is over.

## What a reader does

Read the section from its first to its last word. One paragraph often states an
amount, and another one raises it every year. Then fill in these fields and change
no others:

- `reading`: one of three.
  - `fixed`: the law states the amount, and nothing in the section changes it from
    year to year.
  - `until`: like `fixed`, but only up to `last_day`. Both readers have to name the same
    day. If the law's text ends on a day, say `until` and name that day, also if it is
    after `read_until`. That's how long this program reads the number, and another one
    with the same days may read it for longer.
  - `code`: the number is no amount of the law. It stands for one case of a list, such
    as 1 for a joint return, or for a row of a table. This is possible only if
    `code_is_possible` under `about` says so. Leave `words` and `adjusts` empty, and
    say in the answers for which case the number stands.
- `model` and `read_at`: the reader's model id, and the day.
- `words`: the line of the stored text that states the number, or several lines that
  follow each other. Copy whole lines, letter for letter, with a command and not by hand:
  one line can hold a whole subsection.
- `adjusts`: the lines by which the section raises or lowers any amount from year to
  year, in the same form, also if they don't touch this amount. Write `none` if there
  are none.
- `answers`: an answer to each of the four questions, in a sentence of its own and on one
  line. If one doesn't apply, say why. The program's months are `asked_from` to `asked_until`,
  and the unit is under `about`.
  1. Which words of the law print this amount, and in which unit?
  2. If the law prints it in another form (percent, words, a sum), how does it become
     this number?
  3. Is there a later yearly paper for this amount, and does it give one for the
     program's months?
  4. Until when does the law's own text let it apply?

A 0 needs an entry only where it's a result or a factor, such as `else 0`. Quote the
lines that give nothing, or the lines that say who gets something. A 0 in `max(0, x)`
or `x > 0` needs none. For a minus in a formula the engine writes `0 - 49`, and there
only the 49 needs one.

Leave `reading` empty if you aren't sure, or if another rule works out this year's
amount from this one. Then there's no entry, and the answers that read the amount wait.

## What makes an entry void

An entry covers nothing any more, and `check` fails and names it, if

- no program that you name needs it any more, because one of the things that it's bound to
  has changed,
- a quotation isn't made of whole lines of the law, or a `code` stands where none can,
- the program reads the number after `last_day`.

Take the entry out, or have it read again.

`check` looks at the list only. Which amounts still need an entry is asked by `propose`
and by `programs assemble`. With a finished program (`--program`), `propose` and `check`
don't know the declared years and the rules that another one `sets`: `propose` may name a
number that `programs assemble` doesn't ask for. With `--slot-map` it names the same ones.

The commands read the law from `--corpus` and fetch nothing. The release that the
checkout pins has to be there with its signature. Outside the signing workflow, give
its public key with `--corpus-release-public-key`.

## What a program does with it

`axiom-encode programs assemble` refuses a program if one of its outputs reads an older
number without an entry that holds. It names all of them at once: the output, the number,
the page that states it, and the last day on which the output reads it. Then either the
request does without these outputs, or the numbers are read:

```
axiom-encode programs entries propose ... --slot-map REQUEST --out FOLDER
```

This calls the assembler with the same request and writes down what has to be read for
exactly these refusals. No file of the refused program is written. If the request is
refused for anything else too, there's no proposal.

If there are entries, `programs assemble` needs `--corpus`, because an entry is bound to
the stored law.

Two cases need no entry or can't have one:

- A number that a declared year of `.axiom/dated-rule-series.json` states, for as long as
  that year goes on, needs none. The program has to load that year's own file, and the
  file has to have the number since the same day.
- A number that another rule `sets` can't have one. It stands under the address of the
  rule that it replaces, and that address doesn't say which law states it. The assembler
  looks for such rules in every file that the program loads.

**For how long a number is read** is asked for each output by itself, up to the program's
last day, or until another version takes its place. The engine takes the version of the
first day of a month or year and keeps it to the end. So if a number ends in the middle of
a year and another one follows, a yearly answer still rests on the first one, and the first
one has to hold only until the other begins.

**The engine** has to say since when a number holds. An axiom-rules-engine without its
pull request 342 forgets that for a rule with one version and no last day. If an output
reads a number of such a rule, the program is refused with that reason.

## What an entry doesn't say

An entry says that a number of a law holds from one day to another. What a State does
differently, through a waiver or a rate of its own, isn't its subject. That belongs in the
program's request. Nor does it say:

- Whether the law was changed after its text was stored.
- Whether another law, outside the stored section, changes the amount.
- Whether the named models did read the text. The list takes that on trust.
- Whether the number comes from this law. If a rule replaces another one with `sets`, the
  program has the new number under the old address. The answer to the first question is
  the only sign.
