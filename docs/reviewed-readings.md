# Reviewed readings

A review changes one demand at one occurrence. To propose one, run
`uv run python scripts/reviewed_reading_digest.py SOURCE.txt "exact phrase"`.
Choose the intended zero-based character offset among all matches. The digest
covers UTF-8 after stripping outer whitespace, preserving internal line endings.

Add one JSON object on one line of
`src/axiom_encode/harness/data/reviewed_readings.jsonl`. Supply literal
`citation_path`, `source_text_sha256`, `physical_start`, `text`, `reading` and
`operand_words` such as `[["blue","gain"]]`. Each alternative needs at least two
words, all present among the underscore-separated parts of a name, in the same
upper or lower case. Only a `no_amount` entry can share a start with another kind.

A covering output must read the operand in both cases, possibly through local
rules. Two assertions for one period must differ and agree with replay. The
operand is a declared input, a derived rule or a resolved scalar import. Its
value must differ between the two cases, and giving it the value of the other
case, with everything else left alone, must change the output of each of them.
Other inputs may move too. When the output is the lower or higher of two
amounts, use a pair that moves the operand alone, or two cases in which the
operand sets the output. Parameters cannot qualify. A rule covers a numeric
phrase as it does today. For a condition, a rule covers the lettered or numbered
clause that holds the phrase; words before the first such clause belong to the
rules that cite the unit. One covering rule is enough, and `fixed_by_law` takes no second one.

* `names_a_class` drops numeric naming, boundary and formula demands inside
  the phrase. It doesn't examine whether the words are a class or whether the
  operand is that class.
* `replaced_wording` makes the same exchange. Add `replaced_by` with
  `citation_path`, verbatim `excerpt`, inclusive ISO dates `from` and `to`
  (null for no end). Covering versions and asserted periods must fit, and every
  rule that covers the phrase needs a formula proof quoting the replacement. It
  doesn't examine whether the replacement applies to the taxpayer, any
  transition rule, or whether the module uses the numbers of the replacing
  words, which this check never asks for.
* `hypothetical` drops the condition pair only where no other cue remains. The
  cues are those of today's check: a limit such as "but not for" or "provided
  that" isn't one. It doesn't examine whether the operand is the amount that
  the hypothetical describes.
* `joint_condition` replaces the single-input pair with a group test. Add
  `pair` with `facts` identical to `operand_words`, `consequences` in the same
  word-list format, and `effect`: `raises` or `lowers`, the way the facts move
  the output. All matching facts must be zero or false on one side, and one
  that the output reads must be positive or true on the other. Only
  consequences may also change. Putting the facts back, with the consequences
  left alone, must move the output against `effect`. The operand and the facts
  here are declared inputs, given in both cases: a derived rule doesn't count.
  It doesn't examine whether the changed inputs agree with each other, or what
  the output should be without the facts: a module that only adds the fact, and
  never tests it, passes.
* `fixed_by_law` replaces the condition pair where a law fixes the condition for every
  year that a module covers, so that no such pair can exist. It settles one form of
  clause: "If the base amount is zero, the award is $500." The condition may also read
  "In the case of any taxable year in which the base amount is zero,", below a heading
  such as "Years when base amount is zero", and the result may be a provision that
  "shall be applied by substituting" a printed amount for the same words. So the only
  condition is that one amount is zero, and the only result is a printed dollar amount
  above zero. Up to three plain words name the amount in the condition. One word names
  the result: allowance, amount, award, benefit, credit, deduction, exemption, grant,
  payment, rebate, refund or supplement. An owner ("a nonresident's base amount"),
  another case ("any foreign trust in which") or a limit ("the minimum is $500") makes
  another clause, which no entry can settle. The phrase is the whole clause, with its
  label, its heading and its full stop. A clause with another condition or another
  result, or with a colon or a dash anywhere above it, keeps the demand for a pair, and
  an entry for a part of a clause changes nothing. A colon or a dash right before "(I)"
  is no obstacle to a clause whose label is a number or a small letter, as in the US
  Code. The check can't see a limit in another sentence, a heading, a lead-in without
  such a mark or one above "(I)", such as "This subsection applies only to a foreign
  trust." or "The preceding sentence applies only to a trust." The reviewer must read
  the whole source for one, and see that the words for the amount hide no condition, as
  "income during marriage" does. Without an entry such a clause keeps the pair and its
  demand for a result of zero, which the words "is zero" ask for. Add `fixed_by` with
  `citation_path`, `excerpt`, `from` and `to` as above, and `result`: the amount as the
  phrase prints it, such as `$4,150`. The fixing law can't have the path of the source,
  or one above or below it. One group of `operand_words` holds every word for the amount
  that is zero, with the word written twice if there is only one: `[["levy","levy"]]`.
  Other groups can name an amount that the clause sets aside.

  In place of the pair, the module has one parameter and one rule for the clause, and no
  others. A rule is one for the clause if the check reads its citation as the clause or
  a part of it, or if it quotes any words of the phrase, under the path of the source,
  of a part of it or of a text that holds it. A parameter counts if it quotes such
  words.
  * Each of the two has one version. It starts and ends inside the dates, and needs an
    end only if `to` has a date.
  * The formula proof of each quotes the place that prints the amount, and the excerpt
    of the fixing law with no other words.
  * The parameter holds the printed amount, as the check for numbers reads it. The rule
    is a derived rule with the `dtype` `Money`, and its formula is the parameter's name
    alone.
  * At least one case asserts the rule. Every assertion on either of the two is the
    printed amount, names no other module, and falls on a day when both are in force and
    the law fixes the fact. No case sets either of them as an input.

  Rules of other clauses read this rule. The check doesn't examine what they do with it:
  whether the rule that pays reads it, under which condition, or what it adds. Nor does
  it examine whether the law fixes the fact for everyone and every year between the
  dates, whether the printed amount is still the law, or whom, for which period, in
  which unit and in which years the rule gives it. A rule that quotes no words of the
  phrase and cites the clause in a way that the check can't read, such as with a section
  sign, doesn't count, and neither does a parameter that only cites the clause.

  Some right modules keep the demand for a pair. They have one of these:
  * a second rule of the clause, a yes-or-no rule included, or a rule for another
    amount, such as one of its items or another sentence of a unit without numbered
    clauses;
  * a rule for an item after the phrase that the check reads as part of the same clause,
    such as the inflation rule of 26 USC 642(b)(2)(C)(iii)(II) for (iii)(I): it can be a
    deferred output;
  * a second version, or one from before the dates;
  * a rule with a `source_relation` anywhere in the module, since a relation of the type
    `sets` gives its target another formula than its own;
  * a rule of the clause that does more than give the amount: it adds, takes a limit or
    a share, or tests a condition;
  * a heading with the condition word that ends with a period, or that stands on a line
    of its own above a numbered item. The check reads it as a clause of its own.

The operand must do its work in the clause that names it. In the other four readings, a
rule that cites another clause, and nothing in this one, keeps its value while the
operand or the facts are put back. A total cites both clauses. A rule that it reads and
that cites neither keeps its value too. So a total can't pass because the rule for a
different item reads the operand. A helper of this clause that cites only another
clause, or that cites neither and is read by the total itself, is held as well: quote
words of this clause in its proof.

The check trusts a name. A rule named for a class that holds another amount
passes, and so does an output that uses the operand in a wrong way, such as a
total that computes another item inside its own formula and reads the operand
only there, or an output between a floor and a cap that both use the operand and
never bind. A rule for another item that also cites this clause passes too. State
these under `reviewer_must_verify`.

The encoder's own count of named numbers doesn't see the cases. It leaves the numbers
of both numeric readings to the complete-source check.
For a New Zealand row with publisher labels, that count doesn't read this list.

Record a one-line `reason`, nonempty sentence lists `not_examined` and
`reviewer_must_verify`, `author`, a different person or model as `reviewer`,
ISO `reviewed_at` (the UTC day, not a later one) and an existing repository file as `review_evidence`. An
installed package doesn't hold that file, so only a checkout looks for it.
Use `pending-owner-review` with a null date only locally or in draft.
Check the exact source and proof, add positive and negative tests and run
`uv run pytest tests/test_reviewed_readings.py` before accepting a review.
One line that can't be read makes the whole list unreadable, and then no entry counts.
A stale binding, unreadable registry or uncertain position retains the demand.
When a module doesn't meet an entry, today's demands stay, and one of today's
findings says what would meet it. A module that meets today's demands passes.

## Reviewed date readings

`src/axiom_encode/harness/data/reviewed_date_readings.jsonl` is a separate file
with two uses. First, a reviewed replacement may keep the start of the replaced module
only while the source states no date
([start basis](validator-checks.md)). A text can print a date that starts
nothing, such as the year in the name of an Act, or words such as `effective for
the month` that start no rule. A record says so for one rule
and one exact text, and then the printed dates are no barrier. It gives no start
and no basis, and it has no effect on a new module. Second, a record can state
that the rule was in force on a date (`in_force`). The start `2008-10-01` needs
this statement, also when the text prints no date. The code checks only that the
statement is there: the reviewer must read the source for it.

Run `uv run python scripts/reviewed_date_reading_digest.py SOURCE.txt`. It prints
the digest and each printed date with its offset, as the check finds them. Add
one JSON object on one line:

| Field | Meaning |
|---|---|
| `citation_path` | The requested corpus citation path of the unit. For a paragraph that is cut from a stored section, this is the path of the paragraph, not of the section. |
| `source_text_sha256` | The digest of the unit text without outer whitespace. |
| `rule` | The name of the one rule that the reading is about. |
| `dates` | Every printed date in source order: `physical_start`, `text` (verbatim) and `reason`, one line that says why this date is no start of the rule. |
| `in_force` | Optional: `start` (an ISO date) and `statement`, one line that says why the rule was in force on that date and where you read it. A replacement keeps `2008-10-01` only with it. `dates` may then be empty, when the text prints no date. |
| `author`, `reviewer`, `reviewed_at`, `review_evidence` | As above, but `reviewer` is the GitHub login (`@name`) of a code owner of the file: a person answers for the reading. The author is another person or a model; `name` and `@Name` are one person. |

The dates of a record must be exactly the places that the script prints. A date
that the record misses, a second occurrence of the same date included, leaves
the barrier in place. So does a date in the heading, the corpus metadata, an
amendment document or a start-date proof text: no record covers those. A
manual unit, a module on the list of known unsupported starts, and the default
dates `1974-01-01`, `1990-01-01` and `2024-01-01` carry nothing, with or without a record.
Neither does a capture date of the release, nor a rule of which the new module
drops another start or changes an end date.

A record lifts nothing when one of its dates agrees with a start of the same
rule, in the old or the new module. Only the parts that the text prints count:
for a start on `2008-10-01`, `October 1 of each year`, `October 2008`, `in 2008`,
`2008-10` and `fiscal year 2009` all agree. A bare year in the name of an Act
(`Act of 2008`, `the 2008 Act`) does not count. A day of each year
(`each October 1`, `October 1 of every year`) is permitted in one case: the
record also states with `in_force` that the rule was in force on that start. A
day without these words (`takes effect on October 1`) stays refused. The code does not read a date in
words, such as `the first day of the month after enactment`, as a calendar date.

**Read the whole text yourself.** The script does not see every date. It finds
nothing in a year in words (`nineteen hundred ninety-six`), in a month alone
(`each October`), in `(10/08)` inside a sentence, in `'08` alone, or in `the
effective date` when nothing says that it is the date of this law. Forms such as
`P.L.260-2013` and `year-2008` are also missing. Words that date a start and hold
a year (`takes effect under the Act of 2008 on the first day of the next month`)
appear as the year only. For a range the code compares the printed ends, not the
years between them (`fiscal years 2007 through 2010`, a start in 2008). A dated
proof text of another kind than `effective_period` is not read. If such a form can
be a start of the rule, do not approve the record.

A pending review lifts nothing, also in a local run. A malformed line switches
off the whole file. Run `uv run pytest tests/test_reviewed_date_readings.py`
before you accept a review. The check does not examine the reasons: the reviewer
must read the source and confirm each of them.

## What the module's reviewer reads

The generalist reviewer of a module reads the entries for the module's unit: in
`encode`, in the second review before an apply, in `promote-reviewed-candidate
--require-review` and in `review-record create`. An entry applies as in the
complete-source check: its path is the unit's, its digest is that of the stored text,
its words stand in that text exactly at `physical_start`, and the whole list is valid.
In `encode` that is the path that the check takes, also when only the source
attestation or the module names it.

The review context of the prompt then ends with a quoted block. It has one line of JSON
for each entry: `physical_start`, `text`, `reading` with the field of that reading,
`reason`, `reviewer_must_verify` and `not_examined`. So write each point of
`reviewer_must_verify` for a reader who has the source text, the module and its cases.
The lines above the block say that the check can take a reading as given where the
entry's other conditions hold, not that it did: `encode` runs the
complete-source check only with `--require-complete-source-unit`, and where the cases
lack the evidence for an entry, the check's demand stays.

With an entry, the reviewer sees the stored text with its own line endings, so that
`physical_start` counts the characters of the text shown. Each text in the prompt that
isn't one of its instructions stands in a quoted block that carries its digest, in a
review of one call too: the source text, the module, its companion test, the surrounding
law text, the oracle results, a validator's message, the name of a check that the encoder
doesn't know, and a module that is replaced, with its path.

A review in several calls shows the block in each call. The entries, the source text,
the module and its companion test are shown whole. The other texts keep the limits that
they have without an entry: the first ten warnings with up to 6,000 characters each and
the first three issues of an oracle. A source text is cut into calls by the same rule as
without an entry. Only where that gives no review is it also cut at line ends that are
no line feed. The review is incomplete (`review_incomplete`), never passed, and no call
is made, if a prompt with entries is above 120,000 bytes or if the source excerpt is
another text than the one that the entries are bound to. Line endings and blanks around
the text make no other text. A unit without an entry has no such block in its prompt.
The answers come back as issues of the review; no code reads them for a point. The four
reviewers of `validate` get no source excerpt of their own and no entries.

## Numbers that only name something

A `no_amount` entry quotes the exact clause, including any square brackets.
Replace `operand_words` with a nonempty list called `numbers`. For example,
in the clause “(i) Ineligible aliens and students as specified in §§ 273.4 and
273.5, respectively;” of 7 CFR 273.1(b), the last section number has this entry
in the list.

```json
{"at": 64, "print": "273.5", "kind": "section_number", "names": "7 CFR 273.5, students"}
```

Count characters from zero in the clause. List whole numbers in order, without
overlap. Two such clauses in one edition of a path cannot overlap either.
Use `section_number`, `form_number`, `label`, `page_number`, `telephone_number`,
`year_in_name` (only in a law or form name), or `public_law`. Give each a
one-line description. A section number can include a whole state rule number
such as `340:50-5-10.1`. Look it up, give its title and add a third review
question to `reviewer_must_verify`: “Each whole rule number was looked up and is
a rule of the State's code, and its last group is no age, amount or end of a
range.” Keep a year in which a rule begins, changes or ends out of the list.

Both numeric checks record the listed places under `reviewed-number/no-amount`.
Nothing else changes: formula clauses keep their operands and operations, and
threshold cases, grounding, tables, rates, years and the recall text stay as before.
Currency before or after a number, a percent sign or known unit or multiplier
after it, or part of a number left outside the list cancels the entire entry. These
checks read beyond the clause. List every part of a chain like “Steps 1–10” and of
a number that is printed with blanks round its point, like “1 1 . 1”.
The reader looks for every other spelling of an amount.

Only an independent reader can reject 18 in “aged 18 to 21 years”, “933 Tage”,
an age range in “340:50-16-18” or a date listed as three numbers in “8-22-1996”,
so the exact text and place and the fixture test bind that judgment to one edition.
Add the page, entries and remaining demands to `tests/fixtures/reviewed_numbers/texts.jsonl`.
For a page that the fixture can't hold, add only the entry's own words and the stored
row with which you compared the fingerprint, the place and each print. The evidence
page gives that comparison, and the tests then check the entry on its own words alone.
Record a listed place absent from both counts in `not_counted` only if it stands
beside another listed number. Include the reason under its evidence table and
replace each open finding during review.

## Conditions that a list or other modules decide

The words of a condition can hold no fact that a pair of cases could switch: the line ends
in "if" and a list of items follows, or yes or no outputs of other modules decide it, which
no case can set. A `decided_elsewhere` entry then names what decides the condition. In place
of `operand_words`, `decided_by` holds two things:

```json
{"any": ["the person files alone", "a child lives with the person"], "lowers": "us:statutes/7/9999/a#married"}
{"all": ["us:statutes/7/9998#is_married", "not us:statutes/7/9998#has_number"], "raises": "us:statutes/7/9999/a#barred"}
```

* `any` or `all` with a list of two to twelve members: one is enough, or it takes them all.
  Either all members are items or all are outputs.
* `raises` or `lowers` with the address of one result of this module, the way that it moves
  when the condition is met and nothing else changes. `holds` is above `not_holds`.

**Items** are the words of the list, exact but on one line. Each stands once in the text, below
the line, in the order of the page. The page marks them with (a), (b), (c), with (1), (2), (3)
or with (i), (ii), (iii), in small or capital letters and from the first mark on. The first mark
stands directly behind the line.

An item is taken whole, with each sentence and each list in it. It begins right behind its mark.
Between its last word and the next mark stand only punctuation or a new line and at most one
`or` or `and`, in small or capital letters, which is the entry's join. That word belongs to no
item. Behind the last item the text ends, or a new line begins with a mark. That mark is neither
a later one of this list nor the first one of another. To see the words that no item holds, run
the script with each item:

```
uv run python scripts/reviewed_reading_digest.py SOURCE.txt "…is married if—" --item "first item" --item "second item"
```

It prints the words before each item and the first 400 characters behind the last one, and says
how many more it leaves out.

**Outputs** are addresses, with `not` before each one that the page turns round. An address has
one spelling, `us:statutes/…#name` or `us-ne:regulations/…#name` (or `policies`), without a
file ending and without an empty part or one that begins or ends with a dot, and names another
module.

`text` is the span of the stored text that the check cut out for this condition, unshortened
and with its line breaks and blanks, and `physical_start` is its place. It can leave out the
label, or end with "or" and the blank after it. The finding prints it on one line, without
a blank at its end, and shortens a long one, so take it from the stored text. An entry for
a part of a condition, or for more than one, changes nothing.

`reviewer_must_verify` holds these questions word for word. For items:

* "Is each item of the page's list named once, and nothing that is no item?"
* "The words between the items and behind the last one: is there an item among them, and which
  rule holds the rest?"
* "Does each item's rule say yes exactly when the item, as printed, is met?"

For outputs, the first of these once for each address:

* "Is us:statutes/7/9998#is_married the right output for this condition?"
* "Does "not" stand before each output that the page turns round?"

For both, with the entry's own join, way and result:

* "Does the page join them by "or"? Name one case for each of them alone."
* "Do these words hold another condition? Which rule holds it, and which two cases show it?"
* "If the condition is met and nothing else changes, does that lower
  us:statutes/7/9999/a#married?"
* "Do the rules that read us:statutes/7/9999/a#married use it the right way round?"
* "Which other results have to follow this list, and does each read
  us:statutes/7/9999/a#married?"

The pair of cases that the check asks for at this place then comes from these rules:

* **One rule for each member.** An item's rule quotes the item's words at their place on this
  page, and no other item's. Its formula is free. An output's rule hands it on: its formula is
  the import's name alone, or that name after one `not`. No second rule hands it on, not even
  in one of several versions.
* **One rule joins them.** Its formula has only the names of those rules, `and`, `or`, `not`
  and brackets, and its truth table is the entry's `any` or `all`. It quotes the whole
  condition, in a passage that stands only once in the text. No other rule quotes it, in
  `excerpt` or in `quote`, also not inside a longer quote of the text above the unit. The
  rules that hand on an output and parameters don't count.
* **The result reads the joining rule,** itself or through rules between. Going up from the
  joining rule through all rules that read it, no last rule is reached without passing the
  result. The joining rule itself can be the result only if no rule reads it. The rules on
  this way are derived and have one version.
* **What the rules on this way read beside it** is a result that the cases assert, a parameter
  whose formula reads no other name, or a fact that the module declares under `inputs`. They
  don't read an output of another module by themselves. A rule of this module that reads it,
  alone or with more, is enough if both cases state that rule's result.
* **What else the page asks** stands in another rule, which quotes other words or only a part
  of these.

The members' rules and the joining rule are derived Judgments with the same entity, the same
period and one version. They have no field for a relation, an index, a default, a unit or
rounding. The joining formula and those that hand an output on stand on one line, in lower case
and with single blanks, without a comment, a quotation mark, `true` or `false`. Every rule but
a list (`data_relation`) has `versions`. If the module has a `source_relation` of the type
`sets`, whatever it sets, the entry changes nothing. The name of one of these rules, or of a rule
on the way, stands in no other field of any rule than its formula, `name`, `kind`, `entity`,
`dtype`, `period`, `description`, `label`, `metadata`, `proof`, `source`, `source_url` and
`sources`, also not as the name of another module's rule.

For each member, two cases of the same period assert the members' rules, the joining rule, the
result and the results read beside. Among the members' rules only this one differs, and with it
the joining rule. Everything read beside is the same: a rule by its stated result, a fact by
every address that gives a value for its name and by that value. One that a case leaves out is
not the same as one that it gives. The result moves the way that the entry says. No two such
cases move it the other way, and no two cases that agree in all of this state different
results. Everything else in the two cases may differ. A case counts if

* it has a period, inputs and outputs, and beside them at most a name. The order of the keys in
  a period doesn't matter;
* the test runner takes its period, and the period doesn't end before it starts. The version
  is the one in force on the first day;
* it asserts only rules of this module by their complete addresses, all of one entity;
* no input, also in the rows of a list, is named like a rule of this module or like an
  imported output. Only the rows of a list that the module declares stand under its name,
  as `#relation.<name>`;
* no fact that is read beside the way stands in the rows of a list.

If one of these is missing, the check asks for its pair as before, and the finding names the
first thing that isn't met. That also holds if the text is a list of definitions without marks
in brackets.

Everything else is asked as before, the readings of numbers and the formula clauses too. No
name counts for anything. What a member's rule asks, whether an address is the right one, and
whether an asserted value is what the other module gives is for the reviewer to say. State what
stays open under `not_examined`.

## Slashes that join words

A `joined_words` entry supplies `pairs` instead of `operand_words` and needs no
case pair. Copy the entire formula clause, including punctuation and literal
square brackets. List each occurrence in order and in its printed case, omitting
a line break after the slash. Only `heating/cooling`, `elderly/disabled` and
`emergency/proposed` qualify. Leave out `and/or`.
An item below a heading that ends in “computed as follows:” gets no entry.

The parser rejects percentages and digits except for parenthesized labels,
§ 387.12, Title 18, the listed October dates, FFY 2026 and one stated amount
such as “is [$1,062] $1,100;”.

One clause with a table qualifies too, New York's notice of its SNAP utility allowances
(`_ALLOWANCE_NOTICE` in `reviewed_readings.py`). Its title, its column headings, its three
row labels, its note and its last sentence have to stand there word for word. Only the
date, which has to exist, and the amounts can differ: six in each row, in whole dollars
and above zero. The slashes stand in the column headings, which are one line:
`Nassau/ Suffolk` and `Nassau/Suffolk`. List both as `Nassau/Suffolk`. Nowhere else does
this pair or a blank after a slash qualify. Another page needs a form and a reading of
its own.

Only the listed slashes disappear from the
computation check, and only if no computation remains in that clause.
Amounts still need names, conditions keep their tests and proven readings
still apply at the same place.

The parser reads no sentences, so each entry depends on an independent reader
checking the whole clause and its neighbors for arithmetic in words, sharing,
per-member amounts and continuations across punctuation. Add these two questions to
`reviewer_must_verify`: “The slash joins two names or kinds and means ‘and’ or ‘or’” and
“No amount of the clause is divided, added, taken away or given per person”. The first
fails for “income/number of members”, which is a division and never gets an entry. For
the notice, compare every column of the finished file with the page.

## A row of SNAP amounts with a month and "or more"

An `amount_row` entry covers one stored text, whole, and supplies `signs` instead of
`operand_words`: the month and the last group size as printed, `["10/26", "6+ AG"]`. It
needs no case pair. The formula check would read the slash as a division and the plus
sign as a sum.

The text has one form, with an empty line between its lines and nothing else in it:

* `1 2 3 4 5 6 7`, the numbers of the columns;
* the month and its year, such as `10/26`;
* the group sizes, such as `1-3 AG = $217` and `4 AG = $229`. They start at 1 and leave
  none out. The last has the plus sign, such as `6+ AG = $308`;
* `HCS`, `NHCS` and `OUS`, each with one amount;
* two amounts without a name.

Every amount is above zero and in whole dollars, and only the last may have cents.

The parser refuses any other line, name, sign or order. The entry takes the slash and
the plus sign out of the computation check, and the month and its year out of the two
counts of printed numbers. Every other number still needs its name, also the 6, its
amount and the number of the last column. A month in a sentence gets no entry of this
kind.

The reader compares each amount with its size and its column on the page.
`reviewer_must_verify` asks for separate cases for the last printed size, for one more
person and for a much larger group.

## Readings that need no entry

`src/axiom_encode/harness/proven_readings.py` holds the few words that have one
meaning wherever the named law uses them. They are read without an entry, and an
entry with operand words for the same place takes precedence.

* `names_a_class`: "28-percent rate gain" in a unit of title 26 of the U.S. Code.
  26 U.S.C. 1(h)(4) defines it as a class of gain. The operand's name holds `28` or
  `twenty_eight`, `percent`, and `gain` or `gains`. The definition itself isn't read:
  there the class is the result, and its helpers can have a name like it, so the demand
  stays. It stays in 911(f)(2)(A)(iii) too, where this gain is a result "determined
  after increasing" another amount.
* `names_a_class`: "taxed at a rate below 25 percent" (or another number) in "the
  amount of taxable income taxed at a rate below 25 percent", in title 26. It is the
  income in some brackets. The operand's name holds the number and `percent`, with
  `below`, or with `start` and `bracket` or `brackets`. `bracket` alone doesn't do:
  the income in the 25 percent bracket is another amount. So is the start of a higher
  bracket: a rule that computes this income from `start_of_32_percent_bracket` keeps the
  demand when its proof quotes "taxed at a rate below 25 percent". It passes when its
  quote stops before "taxed", or when it reads
  `start_of_first_bracket_at_25_percent_or_more`. "Which would be taxed at a
  rate below" isn't read: from 2018, 26 U.S.C. 1(j)(5) puts other words in its place.
* `hypothetical`: "as if this subsection had not been enacted", or "this section",
  in title 26. The operand's name holds `amount`, `without` and `subsection` or
  `section`, such as `tax_on_that_amount_without_subsection_h`. The limit in 1(h)(1)
  is compared with the ordinary tax on all income, which is a tax without the
  subsection too, so `ordinary_tax_without_subsection_h` doesn't do.
  "As if this paragraph had not been enacted", in 55(b)(3), isn't read.

Here one covering rule isn't enough for `names_a_class`. Each rule whose formula
proof quotes the words, other than a yes-or-no rule, must show the pair. So a rule for
the tax in 1(h)(1)(A) quotes only the words up to "enacted", and not the brackets.
For `hypothetical` one quoting rule is enough: the amount that is taxed is named in
the same sentence, and it can't move with the tax.

The module's results must use what these rules show. A result is an amount that no other
amount reads, whatever it cites. A name in a string or a comment isn't a read. Each
amount that cites the whole unit, or whose proof quotes all of it, is a result too,
whether or not another amount reads it. For the two readings of 1(h)(1) that is so only
when no other such amount reads it: a right rule for the tax or for the taxed amount can
cite all of 1(h)(1), and it doesn't move with the other one. Each result must read a
rule that shows the pair, directly or through other rules. Giving the result the other
case's operand must change it too, here with nothing held. So a right rule that no
result uses proves nothing. A module with another result, which has nothing to do with
these words, keeps the demand as well.

Some wrong modules still pass. An amount that cites only an item and leaves the gain out
isn't asked when another amount reads it, and a total that adds the gain back moves with
the gain. So `total = adjusted_net_capital_gain + special_gains` hides an
`adjusted_net_capital_gain` that cites only 1(h)(3)(B) and doesn't subtract the gain. In
1(h)(1) such a total can also hide a wrong limit that cites the whole unit, when the
total cites it too.

The direction isn't examined: a result that adds the 28-percent rate gain, where
1(h)(3) subtracts it, shows the pair. The words "reduced by" can't settle it, because
more of this gain lowers the amount in 1(h)(3) and raises the tax in 1(h) as a whole.

A module that names the number passes as before.
