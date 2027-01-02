# Reviewed readings

A review changes one demand at one occurrence. To propose one, run
`uv run python scripts/reviewed_reading_digest.py SOURCE.txt "exact phrase"`.
Choose the intended zero-based character offset among all matches. The digest
covers UTF-8 after stripping outer whitespace, preserving internal line endings.
The entry must match the stored words at that offset. A branch normally has
to match the source exactly. When the path starts with `nz/` and the same row
has at least one publisher mark, the check also accepts spaces where the
outline reader blanks a proven label in this source. All other characters
must match at their original positions. A second occurrence of the same words
keeps its own demand. The covering rule and its cases must still support the
entry.

This is the same condition (`marked_nz_row`) as for the other
[New Zealand readings](validator-checks.md#publisher-marks-in-new-zealand-formula-and-condition-clauses).
An empty list supplies no mark. Cited section titles and the name “family
scheme” also require the path to start with `nz/statute/act/public/2007/0097/`.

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
  the phrase. A number word such as "one" in "one of the following ways" counts
  as a number here if it stands whole inside the phrase: in "twenty-one of the
  ways", a phrase that begins at "one" settles nothing. It doesn't examine
  whether the words are a class or whether the operand is that class.
* `replaced_wording` makes the same exchange, but leaves "one", "two" and "three"
  in the formula demand. Add `replaced_by` with `citation_path`, verbatim `excerpt`, inclusive ISO dates `from` and `to`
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

The encoder's own count of named numbers doesn't see the cases. It leaves
numbers covered by `names_a_class` or `replaced_wording` to the complete-source
check, except when the path starts with `nz/` and the publisher supplied a
checked list of marks, even an empty one. There it counts them.

Record a one-line `reason`, nonempty sentence lists `not_examined` and
`reviewer_must_verify`, `author`, a different person or model as `reviewer`,
ISO `reviewed_at` (the UTC day, not a later one) and an existing repository file as `review_evidence`. An
installed package doesn't hold that file, so only a checkout looks for it.
Use `pending-owner-review` with a null date only locally or in draft.
Check the exact source and proof, add positive and negative tests and run
`uv run pytest tests/test_reviewed_readings.py` before accepting a review.
One line that can't be read makes the whole list unreadable, and then no entry counts.
A stale binding, unreadable registry or uncertain position retains the demand.
When a module doesn't meet an entry, today's demands stay. A module that meets today's
demands passes.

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
When the path starts with `nz/` and the same row has at least one publisher
mark, the encoder's count also applies the entry to the numbers left after
reading the marks. The listed span must cover the whole occurrence. Reviewing
the 4 of “part 4” leaves the 4 of “4 income years” in place. The publisher
need not have marked the reviewed number itself. An empty list supplies no
mark. The text-only count already uses reviewed numbers.
The entry affects only number naming. Formula clauses keep their operands and
operations. Threshold cases, grounding, tables, rates and years are checked
independently.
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

## Conditions that other modules decide

A case can't set another module's output, so the check can't see that a pair of cases
switches one. A `decided_elsewhere` entry names the yes or no outputs that decide a
condition, and no amount, count or date. In place of `operand_words`, `decided_by` lists
the exact addresses of two to twelve outputs:

```json
["us:statutes/7/9998#has_number", "us:statutes/7/9998#is_married"]
```

`text` is the span of the stored text that the check cut out for this condition, unshortened
and with its line breaks and blanks, and `physical_start` is its place. It can leave out the
label, or end with "or" and the blank after it. The finding prints it on one line, without
a blank at its end, and shortens a long one, so take it from the stored text. An entry for
a part of a condition, or for more than one, changes nothing. An address has one spelling,
`us:statutes/…#name` or `us-ne:regulations/…#name` (or `policies`), without a file ending
and without an empty part or one that begins or ends with a dot, and names another module.

`reviewer_must_verify` holds these questions word for word, the first for each address:

* "Is us:statutes/7/9998#has_number the right output for this condition?"
* "How are the addresses joined by the page's words (and, or, not): does each one alone
  decide where the text says so? Name one case for each address alone."
* "Does anything else in these words decide the condition: an amount, a count, a day or
  another fact?" If so, write no such entry.
* "Does the unit's own result depend on the result in which the pairs are shown?"

The pair of cases that the check asks for at this place then comes from these rules:

* **Exactly one rule for each address hands it on.** Its whole formula is the import, or the
  import after one `not`.
* **One rule holds the condition.** Its formula has only the names of those rules, `and`,
  `or`, `not` and brackets, and each of them can turn its answer. It quotes the whole
  condition, in a passage that stands only once in the text. No other rule quotes it, in
  `excerpt` or in `quote`, also not inside a longer quote of the text above the unit. The
  rules of the first kind and parameters don't count.
* **What else the page asks** stands in another rule. It reads this one and quotes other
  words, or only a part of these.

All rules of the first two kinds are derived Judgments with the same entity, the same
period and one version. They have no field for a relation, an index, a default, a unit or
rounding. Their formulas stand on one line, in lower case and with single blanks, without a
comment, a quotation mark, `true` or `false`. If the module has a `source_relation` of the
type `sets`, whatever it sets, the entry changes nothing. A relation of another type
doesn't hold the name of one of these rules, also not as the name of another module's rule.

For each address, two cases assert the condition's rule and every rule that it reads, each
as `holds` or `not_holds`. Among these values they differ only in the rule for this address
and in the condition's rule, and they agree with the formula. Facts, lists of rows and the
period may differ, because the formula reads none of them. A case counts if

* it has a period, inputs and outputs, and beside them at most a name;
* the test runner takes its period, and the period doesn't end before it starts. The version
  is the one in force on the first day;
* it asserts only rules of this module by their complete addresses, all of one entity;
* no input, also in the rows of a list, is named like a rule of this module or like an
  imported output. Only the rows of a list that the module declares stand under its name,
  as `#relation.<name>`.

If one of these is missing, the check asks for its pair as before, and the finding says what
would meet the entry. That also holds if the text is a list of definitions without marks in
brackets, or if the word "means" or "mean" stands in the condition or before it, in its
sentence or in its item. The item is the innermost one with a mark in brackets, or the whole
text if there is none. A sentence ends at a period, a question mark or an exclamation mark
that comes after a small letter, a digit, a closing bracket or a quotation mark, and before
a blank and a capital letter, an opening bracket or a quotation mark. Closing brackets and
quotation marks can stand between the mark and the blank.

Everything else is asked as before, the readings of numbers and the formula clauses too. No
name counts for anything. Whether an address is the right one, how the addresses are
joined, and whether an asserted value is what the other module gives is for the reviewer to
say. State what stays open under `not_examined`.

## A place that has its answer elsewhere

At four kinds of places the check asks a file for something that it can't have:

* a condition that an output of another module decides. No case of this file can switch it;
* a printed number that another module applies. "Expenses in excess of 40 percent of the income
  after all other deductions" sounds like a limit, so the check wants a case at exactly 40
  percent;
* a line that ends in "if:" or "unless:". It holds no fact itself. The items below it do;
* a sentence that tells an agency how to work out an amount once a year. The agency prints the
  finished amount, and the file reads the printed one.

An `answered_elsewhere` entry takes away one such demand at one exact place and nothing else. Only
the entry for a printed amount takes away several demands, all on its own sentence.
An entry for a condition, a list or a printed amount counts only if every import of the file names
its result, as in `us:regulations/7-cfr/273/5/b#snap_student_exempt`, and none names a whole file.
`text` is the whole condition as the check cut it out, or the printed number as the check reads
it, such as `40 percent`. An entry on a part of these words, or on more, changes nothing. An
entry on a whole percentage changes nothing either if the page breaks it over two lines. In
place of `operand_words`, `answered_by` holds the demand and where the answer stands.

An entry can also leave out the words. In place of `text` it then holds `physical_end`, the
offset behind the last character, and `text_sha256`, the SHA-256 of exactly these characters in
UTF-8. The end lies within the text. The check and the module's reviewer take the words from
the stored text.

An entry belongs to one exact text, by its `source_text_sha256`. After a change to the text,
apart from spaces and line ends around it, the entry isn't used, and no notice says so. The log
has a notice only if the text is the right one, but its words at this place don't fit
`text_sha256` or end before `physical_end`.

If an entry of this kind makes the list unreadable, the log names its place and the field.

**Another module answers.** `demand` is `pair` for a condition and `case_at_number` for a
number. `citation_path` is the text that the other module encodes.

```json
{
  "citation_path": "us/statute/7/9998/b",
  "output": "state_has_opted",
  "demand": "pair"
}
```

* For a condition, the file imports the output for a rule that reads it, and that rule's proof
  holds the import with the same target, the same output and its hash. Every other proof in the
  file that names this target or this output says exactly the same. Nothing else in the file has
  this name, and the file imports no whole module. The formula reads the output by its name
  alone: a comment, a quoted text, a call or a field of another row such as
  `members.state_has_opted` doesn't count. If two or more outputs decide, use
  `decided_elsewhere`.
* For a number, a rule's description names the output, such as
  `us:statutes/7/9998/b#excess_housing_expense`, between blanks.

**The items below the line answer.** `items` names the file's own rule for each item, by the
mark that the page prints. `result` is the file's result for the list, and `effect` is what the
list does to it when it is met.

```json
{
  "demand": "opening",
  "items": {
    "(A)": "us:statutes/7/9999/a#applicant_has_left",
    "(B)": "us:statutes/7/9999/a#applicant_is_exempt"
  },
  "join": "or",
  "result": "us:statutes/7/9999/a#grant_is_paid",
  "effect": "lowers"
}
```

* The words of the condition are only "if", "unless" or "when" with a colon or a dash. "Shall
  not apply" right before them counts as the result.
* Before the colon or dash can also stand "the" or "such", one plain word and "is" or "are", if
  the clause speaks of the same one: "Paragraph (2) shall not apply to an individual if the
  individual is—". The word then stands once before the condition, in one of two places. It is
  the clause's subject, with a verb such as "shall", "may" or "is" right behind it, or it stands
  alone between "shall not apply to" and the condition. An article can stand before it. The
  clause has no other colon, dash or semicolon, and before the condition no word such as
  "before", "during", "only", "until", "where" or "who": "only if the individual is:" keeps its
  demand. Any other word in the condition, such as "not"
  or "studies and", keeps the demand.
* Each name stands for one rule, fact or import of the file, and the formula language has no
  other use for it. The file has no `source_relation` of the type `sets` and imports no whole
  module. Each formula stands in a version, with its days under `effective_from` and
  `effective_to`.
* One rule joins the items' rules by "and" or "or" and holds no more, no remark either, such as
  `applicant_has_left or applicant_is_exempt`. It can have brackets. The result is another rule
  and reads this one.
* The result, and each rule between it and the list, is made of names in small letters, `and`,
  `or`, `not` and brackets. The items' names stand in small letters too. These rules and the
  items' rules are derived Judgments with one version and no field that changes what the
  formula gives, such as `rounding`. Each formula can stand on several lines.
* Beside the list stand only rules that hold or don't hold, and yes-or-no facts: derived
  Judgments of this file, and facts that `inputs` declares as `Boolean` or `Judgment`. None of
  these rules reads the rule of an item again. Whether one of them reads the same facts as an
  item is for the reviewer. Such a rule may read numbers, text, lists or imports itself, since
  the cases state its answer.
* Cases show the result with none of the items met, with each one alone, and with all. For
  `and`: with all, with each one alone missing, and with none. They have one period, on or after
  the last start date of any version in the file, and what stands beside the list is the same in
  all of them.
* Every case of the file that gives the result also gives the rules of all items and all that
  stands beside the list: a rule as `holds` or `not_holds`, a fact as `true` or `false`. It
  gives no result of another entity. It is a plain case or has one row in one table. Its
  `oracle_inputs` are left out, since the file doesn't read them. If a case is different, the
  entry doesn't count. Only a case before the start of these rules can stay as it is.
* No two of these cases agree on whether the list is met and in all that stands beside it, but
  not in the result. Their periods can be different. The finding names two that do.
* No rule of the file has an earlier version that is still in force when its last one ends.

**Another page prints the amount.** "The book grant shall be 130 percent of the yearly book price,
rounded to the nearest dollar." The agency does this once a year and prints a table by household
size. The entry names the page, the outputs of its module, and the first and last day for which the
page prints the amounts:

```json
{
  "demand": "printed",
  "citation_path": "us/guidance/library/grants-2027/page-1",
  "outputs": {
    "book_grant": {
      "words": "Household Size Town 1 $1,040 2 $1,300 Each additional member $260",
      "by": "household_size",
      "amounts": {"1": "$1,040", "2": "$1,300"},
      "more": "$260"
    }
  },
  "from": "2026-10-01",
  "to": "2027-09-30"
}
```

Each output has its own amounts and its own `words` from the page, in which each of its amounts
stands as it is printed. `by` names the fact for the size, and `amounts` holds the amount for each
printed size. `more` is the printed amount for each one above the largest size, if the sentence is
about that. An output that doesn't depend on a size has no `by`, and its `amounts` are a list.

`text` is one whole sentence as the check cuts its clauses, with or without its label. An entry on
a part of it, or on two sentences, changes nothing. For this sentence alone the entry settles

* the calculation and its rounding. A limit that the check doesn't name by itself belongs to it, as
  in "rounded to the nearest dollar, but not more than $500";
* the number in "greater than eight persons," or "more than eight members,", if every output of the
  entry has amounts up to eight and `more`. Every other limit that the check finds keeps its demand
  for a case, such as "less than two persons" or "more than two members who are sixty";
* the pair for "if necessary" with nothing behind it, as in "rounded upward if necessary". Every
  other condition that the check finds, such as "if the household has moved" or "if necessary for
  its health", keeps its demand for a pair.

Each number of the sentence still needs a name. The entry counts if

* the file imports each output, with the proofs as for a condition above, and exactly one rule
  reads it. This rule is derived, without rounding or another field that changes its result. Its
  whole formula is the import, or one cell of it by the entry's fact, such as
  `book_grant[household_size]`. Its proof quotes the page with each printed amount;
* every case lies between the first and the last day and gives this rule, with the printed amount
  at a printed size. Today's date plays no part;
* each printed amount stands in at least one case, and with `more` also one for a larger household;
* a case leaves the rule out only if it's one cell of a table, for a size that the page doesn't
  print. Every case then gives the one size that it's about. A table with several rows in one case
  isn't read, and then the entry doesn't count;
* no rule or parameter that quotes words of the sentence does arithmetic or calls a function, and
  no rule that reads such a parameter. A longer quote from the text above counts too where it holds
  such words. If one does, the sentence is shown as without the entry;
* the file has no `source_relation` of the type `sets` and imports no whole module.

**The next year's amounts get an entry of their own,** with the new page, its outputs and its days.
It stands beside this one if the two have no day in common. Each case belongs to the entry of its
month, and a case in no entry's days refuses all of them. The file has to meet every entry that has
a case. Once a rule reads the page of another year, the file has to meet that year's entry too, but
for the cases: the import, the quote and the days. On the days of these entries no rule hands on an
amount that only another year's entry names. Its version ends with the year of its page, or the next
version hands on the next amount from the first day of that year. A file for both years imports both
pages, so their outputs need different names.

At a size that the entry doesn't name, and for an output without sizes, a case can also state
another amount. Nor does the check compare which of an entry's outputs a rule gives for which place.
The reviewer does both.

An entry for a condition counts only if no pair of cases of this file fits the words. If one
does, the check pairs it as always, so that the pair can't go to another condition. No entry
counts in a text that defines terms, by the same test as for `decided_elsewhere`.

**A reviewer answers the rest in writing:** whether the file uses another module's output in
each result and the right way round, whether the rule of an item asks what the item asks,
whether a met list raises or lowers the result as the page says, and whether page and file hold
the same conditions. For a printed amount: whether the page prints it for these months, households
and places, whether the file uses it for those only, and what the file gives outside them. `reviewer_must_verify` holds these questions, word for word as
`answered_elsewhere.questions(row)` gives them. Each new version of the file or of its cases
needs new answers, from a reviewer who wrote neither the file nor the entry. They stand in a
comment on the pull request that brings the file, with the SHA-256 of the file, its cases, the
entry and the other file if there is one. Without them the file isn't merged.

Where the entry took a demand away, the result holds the advisory finding
`complete-source-unit:tests/answered-elsewhere`. It names the place, where the answer stands
and the first 16 letters of the entry's SHA-256. It refuses nothing, and no change to the
module clears it.

**Whoever merges a file checks:**

1. Does the log of `validate` hold an `ADVISORY` line of this check for the file? There is one
   for each entry that the file used, with those 16 letters. Without one, go on to point 6.
2. Does a comment on the pull request answer every question of each of these entries?
3. Do its hashes fit the file and its cases at the head to be merged, the entry, and the other
   file if there is one?
4. Did the comment's author write neither the file nor the entry?
5. Does an answer call something wrong or leave it open? Then the file isn't merged.
6. Does this pull request bring or change a file that an entry names under `answered_by`? Then
   the questions are asked again for each file that relies on it.

## Slashes that join words

A `joined_words` entry supplies `pairs` instead of `operand_words` and needs no
case pair. Copy the entire formula clause, including punctuation and literal
square brackets. List each occurrence in order and in its printed case, omitting
a line break after the slash. Only `heating/cooling`, `elderly/disabled`,
`emergency/proposed`, `works/temporary` and `cable/internet` qualify. Leave out `and/or`.
An item below a heading that ends in “computed as follows:” gets no entry.

The parser rejects percentages and digits except for parenthesized labels,
§ 387.12, Title 18, the listed October dates, FFY 2026, the exact phrase
“one additional time thereafter during each 12-month period” and one stated amount such as
“is [$1,062] $1,100;”.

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

## Words that only describe a step

An `arithmetic_step` entry says that the page's condition word asks no fact, because it
belongs to an arithmetic step that answers it. It supplies `step` instead of
`operand_words`:

```json
{"form": "excess_if_any", "rule": "excess_of_income", "amounts": ["income", "costs"]}
```

`rule` is the name of the module's rule that is the step. `amounts` are the names of its
two amounts, in the order of the step. The three names differ, hold lower-case letters,
digits and underscores, and aren't words of the engine. `form` is one of two, and `text`
is the whole of its printed words:

* `excess_if_any`: "excess (if any) of". The formula is `max(0, income - costs)` or
  `max(income - costs, 0)`.
* `greater_of`: "(or, if greater, the rent)". One to eight plain words name the amount,
  each of letters, with single hyphens between them. The formula is `max(wages, rent)` or
  `max(rent, wages)`.

A list with an entry whose words hold a second condition word can't be read.

The entry answers only "if any" or "if greater". The check asks for no pair of cases for
this word if it finds all of the following, and in every other case it asks as without
the entry:

* **The words.** They stand in a marked provision of the source. The smallest one holds no
  other condition word that the check reads, but for the word of another entry of this
  kind that holds too. Before the words stand blanks or line ends, and before those a
  letter from A to Z, a digit or one of `, ; : . ) —`. Behind them stand an optional
  comma, semicolon or full stop, blanks or line ends and then such a letter, a digit, `$`,
  `(` or `“`, or the end of the source. Or a dash stands there, with a `(` behind it or
  with blanks or line ends and then such a letter, a digit or `(`.
* **The step.** The named rule is derived, has the dtype `Money`, cites the provision
  itself, and holds one of the two formulas, character by character. Its formula proof
  quotes the entry's words in a passage that stands once in the source. No other entry
  names the rule.
* **The two amounts.** The rule of an amount can only hand on a name if the file imports
  it and has no rule and no input with that name. Two amounts don't hand on the same
  result.
* **The quotes.** Every quote in a proof of the file names the path of its text. No quote
  that stands in the source holds a part of the entry's words, "excess", "if any" and "of"
  or "if greater", but for the step's own, and these hold all of them. A quote with the
  path of this source, of a text above it or of a part of it stands in the source. A quote
  from another text that doesn't stand in the source holds neither "if any" nor "if
  greater", and the reviewer looks whether it stands in the text that it names. The check
  compares letters and digits; the source and the quotes hold no letters but Latin ones.
* **Every other amount of the provision** reads the step or is read by it, itself or
  through other rules. An amount belongs to the provision if it cites the provision or a
  part of it, or quotes from it. A printed number, a yes or no, and a number of people
  that a rule only hands on aren't amounts.
* **The rules that touch the step:** the step, every rule that reads it, itself or through
  other rules, every other amount of the provision and the rules between it and the step.
  Each is derived, with the dtype `Money` or `Judgment` and the step's entity, period and
  unit; a yes or no can leave out the unit. It has no fields but `name`, `kind`,
  `entity`, `dtype`, `period`, `unit`, `label`, `description`, `source`, `source_url`,
  `metadata` and `versions`, and one version with `effective_from`, the same day as the
  step's, and `formula`.
* **Their formulas** are ones that the check can parse, and hold only names, numbers, `+`,
  `-`, `*`, `/` between two blanks, comparisons, `min`, `max` and branches. A yes or no
  can also be `not` and one name, and the reviewer looks whether that name is a yes or no.
  A rule that the step reads can also hold `and`, `or`, `not`, `floor` and a number looked
  up in a table.
* **The file.** Every rule has a version and cites in full, such as "26 U.S.C. 24(d)(1);
  26 U.S.C. 24(d)(2)": no abbreviated list, no range, and a section number of digits with
  up to two letters and one decimal part. The file has no top-level field but `format`,
  `imports`, `inputs`, `module` and `rules`, and no relation of the type `sets`. The
  step's name stands nowhere else.

**What the reviewer of the module checks.** The check doesn't establish that a result of
the file depends on the step. A formula can name the step and give the same result without
it. The reviewer also checks that the two amounts are the page's and stand in its order,
and whether the provision holds a condition in words that the check doesn't read. For an
amount that a rule only hands on, the reviewer looks at the import behind the name.

`reviewer_must_verify` holds the four questions of the form, word for word. The first and
the last are the same for both forms: "Does each result that the file gives for these
words really use the step, in every case? Name a case in which another result of the step
changes it. The check doesn't establish this." and "Does a rule only hand on an imported
result as one of the two amounts? Then look at the import behind the name: is it the
page's amount?" The second asks about the page and the third about the file under review.
The module's reviewer reads all four together with the module and its cases.

* `excess_if_any`: "Which amount is taken from which, for whom (each person, each
  activity or all together), and what does the page do with the excess: pay it, use it
  as a limit, or take it into another step?" and "Does the file take exactly these two
  amounts, each whole and not already limited or netted with another, for the same
  people, and then use the excess just as the page says, with no step left out and none
  added?"
* `greater_of`: "Which two amounts does the page compare, and what does it work out from
  the greater one: from all of it, or only from the part above another amount?" and
  "Does the file compare exactly these two amounts, work out from the greater one
  exactly what the page says, and use it nowhere else?"

The author adds a question in numbers, up to what the page does with the result of the
step. For a credit that "shall not exceed the excess (if any) of" one amount over another:
"With 4,000 and 1,000, the limit is 3,000. Is the credit then 2,500 where paragraph (1)
gives 2,500, and 3,000 where it gives 3,500?" The evidence page holds the cases behind the
numbers.

This kind is for five places in 26 U.S.C. 24 and 32. An entry for any other place needs a
decision of its own. For that decision the author first works out, for the provision,
files that take another amount and files that use the result in another way, with the
numbers that tell each of them from the right file.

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
