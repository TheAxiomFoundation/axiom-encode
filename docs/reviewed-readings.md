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
upper or lower case. Two entries can't start at the same offset.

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
rules that cite the unit. One covering rule is enough.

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

The operand must do its work in the clause that names it. In all four readings,
a rule that cites another clause, and nothing in this one, keeps its value while
the operand or the facts are put back. A total cites both clauses. A rule that it
reads and that cites neither keeps its value too. So a total can't pass because the
rule for a different item reads the operand. A helper of this clause that cites only
another clause, or that cites neither and is read by the total itself, is held as
well: quote words of this clause in its proof.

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
ISO `reviewed_at` and an existing repository file as `review_evidence`. An
installed package doesn't hold that file, so only a checkout looks for it.
Use `pending-owner-review` with a null date only locally or in draft.
Check the exact source and proof, add positive and negative tests and run
`uv run pytest tests/test_reviewed_readings.py` before accepting a review.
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
