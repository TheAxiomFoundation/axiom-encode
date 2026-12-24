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
rules that cite the unit. One covering rule is enough, except for `fixed_by_law`.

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

  Three demands take the place of the pair. They bind each rule of the clause: a rule
  with a citation that the check reads as the clause or a part of it, and a rule that
  quotes any words of the phrase, under the path of the source, of a part of it or of a
  text that holds it. The quote must be verbatim, apart from its spaces.
  * Every version of such a rule starts and ends inside the dates and quotes the excerpt
    of the fixing law, and no other words with it, in a formula proof. The periods of
    its assertions start inside them too. A version needs an end only if `to` has a
    date.
  * A parameter holds the printed amount in each of its versions. It quotes the
    words that print the amount, and the fixing law, and fits the dates. Any other
    parameter that quotes words of the phrase quotes that law and fits the dates too.
    A parameter that only cites the clause isn't bound.
  * Such a rule for an amount gives the stated amount and no more: in each version its
    formula is the name of that parameter, or of another such rule. Each version has a
    case that asserts the amount, and no case asserts another. A rule with the `dtype`
    `Judgment` and a relation give no amount. At least one rule with the `dtype` `Money`
    quotes words of the phrase. No rule of the clause reads a name that matches
    `operand_words`, directly or through local rules and parameters, except that
    parameter and other rules of the clause.

  So give the clause a rule of its own, and let the rules of other clauses read it. The
  check doesn't examine those other rules: whether the rule that pays reads the rule of
  the clause, under which condition, or what it adds. Nor does it examine whether the
  law fixes the fact for everyone and every year between the dates, whether the printed
  amount is still the law, or whom, for which period, in which unit and in which years a
  rule gives it. Other rules of
  the module may cover years outside the dates, and may leave the clause out there. A
  rule that quotes no words of the phrase and cites the clause in a way that the check
  can't read, such as with a section sign, isn't bound.

  Some right modules keep the demand for a pair. They have one of these:
  * a rule of the clause for another amount, such as the amount of one of its items or
    of another sentence of a unit without numbered clauses;
  * a rule for an item after the phrase that the check reads as part of the same clause,
    such as the inflation rule of 26 USC 642(b)(2)(C)(iii)(II) for (iii)(I): it can be a
    deferred output;
  * a version of a rule of the clause from before the dates;
  * a rule of the clause that does more than give the amount: it adds, takes a limit or a
    share, or tests a condition;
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
ISO `reviewed_at` and an existing repository file as `review_evidence`. An
installed package doesn't hold that file, so only a checkout looks for it.
Use `pending-owner-review` with a null date only locally or in draft.
Check the exact source and proof, add positive and negative tests and run
`uv run pytest tests/test_reviewed_readings.py` before accepting a review.
A stale binding, unreadable registry or uncertain position retains the demand.
When a module doesn't meet an entry, today's demands stay, and one of today's
findings says what would meet it. A module that meets today's demands passes.
