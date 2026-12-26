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

  Add `must_also_answer` too: the parts of the law that go on where the phrase ends and
  raise its amount in later years, or `[]` if there are none. Only this reading has the
  field. Each part has a `citation_path` below the source, its whole `text` as the
  source prints it, from its label to its full stop, and `raises_from`, the first day on
  which the higher amount holds. The parts stand right behind the phrase, one behind the
  other. If the text goes on with other words, the entry isn't read. Nor is it if the
  list is too short in a way that labels show: the phrase begins "(iii) … (I) …", and a
  subclause (II) that isn't listed follows. Otherwise the check can't see that a part is
  missing, and `[]` is the reviewer's word that nothing which follows changes the amount.
  A part that does something else than raise the amount can't be listed: then the clause
  has no entry.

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
  * Each part in `must_also_answer` has an answer, in one of two ways.
    * A rule raises the amount. Every other rule that reads the parameter or the rule
      cites the part, or quotes words that stand only in it. It cites and quotes nothing
      else of the clause. A case that starts on `raises_from` or later asserts it above
      the printed amount. There is at least one such rule.
    * `module.deferred_outputs` names the part by its path, such as
      `us:statutes/26/642/b/2/C/iii/II#...`, with a reason that the part's own words
      bear out. The check reads those words from the entry, so the path works even if it
      finds no such branch in the text. No rule cites or quotes the part, both versions
      end before `raises_from`, and no case from that day on asserts the printed amount,
      or a row, for any rule of the module.

    With neither, the finding stays and names the part.

  Rules of other clauses read this rule. The check doesn't examine what they do with it:
  whether the rule that pays reads it, under which condition, or what it adds. Nor
  does it examine by how much a listed part raises the amount, or whether a result above
  the printed amount comes from that part. Nor does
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
    unless `must_also_answer` lists the item;
  * a rule that gives only the increase of a listed part and reads the amount for it:
    let the rule that reads the amount give the raised amount;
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
ISO `reviewed_at` and an existing repository file as `review_evidence`. An
installed package doesn't hold that file, so only a checkout looks for it.
Use `pending-owner-review` with a null date only locally or in draft.
Check the exact source and proof, add positive and negative tests and run
`uv run pytest tests/test_reviewed_readings.py` before accepting a review.
A stale binding, unreadable registry or uncertain position retains the demand.
When a module doesn't meet an entry, today's demands stay, and one of today's
findings says what would meet it. A module that meets today's demands passes.

## Readings that need no entry

`src/axiom_encode/harness/proven_readings.py` holds the few words that have one
meaning wherever the named law uses them. They are read without an entry, and an
entry for the same place takes precedence.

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
