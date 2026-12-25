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

## Readings that need no entry

`src/axiom_encode/harness/proven_readings.py` holds the few words that have one
meaning wherever the named law uses them. They are read without an entry, and an
entry for the same place takes precedence.

* `names_a_class`: "28-percent rate gain" in a unit of title 26 of the U.S. Code.
  26 U.S.C. 1(h)(4) defines it as a class of gain. The operand's name holds `28` or
  `twenty_eight`, `percent`, and `gain` or `gains`. In the definition itself the
  class is the result: the rule that has this name must give two results.
  In 911(f)(2)(A)(iii) this gain is a result too, "determined after increasing"
  another amount. That isn't read as a definition, so the demand stays there.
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
whether or not another amount reads it. In the definition itself, where a helper can
quote all of it, and for the two readings of 1(h)(1), that is so only when no other such
amount reads it: a right rule for the tax or for the taxed amount can cite all of
1(h)(1), and it doesn't move with the other one. Each result must read a rule that shows
the pair, directly or through other rules. Giving the result the other case's operand
must change it too, here with nothing held. So a right rule that no result uses proves
nothing. A module with another result, which has nothing to do with these words, keeps
the demand as well.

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
