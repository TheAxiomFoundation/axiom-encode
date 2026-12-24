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

## An item that another section works out

`worked_out_elsewhere` is for one item in the list that explains a printed formula: "net
income is the net income, calculated using the formula in section KE 3". The word
"calculated" makes the whole list a computation of its own, but section KE 3 has the
arithmetic. The phrase is these words, from the item's name to the end of the citation.
One group of `operand_words` holds every word of the name. Add `worked_out_in`: the
citation path of the cited section, with the subsection if the words print one. It is a
section of the same law, and not the one being encoded.

The entry drops one demand: the case that the list asks for
(`tests/formula-branch-unwitnessed`). It does so only when both of these hold.

* The rest of the list, up to the next subsection, states no operation, no second
  reference to a formula (even one with an entry of its own) and no condition such as
  "unless", as far as the check can read them. It doesn't read "the prizes for a person
  with a partner" as a condition. An item that is a formula clause itself keeps its own
  demand, and so does the printed formula.
* Each clause that prints the item's name, alone between two signs, has a rule that
  takes the item from an input that the module declares, or from an import of the cited
  section or a part of it. The name holds one group of `operand_words`, and not the
  longer name of another item. In each case where the rule gives a result, the item a
  little higher and a little lower than the case's amount both change it. In each case,
  the values 100, 200 and 300 for the item change it twice, or all give nothing. Each
  version needs a case that they change. A case that the check can't work out counts
  against the rule. Each other rule for that clause is a helper that such a rule reads,
  and that no other rule reads. So a rule that quotes the printed formula stays refused
  if it leaves the item out of a result, or only compares the item.

The demand that stays for the printed formula is a weak one: it takes many wrong formulas,
with or without such a list. So this doesn't examine:

* the arithmetic. A module that doubles, drops, caps or rounds another item passes, and
  so does one that takes this item twice, rounds it, or caps it above 300 and above the
  amount of each case, if its cases assert the same wrong result. So does a credit that
  ignores the formula, or that takes a rule without the item for some people, if that
  rule doesn't quote the formula;
* a result of nothing in a case that should have one, since an income above the limit
  looks the same;
* a limit above 300 on an imported item, since no case says what the import gives;
* a name that says more, such as `prior_year_net_income` or `net_income_limit`;
* a wrong branch that no case reaches, at its own amount or at these values, such as one
  for an amount below zero;
* what the imported rule gives, or whether an input is the amount of the cited section.

State these under `reviewer_must_verify`. No other check on the source text sees them.

A right module stays refused if its formula doesn't change at the values 100, 200 and
300, such as one that gives nothing above an income of 250, or one with a rate for an
item and a floor at zero. One case with less than 300 of room is enough for that, and so
is one case that leaves out an input that the formula reads. It stays refused too if it
reads another imported rule, or imports from the whole section where the words cite a
subsection: use an input there. The name has small letters only, and the citation is a
section number with its subsections in brackets, so "tier 1 income" or "section
273.9(d)" can't have an entry.
