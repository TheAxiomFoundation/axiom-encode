# Reviewed existence rows

A source can print two amounts and choose between them by a count: "Households
with at least one member who is age 60 or older or is disabled $4,750 All other
households $3,000". A module can answer the "at least one" with the statute's own
rule: `if J: <parameter 4750> else: <parameter 3000>`, where `J` is an imported
Judgment whose formula is `count_where(...) > 0`.

`complete-source-unit:tests/boundary-unexercised` then asks for a test at the
number 1, and no input of the module is compared with 1. The check can evaluate
the imported count, but it can't tell from the text which amount belongs to which
household, or which rule answers the condition. Two rounds of grammar for that let
swapped amounts and dropped rows pass. So the reading is a registry entry:
`src/axiom_encode/harness/data/reviewed_existence_rows.jsonl`. Like the reviewed
coverage exemptions (`docs/coverage-exemptions.md`), an entry has literal keys, no
patterns, and holds for one exact text.

## What an entry says

One JSON object per line:

| Field | Meaning |
|---|---|
| `citation_path` | Corpus citation path of the source unit. |
| `source_text_sha256` | SHA-256 of the UTF-8 bytes of the unit text without leading and trailing whitespace. |
| `first_row` | The row with "at least one": `start` (character offset), `text` (verbatim) and `amount`. |
| `other_row` | The row for every other household, in the same form. |
| `imported_judgment` | The one rule that may decide between the rows: `<jurisdiction>:<module>#<rule>`. |
| `reason` | One line: why the reviewer read the text this way. |
| `not_examined` | One line: what the check does not verify for this text. |
| `reviewer`, `reviewed_at` | Who checked the entry against the source, and the date. It must be someone other than the author. A value with the word "pending" is an error, so an unchecked entry fails the tests. |

## What the check still verifies

An entry does not switch the check off. The boundary is answered only when:

1. The citation, the SHA-256 and both rows at their offsets match the unit under
   validation, and the number 1 stands once in the text, inside `first_row`.
2. The module has one import, its rules are parameters and derived rules, and no rule
   name stands twice. (A source relation of type `sets` could replace a formula
   after loading. The imported module may hold none either.) Every rule that names
   `imported_judgment` is `if J: X else: Y` in each of its versions, and `X` and `Y`
   are parameters that hold the two recorded amounts, in that order, in each of
   theirs. Both have an amount on every day that the rule covers.
3. A `kind: import` proof atom of that formula binds the import to the exact bytes
   of the provider. The imported formula is only a count above zero. That formula,
   and each rule that the count reads, is the same in all versions and covers the
   same days.
4. Two test cases of one period differ only in the member list. One holds exactly
   one qualifying member and gets the first amount. The other holds members of
   whom none qualifies and gets the other amount. Both assert the module's own
   output, by its bare name or under the module's own path.

A changed byte of the text, another citation, another rule or another amount gives
no answer, and the finding stays.

The check does not compare the condition that the row prints with the condition
that the statute rule tests. `reason` and `not_examined` say what the reviewer read
about that. It does not compare the dates of the rules with the period that the text
prints. It also does not judge a rule that reads `J` only through another rule, such
as `if limit == 4750: low else: high`.

## Add an entry

1. Read both rows in the source text. Each amount must belong to its row, and the
   second row must cover every household that the first does not. A third row, a
   second amount column or a condition in the second row means no entry.
2. Read the statute rule and confirm that it counts the members that the first row
   names.
3. Add the refused candidate as a replay fixture (`docs/us-replay-benchmark.md`),
   with the unit text as `source.txt`.
4. Append the entry as one compact JSON line, in the field order above.
5. The pull request declares `Validation effect: loosen` and
   `Changed checks: complete-source-unit:tests/boundary-unexercised`.

The registry can't be empty: remove the check with its last entry.

When the corpus text of a unit changes, its entry stops applying. Read the new text
and add a new entry; don't edit the digest alone.
