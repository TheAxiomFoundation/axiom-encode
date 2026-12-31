# The $160 medical deduction between $35.01 and $195 in Arizona's SNAP manual, October 2026

Written on 2026-12-31 (UTC) by Claude Opus 5.6, the author of the entry. The entry is pending: no reader has approved it yet.

The text is the stored row of section FAA5.I03E, "The Standard Medical Deduction (SMD) Rule", of the Family Assistance Administration Cash and Nutrition Assistance Policy Manual, last revised 09/14/2026, corpus version `2026-12-25-snap-fy2027-state-documents`. Offsets count characters from zero in the stripped text of the row and exclude the end.

## `us-az/manual/des/faa5/na-medical-expenses-and-deduction--edition-2026-10/block-3`

SHA-256 of the text: `f5cd79aa7bedcb3f473512676e12a76196237a0c36ac1a83eb2d68fb4208a2e4`

~~~text
Total Verified Monthly Expenses Deduction Allowed What Must Be Verified

$35 or less $0 (No deduction) Nothing required

$35.01 to $195 $160 deduction (SMD) Only the first $35.01

Over $195 Actual expenses minus $35 All reported expenses

When an elderly person or a person with a disability has monthly medical expenses, they can get a Standard Medical Deduction (SMD) based on the following for their verified out-of-pocket costs:

● When $35 or less, there is no SMD allowed and nothing must be verified.

● When between $35.01 and $195, the $160 SMD is allowed when at least $35.01 of expenses are verified.

● When over $195, actual expenses minus $35 are allowed for all verified expenses over $195.
~~~

The first four lines are the table of the page: the total verified monthly expenses, the deduction allowed, and what must be verified.

## The third sentence: characters 511–611

**Phrase:** `When between $35.01 and $195, the $160 SMD is allowed when at least $35.01 of expenses are verified.` It stands only once in the text. Reading: `joint_condition`, effect `raises`.

**Why the reading is right.** The sentence allows one deduction, $160, under two conditions. The first is about all expenses: they are between $35.01 and $195. The second is about their verified part: it is at least $35.01. Both must hold, and both are amounts of the same expenses. So no fact of its own is "the" condition, and a pair that changes both amounts together is a fair pair: with no expenses neither condition holds, and with expenses of $100, all of them verified, both hold.

**What the pair does not show.** The check asks for one case in which each named amount is zero and one in which it is above zero, with a higher result in the second. **So the pair shows $0 against a positive amount, and not the two ends, $35.01 and $195.** A module with another end, or with none, can have such a pair. The two ends are therefore the first two points under "The reviewer must verify". The complete-source check keeps its other demands, for the printed numbers and for cases at a limit. They don't replace the reading of the two ends: the page prints $195 in two sentences, so a module can hold the number for the fourth sentence and still end this deduction somewhere else.

**Facts that the operand words name.** Each is an amount of the out-of-pocket medical expenses of one month.

- `verified`, with `expenses` or `costs`: the part that is verified.
- `reported`, with `expenses` or `costs`: all expenses that the household states.
- `monthly` and `medical`, or `pocket`, with `expenses` or `costs`: the same amount under a name from the lead-in, "monthly medical expenses" and "out-of-pocket costs".

A module needn't have a fact for each group. If it has two of them, both are zero in the first case.

**Not examined.**

- The pair shows no expenses against some expenses, not the two ends: it doesn't show that the deduction begins at $35.01 or that it ends at $195.
- The amount is for the module to establish: the pair shows only that the expenses raise the result, not that the result is $160.
- What is allowed at $35 or less and over $195 is for the module to establish: this entry speaks for one of the three sentences.
- Who is an elderly person or a person with a disability, and which expenses count, is for the module to establish.
- Which expenses are paid out of pocket in the month, and how an expense for several months is divided, is for the module to establish.

**The reviewer must verify.**

- The lower end: with $35.01 of verified expenses the result is $160, and with $35.00 it is zero. A test case shows each of the two.
- The upper end, which no other demand is sure to test for this sentence: with $195.00 of expenses the result is $160, and with $195.01 it is the actual amount of the next sentence, $160.01, and not $160. A test case shows each of the two. A rule that holds only this sentence gives zero above $195, and then another rule of the module gives the actual amount.
- The result between the two ends is $160 for each amount, and it is given once for the household, not once for each member or each expense.
- The sentence has two conditions that hold together: the expenses are between the two ends, and at least $35.01 of them is verified. If the module has one fact for all expenses and one for the verified part, there is a case with all expenses between the ends and less than $35.01 verified, and it gives zero. If it has only the verified expenses, the name says that they are verified.
- Each fact that the operand words name is an amount of out-of-pocket medical expenses for one month of the members who are elderly or have a disability, or a yes or no that at least $35.01 of them is verified. More of it can only help here, up to the upper end. Reject an amount for a year, expenses of other members, and expenses that somebody else pays or pays back.
- The deduction needs a member who is elderly or has a disability: a case without such a member gives zero, or the name of the amount says whose expenses it holds.

**Cases, each with the result from the page.** The household has one member of 70 years, who pays the expenses in the month. $160.01 is $195.01 less $35, from the fourth sentence.

| All expenses | Verified part | Result | Why |
|---|---|---|---|
| $0 | $0 | $0 | no expenses |
| $35.00 | $35.00 | $0 | just below the lower end |
| $35.01 | $35.01 | $160 | the lower end belongs to the range: "$35.01 to $195" |
| $100.00 | $35.01 | $160 | the first $35.01 is enough |
| $100.00 | $35.00 | $0 | between the ends, but less than $35.01 is verified |
| $195.00 | $195.00 | $160 | the upper end belongs to the range: the next line is "Over $195" |
| $195.01 | $195.01 | $160.01 | the fourth sentence, not this one |

All expenses over $195 with a verified part of $195 or less is a case that this sentence doesn't decide.
