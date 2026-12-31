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

**Why the reading is right.** The sentence allows one deduction, $160, under two conditions. The first is about the amount of the expenses: it is between $35.01 and $195. The table heads this column “Total Verified Monthly Expenses”, and Example 5 of the section gives $160 for $215 of reported expenses with $75 verified, so $195 limits the verified part. The second is about how much must be verified: at least $35.01, in the table “Only the first $35.01”. On its words the sentence has two conditions. Because $195 limits the verified part, that part alone decides both of them. A module can hold the expenses in one fact, or in two, one for all expenses and one for the verified part. A pair that changes them together is a fair pair for either: with no expenses neither condition holds, and with expenses of $100, all of them verified, both hold.

**What the pair does not show.** The check asks for one case in which each named amount is zero and one in which at least one of them, which the rule reads, is above zero, with a higher result in the second. The verified part can be zero in both cases, and the amount in the second case can lie above $195. **So the pair shows $0 against a positive amount, and not the two ends, $35.01 and $195.** A module with another end, or with none, can have such a pair. The two ends are therefore the first points under "The reviewer must verify". The complete-source check keeps its other demands, for the printed numbers and for cases at a limit. They don't replace the reading of the two ends: the page prints $195 in two sentences, so a module can hold the number for the fourth sentence and still end this deduction somewhere else.

**Facts that the operand words name.** They are meant for amounts of medical expenses, or for a yes or no that enough of them is verified. The words alone don't show whose expenses a fact holds, for which time, or who pays them: the sixth point under "The reviewer must verify" asks for that.

- `verified`, with `expenses` or `costs`: the part that is verified.
- `reported`, with `expenses` or `costs`: all expenses that the household states.
- `monthly` and `medical`, or `pocket`, with `expenses` or `costs`: the same amount under a name from the lead-in, "monthly medical expenses" and "out-of-pocket costs".

A module needn't have a fact for each group. If it has two of them, both are zero in the first case.

**Not examined.**

- The pair shows no expenses against some expenses, not the two ends: it doesn't show that the deduction begins at $35.01 or that it ends at $195.
- The pair doesn't show that the verified part matters, or which amount $195 limits: a module that reads only the reported expenses can have such a pair.
- The amount is for the module to establish: the pair shows only that the expenses raise the result, not that the result is $160.
- What is allowed at $35 or less and over $195 is for the module to establish: this entry speaks for one of the three items of the list.
- Who is an elderly person or a person with a disability, and which expenses count, is for the module to establish.
- Which expenses are paid out of pocket in the month, and how an expense for several months is divided, is for the module to establish.

**The reviewer must verify.**

- The lower end: with $35.01 of verified expenses the result is $160, and with $35.00 it is zero. A test case shows each of the two.
- The upper end, which no other demand is sure to test for this sentence: with $195.00 of expenses, all of them verified, the result is $160, and with $195.01, all of them verified, it is the actual amount of the next sentence, $160.01, and not $160. With $194.99, all of them verified, it is $160 and not $159.99: in a module that goes on with the actual amount, an end that is too low shows only below $195, because $195.00 less $35 is $160 too. A test case shows each of the three. A rule that holds only this sentence gives zero above $195, and then another rule of the module gives the actual amount.
- The amount that $195 limits is the verified part. The table heads its first column “Total Verified Monthly Expenses”, the opening speaks of “verified out-of-pocket costs”, Example 1 of the same section compares the “Verified amount ($60)” with $35.01 and $195, and Example 5 gives $160 for $215 of reported expenses with $75 verified. Reject a module that refuses the $160, or gives another amount, because all expenses are over $195 while the verified part is from $35.01 to $195.
- The result between the two ends is $160 for each amount, and it is given once for the household, not once for each member or each expense. The amount that is compared with the two ends is the total of the verified expenses of all members who are elderly or have a disability: Example 4 of the same section adds $20 of one member and $200 of another before it compares with $195. Reject a module that compares the expenses of each member, or each expense, with the ends: two such members with $20 each, all verified, get $160.
- The sentence has two conditions that hold together: the verified expenses are between the two ends, and at least $35.01 is verified. If the module has one fact for all expenses and one for the verified part, there is a case with all expenses between the ends and less than $35.01 verified, and it gives zero, and a case with all expenses between the ends and only a part of them, at least $35.01, verified, and it gives $160 (Example 1: $90 reported, $60 verified). If it has only one amount, that amount is the verified part, and its name says so. Reject a module that reads only all or reported expenses, or that has a fact for the verified part and doesn't use it: the pair doesn't show this mistake.
- Each fact that the operand words name is an amount of medical expenses, or a yes or no that at least $35.01 of them is verified. The amount that the module compares with the two ends holds only out-of-pocket medical expenses, for one month, of the members who are elderly or have a disability. More of this amount can only help here, up to the upper end. Reject a module in which this amount holds expenses for a longer time that are not converted to one month, expenses of other members, expenses that somebody else pays or pays back, or expenses that are not verified. A module can have a fact for such expenses if it converts them or leaves them out before it compares: Example 2 of the same section divides $75 for 3 months by 3, and Example 4 leaves out the $40 of a member who is not elderly and has no disability. It can also have a fact for all expenses beside a fact for the verified part, if the $160 rests on the verified part.
- The deduction needs a member who is elderly or has a disability: a case without such a member gives zero, or the name of the amount says whose expenses it holds.

**Cases, each with the result from the page.** The household has one member of 70 years, who pays the expenses in the month. $160.01 is $195.01 less $35, from the fourth sentence.

| All expenses | Verified part | Result | Why |
|---|---|---|---|
| $0 | $0 | $0 | no expenses |
| $35.00 | $35.00 | $0 | just below the lower end |
| $35.01 | $35.01 | $160 | the lower end belongs to the range: "$35.01 to $195" |
| $100.00 | $35.01 | $160 | the first $35.01 is enough |
| $100.00 | $35.00 | $0 | between the ends, but less than $35.01 is verified |
| $194.99 | $194.99 | $160 | just below the upper end: not $194.99 less $35 |
| $195.00 | $195.00 | $160 | the upper end belongs to the range: the next line is "Over $195" |
| $195.01 | $195.01 | $160.01 | the fourth sentence, not this one |
| $215.00 | $75.00 | $160 | Example 5 of the section: $195 limits the verified part |

The case in which the verified part is over $195 and more expenses are reported but not verified belongs to the fourth sentence, not to this one. That sentence allows actual expenses minus $35 “for all verified expenses over $195”, and the table asks for verification of all reported expenses.
