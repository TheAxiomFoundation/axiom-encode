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

**Why the reading is right.** The sentence allows one deduction, $160. The range is measured on the total of the **verified** expenses of all members who are elderly or have a disability: the table heads the column “Total Verified Monthly Expenses”, $90 reported and $60 verified gives $160 (Example 1 of the section), and $215 reported and $75 verified gives $160 (Example 5). "At least $35.01 of expenses are verified" is the lower end of that range once more. So one amount decides, the verified total, and more of it raises the result from zero to $160.

**Why an entry is needed.** A pair that changes only the verified total shows the sentence. With many names for this amount, such as `verified_medical_expenses`, the check for a single input still refuses a right module: the sentence states $195 only as an end of a range, and the words above the list name a status. `verified_expenses` and some longer names need no entry. The reading `joint_condition` accepts the pair if the verified total is zero in one case and above zero in the other, and every other input is the same.

**What the pair does not show.** The pair is $0 of verified expenses against a positive amount, with a higher result for the second. That result can be the one of any rule that quotes this unit, also of a rule for another sentence of the list. **It doesn't show the two ends, $35.01 and $195.** A module with another end, or with none, can have such a pair. The two ends are therefore the first points under "The reviewer must verify". The complete-source check keeps its other demands, for the printed numbers and for cases at a limit. They don't replace the reading of the two ends: the page prints $195 in two sentences, so a module can hold the number for the fourth sentence and still end this deduction somewhere else.

**Facts that the operand words name.** Each name has the word `verified`, with `expenses` or `costs`. It is meant for an amount of verified medical expenses, or for a yes or no that enough of them is verified. A module that reads only a reported amount has no such fact, so this entry doesn't settle its demand. The reviewer looks for this mistake in each module: see the third point under "The reviewer must verify". A name without these words, such as one with `expense` in the singular, gets no help from the entry either. The words alone don't show whose expenses a fact holds, for which time, or who pays them: the sixth point under "The reviewer must verify" asks for that.

**Not examined.**

- The pair shows $0 of verified expenses against some, not the two ends: it doesn't show that the deduction begins at $35.01 or that it ends at $195.
- The pair doesn't show which amount $195 limits: a module that compares all reported expenses with the two ends, and the verified part only with $35.01, can have such a pair.
- The amount is for the module to establish: the pair shows only that the verified expenses raise the result of one rule that quotes this unit. That can be a rule for another sentence of the list, such as the actual amount over $195 ($0 against $300 of verified expenses), so the pair doesn't show that the module has a rule for this sentence. Nor does it show that the result is the deduction, that it is $160, or that no other condition limits it. A module whose deduction reads only the reported expenses can have such a pair in another rule, such as a yes or no that enough is verified.
- What is allowed at $35 or less and over $195 is for the module to establish: this entry speaks for one of the three items of the list.
- Who is an elderly person or a person with a disability, and which expenses count, is for the module to establish.
- Which expenses are paid out of pocket in the month, and how an expense for several months is divided, is for the module to establish.
- Which expenses count as verified at a renewal or after a reported change is for the module to establish. Block 6 of the same section asks for verification at a renewal only when the actual expenses changed by more than $25. When a household that already gets the $160 reports a new expense, the block asks for no new verification unless something is questionable. It doesn't say which amount is then compared with the two ends.
- An amount above $35.00 and below $35.01 has no line in the table or in the list. A division can leave one: $105.02 for 3 months is $35.0066… a month. How the monthly amount is rounded to cents before it is compared is for the module to establish.
- When a household reports its first medical expenses, from $0 to over $35, block 6 of the same section asks for verification before the $160 is allowed. Which expenses are expected for the certification period (7 CFR 273.10(d)(4)) is for the module to establish too.
- Block 10 of the same section names the demonstration project “until 2025”, and the page was last revised on 09/14/2026. The stored papers don't say under which approval the $160 goes on. Without it, 7 CFR 273.9(d)(3) allows the verified expenses over $35 instead: $25 for $60 of expenses.

**The reviewer must verify.**

- The lower end: with $35.01 of verified expenses the result is $160, and with $35.00 it is zero. A test case shows each of the two.
- The upper end, which no other demand is sure to test for this sentence: with $195.00 of verified expenses the result is $160. With $195.01 it is the actual amount of the next sentence, $160.01, and not $160, if all reported expenses are verified, as the table asks over $195. With $194.99 it is $160 and not $159.99: in a module that goes on with the actual amount, an end that is too low shows only below $195, because $195.00 less $35 is $160 too. A test case shows each of the three. A rule that holds only this sentence gives zero above $195, and then another rule of the module gives the actual amount.
- The range is measured on the verified expenses, not on all reported ones. The table heads its first column “Total Verified Monthly Expenses”, and the examples of the same section say so: $90 reported and $60 verified gives $160 (Example 1), and $215 reported and $75 verified gives $160 if the household takes the $160 and doesn't verify the rest (Example 5). A test case shows the second one if the module has a fact for all expenses. Reject a module whose $160 reads only all or reported expenses, also when another rule of the module reads the verified part, and one that refuses the $160, or gives another amount, because all expenses are over $195 while the verified part is from $35.01 to $195.
- The result between the two ends is $160 for each amount, and it is given once for the household, not once for each member or each expense. The amount that is compared with the two ends is the total of the verified expenses of all members who are elderly or have a disability: in Example 4 of the same section, $20 of one member and $200 of another are $220, the $40 of their daughter is left out, and the result is $185. Reject a module that compares the expenses of each member, or each expense, with the ends: two such members with $20 each, all verified, get $160.
- At least $35.01 is verified: this is the lower end again, on the same amount. If the module has a fact for all expenses beside the one for the verified part, there is a case with all expenses between the ends and less than $35.01 verified, and it gives zero. If it has only one amount, that amount is the verified part, and its name says so.
- Each fact that the operand words name is an amount of verified medical expenses, or a yes or no that at least $35.01 of them is verified. The amount that the module compares with the two ends holds only out-of-pocket medical expenses, for one month, of the members who are elderly or have a disability. More of this amount can only help here, up to the upper end. Reject a module in which this amount holds expenses for a longer time that are not converted to one month, expenses of other members, expenses that somebody else pays or pays back, or expenses that are not verified although the section asks for it. At $35 or less the list says that nothing must be verified. Block 6 of the same section has two more cases. At a renewal it asks for verification only when the actual expenses changed by more than $25. When a household that already gets the $160 reports a new expense, it asks for no new verification unless something is questionable. So three things without new verification are no reason to reject the module: expenses of $35 or less in all, a change of up to $25 at a renewal in expenses that the household had already reported, unless the information is incomplete, inaccurate, inconsistent or outdated (7 CFR 273.2(f)(8)(i)(A)), and such a new expense while the result stays $160. Look at the whole name: `medical_expenses_not_verified` has the operand words too. A module can have a fact for such expenses if it converts them or leaves them out before it compares: Example 2 of the same section divides $75 for 3 months by 3, and Example 4 leaves out the $40 of a member who is not elderly and has no disability. It can also have a fact for all expenses beside a fact for the verified part, if the $160 rests on the verified part.
- The deduction needs a member who is 60 years or older or has a verified disability: a case without such a member gives zero, or the name of the amount says whose expenses it holds.

**Cases, each with the result from the page.** The reviewer of a module has to see these results. The rows for Examples 1, 4 and 5 have the households of the section. In the others, the household has one member of 70 years, who pays the expenses in the month. $160.01 is $195.01 less $35, and $185 is $220 less $35, both from the fourth sentence.

| All expenses | Verified part | Result | Why |
|---|---|---|---|
| $0 | $0 | $0 | no expenses |
| $35.00 | $35.00 | $0 | just below the lower end |
| $35.01 | $35.01 | $160 | the lower end belongs to the range: "$35.01 to $195" |
| $90.00 | $60.00 | $160 | Example 1: the verified amount is in the range |
| $100.00 | $35.01 | $160 | the first $35.01 is enough |
| $100.00 | $35.00 | $0 | between the ends, but less than $35.01 is verified |
| $194.99 | $194.99 | $160 | just below the upper end: not $194.99 less $35 |
| $195.00 | $195.00 | $160 | the upper end belongs to the range: the next line is "Over $195" |
| $195.01 | $195.01 | $160.01 | the other side of the upper end: the fourth sentence, not this one |
| $215.00 | $75.00 | $160 | Example 5: $195 limits the verified part |
| $260.00 | $20.00 + $200.00 | $185 | Example 4: the two members with a disability are added up, and the $40 of the daughter, who is not elderly and has no disability, is left out |

The case in which the verified part is over $195 and more expenses are reported but not verified belongs to the fourth sentence, not to this one. That sentence allows actual expenses minus $35 “for all verified expenses over $195”, and the table asks for verification of all reported expenses. Blocks 6 and 7 of the section also say that all expenses are verified when they are over $195. Example 5 has a verified part inside the range, $75, and gives the $160. The section has no example with a verified part over $195 and more that is not verified.
