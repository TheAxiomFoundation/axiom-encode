# Words in 26 USC 32 that only describe an arithmetic step

Written on 2026-12-27 and 2026-12-28 (UTC) by Claude Opus 5.6, the author of the entries. `reviewer` and `reviewed_at` name the independent reader who approved an entry and the day. Until then they say `pending-owner-review` and null.

The text is the stored text of the Office of the Law Revision Counsel, current through Public Law 119-162 except Public Law 119-155, corpus version `2026-12-26-usc-119-162-sections-24-32-152-title-26`. The provisions file has the SHA-256 `e5f9421d86966d6176561663cc30bdc3a90ebd352c8e5dfd2ab4983472651e6a`. Offsets count characters from zero in the stripped text of the row and exclude the end.

**The reading, `arithmetic_step`.** The words hold a condition word but ask no fact, because an arithmetic step answers it:

- `excess_if_any`: one amount less another, and never below zero.
- `greater_of`: the greater of two amounts.

The entry names the rule that is this step, and its two amounts in their order. A rule can hand on an imported result as one of them; the reviewer of the module then looks at the import behind the name. The pair of cases for these words falls away only where the check knows everything in the file that touches this rule, as `docs/reviewed-readings.md` describes. Every other condition word that the check reads in the clause still needs its pair, and no other demand changes. A condition in other words is for the reviewer of the module. Which amounts belong to the step is what each section below says, and what the reviewer of the module verifies.

## 26 U.S.C. 32(a)(2), the limit of the credit

Reader: Codex (GPT-6), December 27, 2026 (UTC). Finding: For the same taxpayer and taxable year, the law subtracts the phaseout reduction in (B) from the maximum credit in (A), with a floor of zero. The result limits the credit computed under paragraph (1). “I am Codex (GPT-6), and I approve the 26 U.S.C. 32(a)(2) entry as written.”

`us/statute/26/32/a`, SHA-256 of the text `be70c4d54ff5211130adaa0c12e588d7d4df0c38260948ecfbe62bd5a68c693b`, characters 428–446.

**Phrase:** `excess (if any) of`. Step: `excess_if_any`, worked out by the rule `eitc_limit_of_credit_after_phaseout` from `eitc_maximum` and `eitc_reduction`, in this order.

**Place** (characters 302–680):

~~~text
(2) Limitation The amount of the credit allowable to a taxpayer under paragraph (1) for any taxable year shall not exceed the excess (if any) of—
(A) the credit percentage of the earned income amount, over
(B) the phaseout percentage of so much of the adjusted gross income (or, if greater, the earned income) of the taxpayer for the taxable year as exceeds the phaseout amount.
~~~

**Why the reading is right.** The words before “excess” name the limit and state no condition. “(if any)” says only that there may be nothing left, and (A) and (B) alone decide that.

**Which amount is taken from which, for whom (each person, each activity or all together), and what does the page do with the excess: pay it, use it as a limit, or take it into another step?** (B), the phaseout percentage of so much of the income as exceeds the phaseout amount, is taken from (A), the credit percentage of the earned income amount. Both belong to one taxpayer and one taxable year. The page uses the excess as a limit: the credit “shall not exceed” it. The excess isn’t the credit. Paragraph (1) gives the amount of the credit, and the limit cuts it only where it is higher.

**Worked cases,** with made-up amounts:

| (A) | (B) | the limit | paragraph (1) gives | the credit |
|---|---|---|---|---|
| 4,000 | 1,000 | 3,000 | 0 | 0 |
| 4,000 | 1,000 | 3,000 | 2,500 | 2,500 |
| 4,000 | 1,000 | 3,000 | 3,500 | 3,000 |
| 4,000 | 4,000 | 0 | 2,500 | 0 |
| 4,000 | 5,000 | 0 | 2,500 | 0 |

**The reviewer of the module verifies,** besides that question:

- Does each result that the file gives for these words really use the step, in every case? Name a case in which another result of the step changes it. The check doesn't establish this.
- With 4,000 for (A) and 1,000 for (B), the limit is 3,000. Is the credit then 0 where paragraph (1) gives 0, 2,500 where it gives 2,500, and 3,000 where it gives 3,500? Is (B) taken from (A) itself, 4,000, and not from the amount of paragraph (1)?
- Does the file take exactly these two amounts, each whole and not already limited or netted with another, for the same people, and then use the excess just as the page says, with no step left out and none added?
- Does a rule only hand on an imported result as one of the two amounts? Then look at the import behind the name: is it the page's amount?

**Not examined.**

- “(or, if greater, the earned income)” in (B) is a place of its own, with its own entry.
- The percentages and the amounts of subsection (b), and what the IRS publishes for them, are for the module to establish.
- That the credit is the smaller of the amount in paragraph (1) and this limit is for the module to establish.
- Subsection (f) has the amount of the credit determined under tables with income brackets of not more than $50. What the module does with that is for the module to establish.

## 26 U.S.C. 32(a)(2)(B), the greater of two incomes

Reader: Codex (GPT-6), December 28, 2026 (UTC). Finding: The taxpayer’s adjusted gross income and earned income for the taxable year determine which income enters the phaseout calculation. The phaseout percentage applies only to the portion of that greater income above the phaseout amount. “I am Codex (GPT-6), and I approve the 26 U.S.C. 32(a)(2)(B) entry as written.”

`us/statute/26/32/a`, SHA-256 of the text `be70c4d54ff5211130adaa0c12e588d7d4df0c38260948ecfbe62bd5a68c693b`, characters 576–611.

**Phrase:** `(or, if greater, the earned income)`. Step: `greater_of`, worked out by the rule `eitc_phase_out_income` from `adjusted_gross_income` and `earned_income_of_taxpayer`, in this order.

**Place** (characters 302–680):

~~~text
(2) Limitation The amount of the credit allowable to a taxpayer under paragraph (1) for any taxable year shall not exceed the excess (if any) of—
(A) the credit percentage of the earned income amount, over
(B) the phaseout percentage of so much of the adjusted gross income (or, if greater, the earned income) of the taxpayer for the taxable year as exceeds the phaseout amount.
~~~

**Why the reading is right.** The bracket stands after “the adjusted gross income” and names one other amount, the earned income. It asks one thing, which of the two is greater. “Of the taxpayer for the taxable year” belongs to both.

**Which two amounts does the page compare, and what does it work out from the greater one: from all of it, or only from the part above another amount?** The adjusted gross income and the earned income, both of the taxpayer for the taxable year. (B) applies the phaseout percentage to the portion of the greater income above the phaseout amount. The result is the phaseout reduction. Paragraph (1) uses the earned income itself, not the greater one.

**Worked cases,** with made-up amounts:

| adjusted gross income | earned income | the greater one | of it above a phaseout amount of 20,000 | income in paragraph (1) |
|---|---|---|---|---|
| 24,000 | 26,000 | 26,000 | 6,000 | 26,000 |
| 27,000 | 26,000 | 27,000 | 7,000 | 26,000 |
| 27,000 | 5,000 | 27,000 | 7,000 | 5,000 |
| 26,000 | 26,000 | 26,000 | 6,000 | 26,000 |
| 20,000 | 18,000 | 20,000 | 0 | 18,000 |
| 18,000 | 19,000 | 19,000 | 0 | 19,000 |

**The reviewer of the module verifies,** besides that question:

- Does each result that the file gives for these words really use the step, in every case? Name a case in which another result of the step changes it. The check doesn't establish this.
- With a phaseout amount of 20,000, an adjusted gross income of 24,000 and an earned income of 26,000, does the phaseout percentage apply to 6,000, and not to 26,000? With an adjusted gross income of 27,000 and an earned income of 5,000, does it apply to 7,000, while paragraph (1) still uses 5,000?
- Does the file compare exactly these two amounts, work out from the greater one exactly what the page says, and use it nowhere else?
- Does a rule only hand on an imported result as one of the two amounts? Then look at the import behind the name: is it the page's amount?

**Not examined.**

- “The excess (if any) of” at the start of paragraph (2) is a place of its own, with its own entry.
- That only so much of the greater income counts as exceeds the phaseout amount is for the module to establish.
- What earned income is under subsection (c)(2), and what adjusted gross income is, are for the module to establish.
- The phaseout percentage, the phaseout amount and what the IRS publishes for them are for the module to establish.

## 26 U.S.C. 32(i)(2)(C), rents and royalties

Reader: Codex (GPT-6), December 28, 2026 (UTC). Finding: The taxpayer’s qualifying gross rents and royalties, less both categories of allocable deductions, contribute their positive difference to disqualified income. The provision itself leaves unresolved whether both spouses’ amounts belong to that calculation. “I am Codex (GPT-6), and I approve the 26 U.S.C. 32(i)(2)(C) entry as written.”

`us/statute/26/32/i`, SHA-256 of the text `5f4ef63652c1f8d38587f07a13a22159cfae502f5186226b057021eb9f4fb1a4`, characters 483–501.

**Phrase:** `excess (if any) of`. Step: `excess_if_any`, worked out by the rule `rents_and_royalties_counted_as_disqualified_income` from `gross_rents_and_royalties_outside_trade_or_business` and `deductions_allocable_to_rents_and_royalties`, in this order.

**Place** (characters 475–799):

~~~text
(C) the excess (if any) of—
(i) gross income from rents or royalties not derived in the ordinary course of a trade or business, over
(ii) the sum of—
(I) the deductions (other than interest) which are clearly and directly allocable to such gross income, plus
(II) interest deductions properly allocable to such gross income,
~~~

**Why the reading is right.** The clause names two amounts, (i) and the sum in (ii), and they alone decide whether anything is left. “Not derived in the ordinary course of a trade or business” says which income (i) is.

**Which amount is taken from which, for whom (each person, each activity or all together), and what does the page do with the excess: pay it, use it as a limit, or take it into another step?** The sum in (ii), the deductions in (I) and the interest deductions in (II), is taken from the gross income in (i). Paragraph (1) counts the disqualified income “of the taxpayer”, and the clause names one gross income and the deductions allocable to it. Where both spouses’ amounts belong to the same taxpayer for this calculation, combine their qualifying gross income and deductions before taking the excess. The excess is this kind of disqualified income. Paragraph (2) adds it to the other kinds, each with its own amount.

**Worked cases,** with made-up amounts:

| (i) | (ii)(I) | (ii)(II) | (C) | interest under (A) | (A) and (C) together |
|---|---|---|---|---|---|
| 5,000 | 1,000 | 500 | 3,500 | 2,000 | 5,500 |
| 5,000 | 3,000 | 2,000 | 0 | 2,000 | 2,000 |
| 5,000 | 4,000 | 3,000 | 0 | 2,000 | 2,000 |
| 19,000 | 10,000 | 0 | 9,000 | 0 | 9,000 |

**The reviewer of the module verifies,** besides that question:

- Does each result that the file gives for these words really use the step, in every case? Name a case in which another result of the step changes it. The check doesn't establish this.
- With a gross income of 5,000 and deductions of 4,000 and 3,000, does (C) give 0, and does interest of 2,000 under (A) still count with 2,000? If the module has established that on a joint return both spouses’ amounts belong to the same taxpayer for this calculation: with rents of 4,000 and deductions of 10,000 for one spouse and rents of 15,000 for the other, does (C) give 9,000 and not 15,000?
- Does the file take exactly these two amounts, each whole and not already limited or netted with another, for the same people, and then use the excess just as the page says, with no step left out and none added?
- Does a rule only hand on an imported result as one of the two amounts? Then look at the import behind the name: is it the page's amount?

**Not examined.**

- Which rents, royalties and deductions these are is for the module to establish.
- Whether on a joint return both spouses’ amounts belong to the same taxpayer for this calculation is for the module to establish.
- That the result is added to the other kinds of disqualified income, and what paragraph (1) does with the sum, is for the module to establish.

## 26 U.S.C. 32(i)(2)(E), passive activities

Reader: Codex (GPT-6), December 28, 2026 (UTC). Finding: The taxpayer’s aggregate qualifying passive losses are subtracted from aggregate qualifying passive income for the taxable year, with a floor of zero. The same calculation extends across spouses when their activities belong in the same calculation. “I am Codex (GPT-6), and I approve the 26 U.S.C. 32(i)(2)(E) entry as written.”

`us/statute/26/32/i`, SHA-256 of the text `5f4ef63652c1f8d38587f07a13a22159cfae502f5186226b057021eb9f4fb1a4`, characters 912–930.

**Phrase:** `excess (if any) of`. Step: `excess_if_any`, worked out by the rule `passive_activity_income_counted_as_disqualified_income` from `aggregate_income_from_passive_activities` and `aggregate_losses_from_passive_activities`, in this order.

**Place** (characters 904–1239):

~~~text
(E) the excess (if any) of—
(i) the aggregate income from all passive activities for the taxable year (determined without regard to any amount included in earned income under subsection (c)(2) or described in a preceding subparagraph), over
(ii) the aggregate losses from all passive activities for the taxable year (as so determined).
~~~

**Why the reading is right.** The clause names two amounts, (i) and (ii), and they alone decide whether anything is left. The words in brackets say what (i) and (ii) count.

**Which amount is taken from which, for whom (each person, each activity or all together), and what does the page do with the excess: pay it, use it as a limit, or take it into another step?** The aggregate losses in (ii) are taken from the aggregate income in (i). Both are totals of all passive activities for the taxable year, not amounts of one activity. Paragraph (1) counts the disqualified income “of the taxpayer”. Aggregate all qualifying passive activities of the taxpayer for the taxable year before subtracting losses. Where both spouses’ activities enter that calculation, aggregate across both spouses. The excess is this kind of disqualified income. Paragraph (2) adds it to the other kinds, each with its own amount.

**Worked cases,** with made-up amounts:

| (i), all activities | (ii), all activities | (E) | interest under (A) | (A) and (E) together |
|---|---|---|---|---|
| 5,000 | 1,000 | 4,000 | 0 | 4,000 |
| 13,000 | 5,000 | 8,000 | 0 | 8,000 |
| 5,000 | 5,000 | 0 | 13,000 | 13,000 |
| 0 | 5,000 | 0 | 13,000 | 13,000 |

**The reviewer of the module verifies,** besides that question:

- Does each result that the file gives for these words really use the step, in every case? Name a case in which another result of the step changes it. The check doesn't establish this.
- With an income of 13,000 from one passive activity and a loss of 5,000 from another, does (E) give 8,000 and not 13,000? If the module has established that on a joint return both spouses’ activities enter this calculation: is it 8,000 too where the first activity belongs to one spouse and the second to the other? With an income of 0 and a loss of 5,000, does it give 0, and does interest of 13,000 under (A) still count with 13,000?
- Does the file take exactly these two amounts, each whole and not already limited or netted with another, for the same people, and then use the excess just as the page says, with no step left out and none added?
- Does a rule only hand on an imported result as one of the two amounts? Then look at the import behind the name: is it the page's amount?

**Not examined.**

- Which activities are passive, and which amounts (i) and, with “as so determined”, (ii) leave out because they are in earned income or in a preceding subparagraph, is for the module to establish.
- Whether on a joint return both spouses’ activities enter this calculation is for the module to establish.
- That the result is added to the other kinds of disqualified income, and what paragraph (1) does with the sum, is for the module to establish.
