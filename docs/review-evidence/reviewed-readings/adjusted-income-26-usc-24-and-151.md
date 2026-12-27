# Income that sections 911, 931 and 933 exclude, and the threshold for joint returns: 26 USC 24(b) and 151(d)(5)

Written on 2026-12-27 (UTC) by Claude Opus 5.6, the author of the three entries. This is the second version. An outside reader, Codex (based on GPT-6), wrote none of the entries and read all three in the first version. On December 27, 2026 (UTC) it approved the two entries on the excluded income as written and asked for changes to the entry on joint returns. Those changes are made here. On the same day it read that entry again and approved it as written. In the list, `reviewer` names it and `reviewed_at` gives that day.

The texts are the stored texts of 26 U.S.C. 151(d)(5) and 24(b) from the Office of the Law Revision Counsel, corpus versions `2026-12-26-usc-119-162-sections-151-642-title-26` and `2026-12-26-usc-119-162-sections-24-32-152-title-26`. Their provisions files have the SHA-256 `af80ab78e0f514ea5afb451a8e24c4f51b9421f126de00786c734370397a6356` and `e5f9421d86966d6176561663cc30bdc3a90ebd352c8e5dfd2ab4983472651e6a`. If a text changes before its version is signed, its digest below no longer fits, and the entry has to be checked and written again. Offsets count characters from zero in the stripped text and exclude the end.

## The reading

**`names_a_class`, three places.** The entry takes the numbers inside its phrase off three demands: a named value, a case at the number, and a formula that uses it. In return the cases have to show that a result of this clause moves with a fact, or with a rule of the module, whose name holds the operand words.

- In two places the numbers are the section numbers 911, 931 and 933. The phrase around them names a class of income.
- In one place the number is an amount, the $150,000 for joint returns. The entry is needed because the check asks for one formula that uses $75,000 and $150,000 together, and no return has both. The reviewer works out both thresholds by hand, the one for joint returns and the one for all other returns, with the cases that the entry names.

**One sentence holds for all three.** The fact asks for exactly what the law asks: not less, and nothing in addition. For each border there is one case just inside and one just outside.

**Assumed, because the text isn’t on this page:** what sections 911, 931 and 933 exclude from gross income; who makes a joint return (section 6013); who is married (section 7703); what the rest of sections 24 and 151 says. The cases give these facts as assumptions.

**Assumed in every worked deduction under 151(d)(5):** the return includes the social security number of each qualified individual, as clause (iv) asks and section 24(h)(7) defines it.

## `us/statute/26/151/d/5`

SHA-256 of the text: `b97c331fc6caa262b9c3b0f14d715c65039434c60c2a1dc41a3d3ee59ec3d802` (2,170 characters)

### (d)(5)(C)(iii)(II), the income that is added: characters 1493–1561

Reader: Codex (based on GPT-6), December 27, 2026 (UTC). Finding: At characters [1493, 1561), “under section 911, 931, or 933” identifies three statutory references. The surrounding sentence at [1304, 1562) adds the excluded amounts to adjusted gross income.

**Phrase:** `any amount excluded from gross income under section 911, 931, or 933`. These words stand only once in the text. Reading: `names_a_class`.

**Place** (characters 1304–1562):

~~~text
(II) Modified adjusted gross income For purposes of this clause, the term “modified adjusted gross income” means the adjusted gross income of the taxpayer for the taxable year increased by any amount excluded from gross income under section 911, 931, or 933.
~~~

**Why the reading is right.** The sentence starts from “the adjusted gross income of the taxpayer for the taxable year” and adds one thing: “any amount excluded from gross income under section 911, 931, or 933”. “Under section” makes the three numbers names of sections. Nothing is compared with them, and no amount is built from them. “Any amount” takes in all that one of the three sections excludes. The sentence names no other section and takes nothing off.

**Facts that the operand words name.**

- `excluded` with `income`: the income that is excluded from gross income under one of the three sections. A module can keep one fact for all of it, or one for each section, such as the amount excluded from gross income under section 933.

**Not examined.**

- Whether the module adds the excluded income once and in full. The check sees only that a result moves with one fact whose name holds these words.
- What sections 911, 931 and 933 exclude is not in this text. The evidence assumes the excluded amounts in its cases.

**The reviewer must verify.**

- The numbers 911, 931 and 933 name sections, and no other number stands in the phrase.
- The fact asks for exactly what the law asks: not less, and nothing in addition.
- Verify that the excluded income is added to adjusted gross income, all of it and once: 40,000 with 7,000 (section 911), 300 (section 931) and 20 (section 933) makes 47,320.
- Verify a case for each of the three sections alone, and a case with income that only another section excludes: it is not added.
- Verify that no rule uses 911, 931 or 933 as an amount.

**Cases, each with the result from the law.** Adjusted gross income is 40,000. The excluded amounts are assumed.

| Excluded | Section 911 | Section 931 | Section 933 | Modified adjusted gross income |
|---|---|---|---|---|
| nothing is excluded | 0 | 0 | 0 | 40,000 |
| section 911 alone | 7,000 | 0 | 0 | 47,000 |
| section 931 alone | 0 | 300 | 0 | 40,300 |
| section 933 alone | 0 | 0 | 20 | 40,020 |
| all three | 7,000 | 300 | 20 | 47,320 |
| 500 that only another section excludes (assumed) | 0 | 0 | 0 | 40,000 |

Wrong results for “all three”, by the mistake that gives them:

| Mistake | Result |
|---|---|
| the excluded income isn’t added | 40,000 |
| it is subtracted | 32,680 |
| section 911 is left out | 40,320 |
| section 931 is left out | 47,020 |
| section 933 is left out | 47,300 |
| it is added twice | 54,640 |
| only the excluded income counts | 7,320 |

The excluded income also decides on which side of the threshold a taxpayer lies. One qualified individual, a taxable year that begins in 2026, a taxpayer who is not married (assumed), adjusted gross income of 74,000:

| Excluded under section 933 (assumed) | Modified adjusted gross income | What is left of the $6,000 |
|---|---|---|
| 0 | 74,000 | 6,000 |
| 1,000 | 75,000 | 6,000 |
| 1,001 | 75,001 | 5,999.94 |

### (d)(5)(C)(iii)(I), the threshold for joint returns: characters 1263–1301

Reader: Codex (based on GPT-6), December 27, 2026 (UTC). Finding: At characters [1263, 1301), “$150,000 in the case of a joint return” replaces the $75,000 threshold in clause (iii)(I) at [1035, 1303). Clause (i) at [453, 656) grants the amount for each qualified individual, and clause (v) at [1950, 2170) requires married taxpayers to file jointly.

**Phrase:** `$150,000 in the case of a joint return`. These words stand only once in the text. Reading: `names_a_class`.

**Place** (characters 1035–1303):

~~~text
(I) In general In the case of any taxpayer for any taxable year, the $6,000 amount in clause (i) shall be reduced (but not below zero) by 6 percent of so much of the taxpayer’s modified adjusted gross income as exceeds $75,000 ($150,000 in the case of a joint return).
~~~

**Why the reading is right.** The $6,000 amount “shall be reduced (but not below zero) by 6 percent of so much of the taxpayer’s modified adjusted gross income as exceeds $75,000 ($150,000 in the case of a joint return)”. The bracket replaces one number, the threshold, for one class of returns. A return is a joint return or it isn’t. So each return has one threshold, and a module that gives one result for joint returns and one for all others uses each number in its own result. The rate, the $6,000 and the floor of zero are the same for both.

**What the reviewer works out by hand.** The number in the phrase is an amount. The reviewer works out what is left of the $6,000 on a joint return and on every other return, each at its own threshold, just above it, and at or just above the other one. The reviewer also works out a married taxpayer’s separate return, which has no deduction under clause (v), and a joint return whose income comes from two persons. The cases stand in the questions below.

**Facts that the operand words name.**

- `individual` with `joint` and `return`: the module’s own result for each qualified individual on a joint return, the $6,000 after the reduction. It is a rule of the module and no input.

**Not examined.**

- Whether the module holds $150,000, uses it for joint returns, or has a case at it.
- Whether the two thresholds are exchanged.
- Whether the taxpayer is married and whether a joint return is made is for the module to establish.
- How the income of a joint return is put together is not in this text.

**The reviewer must verify.**

- The words before the bracket give the threshold for every return that is no joint return, and the bracket changes nothing but the threshold.
- The fact asks for exactly what the law asks: not less, and nothing in addition.
- Verify the threshold for a joint return. For one qualified individual, modified adjusted gross income of 150,000 leaves 6,000, 150,001 leaves 5,999.94, and 75,001 leaves 6,000.
- Verify the threshold for every other return. For one qualified individual and a taxpayer who is not married, modified adjusted gross income of 75,000 leaves 6,000, 75,001 leaves 5,999.94, and 150,000 leaves 1,500.
- Verify that a joint return is one that the taxpayer and the spouse file. Being allowed to file one is not enough. By clause (v), a married taxpayer who files separately has no deduction under subparagraph (C): modified adjusted gross income of 100,000 leaves 0, not 6,000 (the threshold for joint returns) and not 4,500 (the threshold for every other return).
- Where the module puts the income of a joint return together from the amounts of the two persons, verify one case with both amounts. If both count (an assumption, the rule is not in this text), 100,001 and 50,000 leave 5,999.94 for one qualified individual. Without the spouse it would be 6,000, and with the spouse twice 2,999.94.
- Verify that the module has these cases, or cases that show the same.

**Cases, each with the result from the law.** One qualified individual, a taxable year that begins in 2026. Whether the return is a joint return is assumed. The taxpayer of a return that is no joint return is not married (assumed), so clause (v) doesn’t apply in these two tables.

| Modified adjusted gross income | Joint return | Every other return |
|---|---|---|
| 75,000 | 6,000 | 6,000 |
| 75,001 | 6,000 | 5,999.94 |
| 150,000 | 6,000 | 1,500 |
| 150,001 | 5,999.94 | 1,499.94 |

| Limit | Case | What is left of the $6,000 |
|---|---|---|
| 75,000, just inside | 75,000, no joint return | 6,000 |
| 75,000, just outside | 75,001, no joint return | 5,999.94 |
| 150,000, just inside | 150,000, joint return | 6,000 |
| 150,000, just outside | 150,001, joint return | 5,999.94 |
| not below zero, just inside | 174,999, no joint return | 0.06 |
| not below zero, reached exactly | 175,000, no joint return | 0 |
| not below zero, beyond | 175,001, no joint return | 0 |
| not below zero, just inside | 249,999, joint return | 0.06 |
| not below zero, reached exactly | 250,000, joint return | 0 |
| not below zero, beyond | 250,001, joint return | 0 |

With two qualified individuals on a joint return the reduction applies to the $6,000 of each: at 150,001 each has 5,999.94, together 11,999.88.

**Married, and no joint return.** Clause (v): “If the taxpayer is a married individual (within the meaning of section 7703), this subparagraph shall apply only if the taxpayer and the taxpayer’s spouse file a joint return for the taxable year.” What counts is the return that the two file, and not whether they could file one together. One qualified individual, modified adjusted gross income of 100,000; marriage and return are assumed:

| Taxpayer | What is left of the $6,000 |
|---|---|
| married, joint return | 6,000 |
| married, separate return although a joint one was possible | 0, no deduction |
| not married | 4,500 |

**The income of a joint return.** This text doesn’t say how it is put together. Assumed here: the adjusted gross income of a joint return takes in the amounts of both persons, and nothing is excluded. One qualified individual, 100,001 of the taxpayer and 50,000 of the spouse:

| Income of the return | Modified adjusted gross income | What is left of the $6,000 |
|---|---|---|
| both, each once | 150,001 | 5,999.94 |
| mistake: without the spouse | 100,001 | 6,000 |
| mistake: the spouse twice | 200,001 | 2,999.94 |

## `us/statute/26/24/b`

SHA-256 of the text: `232196c84f14e12d5fb286512b9da79785d2dc1be92ed1c0dcaac0b32c37e2c4` (820 characters)

### (b)(1), the income that is added: characters 393–461

Reader: Codex (based on GPT-6), December 27, 2026 (UTC). Finding: At characters [393, 461), the three numbers identify sections defining the excluded amounts. The sentence within [0, 462) increases adjusted gross income by those amounts.

**Phrase:** `any amount excluded from gross income under section 911, 931, or 933`. These words stand only once in the text. Reading: `names_a_class`.

**Place** (characters 0–462):

~~~text
(1) Limitation based on adjusted gross income The amount of the credit allowable under subsection (a) shall be reduced (but not below zero) by $50 for each $1,000 (or fraction thereof) by which the taxpayer’s modified adjusted gross income exceeds the threshold amount. For purposes of the preceding sentence, the term “modified adjusted gross income” means adjusted gross income increased by any amount excluded from gross income under section 911, 931, or 933.
~~~

**Why the reading is right.** The sentence starts from “adjusted gross income” and adds one thing: “any amount excluded from gross income under section 911, 931, or 933”. “Under section” makes the three numbers names of sections. Nothing is compared with them, and no amount is built from them. “Any amount” takes in all that one of the three sections excludes. The sentence names no other section and takes nothing off.

**Facts that the operand words name.**

- `excluded` with `income`: the income that is excluded from gross income under one of the three sections. A module can keep one fact for all of it, or one for each section, such as the amount excluded from gross income under section 933.

**Not examined.**

- Whether the module adds the excluded income once and in full. The check sees only that a result moves with one fact whose name holds these words.
- What sections 911, 931 and 933 exclude is not in this text. The evidence assumes the excluded amounts in its cases.

**The reviewer must verify.**

- The numbers 911, 931 and 933 name sections, and no other number stands in the phrase.
- The fact asks for exactly what the law asks: not less, and nothing in addition.
- Verify that the excluded income is added to adjusted gross income, all of it and once: 40,000 with 7,000 (section 911), 300 (section 931) and 20 (section 933) makes 47,320.
- Verify a case for each of the three sections alone, and a case with income that only another section excludes: it is not added.
- Verify that no rule uses 911, 931 or 933 as an amount.

**Cases, each with the result from the law.** Adjusted gross income is 40,000. The excluded amounts are assumed.

| Excluded | Section 911 | Section 931 | Section 933 | Modified adjusted gross income |
|---|---|---|---|---|
| nothing is excluded | 0 | 0 | 0 | 40,000 |
| section 911 alone | 7,000 | 0 | 0 | 47,000 |
| section 931 alone | 0 | 300 | 0 | 40,300 |
| section 933 alone | 0 | 0 | 20 | 40,020 |
| all three | 7,000 | 300 | 20 | 47,320 |
| 500 that only another section excludes (assumed) | 0 | 0 | 0 | 40,000 |

Wrong results for “all three”, by the mistake that gives them:

| Mistake | Result |
|---|---|
| the excluded income isn’t added | 40,000 |
| it is subtracted | 32,680 |
| section 911 is left out | 40,320 |
| section 931 is left out | 47,020 |
| section 933 is left out | 47,300 |
| it is added twice | 54,640 |
| only the excluded income counts | 7,320 |

The excluded income also decides on which side of the threshold a taxpayer lies. The table takes the $75,000 that this text prints for an individual who is not married. What the rest of section 24 says about the threshold isn’t on this page. The credit before the reduction is assumed to be at least $100. Adjusted gross income of 74,000:

| Excluded under section 933 (assumed) | Modified adjusted gross income | Reduction of the credit |
|---|---|---|
| 0 | 74,000 | 0 |
| 1,000 | 75,000 | 0 |
| 1,001 | 75,001 | 50 |
| 2,000 | 76,000 | 50 |
| 2,001 | 76,001 | 100 |

## What was tried

In memory on axiom-encode main at 8464d3f2, without the engine. The files and cases were throwaway files.

- With the two entries on the excluded income, a file with the right sum has no finding on the sentence, with one excluded amount or with three. A file that leaves the excluded income out keeps its finding, and so does one that uses 933 as an amount.
- The full shape of 151(d)(5) with 48 cases keeps no finding on the clause with the two thresholds.

## For the reviewer

- Take the text from the stored row, not from this page, and run `scripts/reviewed_reading_digest.py` with it. The digest and the start have to be the ones above.
- Work out the results in the tables from the law’s words before you compare them.
- Compare the operand words with the names in the module that will use the entry. Each group has to name the fact given here and no other fact.
- Whoever approves an entry writes the name into `reviewer`, the day into `reviewed_at`, and the finding for each place into this page.
