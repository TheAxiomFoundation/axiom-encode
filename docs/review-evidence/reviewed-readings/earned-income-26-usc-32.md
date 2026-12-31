# Two openings of 26 USC 32 that lead into a list, and three sections of the National Housing Act

Written on 2026-12-27 (UTC) by Claude Opus 5.6, the author of the three entries. This is the fourth version. Other runs of the same model, which had not written them, checked every version. An outside reader, GPT-6 Codex, read all four. It approved the entry for subsection (l) in the first reading, the entry for (c)(1) in the third and the entry for (d)(2)(B) in the fourth, all on December 27, 2026 (UTC) (see “Outside reading”). In the list, `reviewer` names it and `reviewed_at` gives that day.

The text is the stored text of 26 U.S.C. 32(c)(1), (d)(2)(B) and (l) from the Office of the Law Revision Counsel, current through Public Law 119-162 except Public Law 119-155, corpus version `2026-12-26-usc-119-162-sections-24-32-152-title-26`. The provisions file has the SHA-256 `e5f9421d86966d6176561663cc30bdc3a90ebd352c8e5dfd2ab4983472651e6a`, as its lock in the corpus repository says. Offsets count characters from zero in the stripped text of the row and exclude the end.

## Two readings

**`joint_condition`, two places.** One opening ends in “if such individual—”, the other in “if—”. The conditions aren’t on that line: they are the list of items below. The check asks each opening for a pair of cases that switch one fact whose name shares words with the condition, and these openings have no words to share ([#2142](https://github.com/TheAxiomFoundation/axiom-encode/issues/2142)). The entry asks for the pair that fits a list. In one case every fact that the operand words name is absent, that is no or zero. In the other at least one that the result reads is present. **Several named facts may change together between the two cases.** Nothing else differs, and the result follows the facts. Each single item, and in (c)(1) each of the two printed ages, needs cases of its own. So each opening below has a table with two cases for each border.

**The general rule for the reviewer, for every item of both openings.** The fact asks for exactly what the law asks: not less, and nothing in addition. Name the case that lies just inside each border and the one just outside.

**`names_a_class`, one place.** The numbers of three sections of one Act name laws. The entry takes them off the list of amounts that need a name.

The operand words are parts of the names of facts. Where a place has several groups of words, they are other names for the same fact, or names for the facts of two alternatives. A module needn’t have a fact for each group.

## `us/statute/26/32/d/2/B`

SHA-256 of the text: `dd482e8c9cc5a171b9296d8786143a0fb2142b6bcbb5ed6f36c62a951d64977b`

### (d)(2)(B), the separated spouse: characters 46–65

Reader: GPT-6 Codex, December 27, 2026 (UTC). Finding: Section 32(d)(2)(B) joins (i), (ii) and (iii) through “if such individual—”. Within (iii), either (I) or (II) suffices, and (II) requires both a document described in §121(d)(3)(C) other than a divorce decree and separate household membership by the end of the taxable year.

**Phrase:** `if such individual—`. These words stand only once in the text. Reading: `joint_condition`, effect `raises`.

**Place** (characters 0–670):

~~~text
An individual shall not be treated as married if such individual—

(i) is married (as determined under section 7703(a)) and does not file a joint return for the taxable year,

(ii) resides with a qualifying child of the individual for more than one-half of such taxable year, and

(iii)
(I) during the last 6 months of such taxable year, does not have the same principal place of abode as the individual’s spouse, or
(II) has a decree, instrument, or agreement (other than a decree of divorce) described in section 121(d)(3)(C) with respect to the individual’s spouse and is not a member of the same household with the individual’s spouse by the end of the taxable year.
~~~

**Why the reading is right.** The opening states only the result, “An individual shall not be treated as married”, and ends in “if such individual—”. After “if” it names nobody but the individual of the opening. The conditions are the three items below, and “and” before (iii) joins them all. Item (iii) has two alternatives, joined by “or”: (I) during the last 6 months of the year the individual doesn’t have the same principal place of abode as the spouse, or (II) the individual has a document described in section 121(d)(3)(C) with respect to the individual’s spouse, excluding a decree of divorce from the documents that count, and isn’t a member of the same household with the spouse by the end of the year. So “if such individual—” stands for the three items together, and no single one of them is “the” condition of the opening.

Section 121(d)(3)(C) isn’t part of the stored row. In the U.S. Code, 2023 edition, it lists: “(i) a decree of divorce or separate maintenance or a written instrument incident to such a decree, (ii) a written separation agreement, or (iii) a decree (not described in clause (i)) requiring a spouse to make payments for the support or maintenance of the other spouse.”

**Facts that the operand words name.** All of them belong to item (iii).

- A yes or no: `last`, `6` or `six`, `months`, `taxable`, `year` and `spouse`, with `apart` or with `not`, `same` and `home` or `abode`. The fact says that in no part of the last 6 months of the taxable year the individual had the same principal place of abode as the spouse (item (iii)(I)).
- A count: `final`, `months`, `taxable`, `year`, `without`, `same`, `spouse` and `home` or `abode`; or `consecutive`, `months`, `end`, `taxable`, `year` and `spouse`, with `apart` or with `without`, `same` and `home` or `abode`. The fact says for how many whole months in a row, up to the end of the taxable year, the two did not have the same principal place of abode. The printed 6 is enough, and fewer are not (item (iii)(I)). A count with the words of the yes or no, of the whole months apart among the last 6, is right too.
- `separation`, `instrument`, `other`, `than`, `divorce` and `decree`; or `described`, `121`, `d`, `3`, `C` or `c`, `spouse`, `other`, `than` and `divorce`: the individual has a document described in section 121(d)(3)(C) with respect to the individual’s spouse; a decree of divorce doesn’t count (item (iii)(II)).
- `written`, `separation`, `agreement` and `spouse`: the individual has a written separation agreement with the spouse, one of the kinds of document in item (iii)(II).

Items (i) and (ii) have no operand words. Being members of the same household has none either, because it takes the individual out of item (iii)(II).

**Not examined.**

- Whether the individual is married under section 7703(a), and whether the individual files a joint return, is for the module to establish.
- Who is a qualifying child of the individual, and whether the individual resides with the child for more than one-half of the taxable year, is for the module to establish.
- Which decrees, instruments and agreements section 121(d)(3)(C) describes, and whether the spouses are members of the same household by the end of the taxable year, is for the module to establish.
- Whether a decree, instrument or agreement counts that the individual gets only after the end of the taxable year is for the module to establish.
- The pair does not establish that every required condition is implemented or that alternatives are joined correctly.

**The reviewer must verify,** besides the general rule above.

- The words before “if such individual—” state only the result, not to be treated as married, and no condition. “Such individual” is the individual of the opening.
- Items (i), (ii) and (iii) are joined by “and”, and no other condition stands between the opening and item (i) or after item (iii).
- Item (i) has two parts that must both hold: married under section 7703(a), and no joint return. Item (iii) is met by (I) or by (II), and (II) has two parts that must both hold: the decree, instrument or agreement, and not being a member of the same household.
- Each fact that the operand words name belongs to item (iii), and its presence can only help the result, never hinder it.
- Verify for item (ii) that the child is a qualifying child of this individual, not only of somebody else, and that the individual resides with the child for more than one-half of the taxable year.
- Verify for (I) that a fact answered by yes or no is true whenever the individual and the spouse have the same principal place of abode in no part of the last 6 months of the taxable year, and only then. Whether they were apart before these months does not matter. A count has to be of the whole months in a row up to the end of the taxable year, or of the whole months among its last 6; the printed 6 has to be enough, and fewer must not be. Reject a shorter time, a time apart that has to begin earlier, a time in another year, a time apart from a former spouse or from anybody else, and a fact on who is a member of the household or who pays support.
- Verify for (II) that the facts on a document together give a yes exactly when the individual has a document described in section 121(d)(3)(C) with respect to the individual’s spouse, excluding a decree of divorce from the documents that count. One such document, of whatever kind, is enough. Each single fact has to describe its own kind of document correctly. So a fact on one kind, such as a written separation agreement, answers no for another kind, and then the facts beside it have to cover every other kind that section 121(d)(3)(C) lists, except a decree of divorce; a written instrument incident to such a decree counts. A decree of divorce does no harm beside another document that counts. Reject a document that concerns a former spouse or anybody else.
- Verify for (II), as a part of its own, that the individual and the spouse are not members of the same household by the end of the taxable year.
- Verify separate cases in which each required condition alone fails and each alternative alone succeeds. The opening itself has no condition of its own.

**Cases, each with the result from the law.** The taxable year is the calendar year 2026, if a case names no other. What other provisions decide is assumed here and not shown: who is married under section 7703(a), who is whose qualifying child under subsection (c)(3), and whether a joint return is a valid one.

- **First start, for (i), (ii) and (iii)(I).** A woman is married under section 7703(a) and files a return of her own. Her daughter of five, who is her qualifying child, lives with her in Ohio all year. July 1 is the first day on which she and her husband no longer have the same principal place of abode, and it stays so. They have no decree, instrument or agreement. (I) holds and (II) fails. Subparagraph (B) applies: she is not treated as married.
- **Second start, for (iii)(II).** The same, but that first day is October 1, the two have a written separation agreement with each other, and at the end of the year they are not members of the same household. (I) fails and (II) holds. (B) applies.

In each row everything else is as in its start. Where (B) does not apply, she is treated as married; only in the first row she is not married anyway.

| Border | Just inside: (B) applies | Just outside: (B) does not apply |
|---|---|---|
| (i), married under section 7703(a) | the first start | in October a court separates the two by a decree of separate maintenance, and it is assumed that section 7703(a) then does not consider her married |
| (i), no joint return | the first start; also if the two filed a joint return for 2025, or if she files no return at all for 2026 | she and her husband file a joint return for the year |
| (ii), a qualifying child of the individual | no daughter; her nephew of five lives with her all year and is her qualifying child; the text asks for no number of the child | no daughter; the nephew and his mother live with her all year, and he is the qualifying child of his mother and not of her. Or no child but her son of 30, who is no qualifying child |
| (ii), more than one-half of the year | the year is 2028, which has 366 days, and July 1, 2028, is the first day apart; the daughter lives with her on 184 days | the same on 183 days, exactly one-half; (ii) fails whether or not the daughter is then her qualifying child |
| (iii)(I), where the last 6 months begin | the first day apart is July 1, as in the first start, or June 30; a count of whole months gives 6 | the first day apart is July 2; a count of whole months gives 5 |
| (iii)(I), the same principal place of abode | the husband has one of his own from July 1 on, but in August he spends some nights at hers | the husband works in another country from June on, but the two keep the same principal place of abode |
| (iii)(I), where the 6 months end | from January 1, 2027, on the two have the same principal place of abode again | they have it again from December 31, 2026, on. Or they are apart from January to June only |
| (iii)(II), a document that section 121(d)(3)(C) lists | the second start; or, in place of the agreement, a decree not described in clause (i) that requires one of the two, whichever it is, to make payments for the support of the other | the two agreed to separate, but only by word of mouth, and they have no document |
| (iii)(II), a decree of divorce does not count | the two divorced years ago and have married each other again; beside the old decree of divorce they have a new written separation agreement, or a written instrument incident to that decree which still holds | the same, but the old decree is their only document |
| (iii)(II), has a document | the two sign the agreement on December 31, 2026, and no court approves it | the two signed it in 2024 and cancelled it in 2025 |
| (iii)(II), with respect to the individual’s spouse | the second start | her only document is a written separation agreement with a former husband |
| (iii)(II), not the same household by the end of the year | the two have one home and one household until December 30; December 31, 2026, is the first day on which they are no longer members of the same household, also if they are again from January 1, 2027, on | that first day is January 1, 2027. Or they have two homes and two households from March to October and one of each again from November on |

If (I) and (II) both hold, as in the first start plus a written separation agreement with her husband and separate households at the end of the year, (B) applies too. If the taxable year is not the calendar year, the dates move with it: for one that ends on June 30, 2027, (I) holds if the first day apart is January 1, 2027, and fails if it is January 2.

## `us/statute/26/32/c/1`

SHA-256 of the text: `46ba9c669dc3047cfd66ed199541b5ee5637b940162262e9f8b0a41cff519105`

### (c)(1)(A)(ii), an individual without a qualifying child: characters 209–212

Reader: GPT-6 Codex, December 27, 2026 (UTC). Finding: Section 32(c)(1)(A)(ii) joins (I), (II) and (III) through “if—”. Under (II), the individual or, if married, the spouse must individually satisfy both printed age limits before the taxable year closes.

**Phrase:** `if—`. These words stand only once in the text. Reading: `joint_condition`, effect `raises`.

**Place** (characters 0–712):

~~~text
(A) In general The term “eligible individual” means—
(i) any individual who has a qualifying child for the taxable year, or
(ii) any other individual who does not have a qualifying child for the taxable year, if—
(I) such individual’s principal place of abode is in the United States for more than one-half of such taxable year,
(II) such individual (or, if the individual is married, either the individual or the individual’s spouse) has attained age 25 but not attained age 65 before the close of the taxable year, and
(III) such individual is not a dependent for whom a deduction is allowable under section 151 to another taxpayer for any taxable year beginning in the same calendar year as such taxable year.
~~~

**Why the reading is right.** Subparagraph (A) defines the term “eligible individual” in two ways, joined by “or”. Item (i) is an individual who has a qualifying child. Item (ii) is any other individual, and its opening says who that is: one “who does not have a qualifying child for the taxable year”. Then it ends in “if—”. The conditions are the three items below, and “and” before (III) joins them all. So “if—” stands for the three items together, and it adds nothing to them. The phrase has no words that a fact could share.

**Facts that the operand words name.**

- `taxpayer` or `individual` with `age`, `at`, `close` or `end`, `taxable` and `year`: the individual’s own age at the close of the taxable year (item (II)).
- `taxpayer` or `individual` with `attained`, `age`, `before`, `close`, `taxable` and `year`: the same age, or a yes or no that says that the individual has attained a printed age before the close of the taxable year, on whatever day before it. The yes that brings the individual into item (II) is the one on the first printed age.

The home in item (I) and the age of the spouse in item (II) have no operand words. The spouse is an alternative of its own, and the reviewer checks it separately. Being a dependent in item (III) has none, because it takes the individual out.

**Not examined.**

- Whether the individual has a qualifying child for the taxable year is for the module to establish.
- Where the principal place of abode is and for how much of the taxable year, and what subsection (c)(4) adds for a member of the Armed Forces, is for the module to establish.
- Whether the individual is a dependent for whom a deduction is allowable under section 151 to another taxpayer is for the module to establish.
- Whether the individual is married, and what the age of the spouse adds under item (II), is for the module to establish.
- What subsection (n) changes in the printed ages for some taxable years is for the module to establish.
- Whom subparagraphs (B), (C) and (D) take out of the term, what subparagraph (E) asks for, and which numbers subsection (m) counts for it, is for the module to establish.
- Which age an individual has attained by the close of the taxable year if the birthday is the next day is for the module to establish.
- The pair does not establish that every required condition is implemented or that alternatives are joined correctly.

**The reviewer must verify,** besides the general rule above.

- The words before “if—” name whom item (ii) is about, an individual who does not have a qualifying child for the taxable year. They state no other condition.
- Items (I), (II) and (III) are joined by “and”, and no other condition stands between the opening and item (I) or after item (III).
- Item (ii) is one of two ways, joined by “or”: an individual who has a qualifying child meets item (i) and needs none of items (I) to (III).
- Verify that the matched fact is the individual’s own age at the close of the taxable year, for item (II), or says that the individual has attained a printed age before that time. Reject the age of the spouse, of a child, of another taxpayer or of anybody else, and an age in another year, as evidence of it.
- If the matched fact is answered by yes or no, verify that it is true whenever the individual has attained the printed age that it names before the close of the taxable year, on the last day too, and only then. The yes that brings the individual into item (II) is the one on the first printed age. Reject for this a fact with an earlier or a later cutoff, one that answers for both printed ages at once, because each needs cases of its own, and one whose yes takes the individual out, such as one that says that the individual is under age 25 or has attained age 65.
- A higher age helps the result only below the second printed age. Verify both printed ages with separate cases. One and the same person has to meet both.
- Verify the alternative in item (II) that rests on the spouse separately, with cases of its own: if the individual is married, the age of the spouse alone is enough. It never counts for an individual who is not married.
- Verify that item (III) fails exactly if both hold: the individual is a dependent of another taxpayer, and a deduction for the individual under section 151 is allowable to that taxpayer for any taxable year beginning in the same calendar year as the taxable year of the individual, for example on July 1 of that year. It is enough that the deduction is allowable; whether the other taxpayer claimed it does not matter.
- Verify that (E) asks for both numbers: the individual’s own under (i) and, if the individual is married, the spouse’s under (ii). Each one missing alone bars the credit.
- Verify that the spouse’s number under (E)(ii) is asked for only if the individual is married.
- Verify that (E) bars nobody for being married. Whether a married individual needs a joint return, and who counts as living apart, stands in subsection (d) and not in this paragraph.
- Verify that (E) does not ask for the number of a child.
- Verify separate cases in which each required condition alone fails and each alternative alone succeeds, and a case for the condition in the opening itself.

**Cases, each with the result from the law.** The taxable year is the calendar year 2026, if a case names no other, and none of subparagraphs (B), (C) and (D) applies. What other provisions decide is assumed here and not shown: who is whose qualifying child under subsection (c)(3), who is whose dependent, whether a deduction is allowable under section 151, who is married, and whether a joint return is a valid one.

The start: A man of 40 is not married and has no qualifying child. His principal place of abode is in Ohio all year. He is nobody’s dependent. He is an eligible individual under item (ii). In each row everything else is as in the start.

| Border | Just inside: eligible individual under item (ii) | Just outside: not an eligible individual |
|---|---|---|
| (I), more than one-half of the year | the year is 2028, which has 366 days, and his principal place of abode is in the United States on 184 of them | the same on 183 days, exactly one-half |
| (I), principal place of abode | he works abroad for seven months, but his principal place of abode stays in Ohio | he works in Ohio on 200 days, but his principal place of abode is in Canada all year |
| (II), has attained age 25 | he turns 25 on December 31, 2026, or on December 29 | he turns 25 on January 2, 2027 |
| (II), has not attained age 65 | he turns 65 on January 2, 2027 | he turns 65 on December 31, 2026 |
| (II), the age of the spouse | he is 24 at the close of the year and married; his wife turns 25 on December 31, 2026, or she turns 65 on January 2, 2027 | he is 24 at the close of the year and married; his wife turns 25 on January 2, 2027, or she turns 65 on December 31, 2026 |
| (II), one person meets both ages | he is married; one of the two is 40 and the other 70, whichever of them he is | he is married; one of the two is 24 and the other 70, whichever of them he is |
| (II), the spouse counts only in a marriage | he is 24 and married, and his wife is 30; or he is 70 and married, and his wife is 40 | he is 24 and lives with a partner of 30 to whom he is not married. Or he is 70 and legally separated by a decree of separate maintenance from a wife of 40, and it is assumed that section 7703(a) then does not consider him married |
| (III), a deduction is allowable | he is the dependent of his brother, but no deduction for him is allowable to anybody | he is the dependent of his brother, and a deduction for him under section 151 is allowable to the brother for 2026, whether the brother claims it or not |
| (III), a taxable year beginning in the same calendar year | he is the dependent of another taxpayer, and the deduction for him is allowable for that taxpayer’s taxable year beginning December 1, 2025, or for the one beginning January 1, 2027, and for none beginning in 2026 | he is the dependent of another taxpayer, and the deduction for him under section 151 is allowable for that taxpayer’s taxable year beginning July 1, 2026; or for the one beginning December 1, 2026 |

The border of the opening leads to item (i). With a son of 30 who is no qualifying child he still has none, and item (ii) is about him as in the start. If he has a qualifying child, item (ii) is not about him. He is an eligible individual all the same, also if he is 24 or his brother’s dependent as above.

In the two cases that fail (I) he is no member of the Armed Forces. In the cases with a wife, items (I) and (III) hold for her too. For a taxable year that ends on June 30, 2027, that day is the close: he is inside if he turns 25 on it and outside if he does on July 2. No case has a birthday on the first day after the taxable year: January 1, 2027, or July 1, 2027, for the year that ends on June 30. The text doesn’t say whether a person attains an age on the birthday or on the day before, and for a birthday on the first day after the taxable year it would matter here. With a birthday on December 31 the age is attained before the close of the year either way, and with one on January 2 after it.

**Cases for subparagraph (E),** which asks for the identification numbers. Each person here is an eligible individual under subparagraph (A). The question is only whether (E) bars the credit; whether anything else does is not asked. A number counts as given if it is included on the return for the taxable year and is one that subsection (m) counts.

| Border | Barred by (E) | Not barred by (E) |
|---|---|---|
| (i), the individual’s own number | a man who is not married has a number, but leaves it off the return. Or a married couple files a joint return with her number and without his | he gives it |
| (ii), the spouse’s number | a married couple files a joint return with his number and without hers | the same couple gives both numbers, also if the number of their qualifying child is missing |
| (ii), only if the individual is married | the same couple without her number | a man who is not married gives his own number, and the return has no number of a spouse |

A separated mother supplies her own number and needs no number for her husband under (E). She is married under section 7703(a). During all of the last 6 months of the year she and her husband have separate principal places of abode. She files no joint return, but a return of her own with her own number and without his. Her child, who is her qualifying child, lives with her all year, so that she meets (A)(i). Subsection (d)(2)(B) does not treat her as married.

Under (E), every eligible individual must include their own qualifying identification number. An individual who is treated as married under subsection (d)(2) must also include the spouse’s qualifying number, whether filing jointly or separately. Among those who are married under section 7703(a), only a spouse who satisfies all of (d)(2)(B) is treated as unmarried and needs only their own number. An individual who is treated as married and files separately without the spouse’s number fails (E)’s identification requirement and independently fails the joint-return requirement in (d)(1).

## `us/statute/26/32/l`

SHA-256 of the text: `85a126bd8ef3031739a0e8aaebc73cd5d5ebdec975b058c8d0d23a5efec359c8`

### (l)(4), three sections of the National Housing Act: characters 174–234

Reader: GPT-6 Codex, December 27, 2026 (UTC). Finding: Section 32(l)(4) names sections 221(d)(3), 235 and 236 of the National Housing Act. The numbers identify statutory places and supply no amount, threshold or duration.

**Phrase:** `sections 221(d)(3), 235, and 236 of the National Housing Act`. These words stand only once in the text. Reading: `names_a_class`.

**Place** (characters 0–521):

~~~text
For purposes of—

(1) the United States Housing Act of 1937,

(2) title V of the Housing Act of 1949,

(3) section 101 of the Housing and Urban Development Act of 1965,

(4) sections 221(d)(3), 235, and 236 of the National Housing Act, and

(5) the Food and Nutrition Act of 2008,

any refund made to an individual (or the spouse of an individual) by reason of this section shall not be treated as income (and shall not be taken into account in determining resources for the month of its receipt and the following month).
~~~

**Why the reading is right.** Subsection (l) has a list of five items, each with an Act or a part of one. For their purposes a refund made by reason of section 32 is not treated as income. Item (4) names its law by the sections: “sections 221(d)(3), 235, and 236 of the National Housing Act”. The numbers follow the word “sections” and belong to the Act named behind them. “221(d)(3)” is one place, paragraph (3) of subsection (d) of section 221. Nothing is compared with 221, 3, 235 or 236, and no amount or time is built from them. So the phrase names a group of laws. The other items have numbers of their own, a title, a section and years. They stand outside the phrase.

**Facts that the operand words name.**

- `listed` with `section` or `sections`, `national`, `housing` and `act`: the result is used for purposes of a section of the National Housing Act that item (4) lists. The fact covers all three sections.
- `221`, `d` and `3`, or `221d3`, with `235`, `236`, `national`, `housing` and `act`: the same fact, with the three sections in its name.

**Not examined.**

- Whether a result is used for purposes of one of these three sections is for the module to establish.
- The entry does not establish that the module covers all three sections, or that it leaves out the other sections of the National Housing Act.
- The other four Acts of the list, and what is left out of income and of resources, are for the module to establish.

**The reviewer must verify.**

- 221(d)(3), 235 and 236 are section numbers of one Act, which the phrase names, and nothing is compared with them, counted by them or built from them.
- “221(d)(3)” is one place: section 221, subsection (d), paragraph (3).
- The fact that the operand words name covers all three sections and no other section of the National Housing Act, and its description names the three.
- The numbers in items (1), (2), (3) and (5) stand outside the phrase, and the entry says nothing about them.
- Verify separate cases in which each of the three sections alone and each of the other four Acts alone leads to the result, and cases for another section of the National Housing Act and for a law that the list does not name.

**Cases, each with the result from the law.** The starting case: An individual gets a refund by reason of section 32. An office works out her income for purposes of section 236 of the National Housing Act. Result: the refund is not treated as income.

| What fails, everything else as above | Case | Result |
|---|---|---|
| the refund | the refund comes from taxes withheld and not from section 32 | subsection (l) says nothing about it |
| the purpose, another section of the same Act | the income is worked out for purposes of section 203 of the National Housing Act and of none of the listed laws | subsection (l) says nothing about it |
| the purpose, another law | the income is worked out for purposes of a law that the list does not name | subsection (l) says nothing about it |

| Alternative or limit, everything else as above | Case | Result |
|---|---|---|
| item (4), first section | for purposes of section 221(d)(3) of the National Housing Act | not treated as income |
| item (4), second section | for purposes of section 235 of that Act | not treated as income |
| item (4), third section | for purposes of section 236 of that Act | not treated as income |
| item (1) | for purposes of the United States Housing Act of 1937 | not treated as income |
| item (2) | for purposes of title V of the Housing Act of 1949 | not treated as income |
| item (3) | for purposes of section 101 of the Housing and Urban Development Act of 1965 | not treated as income |
| item (5) | for purposes of the Food and Nutrition Act of 2008 | not treated as income |
| the spouse | the refund is made to the spouse of the individual | not treated as income |
| resources, the month of receipt and the following month | the office looks at the resources in either of these months | not taken into account |
| resources, a later month | the office looks at the resources in the second month after the month of receipt | subsection (l) does not leave it out of the resources |

## Outside reading, December 27, 2026 (UTC)

GPT-6 Codex wrote none of the entries. It read all four versions, in the third and fourth only what was still open or had changed. For the entries that it read, the digests, positions and quoted passages matched the text each time and each phrase occurred once. In the first three readings it worked out the cases for (d)(2)(B) and (c)(1) again, in the fourth the changed ones.

**(l).** It approved the entry as written in the first reading and renewed the approval in the next two; in the third it looked only at whether the entry had changed: “I am GPT-6 (Codex), and I approve the unchanged §32(l)(4) entry as written.” Its finding stands under the heading of that place.

**(c)(1).** It asked for changes twice and approved the entry in the third reading: “I am GPT-6 (Codex), and I approve the §32(c)(1)(A)(ii) entry as written.” Its finding stands under the heading of that place. Three corrections of the text on this page are in: the birthday on the first day after the taxable year, the separated mother’s own number, and the case of the legally separated man of 70.

**(d)(2)(B).** It asked for changes three times and approved the entry in the fourth reading, without a finding: “I am GPT-6 (Codex), and I approve the §32(d)(2)(B) entry as written.” Its finding stands under the heading of that place. The last changes were these: the facts on a document are judged together, and each one by its own kind; and the example in which (I) and (II) both hold has separate households at the end of the year.

The reader didn’t verify the text of other sections beyond the paragraph of section 121, and it didn’t check the encoder’s matching of the operand words.

## For the reviewer

- Take the text from the stored row, not from this page, and run `scripts/reviewed_reading_digest.py` with it. The digest and the start have to be the ones above.
- Read each opening with everything below it, down to the end of the row, and (d)(2)(B) also with (d)(1) and (d)(2)(A), which it serves.
- Compare the operand words with the names of the facts in the module that will use the entry. Each group has to name the fact given here and no other fact.
- Check that the module has cases of its own for every item below an opening, on both sides of each border. The entry speaks only for the opening.
- Then write your name into `reviewer` and the day into `reviewed_at` in the lines that you approve, and your finding for each place into this page.
