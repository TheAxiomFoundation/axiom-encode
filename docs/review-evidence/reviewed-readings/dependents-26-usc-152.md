# Openings of 26 USC 152 that end in “if—”, and “1 or both” parents

Written on 2026-12-26 by Claude Opus 5.6, the author of the eight entries. A second reader has read them (see “Second reading”), but it is the same model as the author. An outside reader, GPT-6 Codex, read the first version and asked for changes; the second version, of December 27, 2026 (UTC), has them (see “Outside reading”). A further run of the author’s model checked that version (see “Check of the second version”). GPT-6 Codex read it again and asked for the changes that this third version has (see “Second outside reading”). It read the third version too and approved all eight entries on December 27, 2026 (UTC) (see “Third outside reading”). In the list, `reviewer` names it and `reviewed_at` gives that day.

The text is the stored text of 26 U.S.C. 152(b), (d) and (e) from the Office of the Law Revision Counsel, current through Public Law 119-162 except Public Law 119-155, corpus version `2026-12-26-usc-119-162-sections-24-32-152-title-26`. The provisions file has the SHA-256 `e5f9421d86966d6176561663cc30bdc3a90ebd352c8e5dfd2ab4983472651e6a`, as its lock in the corpus repository says. Offsets count characters from zero in the stripped text of the subsection and exclude the end.

## Two readings

**`joint_condition`, seven places.** Each of these openings ends in “if—”. Six of them state the result first; in (e)(1) the result follows the list. What follows “if” isn’t on that line: it is the list of items below. The check asks each opening for a pair of cases that switch one fact whose name shares words with the condition, and “if—” has no words to share ([#2142](https://github.com/TheAxiomFoundation/axiom-encode/issues/2142)). The entry asks for the pair that fits a list. In one case every fact that the operand words name is absent. In the other at least one that the result reads is present. **Several named facts may change together between the two cases.** Facts that they name don’t have to be tried one at a time, and in (e)(2) they can’t be: with the signature and the attachment as two facts, the result only comes when both hold. Nothing else differs, and the result follows the facts. The pair says nothing on a single item. So each opening below has a list of cases in which one condition fails alone, where that is possible, and one alternative holds alone.

**`names_a_class`, one place.** The “1” of “1 or both of the child’s parents” belongs to a group of persons. The entry takes it off the list of amounts that need a name.

The operand words are parts of the names of facts. In the seven openings the effect is `raises`: the facts bring somebody into the rule. In (d)(4)(A) they raise the income that is left out, and the gross income goes down by it. Where a place has several groups of words, some are for a module that keeps two facts apart; a module needn’t have a fact for each group.

## `us/statute/26/152/b`

SHA-256 of the text: `fd3ad9e65a3aceeb0fa3a6e4ea8ff36579c25ad534c30cb5df0f379f5e6ac30f`

### (b)(3)(B), the exception for an adopted child: characters 878–1048

Reader: GPT-6 Codex, December 27, 2026 (UTC). Finding: The opening requires a child within subsection (f)(1)(B). Item (i) requires both shared principal abode and household membership, and item (ii) requires United States citizenship or nationality of the taxpayer.

**Phrase:** `Exception for adopted child Subparagraph (A) shall not exclude any child of a taxpayer (within the meaning of subsection (f)(1)(B)) from the definition of “dependent” if—`. These words stand only once in the subsection. Reading: `joint_condition`, effect `raises`.

**Place** (characters 874–1268):

~~~text
(B) Exception for adopted child Subparagraph (A) shall not exclude any child of a taxpayer (within the meaning of subsection (f)(1)(B)) from the definition of “dependent” if—
(i) for the taxable year of the taxpayer, the child has the same principal place of abode as the taxpayer and is a member of the taxpayer’s household, and
(ii) the taxpayer is a citizen or national of the United States.
~~~

**Why the reading is right.** Subparagraph (A) takes an individual who is no citizen or national out of the term “dependent”, unless the individual is a resident of the United States or of a neighboring country. Subparagraph (B) limits it: (A) “shall not exclude” a certain child “if—”. After “if” the opening says nothing more. The conditions are item (i), the same home and membership of the household, both for the taxable year of the taxpayer, “and” item (ii): the taxpayer, not the child, is a citizen or national of the United States. The words before “if” hold one condition of their own, a child within the meaning of subsection (f)(1)(B): one whom the taxpayer has legally adopted, or who is lawfully placed with the taxpayer for legal adoption. So the exception holds when all of these facts are present together, and no single one of them is “the” condition of the opening. The heading “Exception for adopted child” names the subparagraph. The phrase takes in the heading, because the heading and the opening stand on one line.

**Facts that the operand words name.**

- `adopted` with `placed`: the individual is adopted by the taxpayer, or lawfully placed with the taxpayer for legal adoption (opening).
- `same` with `abode`: the same principal place of abode as the taxpayer for the taxable year (item (i)).
- `member` with `household`: the individual is a member of the taxpayer’s household for the taxable year (item (i)). A module can also import this result.
- `taxpayer` with `citizen` and `national`: the taxpayer is a citizen or national of the United States (item (ii)). It is a fact about the taxpayer, not about the child.

**Not examined.**

- Who is a child within the meaning of subsection (f)(1)(B), and who is a member of the taxpayer’s household, is for the module to establish.
- What subparagraph (A) says about an individual outside the exception is for the module to establish.
- The pair does not establish that every required condition is implemented or that alternatives are joined correctly.

**The reviewer must verify.**

- The phrase is the whole opening, from the heading to “if—”, and its only condition of its own is a child within the meaning of subsection (f)(1)(B).
- Items (i) and (ii) are joined by “and”, and no other condition stands between the opening and item (i) or after item (ii).
- Each fact that the operand words name belongs to one of these items or to the opening, and its presence can only help the result, never hinder it.
- Verify separate cases in which each required condition alone fails, each alternative alone succeeds, and every condition in the opening itself is exercised.
- Verify that the citizenship or nationality fact concerns the taxpayer. Exercise legal adoption and lawful placement separately.

**Cases, each with the result from the law.** All conditions hold: A child of ten is no citizen or national of the United States and no resident of the United States or of a country contiguous to it, so subparagraph (A) would exclude the child. It lives with the taxpayer in Spain. The taxpayer has adopted the child and is a citizen. The two have the same home all year, and the child is a member of the household. Result: subparagraph (A) does not exclude the child.

| What fails, everything else as above | Case | Result |
|---|---|---|
| opening: a child of subsection (f)(1)(B) | a foster child, placed by an agency and not for adoption | excluded |
| item (i), same home | the home is the same for part of the year only | excluded |
| item (i), household | the same home, but no member of the household | excluded |
| item (ii), the taxpayer | the taxpayer is neither citizen nor national | excluded |

| Alternative or limit, everything else as above | Case | Result |
|---|---|---|
| opening: legally adopted | the adoption is final | not excluded |
| opening: lawfully placed for legal adoption | the adoption is not final yet | not excluded |
| item (ii), citizen | the taxpayer is a citizen | not excluded |
| item (ii), national | the taxpayer is a national and no citizen | not excluded |

## `us/statute/26/152/d`

SHA-256 of the text: `9ee475fd83e0dbbd43ccd724a4e27ddcc975a17413b21d8022d6772ea23d2194`

### (d)(3), the multiple support agreement: characters 1792–1795

Reader: GPT-6 Codex, December 27, 2026 (UTC). Finding: Items (A) through (D) operate together. A person contributing over half cannot belong to the group described in (B), and the remaining contributors cannot provide over half together.

**Phrase:** `if—`. This is match 1 of 3 for these words in the subsection. Reading: `joint_condition`, effect `raises`.

**Place** (characters 1588–2554):

~~~text
(3) Special rule relating to multiple support agreements For purposes of paragraph (1)(C), over one-half of the support of an individual for a calendar year shall be treated as received from the taxpayer if—
(A) no one person contributed over one-half of such support,
(B) over one-half of such support was received from 2 or more persons each of whom, but for the fact that any such person alone did not contribute over one-half of such support, would have been entitled to claim such individual as a dependent for a taxable year beginning in such calendar year,
(C) the taxpayer contributed over 10 percent of such support, and
(D) each person described in subparagraph (B) (other than the taxpayer) who contributed over 10 percent of such support files a written declaration (in such manner and form as the Secretary may by regulations prescribe) that such person will not claim such individual as a dependent for any taxable year beginning in such calendar year.
~~~

**Why the reading is right.** Paragraph (1)(C) asks that the taxpayer provides over one-half of the support. Paragraph (3) treats that as met for one member of a group that carries the support together. The opening states only this result, “shall be treated as received from the taxpayer if—”. Its conditions are items (A) to (D), and “and” before (D) joins them all: nobody alone gave over one-half, two or more persons gave it together, each of whom could otherwise have claimed the individual, the taxpayer gave more than the printed share, and the others above that share filed declarations. So “if—” stands for the four items together.

**Facts that the operand words name.**

- `no` with `person`, `over` and `half`: stated as a presence: no one person gave over one-half of the support (item (A)). A fact that says the opposite, that somebody did, has no operand words.
- `number` with `persons`, `support` and `received`: how many persons gave over one-half of the support together (item (B)).
- `number` with `eligible` and `persons`: for a module that keeps the two halves of item (B) apart: how many persons gave who would have been entitled to claim the individual.
- `eligible` with `persons`, `combined` and `support`: the other half: what these persons together gave of the support.
- `taxpayer` with `support` and `share`: the taxpayer’s share of the support (item (C)).
- `filed` with `written` and `declaration`: each other person above the printed share filed the written declaration (item (D)).

**Not examined.**

- Whether one person alone gave over one-half of the support, and whether the taxpayer gave over the printed share, is for the module to establish.
- Which persons would have been entitled to claim the individual, and which of them owe a declaration, is for the module to establish.
- The pair does not establish that every required condition is implemented or that alternatives are joined correctly.

**The reviewer must verify.**

- The words before “if—” state only the result, support treated as received from the taxpayer for paragraph (1)(C), and no condition.
- Items (A) to (D) are joined by “and”, and no other condition stands between the opening and item (A) or after item (D).
- Each fact that the operand words name belongs to one of these items or to the opening, and its presence can only help the result, never hinder it.
- Verify each of (A) to (D) separately where possible. With (A) satisfied, fewer than two otherwise eligible contributors cannot together provide over one-half. Verify that (D) covers each person described in (B), other than the taxpayer, who contributed over 10 percent.

**Cases, each with the result from the law.** All conditions hold: Two brothers and the taxpayer support their mother. One brother gives 40 percent, the other 30 and the taxpayer 30. Each of the three could have claimed her but for giving no more than half. Both brothers have filed the declaration. Result: over one-half of the support is treated as received from the taxpayer.

| What fails, everything else as above | Case | Result |
|---|---|---|
| item (A) | one brother gives 55 percent, the other 15 and the taxpayer 30 | not treated so |
| item (B), only one person who could have claimed her | only the taxpayer, who gives 40 percent, could have claimed her; two neighbors give 30 percent each | not treated so |
| item (B), two or more persons, but not over one-half together | the taxpayer and one brother give 25 percent each; a neighbor who could not have claimed her gives 50 | not treated so |
| item (C) | the taxpayer gives exactly the printed share, the brothers 45 percent each | not treated so |
| item (D) | one brother has filed no declaration | not treated so |

Item (A) can’t fail quite alone. Somebody who gives over one-half isn’t one of the persons in item (B), who would have been entitled but for giving no more, and the others together give less than one-half. So item (B) fails too. In the first case the result is right for both reasons.

“Two or more persons” can’t fail quite alone either. If only one person could have claimed her, that person either gives over one-half, and then item (A) fails, or doesn’t, and then the other half of item (B) fails too.

### (d)(4)(A), income from a sheltered workshop: characters 2912–2915

Reader: GPT-6 Codex, December 27, 2026 (UTC). Finding: The opening identifies the disability, services and sheltered workshop. Items (i) and (ii) jointly establish the medical-care conditions for the exclusion.

**Phrase:** `if—`. This is match 2 of 3 for these words in the subsection. Reading: `joint_condition`, effect `raises`.

**Place** (characters 2618–3138):

~~~text
(A) In general For purposes of paragraph (1)(B), the gross income of an individual who is permanently and totally disabled (as defined in section 22(e)(3)) at any time during the taxable year shall not include income attributable to services performed by the individual at a sheltered workshop if—
(i) the availability of medical care at such workshop is the principal reason for the individual’s presence there, and
(ii) the income arises solely from activities at such workshop which are incident to such medical care.
~~~

**Why the reading is right.** The opening leaves certain income out of the gross income that paragraph (1)(B) tests. It names whose income (an individual who is permanently and totally disabled at any time during the taxable year) and which income (from services at a sheltered workshop). Then it ends in “if—”. The conditions are item (i), the availability of medical care at the workshop is the principal reason for the presence there, “and” item (ii), the income arises solely from activities incident to that care. Both have to hold.

**Facts that the operand words name.**

- `medical` with `care`, `principal` and `reason`: the availability of medical care at the workshop is the principal reason for the presence there (item (i)).
- `solely` with `incident`, `medical` and `care`: the income arises solely from activities at the workshop that are incident to that medical care (item (ii)).

**Not examined.**

- Whether the individual is permanently and totally disabled, and whether the place is a sheltered workshop under subparagraph (B), is for the module to establish.
- How much income comes from the services at the workshop is for the module to establish.
- The pair does not establish that every required condition is implemented or that alternatives are joined correctly.

**The reviewer must verify.**

- Verify that the individual was permanently and totally disabled within section 22(e)(3) at some time during the taxable year and that the income is attributable to services that individual performed at a sheltered workshop described in (B).
- Items (i) and (ii) are joined by “and”, and no other condition stands between the opening and item (i) or after item (ii).
- Each fact that the operand words name belongs to one of these items or to the opening, and its presence can only help the result, never hinder it.
- For positive, otherwise includible earnings, the exclusion raises the amount left out and lowers counted gross income. Verify which result the module exposes.
- Verify separate cases in which each required condition alone fails, each alternative alone succeeds, and every condition in the opening itself is exercised.

**Cases, each with the result from the law.** All conditions hold: A man is permanently and totally disabled. He works at a school that a State operates and that gives special instruction to alleviate his disability. He is there mainly because medical care is available, and all his income there comes from activities incident to that care. Result: this income is excluded from his gross income for paragraph (1)(B).

| What fails, everything else as above | Case | Result |
|---|---|---|
| opening: the disability | he is not permanently and totally disabled at any time in the year | not excluded under (d)(4)(A) |
| opening: services that he performs | the income is an allowance for taking part in the treatment, and not for services | not excluded under (d)(4)(A) |
| opening: a sheltered workshop, (B)(i) | the school provides neither special instruction nor training designed to alleviate his disability | not excluded under (d)(4)(A) |
| opening: a sheltered workshop, (B)(ii) | the school is operated by a private business that is neither an exempt organization described in section 501(c)(3) nor any listed governmental operator | not excluded under (d)(4)(A) |
| item (i) | medical care is available, but it is not the principal reason why he is there | not excluded under (d)(4)(A) |
| item (ii) | the income tested is one single payment for two activities at the school, and only one of them is incident to the care | not excluded under (d)(4)(A) |

“Not excluded under (d)(4)(A)” says that this rule doesn’t take the income out. Whether it is gross income at all, for example the allowance in the second case, is for other provisions.

### (d)(5)(B), the term “alimony or separate maintenance payment”: characters 4167–4170

Reader: GPT-6 Codex, December 27, 2026 (UTC). Finding: The opening requires cash. Items (i) through (iii) govern receipt under an instrument, the conditional household restriction and both prohibitions on liability after death.

**Phrase:** `if—`. This is match 3 of 3 for these words in the subsection. Reading: `joint_condition`, effect `raises`.

**Place** (characters 4012–4800):

~~~text
(B) Alimony or separate maintenance payment For purposes of subparagraph (A), the term “alimony or separate maintenance payment” means any payment in cash if—
(i) such payment is received by (or on behalf of) a spouse under a divorce or separation instrument (as defined in section 121(d)(3)(C)),
(ii) in the case of an individual legally separated from the individual’s spouse under a decree of divorce or of separate maintenance, the payee spouse and the payor spouse are not members of the same household at the time such payment is made, and
(iii) there is no liability to make any such payment for any period after the death of the payee spouse and there is no liability to make any payment (in cash or property) as a substitute for such payments after the death of the payee spouse.
~~~

**Why the reading is right.** The subparagraph defines a term: “any payment in cash if—”, followed by three items joined by “and”. A payment is one within the term when it is in cash and all three items hold: it is received by or on behalf of a spouse under a divorce or separation instrument, spouses who are legally separated under a decree don’t share a household when the payment is made, and two liabilities are missing. Nobody has to go on making such payments after the death of the payee spouse, and nobody has to make any payment, in cash or property, as a substitute for them. “If—” adds nothing to the items. The items (ii) and (iii) are worded as an absence, so the facts behind them take the payment out of the term. The operand words name only the facts that bring a payment into it, item (i) with the cash of the opening.

**Facts that the operand words name.**

- `received` with `cash` and `instrument`: the payment is in cash and is received under a divorce or separation instrument (opening and item (i)).
- `received` with `spouse` and `instrument`: for a module that keeps the cash apart: the payment is received by or on behalf of a spouse under such an instrument (item (i)).

**Not examined.**

- Whether separated spouses share a household, and whether a liability goes on after the death of the payee spouse, is for the module to establish.
- What the term leads to under subparagraph (A) is for the module to establish.
- The pair does not establish that every required condition is implemented or that alternatives are joined correctly.

**The reviewer must verify.**

- The words before “if—” define a term, and their only condition of their own is a payment in cash.
- Items (i) to (iii) are joined by “and”, and no other condition stands between the opening and item (i) or after item (iii).
- Each fact that the operand words name belongs to one of these items or to the opening, and its presence can only help the result, never hinder it.
- Verify receipt by or on behalf of a spouse under a divorce or separation instrument, the conditional household test at payment, and both prohibitions on post-death liability.
- Verify separate cases in which each required condition alone fails, each alternative alone succeeds, and every condition in the opening itself is exercised.

**Cases, each with the result from the law.** All conditions hold: The payor pays cash to a former spouse under a divorce instrument. The two are divorced by a decree and live in two households. Nothing is owed after the death of the payee spouse. Result: the payment is within the term.

| What fails, everything else as above | Case | Result |
|---|---|---|
| opening: cash | the spouse gets goods instead of cash | outside the term |
| item (i), the recipient | the cash goes to somebody else, and not on behalf of the spouse | outside the term |
| item (i), the instrument | the spouse gets the cash as a gift and not under the instrument | outside the term |
| item (ii) | the two still share a household when the payment is made | outside the term |
| item (iii), such payments | the payments have to go on after the death of the payee spouse | outside the term |
| item (iii), a substitute | the payments end with the death, but property has to be handed over in their place | outside the term |

| Alternative or limit, everything else as above | Case | Result |
|---|---|---|
| item (i), by the spouse | the spouse gets the cash | within the term |
| item (i), on behalf of the spouse | the cash goes to the spouse’s landlord on behalf of the spouse, and pays the spouse’s rent | within the term |
| item (ii) asks nothing without a decree | the two share a household and are separated by a written agreement, not by a decree | within the term |

## `us/statute/26/152/e`

SHA-256 of the text: `edc1c36090d27a44b3d2bcdba6f47259676000657c0245741df78159fd42415a`

### (e)(1), the rule for separated parents: characters 15–78

Reader: GPT-6 Codex, December 27, 2026 (UTC). Finding: Items (A) and (B) require parental support and custody above their respective half-year or half-support thresholds. The separation alternatives, final requirement of paragraph (2) or (3), and rules of paragraphs (5) and (6) retain their separate operation.

**Phrase:** `Notwithstanding subsection (c)(1)(B), (c)(4), or (d)(1)(C), if—`. These words stand only once in the subsection. Reading: `joint_condition`, effect `raises`.

**Place** (characters 0–735):

~~~text
(1) In general Notwithstanding subsection (c)(1)(B), (c)(4), or (d)(1)(C), if—
(A) a child receives over one-half of the child’s support during the calendar year from the child’s parents—
(i) who are divorced or legally separated under a decree of divorce or separate maintenance,
(ii) who are separated under a written separation agreement, or
(iii) who live apart at all times during the last 6 months of the calendar year, and—
(B) such child is in the custody of 1 or both of the child’s parents for more than one-half of the calendar year, such child shall be treated as being the qualifying child or qualifying relative of the noncustodial parent for a calendar year if the requirements described in paragraph (2) or (3) are met.
~~~

**Why the reading is right.** “Notwithstanding subsection (c)(1)(B), (c)(4), or (d)(1)(C)” sets three tests aside for this rule: the home of a qualifying child, the tie-break between taxpayers, and the support that the taxpayer provides. It says what gives way, not when. “If—” then opens items (A) and (B), joined by “and”: over one-half of the support comes from the parents, who are divorced, separated by agreement or living apart (one of (i) to (iii), joined by “or”), and one or both parents have custody for more than one-half of the year. The result follows in the same sentence, after item (B), with a last condition of its own, “if the requirements described in paragraph (2) or (3) are met”. That condition stands outside the phrase, and the entry leaves it as it is. Paragraph (5), on multiple support agreements, and paragraph (6), on support from the new spouse of a parent, stay in force beside paragraph (1).

**Facts that the operand words name.**

- `support` with `received` and `parents`: the support that the child received from the parents (item (A)).
- `share` with `custody`, `both` and `parents`: the share of the year in the custody of one or both parents together, not that of one parent (item (B)).
- `divorced` with `decree`: the parents are divorced under a decree (item (A)(i)).
- `legally` with `separated` and `decree`: for a module that keeps the two apart: the parents are legally separated under a decree (item (A)(i)).
- `separated` with `agreement`: the parents are separated under a written separation agreement (item (A)(ii)).
- `last` with `months` and `apart`: for how many of the last months of the year, up to its end, the parents lived apart (item (A)(iii)).

**Not examined.**

- What follows for the tests of subsections (c)(1)(B), (c)(4) and (d)(1)(C) is for the module to establish.
- Whether the requirements described in paragraph (2) or (3) are met is for the module to establish.
- The exception in paragraph (5) and the rule in paragraph (6) on support from the new spouse of a parent are for the module to establish.
- The pair does not establish that every required condition is implemented or that alternatives are joined correctly.

**The reviewer must verify.**

- “Notwithstanding” names three tests that give way to paragraph (1) and states no condition.
- Items (A) and (B) must both hold. Within (A), divorce or legal separation under a decree, separation under a written agreement, and living apart throughout the last six months are alternatives. The final condition separately requires paragraph (2) or (3).
- Each fact that the operand words name belongs to one of these items or to the opening, and its presence can only help the result, never hinder it.
- Verify separate cases in which each required condition alone fails, each alternative alone succeeds, and every condition in the opening itself is exercised.

**Cases, each with the result from the law.** All conditions hold: The parents are divorced by a decree and give all the support of their child. The child is with the mother for 80 percent of the year and with the father for 20. The mother has signed the declaration of paragraph (2), and the father has attached it to his return. Result: the child is treated as the father’s qualifying child or qualifying relative, if the tests that paragraph (1) does not set aside are met too.

| What fails, everything else as above | Case | Result |
|---|---|---|
| item (A), the support | the parents give exactly one-half | not so treated |
| item (A), none of (i) to (iii) | no decree, no written agreement, and the parents live together | not so treated |
| item (B), the custody | the parents have the child for exactly one-half of the year | not so treated |
| the last condition | the requirements of neither paragraph (2) nor (3) are met | not so treated |

| Alternative or limit, everything else as above | Case | Result |
|---|---|---|
| item (A)(i), divorced | a decree of divorce; no decree of separate maintenance, no written agreement, and not a month apart | so treated |
| item (A)(i), legally separated | a decree of separate maintenance; no divorce, no written agreement, and not a month apart | so treated |
| item (A)(ii) | a written separation agreement, no decree, and not a month apart | so treated |
| item (A)(iii) | no decree and no agreement, but apart for the whole of the last 6 months | so treated |
| item (A)(iii), the months | no decree and no agreement, and apart for the last 5 months only, or from January to June and together since | not so treated |
| item (B), one parent | with the mother for 51 percent of the year, never with the father, the rest with a grandmother | so treated |
| item (B), both parents | 40 percent of the year with the mother, 20 with the father, at different times, the rest with a grandmother | so treated |
| item (B), time with both at once | 40 percent of the year with the mother and 20 with the father, 10 of them with both at once: exactly one-half | not so treated |
| paragraph (2) | the signed and attached declaration, and no instrument from before 1985 | so treated |
| paragraph (3) | no declaration, but a decree that meets paragraph (3)(A)(i) and is a qualified pre-1985 instrument under (3)(B), and the father, who is the noncustodial parent, provides the printed amount for the support of the child | so treated |
| opening: the tests that give way | the child has its home with the father for 20 percent of the year only, and he gives less than one-half of the support | so treated |
| opening: subsection (c)(4) gives way | Assume another taxpayer would otherwise prevail under subsection (c)(4). The requirements of paragraph (1) are satisfied. | The child is treated as the noncustodial parent’s qualifying child or qualifying relative for the purposes stated in paragraph (1). |
| paragraph (5), which stays in force | over one-half of the support is treated as received from a taxpayer under subsection (d)(3) | paragraph (1) does not apply |
| paragraph (6), which stays in force | the father has married again. The parents give 45 percent of the support and his new spouse 10; the rest comes from a grandmother | the 10 percent count as received from him, 55 percent in all: so treated |

### (e)(1)(B), “1 or both” parents: characters 467–476

Reader: GPT-6 Codex, December 27, 2026 (UTC). Finding: “1 or both” identifies whose custody counts. The separate duration requirement counts overlapping parental custody once and requires more than half the calendar year.

**Phrase:** `1 or both`. These words stand only once in the subsection. Reading: `names_a_class`.

**Place** (characters 431–735):

~~~text
(B) such child is in the custody of 1 or both of the child’s parents for more than one-half of the calendar year, such child shall be treated as being the qualifying child or qualifying relative of the noncustodial parent for a calendar year if the requirements described in paragraph (2) or (3) are met.
~~~

**Why the reading is right.** “In the custody of 1 or both of the child’s parents” says whose custody counts: that of either parent, or of the two together. It takes in every way in which the parents can have custody and leaves out custody by anybody else. So it names a class of persons. Nothing is compared with the 1, and no amount is built from it. The quantity in item (B) is the time, “more than one-half of the calendar year”.

**Facts that the operand words name.**

- `custody`, `one`, `or`, `both`, `parents`: the share of the calendar year in which the child is in the custody of one or both parents.

**Not examined.**

- How the time in the custody of either parent adds up to a share of the calendar year is for the module to establish.

**The reviewer must verify.**

- In item (B) “1 or both” belongs to “of the child’s parents” and counts neither time, nor money, nor children.
- The only quantity that item (B) sets is “more than one-half of the calendar year”, which stands outside the phrase.
- Verify that the matched fact concerns parental custody. Reject a fact measuring support as evidence of custody. Check custody by either parent alone, successive custody by the parents, and overlapping custody counted once.

### (e)(2), the release by the custodial parent: characters 741–936

Reader: GPT-6 Codex, December 27, 2026 (UTC). Finding: The custodial parent must sign the prescribed declaration, and the noncustodial parent must attach it to the specified return. Both conditions are required.

**Phrase:** `Exception where custodial parent releases claim to exemption for the year For purposes of paragraph (1), the requirements described in this paragraph are met with respect to any calendar year if—`. These words stand only once in the subsection. Reading: `joint_condition`, effect `raises`.

**Place** (characters 737–1343):

~~~text
(2) Exception where custodial parent releases claim to exemption for the year For purposes of paragraph (1), the requirements described in this paragraph are met with respect to any calendar year if—
(A) the custodial parent signs a written declaration (in such manner and form as the Secretary may by regulations prescribe) that such custodial parent will not claim such child as a dependent for any taxable year beginning in such calendar year, and
(B) the noncustodial parent attaches such written declaration to the noncustodial parent’s return for the taxable year beginning during such calendar year.
~~~

**Why the reading is right.** Paragraph (1) asks that the requirements of paragraph (2) or (3) are met. The opening of (2) says when its own requirements are met and ends in “if—”. The conditions are item (A), the custodial parent signs the declaration, “and” item (B), the noncustodial parent attaches it to the return. Both have to hold. “Exception” stands in the heading only. It says what the paragraph is, the case of a release, and adds no condition that items (A) and (B) don’t state. The phrase takes in the heading, because the heading and the opening stand on one line.

**Facts that the operand words name.**

- `custodial` with `signed` and `declaration`: the custodial parent signed the written declaration (item (A)).
- `noncustodial` with `attached`, `declaration` and `return`: the noncustodial parent attached the declaration to the return (item (B)).

**Not examined.**

- What a declaration must say, and in which manner and form, is for the module to establish.
- Who is the custodial parent and who the noncustodial parent, under paragraph (4), is for the module to establish.
- The pair does not establish that every required condition is implemented or that alternatives are joined correctly.

**The reviewer must verify.**

- Items (A) and (B) are joined by “and”, and no other condition stands between the opening and item (A) or after item (B).
- Each fact that the operand words name belongs to one of these items or to the opening, and its presence can only help the result, never hinder it.
- Verify separate cases in which each required condition alone fails, each alternative alone succeeds, and every condition in the opening itself is exercised.

**Cases, each with the result from the law.** All conditions hold: The mother is the custodial parent and has signed the written declaration. The father has attached it to his return for the year. Result: the requirements of paragraph (2) are met.

| What fails, everything else as above | Case | Result |
|---|---|---|
| item (A) | the declaration is attached, but the mother has not signed it | not met |
| item (B) | the mother has signed it, but the father has not attached it | not met |

### (e)(3)(A), old instruments: characters 1525–1528

Reader: GPT-6 Codex, December 27, 2026 (UTC). Finding: The applicable qualified instrument must provide the noncustodial parent’s entitlement to the deduction, and that parent must provide at least $600 of support. Subparagraph (B) separately requires the provision to have been present on January 1, 1985.

**Phrase:** `if—`. This is match 3 of 3 for these words in the subsection. Reading: `joint_condition`, effect `raises`.

**Place** (characters 1345–2092):

~~~text
(3) Exception for certain pre-1985 instruments
(A) In general For purposes of paragraph (1), the requirements described in this paragraph are met with respect to any calendar year if—
(i) a qualified pre-1985 instrument between the parents applicable to the taxable year beginning in such calendar year provides that the noncustodial parent shall be entitled to any deduction allowable under section 151 for such child, and
(ii) the noncustodial parent provides at least $600 for the support of such child during such calendar year.
For purposes of this subparagraph, amounts expended for the support of a child or children shall be treated as received from the noncustodial parent to the extent that such parent provided amounts for such support.
~~~

**Why the reading is right.** This is the other way to meet paragraph (1). The opening has the same words as that of paragraph (2) and ends in “if—”. The conditions are item (i), a qualified pre-1985 instrument between the parents gives the noncustodial parent the deduction, “and” item (ii), that parent provides at least the printed amount for the support of the child. Both have to hold. The sentence after item (ii) says which amounts count toward that support. It is no further condition. The heading of paragraph (3) and the definition in subparagraph (B) stand outside the phrase.

**Facts that the operand words name.**

- `support` with `provided`, `noncustodial` and `child`: the amount that the noncustodial parent provided for the support of the child (item (ii)).
- `instrument` with `deduction` and `noncustodial`: a qualifying old instrument gives the noncustodial parent the deduction (item (i)).
- `instrument` with `applicable` and `year`: for a module that keeps it apart: the instrument applies to the taxable year in question (item (i)).

**Not examined.**

- What a qualified pre-1985 instrument is, under subparagraph (B), is for the module to establish.
- How the last sentence of subparagraph (A) counts amounts for a child or children is for the module to establish.
- The pair does not establish that every required condition is implemented or that alternatives are joined correctly.

**The reviewer must verify.**

- The words before “if—” state only the result, requirements that are met for paragraph (1), and no condition.
- Items (i) and (ii) are joined by “and”, and the sentence after item (ii) only says which amounts count.
- Each fact that the operand words name belongs to one of these items or to the opening, and its presence can only help the result, never hinder it.
- Verify separate cases in which each required condition alone fails, each alternative alone succeeds, and every condition in the opening itself is exercised.
- Verify separately that the instrument contained the deduction provision on January 1, 1985, and that it applies and grants the deduction to the noncustodial parent for the taxable year beginning in the calendar year in question.

**Cases, each with the result from the law.** All conditions hold: A divorce decree executed before January 1, 1985 contained on that date the provision that gives the noncustodial father the deduction for the child. It applies to the year. No change made on or after that date takes paragraph (3) away. He provides exactly the printed amount for the support of the child. Result: the requirements of paragraph (3) are met.

| What fails, everything else as above | Case | Result |
|---|---|---|
| item (i), the deduction | the decree does not give him the deduction | not met |
| item (i), the year | the decree gives him the deduction, but does not apply to this year | not met |
| item (i), a qualified instrument | the decree is that old, but the provision on the deduction came into it only after January 1, 1985 | not met |
| item (i), a qualified instrument | a change made on or after January 1, 1985 says expressly that paragraph (3) shall not apply to the decree | not met |
| item (ii) | he provides a cent less than the printed amount | not met |

## Second reading, 2026-12-26

Claude Opus 5.6 read the eight places in a run of its own. It wrote its own eight entries from the stored text first and then compared. It isn’t the author of these entries, but it is the same model. The list asks for a different person or model as `reviewer`, so the entries stay `pending-owner-review`. What this section says about operand words is about the first version.

- **All eight.** Citation, digest, start and phrase came out the same. The text quoted under “Place” equals the stored row. In a run of the check, each entry settled the demand on its own opening, or on its own “1”, and no other.
- **(b)(3)(B).** The conditions are the child of the opening, both halves of item (i), and item (ii), all joined by “and”. Membership of the household has no operand words and stands under “Not examined”. Subparagraph (A) with its “unless” is another clause and keeps its demand.
- **(d)(3).** Four items, all joined by “and”. The operand words name facts of (B) and (D). Item (A) is an absence and item (C) a share of the support; both stand under “Not examined”.
- **(d)(4)(A).** Two items joined by “and”. The words before “if—” say whose income and which income. The disability and the workshop stand under “Not examined”.
- **(d)(5)(B).** Three items joined by “and”, with the cash in the opening. The operand words were `received` and `cash`. The second reader added `instrument`, because item (i) asks for a payment under a divorce or separation instrument.
- **(e)(1).** Items (A) and (B) are joined by “and”, the three kinds of separation in (A) by “or”. “Notwithstanding” sets three tests aside and adds no condition. The last “if”, on paragraphs (2) and (3), stands in item (B) and keeps its demand.
- **(e)(1)(B), “1 or both”.** A group of persons. The one-half in the same item keeps its demand for a case at the exact boundary.
- **(e)(2).** Two items joined by “and”: signed by one parent, attached by the other.
- **(e)(3)(A).** Two items joined by “and”. The heading of paragraph (3), the amount in (ii) and the exception in (B)(iii) keep their demands.

## Outside reading, 2026-12-26

GPT-6 Codex wrote down the conditions of the seven openings before it opened the entries. All eight citations, digests, positions, phrases and quoted passages matched the texts. It asked for changes. This version has them, but for the words below.

- **Seven openings.** The entries now say themselves that the pair doesn’t show each condition, and they ask for separate cases. The cases stand under each opening on this page.
- **(b)(3)(B).** New reason, and words for the membership of the household. The word `national` was added to the group on the taxpayer, so that it follows item (ii).
- **(d)(3).** The groups on items (A), (B) and (C) are taken. For the number of persons and for the declaration there is also a group of words each that expresses the condition: `number`, `persons`, `support`, `received`, and `filed`, `written`, `declaration`. The law itself says “2 or more persons” and “files a written declaration”; `number` and `filed` don’t stand there in these forms. An honest name can do without the reader’s own words there, `eligible` and `required`. The earlier example no longer matches. A count of persons who have not filed a written declaration can still match, so the reviewer must check the direction and whose declarations the fact records.
- **(d)(4)(A).** The two groups on items (i) and (ii) are taken. Groups on the disability and on services at the workshop are not: both stand before “if”, and the second fits the amount of the income, which is no condition. The cases above cover both.
- **(d)(5)(B).** The group on receipt by a spouse and the new sentence for the reviewer are taken. The earlier group with `instrument` stays. A group on cash alone is not taken, because cash without the instrument isn’t enough.
- **(e)(1).** The group on a legal separation and the new sentence on the alternatives are taken. `both` and `parents` were added to the custody, and `last` to the months, because the reader showed that the shorter groups also fit the custody of one parent and any months of the year.
- **(e)(1)(B), (e)(2), (e)(3)(A).** The words are the reader’s.

## Check of the second version, 2026-12-27 (UTC)

Claude Opus 5.6 checked the second version in one more run. It had written neither version, but it is the same model as the author, so it isn’t the reviewer that the list asks for. It read the law and the outside reading first, compared every sentence of the entries with the stored text, and left the entries as they were. On this page it corrected four cases: (d)(3), one person who could have claimed; (d)(4)(A), services; (e)(1), the months apart, and the tie-break.

## Second outside reading, 2026-12-27 (UTC)

GPT-6 Codex read the second version. It found (d)(5)(B), (e)(1) and (e)(2) right as written, and the changes against its first report defensible. The word groups stay as they were. It asked for the changes below, and this version has them.

- **Entries.** Only sentences under `reviewer_must_verify` changed: one added in (b)(3)(B), (e)(1)(B) and (e)(3)(A), one replaced in (d)(3), two replaced in (d)(4)(A). These six instructions are in the reader’s words.
- **This page.** The description of the pair says that several named facts may change together. Item (A) of (d)(3) is no longer called a condition that fails alone. The workshop cases say “not excluded under (d)(4)(A)”. The case on subsection (c)(4) assumes that another taxpayer would prevail there, because that subsection isn’t among the texts read here. Some cases state facts that they had left unsaid. New are the cases on custody of both parents at once, on paragraphs (5) and (6), and on a provision that came into the decree after January 1, 1985.
- **What the words of an entry can’t do.** A group of words can’t check what a fact means or which way it points. A fact on support while somebody else has custody can still fit the words on custody, and a count of persons who have not filed can fit the words on the declaration. The sentences for the reviewer are there for that.

## Third outside reading, 2026-12-27 (UTC)

GPT-6 Codex compared all eight entries with the second version field by field, worked out the new cases again and approved the eight entries as they stand. Its finding stands under the heading of each place. It asked for two changes of wording on this page, on the word groups of (d)(3) and on the count of the six instructions. Both are made. It could not check from its files how the encoder’s check behaves. Afterwards one instruction was taken out of (e)(2), and the reader confirmed the entry without it.

## For the reviewer

- Take the text from the stored row, not from this page, and run `scripts/reviewed_reading_digest.py` with it. The digest and the start have to be the ones above.
- Read each opening with everything below it, down to the next paragraph, and with the paragraph that it serves.
- Compare the operand words with the names of the facts in the module that will use the entry. Each group has to name the fact given here and no other fact.
- Check that the module has cases of its own for every item below an opening. The entry speaks only for the opening.
- Whoever reads a later version writes the name into `reviewer`, the day into `reviewed_at`, and the finding for each place into this page.
