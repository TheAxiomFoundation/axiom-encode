# 26 USC 32(c)(1)(E)(ii): the number of the spouse on the return

One entry, for one condition. On December 28, 2026 (UTC) an independent reader, GPT-6 (Codex), read it and approved it as written. In its line `reviewer` names the reader and `reviewed_at` gives the day.

## The text

`us/statute/26/32/c/1`, SHA-256 of the text `46ba9c669dc3047cfd66ed199541b5ee5637b940162262e9f8b0a41cff519105`. The condition is characters 1859–1957, the end of the text. Offsets count characters from zero in the stripped text of the row and exclude the end.

Reader: GPT-6 (Codex), December 28, 2026 (UTC). Finding: Subparagraph (E) bars the credit whenever an eligible individual omits their own identification number or, if treated as married, omits their spouse’s identification number.

**Subparagraph (E)** stands at characters 1627–1957 and has three parts. This page quotes only the last one, which the entry is about. It names the other two by their place and by the SHA-256 of their words, without the line break at the end.

| Part | Characters | SHA-256 of the words |
|---|---|---|
| the heading and the opening | 1627–1800 | `c28ab33ed04f8afb3e276caa7aa78fc03a5e6e81d36c556db711838a384bffce` |
| (i), the individual’s own number | 1801–1858 | `7f25d46a448da04f77f469deff59807925f8c3d67db3241ef2f24ff9a1f6747e` |
| (ii), the condition | 1859–1957 | `d73ef73c8a153d4629c98967d36a8cd858afde0dcbfbe72145bcc9a5f735012d` |

~~~text
(ii) if the individual is married, the taxpayer identification number of such individual’s spouse.
~~~

The opening refuses the credit to an eligible individual whose return for the year leaves out what the two items ask.

Line (i) is no part of this condition. It asks the individual’s own number of everybody and has no “if”. It comes up below, because (E) refuses the credit for either missing number.

The words come from the Office of the Law Revision Counsel, current through Public Law 119-162 except Public Law 119-155, corpus version `2026-12-26-usc-119-162-sections-24-32-152-title-26`. The provisions file has the SHA-256 `e5f9421d86966d6176561663cc30bdc3a90ebd352c8e5dfd2ab4983472651e6a`. The other parts of section 32 on this page stand in the same file:

| Part | Row | SHA-256 of the text |
|---|---|---|
| (m), which number counts | `us/statute/26/32/m` | `565ebd974883c85adacde350051ce6639ce74d3cd6ac4ba3e4bce3c1f92cdda2` |
| (d)(2)(A), who is married | `us/statute/26/32/d/2/A` | `aa20d4ea87fcb7d8019f9630eca05680d8d5dacfb44e1bf2909942bcbe60869a` |
| (d)(2)(B), the separated spouse | `us/statute/26/32/d/2/B` | `dd482e8c9cc5a171b9296d8786143a0fb2142b6bcbb5ed6f36c62a951d64977b` |
| (d)(1), the joint return | `us/statute/26/32/d/1` | `bd98aadc99156704d592523e65cb91a7d60596614c1635461cd3dcca3dc01245` |

Section 7703(a) stands in an older publication of the corpus, source of July 13, 2026: `us/statute/26/7703/a`, SHA-256 `cd086930220a62ff4d3f9d1602975e9363dd8ff83dcb939f9f726794457f64e7`.

## Why these two results decide it, and nothing else

The reading is `decided_elsewhere`: other provisions decide the condition, each with a yes or no. The words of (ii) ask two things.

| Words | Question | Who answers it |
|---|---|---|
| “the taxpayer identification number of such individual’s spouse” | Is the spouse’s number on the return, and does it count? | subsection (m) |
| “if the individual is married” | Is the individual married? | subsection (d)(2) |

- **The number.** Subsection (m) begins “Solely for purposes of subsections (c)(1)(E) and (c)(3)(D), a taxpayer identification number means”. So (m) says what the number in (ii) is.
- **The marriage.** Subsection (d)(2) begins “For purposes of this section—”, and (A) and (B) below it say who is married. (E) is a part of this section. It has no rule of its own on marriage.
- **Nothing else.** (ii) names no amount, no count, no day, no kind of return, no child and no age. The opening of (E) adds where the number has to be: on the return for the year. That is part of the first question.

**How the words join them.** The word “if” ties the number to the marriage: a married individual has to give it, and nobody else. So what (ii) asks is missing if the individual is married **and** the spouse’s number is missing. Neither of the two is enough alone.

**How (ii) stands beside (i).** The two items are joined by “and”, so the return has to have both. The opening refuses the credit if it doesn’t. Somebody who leaves out one of the two hasn’t given both, so each missing number bars alone. If only the lack of both numbers barred, (ii) would add no duty to (i): a married individual who gives the own number would never need the spouse’s.

In one line: (ii) is not met if the individual is married and the spouse’s number is missing. (E) bars if (ii) is not met, or if the own number is missing.

## The four cases

The taxable year is the calendar year 2026, here and below, if a case names no other. Every adult is 40 and an eligible individual under subparagraphs (A) to (D). A number is “there” if it is on the return and subsection (m) counts it. The questions are whether what (ii) asks is missing, and whether (E) bars the credit.

- **The unmarried man** lives alone and has never been married.
- **The man with a return of his own** is married. He and his wife have one home all year. No child lives with them. Each files a return alone.
- **The couple with one return** is married and files one return for both. It stands in the tables and questions below, not in the four cases.

| Case | Own number | Spouse’s number | Married | What (ii) asks is missing | Barred by (E) |
|---|---|---|---|---|---|
| 1. The unmarried man, who leaves his number off the return | missing | missing | no | no | **yes**, by (i) |
| 2. The unmarried man, who gives his number | there | missing | no | no | **no** |
| 3. The man with a return of his own; he gives his number and not his wife’s | there | missing | yes | yes | **yes** |
| 4. The same man; he gives both numbers | there | there | yes | no | **no** |

The unmarried man has no spouse, so his return has no number of a spouse. The table says “missing” for that. It does him no harm, because (ii) asks for that number only “if the individual is married”.

- **Cases 1 and 2** differ in the own number alone. That is (i); what (ii) asks is missing in neither.
- **Cases 2 and 3** differ in the marriage alone.
- **Cases 3 and 4** differ in the spouse’s number alone.

In case 4 subsection (d)(1) refuses the credit all the same, because he is married and files no joint return. That is not (E).

### All the answers

| Married | Spouse’s number | What (ii) asks is missing | Own number | Barred by (E) | Household |
|---|---|---|---|---|---|
| no | missing | no | there | no | case 2 |
| no | missing | no | missing | yes | case 1 |
| no | there | no | there | no | the separated mother below, whose return has her husband’s number too |
| no | there | no | missing | yes | the same mother, whose return has her husband’s number and not her own |
| yes | there | no | there | no | case 4 |
| yes | missing | yes | there | yes | case 3 |
| yes | there | no | missing | yes | the couple with one return, seen from the husband: the return has her number and not his |
| yes | missing | yes | missing | yes | the same couple, and the return has neither number |

The third column follows from the first two alone. The own number changes only whether (E) bars. If the individual isn’t married, (ii) asks nothing, so a spouse’s number on the return changes nothing.

## What subsection (m) asks of a number, and by when

~~~text
Solely for purposes of subsections (c)(1)(E) and (c)(3)(D), a taxpayer identification number means a social security number issued to an individual by the Social Security Administration (other than a social security number issued pursuant to clause (II) (or that portion of clause (III) that relates to clause (II)) of section 205(c)(2)(B)(i) of the Social Security Act) on or before the due date for filing the return for the taxable year.
~~~

So a number counts for (E) if all of this holds:

1. It is a social security number, and the Social Security Administration issued it to the individual.
2. It was not issued under clause (II), or under the portion of clause (III) that relates to clause (II), of the provision named there.
3. It was issued on or before the due date for filing the return for the taxable year. A number issued on that day is in time.

That the number is on the return is what (E) itself asks. The result of the file for (m) takes both together: the return has a number of the spouse, and it counts. The test is the same for the individual’s own number.

## Who is hit, and who just isn’t

The day for filing the return for 2026 is taken to be April 15, 2027. No child lives with the people in this table. A number that a row gives meets everything that (m) asks, except for what the row names. The individual’s own number is there in every row.

| Border | Barred by (E) | Not barred by (E) |
|---|---|---|
| (ii), the spouse’s number | a couple files one return with his number and without hers | the same couple gives both numbers |
| (m), a social security number | the couple gives both numbers, but hers is an individual taxpayer identification number (ITIN), which the Internal Revenue Service issued | hers is a social security number that the Social Security Administration issued |
| (m), numbers that are left out | hers was issued under clause (II) of section 205(c)(2)(B)(i) of the Social Security Act, or under the portion of clause (III) that relates to clause (II) | hers was issued under another clause, or under the portion of clause (III) that does not relate to clause (II) |
| (m), the day | hers was issued on April 16, 2027 | hers was issued on April 15, 2027 |
| married, a wedding | a couple marries on December 31, 2026, and lives together; he files alone, with his number and without hers | the couple marries on January 1, 2027; for 2026 he gives his number |
| married, a decree of separate maintenance | a woman with whom no child lives gives only her own number, and the decree that separates her from her husband is of January 4, 2027 | the decree is of December 31, 2026 |
| married, death of the spouse | a man and his wife had one home until she died in May 2026; on the return for 2026 he gives his number and not hers | he does not marry again; on the return for 2027 he gives his number |
| married, partners | the man with a return of his own, case 3 | a man lives with a partner to whom he is not married; he gives only his own number |

On one return for both spouses, each of them is an individual and the other one is the spouse. So both numbers are asked, whichever of the two is looked at.

The number of a child is not asked by (E). If the couple gives both of their numbers and leaves out the number of their son, (E) does not bar them. What the missing number of a child does stands in (c)(3)(D).

## Who counts as married

**Subsection (d)(2)(A):** “Except as provided in subparagraph (B), marital status shall be determined under section 7703(a).”

**Section 7703(a)** has two rules. “(1) the determination of whether an individual is married shall be made as of the close of his taxable year; except that if his spouse dies during his taxable year such determination shall be made as of the time of such death”. And “(2) an individual legally separated from his spouse under a decree of divorce or of separate maintenance shall not be considered as married.” The rows on the wedding, the decree and the death above follow from these two.

**Subsection (d)(2)(B)** takes out a separated spouse: somebody who is married under section 7703(a) and files no joint return, who resides with a qualifying child for more than one-half of the year, and who either had another principal place of abode than the spouse during the last 6 months of the year, or has a decree, instrument or agreement of the kind described there and is not a member of the same household by the end of the year. Such a person “shall not be treated as married”.

(d)(2)(A) names section 7703(a) and not section 7703(b). So the rule of section 7703(b) on people who live apart does not count here. Subparagraph (B) is the rule for them in section 32.

### The separated mother

She is married under section 7703(a). Her daughter of five, who is her qualifying child, lives with her all year. July 1, 2026, is the first day on which she and her husband no longer have the same principal place of abode, and it stays so. They have no decree, instrument or agreement. She files a return alone, with her own number and without his. (d)(2)(B) holds, so she is not treated as married.

| Household | Own number | Spouse’s number | Married | Barred by (E) |
|---|---|---|---|---|
| **The separated mother** | there | missing | no | **no** |
| The same, but she leaves her own number off | missing | missing | no | yes, by (i) |
| The same as the first, with her husband’s number on the return as well | there | there | no | **no** |
| The same as the first, with her husband’s number and without her own | missing | there | no | yes, by (i) |
| The same as the first, but the first day apart is July 2, 2026 | there | missing | yes | yes |
| The same as the first, but no child lives with her | there | missing | yes | yes |
| The same as the first, but she and her husband file a joint return, without his number | there | missing | yes | yes |
| Her husband, in whose home the daughter lived only until June 30, 2026, less than one-half of the year; he files alone, with his number and without hers | there | missing | yes | yes |

The last row shows that the marriage is asked for each individual. She is not treated as married, and he is.

## A joint return isn’t asked

The opening of (E) speaks of the return for the year. The words “joint return” do not stand in (E). They stand in two other places of section 32 that matter here:

- **(d)(1)** lets a married individual have the credit “only if a joint return is filed”. That is a refusal of its own, beside (E).
- **(d)(2)(B)(i)** has it as a condition: only somebody who “does not file a joint return” can be a separated spouse. So the kind of return can change who is married, and only in this way it reaches (E). The separated mother and her joint return above are the example.

The entry reads (ii) as printed: the spouse’s number is asked of every individual who is married under subsection (d)(2), with one return for both or with a return of his own. The man with a return of his own is barred without his wife’s number (case 3), and a couple with one return is barred without it too.

## The questions, answered

**1. Is `us:statutes/26/32/m#social_security_number_of_spouse_is_valid_for_this_section` the right output for this condition?** Yes, for the number in (ii). Its note describes it so: “The return has a social security number of the spouse of the taxpayer that counts for section 32.” *The couple with one return*: with her number the answer is yes; without it, no. It is the number of the spouse and not of a child: if only the number of their son is missing, the answer stays yes.

**2. Is `us:statutes/26/32/d/2/A#individual_is_treated_as_married` the right output for this condition?** Yes, for “if the individual is married”. Its note describes it so: “The taxpayer is treated as married in every part of this section. This holds for section 32 only.” *The separated mother*: section 7703(a) alone would call her married. Subsection (d)(2) as a whole does not treat her so, and (E) is a part of this section. So the result that counts is the one after subparagraph (B).

**3. How are the addresses joined by the page's words (and, or, not): does each one alone decide where the text says so? Name one case for each address alone.** “If” ties the number to the marriage: married, and the number not there. Each of the two changes the answer while the other stays.

- The spouse’s number alone: *the man with a return of his own*, cases 3 and 4. *The couple with one return* shows the same.
- The marriage alone: *the unmarried man* and *the man with a return of his own*, cases 2 and 3. Marriage by itself does no harm: in case 4 he is married, and nothing that (ii) asks is missing.

**4. Does anything else in these words decide the condition: an amount, a count, a day or another fact?** No. *The couple with one return* gives both numbers. With any income, at any age and with any number of children nothing that (ii) asks is missing. That a number has to be on the return stands in the opening of (E) and is part of the first result. Days and periods matter too, but they stand in other provisions, behind one of the two results: the due date in (m), the close of the taxable year and the time of a spouse’s death in section 7703(a), and in (d)(2)(B) more than one-half of the year, the last 6 months and the end of the year.

**5. Does the unit's own result depend on the result in which the pairs are shown?** Yes. The pairs are shown in the rule for (ii). The refusal under (E) reads that rule beside the own number, so with the own number there the refusal follows it. *The couple with one return*, without her number: what (ii) asks is missing, and (E) refuses the credit. With her number neither holds. Both are eligible individuals under (A) each time, because the refusal stands beside that answer and does not change it. What counts for the credit is that the module for subsection (a) reads the refusal.

**6. A mother is married under section 7703(a) and files a separate return for the calendar year 2026, with her own number, which counts under subsection (m), and without her husband's. Her qualifying child lives with her all year. From July 1 to December 31 she and her husband have separate principal places of abode, and they have no decree, instrument or agreement. Verify that (E) doesn't bar her. With July 2 as the first day apart she had the same principal place of abode as her husband on a day in the last 6 months, and (d)(2)(B) doesn't take her out: verify that (E) bars her.** Right, see “The separated mother”. With July 1 as the first day apart the two have no common principal place of abode on any day of the last 6 months of 2026, so (d)(2)(B)(iii)(I) holds. With July 2 they still had one on July 1, so it doesn’t hold, and without a decree, instrument or agreement (II) doesn’t either. Then she is treated as married, and what (ii) asks is missing.

**7. Marriage also decides in (A)(ii)(II). Verify the pair for marriage in the rule for (E)(ii) itself: same ages, own number there, spouse's number missing. The rule's answer changes with the marriage, whichever way the rule is phrased. Married: (E) bars, also on a separate return. Not married: it doesn't.** Cases 2 and 3 are this pair. Both men are 40, both give their own number, and neither return has the number of a spouse. The man of case 3 is married and files a separate return: what (ii) asks is missing, and he is barred. The man of case 2 is not married: (ii) asks nothing of him, and he isn't barred. *The couple with one return*, with his number and without hers, is barred as the man of case 3 is. In (A)(ii)(II) the marriage lets the age of the spouse count. Both men are between the printed ages themselves, so nothing there turns on it.

**8. Work out the refusal under (E) for all eight combinations of the own number, the spouse's number and the marriage. Verify that (E) bars the credit if and only if the own number is missing or the individual is treated as married and the spouse's number is missing. So a married couple whose return has neither number is barred too, not only one with a single number missing. A spouse's number on the return of somebody who isn't treated as married changes nothing.** Right, see “All the answers”, which has the eight rows. *The couple with one return* and neither number is the last one: what (ii) asks is missing, the own number is missing too, and (E) refuses the credit.

## What the entry does not establish

- Whether the individual’s own number is there, which (i) asks, and that (E) refuses the credit for either missing number. The cases of the module show both; the table “All the answers” has the right ones.
- Which social security numbers subsection (m) counts, and by which day a number must have been issued. Whether more time for filing the return moves that day is part of this.
- What clauses (II) and (III) of section 205(c)(2)(B)(i) of the Social Security Act say. That Act is not part of the stored text of section 32, and this page does not quote it.
- Who is married under section 7703(a), and which separated spouse subsection (d)(2)(B) does not treat as married.
- That the facts of a case lead to the answers that it gives for the two results.
- Who is an eligible individual under subparagraphs (A) to (D), and what the marriage adds to the ages in (A)(ii)(II).
- Whether a married individual needs a joint return, subsection (d)(1), and whether a qualifying child needs a number, (c)(3)(D).
- How the refusal under (E) stands beside the other refusals of section 32, and that the credit follows it.
- Years before 2026 in which the marriage matters. The file for section 7703 on the main branch begins with January 1, 2026.

## The two addresses

The names come from working notes, one for each file, which say how the file has to be named. The hashes are those of December 27, 2026.

| Name | File | Note, SHA-256 |
|---|---|---|
| `social_security_number_of_spouse_is_valid_for_this_section` | `us:statutes/26/32/m` | `FINDING-32-m.md`, `6148a4cde41f8c044f2fd0bdac7a678a5e0a68417fbe806a76edd0829cb4f1c9` |
| `individual_is_treated_as_married` | `us:statutes/26/32/d/2/A` | `FINDING-32-d-2-A.md`, `940b9c3b4b22d0192a95b45bfb526130200a466563771d347f4bc42568c11b65` |

The note for paragraph (1), `FINDING-32-c-1.md`, reads the two results under the same names. It has a rule of its own for (ii), and the refusal under (E) reads that rule and the own number.

**Do the files exist?** Not yet. The main branch of the rules repository, at commit `aed62cf26f451b2c5fdbc7fbd2864e7ee23a195f` of December 26, 2026, has neither `us/statutes/26/32/m.yaml` nor `us/statutes/26/32/d/2/A.yaml`. It has one older file for the whole section, `us/statutes/26/32.yaml`, which gives none of the two names.

**Can a name still change?** Yes, both can until their files are on the main branch. No change is planned. The earlier versions of the notes had the same names. If a name or a path changes, the address in the entry, its question and this page change with it, and the entry has to be read again.

## For the reviewer

- Take the text from the stored row, not from this page, and run `scripts/reviewed_reading_digest.py` with it. The digest and the start have to be the ones above.
- Read (E) together with (m) and with (d)(1) and (d)(2).
- Open the two files once they exist. Compare each name with its address, letter for letter, and its description with the words of (E).
- Answer each question under `reviewer_must_verify` with a household of your own.
- In the module that uses the entry, compare the formulas of the rule for (ii) and of the refusal under (E) with the table “All the answers”, row by row.
- Look at each case of (E) there: do its facts lead to the answers that it gives for the spouse’s number, the marriage and the own number?
- Then write your name into `reviewer` and the day into `reviewed_at`, and your finding into this page.
