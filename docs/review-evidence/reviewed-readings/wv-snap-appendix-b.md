# "10/26" and "6+ AG" in West Virginia's SNAP amounts for October 2026

Read on 2026-12-27 by GPT-6 (Codex), an independent reviewer.

Finding: The stored row agrees with the quoted table. `10/26` identifies October 2026, so its components and their computed quotient are not separate amounts, while `6+ AG` assigns $308 to assistance groups of six or more and preserves six as an operative threshold.

Offsets count characters from zero and exclude the end. The quoted text is the whole stored row: 126 characters, SHA-256 `bb4e34ee5d8e8f04c732b57e52238966d0523f981527123fc137ee5c7c6ef46b`.

## `us-wv/manual/bfa/income-maintenance-manual-chapter-4-appendix-b--edition-2026-10/amounts-2026-10`

~~~text
1 2 3 4 5 6 7

10/26

1-3 AG = $217

4 AG = $229

5 AG = $268

6+ AG = $308

HCS = $536

NHCS = $342

OUS = $91

$769

$205.66
~~~

**The page.** West Virginia Income Maintenance Manual, chapter 4, "Appendix B: Standard Deductions and Allowances for SNAP", printed page 244, page 403 of the PDF (SHA-256 `5fda652c9bf9c678ecbaf0d9ce42a2ff06fa8844498b08d652929a5ba7fb9cb0`), from `https://bfa.wv.gov/media/40020/download?inline`. In the picture of the page the row is one line of a table:

| | 1 | 2 | 3 | 4 and 5 | 6 | 7 |
| --- | --- | --- | --- | --- | --- | --- |
| 10/26 | 1-3 AG = $217<br>4 AG = $229<br>5 AG = $268<br>6+ AG = $308 | HCS = $536<br>NHCS = $342<br>OUS = $91 | empty | empty | $769 | $205.66 |

The first page of the appendix (PDF page 399) says what the columns are: 1 the standard deduction, 2 the standard utility allowances, 6 the "Shelter/Utility Cap – Non-Elderly/Non-Disabled AGs Only" and 7 the "Standard Shelter Allowance (Homeless AGs Only)". It also spells out AG: "Assistance Group (AG)".

## Characters 15–20: "10/26" is October 2026

~~~text
10/26
~~~

**Why it is a month and its year.**

- It stands alone in the shaded cell at the left of the row, outside the seven numbered columns. No word and no amount stands in that cell.
- It is the last of a series. The three pages before it (PDF pages 400 to 402) have the same table with 10/13, 10/14, 10/15 and so on to 10/25 in the same place, each with its own amounts. Between 10/18 and 10/19 stands one more line, 5/19, with a single amount.
- The manual's list of changes (PDF page 396) has the full date. For Appendix B it says: "10/1/26", change number 881, "Updated standard deductions and allowances for SNAP."
- The U.S. Department of Agriculture's memo of August 21, 2026 (`https://www.fna.usda.gov/snap/allotment/cola/fy27`, page 6) heads its table of deductions "OCTOBER 1, 2026, TO SEPTEMBER 30, 2027". For the 48 States and D.C. it has the same amounts as this row: standard deductions of $217, $229, $268 and $308, a shelter cap of $769 and a homeless shelter deduction of $205.66. It gives no utility allowances, so it says nothing about the $536, $342 and $91 of column 2.

**Why it is no quotient and no day.** Nothing on the page is multiplied by it or is a share of anything, and no "of" follows it. A day of October doesn't fit either: the series would then give new amounts on October 13, 14, 15 and so on, while the list of changes dates the update of this appendix October 1, 2026.

## Characters 63–75: "6+ AG" is a group of six or more

~~~text
6+ AG = $308
~~~

The label is "6+ AG", characters 63 to 68. The plus sign is character 64.

**Why the plus sign means "or more".**

- The four lines of column 1 are the sizes of the assistance group, from the smallest up: 1-3, 4, 5, 6+. Each has one amount behind the equals sign. The plus sign is part of the last size. It stands directly behind the 6, and the word behind it, AG, is no amount.
- The list ends there. The page gives no size above 6 and no amount for a further person.
- All 13 yearly rows from 10/13 to 10/25 end column 1 in the same way, with "6+ AG" and one amount.
- The same page of the Department of Agriculture's memo heads its last column of household sizes "6+" and has $308 below it for the 48 States and D.C.
- The federal rule says it in words. 7 CFR 273.9(d)(1)(i): "For household sizes greater than six, the standard deduction shall be equal to the standard deduction for a six-person household."

**Why it is no sum.** A sum would need something to add to the 6. AG is the short form for the group whose people are counted, not a number, and $308 isn't the result of adding to 6. Appendix A of the same chapter (PDF page 398) does add amounts for a further person, and prints them in another way: its two tables end with a line "Each Add. Person" and "Add. Person", and there the plus sign stands in front of the amounts, such as "+474*" and "+ 225".

## Worked cases

The starting case is an assistance group of six people in October 2026: $308. Each other case changes one thing only, the size or the month.

| Changed | Standard deduction | Where it stands |
| --- | --- | --- |
| nothing: 6 people, October 2026 | $308 | "6+ AG = $308" |
| 7 people | $308 | "6+ AG = $308"; 7 CFR 273.9(d)(1)(i), last sentence |
| 20 people | $308 | the same |
| 5 people | $268 | "5 AG = $268" |
| 4 people | $229 | "4 AG = $229" |
| 3 people | $217 | "1-3 AG = $217" |
| 2 people | $217 | the same |
| 1 person | $217 | the same |
| September 2026 | $299 | row 10/25 on PDF page 402, "6+ AG = $299"; the federal memo for fiscal year 2026 (`https://www.fns.usda.gov/snap/allotment/cola/fy26`, page 2) has the same amount |
| September 2027 | $308 | the row prints no end; the federal memo gives $308 up to September 30, 2027 |

The amounts of the other columns in October 2026 are $536 (HCS), $342 (NHCS), $91 (OUS), $769 (column 6, for groups without an elderly or disabled member) and $205.66 (column 7, for homeless groups only).

## What this entry doesn't prove

- **That an amount stands with its own size.** The entry doesn't show that a module gives $229 to four people and not to five, or that it takes $769 as the cap and $205.66 as the amount for homeless groups. Somebody has to compare each amount with the page.
- **That $308 counts for 6, for 7 and for 20 people.** A module has to show the three amounts with separate cases.
- **The days.** The row prints a month, no day and no end. The first day comes from the list of changes and the federal memo, the last day from the memo.
- **Who is counted.** The manual counts an assistance group, the federal rule a household. Who belongs to it, and which group gets which allowance or cap, stands elsewhere in the manual.
- **The rest of the page.** The entry says nothing about the column numbers 1 to 7, the dash of "1-3 AG" or any other number.
