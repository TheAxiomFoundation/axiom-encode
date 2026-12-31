# Arizona Department of Economic Security: the budget month is the month of the benefit

The start check reads `Effective for the budget month of <month> and ongoing` only for
the publishers of `BUDGET_MONTH_PUBLISHERS`
(`src/axiom_encode/harness/amendment_start_evidence.py`). In some States the budget
month is the month whose income counts for the benefit of a later month. Minnesota's
Combined Manual pairs a budget month with a payment month that comes after it. There
the first day of the budget month is not the start of the new amount.

Publisher: `us-az/manual/des` (Cash and Nutrition Assistance Policy Manual).

## What the publisher's own pages say

1. The notice of 09/14/2026
   (`us-az/manual/des/archived-policy/2026-09-14-whats-changed/block-2`) gives one month
   for both: "For determinations completed on or after 10/2026" and "Effective for the
   budget month of 10/2026 and ongoing".
2. The same notice (`block-4`) says that the deduction "will increase from $145 to $160
   for the October 2026 budget month and ongoing". The benefit changes in the budget
   month itself. The sentence also names September 12, 2026: on that
   day a mass change updated the active cases for October. It is not the start of the
   amount.
3. The manual counts the income of the budget month as received and as expected
   (`us-az/manual/des/faa4/income-eligibility-requirements/block-15`: "any earned
   income expected to be received for the budget month"). So the budget month is the
   month that the determination is for, not an earlier month.
4. No stored page of this publisher names a payment month, an issuance month or an
   allotment month, or uses the word "retrospective". This includes the second part of
   the notice, which is stored as a document of its own
   (`.../2026-09-14-whats-changed-other-items`). In one example
   (`us-az/manual/des/faa4/income-eligibility-requirements/block-17`) "the month of
   payment" is the month in which an employer paid wages, and the income counts in that
   same month.
5. The publisher does write "benefit month", for the same month: "the earned income being
   budgeted in the benefit month"
   (`us-az/manual/des/faa4/income-eligibility-requirements/block-9`), and the notice of
   11/27/2023 has "the benefit month of 12/2023" beside "Beginning 12/01/2023". Income
   and benefit belong to one month.

The entry also covers the child care pages under this path. None of the stored ones has
the words "budget month".

## What the notice supports

- The notice of 09/14/2026 supports October 1, 2026 only for what it names: the
  standard medical deduction of $160 and the 23.5 cents, with the upper end of $195 that
  follows from the $160. Every other rule needs its own basis for its start.
- For the module of the medical page: cases for one member aged 59 and one aged 60,
  both without a disability.

## Another publisher

An entry needs the same facts from the publisher's own pages: a notice in this
form, a page that shows that the benefit changes in the budget month, and a search for a
later month. The entry also says how the publisher's notices are stored:
in which rows, and whether the rows above a cited one hold the whole notice. A reviewer
who did not write the entry reads the pages.
