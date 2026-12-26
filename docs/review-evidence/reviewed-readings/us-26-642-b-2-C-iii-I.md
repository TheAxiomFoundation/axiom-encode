# 26 USC 642(b)(2)(C)(iii)(I), fixed by 26 USC 151(d)(5)(A)

The record for one `fixed_by_law` entry in `src/axiom_encode/harness/data/reviewed_readings.jsonl`.

## The two texts

| | Stored row | SHA-256 of the text |
|---|---|---|
| The clause | `us/statute/26/642/b`, scope `2026-12-19-trust-income-tax-title-26` | `a22d5c9ca86d6126b9c4e69fe2128bc8013415c7a3b50becee4187b5ec32281a` |
| The fixing law | `us/statute/26/151/d/5`, scope `2026-07-13-recovery-r2026-07-15-self-contained-r2026-07-17-dedup` | `0b70394d3960cf1c` (first 16 digits) |

The clause, at character 1541: "(iii) Years when personal exemption amount is zero (I) In general In the case of any taxable year in which the exemption amount under section 151(d) is zero, clause (i) shall be applied by substituting “$4,150” for “the exemption amount under section 151(d)”."

The fixing law, with the line breaks of the stored row:

> In the case of a taxable year beginning after December 31, 2017 —
>
> (A) Exemption amount The term “exemption amount” means zero.

First date: 2018-01-01. No last date.

The part that goes on, right behind the clause: "(II) Inflation adjustment In the case of any taxable year beginning in a calendar year after 2018, the $4,150 2 2 So in original. amount in subparagraph (A) shall be increased in the same manner as provided in section 6334(d)(4)(C)." It raises the $4,150 for taxable years that begin in 2019 or later, so `must_also_answer` lists it from 2019-01-01. The words "2 2 So in original." are the publisher's note.

## Review

- **Author:** claude-opus-5-6, trust income tax session.
- **Reviewer:** gpt-6.3-astra, in a read-only Codex run on 2026-12-26.
- **What the reviewer had:** the facts of the entry, the stored texts of sections 642(b) and 151(d), and `docs/reviewed-readings.md`. It did not have the author's reasons.
- **First reading, by another run of the same model:** it agreed on the law and asked for one change. The quotation of section 151(d)(5) lacked the line breaks of the stored row. That is corrected.
- **Second reading, of the corrected entry:** approved without findings. The reason, `not_examined` and `reviewer_must_verify` were not in front of either reader. The last item of each list was added from the second report.
- **Third reading, the outside review of the pull request** ([comment](https://github.com/TheAxiomFoundation/axiom-encode/pull/3227#issuecomment-8097978945)): it confirmed the law, the place, the dates and the quotations. It found that the check itself accepts a module that pays $4,150 for 2026 and says nothing about subclause (II). A [change of the check](https://github.com/TheAxiomFoundation/axiom-encode/pull/3245) now asks a module to answer that subclause. The entry got the field `must_also_answer` for it after the two readings above, so neither of them covers that field. It also asked for changes to the two lists: clause (i)(I) and (II), the publisher's note, later changes of section 151(d), and what a module does for years after 2018. Those are in.

### The second report, in full

VERDICT: APPROVE
FINDINGS: none

1. **Yes, for everyone and every covered taxable year.** Section 151(d)(1) sets $2,000 “Except as otherwise provided in this subsection”. Paragraph (2) independently sets zero for certain dependents. Paragraph (3) only reduces the amount, and its coordination rule concerns allowability. Paragraph (4) expressly begins “Except as provided in paragraph (5)”. Paragraph (5)(A) states without qualification that “The term ‘exemption amount’ means zero.” The stored statute uses double quotation marks around “exemption amount”. Paragraph (5)(B) disregards that reduction when determining whether a deduction under §151 is allowed, allowable or an entitlement. It preserves eligibility without restoring a positive amount. Paragraph (5)(C) grants a separate senior deduction of $6,000 per qualified individual, subject to its own conditions and limitations. Its expiration does not affect (A).

2. **Yes.** Both §642(b)(2)(C)(i) and (iii)(I) expressly identify “the exemption amount under section 151(d)”. The latter asks for its value, so §151(d)(5)(B) does not displace zero.

3. **Both dates are correct.** “In the case of a taxable year beginning after December 31, 2017” makes January 1, 2018 the first eligible start date. A fiscal year beginning in 2017 and ending in 2018 falls outside. Paragraph (5)(A) has no sunset. The words “beginning before January 1, 2029” belong to (C) alone.

4. **No additional condition governs the substitution.** “Disability trusts” identifies its setting. Clause (ii) defines a qualified disability trust “For purposes of clause (i)”. Clause (i)’s individual-treatment and adjusted-gross-income instructions govern the deduction. Neither those provisions, the estate and other trust deductions, nor paragraph (3)’s “in lieu of” rule adds a test to (iii)(I). “Exemption amount” hides no further condition.

5. **$4,150 remains the printed statutory base.** Subclause (II) says that for taxable years beginning in a calendar year after 2018 it “shall be increased in the same manner as provided in section 6334(d)(4)(C).” Its reference to “subparagraph (A)” is anomalous because (A) prints $100. The entry correctly records the printed result under the guide. Read alone, it could mislead someone into using $4,150 as a later year’s deduction.

6. **The entry’s quotations are exact.** The complete substitution clause includes the (iii) heading, (I) label, “In general” and final full stop. It occurs once at zero-based character offset 1541. The source SHA-256 matches. The fixing excerpt occurs once at the beginning of `151-d-5.txt`, including the em dash and blank line. The whole-subsection file uses a space instead of that blank line, but the cited paragraph file matches exactly.

7. **A person must verify the actual deduction’s use of the base.** The check cannot establish that the paying rule uses it for the right trust and taxable year with the required adjustment.

#### Not examined by this entry

- Trust eligibility, the final deduction and annual inflation calculations.
- Other rules’ use of the base or additional implementations the check cannot identify.

#### The reviewer of a module must verify

- The taxable year begins within the covered dates, including fiscal years.
- The deduction reaches the qualifying trust, applies the statutory computation and accounts for inflation in the correct year and unit.
- No competing rule or parameter circumvents that treatment.

I did not examine a module, run tests, consult outside authorities, resolve the anomalous cross-reference independently or verify annual adjusted amounts.
