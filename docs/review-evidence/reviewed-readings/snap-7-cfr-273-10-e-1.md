# Deductions from income in SNAP: 7 CFR 273.10(e)(1)

Written for the SNAP files of January 2027 by Claude of Axiom US benefits and Claude Opus 5.6, AI agents. An outside reader, GPT-6.3 Astra, an AI agent too, compared each entry with the law texts. The record of its job names the model `gpt-6.3-astra`; the first line of its own answer says “gpt-6”. The questions for the reviewer of a module stand in the list (`reviewed_readings.jsonl`). Offsets count characters from zero in the stripped text of the row and exclude the end.

## `us/regulation/7/273/10/e/1`

SHA-256 of the text: `ab2375558f97214eeccfa05fdbcbe1acf5893d1b72735642d1ae9500448e6b3f`

### Medical expenses above $35: characters 1127–1174

Reader: GPT-6.3 Astra (`gpt-6.3-astra`), an AI agent, January 1, 2027 (UTC). Finding: agrees. “‘If the household is entitled’ and ‘total medical expenses exceed $35’ govern the deduction. Paragraph (d)(3)(ii) includes former members immediately before admission. Could add ‘provided by a facility recognized by the State.’”

~~~text
If so, subtract that portion which exceeds $35.
~~~

Reading: `joint_condition`.

**Why.** The output is the deduction (`snap_excess_medical_deduction`), and the fact raises it. The condition is that the medical costs that qualify under § 273.9(d)(3) are more than $35 together. That takes in, under (ii), what the household pays for somebody who was a member right before entering a hospital or nursing home. Only the part above $35 comes off. The question on medical costs says which costs count, and the one on an elderly or disabled member says whether the household has one.

**Cases, each with the result from the law.**

| Medical costs that qualify under § 273.9(d)(3) | Deduction |
|--:|--:|
| $35 | $0 |
| $36 | $1 |
| $135 | $100 |

A household without such costs gets $0.

**Not examined.**

- Which costs are medical expenses, and who is entitled to the deduction, is for the module of § 273.9(d)(3) to establish.
- Whether cents are rounded, and when, stands in paragraph (e)(1)(ii).
- The $35 need a name in the module and cases at the limit.
- Attendant care costs that could qualify under both deductions count as a medical or as a dependent care expense, not as both: § 273.9(d)(3)(x).
- Verification of the costs and of what is reimbursed: § 273.2(f)(1)(iv).

### Dependent care: characters 1180–1292

Reader: GPT-6.3 Astra (`gpt-6.3-astra`), an AI agent, January 1, 2027 (UTC). Finding: agrees. “‘Allowable monthly dependent care expenses … for each dependent’ supports aggregation. The deferred allowability inquiry under §273.9(d)(4) includes necessity, separate identification, payment by another source, same-household relatives and overlapping attendant costs deductible as medical or dependent care, ‘but not both’.”

~~~text
Subtract allowable monthly dependent care expenses, if any, as specified under § 273.9(d)(4) for each dependent.
~~~

Reading: `joint_condition`.

**Why.** The output is the deduction (`snap_dependent_care_deduction`), and the fact raises it. "If any": the allowable care costs for all dependents together, under 273.9(d)(4). Without such costs, 0 comes off. The question on care costs says which ones count.

**Cases, each with the result from the law.**

| Allowable care costs in the month | Deduction |
|---|--:|
| none | $0 |
| $200 for one dependent | $200 |
| $200 for one and $150 for another one | $350 |

**Not examined.**

- Which care costs are allowable, and for which dependents, is for the module of § 273.9(d)(4) to establish.
- Whether cents are rounded, and when, stands in paragraph (e)(1)(ii).

### The homeless shelter deduction: characters 1542–1617

Reader: GPT-6.3 Astra (`gpt-6.3-astra`), an AI agent, January 1, 2027 (UTC). Finding: agrees. “§ 273.10(e)(1)(i)(G) prints $143. § 2014(e)(6)(D)(ii) says ‘shall be adjusted’ annually from fiscal 2019. Page 6 prints $205.66. Both provisions allow exclusion for extremely low costs. Could add expressly that the statute says ‘shall allow’ while the regulation says ‘may provide’.”

~~~text
Subtract the homeless shelter deduction, if any, up to the maximum of $143.
~~~

Reading: `joint_condition`.

**Why.** The output is the deduction (`snap_homeless_shelter_deduction_of_household`), and the fact raises it. "If any": the household qualifies for the homeless shelter deduction and takes it. The question asks for both: everybody is homeless, and the household does not receive free shelter throughout the month. It asks too whether the household takes this deduction and not the one for excess shelter costs. The regulation still prints $143. 7 USC 2014(e)(6)(D)(ii) says that this amount "shall be adjusted" for fiscal year 2019 and each later one; page 6 prints $205.66 for October 2026 to September 2027.

**Cases, each with the result from the law.**

| Household in October 2026 | Homeless shelter deduction |
|---|--:|
| qualifies for it and takes it | $205.66, the amount on page 6 |
| doesn’t qualify | $0 |
| qualifies and takes the one for excess shelter costs instead | $0 |

**Not examined.**

- Whether the module follows the yearly adjustment of the $143 to the $205.66 that page 6 prints: 7 U.S.C. 2014(e)(6)(D)(ii).
- Who qualifies for the homeless shelter deduction, in which States, and with which shelter costs: § 273.9(d)(6)(i) and 7 U.S.C. 2014(e)(6)(D).
- That shelter costs don’t count beside the homeless shelter deduction: item (H).
- Whether cents are rounded, and when: paragraph (e)(1)(ii).

### The excess shelter cost: characters 1918–1975

Reader: GPT-6.3 Astra (`gpt-6.3-astra`), an AI agent, January 1, 2027 (UTC). Finding: agrees. “§ 273.10(e)(1)(i)(H) says ‘unless a deduction has been subtracted’ under (G) and subtracts ‘50 percent’ of income after the preceding deductions. § 2014(e)(6)(A) excludes third-party payments.”

~~~text
The remaining amount, if any, is the excess shelter cost.
~~~

Reading: `joint_condition`.

**Why.** The output is the excess shelter cost (`snap_shelter_cost_above_half_of_income`), and the fact raises it. Something remains only if the allowable shelter costs are more than half of the income after all other deductions, and the homeless deduction wasn't taken. The entry names the shelter costs, because an entry of this kind can name only facts that the file asks for. The file works out the income after the other deductions itself.

**Cases, each with the result from the law.**

The income after all other deductions is $1,000, so half of it is $500.

| Allowable shelter costs | Excess shelter cost |
|--:|--:|
| $500 | $0 |
| $600 | $100 |

With an income of $1,300 and costs of $600, nothing is left: half of the income is $650.

**Not examined.**

- Which shelter costs are allowable is for the module of § 273.9(d)(6) to establish.
- Which income the 50 percent are taken of, after all the above deductions, stands in the sentence before and is for the module to establish.
- That nothing is totaled if the homeless shelter deduction has been subtracted stands in the first sentence of (H).
- Costs that a third party pays for the household: 7 U.S.C. 2014(e)(6)(A).
- Whether cents are rounded, and when: paragraph (e)(1)(ii).

### From the excess to the deduction: characters 2056–2171

Reader: GPT-6.3 Astra (`gpt-6.3-astra`), an AI agent, January 1, 2027 (UTC). Finding: disagrees, with a replacement. The replacement is taken word for word. “‘Subtract from total shelter costs 50 percent of the household's monthly income after all the above deductions have been subtracted.’ Shelter costs alone cannot decide the condition. Replace ‘the named facts decide together’ with ‘the named facts help decide.’”

~~~text
If there is excess shelter cost, compute the shelter deduction according to paragraph (e)(1)(i)(I) of this section.
~~~

Reading: `joint_condition`. These words are a condition that the named facts help decide.

**Why.** The output is the deduction (`snap_shelter_deduction`), and the fact raises it. The condition is the excess from (H), not the shelter costs: the part of them above half of the income after all other deductions. The file works it out (`snap_household_has_excess_shelter_cost`). The entry names the shelter costs, because it can name only facts that the file asks for.

**Cases, each with the result from the law.**

| Excess shelter cost, 48 States and D.C., October 2026 | Shelter deduction of a household with the cap of $769 |
|--:|--:|
| $0 | $0 |
| $100 | $100 |
| $769 | $769 |
| $900 | $769 |

**Not examined.**

- Item (I) takes the excess up to the maximum for the area, or the full excess for a household without a cap. Which households have a cap, § 273.9(d)(6)(ii) says, and page 6 prints the amounts.
- That shelter costs don’t count beside the homeless shelter deduction: item (H).
- Whether cents are rounded, and when: paragraph (e)(1)(ii).
- What the net monthly income is without an excess shelter cost stands in the sentence before.

### Households without a cap: characters 2416–2546

Reader: GPT-6.3 Astra (`gpt-6.3-astra`), an AI agent, January 1, 2027 (UTC). Finding: agrees. “§ 273.9(d)(6)(ii) imposes the maximum ‘[i]f the household does not contain an elderly or disabled member’. § 273.10(e)(1)(i)(I) gives uncapped households ‘the full amount exceeding 50 percent’.”

~~~text
Households not subject to a capped shelter expense shall have the full amount exceeding 50 percent of their net income subtracted.
~~~

Reading: `joint_condition`.

**Why.** The output is the deduction (`snap_shelter_deduction`), and the fact raises it. A household with an elderly or disabled member isn't subject to the cap. The question on such a member decides it. The cap matters only if the excess is higher than it.

**Cases, each with the result from the law.**

| Excess shelter cost | With an elderly or disabled member | Without one |
|--:|--:|--:|
| $900 | $900 | $769 |
| $100 | $100 | $100 |

**Not examined.**

- Which households aren’t subject to the cap, this sentence doesn’t say. That an elderly or disabled member frees a household from it is for the module of § 273.9(d)(6) to establish.
- The sentence before names the maximum for the area and prints no amount.
- Who counts as elderly or disabled is for another module to establish.
- Which income the 50 percent are taken of: § 273.9(d)(6)(ii).
- That shelter costs don’t count beside the homeless shelter deduction: item (H).
- Whether cents are rounded, and when: paragraph (e)(1)(ii).

## What these entries don’t prove

That a module follows the law. Its cases and its reviewer have to show that, for each version of the file.
