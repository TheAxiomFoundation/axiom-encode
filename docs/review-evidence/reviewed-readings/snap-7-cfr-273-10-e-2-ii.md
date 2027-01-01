# The minimum benefit and the two ways of rounding in SNAP: 7 CFR 273.10(e)(2)(ii)

Written for the SNAP files of January 2027 by Claude of Axiom US benefits and Claude Opus 5.6, AI agents. An outside reader, GPT-6.3 Astra, an AI agent too, compared each entry with the law texts. The record of its job names the model `gpt-6.3-astra`; the first line of its own answer says “gpt-6”. The questions for the reviewer of a module stand in the list (`reviewed_readings.jsonl`). Offsets count characters from zero in the stripped text of the row and exclude the end.

## `us/regulation/7/273/10/e/2/ii`

SHA-256 of the text: `aafdacfff5cd1de79eb9b66408600516b80b3da44beea7ce041a92f90c7a122d`

### “one of the following ways”: characters 399–424

Reader: GPT-6.3 Astra (`gpt-6.3-astra`), an AI agent, January 1, 2027 (UTC). Finding: disagrees, with a replacement. The replacement is taken word for word. “(A) says ‘maximum SNAP allotment,’ whereas (2) says ‘appropriate Thrifty Food Plan.’ Their equality is not expressly established. Replace ‘when the maximum is a whole dollar amount’ with ‘when both methods subtract from the same whole-dollar maximum.’ At $101 net, $306 − $31 = ⌊$306 − $30.30⌋ = $275, but using $306.90 in (2) gives $276. At $100 net, neither rounding rule applies and $306 − $30 = $276.”

~~~text
one of the following ways
~~~

Reading: `names_a_class`.

**Why.** "One" means: one of two ways of rounding. It is no amount. The choice counts only if 30 percent of the net income ends in cents. Both ways give the same allotment when both methods subtract from the same whole-dollar maximum. The State's choice is the question on rounding 30 percent of net income up.

**Cases, each with the result from the law.**

30 percent of a net income of $101 is $30.30. The maximum for one person is $306.

| The State agency’s way | Allotment |
|---|--:|
| (1), 30 percent rounded up: $306 − $31 | $275 |
| (2), the allotment rounded down: $306 − $30.30 = $275.70 | $275 |

**Not examined.**

- Which of the two ways the State agency has chosen is a question for the module.
- How each of the two ways rounds is for the rules of (1) and (2) to establish. This entry doesn’t stand for them.
- The 30 percent in the same sentence aren’t covered.

### The minimum benefit: characters 1176–1294

Reader: GPT-6.3 Astra (`gpt-6.3-astra`), an AI agent, January 1, 2027 (UTC). Finding: agrees. “‘8 percent of the maximum allotment’ gives $24.48 → $24. The statutory ‘8 percent of the cost of the thrifty food plan’ gives $24.552 → $25, matching page 5. Both calculations match every other area. Could add the exact $24.552 before rounding.”

~~~text
The minimum benefit is 8 percent of the maximum allotment for a household of one, rounded to the nearest whole dollar.
~~~

Reading: `answered_elsewhere`, demand `printed`.

**Why.** USDA prints the amount: $25 for one or two persons, October 2026 to September 2027. 8 percent of the printed allotment for one ($306) would be $24.48 and so $24. So the sentence and the printed amount differ by $1 in the 48 States and D.C., and the file follows the printed one. USDA doesn't say how it gets there. 7 U.S.C. 2017(a) leads to $25, because it takes 8 percent of the cost of the thrifty food plan for one person. Unrounded, that cost is 30 percent of $1,023, the maximum for four (7 U.S.C. 2012(u)(2)), so $306.90, and 8 percent of it is $24.55. For Alaska, Hawaii, Guam and the Virgin Islands, both ways agree with the print.

**Cases, each with the result from the law.**

Page 5 prints one line for households of one and two persons. Next to it stands what the sentence gives with the maximum for one person on pages 4 and 5.

| Area | Maximum for one | 8 percent | Rounded | Printed |
|---|--:|--:|--:|--:|
| 48 States and D.C. | $306 | $24.48 | $24 | $25 |
| Guam | $452 | $36.16 | $36 | $36 |
| U.S. Virgin Islands | $394 | $31.52 | $32 | $32 |
| Alaska (Urban) | $392 | $31.36 | $31 | $31 |
| Alaska (Rural 1) | $499 | $39.92 | $40 | $40 |
| Alaska (Rural 2) | $608 | $48.64 | $49 | $49 |
| Hawaii | $496 | $39.68 | $40 | $40 |

The two differ in the 48 States and D.C. alone. 7 U.S.C. 2017(a) takes 8 percent of the cost of the thrifty food plan for one person instead. Unrounded, that cost is 30 percent of $1,023, so $306.90, and 8 percent of it is $24.55. Rounded, that is $25. Page 1 names the same amount: “The minimum benefit for the 48 States and D.C. will increase to $25.”

| Eligible household in the 48 States and D.C. | Smallest allotment in November 2026 |
|---|--:|
| one person | $25 |
| two persons | $25 |
| three persons | none by paragraph (C) |
| one person, and November is the initial month | none by paragraph (C) |

**Not examined.**

- Why the page prints $25, and not the $24 that the sentence gives with the printed maximum of $306, the page doesn’t say.
- The same line of the page prints other amounts for Guam, the U.S. Virgin Islands, Alaska and Hawaii. The entry quotes them and names no output for them, so the module has to say what it gives there.
- Which households are eligible, and which month is an initial month, is for the module to establish.
- Whether a household still gets the minimum in a month in which benefits are reduced, suspended or cancelled: paragraph (e)(2)(vi).
- An allotment of less than $10 for an initial month: paragraph (e)(2)(ii)(B).
- The page is for October 1, 2026, to September 30, 2027. No other month is covered.

## What these entries don’t prove

That a module follows the law. Its cases and its reviewer have to show that, for each version of the file.
