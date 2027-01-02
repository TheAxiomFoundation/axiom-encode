# Students in SNAP: half time and the exemptions in 7 CFR 273.5(a)

Written for the SNAP files of January 2027 by Claude of Axiom US benefits and Claude Opus 5.6, AI agents. An outside reader, GPT-6.3 Astra, an AI agent too, compared each entry with the law texts. The record of its job names the model `gpt-6.3-astra`; the first line of its own answer says “gpt-6”. The questions for the reviewer of a module stand in the list (`reviewed_readings.jsonl`). Offsets count characters from zero in the stripped text of the row and exclude the end.

## `us/regulation/7/273/5/a`

SHA-256 of the text: `61f993c1e69850dfd1b6d482463bac98df445cf2e2f5aa40afd7ae56d27282d0`

### The exemptions of paragraph (b): characters 19–250

Reader: GPT-6.3 Astra (`gpt-6.3-astra`), an AI agent, January 1, 2027 (UTC). Finding: agrees. “‘Unless the individual qualifies for one of the exemptions contained in paragraph (b)’ corresponds to ‘must meet at least one’. The school test includes enrollment in the specified curriculum. In questions 5–6, the referenced list is in (b).”

~~~text
An individual who is enrolled at least half-time in an institution of higher education shall be ineligible to participate in SNAP unless the individual qualifies for one of the exemptions contained in paragraph (b) of this section.
~~~

Reading: `answered_elsewhere`, demand `pair`.

**Why.** The entry stands only for the clause "unless the individual qualifies for one of the exemptions contained in paragraph (b)": the file of 273.5(b) works that out. Half-time enrollment and the kind of school are two other conditions of the sentence, and this file asks for them itself. The text has to be the whole sentence, because the check takes an entry of this kind only for a whole condition.

**Cases, each with the result from the law.**

| Somebody at a college that offers degree programs | By this sentence |
|---|---|
| at least half time, no exemption of (b) | ineligible |
| at least half time, one exemption of (b) | not ineligible |
| less than half time, no exemption of (b) | not ineligible: the sentence doesn’t reach them |

At a trade school that doesn’t normally require a high school diploma or an equivalency certificate, somebody isn’t considered to be enrolled in an institution of higher education under the paragraph’s second sentence. So these words don’t make them ineligible, with or without an exemption.

**Not examined.**

- Enrollment of at least half time is a condition of its own. The module has to ask for it, and this entry doesn’t stand for it.
- Which schools count as institutions of higher education, the next sentence of the paragraph says. It is for the module to establish.
- Which exemptions paragraph (b) holds, and for which months each one applies, is for the module of paragraph (b) to establish.

### “half-time”: characters 58–67

Reader: GPT-6.3 Astra (`gpt-6.3-astra`), an AI agent, January 1, 2027 (UTC). Finding: agrees. “‘Enrolled at least half-time in an institution of higher education’ includes exactly half time. The paragraph specifies neither hours nor credits. The other conditions are identified.”

~~~text
half-time
~~~

Reading: `names_a_class`.

**Why.** "At least half-time" is a condition on enrollment, and exactly half time meets it. The question on enrollment already asks for it in these words. The paragraph gives no number of its own for half time.

**Cases, each with the result from the law.**

| Enrollment at a college | “at least half-time”? |
|---|---|
| full time | yes |
| exactly half time | yes |
| a little less than half time | no |

**Not examined.**

- Whether the school is an institution of higher education is another condition of the sentence. The module has to ask for it by itself.
- How a school measures half-time enrollment, the paragraph doesn’t say.
- The exemptions in paragraph (b) have an entry of their own.

### What the check still asks for in this paragraph

The entry on the exemptions quotes the whole sentence, and it settles the words after “unless” alone. `tests/test_snap_january_entries.py` runs the whole check on made-up files for this paragraph, with both entries:

| Made-up file | What the check still asks for |
|---|---|
| asks for half-time enrollment and for the kind of school, and reads the exemption | nothing |
| the same without a fact on half-time enrollment | a name for one half, and a case at exactly half time |
| the same without the kind of school | a pair of cases for each of the two kinds in the second sentence |

## What these entries don’t prove

That a module follows the law. Its cases and its reviewer have to show that, for each version of the file.
