# An opening of 7 CFR 273.11(o) that leads into a list: good cause for not cooperating

Written on 2026-12-28 (UTC) by Claude Opus 5.6, the author of the entry. An outside reader has read it twice and asked for changes, and the changes are in. No reader has approved it yet.

The text is the stored text of 7 CFR 273.11(o) from the Electronic Code of Federal Regulations as of July 13, 2026, corpus version `2026-07-13-recovery-r2026-07-17-dedup-r2026-10-29-ecfr-section-text-r2026-12-04-ecfr-273-text-r2026-12-02-ecfr-paragraphs`. The provisions file has the SHA-256 `0a86b65a65d53191345ba18ea5aef97d2d89e3209b0f040bc70abcc8410d4732`, as its lock in the corpus repository says. Offsets count characters from zero in the stripped text of the row and exclude the end.

## The reading

**`joint_condition`.** The sentence ends in “if:”. The conditions aren’t on that line: they are the list of items below. The check asks the opening for a pair of cases that switch one fact whose name shares words with the condition, and this opening has no words to share ([#2142](https://github.com/TheAxiomFoundation/axiom-encode/issues/2142)). The entry asks for the pair that fits a list. In one case every fact that the operand words name is absent, that is no or zero. In the other at least one that the result reads is present. **Several named facts may change together between the two cases.** Nothing else differs, and the result follows the facts. Each single item needs cases of its own, so the table below has cases for each item, met and not met.

**The questions for the reviewer** stand below, word for word as in the entry. They ask for answers in writing: which rule holds each item, and what the file says for a person with none of the items, with each one alone and with all of them.

The operand words are parts of the names of facts. A group names a fact if the fact’s name holds every word of the group.

## `us/regulation/7/273/11/o`

SHA-256 of the text: `a262a946425210af9fb5366e3bfce570f3c1f825cf37833035b16017f6ce7d3e`

### (o)(2)(i), good cause for not cooperating: characters 2920–2923

Reader: open.

**Phrase:** `if:`. These characters stand only once in the text. Reading: `joint_condition`, effect `raises`.

**Place** (characters 2757–4314):

~~~text
(i) Circumstances under which cooperation may be “against the best interests of the child.” The individual's failure to cooperate is deemed to be for “good cause” if:

(A) The individual meets the good cause criteria established under the State program funded under Part A of Title IV or Part D of Title IV of the Social Security Act (42 U.S.C. 601, et seq, or 42 U.S.C. 651, et seq.) (whichever agency is authorized to define and determine good cause) for failing to cooperate with the State Child Support Agency; or

(B) Cooperating with the State Child Support Agency would make it more difficult for the individual to escape domestic violence or unfairly penalize the individual who is or has been victimized by such violence, or the individual who is at risk of further domestic violence. For purposes of this provision, the term “domestic violence” means the individual or child would be subject to physical acts that result in, or are threatened to result in, physical injury to the individual; sexual abuse; sexual activity involving a dependent child; being forced as the caretaker relative of a dependent child to engage in nonconsensual sexual acts or activities; threats of, or attempts at physical or sexual abuse; mental abuse; or neglect or deprivation of medical care.

(C) The individual meets any other good cause criteria identified by the State agency. These criteria will be defined in consultation with the Child Support Agency or TANF program, whichever is appropriate, and identified in the State plan according to § 272.2(d) (xiii).
~~~

**Why the reading is right.** The sentence before the list gives only the result, “The individual's failure to cooperate is deemed to be for “good cause””, and ends in “if:”. After “if” it says nothing more. The conditions are items (A), (B) and (C). “Or” stands between (A) and (B). (B) ends with a full stop, because a sentence on the meaning of “domestic violence” follows it, and no word joins (C) to it. But (C) speaks of “any **other** good cause criteria”, so it names a further way beside the two before it. One of the three is enough, and no single one of them is “the” condition of the opening.

**Facts that the operand words name.** Each row is one group of words.

| Item | Words | The fact |
|---|---|---|
| (A) | `meets`, `good`, `cause`, `criteria`, `tanf` | the individual meets the good cause criteria established under the State program funded under Part A (TANF) |
| (A) | `meets`, `good`, `cause`, `criteria`, `part`, `a` | the same |
| (A) | `meets`, `good`, `cause`, `criteria`, `child`, `support` | the individual meets the good cause criteria established under the State program funded under Part D (child support) |
| (A) | `meets`, `good`, `cause`, `criteria`, `part`, `d` | the same |
| (B) | `cooperating`, `escape`, `domestic`, `violence`, `harder` | cooperating would make it more difficult for the individual to escape domestic violence: the first effect |
| (B) | `cooperating`, `escape`, `domestic`, `violence`, `more`, `difficult` | the same |
| (B) | `cooperation`, `escape`, `domestic`, `violence`, `harder` | the same |
| (B) | `cooperation`, `escape`, `domestic`, `violence`, `more`, `difficult` | the same |
| (B) | `cooperating`, `unfairly`, `penalize`, `domestic`, `violence` | cooperating would unfairly penalize somebody who is a victim of domestic violence, was one, or is at risk of more of it: the second effect |
| (B) | `cooperating`, `unfairly`, `penalizes`, `domestic`, `violence` | the same |
| (B) | `cooperation`, `unfairly`, `penalize`, `domestic`, `violence` | the same |
| (B) | `cooperation`, `unfairly`, `penalizes`, `domestic`, `violence` | the same |
| (C) | `meets`, `other`, `good`, `cause`, `criteria` | the individual meets another good cause criterion that the State agency has identified |
| (C) | `meets`, `other`, `good`, `cause`, `criterion` | the same |

**The violence of (B) isn’t among them.** A claim of domestic violence, or evidence of it, has the same words in its name. So a pair for (B) changes one of the two effects of cooperating, and the violence holds in both cases. The rows for the harder escape and the unfair penalty in the table below are such pairs.

The words “good cause” also stand in other places of paragraph (o): a finding made for TANF or Medicaid in (o)(1)(iii), the State agency’s own determination in (o)(2)(ii) and a claim that is pending in (o)(2)(iv). These aren’t items of this list, and a claim that is only pending or evidence that was only handed in isn’t one either. So each group holds the verb of its item, or says what cooperating would do. None of the groups fits `claim_of_being_subject_to_domestic_violence_is_pending`, `claim_under_tanf_good_cause_criteria_is_pending` or `evidence_for_escape_from_domestic_violence_was_furnished`. The words compare names only. Whether a fact says that its item is met, and not just that somebody claims it, stands in its description, and the third question below asks the reviewer to read that.

**Not examined.**

- Which criteria (A) means, and which agency is authorized to define them, is for the module to establish.
- What counts as domestic violence, who is its victim today, was its victim or is at risk of more of it, and whether cooperating has one of the two effects that (B) names, is for the module to establish.
- Which other criteria the State agency has identified in its State plan for (C) is for the module to establish.
- Whether the State agency has determined good cause, and whether the evidence verifies the claim under (o)(2)(ii), is for the module to establish.
- Whom (o)(1) reaches, who is considered to be cooperating under (o)(1)(iii), and what (o)(2)(iv) says while a claim is pending, is for the module to establish.
- The pair does not establish that every required condition is implemented or that alternatives are joined correctly.

**The reviewer must answer.**

- Write your answers down for this version of the file and of its cases, with the hash of both. A new version of either needs new answers.
- Which rule holds the condition of “if:”? Name for each of (A), (B) and (C) the fact or the rule that it reads, and quote the item’s words beside it. Is an item left out, or is there one that the page doesn’t print?
- The words “good cause” also stand elsewhere in paragraph (o). Which facts of the file do the operand words name? Read the description of each one. It has to belong to (A), (B) or (C) and to say that the item is met, or for (B) that cooperating would have the effect. A yes can only help the individual. A fact that only says that a claim is pending, that evidence was handed in or that another agency has found good cause belongs to none of them, whatever its name is.
- The page prints “or” only between (A) and (B), and (B) ends with a full stop. (C) is a third way of its own: “any other good cause criteria”. Work out the last result of the file, whether the individual is ineligible under paragraph (o), five times: with none of the three met, with each one alone, and with all three. Hold every other fact the same in all five. The State agency applies (o)(1), and (o)(1) reaches the individual. The State agency has determined that the individual doesn’t cooperate. It has examined the evidence, which verifies what the individual says, and has decided on the claim, so nothing is pending. The individual gets no TANF, no Medicaid and no assistance from the State Child Support Agency, so (o)(1)(iii) doesn’t protect. The right results are: ineligible with none of the three, and not ineligible under (o) in the other four. Which case of the file shows each of these?
- Item (A) counts the criteria of the program under Part A or of the one under Part D, whichever agency is authorized to define and determine good cause. Which agency is that, and which rule or which description of a fact asks for it? Work out one case in which the individual meets the criteria of the authorized agency’s program, and one in which the individual meets only those of the other program. In the second one (A) isn’t met.
- Does (B) ask for both parts: domestic violence as its second sentence defines it, and one of the two effects of cooperating? The unfair penalty counts for three kinds of people: somebody who is a victim of such violence, somebody who was one, and somebody who is at risk of more of it. Work out one case for the harder escape alone, one for the unfair penalty alone for each of the three, one for the violence with neither effect, and one for the effects without the violence.
- The second sentence of (B) says what the term means, and the second sentence of (C) where the criteria stand. Which rule or which description of a fact holds each of them?
- Paragraph (o)(2) adds “as determined by the State agency”, and (o)(2)(ii)(B) says when it determines good cause. This is a condition beside the list. Which rule holds it, and which two cases show it? When the individual has furnished the required corroborative evidence and information, no item is met and the claim remains pending, which case shows both that assistance continues under (o)(2)(iv) and that good cause has not been found?
- Which other results have to follow this list? Work out one case for each.
- On the newest day on which this rule, or anything that it reads, changes: is the result still right?

**Cases, each with the result from the regulation.** The start: The State agency has chosen to apply (o)(1). A mother lives with her daughter of five and exercises parental control over her. The girl’s father is absent. The mother doesn’t cooperate with the State Child Support Agency, and the State agency has determined that. She gets no TANF, no Medicaid and no assistance from the State Child Support Agency, so (o)(1)(iii) doesn’t protect her. She has claimed good cause and supplied evidence. The State agency has examined it, and the evidence verifies what the row says about her. The State agency has decided on the claim in each row: on the left it has found good cause, on the right it has determined that there is none. In each row everything else is as in the start, and she meets no other item than the one that the row names.

| Border | Good cause under (i): she isn’t disqualified under (o) | No good cause under (i): she is ineligible under (o) |
|---|---|---|
| none of the items | – | she doesn’t want to have anything to do with the father; that is no criterion of any program, and there was no violence |
| (A), the criteria | she meets the good cause criteria established under the State’s TANF program, whose agency is the one authorized to define good cause there | that program asks for two things together, and she meets one of them |
| (A), whose criteria | the State Child Support Agency is the one authorized to define good cause, and she meets its criteria | she meets only a criterion of a housing program, which is funded under neither part, and the State agency hasn’t identified it as its own |
| (A), which agency is authorized | the same as on the left above: she meets the criteria of the State Child Support Agency, which is the authorized one | the State Child Support Agency is the authorized one, and she meets only the criteria of the State’s TANF program |
| (B), harder to escape | the father has beaten her and is looking for her; if she cooperated, it would be more difficult for her to escape the violence | the same violence, but cooperating would neither make an escape more difficult nor unfairly penalize her |
| (B), an unfair penalty, a victim today | he beats her now; cooperating would make no escape more difficult, but would unfairly penalize her as a victim of that violence | the same violence, but cooperating wouldn’t unfairly penalize her either |
| (B), an unfair penalty, a victim in the past | he beat her years ago; cooperating would make no escape more difficult, but would unfairly penalize her as a victim of that violence | the same past violence, but cooperating wouldn’t unfairly penalize her either |
| (B), an unfair penalty, a person at risk | he has kept needed medical care from the daughter and has done nothing to the mother so far; the mother is at risk of violence from him too; cooperating would make no escape more difficult, but would unfairly penalize her as a person at risk | the same risk, but cooperating wouldn’t unfairly penalize her |
| (B), what domestic violence means | he has never struck her, but he has threatened her with physical injury, and cooperating would make it more difficult for her to escape that | he has done and threatened nothing that the second sentence of (B) lists; cooperating would only make it more difficult for her to avoid him |
| (C), another criterion | the State agency has identified a criterion of its own in its State plan, which neither of the two programs has, and she meets it | what she says would meet such a criterion, but the State agency has identified none |
| all of the items | the TANF agency is authorized to define and determine good cause, and she meets its criteria; the violence of (B) stands with both effects; and she meets the State agency’s other criterion | – |

**Beside the list: the State agency’s decision.** Under (o)(2)(ii)(B) it can determine good cause only once it has looked at the evidence and found that it shows the claim to be true. A claim that isn’t verified yet isn’t a refusal. As long as the State agency hasn’t decided, and she has furnished the evidence and the information that it asked for, (o)(2)(iv) protects her: the State agency may not refuse her aid, hold it back or stop it because of the claim. Good cause hasn’t been found during that time either, so a result that reports it stays at no. She becomes ineligible under (o)(3) only when it has determined that she hasn’t cooperated and has no good cause. So if she says that she meets (C), and the evidence doesn’t show it, she is ineligible from that determination on and not before.

## Outside reading

Open. Two readings asked for changes, and the changes are in.

## For the reviewer

- Take the text from the stored row, not from this page, and run `scripts/reviewed_reading_digest.py` with it. The digest and the start have to be the ones above.
- Read the opening with everything below it, down to the end of the row, and also with (o)(1), (o)(2) and (o)(2)(ii).
- Compare the operand words with the names of the facts in the module that will use the entry. Each group has to name the fact given here and no other fact.
- Check that the module has cases of its own for every item below the opening, on both sides of each border. The entry speaks only for the opening.
- Then write your name into `reviewer` and the day into `reviewed_at` in the line if you approve it, and your finding into this page.
