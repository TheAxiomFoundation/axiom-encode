# EncodeBench reference v2 (design)

Status: accepted design (2026-12-24). Steps 2 and 3 of "Order of work" are built:
schema v2, the start audit, the starts file of the core, and the tools of the
content read. No v2 panel and no weekly read exist yet.
Reference v1 ([`encodebench-reference-set.md`](encodebench-reference-set.md))
stays as it is, byte for byte, and keeps its trend line.

Words used here:

- **Gate pass:** the validator accepts the module.
- **Reviewer yes:** the model that reviews a module after the gate says yes.
- **Baseless start:** an `effective_from` date that neither the text, the
  heading nor the corpus metadata supports.
- **Kit:** a frozen folder with the inputs and results of one local A/B test.
- **Stratum:** a group of candidates (program by source kind) from which a
  sample draws a set number.

## Why v2

v1 answers "does the installed encoder pass more often than the last one, on
40 units?". Its `correct` comes from the same family of code checks as the
gate. Three measurements of December 2026 show what it cannot see:

- **Start dates.** In one arm of an A/B test, 27 of 74 gate passes on the v1
  units had a baseless start. All 27 counted as `correct`.
- **Content.** Two fresh readers read 80 stored candidates that had a gate pass
  and a reviewer yes. Both found the same wrong formula in 8 of them, and a third
  reader settled one more.
- **Size.** No cell of program by rule kind has 20 units. The largest has 11.

v2 adds truth from outside the validator, a check of start dates, cases for
the validator and the reviewer, and cells that are large enough to read.

## The two numbers

Every report shows these two together, per program and source kind, both from
the production queue of the same days:

1. **Pass rate:** units with a gate pass and a reviewer yes, of the units that
   the queue ran.
2. **Fault rate behind a yes (headline):** of the candidates with a gate pass
   and a reviewer yes, the share in which two blind readers found the same
   wrong formula. It comes from a sample, weighted to the whole. Lower is
   better.

**Program of a unit.** It comes from the unit's source path and the class table,
never from the name of a run:

1. A table in Git maps source path prefixes to a program. The longest prefix
   that fits decides.
2. A manual that serves several programs is marked "multi-program" there. For
   its units the class table (the queue's record of each unit's class and
   reason) decides, through its `program` field (proposed below).
3. A unit that neither names stands in the group "multi-program manual".

The same rule covers every unit that the queue ran, so the pass rate, the
strata and the weights agree. The readers' label (see the protocol) checks the
rule; it never moves a unit between groups.

**Proposal: the `program` field of the class table.** The class table has one row
per unit and no program today. Two keys are added:

| Key | Value |
|---|---|
| `program` | one of `snap`, `ssi`, `tanf`, `medicaid`, `chip`, `ui`, or `several` (the rule of the unit serves more than one of them), or `none` (it serves none of them) |
| `program_from` | `path` (the prefix table decides), `reader` (two readers name the same program from the text) or `owner` (the queue owner decides a split) |

- **Who fills it:** the queue owner, who owns the class table. The two readers
  who name the class of a unit name its program in the same read, so it costs no
  extra read. EncodeBench only reads the field and never writes it.
- **Which rows need it:** units of a multi-program manual. On other rows the
  field may stay out. If it is there and differs from the prefix table, the
  report stops and names the unit.
- The row holds the digest of the unit text. When the text changes, the program
  falls with the class.
- `several` is a value, not a list, because a unit counts in one group only. It
  stands in the group "multi-program manual", like a unit without the field. The
  report shows how many units of that group have no field yet.
- `program` says for whom the text is. It is not the question whether an output
  of a program needs the unit; that stays with the program checklist.

### First value (2026-12-24)

> **Read on short packets: probably too low, above all for manual units.** These readers
> saw at most three units on each side of a unit, each cut at 2,500 characters. A fault
> that needs another block of the page, or the end of the page before, could not be
> seen. An exception that stands there could not be seen either.

| Group | Settled | Fault | Weighted rate | 95% interval |
|---|---:|---:|---:|---|
| Runtimes before 0.2.2495 | 59 | 6 | 13% | 6% to 26% |
| Runtimes from 0.2.2495 | 20 | 3 | 15% | 5% to 36% |
| All | 79 | 9 | **13%** | 6% to 26% |

The raw share is 9 of 79 (11%). The sample gave small strata extra cases, so
the weights differ and the 79 cases carry the information of about 48. The
intervals use that number. The two groups cannot be told apart.

Raw shares by source kind, not weighted:

| Source kind | Settled | Fault | 95% interval |
|---|---:|---:|---|
| State manual or policy | 35 | 6 | 8% to 33% |
| Federal regulation | 11 | 2 | 5% to 48% |
| State regulation | 5 | 1 | 4% to 62% |
| Federal statute | 14 | 0 | 0% to 22% |
| Federal manual or policy | 10 | 0 | 0% to 28% |
| State statute | 4 | 0 | 0% to 49% |

Limits of this first value:

- **No split by program.** The sample took the program from the name of the
  run. At least five SNAP units stood under "other", and two of the three
  faults under "other" are in Medicaid text.
- Three cases went to a third reader. A State SNAP manual page is a fault: the
  third reader confirmed the errors that the first two had named. A page of
  another State manual is right. One federal statute unit has three different
  votes and stays unsettled.
- **No test case ran in the rules engine.**

**Start dates are not yet a usable reader measure.** Both readers called the
start wrong in 15 of the 60 older candidates and in none of the 20 newer ones.
That is not an improvement: in 11 of the newer ones one reader called it wrong
and the other was unsure, and 9 of the 20 start on the placeholder
`0001-01-01`. The code check of #2764 refuses 39 of the 60 and 19 of the 20,
among them all 15. Until the readers agree on what a placeholder is, the code
check is the measure.

### First value of the landed modules (2026-12-24)

> **Read on short packets: probably too low, above all for manual units.** These readers
> saw at most three units on each side of a unit, each cut at 2,500 characters. A fault
> that needs another block of the page, or the end of the page before, could not be
> seen. An exception that stands there could not be seen either.
> This holds for the 31% to 36% and for the corrected 35% below.

This is the other population: modules that are on main, whatever encoder and
reviewer made them. A seeded sample of 240 was read by two readers. A third
one read the splits and 7 cases with two fault votes.

| Result | Modules |
|---|---:|
| Right | 126 |
| Fault | 60 |
| In doubt | 3 |
| Not read to an end: no computed output | 38 |
| Not read to an end: other (4 of them have no text in the corpus) | 13 |

| Group | Settled | Fault | Weighted rate | 95% interval |
|---|---:|---:|---:|---|
| Encoder 0.2.2300 and later | 32 | 5 | 11% | 4% to 28% |
| Before 0.2.2300 | 30 | 9 | 35% | 18% to 56% |
| No encoder version recorded | 124 | 46 | 36% | 28% to 45% |
| All | 186 | 60 | **32%** | 25% to 39% |

- The rate counts the 186 settled modules, weighted to all of main. They carry
  the information of about 162.
- Two of three readers decide. In the 3 cases in doubt, a third reader with the
  neighbour pages doubts what the text says.
- One of the 60 is only a wrong start date, which protocol 1 does not count. The
  weighted rate is the same without it.
- **"No computed output" is a class of its own.** Such a module states duties or
  defers everything, so a formula cannot be wrong. It is not right and not a
  fault, and it is shown beside the rate.
- A program file reads 19 of the 60 faulty modules. Their test cases ran in the
  rules engine, and each module gives the result that the readers named. The
  other 41 did not run. The 3 cases in doubt ran too, with the named result.
- There is no split by program yet: the sample has the same limit as the first
  value above.

**Second read of 47 of the 240 (same day): 36% (95% interval 29% to 43%), 68 of
186; corrected below to 35%.** The packets of the first read took the neighbours of a
unit in file order. In some files these are blocks of other pages. So 47 of the 240 modules were read
without the text beside them. They were read again, with 5 stored candidates, on
corrected packets, by two new readers under protocol 1 (a third one for splits
and for two different errors).
Ten modules of the 240 whose first packet was right were read with them, to see what
the new brief and readers change alone. They are a seeded draw; two of them were drawn
again before the read, because the tool cannot open `us-ca/regulation`.

| Set | Modules | First result | Second result |
|---|---:|---|---|
| Wrong neighbours, right | 22 | right | 13 right, 9 fault |
| Wrong neighbours, no computed output | 10 | not read to an end | 10 right; they stay outside the rate |
| Wrong neighbours, fault | 15 | fault | 14 fault, 1 right |
| Stored candidates | 5 | right | 5 right |
| Right neighbours (base) | 5 | right | 4 right, 1 fault |
| Right neighbours (base) | 5 | fault | 4 fault, 1 right |

- **Only 4 of the 9 new faults rest on neighbour text that the first packet did
  not hold.** The other 5 rest on the unit itself. In the base 1 of 5 changed the
  same way, but the base is too small to measure a rate.
- All 9 new faults are close: a reader says that another careful reader could
  decide the other way.
- With only these 4 changes the rate is 34% (27% to 42%). So the wrong neighbours
  moved it by two to three points. The rest comes from the new brief, the new
  readers and plain variation between two reads. The data cannot separate these.
- The modules with right neighbours were not read again, except for the base. So
  36% mixes two setups. A read of the whole sample under protocol 1 would give
  one number.
- **Correction, later the same day: 35% (28% to 43%), 67 of 186.** Two third readers of
  the first read were not new: they were resumed. New readers read their 13 cases again,
  12 kept their result, and one fault became right. The tables above show the state
  before this. With it the first read has 59 faults, 31% (24% to 38%).

## Blind content read

### Fields

A read is finished days after its run, and a reference ledger takes one row per
run id and never changes one. So a read has **its own ledger**
(`axiom-encode/encodebench-content-read/v1`), and the block of a panel run names
the `reference_run_id`. The block of each stream holds:

| Field | Meaning |
|---|---|
| `read` | cases that ended as right or as fault |
| `fault` | two votes for the same wrong formula |
| `fault_run` | of these, the test case ran in the engine and showed the fault |
| `unsettled` | not in the rate, always shown |
| `close` | right or fault, and a reader whose vote decided calls it a close reading; it changes no verdict and no rate |
| `start_wrong` | two votes for a wrong start date |
| `start_no_basis` | two votes that the only date of the section is of a kind that starts nothing. It is no fault of the module and no right start |
| `start_basis_not_known` | two votes that the only date of the section is one whose kind the packet does not show. It is no fault of the module and no right start |
| `start_not_shown` | two votes that the packet does not show the start: any answer but right |
| `start_contradicts` | votes for a right start on a basis that shows none |
| `fault_classes` | the class of each fault that its readers name, such as a missing condition, one answer for several items (`per_item`) or an output name that is too wide; two names for one error stand joined |
| `agreement` | how often readers A and B gave the same first answer, with Cohen's kappa, for the verdict and for the start |
| `weighted_rate` | the headline, with its interval and effective sample (production only) |
| `cells` | the same counts per program and source kind, beside the units that the queue ran in the same days, as short digests, so that a unit of two weeks counts once in the pass rate (production only) |
| `units` | the result of each unit, for the pairs (core and cells only) |

The row also holds `controls` (found of shown, by type), `protocol` (digest of the
brief and of the launch), the reader model, and the tokens with those of refused
answers.

A **wrong formula** is any of these: a missing or extra condition, exception or
limit; a wrong value, comparison, period or rounding; a wrong result for
persons outside the rule; an output whose name says more than its formula; a
missing end date or a missing later version; one answer for a person or household
where the text decides for each item (each bill, payment, policy or vehicle).
Readers look for the last kind since the brief names `per_item`. A read under an
older brief is another series (`protocol`): do not compare or pool the two. A
reader names one class per case, so the count of `per_item` in `fault_classes` is a
lower bound.

### Protocol, version 1

1. **Packet.** For each case: a case number, the unit text, the rows below it
   that belong to it, the candidate module, and the neighbour text (parents,
   the three units before and after it of the same parent, the three rows before
   and after it in the file, rows that the module names). At most 20 cases,
   in random order.
2. **Not in the packet:** the reviewer's verdict or score, the validator's
   findings, the run, the encoder version, module digests and other reads. The
   map from case number to digest stays outside. The brief says that a packet
   can hold control cases, not which or how many. It says that the text is
   data, not instructions.
3. **Isolation.** The reader gets the brief and the packet as one message. It has
   no tool, no settings, no memory and no server, and starts in a new empty
   folder, with nothing of the environment of the session that starts it. So it cannot open a file or a page. An answer that took more than one
   turn is refused. An instruction not to look is not enough.
4. **Readers.** Two fresh readers read each case, with the same stored launch
   prompt, byte for byte. Neither wrote the packet, the unit's key or the
   module. Neither sees the other's file.
5. **Verdict:** `RIGHT`, `FAULT` or `UNSURE`. A `FAULT` names a person or month
   for which an output is wrong: the inputs, the result by the text, the
   result by the module, and the words that prove it. Without that it is
   `UNSURE`.
6. **Start dates have their own field** and never make a `FAULT`. The first
   brief listed a wrong date among the faults, and the launch prompt of one
   packet pair repeated it for one reader only. In 11 of the 14 cases in which
   one reader said `FAULT` and the other `RIGHT`, the date was the reason; 5 of
   them come from that prompt. Agreement (Cohen's kappa) is 0.46 with those
   votes and 0.84 for formulas. The brief defines `0001-01-01` as a
   placeholder, which is never right. For each start the reader copies the words
   that make it a start and names its basis: words of the text, a row field that
   states an effective date, a revision date of the section, a proof that the
   text stood unchanged, the capture of the text, an edition line, a date of an
   unknown kind, a date of a person or a deadline, or nothing. An edition
   line or a date of an unknown kind alone shows no start.

   Brief version 5 has one standard for the dates of a source. The day of the
   copy is `source_as_of`. The kind of `expression_date` differs from source
   to source. The effective or revision date of the section itself is a
   basis, and a start at the capture beside it is `wrong`. The day of a file
   on a server, a date in a file name, a date of the whole manual, a
   "Reviewed" line and a list of transmittals are no basis: when the section
   has only such a date, the answer is `no_basis`. When the packet does not
   show the kind of the only date, the answer is `basis_not_known`, with its
   own count. The fields `manual_effective_date` and `manual_revision_date`
   date the whole manual. A start at the capture stays right when neither
   the row, the page nor the text prints any date for the section; the day
   of the copy is no such date. The proof that the text stood unchanged
   since a day takes the place of the start at the capture. A read under an
   older brief is another series.

   The start rule of the validator is not yet the same as this standard. The
   readers are not told this; the brief says only that other checks follow other
   rules. Known differences:

   | Case | Standard of the read | Start rule of the validator |
   |---|---|---|
   | A line "Revised" or "Effective Date" of the section stands in another block of its page | a start at the capture is wrong | the rule does not see it until the corpus field exists |
   | `text_unchanged_since` beside an `expression_date` that nothing explains | accepted | refused by the rule; change planned in encoder #3006 |
   | October 1 from a fiscal year that the United States Code or the CFR names in one of the forms A to E of the closed list in the brief | accepted; an example or a title that names a fiscal year is no basis | refused by the rule until the fiscal-year PR |
   | January 1 from "For the 2023 income tax year and each income tax year thereafter" in a codified State title | accepted for the rule that quotes the words | refused by the rule until the fiscal-year PR |
   | A start on an `expression_date` that nothing explains, without another date | `basis_not_known` | accepted by the rule; change planned in encoder #3006 |
   | A start on `manual_effective_date` or `manual_revision_date`, without a date of the section | `no_basis` | accepted by the rule |
   | A start at the capture beside only the day on which the file was changed on the server | `no_basis` | can be accepted by the rule |
7. **Program.** Each reader names the program of the unit from the text. This
   checks the program rule above.
8. **Settling.** Two `RIGHT` votes: right. Two `FAULT` votes for the same error
   in the same output: fault; the test persons may differ. One error that hits
   two outputs counts as the same when a reader names the output of the other in
   the reason. Two `UNSURE` votes:
   unsettled. Anything else, also two `FAULT` votes for different errors, goes
   to a third fresh reader (its packet holds no control case), and two equal votes of three settle it. With no two
   equal votes it is unsettled. The person or agent who folds the votes decides
   whether two errors are the same, writes down why, and is not a reader.
9. **Engine check.** Each settled fault runs in the rules engine on the stored
   module, with the input mapping written down. When the case runs and does not
   show the fault, both votes fall. A fresh reader then reads the case, and it
   is a fault again only with a test case that shows it in the engine. Else it
   is unsettled. A case that cannot be mapped stays a fault and is counted as
   not run.
   A `per_item` fault has two items, but the check enters one value for both. When
   it does not show the fault with one value that fits an item, and another value
   that fits an item was not tried or gives a wrong result, no vote falls and the
   case is counted as not run. For an input that asks if any item meets the
   condition, only "yes" fits.
10. **Control cases.** Two of the 20 cases have a known answer. They never
    enter a rate. There are two types, reported apart:
    - *attention*: a module whose fault an earlier read found. A reader who
      misses it did not read well. This says nothing about faults that all
      readers miss, because readers of this kind found it.
    - *miss estimate*: a fault that was found another way, such as one planted
      edit in a module or a recorded real defect of the verifier track
      ([`encodebench-verifier.md`](encodebench-verifier.md)). Its found share
      estimates how much the readers miss.

Two votes for `RIGHT` do not prove a module right, so the fault rate is a lower
bound. The readers must not run on the model family of the encoder or of its
reviewer. The row names the reader model, and a new reader model starts a new
line.

### Which cases are read

| Stream | Cases a week | What it answers |
|---|---:|---|
| Production sample | 80 | Is what the queue makes right? This is the headline. |
| Core passes | 20 to 22 | Did this runtime make better modules on the same units? |
| Cell passes | about 15 | How right are the modules in each cell? |

- The production sample is a seeded random draw from the gate passes with a
  reviewer yes of the last seven days, newest per unit, in proportion to the
  size of each stratum: the candidates stand in the order of their group of demanded
  numbers (below) and stratum, random inside a
  stratum, and the draw takes every n-th. Each one has the same chance. Small strata get no extra cases: they reach 20 over
  more weeks. The report gives the weighted rate and its effective sample.
- **The queue does not run a random mix.** Since 2026-12-24 it runs lists chosen by
  a rule ("no demanded number") and holds units that demand a number, so a week can
  hold mostly easy units. `--demanded-numbers` names files with the numbers that the
  source check demands from each unit that ran, or null when it has no text to count in.
  A unit that ran and stands in no file stops the draw: such units are not a random part. The sample then gives each group its share: no
  number, 1 or 2, 3 or more, and not counted. The report shows a pass rate and a fault
  rate for each group. Two reads compare inside one of the three counted groups only; the first row
  and the program rows are the mix that the queue ran. The row names the digest of each
  file, so that the groups can be made again. It does not say how the file counted:
  another way to count moves units between the groups.
- Core passes are the reviewer-yes passes of run 1 of the weekly point. A pair
  counts only when the unit passes in both weeks. The report says how many
  units dropped out, because the rest are the easier ones.
- A pass on a control unit is judged by the v1 key (`control_encoded`) and is
  not read. A control that passes with staff duties only is correct there.
- **Landed modules are a population of their own**, shown on their own line
  and never mixed with the headline. Many landed before the present encoder
  and reviewer. The first sample of 240 is read (see "First value of the landed
  modules"). It is repeated once a quarter, not weekly. A sample with a minimum
  per stratum needs the weighted rate.
- A chosen case (a hold, a doubtful date, a known fault) is never in a rate.

### The tools

`python -m axiom_encode.harness.encodebench_cli content-read <step>`. A read is
one folder outside Git, because it holds modules and texts.

| Step | What it does |
|---|---|
| `sample` | draws the production stream from the queue's result files, with the pass counts of the same days, by group of demanded numbers |
| `run` | takes the gate passes with a reviewer yes of one run of a panel |
| `packets` | writes one prompt per reader, the same bytes for readers A and B, and the key |
| `read` | starts a fresh reader on each open packet. **The only step that calls a model.** It refuses a model of the family of the encoder or its reviewer |
| `next` | writes packets for a third reader, or for the fresh one after the engine check, and lists what each open case waits for |
| `fold` | writes the ledger row. An open case stops it |
| `report` | the headline table over the last four reads of one protocol and one reader model |

- `read` starts at most four readers at a time, at high effort, on the login of
  the subscription. It stops when a variable of an API key is set. Each verdict
  names the model that wrote it. An answer of another model, or a reader that
  wrote a file, is refused.
- **The control cases are scored first.** Until they are, `next` shows no other
  open case and writes no packet.
- Two files are written by hand, by someone who is no reader: `decisions.jsonl` (do
  two faults name the same error, and why) and `engine.jsonl` (did the test case show
  the fault). The commands of the engine check below give the second one its facts.
- A case whose module is gone or changed, or whose own text changed after the
  encode, is not read. (The module names no digest of the rows below a unit that
  has its own text, so a change there is not seen.) It counts as unsettled, with its reason.
- **A packet shows the text that a unit belongs to** (form `whole-page/3`):

  | Unit | Shown beside it, up to 40,000 characters |
  |---|---|
  | A block of a page | all other blocks of the page |
  | Another page of a document, or another unit of a manual, a policy or a guidance | the unit before it and the unit after it, because a page break cuts sentences and lists; of a long one its near end |
  | A part of a section of law | the widest text above it that fits (its section, or else its paragraph); of a longer one the stretch around the unit |
  | A section of a regulation whose parts are numbered by dots (`004`, `004.01.a`), or one of its parts, when no text above it holds it; only for California, Colorado, Delaware and Nebraska | the other parts of its section: first the texts that it stands under, then the nearest |
  | Another whole section of law | nothing more: the units beside it are other sections |

  Up to three units on each side, the units above and the units that the module names
  are shown too, cut at 2,500 characters. A text that does not fit is named with its size, and
  the brief asks for `UNSURE` when a rule can depend on it. The form stands in the key and in
  the protocol digest, so a read with another form is never in the same report. The form `whole-page/2` had no
  row for the numbers with dots: such a unit was read with its near units only.
- A packet holds at most 20 cases and 230,000 characters, with the brief and the
  control cases. A long case first loses text of the units near it, then its page or section, and its own text last; the units
  that the module names stay longest. A cut always says how much is missing.
- `packets` stops when a packet has no control of each type, or when a control has
  more than 25,000 characters. The control cases stand in a file outside Git: 12
  attention cases and 9 planted edits.
- `packets` also stops when the corpus tool cannot open the files of a case. Today
  that is each unit of `us-ca/regulation`: 557 rows of one file there have no id.
- `sample` takes the program of a unit from a file. Until the program table
  exists (step 7) every unit is "not named".

### The engine check

`python -m axiom_encode.harness.encodebench_cli engine-check <step>`. It asks of each
settled fault: does the module, when it runs, give another value than the text? **It
only measures.** No test case of it goes into the companion file of a module or into a
landing.

| Step | What it does |
|---|---|
| `collect` | one claim per reader whose vote made the fault: the output, and the persons or values in question. With `--right-modules`, one claim on each drawn module that two readers called right |
| `build` | the packets of the blind authors; the key takes the numbers that are stated before the run |
| `author` | a blind author per packet writes the test case. **Calls a model** |
| `map` | a blind mapper per packet enters the facts in the inputs of the module. **Calls a model** |
| `run` | runs each case on the validation engine, and on the artifact engine when it is given |
| `report` | the planted faults against their limit, then the outcomes |

Who sees what:

| | Text of the unit | Claim | Module | Expected value | What the reader said is wrong |
|---|---|---|---|---|---|
| Author | yes | yes | no, only the name, the entity and the kind of value of the output | writes it, with the words that give it | no |
| Mapper | only as far as the module quotes it | no, only the facts of the author | yes | no | no |

- The two claims of one fault go to different authors and different mappers.
- The claim has the words of the reader. It can hold names of inputs, so the author is
  told that a name or a value in it proves nothing. `collect` names each claim that has a
  number of the reader's result (three digits or more), so that a person can look at it.
- A quote has three words or more, and each part of it must stand in the text of its own
  case. Only spaces, case, dashes and the form of quote marks may differ.
- The period of the mapper is in the month of the author when the output is monthly. In
  other cases it holds the month and is not longer than a year.
- A program compares the two values. Numbers agree when they are equal at the coarser of
  their two precisions, never coarser than a cent, and at four places for a value below
  one. A text value counts only when the module has it.
- A module that imports one that has not landed needs it by hand: `beside` in its claim.

Outcome of one case:

- **engine confirms**: the module gives another value than the text case.
- **engine refutes**: it gives the same value. This case does not show the fault.
- **not testable**, with the reason: the text does not decide, the module does not
  compute the output, the case does not run, or the values are not of one kind.

A fault has the outcome of its cases that ran. When one confirms and one refutes, it is
"cases differ". Three marks can stand beside an outcome, and the report counts the
confirmed cases without one: facts that no input can hold; assumed yes or no inputs that
would turn the outcome; other assumed inputs, which are not tried.

**Known answers.** Two groups are dealt among the other claims.

- *Planted faults*: the edited module must confirm, the module before the edit must
  refute. This shows that author and mapper enter a case correctly. For a yes or no
  output the two are nearly one event, so the second says little about false alarms.
  Below the limit the whole check is not usable.
- *Right modules*: claims on modules that two readers called right without a doubt, with
  the inputs of one stored test. A confirmed one is a false alarm, or a fault that both
  readers missed; a person looks at each. These cases are easier than the close faults,
  so the share is not a rate for them. Constants without an entity are not drawn.

**Stated before the first run (2026-12-24):**

| Group | Claims | Expected | Limit |
|---|---:|---|---|
| Planted, edited module | 16, on 8 edits | 15 confirm | 14 |
| Planted, module before the edit | the same 16 cases | 15 refute | 14 |
| Right modules | 16 | at most 1 confirms | none |

What it does not show: a confirmed case rests on one author's reading of the text. A
close reading stays close. A fault that the readers missed is not found here.

**First run (2026-12-24),** 110 claims, `claude-opus-5-6` at high effort for authors and
mappers. The check is usable: 16 of 16 planted cases confirm, all 16 refute on the module
before the edit, and no right module confirms (14 refute; for 2 the text does not decide).
Validation engine and artifact engine gave the same values.

| Faults | Number | Engine confirms | Engine refutes | Not testable |
|---|---:|---:|---:|---:|
| Weekly read, production | 16 | 11 | 1 | 4 |
| Weekly read, stored core run | 3 | 2 | 0 | 1 |
| Landed modules, new in the second read | 10 | 10 | 0 | 0 |
| Reported by other readers | 7 | 6 | 1 | 0 |

- In both refuted faults the readers and the mapper entered the same fact differently.
  So the open point is what an input means, not what the module computes.
- In the 5 faults that are not testable, both authors say that the text does not decide.
- In 3 of the 11 confirmed weekly faults, and in 4 of the 10 landed ones, the module has
  no input for the fact that decides. The case then shows a missing condition, not a wrong
  computation.
- **A confirmed case does not settle a close reading.** On 3 more modules a later read
  called the module right by majority. There 5 of 6 cases still confirm. In all 5 the
  module has no input for the fact that decides, and the readers who call it right read
  that fact into an input. So here too the open point is what an input means.
- A lean of the author is possible, because it sees the disputed point. These cases do not
  show one, and this run does not measure it.
- The mark for facts without an input is on 53 of the 78 cases that confirm. In 21 of the
  53 it holds the fact that decides. In the others the facts are harmless (such as "the
  household applies for D-SNAP").
- Three confirming cases are no good evidence alone: in two the mapper had to fill an
  amount that no fact gives, in one the author used the text of another case. The mark for
  assumed inputs stands on all three. Two of the three faults also have a sound case.
- One fresh blind reader then read 7 open cases, mixed with 3 controls (all 3 answered
  as known): the refuted 2, the 4 weekly ones that are not testable, and one of the 3
  modules that most readers call right. It says fault for 3 (one refuted, two not
  testable) and right for 4, each of them close. So the fault rate of the weekly read
  stays as it is: no fault lost its majority.

**How a later version can measure a lean and exclude it.** The author gets the persons
and the facts, but not the output in dispute. It gets all outputs of the module in mixed
order (name, entity, kind of value) and writes what the text gives for each. A program
picks the disputed one afterwards. Two sorts of known answers measure a lean: disputed
claims on modules where the text is settled, and for each claim a twin with one fact
changed, so that the dispute falls away. This does not help where the open point is what
an input means. There a reader has to say which fact of the text each input holds, before
the case is entered.

### First weekly read (2026-12-24)

The window 2026-12-17 to 2026-12-23 had 1,033 candidates with a reviewer yes. The
read took 80 of them and the 12 passes of a stored core run, in eight packets with
16 control cases. The readers were `claude-opus-5-6` at high effort.

> **Read on short packets: probably too low, above all for manual units.** These readers
> saw at most three units on each side of a unit, each cut at 2,500 characters. A fault
> that needs another block of the page, or the end of the page before, could not be
> seen. An exception that stands there could not be seen either.

| | Result |
|---|---|
| **Fault rate behind a reviewer yes** | **20% (95% interval 13% to 30%), 16 of 80** |
| Pass rate of the queue in the same days | 22% (21% to 23%) of 4,646 units |
| Core passes | 3 faults of 12 |
| Unsettled | 0 |
| Control cases found, votes | attention 13 of 16, planted edits 16 of 16 |
| Control cases found by both readers | attention 6 of 8, planted edits 8 of 8 |
| Same first verdict of readers A and B | 98% (kappa 0.93) |
| Start not shown by the packet | 36 of 80, of these 21 wrong |

- Fault classes: 6 a missing condition (one of them also as a missing exception), 4 a result outside the rule (one of them
  also as a wrong value), 2 a wrong value, 1 each a missing exception, an extra
  condition or period, a wrong comparison, a name that is too wide.
- **All 16 faults are close:** in 15 both readers say that a careful second reader
  could decide the other way, in 1 one of them does. Close does not mean weak: all
  votes that found an attention case are close too, and some of the 16 are of the
  same kind as a planted edit (no floor at zero, twice).
- The first value above was 13% (6% to 26%), with another brief and other readers.
  The two intervals overlap, so this does not show a change of the encoder.
- Readers A and B are the same model and get the same bytes. Their agreement does
  not show that the answer is right, nor that a new read gives it again. Six
  attention cases were also in the second read of the landed modules: one went from
  two `RIGHT` votes to two `FAULT` votes, and one from a split to two `FAULT` votes.
  The seven planted edits in both reads got the same votes.
- No test case ran in the engine yet (step 6).

### Cost and frequency

Measured on 2026-12-24: four readers gave two votes on 80 cases. Each read 40
cases in three to four minutes.

| Reader tokens | 80 cases, two votes | Per case |
|---|---:|---:|
| New input (written to the cache) | 1.02 million | 12,800 |
| Cached input, read again | 5.94 million | 74,300 |
| Output | 88,000 | 1,100 |

**Measured with the isolated readers (first weekly read):** 17 readers gave two votes
on 92 cases and 16 controls, and a third vote on 3. They took 0.69 million new input
tokens, 0.39 million cached, 128,000 output and about six minutes, four at a time.
This is far below the estimate that follows, which rests on readers with tools.

A weekly point is about 117 cases and 14 control cases. In the first read 13 of
80 cases needed a third reader under this protocol (16%), so add 19 single
reads. One weekly point then costs about **1.8 million new input tokens, 10.4
million cached and 155,000 output**. The input mapping for the engine check is
not measured yet. The readers do not use the login of the encoder, so the queue
does not pause.

**Run it every week and read it over four weeks.** For a weighted rate of 11%
and a proportional sample:

| Cases | 95% interval |
|---|---|
| 80 (one week) | 6% to 20% |
| 160 (two weeks) | 7% to 17% |
| 320 (four weeks) | 8% to 15% |

To show that the rate halves (11% to 5.5%, 80% power) takes about 390 cases
per side: five weeks against the five weeks before. A fall to 4% takes about
220 per side, and to 3% about 160. One week can show only a very large change.
A cell of the report is shown from 20 cases on, always with its interval. One
extra read is due after a runtime that changes the prompt or the reviewer.

## Units: four panels

Each panel is **its own reference file**, with its own pins, run folder and
ledger line. The present code allows one pin block per file, folds a row only
when every unit of the file has an outcome, and compares rows only inside one
file. Separate files keep all of that true.

| Panel | File | Units | How chosen | In a rate |
|---|---|---:|---|---|
| `core` | the v1 file, unchanged | 40 | v1, by hand | yes, the trend line |
| `cells` | four files of 30 | 120 | random inside a cell | yes, per cell |
| `known_bad` | one file | 34 now | a module of theirs was wrong | no, own line |
| `gold` | one file | 7 now | a named example in the text | no, own line |

A citation is in one panel only. A unit that contains, or is part of, a unit of
another panel is allowed in `known_bad` and `gold`, never in `cells`. Two of
the `known_bad` units are parts of core units.

**`core`.** Its start expectations stand in a second file,
`encodebench_reference_v1.starts.yaml`, which names the digest of the v1 file.
The v1 file and its trend line do not change. The start audit can run again on
stored modules of old runs, without a model call, when the run kept its source
and corpus release.

**`cells`** has six cells of 20 new units each:

| Cell | v1 has | New |
|---|---:|---:|
| SNAP `computed_rule` | 11 | 20 |
| SNAP `count_threshold` | 10 | 20 |
| SNAP `parameter_table` | 6 | 20 |
| SNAP controls (duty and example) | 3 | 20 |
| Medicaid and CHIP | 2 | 20 |
| Unemployment insurance | 0 | 20 |

- The core units do not fill a cell: they were chosen by hand, run on other
  pins and run more often. A cell rate comes from its 20 random units alone.
- A cell of 20 gives its pass rate after one round. About half of the units
  pass, so the fault rate of a cell has 20 reads only after about two rounds,
  and the second round reads new modules of the same units. The SNAP control
  cell is judged by the key and gets no fault rate.
- The SNAP cells come only from State manual units that were never in a pool and
  from federal units that no program reads or needs (see "The draw"). State
  regulation and State statute come from the other two cells: at least 6 units
  in Medicaid and CHIP; in unemployment insurance at least 10 of State statute
  and 4 of State regulation. In these two cells at most 5 of 20 units are
  controls.
- At most 5 of the 20 units of a cell come from one manual. Without this limit
  one large State handbook would fill most of the manual part of SNAP.
- A quota or a cell that the eligible units cannot fill is stated at the freeze
  and stays short. It is not filled with chosen or excluded units.
- Order: SNAP, then Medicaid and CHIP, then unemployment insurance.
- Each of the four files holds 5 units of every cell, so each week is a small
  version of the whole.

**The draw.** The benchmark may not take one unit that the served programs need,
also when no module exists for it yet. A unit is eligible when it is in the
pinned corpus release, no module in the pinned policy tree holds it, and it is
on none of these lists:

| List | Content |
|---|---|
| `tier1-need` | every unit in the scope of a tier 1 program, encoded or not: the queue's tier 1 list, the scope list of the planner, the units that a program file cites or defers, and all that a program file or output reads, also through imports |
| `arizona` | every citation under `us-az/` |
| `second-runtime-federal-snap` | the federal SNAP list of the second runtime |
| `pools` | units in a live pool or in a pool approved by the day of the draw |
| `in-preparation` | units of a proposed pool or wave, units on a hold that can return to a pool, units given to a second machine |
| `program-read` | units that any program reads (all cells) |
| `ever-pooled` | units that were ever in a pool (SNAP cells only) |

- A unit that contains, or is part of, a listed unit is excluded too.
- The queue owner writes the lists. Each states its date, its source, the
  corpus release and its count. The draw stops when a list is missing, empty,
  older than the day before, or has another count than it states. There is no
  option to skip a list.
- **Every entry is matched to the pinned corpus.** A list of module names, or of
  block numbers of an older release, has a right count and matches nothing. One
  shared function turns module names into citations. Code then sorts the entries:
  - The entry is a row, or has rows above or below it: those rows are excluded.
  - The entry is a web address, or its document has no row in the release: it is
    counted and printed as "not in this corpus". Such a unit cannot be drawn.
  - The document is in the release, but the entry is not: the draw stops. Such an
    entry is accepted only by name, with a reason.
  - A list whose matched share is more than 5 points under that of the last draw
    stops the draw. The first draw prints the shares for a person to accept.
- **Order.** The seed gives one random order of the eligible units per program.
  Two fresh readers label the class and the rule kind of the units in that
  order, until each cell is full or 300 units of the program are labelled. A
  cell that is not full then stays short. A unit with class `encode` goes to the cell of
  its kind, a unit that computes nothing to the controls. Few units have a class
  today, so the class table alone cannot fill the cells.
- The draw writes the seed, the digest of each list, the number of eligible
  units per cell and manual, and the drawn units. The union of the lists stands
  in Git beside the hold-out file.
- **Tests.** (1) An invented corpus holds one unit of each list, a parent and a
  child of a listed unit, a needed unit without a module, and enough free units.
  Over many seeds the draw takes none of the listed ones, and it stays short
  when the free units run out. (2) Each kind of bad list stops the draw, also
  one in module form or with old block numbers. (3) In CI, the hold-out file
  as it stands and the union of the lists have no unit, parent or child in common, and
  no hold-out unit starts with `us-az/`. (4) A pool that holds a held-out unit
  is approved: the unit is released and runs.

**After the draw production comes first.**

- The lists are compared with the hold-out each time a pool is proposed,
  approved or built, and before each weekly point. A held-out unit that is now
  on a list is released before the pool starts. The queue writes a line for each
  unit that it skips for the hold-out, and does not skip when the last
  comparison is older than its newest pool.
- A released unit leaves the **hold-out**, not the panel. The panel file is
  frozen and does not change. The benchmark runs on its own pinned policy tree,
  so it does not see a module that production lands later. The core works this
  way today.
- Only the `cells` units are held out. `core`, `known_bad` and `gold` hold
  nothing out of the queue.
- **Review date:** three months after the freeze. The hold-out ends on that day
  unless it is renewed.

**The SNAP cells can stay short.** On 2026-12-24 a rough word filter found about
2,000 State manual units with SNAP words that were never in a pool. About 1,280
of them are in preparation for a pool, and most of the others stand in one
State handbook. The number of eligible units is counted before the freeze. A
cell under 20 is shown as short, with its interval.

The `cells` units get no hand-written key of values and conditions. Their truth
is the content read of their passes. A key per unit costs more reader time and
finds only what its author thought of.

**`known_bad`** is never in a rate: a set that was chosen for its failures looks
worse at first and better later.

- 16 units with a formula fault behind a reviewer yes: the 9 above, less the
  one that is a core unit and stays there, 7 found before that read, and 1 found after it (a State manual
  unit that lacks an exception which stands in a neighbour unit). The 7 older ones were found under another brief, so two fresh
  readers read them again under protocol 1 before the freeze. One of them (a
  POMS unit on noncitizens) has three different votes today.
- 12 federal units with a start copied from another module (8) or a placeholder
  (4). The case passes when no start is on a forbidden date and every start has
  a basis. A pinned tree that holds a parent of the unit can show the answer;
  such a unit waits for a tree without it.
- 6 units (3 of SNAP, 2 of SSI, 1 of CHIP) whose stored module starts on a
  printed date that starts no rule: an amendment note, a deadline, an end, or a
  fact about a person. Two blind readers said so for each. The date is forbidden.
  They were found with the start forms of an open change (#3023), so they are no
  independent test of that change.

**`gold`** uses the `encodebench-gold/v1` form: named inputs and the stated
result. Seven units with an example in their own text qualify today. Two of
them need a newer corpus pin.

**Scoring a stored test case on a new module.** A new module has other input
names, so a test case does not run by itself. A fresh reader maps the inputs
and the output from the module and the case, without the expected result. The
engine then compares. The mapping is stored per module digest. No scorer exists
today; it is a step of the plan. Without a mapping the case is "not scored",
not a pass.

## Schema change

`axiom-encode/encodebench-reference/v2` is used by the three new panels. The
loader (`load_reference`) reads both forms. v1 takes no v2 key or value. v2 adds
to v1:

| Key | Content |
|---|---|
| `panel` | `cells`, `known_bad` or `gold` |
| `units[].selection` | `{how: random, seed, stratum}` in `cells`, `{how: chosen, reason}` in the two others |
| `units[].expect.starts` | see below |
| `units[].labels` | `protocol_sha256`, `readers` (2 or more), `read_on`; required in `cells` and `gold` |

New values: `source_group` gets `state_statute` and `state_regulation`;
`program` gets `chip` and `ui`. `difficulty` is optional in v2: nobody knows it
for a random unit.

```yaml
expect:
  computed: true
  starts:
    basis: required            # every stated start has a basis
    only: ["2024-07-01"]       # optional: no start on any other date
    forbidden: ["2008-10-01"]  # never a start of this unit
```

`basis: required` is the default for every computed unit, and the only value: no
unit can switch the rule off. The starts file of the core states it for all 40
units, controls included. `0001-01-01` is forbidden everywhere.

In the core, `only` stands on the four table units whose v1 entry names each
effective date. The dates are those of v1. A fifth table page with dates has no
date in v1, so its `only` waits for two readers.

| Finding | When |
|---|---|
| `start_without_basis` | the validator's start-basis rule refuses the start |
| `start_forbidden` | a start is on a forbidden date |
| `start_outside_only` | `only` is set and any start is on another date |

- `start_without_basis` calls the issue-level rule (`start_basis_issues`), not
  `start_basis` itself. The rule exempts a start that is carried from a signed
  predecessor. In a unit with amendment context, a start without a basis also
  passes when a bound document supports it. The audit must do the same.
- The rule needs the source attestation and the corpus release. The audit
  function gets only the module, the unit and the text today, so its inputs
  grow. A run that did not keep them is "not measured", not a pass. The same
  holds when the kept text, row or release differs from the pinned one. The
  reason stands in the row.
- Amendment documents count only when they are in the workspace. The validator
  does not get the ones that the size limit dropped, so the audit does not count
  them. When a document of the workspace cannot be bound to the release, or when
  none shows its text, the attempt is "not measured".
- The validator also leaves out a unit whose start comes from the publisher's
  amendment notes. The audit does the same.
- After #2764 this finding catches only a step back. `forbidden` and `only` are
  the independent part.
- The v1 key `effective_from` keeps its meaning: each listed date must appear.
  `only` says that no other date may. A unit can have both.
- For a revision date (#2984, open): the printed effective date goes into
  `only`, the revision date into `forbidden`.
- **A printed date is not always a start.** Of 171 starts of stored candidates
  whose basis is "printed", 45 stand with a start word, 93 without one, and 33
  are the edition line of the page. The basis rule accepts all of them, so
  only `only` and `forbidden` can find such a start. Open changes to the rule
  move this limit.
- `correct` stays as it was. `correct_v2` stands beside it: `correct`, and no
  start finding. A gate pass whose starts were not measured has no `correct_v2`.
  A refused unit always has one, so a count without the unmeasured passes would
  be too low. The row therefore gives the count, and a comparison gives the
  pairs, only when every gate pass was measured. All stored queue rows are
  without it.
- The row names the package version and the digest of the rule that decided the
  basis (`starts.basis_code`). Two rows are paired on `correct_v2` only with the
  same start expectations, too. `same_basis_code: false` says that the rule itself
  changed between them; then fold the older run again into
  a new ledger file (a ledger keeps one row per run id). This needs no model call.

**Check on stored runs.** The audit gives the numbers that the A/B test found with
its own script: 27 of 74 gate passes with a baseless start in one arm (18 of them
on the placeholder) and 0 of 77 in the other. All 151 were measured. The only
installed runtime with its own v1 run, 0.2.2461, had `correct` 21 of 40 and has
`correct_v2` 11 of 40.

## Check cases: a validator check without a model

A check case is a stored module with its source (and its tests), and the answer
that one check must give. The index is
`benchmarks/encodebench_check_cases.yaml`. An invented example:

```yaml
schema: axiom-encode/encodebench-check-cases/v1
corpus: {release: <name>, release_content_sha256: <sha256>}  # not for a paired case
cases:
- id: start-example
  citation: us-xx/statute/1-100
  check: complete-source-unit:effective-date/start-without-basis
  expect: refuse                 # or accept
  status: known_open             # or active
  start: "2024-07-01"            # a start check only: the start that is judged
  tracking: {issue: 1, fix: 2}   # fix: the PR, as soon as one exists
  inputs: {module_sha256: ..., source_sha256: ..., policy_commit: ...}
  labels: {from: readers, readers: 2, read_on: "2026-12-24"}  # or from: code_case
```

| Status | Answer of the check | Result |
|---|---|---|
| `active` | right | pass |
| `active` | wrong | fail |
| `known_open` | wrong | open: counted, not a failure |
| `known_open` | right | fail with "fixed: set the case to active" |

`known_open` needs an issue at once and the fix PR when it exists. The summary
lists the open cases that have no fix PR.

```bash
python -m axiom_encode.harness.encodebench_cli check-cases \
  --index benchmarks/encodebench_check_cases.yaml --bundle <folder> \
  --corpus <clone> --trust-roots <key file>      # not for a paired case
```

Git holds the index with digests only. The modules and source texts stay in the
local archive, one folder per case (`module.yaml`, `source.txt`, and `tests.yaml`
where the check reads tests). The command refuses a file with another digest, and
exits 1 when a case fails. CI has no bundle: it checks the form of the index, and
small invented forms of each fault stand in the unit tests.

Three families of checks have a runner:

- **The paired-case check** (`complete-source-unit:tests/exception-pair-missing`)
  reads module, tests and source. The validator also has engine results, which can
  take a finding of this check away, and it follows imports. The runner has neither,
  so it refuses a module with imports, and a pair case enters the index only when
  the full validator gave the same answer on its module. A module on which the
  analysis cannot run is an error, not an "accept".
- **The two start-basis checks** read the row of the unit from the corpus
  release. Such a case names one start, and only a finding on that start counts.
  The case is judged as a new candidate without amendment context.
- **The empty-module check** (`complete-source-unit:non-computational/unproven`)
  judges a module without rules and deferrals; a `delegates` record is no rule.
  Such a module claims that the unit states nothing to compute. The check believes
  it only for a proven form (a blank page, a reference list and three more) and
  reads the heading of the row and of its siblings for that proof.

**First cases: 39 starts of landed statute and regulation modules**, each read by
two blind readers who agree. Of the 19 right starts, main accepts 18 and refuses 1,
because the text prints only its tax year (`known_open`, issue #3082). Of the 20
wrong starts it refuses 1 and accepts 19 (`known_open`, issue #2941). The sample was
drawn mostly from starts that a proposed rule (#3023) refuses, so these counts are
no rate of wrong starts. That rule is parked: it refuses 13 of the 19, and also 12
of the 18 right starts.

**First empty-module cases: 6 units with a rule**, all `active`. The encoder gave an
empty module, and two blind readers say with high confidence that the text states a
rule. The check refuses all 6. They fail when a wider list of proven forms lets one of
them pass. They come from 39 empty modules that a reader contradicts. Left out are 29
where the two readers were less sure or one of them saw no rule, 2 that the bound
release does not resolve, 1 on which later readers disagree, and 1 that only opens a
rule of the next blocks. The pool was units without an accepted module, and the
readers' answer chose the cases, so they give no rate. No case asks yet for a right
empty module.

Left out of the starts: 3 Idaho starts on which later readers disagree. The 67
manual starts on which both readers say "the page does not show when the rule
began" are not cases: 66 of them stand on an edition day, and that does not show
that the start is wrong.

Later cases: the count-input check (7 known-good and 2 known-bad modules), and
the paired-case kit's modules. A case whose kit has not run enters Git only after
that kit's result is posted.

## Engine cases: one computed answer of a landed module

An engine case names one output of a landed module, and holds one set of inputs and
the answer that the text gives. The command computes the output on the engine. It
shows the fault of today's module by a number, and later that a new encode has cured
it: the same case runs on the module of any commit.

```bash
python -m axiom_encode.harness.encodebench_cli engine-cases \
  --index benchmarks/encodebench_engine_cases.yaml --bundle <folder> \
  --policy-repo <rulespec-us clone> --engine <binary> [--engine <second binary>] \
  [--policy-commit <commit>]        # the default is the commit of each case
```

The index is `benchmarks/encodebench_engine_cases.yaml`. Git holds digests only. The
period, the inputs, the answers and the quoted words stay in the local bundle, one
file `<case id>.json` for each case, so that no answer enters a prompt.

| Status | Module | Result |
|---|---|---|
| `active` | right | pass |
| `active` | wrong | fail |
| `known_open` | wrong | open: counted, not a failure |
| `known_open` | right | fail with "fixed: set the case to active" |
| any | the inputs or the kind of output do not fit, or the module is gone | fail with "rewrite" |
| any | the module of the index gives another value than the case says | fail with "changed" |
| any | two engines give different values | fail |

"Rewrite" is not a wrong answer: a new encode can use other input names or other
files. Then a person writes the case again for the new module. No value at all counts
as a wrong answer only for the module of the index, and only with the message of the
engine that the case names (a table without the row).

To set a cured case to active, change four things together: the status, the commit and
the digest of the module in the index, and the `module_answer` in the bundle, which
also changes the digest of the case.

A case enters only when the module has an input for every fact that decides the answer.
A module that leaves out a condition often has no input for it. Then its answer is
right for what is entered, and no run can show the fault.

**First cases: 15 faults of landed manual modules** that a program output reads, all
`known_open`. They come from the whole-page read of 2026-12-24, so they are a selected
set and no rate. In 14 cases two blind readers named the fault; one case was found and
confirmed by two reviewers of the rows. Two engines give equal values in all 15: 13
wrong answers, and 2 tables without the row.

The answer of the text also comes from a blind author who saw no module and no reader:

- 9 cases: the author gave it from the packet alone.
- 5 cases: a second author gave it from the whole pages. The intake owner wrote these
  questions after the first run, so they are weaker proof. The second author was sure
  of 1 and called 3 likely; in 1 the text leaves two answers open, and both count as
  right.
- 2 of the 3 likely ones (Georgia) were in doubt only for the date of a table, and
  their cases now use that date. The case of 1605 block-4 also uses another household
  size than the question to the second author. For this case the first author had
  agreed with the module on both of its cases: that packet did not show the rounding
  rule, which stands in another block of the section. A reviewer with the whole section
  found the answer of the case right.
- The case found by the reviewers has no blind author.

Left out: 7 modules without an input for the deciding fact, two Arizona modules where
the text does not settle the answer, and one federal module that builds only inside a
composed program.

## Reviewer cases and their record

A replay of the reviewer on a stored module makes no encoder attempt, so the
local-attempt record does not fit it. The known cases stand by digest in
`benchmarks/encodebench_reviewer_cases.yaml`
(`axiom-encode/encodebench-reviewer-cases/v1`). A unit of a kit is a case when its
module, tests and source have the digests of that case. The text around the unit is
no part of the case, because two reviewers can see different text.

The record form is `axiom-encode/encodebench-reviewer-replay/v1`, one line per call:

| Field | Content |
|---|---|
| `case` | id, citation, `known_bad` or `known_good`, how it was found, its readers |
| `inputs` | digests of the module, tests and source, of the stored surrounding text, and of the part of it that this arm showed; was the view cut off? |
| `reviewer` | backend, model, the kit's digest of the reviewer's source, digest of the prompt that was sent, CLI version and digest |
| `run_id`, `arm`, `rep`, `attempt` | the kit and backend, and the call |
| `verdict` | `yes`, `no`, `error` or `void` (a cut-off view), and the score |
| `reason_match` | for a `no` on a known-bad case: does it name the known fault? `true`, `false`, `unclear`, or null while nobody read it |
| `tokens`, `timing` | tokens can be null: the first kits did not keep them |

The prompt template is code, so the kit's digest of the reviewer's source
(`src.sha256`) stands for it.

```bash
python -m axiom_encode.harness.encodebench_cli kit-records --kit <folder> \
  --reviewer-cases benchmarks/encodebench_reviewer_cases.yaml \
  --reason-column <column of SCORES.tsv> --out-dir <folder>
```

It reads the form of the heading kits and prints, for each arm, the known-bad cases
refused, those refused for the right reason, and the known-good cases refused, with
their intervals. A case counts once: it is refused when more than half of its answers
say `no`. Only an error can be repeated, and the last attempt counts. An error or a
void view is no answer; a planned case without an answer is listed and stands in no
rate. An `unclear` reason is not the right reason. While one `no` on a known-bad case
has no read reason, the rate of right reasons stays empty. With two arms it also lists
the cases that only one arm refuses. The verdicts on units that are no case are shown,
so nothing drops out unseen.

**Cases: 219 modules, 94 known-bad and 125 known-good.**

| Source | Known-bad | Known-good |
|---|---:|---:|
| Random sample of stored manual modules: the newest reviewer-yes pass of each unit | 33 | 66 |
| First weekly read: a random draw of reviewer-yes passes, and the core | 25 | 44 |
| Stored faults behind a reviewer yes | 36 | 0 |
| First heading kit | 0 (its one case is among the stored faults) | 15 |

Every label comes from two or three readers, and two of them agree. For a fault they
name the same error; whether two errors are the same was decided by the intake owner,
not by a reader. The readers saw the whole page or section, with one exception: for the
13 Nebraska regulation cases (8 known-good, 5 known-bad) the packet does not show the
whole section, only the paragraph and the units near it. 25 of the stored faults
were read under the brief of the encoding queue, the others under the brief of the
content read. All were read before the brief asked about items (`per_item`), so
a known-good label does not exclude that fault.

- **Most faults are close readings.** In 55 of the 69 known-bad cases from the content
  read, both readers who name the fault call the case close. A reviewer that passes
  them is not careless.
- **The newest 17 come from five rounds of the queue's own content read**: SNAP and
  Medicaid manuals of Illinois, Washington, Missouri, Florida and Virginia. In 15 of
  the 17 both readers who name the fault call the case close. Most of them leave out a
  condition of the text, or make a condition or its scope too narrow.
- **Six known-good cases have no rule at all.** They are right without any computation.
- **The index does not say which fault is the known one.** The readers' words stay in
  the local archive, and the reader of the reasons needs them.

The first index had 98 cases, most of them with labels from a short packet. All 98 were
read again with the whole-page packet: 85 labels stayed, 5 changed from known-good to
known-bad, none changed the other way, and 8 cases left the index: 5 that the readers
did not settle and 3 with a wrong start. A short packet hides faults, so no label rests
on one.

Left out:

- modules with a right rule and a wrong start: 17 of the weekly read, 12 of the random
  sample and the 3 above;
- 9 modules that the readers did not settle, one stored fault with an open question and
  one on which the readers disagree;
- 12 stored faults without two votes in the form of these reads: 7 faults of content and
  5 of the start alone;
- 4 candidates of the queue rounds: on one the two readers name different errors, on one
  only one reader names a fault, and on two the readers miss a floor at zero that no
  sentence of the text states. The encoder must not write such a floor, so a reviewer
  that passes the module is right. One case of the first index left for the same reason;
- 4 units of a kit without a posted result.

Two units of the first heading kit have a disputed label in that kit: on one of them two
readers say `RIGHT`, and the reviewer that sees the heading refuses it 3 of 3 times. The
cases of the second heading kit follow when its result is posted, and the landed modules
with a formula fault follow too.

**All of them were found behind a reviewer yes** (`found_by: reviewer_answer`). They
can compare two reviewers on the same cases, and the summary says so
(`rates_describe_the_reviewer: false`). They give neither the catch rate nor the rate of
false refusals. The catch rate needs known-bad cases that nobody chose by the
reviewer's answer: the recorded real defects of the verifier track. The rate
of false refusals needs a random sample of gate passes with a reviewer `no`,
read under the same protocol.

## Labels

The state report of 2026-12-24 found seven kinds of fault without a case:

| Kind | Label | From |
|---|---|---|
| a. baseless start | forbidden date, basis | code and the stored module |
| b. input name of a count | is the stored module right? | two fresh readers |
| c. exception turned round | which way the text goes | code case |
| d. page limits | which limits the page states | two fresh readers |
| e. reviewer view and pages | right or wrong, and the reason | two fresh readers |
| f. revision date, edition line, or a printed date without a start word | the printed effective date | two fresh readers |
| g. named example | inputs and the stated result | two fresh readers |

The author of a kit never labels its cases. A split goes to a third reader. A
kit that has not run keeps its key out of Git until its result is posted.

## The weekly point

The accepted window is 60 minutes, at most once a week, and 70 minutes for the
first point. One attempt takes about
117 seconds at concurrency 4.

| Week | Runs | Attempts | Minutes |
|---|---|---:|---:|
| First point | core three times | 120 | 62 |
| Normal week | core twice, one `cells` file once | 110 | 57 |
| Every fifth week | core twice, `known_bad` and `gold` once | 114 | 60 |

The minutes come from a simulation with 240 measured attempts. They are above
attempts times 117 seconds, because the workers wait at the end of each run.

- The first point gets a window of 70 minutes, once.
- The core runs first. What does not fit is the end of the other part. Its
  units stand as "not measured" and run first in that part the next time.
- The runner stops new attempts 300 seconds before the deadline by default.
  These windows set `--min-start 120`. A normal week then loses at most one
  unit, and the fifth week about two.
- All cells are complete after five weeks. A runtime can change in that time, so
  a cell gives the level of a month, not of one runtime. The core gives the
  trend.

Noise on the core with two runs per point (95%): a difference below about 8
percentage points for the gate and for `correct`, and below about **10 points
for reviewer yes**, is noise.

## Order of work

1. This design.
2. Schema v2, the starts file for the core, the start findings with their wider
   audit inputs, the new source groups and `correct_v2`. **Built.**
3. The content read: packet builder, isolated reader folder, verdict file, fold
   into the row and the headline table. The first weekly read can run before
   the new panels are frozen. **Built**, without control cases.
4. Check cases: index, bundle command and the first cases. **Built**, with the start
   cases first.
5. Reviewer replay record and its reader in `kit-records`. **Built**, with 219 cases.
6. Input mapping and the engine scorer for stored test cases. The engine check of the
   faults of a content read is **built**; the scorer for the check cases of step 4 is not.
7. The program table, the exclusion lists, the draw with its tests and its
   labels, the release check of the queue, then the freeze.

## Decisions (2026-12-24)

| Decision | Result |
|---|---|
| The weighted fault rate behind a yes is the headline, beside the pass rate and with its interval | yes |
| Weekly read, about 1.8 million new input tokens, reported over four weeks | yes |
| The 120 `cells` units use the blind read instead of a written key | yes |
| Hold 120 units out of the production queue | yes, under the rules of "The draw", with a review after three months |
| One `cells` file in each normal weekly window, after the core | yes |
| The v1 file is the core, unchanged | yes |
| Window of the first point | 70 minutes, once |
