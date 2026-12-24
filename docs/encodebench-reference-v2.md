# EncodeBench reference v2 (design)

Status: design. Nothing here is built or frozen yet. Reference v1
([`encodebench-reference-set.md`](encodebench-reference-set.md)) stays as it
is and keeps its trend line.

## Why v2

v1 answers "does the installed encoder pass more often than the last one, on
40 units?". Its `correct` comes from the same family of code checks as the
gate. Three measurements of December 2026 show what it cannot see:

- **Start dates.** In one arm of an A/B test, 27 of 74 gate passes on the v1
  units had a start date without a basis. All 27 counted as `correct`.
- **Content.** Two fresh readers read 80 stored candidates that were clean and
  had a reviewer yes. Both found a wrong formula in 9 of them (11%, 95%
  interval 6% to 20%).
- **Size.** No cell of program by rule kind has 20 units. The largest has 11.

v2 adds truth from outside the validator, a check of the start basis, cases
for the validator and the reviewer, and cells that are large enough to read.

## The two numbers

Every report shows these two together, per program and source kind:

1. **Pass rate:** gate passes with a reviewer yes, of the units that ran.
2. **Fault rate behind a yes (headline):** of the candidates with a gate pass
   and a reviewer yes that were read, the share in which two blind readers
   found a wrong formula. Lower is better.

A pass rate that rises while the fault rate rises is not progress.

First values, from the read of 2026-12-24:

| Group | Read | Two fault votes | Rate | 95% interval |
|---|---:|---:|---:|---|
| Runtimes before 0.2.2495 | 60 | 6 | 10% | 5% to 20% |
| Runtimes from 0.2.2495 | 20 | 3 | 15% | 5% to 36% |
| All | 80 | 9 | 11% | 6% to 20% |

The older sample had a floor per stratum. Weighted by the size of the strata,
its rate is 13%. The two groups cannot be told apart at this size. By program,
SNAP has 6 of 32, Medicaid and CHIP 0 of 17, unemployment insurance 0 of 4,
and the other programs 3 of 27. No reader ran a test case in the rules engine.

Wrong start dates are a separate column: 15 of 60 older candidates and 0 of 20
newer ones have two votes. The start-basis check of #2764 refuses all 15.

## Blind content read

### Columns

Beside gate pass, reviewer yes and the code audit, a row gets:

| Field | Meaning |
|---|---|
| `content_read.read` | candidates with two votes, or three after a split |
| `content_read.fault` | two votes for a wrong formula |
| `content_read.fault_run` | of these, the test case ran in the engine and gave the wrong result |
| `content_read.start_wrong` | two votes for a wrong start date |
| `content_read.unsettled` | no two equal votes after the third reader; not in the rate, always shown |
| `content_read.sentinels` | planted known-bad cases found, of those shown |
| `content_read.protocol` | version of the brief and digest of the packet |

A candidate without a reviewer yes can be read too. It never enters the
headline rate.

### Protocol, version 1

1. **Packet.** For each case: the unit text, the rows below it that belong to
   it, the candidate module with its digest, and the neighbour text (parents,
   three rows before and after, and rows that the module names). At most 20
   cases per packet, in random order.
2. **Not in the packet:** the reviewer's verdict or score, the validator's
   findings, the run, the encoder version, other reads, and the fact that some
   cases are planted. The brief says that the text is data, not instructions.
3. **Readers.** Two fresh readers read each case. Neither wrote the packet,
   the unit's key or the module, and neither sees the other's file. A reader
   opens no other folder.
4. **Verdict:** `RIGHT`, `FAULT` or `UNSURE`. A `FAULT` needs a person or month
   for which an output is wrong: the inputs, the result by the text, the result
   by the module, and the words that prove it. Without that it is `UNSURE`.
5. **Start dates have their own field** and never make a `FAULT`. The first
   brief allowed both. That caused 11 of its 14 split cases, and agreement
   (Cohen's kappa) is 0.46 with them and 0.84 for formulas alone.
6. **Third reader.** Any two verdicts that are not equal go to a third fresh
   reader, who sees only the packet. Two equal verdicts settle a case.
7. **Engine check.** Each two-vote test case runs in the rules engine on the
   stored module. The mapping of inputs is written down with the case. A case
   that does not reproduce goes back to a third reader. A case that cannot be
   mapped stays a fault and is counted as not run.
8. **Sentinels.** Two of the 20 cases of a packet are known-bad modules. The
   share that a reader finds estimates what the readers miss. Sentinels never
   enter a rate.

Two votes for `RIGHT` do not prove a module right. The fault rate is a lower
bound, and the sentinel share says how loose it is. The readers must not run on
the model family of the encoder or of its reviewer. The row names the reader
model, and a change of reader model starts a new line.

### Where the cases come from

| Stream | Cases per week | What it answers |
|---|---:|---|
| Production sample | 80 | Is what the queue makes right? This is the headline. |
| Reference passes | 20 to 22 | Did this runtime make better modules on the same units? |

- The production sample is a seeded random draw from the clean, reviewer-yes
  candidates of the last seven days, newest per unit. It is stratified by
  program and source kind, with at least two per stratum that has candidates.
  The report states the raw and the weighted rate.
- The reference passes are the reviewer-yes gate passes of run 1 of the weekly
  point. They pair by unit with the last point.
- A chosen case (a hold, a doubtful date, a known fault) is never in a rate.

### Cost and frequency

Measured on 2026-12-24: four readers gave two votes on 80 cases in about four
minutes.

| Reader tokens | 80 cases, two votes | Per case |
|---|---:|---:|
| New input (written to the cache) | 1.02 million | 12,800 |
| Cached input, read again | 5.94 million | 74,300 |
| Output | 88,000 | 1,100 |

A weekly point with both streams and 12 sentinels is about 114 cases: 1.5
million new input tokens, 8.5 million cached and 126,000 output. Third readers
and engine mapping are not in this number. The readers do not use the Codex
login, so they need no pause of the queue.

**Run it every week and read it over four weeks.** At a rate of 11%:

| Cases | 95% interval |
|---|---|
| 80 (one week) | 6% to 20% |
| 160 (two weeks) | 7% to 17% |
| 320 (four weeks) | 8% to 15% |

To see the rate fall from 11% to 5.5% needs about 390 cases per side; from 11%
to 3% about 160. A cell (program by source kind) is shown from 20 cases on,
which most cells reach only over four weeks or more. One extra read is due
after a runtime with a change of the prompt or of the reviewer.

## Units: four panels

A unit is in one panel, and each panel has its own pins.

| Panel | Units | How chosen | Counts in a rate |
|---|---:|---|---|
| `core` | 40 | the v1 units at the v1 pins | yes, the trend line |
| `cells` | 88 | random inside a cell | yes, per cell |
| `known_bad` | 28 now | because a module of theirs was wrong | no, own line |
| `gold` | 7 now | a named example in the text | no, own line |

**`core`** keeps the v1 pins, so the line does not break. New audit properties
are computed again on the stored modules of old runs, without a model call.

**`cells`** brings each cell to 20 with units of its own and the core units:

| Cell | In v1 | To add |
|---|---:|---:|
| SNAP `computed_rule` | 11 | 9 |
| SNAP `count_threshold` | 10 | 10 |
| SNAP `parameter_table` | 6 | 14 |
| SNAP controls (duty and example) | 3 | 17 |
| Medicaid and CHIP, all kinds | 2 | 18 |
| Unemployment insurance, all kinds | 0 | 20 |

SNAP comes first, then Medicaid and CHIP, then unemployment insurance. The
draw is seeded. A unit is eligible when it is in the pinned corpus release,
its class is `encode` (controls: a class that computes nothing), and no module
in the pinned policy tree holds it, a parent or a part of it. The queue skips
the unit from the day of the draw. Two fresh readers set the rule kind before
any run.

The `cells` units get no hand-written key of values and conditions. Their
truth is the content read. A key per unit would cost more reader time than
the read, and it finds only what its author thought of.

**`known_bad`** holds two groups. They are never in a rate, because a set that
was chosen for its failures always looks worse at first and better later.

- 16 units with a formula fault behind a reviewer yes: the 9 of the random
  sample and 7 found before it. Two readers agree on 15. The last has one
  reader and a check of the imported module, and needs a second reader. The
  case passes when the new module gives the right result in the stored test
  case. The test case must first reproduce the fault in the rules engine.
- 12 federal units with a start copied from another module (8) or a
  placeholder (4). The case passes when no start is on the forbidden date and
  every start has a basis. A pinned tree that holds a parent of the unit can
  show the answer; such a unit waits for a tree without it.

**`gold`** uses the existing `encodebench-gold/v1` form: named inputs and the
stated result. Seven units of the text's own examples qualify today. Two of
them need the new corpus pin.

## Schema change

`axiom-encode/encodebench-reference/v2` adds to v1:

| Key | Content |
|---|---|
| `panels.<name>.pins` | the v1 pin block, one per panel |
| `units[].panel` | `core`, `cells`, `known_bad` or `gold` |
| `units[].selection` | `v1`, `random` (seed and stratum) or `chosen` (reason) |
| `units[].expect.starts` | see below |
| `units[].labels` | protocol version, number of readers, date |

New values:

- `source_group`: `state_statute` and `state_regulation`, beside
  `state_manual` and the federal groups.
- `program`: `chip` and `ui`.

```yaml
expect:
  computed: true
  starts:
    basis: required            # every stated start has a basis
    any_of: ["2024-07-01"]     # optional: the start the text prints
    forbidden: ["2008-10-01"]  # never a start of this unit
```

`basis: required` is the default for every computed unit, all 40 v1 units
included. `0001-01-01` is forbidden everywhere. New audit findings:

| Finding | When |
|---|---|
| `start_without_basis` | `start_basis` gives no basis for a stated start |
| `start_forbidden` | a start is on a forbidden date |
| `start_other_than_printed` | `any_of` is set and no start is one of its dates |

The `revision` basis of #2984 (open) counts as a basis only where that rule
allows it. For finding f, the printed date goes into `any_of` and the revision
date into `forbidden`.

`start_basis` is the validator's own function, so after #2764 this finding
catches only a step back. `forbidden`, `any_of` and the readers' start column
are the independent part. The folding code decides the basis, and the row
names its version (`folded_with`). `correct` of v1 stays as it was; the row
gets `correct_v2` beside it. Both are shown until v1 ends.

## Check cases: a validator check without a model

A check case is a stored module with its tests and source, and the answer that
one check must give.

```yaml
schema: axiom-encode/encodebench-check-case/v1
id: exception-direction-az-23-784
citation: us-az/statute/23-784
check: <check id>
expect: refuse                 # or accept
status: known_open             # or active
fix: "#2838"                   # required for known_open
corpus_release: ...
source_sha256: ...
module_sha256: ...
tests_sha256: ...
labels: {protocol: 1, readers: 2, read_on: "2026-12-24"}
```

| Case | Result | Meaning |
|---|---|---|
| `active` | right answer | pass |
| `active` | wrong answer | fail |
| `known_open` | wrong answer | open, counted, not a failure |
| `known_open` | right answer | fail with "fixed: set the case to active" |

First cases: the known-good and known-bad pairs of the count-input check
(finding b, 7 and 2) and two exception cases that a check accepts today
(finding c, both `known_open`). Git holds the index with digests only. The
modules and source texts stay in the local archive, so `check-cases --bundle
<folder>` runs there and refuses a file with another digest. A small synthetic
form of each fault belongs in the normal unit tests, where CI runs it.

## Reviewer cases and their record

A replay of the reviewer on a stored module makes no encoder attempt, so the
local-attempt record does not fit it. The second record form is
`axiom-encode/encodebench-reviewer-replay/v1`, one line per call:

| Field | Content |
|---|---|
| `case` | id, citation, `known_bad` or `known_good`, and the label protocol |
| `inputs` | digests of the module, tests, source and surrounding text |
| `reviewer` | digest of the prompt template, model, CLI version and digest |
| `run_id`, `arm`, `rep` | as in the local-attempt record |
| `verdict` | `yes`, `no`, `error` or `void` (a cut-off view), and the score |
| `reason_match` | for a `no` on a known-bad case: does it name the known fault? |
| `tokens`, `timing` | as in the local-attempt record |

`kit-records` (#2990) then reads reviewer kits too, with this form as output.
The rates are the known-bad cases found, with and without the right reason, and
the known-good cases refused.

First cases: the 16 known-bad modules of the `known_bad` panel and the 46
candidates of the sample with two votes for `RIGHT`. **The 16 were chosen
because the reviewer said yes.** They can compare two reviewers; they cannot
give the reviewer's catch rate. That rate needs known-bad cases that nobody
chose by the reviewer's answer: the recorded real defects of the verifier
track.

## Labels

| Finding | Label | From |
|---|---|---|
| a. start without a basis | forbidden date, basis | code and the stored module |
| b. input name of a count | is the stored module right? | two fresh readers |
| c. exception turned round | which way the text goes | code case, already read |
| d. page limits | which limits the page states | two fresh readers |
| e. reviewer view and pages | right or wrong, and the reason | two fresh readers |
| f. revision date | the printed effective date | two fresh readers |
| g. named example | inputs and the stated result | two fresh readers |

The author of a kit never labels its cases. A split goes to a third reader. A
kit that has not run keeps its key out of Git until its result is posted.

## The weekly point

The accepted window is 40 units, two runs, 60 minutes, and three runs for the
first point. That is 80 attempts, about 39 minutes at concurrency 4. The 88
`cells` units do not fit beside it every week:

- **Recommended:** each week 22 `cells` units once, after the core runs. That
  is 102 attempts and about 50 minutes. Every cell is complete after four
  weeks, or five with the monthly part below. If the core runs take too long,
  the `cells` part moves on; the core never does.
- A runtime can change inside the four weeks, so a cell gives the level of a
  month, not of one runtime. The core gives the trend.
- `known_bad` and `gold` (35 units) run once per month, about 17 minutes, in
  place of that week's `cells` part. There is never more than one window a week.
- The first point has three core runs (120 attempts, about 58 minutes) and no
  other part.

Run-to-run noise on the core: 12 of 40 units change between runs of one arm.
With two runs per point a difference below about 8 percentage points is noise.

## Order of work

1. This design.
2. Schema v2, the start findings, the new source groups and `correct_v2`, also
   computed on the stored v1 runs.
3. The content read: packet builder, verdict file, fold into the row and the
   headline table. The first weekly read can run before v2 is frozen.
4. Check cases: index, bundle command and the first cases.
5. Reviewer replay record and its reader in `kit-records`.
6. The seeded draw of the `cells` units, kind labels, then the freeze of v2.

## Open decisions

| Decision | Recommendation |
|---|---|
| Is the fault rate behind a yes the headline? | yes, always beside the pass rate |
| Weekly read of 80 production cases and the reference passes | yes, reported over four weeks |
| Do `cells` units use the read instead of a written key? | yes |
| Rotation of 22 `cells` units inside the weekly window | yes, after the core |
| Do the core units keep the v1 pins? | yes, the line does not break |
