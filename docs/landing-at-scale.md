# Landing encodings at large scale: structural plan

Status: **plan only.** No code, setting or workflow changes with this
document. Written 2026-12-11 after one Arizona SNAP landing waited a full day.
Times are America/New_York.

## Recommendation

The encoder produces candidates about four times faster than the landing path
accepts them. Between 2026-11-25 and 2026-12-11 the local queue produced 1,705
reviewer-approved candidates; eight merge trains landed 450 modules in the
same period. The limit is not the model. It is seven couplings, each of which
makes one unit wait for something that has nothing to do with that unit.

Build in this order:

1. **Stop self-imposed signing waits** (change 1, days). The signing workflow
   already signs from the last versioned encoder commit. The local dispatch
   driver does not use that. Fix the driver rule first; it costs nothing.
   In the same track, give the signing run its own GitHub read budget
   (change 7): a run that reads without a login failed on a rate limit on
   2026-12-11.
2. **Finish the re-pin stack in flight, then make RuleSpec validation
   incremental** (changes 3 and 2). Every landing pays about 4 h of pull
   request checks and about 4 h of merge-queue checks, whatever its size.
   This is the largest fixed cost per landing.
3. **Remove the person for each unit** (change 4): automatic signing
   (option B), a runtime install without a password, and a queue that does not
   live on one laptop.
4. **A permanent known-bad set for each gate** (change 5), in parallel from
   day one. It makes every later gate change cheaper to review.
5. **Select and land by program** (change 6), in parallel. Without it, the
   faster path lands modules that no program reads.

Changes 1, 4, 5 and 7 start at once and do not depend on each other; only
7.4 waits for the canary (4.2a). Change 2
depends on the re-pin stack (change 3, first half). The structural half of
change 3 (a pin for each file) comes last: the carry already removes most of
its cost, and it should be measured on the next re-pin before it is rebuilt.

### Where the coordinator's hypothesis was wrong

| Hypothesis | What the code and data show |
|---|---|
| Each encoder merge blocks signing until the version-bump pull request merges. | **Mostly wrong since 2026-11-24.** `version_provenance.signing_commit` signs from the newest versioned commit when the head waits for its bump, within limits (at most 5 merges, at most 4 h, no change to signing-lane files, no change outside the versioned and inert paths). Of 71 non-bump merges to encoder `main` from 2026-11-27 to 2026-12-11, 58 (82%) changed only paths that leave hosted signing open (classified by path with the module's own functions). The waits on 2026-12-08/09 came from the local dispatch driver, which refuses when the head of encoder `main` is not a bump commit. 13 of the 15 merges that paused that batch were tolerated by the workflow's own rule. |
| The pin-decoupling stack is still a draft (the coordinator withdrew this on 2026-12-11). | **Wrong for three of four parts.** axiom-encode #2097 and #2101 and `.github` #154 merged on 2026-11-12/13. rulespec-us has not adopted them: its toolchain still pins encoder 0.2.2248, and rulespec-us #2059 is a draft. So the effect in rulespec-us is the same as if the stack were a draft, but the missing work is adoption (re-pin steps a and b), not review of the stack. |
| A corpus release is a six-step serial event. | **True this time, not by design.** Steps a, d, b, c and c2 are a one-time migration (shared validator pin, pending waivers, verifier mode, carry switch, one allowance). After it, a re-pin is one configuration pull request, provided every attested unit carries. The structural defect is narrower: one unit whose text changed blocks the pin for every other unit. |
| The replacement lane will absorb changed units. | **Not near term.** Five code constants hold it off, the hosted workflow slice and the replacement-mode review are not built, and no replacement has landed through a lane. Do not plan scale on it before it has landed one unit. |
| Gate-loosening pull requests need a new benchmark. | **Mostly exists for one gate.** The replay benchmark pins 48 refused fixtures with 2,747 findings in a committed snapshot, and its required check already fails when a finding disappears. The EncodeBench verifier track has a seeded mutator (six defect kinds) and 171 real pre-fix defects. What is missing: *constructed* cases (the stored attempts did not contain the holes reviewers found), and any such set for the gates that are not the complete-source-unit analyzer. |
| Candidates are signed one at a time because the lane allows only one. | **Half wrong.** `MULTI_UNIT_PROMOTION_ENABLED` is `True` on `main`; one run may sign up to 6 new modules of one candidate pull request. But `docs/reviewed-pr-promotion.md` reserves the batch form for its hosted canary, and the canary has not run (its items 3 to 5 are open). The work left is the canary, not a new lane. |

## Measured cost today

Every number names its source. Estimates are marked.

| Measure | Value | Source |
|---|---|---|
| Queue output, 2026-11-25 to 2026-12-11 | 5,696 units attempted, 2,749 clean, 1,705 reviewer-yes, 115.2 runner-hours | queue ledger status file, 2026-12-11 5:59pm |
| Modules landed by merge trains, same period | 450 in 8 trains (17, 77, 14, 34, 64, 106, 59, 79) | titles of merged rulespec-us train pull requests #2404, #2651, #2667, #2752, #2929, #3216, #3332, #3550 |
| Train, opened to merged | 6.8 h to 30.0 h, median about 14 h (8 trains) | `createdAt` and `closedAt` of the same pull requests |
| rulespec-us merge-queue check | 4 h 00 min, 4 h 23 min, 4 h 29 min, 4 h 32 min | merge-group runs of Repository Checks for #3550, #3512, #3546, #3513 |
| rulespec-us pull request check | 3 h 16 min (#3550), 4 h 05 min (#3617) | pull-request runs of Repository Checks |
| Re-pin step a (one file) in the queue | more than 3 h, not finished | rulespec-us #3617, enqueued 2026-12-11 3:09pm |
| A three-file signed-manifest pull request in the queue | 4 h 25 min; the signing batch stopped while it was queued (18 units carried over) | rulespec-us #3512; coordinator log 2026-12-09 1:05pm |
| Share of a rulespec-us check that is the waiver audit | 74% (1,987 of 2,692 runner-minutes); setup 12.0 min for each of 52 legs | CI time analysis of 2026-11-23, run 45108093034 |
| Signing run, dispatch to end, with approval | median 11 min (179 successful runs, 2026-12-05 to 2026-12-09) | run list of `targeted-signed-reencode.yml` |
| Signing a batch of 100 | 79 signed in 15.6 h (2026-12-08 9:28pm to 2026-12-09 1:05pm) | coordinator log |
| Of that, signing closed for an encoder bump | 6.8 h (64 + 183 + 159 min) | coordinator log, same batch |
| Signing runs lost to the shared API budget | 8 runs, plus 1 run stuck without a runner for about 1 h | coordinator log 2026-12-09 |
| Bump pull request, opened to merged | median 94 min, range 82 to 179 min (21 bumps, 2026-12-04 to 2026-12-11) | merged pull requests on branches `automation/encoder-version-*` |
| Local runtime installs that needed a password | 14 versioned installs, 2026-11-13 to 2026-12-08 | runtime directories on the queue machine |
| Runtime lag on 2026-12-11 | installed 0.2.2426, encoder `main` 0.2.2437 | runtime directory; `main` |
| Queue stopped by machine sleep | about 9 h (2026-12-07/08) and about 11 h (2026-12-10/11) | coordinator log |
| Queue stopped by the subscription limit | about 30 h (2026-12-09 9:35am to 2026-12-10 3:45pm) | coordinator log |
| A built train not enqueued | about 22 h (agents at their weekly limit) | coordinator log 2026-12-10 3:42pm |
| Review rounds for a gate-loosening pull request | 4 (#2519), 3 (#2534), 3 (#2531) | coordinator log 2026-12-11 |
| Modules landed in the 60 days to 2026-12-09 that a program output reads | 0 of 416 | served-tree measurement of 2026-12-09 |

Reading: 1,705 reviewer-approved candidates against 450 landed means about
1,250 candidates wait. An ideal signing pass over 79 units, at 11 min and four
runs at a time, is about 3.6 h (estimate); the real pass took 15.6 h. One
landing costs about 8 h of checks, and the queue admits one group at a time,
so rulespec-us `main` can take at most about five landings a day (estimate
from the 4 h to 4.5 h queue check), whatever is in them.

## Change 1: signing does not wait for encoder merges

### Which check forces the wait

Three checks exist. Only one of them forced the waits that were observed.

1. **The workflow** (`targeted-signed-reencode.yml`, steps "Refuse an encoder
   head that no version bump covers" and "Select the versioned encoder
   commit") calls `version_provenance.py signing-commit`. Since 2026-11-24 it
   signs from the newest versioned commit C below an unversioned head H. It
   refuses when more than `SIGNING_MAX_BEHIND = 5` merges wait, when the
   oldest waits more than 4 h (or is dated in the future), when a commit
   between C and H is not a two-parent merge, when a path outside
   `src/axiom_encode/`, `pyproject.toml`, `uv.lock` and the inert set
   (`tests/`, `docs/`, `changelog.d/`, three root files) changed, when a
   signing-lane file changed, or when the workflow file differs. A queue run
   and a re-run sign from the head only, and so does every run while the
   repository variable `AXIOM_SIGNING_HEAD_ONLY` is set.
2. **The review record** (`candidate_review_record.py`) refuses a record whose
   encoder version is newer than the signing encoder. A review on the
   installed runtime is older than C, so this did not refuse.
3. **The local dispatch driver** (a script outside the repository) stops when
   the head commit message of encoder `main` is not a version bump. This rule
   is older than the workflow's rule and was never relaxed. It caused the
   three pauses of 2026-12-08/09 (6.8 h of 15.6 h).

The strict rule also exists inside the repository, on the dispatch side only:
`version_provenance.py check --ref HEAD` refuses after any change under
`src/axiom_encode/`, `pyproject.toml` or `uv.lock` that no bump covers. The
queue dispatcher calls it (`scripts/snap_dispatch_queue.py`,
`unversioned_encoder_refusal`) and so does its workflow
(`dispatch-signed-snap-queue.yml`). The signing workflow itself calls
`signing-commit`, not `check`. So the window closes at dispatch, by a rule
that is stricter than the one the signing run applies.

A second, real coupling sits beside the bump: candidates are validated on the
installed runtime and signed by whatever `main` holds an hour later. A
validator change that lands in between refuses candidates that passed (three
units of the 2026-12-08 batch were refused or skipped this way).

### What exists, what is missing

- Exists: lag-tolerant signing (merged 2026-11-24, commit `8ce021926`), the
  bump App and workflow, property tests for the version rule (#2154).
- Missing: the driver uses the workflow's rule; the inert set is too narrow
  (`.github/CODEOWNERS` in #2484 closed signing although the signing job
  does not read it; an offline script under `scripts/` in #2494 did the
  same, but `scripts/` stays outside the set on purpose, because the job
  runs scripts from there); one named
  version for validation, review and signing of one batch.

### Pull requests

| # | Repo | Title | Size | Depends on | Owner-only step |
|---|---|---|---|---|---|
| 1.1 | none (driver script) | Replace "head is a bump" with a local call of `signing-commit`; dispatch when it returns a commit | S | none | none |
| 1.2 | axiom-encode | Widen the signing-inert set by the exact file `.github/CODEOWNERS` and the prefix `benchmarks/`, in `version_provenance.py` and in the provisioner's own copy (a test keeps them equal), with a test that lists every path the workflow and its called scripts read from the encoder checkout. Agent instruction files stay outside the set: a model CLI may load them without a visible read | S | none; a signing-lane file, so it waits for its own bump | none |
| 1.3 | axiom-encode | Automatic dispatcher (pull request 4 of the option B plan) reads `signing-commit`, not the head message | in option B | 4.1 | none |
| 1.4 | axiom-encode | Batch version floor: a dispatch input `validated_encoder_version`; the run refuses before approval when the selected commit is older, and reports (does not refuse) when a validator check was added since | M | 1.1 | none |
| 1.5 | axiom-encode | Scheduled release (decision D1): the bump workflow runs on a timer, not on each push | S | D1 | none |

### Safety

The signing rule does not change in 1.1: the driver asks the same function the
workflow uses, and the workflow decides again. For 1.2 the gate that stays is
"the run executes exactly commit C's code and H's workflow bytes". Known-bad
case: a pending change to `scripts/provision_verification_supervisor.py`
(read by the job) must still close signing; a pending change to
`.github/workflows/targeted-signed-reencode.yml` must still close it. Both
are existing tests to extend, not replace. The module's own note lists
`.github/` as not inert on purpose; 1.2 adds one exact file of it, never the
prefix, and a pending change to any workflow file must still close signing.

### Gain and measurement

Expected: the 6.8 h of bump waits in a 15.6 h batch go to near zero for the
82% of merges that the rule tolerates (estimate from the 15-day
classification). A first data point: on 2026-12-11, with encoder merges
frozen, 22 units were signed in 2 h 20 min (6.4 min a unit; coordinator
record), against 11.8 min a unit in the batch of 2026-12-08/09 (79 units in
15.6 h). A merge freeze is not the fix; it shows the size of the wait.
Measure: hours between first and last dispatch of a batch,
divided by signed units; count of "waits for its version bump" notices against
count of refusals in the run logs.

A scheduled release is **not** needed to open the signing window. It is
useful for a different reason: fewer local installs (14 in 25 days) and one
version for a whole batch. That is decision D1.

## Change 2: validate what a change touches; let the queue take groups

### Cost today

About 4 h for the pull request check and about 4 h again in the merge queue,
for a one-file configuration change and for a 79-module train alike. The
queue's ruleset takes one pull request for each group, one build at a time.
74% of a check is the validation-waiver audit, which runs all waived modules
in every leg; setup is 12 min for each of 52 legs.

### What exists

- Incremental waiver audit in the encoder: #1867, made usable for signed pull
  requests in #2322 (replay: 0 of 749 unselected waivers changed result).
  Its design and its switch-on conditions are in
  `docs/validation-waiver-audit-scope.md`. That document keeps the full audit
  in the merge queue and lists six things that come before the flag: a shadow
  period, canary pull requests, proof that hosted runs return `incremental`,
  the read-set trace in CI, a decision for verifier `main` mode, and two
  workflow guards. This plan adopts all six and proposes one step beyond the
  document (the merge queue), as decision D7.
- Report-only shadow: #2329 and `.github` #158. **It has produced no record in
  rulespec-us**, because rulespec-us pins the shared validator at a commit
  before #158 and the encoder at 0.2.2248. Re-pin step a (rulespec-us #3617)
  and step b bring both.
- Import-aware leg selection in the shared validator: `.github` #127 and #138,
  opt-in input `import-aware-selection`; rulespec-us does not pass it. The
  scoping note is `.github` #130. Hazard recorded there: leg scoping before
  the incremental audit gives one leg all waivers.
- Event-driven drift run in place of the daily full run: rulespec-us #2059
  (draft), issue axiom-encode #2094.
- Per-module checks (YAML, companion tests, proofs, oracle coverage) already
  run in changed mode on a pull request.
- Merge-group support with an exact base: `.github` #155, rulespec-us #2160.
- Cancel superseded runs: rulespec-us #2387 (draft).
- Admit a candidate on an older `main` base: axiom-encode #2360 (draft, off).
  Today every move of rulespec-us `main` voids every unsigned candidate.
- Open defect: the recorded read-set trace test never runs because its
  recorder is not in the repository (axiom-encode #2325). The live trace test
  does run in the `real-engine` job; tracing the engine child process and a
  composition is open.

### What is missing

The switch from shadow to enforcing, the evidence that permits it, a full
validation that runs after merge instead of before, and a queue group size
above one.

### Pull requests

| # | Repo | Title | Size | Depends on | Owner-only step |
|---|---|---|---|---|---|
| 2.1 | rulespec-us | Land re-pin steps a and b (shared validator pin; encoder-verifier mode) | in flight | #3617 | none |
| 2.2 | axiom-encode | Fix #2325 (recorded trace test with its recorder); trace the engine child process and a composition | M | none | none |
| 2.2b | rulespec-us | The four canary pull requests of the audit-scope document, never merged: a duplicate executable rule, a companion-only edit, a manifest-only backfill, an edit of a module another State imports. Each must also show scope `incremental` in the hosted shadow record under the signing supervisor, not a silent full fallback | S | 2.1 | none |
| 2.3 | `.github` | Enforcing mode for the incremental audit on `pull_request`, behind an input, with the two workflow guards (refuse an empty change set; pass the flag only when the comparison base is the event base) and a forced full audit when the verifier commit differs from the one of the base's last green full audit. Full audit stays on `merge_group`, `push`, `schedule` and dispatch | M | the other four preconditions of the audit-scope document (shadow period, 2.2, 2.2b, proof that hosted runs return `incremental`); 30 shadow records with no `incremental_missed` and no `inconclusive` | none |
| 2.3b | `.github` | The same mode on `merge_group` | S | 2.3 in use for two weeks with no post-merge failure that the selection missed; D7 | none |
| 2.4 | rulespec-us | Pass the enforcing input and `import-aware-selection`; rebase and land #2059 (drift run opens an issue for each file) and name the control for verifier drift again, as the audit-scope document requires | M | 2.3 | none |
| 2.5 | `.github` | Cache setup for each leg (dependency install, engine build, corpus release objects by content hash) | M | none | none |
| 2.6 | rulespec-us | Land #2387 (cancel superseded runs) | S | none | none |
| 2.7 | axiom-encode | Finish and switch on #2360 (candidate on an older base, when the files it touches did not change on `main`) | M | change 5 cases for the admission | none |
| 2.8 | rulespec-us settings | Merge-queue group size above 1 and a shorter check timeout | S | 2.3b measured under 45 min; GitHub's handling of a failed group confirmed on a test repository | repository owner (ruleset) |

### Safety

Stated plainly: this change weakens one gate in two steps. After 2.3 a pull
request no longer runs the full waiver audit, but the merge queue still does,
so nothing reaches `main` without it. After 2.3b no full audit runs before
merge; it runs after merge and nightly, and a failure opens an issue for the
file and blocks the next landing of that file. `main` can then be red for one
cycle if the selection is wrong. That is decision D7, and it is why 2.3b
waits for two weeks of 2.3 and is separate.

What stays as strong at both steps: every changed module, every module that
reads a changed module (transitively), and every waiver whose module or
companion is in that set is checked before merge; a toolchain, ledger,
workflow, ProgramSpec or unclassified path forces the full audit.

Known-bad cases that must fail the incremental run: (a) rename a rule in
module X that module Y imports, change only X: the run must select Y and
fail; (b) change a companion test of a waived module so that the waiver no
longer matches; (c) change a file the selector cannot classify: full
fallback; (d) verifier drift: the verifier commit moves and no RuleSpec path
changes: the run must be full; (e) a composition waiver (a composer loads the
whole checkout): any module change must select it; (f) an empty change-set
file: refused. The shadow collector already fails on `incremental_missed`.

Group size above one needs "only merge non-failing pull requests", which the
ruleset has. How GitHub rebuilds the entries of a failed group is not
verified here; 2.8 confirms it on a test repository first.

### Gain and measurement

Estimate: after 2.3, 2.4 (which passes the input) and 2.5 the pull request
check drops from about 4 h to
under 1 h (audit 74% gone for a typical change; setup cached) and a landing
costs about 5 h. After 2.3b it costs under 2 h, and with 2.8 `main` takes
groups, so the ceiling of about five landings a day goes away. Measure: wall time of
Repository Checks by event, weekly median; merge-queue entries per day;
count of post-merge issues from the drift run (must stay near zero, or the
selector is wrong).

## Change 3: a corpus release is not a serial event

### Cost today

The re-pin to the 2026-12-09 release is 16 ordered steps in the push plan
(among them a, d, b, c, encoder #2529 and #2531, a lane switch, a release,
`.github` #166, a hold move, c2, a replacement and e). Each rulespec-us step
is a full check plus a full queue check, about 8 h. In the local guard run, 491 attested manifests carried and five
blocked the pin. Four of the five carry with the successor-file rule (#2529,
merged); one (7 CFR 273.4) has changed text and blocks the pin for all. Meanwhile 80 federal SNAP tier 1 units and 760 units in total wait for
the re-pin (tier 1 worklist report, 2026-12-09).

### Root cause

The guard requires each manifest's `source_attestation.corpus_release` to
equal the one release the repository pins (`corpus_attestation_carry.py`,
module note). A pin move therefore touches every signed manifest. The carry
proves a weaker statement for each manifest: everything the corpus resolver
supplied for the unit, and every reference validation resolves for the
module, is byte-identical in the new release and resolves there the same way.
It does not cover what a generation agent read outside the resolver. That
turns "re-sign everything" into "prove everything", which is the right first
step. It does not help the unit whose text really changed.

### What exists

Carry dry run (#2348), guard adoption (#2452), waiver transitions (#2470,
#2483, #2495), lineage fix (#2498), base-release placement (`.github` #164,
#165), successor file (#2529). In review: the one-time allowance (#2531,
`.github` #166). Open issues: axiom-encode #2372, `.github` #152.

### What is missing

A general answer for a unit whose text changed. Today the choices are a
one-time allowance with a 60-day cap, or a replacement lane that is not
built.

### Pull requests

First half, finish what is in flight (no new design):

| # | Repo | Title | Size | Depends on | Owner-only step |
|---|---|---|---|---|---|
| 3.1 | rulespec-us | Re-pin steps a, d, b, c | in flight | #3617 | none |
| 3.2 | axiom-encode, `.github` | #2531 and #166 (allowance), then steps h, c2, e | in flight | 3.1, a bump | enqueue step e into an empty queue |
| 3.3 | axiom-encode | `repin-plan` command: given a target release, print for every manifest `carried`, `successor`, or `changed`, and the exact pull request list. Run it in axiom-corpus CI on each release selector | M | #2529 | none |

Second half, the structural change (after 3.3 has measured one more re-pin):

| # | Repo | Title | Size | Depends on | Owner-only step |
|---|---|---|---|---|---|
| 3.4 | axiom-encode | Design note: admissible releases. The protected base lists signed releases in lineage order; a manifest is valid when its attested release is in the list **and** it carries to the newest, **or** it is recorded as `text-changed` with an open re-encode item | S (docs) | 3.3 | decision D3 |
| 3.5 | axiom-encode, `.github` | Guard and validator read the list; a re-pin adds a release name and the `text-changed` records in one configuration pull request | L | 3.4 | none |
| 3.6 | axiom-encode | Queue intake: every `text-changed` record becomes a re-encode unit at top priority; landing the new module clears the record | M | 3.5, change 6 | none |

### Safety

This change weakens the guard on purpose, in one bounded way. A manifest
moves to a new release with no new signature by the carry proof, as today.
The new second route is the `text-changed` record: the manifest stays bound
to its old release, is **marked stale in the manifest guard's report and on
the operations dashboard**, and has an expiry. It is the general form of the
allowance in #2531: exact manifest, exact release, an expiry, no override.

What the record does not stop: modules and program outputs that already read
the stale module keep reading it, so a served value can rest on text the
corpus has corrected until the re-encode lands. What it does stop: a landing
module may not newly import a stale module (the import guard from #2519
gains this case). At expiry the guard fails for every pull request to
`main`, as the #2531 allowance does; the re-encode item is therefore top
priority from the day of the record (3.6).

Known-bad cases: a manifest whose unit text differs by one character must
never be `carried`; a manifest recorded `text-changed` whose text did not
change must be refused (no hiding a defect behind the record); a record past
its expiry must fail the guard; a candidate that imports a stale module must
be refused; a record for a manifest that the list of the protected base does
not name must be refused.

Today the alternative is that no corpus release lands at all until the
slowest unit is re-encoded.

### Gain and measurement

Estimate: a corpus release goes from days and 16 steps to one configuration
pull request plus N re-encode units. Measure: days from "release published"
to "release pinned"; count of `text-changed` records and their age.

## Change 4: no person for each unit

### 4a. Signing approval

Today: each signing run waits for an approval in the `production-signing`
environment. The dispatcher must be an enrolled identity (#2317).

Exists: the option B plan and its first inert module (#2539, draft), the
hash-bound review record (#2362), the content-bound merge guard evaluator
(#2204) with its runner stack open (#2237, #2286), the maintainer's earlier
draft (#1885) whose two findings are preconditions in the option B plan.
Multi-unit signing (one candidate pull request with up to 6 new modules, one
run) is built and switched on for its hosted canary only; the canary has not
run (`docs/reviewed-pr-promotion.md`, "The hosted canary", items 3 to 5).

Missing: option B pull requests 2 to 5, and the owner steps of its activation
checklist. This plan adds nothing to that design. Two additions from the
measurements here:

| # | Repo | Title | Size | Depends on | Owner-only step |
|---|---|---|---|---|---|
| 4.1 | axiom-encode | Option B pull requests 2 to 5 as planned in `docs/automatic-promotion-signing.md` (the file is in draft #2539, not on `main` yet) | L in total | #2539 | environment, enrolment, code-owner rule on signing paths, canaries |
| 4.2a | axiom-encode | Run the hosted multi-unit canary and close its open items (real engine run; the engine reads only the overlay; the derived index) | M | none | dispatch and approval of the canary runs (enrolled owner) |
| 4.2b | driver, then 4.1's dispatcher | Build candidates as pull requests of up to 6 units that do not import each other, and dispatch them with `units` | M | 4.2a | none |
| 4.3 | axiom-encode | Moved to change 7 (pull requests 7.2 and 7.3) | | | |

Safety for 4.2: no rule changes; the batch form is used as its document
defines it. A batch is all or nothing: one unit that fails stops the run
before any signature, also for units that passed. Units that import each
other are refused. A batch of k units validates 2k times and a batch of 6
uses 58 to 59 of the run's 60 anonymous API reads, which is why change 7 comes
before a larger bound. Known-bad cases are the canary's own (a unit that
reaches another unit of the batch by a companion key, a proof import target,
a formula reference or a relation target). The known-bad case for 4.1 is in
the option B plan (a hand-written `passed` record must not sign).

Gain: 79 units need at least 14 runs instead of 79; a failed batch is
repaired in its candidate (fix or remove the unit) and dispatched again on
the new head, so the real count is higher. With no approval
wait, a run is bounded by runner time only. Measure: signed units per hour of batch wall
time; approvals clicked per signed unit (target 0).

### 4b. Runtime install without a password

Today: an agent prepares the install folder; the owner types one `sudo`
command. 14 installs in 25 days. The queue ran on 0.2.2426 while `main` was at
0.2.2437, and three units of a batch were refused at signing by a check the
installed runtime did not have.

What the password protects: the runtime that validates and reviews on this
machine is owned by root, so a process of the user (an agent) cannot change
it. The password itself verifies nothing about the bytes; the provisioner
does (the commit must be a version-bump merge of encoder `main` that covers
its first parent; trusted paths must not be writable by group or others).

Options:

| | How | Custody | Cost |
|---|---|---|---|
| **A (recommended)** | A hosted workflow builds the runtime at each release from the attested commit and publishes it with a build attestation. A root-owned launch daemon, installed once with one password, fetches the newest release on a timer, verifies the attestation against the repository and workflow identity, runs the provisioner's existing checks (bump merge that covers its first parent; no writable trusted path), and unpacks it to a new versioned directory. It takes no input from the user's files. | Stronger than today for the bytes (no agent-prepared folder enters the root step). **It removes the last human step** between a merge to encoder `main` and the root-owned runtime: agents merge to `main`, so the protection of `main` (required checks, code-owner rule on signing paths) becomes the whole custody. New surface: a root process with network access. | M; one password, once |
| B | A `sudoers` rule without a password for one fixed root-owned wrapper that takes only a version number and runs the provisioner on a clone it makes itself | Same checks as today; any user process can start an install of a valid release, at any time | S; one password, once |
| C | Keep the password; install only on scheduled releases (D1) | Unchanged | none; about 1 to 2 passwords a week (estimate) |

Each option keeps old versions side by side, so a running queue is not
switched under itself; the queue changes runtime at a batch boundary, as now.

Options A and B both remove the person; that is their purpose and their
cost. Under C a person still types, but checks nothing the provisioner does
not check.

Known-bad cases: a release whose attestation names another repository or
workflow must not install; a tarball with one changed byte must not install;
a tarball with a path that leaves the target directory, or with a symbolic
link, must not install; an attested release whose commit is not a bump merge
must not install; a release older than the installed one must not become the
default (no downgrade). Measure: lag in versions between `main` and the installed
runtime; passwords typed per month.

### 4c. One laptop

Today: one machine, one subscription login, one lock. Sleep cost about 20 h
between 2026-12-07 and 2026-12-11; the subscription limit cost about 30 h; a second session held the
lock more than once.

The landing side depends on the same machine. On 2026-12-11, 22 units were
signed in 2 h 20 min. Their merge train then waited about 67 h, of which
the machine slept about 65 h in two periods (2026-12-11 10:48pm to
2026-12-14 8:15am, and 2026-12-14 10:40am to 6:10pm). The train entered the merge queue on
2026-12-14 at 6:12pm (coordinator record). No gate refused anything in that
time; nothing was awake to do the next step.

Exists: central queue (#2353, draft; issue #1509): priority list on a GitHub
branch, atomic claim, 30-minute lease. Contributor kit on top of it (#2532,
draft): preflight, run, publish, bundle. One outside contributor has a pool.

Missing: both are drafts; the live queue does not read the central list; the
kit review found that a rate-limited attempt releases its unit (a second
attempt) and that an overlap with the live queue is not prevented.

| # | Repo | Title | Size | Depends on | Owner-only step |
|---|---|---|---|---|---|
| 4.4 | axiom-encode | Land #2353, then #2532 with its two review findings closed | M | none | none |
| 4.5 | axiom-encode | Make the live queue a client of the central list (claim, lease, report), so that two machines cannot take one unit | M | 4.4 | none |
| 4.6 | none | A second always-on machine with its own subscription login as a queue client | S | 4.5, 4b | hardware and login (owner) |
| 4.7 | axiom-encode | Hosted workers on cloud credits | L | D4 | the "no automatic API sends" rule is the owner's to lift |

Safety: the one-attempt rule holds across machines because the claim is
atomic and an attempt is recorded before the model call. Known-bad cases: two
clients claim one unit at the same second (one must lose); a client sleeps
past its lease and wakes (its late result must be refused or marked, not
double-counted); a rate-limited start must not count as an attempt and must
not free the unit for a second full attempt.

Gain: queue hours per day from about 7 (estimate: 115 runner-hours in 16.7
days) toward
24 for each machine. Measure: runner-hours per calendar day; units with more
than one attempt (target 0).

## Change 5: a permanent known-bad set for each gate

### Cost today

Three gate-loosening pull requests on 2026-12-11 took 4, 3 and 3 review
rounds. In each, the stored-attempt measurement passed and a reviewer then
found a hole by constructing a case (#2519: 89 equal-citation imports on
`main` were a false-positive class and the first rule was wrong in both
directions; #2534: flattened list items were unproven; #2531: a clearing
deadlock and a re-use path). Reviewers construct these cases from nothing
each time, and the cases are lost after the merge.

A second kind of cost is a prompt and a validator that contradict each other.
A diagnosis of 2026-12-14 found that 32 of 65 refusals in four tier 1 pools
had one cause: for a manual unit, the prompt note of #2260 asks for a
deferral, and the validator, strict since #2465, never credits that
deferral (coordinator record). Each change passed its own review and its own
tests. No test holds the two together, so the queue paid for the
contradiction in encode attempts.

### What exists

- US replay benchmark: 67 fixtures of real candidates (19 clean, 48 refused,
  2,747 blocking findings) in a committed snapshot, with a required check. A
  clean fixture that becomes refused fails it, and so does any added,
  removed or reworded finding. So for the complete-source-unit analyzer the
  "may not lower the refusal count" check exists. Its cases are stored
  attempts, not constructed ones.
- EncodeBench verifier track: a seeded mutator that plants one defect of six
  kinds (amount, boundary, conjunct, polarity, date or period, entity) in a
  known-good artifact, with the original as control, and
  `benchmarks/verifier/real_defects_v0/` (171 real pre-fix defects). It
  scores model judges, not gates.
- The rule in the agent instructions that a false-positive fix adds its
  failing candidate as a fixture.

### What is missing

Constructed bad cases (the holes that reviewers found were in no stored
attempt), the mirror rule that a loosening pull request adds one, and any
such set for the gates outside the analyzer: promotion admission, carry,
manifest guard, review record reader, incremental selector, queue claim.
Also missing: consistency cases between the prompt and the validator, that
is, an artifact that follows a prompt instruction exactly and must pass.

### Pull requests

| # | Repo | Title | Size | Depends on | Owner-only step |
|---|---|---|---|---|---|
| 5.1 | axiom-encode | Constructed cases for the analyzer as new replay fixtures marked `constructed` (same snapshot, same required check; no second check). Seed them with the holes found in #2519, #2534, #2494 and #2466 and with fitting cases of `real_defects_v0` | M | none | none |
| 5.2 | axiom-encode | Mutant cases: apply the verifier track's mutator to the 19 clean replay fixtures; record for each validator check which mutants it refuses; commit the table in the replay snapshot | M | 5.1 | none |
| 5.3 | axiom-encode | `benchmarks/known_bad/` for the gates outside the analyzer: a case format (gate id, input files, expected refusal code, origin), a runner that needs no model, network or engine, and a required check `known-bad` that fails when a refused case is accepted or a case id is missing. Seed: #2531's clearing deadlock and re-use path | M | none | add the check to branch protection (owner) |
| 5.4 | axiom-encode | Agent instructions: a pull request that loosens a gate adds at least one new known-bad case it still refuses; a reviewer who finds a hole adds the case in the same cycle | S | 5.1 | none |
| 5.5 | axiom-encode | Fill 5.3's set: promotion admission, carry, manifest guard, review record reader, incremental selector, queue claim (the cases named in changes 1 to 4 and 6) | M, continuing | 5.3 | none |
| 5.6 | axiom-encode | EncodeBench report: gate pass rate beside mutant refusal rate, for each encoder change | S | 5.2 | none |
| 5.7 | axiom-encode | Prompt and validator consistency cases: for each prompt note that tells the encoder what to write (first the manual-unit deferral of #2260), one committed artifact that follows it exactly; a test fails when the validator refuses it. A change to either side must keep the case green or change both sides | S | none | none |

### Safety

This change adds a gate and removes none. Its own known-bad case: a pull
request that deletes a case file to make the check pass must fail (the
snapshot lists case ids; a missing id is a failure).

### Gain and measurement

Estimate: one review round for most gate changes, because the first round's
question ("what bad input does this now accept?") has a mechanical first
answer. Measure: review rounds per gate pull request (coordinator log);
holes found after merge (issues labelled as false accepts) per month.

## Change 6: plan and select by program

### Cost today

416 modules landed in the 60 days to 2026-12-09; no program output reads any
of them. The
served application computes from four SNAP artifacts frozen in July. The
queue drew from pools that pass easily (State manual blocks), not from what a
program lacks. The tier 1 worklist of 2026-12-09 exists as local files: for
SNAP federal, 0 units are encodable now, 360 are blocked and 263 need a
replacement; the top blockers by units freed are split ingest (6,650), the
numeric-risk gate (4,086), sources in no release (2,756), the replacement
lane (1,220) and the re-pin (760).

### What exists

A local program-readiness tool and checklist; the tier 1 worklist and pool
files; the queue's fallback chain; the central queue's priority list (#2353);
the operations dashboard as the one reporting surface; decisions of
2026-12-09 (tier 1 first; report reachable rules; no new zero-rule modules).

### What is missing

All of it is outside the repository and is run by hand. Nothing lands a leaf
together with the parent that reads it. Nothing reports reachable rules.

### Pull requests

| # | Repo | Title | Size | Depends on | Owner-only step |
|---|---|---|---|---|---|
| 6.1 | axiom-encode | `program-gaps` command: for a program file, list every output's input-only and missing nodes with the citation that states each, and the blocker class of each (encodable, re-pin, too large, no source, replacement) | M | none | none |
| 6.2 | axiom-encode | Central queue priority from `program-gaps`: served programs first, then tier 1, then the rest; a blocked unit is skipped, not waited for | M | 4.4, 6.1 | none |
| 6.3 | axiom-encode | Program bundle: a train recipe that carries the new modules of one program **and** the program-file change that reads them, validated together by the program engine | M | 6.1 | none |
| 6.4 | axiom-encode, dashboard repo | Metric "rules reachable from a served output", by program, computed on rulespec-us `main` after each landing; shown on the operations dashboard in place of volume | M | 6.1 | none |
| 6.5 | axiom-corpus | Split ingest for the sources that are too large in every release (the largest blocker class) | L | none | none |

### Safety

Selection changes what is encoded, not how it is admitted; every gate is
unchanged. The bundle adds a check: the program must load and its outputs
must compute on the program engine with the new modules. Known-bad cases: a
bundle whose program file names a rule that the new module does not define
must fail; a bundle that makes an existing output's value change for a
recorded household must show that change in the pull request (the oracle
mismatch policy applies).

### Gain and measurement

Measure only this: reachable rules per served program, and tier 1 coverage.
Expected direction: from 0 of 416 to most landed modules reachable. No
numeric estimate is honest before 6.1 has run on all programs.

## Change 7: signing has its own GitHub read budget

### Cost today

Signing run 48913059438 (rulespec-us pull request #3620) failed on
2026-12-11 at 8:36pm in the step "Provision protected signing supervisor"
with `HTTP Error 403: rate limit exceeded`, before any signature. A second
dispatch passed. The failure cost one dispatch, one approval and about 8 min
of run time. It was not the first: #2392 lists six earlier runs that failed
the same way.

### Root cause, verified in the code

The reviewed-candidate admission reads the GitHub API without a login.
`reviewed_pr_admission.github_json` sends no `Authorization` header, and the
module states the reason: the signing runtime holds no token. The root
provisioner runs the admission again (`_verify_reviewed_pr_selector` in
`scripts/provision_verification_supervisor.py`), which is the step that
failed. All reads through `github_json` are anonymous: the preflight
admission, the provisioner's admission, three revalidations and, when the
review record switch is on, one review-record read. The `gh` steps of the
workflow use a token. The provisioner's only other download path (the pinned
model CLI from the package registry) is not used in this step.

The anonymous budget is 60 reads an hour for one network address. By the
module's own arithmetic one run of k units uses 34 + 4k reads (38 for one
unit), and `MAX_PROMOTION_UNITS = 6` exists only because of this bound. The
option B session measured about 51 + 8k reads for one run of its harness
(its record; not checked again here). Either way, two runs from one address
in one hour cannot both pass, and the project does not control which address
a hosted runner gets or who else reads from it.

A second pool exists: the steps that read with the secret `AXIOM_REPO_TOKEN`.
If that secret is a personal token (to confirm with the owner), they share
that account's 5,000 reads an hour with every agent on the same login. An
exhaustion of that kind was recorded on 2026-12-10 (coordinator record; not
checked again here). Steps that use the job's own `github.token` have a
separate budget.

### What exists, what is missing

- Exists: #2369 (retry one read on a short limit, log the limit headers) and
  #2392 (wait once for the stated reset; contains #2369), both open. They
  make a run slower instead of failed; they do not add budget.
- Missing: a login for the admission reads; fewer reads for one run; a
  budget for agents that signing does not share.

### Pull requests

| # | Repo | Title | Size | Depends on | Owner-only step |
|---|---|---|---|---|---|
| 7.1 | axiom-encode | Land #2369, then #2392 (a draft that contains #2369 and needs its cycle): wait once for the stated reset and log the limit headers of each admission read. Check the worst-case total wait of one run (up to five reading processes, at most 65 min each) against the 240 min job limit | S | none; signing-lane file, waits for its bump | none |
| 7.2 | axiom-encode | Admission reads carry a read-only installation token of a GitHub App made for this purpose. The mint request names the repositories and the read-only permissions, and the step refuses when the mint answer holds any `write` permission. A token lives one hour and the job may run four, so the job mints again before each revalidation; a read that runs more than one hour after its mint must fail closed (see Safety). The token file is root-owned, mode 0600, outside the encode sandbox, and deleted after the last read | M | after 7.1 (same file) | create the App with read-only permissions (metadata, pull requests, contents, actions; 7.2 fixes the exact set from the admission's read paths); install it on the named public repositories only; store its key in the `production-signing` environment |
| 7.3 | axiom-encode | Fewer reads: one GraphQL query for one admission, and revalidations compare a hash of the first response set | M | 7.2 | none |
| 7.4 | axiom-encode | Raise `MAX_PROMOTION_UNITS` in a reviewed change once 7.2 and 7.3 show the measured reads of a batch | S | 7.2, 7.3, 4.2a | none |
| 7.5 | workflows of the three repositories | Workflow steps and agents stop sharing one account's budget: signing keeps its own App, CI reads with the job's `github.token`, agents keep the personal login. First confirm that `AXIOM_REPO_TOKEN` is a personal token | M | 7.2 | repository secrets (owner) |

### Safety

A login adds budget, not trust: the admission keeps every check on the
responses (fixed API origin, no redirect, bounded size, hash-bound content).
The App is installed on the named public repositories only, so its token
reads nothing an anonymous reader cannot; an installation on the whole
organization would read private repositories and is not allowed. The new
risk is the token file: the supervised encode step must not be able to read
it. Known-bad cases: a mint answer with a write permission (the step must
refuse before the provisioner); an expired token (a 401 answer must fail
closed, not fall back silently); a token file that the encode sandbox can
read (a test must fail); a rate-limit or 5xx answer
after the one wait (the run must still fail closed, as today); an admission
answer that changes between preflight and revalidation (must refuse, also
with the hash comparison of 7.3).

### Gain and measurement

Expected: no signing run fails on a rate limit; the batch bound of 6 can
rise, which change 4a needs for larger batches. Measure: signing runs that
end with a 403 against all signing runs; the lowest `x-ratelimit-remaining`
value logged in each run (7.1 logs it).

## Order, and what runs in parallel

| Track | Week 1 | Week 2 | Later |
|---|---|---|---|
| Signing (1, 4a, 7) | 1.1, 1.2, 4.2a (canary), 7.1 | option B pull request 2; 4.2b; 7.2 | option B 3 to 5, 7.3 to 7.5, 1.4 |
| Validation (3 first half, 2) | 3.1 (steps a, d, b, c), 2.2, 2.6 | collect shadow records; 2.2b; 2.5; 3.2 | 2.3, 2.4, 2.7, then 2.3b and 2.8 |
| Machines (4b, 4c) | 4.4 | 4.5; 4b option chosen in D2 | 4.6 |
| Known-bad (5) | 5.1 | 5.3, 5.4, 5.2 | 5.5, 5.6 |
| Program (6) | 6.1 | 6.4 | 6.2, 6.3, 6.5 |
| Corpus (3 second half) | | 3.3 | 3.4 to 3.6 |

Reason for the order: 1.1 is free and removes the largest measured waste in
signing at once; the canary (4.2a) is the only thing between the lane and
batches of six. The validation track has the largest fixed cost
(8 h a landing) but is held by the re-pin stack, so that stack goes first and
nothing else is added to it. Known-bad cases come before the gate changes in
2.3, 2.7 and 3.5, because each of those loosens something and needs the
cases to be reviewed in one round. Program selection runs beside everything:
it decides whether the faster path lands anything of use.

Tracks do not share files, except: 1.2 and option B both touch signing-lane
files (one at a time, each needs its bump); 6.2 builds on 4.4.

### First two weeks, as pull requests

Week 1 (2026-12-14 to 2026-12-18):

1. Driver: call `signing-commit` (1.1; no repository change). Run the hosted
   multi-unit canary (4.2a).
2. axiom-encode: widen the signing-inert set with a read-set test (1.2);
   land #2369, then #2392 (7.1).
3. rulespec-us: steps a, d, b, c of the re-pin (3.1; #3617 is in the queue).
4. axiom-encode: start 2.2 (the recorded trace test of #2325 with its
   recorder; engine child process and composition tracing follow).
5. rulespec-us: land #2387 (2.6).
6. axiom-encode: constructed replay fixtures from the reviewer-found holes
   (5.1).
7. axiom-encode: land #2353, then #2532 with its findings closed (4.4).
8. axiom-encode: `program-gaps` command (6.1).

Week 2 (from 2026-12-21):

9. axiom-encode: option B pull request 2 (status reader and publisher);
   authenticated admission reads (7.2), after the owner step of D9.
10. axiom-encode, `.github`, rulespec-us: allowance and steps h, c2, e (3.2).
11. `.github`: setup cache for each leg (2.5).
12. axiom-encode: `known-bad` set and check for the other gates, the
    instruction rule, the mutant table (5.3, 5.4, 5.2); batches of six after
    the canary (4.2b); the four audit canary pull requests (2.2b).
13. axiom-encode: live queue as a central-queue client (4.5).
14. axiom-encode and dashboard: reachable-rules metric (6.4).
15. axiom-encode: `repin-plan` command (3.3).
16. Read the shadow records. With 30 clean records and the other four
    preconditions met, open 2.3.

## Open decisions for the repository owner

| # | Decision | Recommendation |
|---|---|---|
| D1 | Release the encoder on a schedule (for example twice a day) instead of a bump for each merge? | **Not now.** The signing window does not need it after 1.1 and 1.2. Decide again once 4b is chosen: with option A or B for installs, a bump for each merge costs nothing; with option C, a schedule saves passwords. |
| D2 | Runtime install: A (attested release, root daemon), B (one passwordless fixed command), or C (keep the password)? A and B remove the last human step before the root-owned runtime. | **A, after the code-owner rule covers the signing and provisioning paths of encoder `main`.** It removes the password and the agent-prepared folder from the root step. B if A is too much work this month. |
| D3 | May `main` hold a module whose source text changed in the newest release, marked stale, with an expiry? | **Yes, with the expiry and the import ban.** It is the allowance of #2531 made general. Without it, one unit blocks each corpus release. |
| D4 | Does "cloud credits" mean hosted workers that call a model API? | **Decide after 4.5 and 4.6.** A second machine on a subscription doubles capacity without lifting the "no automatic API sends" rule. Lift the rule only for a measured need. |
| D5 | Merge-queue group size above 1 in rulespec-us? | **Yes, after 2.3b shows a queue check under 45 min.** Not before: a failed group of long checks costs more than it saves. |
| D6 | Make `known-bad` (gates outside the analyzer) a required check on encoder `main`? The analyzer's cases need no decision: they join the existing replay check. | **Yes**, in week 2. |
| D7 | The full waiver audit leaves the merge queue and runs only after merge (2.3b)? This goes beyond `docs/validation-waiver-audit-scope.md` and means `main` can be red for one cycle when the selection is wrong. | **Yes, but only after two weeks of the pull-request mode (2.3) with no miss.** Until then the queue keeps the full audit and a landing costs about 5 h, not 8 h. |
| D8 | Option B owner steps (environment without reviewers, enrolment, code-owner rule on signing paths). | As in the option B plan; no change here. |
| D9 | Create a read-only GitHub App for the signing run's reads (7.2)? | **Yes.** Only a login adds budget; the retry of #2392 only turns a failure into a wait. The alternative with no owner step is the job's own `github.token` (read-only in this workflow). The App is preferred: its budget is not shared with the repository's other workflows, and its token carries no permission beyond public reads of the named repositories. 7.2 rewrites the admission module's statement that the signing runtime holds no token. Use `github.token` only if the owner step waits and the failures continue. |

## What this plan does not cover

- Encoder accuracy and the pass rate of the gate (EncodeBench encoder track).
- The replacement lane build. It has its own session. This plan assumes it
  does not exist until it has landed one unit.
- Serving: which engine and artifacts the application reads.
