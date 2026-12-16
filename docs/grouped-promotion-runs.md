# Grouped promotion runs on the owner lane: design

Status: **design, nothing built and nothing run.** It needs no encoder
change. The batch form is on `main` (`MULTI_UNIT_PROMOTION_ENABLED = True`,
`MAX_PROMOTION_UNITS = 6`; `docs/reviewed-pr-promotion.md`, "Several units in
one candidate"). What is missing is the first hosted batch run and the
operator's tooling for groups. This document fixes the shapes that the
tooling must produce and the canary that comes first.

Terms: a **unit** is one new module with its companion. A **group** is `k`
units in one candidate pull request, promoted by one signing run. Today one
run promotes one unit, and four runs are dispatched together.

## Why groups, in numbers

For 40 units, with review records required:

| | One unit a run | Groups of four |
| --- | --- | --- |
| Candidate pull requests | 40 | 10 |
| Dispatches and environment approvals | 40 | 10 |
| Anonymous reads (`35 + 4k` a run) | 1,560 | 510 |
| Reads of one run, of 60 an hour for an address | 39 | 51 |
| Lane pull requests and train merges | 40 | 10 |
| Validations in one run | 1 | 8 (each unit alone, then with the group) |
| Cost of one refused unit | that unit | the group: one more dispatch without it |

In the batches of 14 and 15 December 4 of 63 runs (6%) failed on the
anonymous rate limit. A group lowers the count of runs that can meet the
limit by four and raises the reads of one run from 39 to 51.

**The group size is four.** Six units need 59 reads and leave one, so two
requests by another job on the runner's address fail the run. Four leave
nine. Raise it
only after the reset wait (#2392) is merged or the immutable reads come from
git objects.

**Not known until the canary:** the time of one run of four units. Eight
validations run in sequence in one job, where four single runs ran side by
side. The job limit is 240 minutes.

**All or nothing.** With a share `f` of units that the run refuses, a group
of four is refused with probability `1 - (1 - f)^4`: 19% at `f = 5%`, 34% at
`f = 10%`. So a unit enters a group only after it passed everything that can
be checked before the dispatch (below). The share `f` of the December
batches, without the rate-limit failures, is to be read from their run list
before the first production group.

## 1. The candidate pull request of a group

One branch in the RuleSpec repository itself (not a fork), one head, one
pull request into its `main`.

- **Base:** the current `main` head. The candidate contains it (`compare` is
  `ahead` and the merge base is the base). A group built on an older head is
  refused, as a single unit is.
- **Changed files:** exactly `2k`, each with status `added`: for every unit
  its module `<path>.yaml` and its companion `<path>.test.yaml`. Nothing else.
  The derived index `.axiom/index/provisions_to_rules.json` is the one
  permitted extra file; do not add it (nothing in the lane checks its
  content, and item 5 of the canary list is open).
- **Commits:** the admission reads the tree, not the history. One commit for
  the group keeps the diff check simple.
- **Every unit:** carries its own source pin for its own citation; the
  canonical path of its citation; a module and a companion that are regular
  files (mode `100644`).
- **No unit of a group:** imports another unit of the group; is needed by a
  module that is on `main`; holds an executable rule that another unit of
  the group also holds with the same name and the same values or formula
  (pass 2 refuses that as an upstream placement violation; a shared rule
  name alone is not refused, as a local check of two such pairs showed on
  16 December). Units that depend on each other go in separate candidates,
  in order.
- **Byte equality:** the two files of a unit are byte-identical to the files
  that were reviewed. A unit keeps its review when it moves from its own
  branch into a group branch: the record binds the two file hashes, and
  `reviewed.commit` is recorded and not compared. So regrouping, and removing
  one unit from a refused group, need no new review.

Title: `Add <k> reviewed RuleSpec modules: <first citation> and <k-1> more`.

## 2. The review records of a group

The body holds `k` blocks, one for each unit. It is not one block with `k`
records.

```bash
axiom-encode review-record render \
  --record-file records/<unit-1>.json \
  --record-file records/<unit-2>.json \
  --record-file records/<unit-3>.json \
  --record-file records/<unit-4>.json > body-records.md
```

- Each block starts and ends with its marker line, holds the readable part,
  and ends with one fenced `json` block that carries the record on one line.
  The blocks follow each other at the top level of the body. Other text may
  stand before, between and after them; nothing may wrap them (no code
  fence, no `<details>`, no quote).
- The reader requires **exactly one** admitting record for each unit of the
  run: status `passed`, the unit's citation and module path, and the two
  hashes of the bytes at the head. Two records for one unit refuse the body,
  also when they are equal. A record for a module that is not a unit of the
  run refuses nothing by itself, but leave none in the body.
- **Size.** `render` refuses above 60,000 characters. Measured with the
  repository's test record builder: 5,000 to 6,500 characters for a record
  with one finding of 1,000 characters, and about 2,150 more for each
  further finding of that length (the text stands in the readable part and
  in the JSON). A group of four passes the bound at about 20 such findings
  in total, and one record with about 26 passes it alone. A shorter record
  needs a new `review-record create` with a smaller `--max-finding-chars`
  and `--attempt 2`, which is a new reviewer call. So measure the rendered
  size **before** the group is formed, and keep a unit with a long record
  single.
- **Check before the pull request is opened, and again on the body as
  posted:**

```bash
axiom-encode review-record verify --repo <group checkout at the group head> \
  --citation <citation 1> --citation <citation 2> \
  --citation <citation 3> --citation <citation 4> --body-file body.md
```

  It must print one `admitted=<citation>` line for each unit and then
  `status=admitted`. This is the reader of the signing run on the same
  bytes, with one difference: the signing run compares the encoder version
  of each record with the signing encoder and refuses a newer one.

## 3. The dispatch of a group

The same inputs as a single unit, and one more key in the wrapper.

| Input | Value |
| --- | --- |
| `citation` | the citation of one unit of the group (any one; use the first in path order) |
| `replace_rulespec_path` | the module path of that same unit |
| `country` | the country of the repository |
| `rulespec_ref` | the head commit of the group branch |
| `pr_base_branch` | the group branch |
| `corpus_ref`, `rules_engine_ref` | the pins of the RuleSpec workflow toolchain at that head |
| `open_pr` | `true` |
| `source_bundle_json` | the wrapper below |

```json
{
  "schema": "axiom-encode/reviewed-pr-promotion/v1",
  "rulespec_pr": 4321,
  "units": ["<citation 1>", "<citation 2>", "<citation 3>", "<citation 4>"],
  "require_review_record": true,
  "transaction": {
    "schema": "axiom-encode/atomic-source-transaction/v5",
    "source_bundle": [],
    "canonical_refresh_bundle": [],
    "primary_required_test_cases": [],
    "require_complete_source_unit": true,
    "manifest_only_refresh": false,
    "reviewed_candidate_promotion": true
  }
}
```

The pull request number is an example.

- `units` names every unit of the candidate, as citations. A list with fewer
  or more units than the candidate holds is refused, so the list cannot
  select a part of a candidate. No citation twice.
- `require_review_record` is exactly `true`.
- The unit that `citation` names must be in `units`. The order of `units`
  does not matter: the preflight puts the units in path order.
- **The failed-attempt budget** blocks a dispatch after 3 consecutive
  failed runs in 7 days and counts by the `citation` input. A failed group
  counts against the chosen unit only. Choose a unit without failures, and
  keep the count below the budget when a group is dispatched again.
- The run name ends with the `citation` input only. So the guard against a
  second dispatch must look for **each** citation of the group in the names
  of earlier runs, and the lookup of the new run's id uses the chosen
  citation.
- Measured: the selector for four units with citations of 244 characters, a
  branch name of 22 characters and an actor of 14 is 2,317 bytes, under the
  4,096 of the root provisioner. Six such units are 3,385. A module path can
  be longer than its citation.
- **RuleSpec `main` must not move from the dispatch to the publication of
  the lane pull request.** Each of the three revalidations refuses the run
  when `main` differs from the admitted base, and a group run holds that
  window for eight validations. Merge no train and nothing else into
  RuleSpec `main` while a group run is in progress.
- **Spacing.** Two group runs on one address in one hour need 102 reads. Until
  #2392 is merged, dispatch groups one at a time with the pause that the
  December train used between pairs. With #2392 a run that meets a used
  budget waits for the reset (at most about 65 minutes) and reads again from
  the first read.

**What one group run produces:** one signed manifest for each unit, each in
the form of a single-unit manifest; one commit; one draft lane pull request
into the group branch with the title
`Add signed encoding manifests for <k> units (<chosen citation> and others)`
and a body line with `Units (<k>):` and the citations as one
comma-joined code span; `metadata.json` with `promotion_units` and
`promotion_validation`; `context-manifest.json` for the chosen unit and
`promotion-unit-NN-context-manifest.json` for each other unit (`NN` is the
unit's position in path order, from zero; the chosen unit's number is
skipped); a `Review record` section with every record, or with status and
hashes only when the records do not fit.

**A refused group.** A refusal that names a unit
(`unit <citation> (<path>): <reason>`) or says
`with the other units of the batch present` is in the candidate, not in the
infrastructure. Remove the unit, make a new head, update the body (drop the
block of that unit), verify the records again, and dispatch the smaller
group once. The removed unit goes back to the single-unit path. A failure
that is not in the candidate (rate limit, runner, the job's time limit, or
`main` moved during the run) gets one more dispatch. If `main` moved, first
bring the group branch onto the new `main`; the records stay valid, because
they bind the file hashes only.

## 4. Changes of the train tooling

The operator's train scripts are not in this repository. The earlier notes
list their line changes; this section states what each stage must hold after
the change, so the scripts can be checked against it.

| Stage | Today, for a unit | For a group |
| --- | --- | --- |
| Choose | one row for each prepared unit | a grouping step writes one row for each group: its units, paths and module hashes. It refuses into a group of one any unit that breaks a rule of section 1, has a record above the size share, or lacks an admitting record |
| Stage and push | one branch, two added files | one branch on the train base, `2k` added files, one commit; the pushed diff is checked to be exactly those `2k` paths with status `A` |
| Open | one pull request, one block | one pull request, `k` blocks, `verify` for each citation; every unit row gets the group's pull request number |
| Dispatch | one run for a unit | one run for a group: `units` in the wrapper; the earlier-run guard for each citation; the record of dispatches is keyed by the group and lists its citations |
| Approve | match by citation | match by the chosen citation, and require the group's unit list in the dispatch record |
| Redo | one more dispatch after an infrastructure failure | the same; a refused unit is not infrastructure (section 3) |
| Verify the lane | one manifest, the title for one citation | for each unit of `promotion_units`: one added manifest at its canonical path, with its citation, the reviewed ref and the run id; signed bytes equal the record hashes and the grouping row. The lane diff is exactly `k` added manifests. The title is the one of section 3 |
| Build the train | one merge for each lane head | one merge for each **group** lane head (deduplicate by lane), then the same checks on the merged tree |
| Fast-forward candidates | one for each unit branch | one for each group branch |
| Train body | a list of units | units listed under their group's lane pull request |

Unchanged: the queries of the inputs, the oracle coverage sync, the checks
on the merged tree, the landing summary.

One thing to add that the notes do not have: the grouping step records, for
each unit, the group it was in and, after a refusal, the reason and the
group it left. Without it the share `f` cannot be measured.

## 5. The hosted canary for the first grouped run

`docs/reviewed-pr-promotion.md` ("The hosted canary") defines three batches
and their pass rule. This plan adds what the first grouped run of the owner
lane needs beyond it: the review-record key with a batch, the read budget,
and the time.

**Before the dispatch.** RuleSpec `main` stands still and its merge queue is
empty; the signing window is open (the encoder `main` head is covered by a
bump); no other signing run was dispatched in the last hour; the operator's
API budget is above 2,000.

**Canary A, must be signed.** A group of **two** real units from the
prepared SNAP pool, unedited encoder output, each with a passed record,
from different parent documents, with `require_review_record: true`. Two,
not four: 43 reads, and a failure is cheaper to read. Check, in this order:

1. The preflight admits the batch; the step that reads the records reports
   two admitted units and the SHA-256 of the body.
2. The run ends in success; time of the promotion step and of the job.
3. Two signed manifests, each at its unit's canonical path; each verifies
   with the public verification that RuleSpec CI uses.
4. The lane pull request has the title and the `Units (2)` line of section
   3, a `Review record` section with both records, and changes exactly two
   manifests.
5. `metadata.json` names both units in `promotion_units` and carries
   `promotion_validation` with both passes planned for each unit.
6. After the lane pull request is merged into the group branch: green
   RuleSpec CI on the signed head.
7. The count of anonymous reads of the run. Expected 43 with no retry. The
   run log shows it only after the rate-limit change that logs the limit
   headers is merged (#2369, #2392); without that, record that the count
   was not read.
8. The run summary says that the review record is required, and
   `dispatch-record.json` has `review_record_required: true`.

**Canary B, must be signed: the production shape.** A group of **four**,
after A passed. The same checks with four units, 51 reads. This run gives
the time of a production group. If the job takes more than half of its 240
minutes, stay at a smaller group.

**Canary C and D, must be refused** (batches 2 and 3 of the existing plan):
a group in which one unit reaches another, and a group that is refused in
pass 2. Use units that are not needed for the SNAP landing, so that these
two do not hold the production groups. Each must fail in the promotion
step with its stated error, request no signature and open no pull request.
They close items 3 and 4 of the existing list only with the routes that the
list names; an import that the early check refuses does not reach the
engine.

**A single-unit run in the same window** behaves as before (one run of the
normal SNAP flow is enough).

**Pass, and one decision for the owner.** The existing document says:
"Until the canary has passed, the batch form is for the canary batches
only", and its pass rule needs the two refused batches. Two orders are
possible:

- **Keep the rule (recommended).** A, B, C and D pass before the first
  production group. C and D cost two dispatches and no landing. Until they
  pass, nothing proves on the real engine that a unit is validated without
  the other units, and a production group that should be refused and is
  signed looks like a success: nobody would see it.
- **Start production groups after A and B.** Faster by the time of C and D.
  It departs from the sentence above, which must then change in the same
  pull request, and it rests on the pre-checks of the grouping step alone.
  Those are text checks (imports, parent document, rule names); they are
  not the validator.

**Stop.** A refused unit that is signed; A or B refused for a reason that is
not in the candidate and is not the rate limit; a manifest that does not
verify in RuleSpec CI; a lane pull request that changes anything but the
`k` manifests. Then: no further group, close the lane pull request of that
run without a merge, continue with single units, and set
`MULTI_UNIT_PROMOTION_ENABLED` back to `False` in a reviewed change, as the
existing section states.

**A rate-limit failure of a canary run** is not a stop. Wait for the next
hour and dispatch the same head once more; record the address budget that
the log shows.

## Open points

1. The run time of four units (canary B).
2. The share of refused units in the December batches, for the group size
   and the pre-checks.
3. The derived index: whether a group must carry it and what checks its
   content (item 5 of the existing list). This design leaves it out of the
   candidate.
4. Whether `require_review_record` with a batch passes on a hosted runner.
   The code path and its tests exist (`scripts/read_promotion_review_records.py`,
   `tests/test_multi_unit_promotion_review.py`); no hosted run has used it.
   Canary A is that run.
